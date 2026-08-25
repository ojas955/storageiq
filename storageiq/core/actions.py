"""Planning and executing cleanups, with an undo journal and honest accounting.

Three rules shape this module.

**Dry run is the default.** `execute(..., dry_run=True)` produces exactly the
report a real run would, having touched nothing. Every entry point in the CLI
and API defaults to it, and committing takes an explicit flag.

**The journal is written before the action, not after.** Each row goes in as
`planned`, is attempted, and is then updated to `done` or `failed`. A process
killed halfway through leaves a batch whose journal says what it was in the
middle of, which is the difference between a recoverable interruption and a set
of files that are somewhere and nobody knows where.

**Staged is not freed, and the report says so.** This is the number most tools
get wrong. Moving a file to the trash on the same filesystem is a rename: the
bytes are exactly where they were, and a tool that announces "12 GB reclaimed"
at that point has lied to the person who is trying to install something. So the
report separates:

    staged  moved to trash - reversible, and the disk is no emptier
    freed   genuinely returned to the volume: reflinked extents, purges,
            archived-and-released bytes net of the archive itself

and both are cross-checked against statvfs measured before and after, because
the arithmetic is a prediction and the filesystem is the fact.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field

from ..util import human_bytes
from . import archive as archive_mod
from . import linuxfs, reflink as reflink_mod, trash as trash_mod
from .protect import Guard, Verdict

KIND_TRASH = "trash"
KIND_ARCHIVE = "archive"
KIND_REFLINK = "reflink"
KIND_PURGE = "purge"


@dataclass
class PlannedAction:
    kind: str
    path: str
    size: int
    expected_reclaim: int      # bytes the volume gets back when this completes
    reason: str
    group: str                 # duplicates | stale | cache | near-duplicates
    partner: str = ""          # the keeper, for reflink
    verdict: Verdict | None = None

    @property
    def blocked(self) -> bool:
        return self.verdict is not None and not self.verdict.allowed


@dataclass
class Plan:
    batch_id: str
    root: str
    actions: list[PlannedAction] = field(default_factory=list)
    refused: list[PlannedAction] = field(default_factory=list)

    @property
    def staged_bytes(self) -> int:
        return sum(a.size for a in self.actions if a.kind == KIND_TRASH)

    @property
    def freed_bytes(self) -> int:
        return sum(a.expected_reclaim for a in self.actions)

    def summary(self) -> dict:
        by_group: dict[str, dict] = {}
        for a in self.actions:
            entry = by_group.setdefault(a.group, {"files": 0, "bytes": 0, "reclaim": 0})
            entry["files"] += 1
            entry["bytes"] += a.size
            entry["reclaim"] += a.expected_reclaim
        return {
            "batch_id": self.batch_id,
            "files": len(self.actions),
            "refused": len(self.refused),
            "staged_bytes": self.staged_bytes,
            "freed_bytes": self.freed_bytes,
            "staged_human": human_bytes(self.staged_bytes),
            "freed_human": human_bytes(self.freed_bytes),
            "by_group": by_group,
            "refusals": [{"path": a.path, "reason": a.verdict.reason if a.verdict else ""}
                         for a in self.refused[:50]],
        }


@dataclass
class ExecutionReport:
    batch_id: str
    dry_run: bool
    succeeded: int = 0
    failed: int = 0
    staged_bytes: int = 0
    freed_bytes: int = 0
    measured_free_delta: int = 0
    archive_path: str = ""
    errors: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "dry_run": self.dry_run,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "staged_bytes": self.staged_bytes,
            "staged_human": human_bytes(self.staged_bytes),
            "freed_bytes": self.freed_bytes,
            "freed_human": human_bytes(self.freed_bytes),
            "measured_free_delta": self.measured_free_delta,
            "measured_human": human_bytes(self.measured_free_delta),
            "archive_path": self.archive_path,
            "errors": self.errors[:50],
            "notes": self.notes,
        }


# --- planning --------------------------------------------------------------

def new_batch_id() -> str:
    """Timestamp plus a short random suffix.

    Timestamp alone collides: two cleanups started in the same second produced
    one batch id, and the second one's journal rows merged into the first,
    leaving the earlier batch unrestorable because its record no longer
    described what it contained.
    """
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


def plan_duplicates(conn, scan_id: int, *, guard: Guard, prefer_reflink: bool = True,
                    limit: int | None = None) -> list[PlannedAction]:
    """One action per redundant copy: reflink where the filesystem allows it."""
    rows = conn.execute(
        "SELECT path, size, alloc, dup_group FROM files "
        "WHERE scan_id=? AND dup_group IS NOT NULL AND dup_keeper=0 "
        "ORDER BY size DESC" + (f" LIMIT {int(limit)}" if limit else ""),
        (scan_id,),
    ).fetchall()

    keepers = {
        r["dup_group"]: r["path"]
        for r in conn.execute(
            "SELECT dup_group, path FROM files WHERE scan_id=? AND dup_keeper=1",
            (scan_id,),
        ).fetchall()
    }

    reflink_cache: dict[str, bool] = {}
    actions: list[PlannedAction] = []
    for r in rows:
        keeper = keepers.get(r["dup_group"], "")
        verdict = guard.check(r["path"])
        reclaim = int(r["alloc"] or r["size"] or 0)
        if verdict.reclaim_override is not None:
            reclaim = verdict.reclaim_override

        kind = KIND_TRASH
        reason = f"duplicate of {os.path.basename(keeper) or 'another file'}"
        if prefer_reflink and keeper and linuxfs.same_filesystem(keeper, r["path"]):
            directory = os.path.dirname(r["path"])
            if directory not in reflink_cache:
                reflink_cache[directory] = reflink_mod.supports_reflink(directory)[0]
            if reflink_cache[directory]:
                kind = KIND_REFLINK
                reason = "duplicate - share extents with the kept copy, both paths keep working"

        actions.append(PlannedAction(
            kind=kind, path=r["path"], size=int(r["size"] or 0),
            expected_reclaim=reclaim if kind == KIND_REFLINK else 0,
            reason=reason, group="duplicates", partner=keeper, verdict=verdict,
        ))
    return actions


def plan_stale(conn, scan_id: int, *, guard: Guard, min_score: float = 0.75,
               min_size: int = 16 * 1024 * 1024, archive: bool = True,
               limit: int | None = None) -> list[PlannedAction]:
    """Cold files: regenerable ones go to the trash, user data gets archived."""
    rows = conn.execute(
        "SELECT path, size, alloc, category, cold_score, staleness FROM files "
        "WHERE scan_id=? AND COALESCE(cold_score, staleness/100.0) >= ? AND size >= ? "
        "AND dup_group IS NULL "
        "ORDER BY size * COALESCE(cold_score, staleness/100.0) DESC"
        + (f" LIMIT {int(limit)}" if limit else ""),
        (scan_id, min_score, min_size),
    ).fetchall()

    from .categories import is_regenerable

    actions: list[PlannedAction] = []
    for r in rows:
        verdict = guard.check(r["path"])
        regenerable = is_regenerable(r["category"] or "other")
        kind = KIND_TRASH if (regenerable or not archive) else KIND_ARCHIVE
        score = float(r["cold_score"] or (r["staleness"] or 0) / 100.0)
        reason = (f"{'regenerable ' if regenerable else ''}{r['category']}, "
                  f"{int(score * 100)}% likely to stay unused")
        actions.append(PlannedAction(
            kind=kind, path=r["path"], size=int(r["size"] or 0),
            expected_reclaim=0,     # resolved at execution: trash frees nothing yet
            reason=reason, group="stale", verdict=verdict,
        ))
    return actions


def build_plan(conn, scan_id: int, root: str, *, guard: Guard | None = None,
               include: tuple[str, ...] = ("duplicates", "stale"),
               **kwargs) -> Plan:
    guard = guard or Guard()
    plan = Plan(batch_id=new_batch_id(), root=root)
    candidates: list[PlannedAction] = []
    if "duplicates" in include:
        candidates += plan_duplicates(conn, scan_id, guard=guard,
                                      prefer_reflink=kwargs.get("prefer_reflink", True),
                                      limit=kwargs.get("limit"))
    if "stale" in include:
        candidates += plan_stale(conn, scan_id, guard=guard,
                                 min_score=kwargs.get("min_score", 0.75),
                                 min_size=kwargs.get("min_size", 16 * 1024 * 1024),
                                 archive=kwargs.get("archive", True),
                                 limit=kwargs.get("limit"))

    seen: set[str] = set()
    for action in candidates:
        if action.path in seen:
            continue        # a file can be both a duplicate and stale; act once
        seen.add(action.path)
        (plan.refused if action.blocked else plan.actions).append(action)
    return plan


# --- execution -------------------------------------------------------------

def _journal(conn, batch_id: str, action: PlannedAction, status: str) -> int:
    from ..db import insert
    return insert(conn, "actions", {
        "batch_id": batch_id, "ts": time.time(), "kind": action.kind,
        "src": action.path, "dst": action.partner or None,
        "size": action.size, "reclaimed": 0, "status": status,
    })


def execute(conn, plan: Plan, *, dry_run: bool = True,
            archive_dir: str | os.PathLike[str] | None = None) -> ExecutionReport:
    """Carry out a plan. Journals first, acts second, verifies last."""
    from ..db import insert, update

    report = ExecutionReport(batch_id=plan.batch_id, dry_run=dry_run)
    if dry_run:
        report.succeeded = len(plan.actions)
        report.staged_bytes = plan.staged_bytes
        report.freed_bytes = plan.freed_bytes
        report.notes.append("dry run - nothing was touched")
        if plan.staged_bytes:
            report.notes.append(
                f"{human_bytes(plan.staged_bytes)} would move to the trash: reversible, "
                "and not actually free until the trash is emptied"
            )
        return report

    mount_probe = plan.root if os.path.exists(plan.root) else os.path.expanduser("~")
    free_before = reflink_mod.free_space(mount_probe)

    insert(conn, "batches", {
        "id": plan.batch_id, "created_at": time.time(), "kind": "cleanup",
        "state": "open", "file_count": len(plan.actions),
        "bytes": sum(a.size for a in plan.actions),
    })

    # Archive actions are batched into a single container: one archive of 400
    # files compresses far better than 400 archives of one, and it is one thing
    # to restore later instead of four hundred.
    to_archive = [a for a in plan.actions if a.kind == KIND_ARCHIVE]
    others = [a for a in plan.actions if a.kind != KIND_ARCHIVE]

    if to_archive:
        report_archive = _run_archive(conn, plan, to_archive, archive_dir, report)
        report.archive_path = report_archive

    for action in others:
        row_id = _journal(conn, plan.batch_id, action, "planned")
        try:
            if action.kind == KIND_REFLINK:
                result = reflink_mod.reflink(action.partner, action.path)
                if not result.ok:
                    raise OSError(result.error)
                update(conn, "actions", row_id, status="done", reclaimed=result.bytes_shared)
                report.freed_bytes += result.bytes_shared
            elif action.kind == KIND_TRASH:
                item = trash_mod.send_to_trash(action.path)
                update(conn, "actions", row_id, status="done",
                       dst=item.trashed_path, reclaimed=0)
                report.staged_bytes += item.size
            else:
                raise ValueError(f"unknown action kind {action.kind}")
            report.succeeded += 1
        except (OSError, ValueError) as exc:
            update(conn, "actions", row_id, status="failed", error=str(exc))
            report.failed += 1
            report.errors.append({"path": action.path, "error": str(exc)})

    conn.execute(
        "UPDATE batches SET state='committed', reclaimed=? WHERE id=?",
        (report.freed_bytes, plan.batch_id),
    )

    report.measured_free_delta = reflink_mod.free_space(mount_probe) - free_before
    if report.staged_bytes:
        report.notes.append(
            f"{human_bytes(report.staged_bytes)} moved to the trash. That space is still "
            f"on the volume - run `storageiq purge --batch {plan.batch_id}` to release it, "
            "or restore the batch if something is missing."
        )
    if report.freed_bytes and report.measured_free_delta < report.freed_bytes * 0.5:
        # Predicted and measured disagreeing by more than half is worth saying
        # out loud rather than quietly reporting the prediction.
        report.notes.append(
            f"predicted {human_bytes(report.freed_bytes)} freed but the filesystem reports "
            f"{human_bytes(report.measured_free_delta)} - another process may be writing, "
            "or the volume uses compression."
        )
    return report


def _run_archive(conn, plan: Plan, actions: list[PlannedAction],
                 archive_dir: str | os.PathLike[str] | None, report: ExecutionReport) -> str:
    """Archive a set of files, then trash the originals - but only if verified."""
    from ..db import update

    if archive_dir is None:
        from ..config import Settings
        archive_dir = Settings.load().archive_dir

    row_ids = {a.path: _journal(conn, plan.batch_id, a, "planned") for a in actions}
    result = archive_mod.create([a.path for a in actions], archive_dir,
                                label="cold", base=plan.root)

    if not result.verified:
        for path, row_id in row_ids.items():
            update(conn, "actions", row_id, status="failed", error=result.error or "archive failed")
        report.failed += len(actions)
        report.errors.append({"path": "<archive>", "error": result.error or "archive failed"})
        return ""

    report.notes.append(f"archived {result.summary()}")
    for action in actions:
        row_id = row_ids[action.path]
        try:
            item = trash_mod.send_to_trash(action.path)
            update(conn, "actions", row_id, status="done", dst=result.path, reclaimed=0)
            report.staged_bytes += item.size
            report.succeeded += 1
        except OSError as exc:
            update(conn, "actions", row_id, status="failed", error=str(exc))
            report.failed += 1
            report.errors.append({"path": action.path, "error": str(exc)})
    return result.path


# --- reversal --------------------------------------------------------------

def undo(conn, batch_id: str) -> dict:
    """Put a batch back. Restores from the trash; reports what cannot return.

    Reflinks are not undone, and that is correct rather than a limitation: the
    file still exists with identical contents at the same path. There is
    nothing to restore - only the physical extents were shared, and un-sharing
    them would consume space to achieve nothing.
    """
    rows = conn.execute(
        "SELECT id, kind, src, dst, status FROM actions WHERE batch_id=? AND status='done'",
        (batch_id,),
    ).fetchall()
    if not rows:
        return {"batch_id": batch_id, "restored": 0, "error": "no completed actions in this batch"}

    from ..db import update

    restored, failed, skipped = 0, [], 0
    for row in rows:
        if row["kind"] == KIND_REFLINK:
            skipped += 1
            continue
        if row["kind"] == KIND_TRASH and row["dst"]:
            try:
                trash_mod.restore(row["dst"])
                update(conn, "actions", row["id"], status="undone")
                restored += 1
            except (OSError, FileNotFoundError) as exc:
                failed.append({"path": row["src"], "error": str(exc)})
        elif row["kind"] == KIND_ARCHIVE:
            # The originals went to the trash after archiving, so the trash is
            # still the cheapest way back; the archive is the fallback.
            failed.append({"path": row["src"],
                           "error": "archived - restore from the archive with `storageiq restore`"})

    conn.execute("UPDATE batches SET state='undone' WHERE id=?", (batch_id,))
    return {
        "batch_id": batch_id, "restored": restored, "failed": failed,
        "reflinks_left_in_place": skipped,
    }


def purge_batch(conn, batch_id: str) -> dict:
    """Permanently remove a batch's trashed files. The step that frees bytes."""
    rows = conn.execute(
        "SELECT id, src, dst FROM actions WHERE batch_id=? AND kind IN (?, ?) AND status='done'",
        (batch_id, KIND_TRASH, KIND_ARCHIVE),
    ).fetchall()
    from ..db import update

    freed, failed = 0, []
    for row in rows:
        if not row["dst"] or not os.path.exists(row["dst"]):
            continue
        try:
            freed += trash_mod.purge(row["dst"])
            update(conn, "actions", row["id"], kind=KIND_PURGE, reclaimed=0)
        except (OSError, ValueError) as exc:
            failed.append({"path": row["dst"], "error": str(exc)})
    conn.execute("UPDATE batches SET reclaimed=reclaimed+? WHERE id=?", (freed, batch_id))
    return {"batch_id": batch_id, "freed_bytes": freed, "freed_human": human_bytes(freed),
            "failed": failed}


def list_batches(conn, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT b.id, b.created_at, b.kind, b.state, b.file_count, b.bytes, b.reclaimed, "
        "(SELECT COUNT(*) FROM actions a WHERE a.batch_id=b.id AND a.status='done') AS done "
        "FROM batches b ORDER BY b.created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]
