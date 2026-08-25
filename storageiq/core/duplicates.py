"""Exact duplicate detection: a three-stage cascade over metadata, then bytes.

Hashing every file means reading every byte on the disk. The cascade spends I/O
only where it can pay off:

  0. **Collapse hard links.** Files sharing (st_dev, st_ino) are one file with
     several names. Reporting them as duplicates is the single most damaging
     bug this module can have - the "saving" is zero bytes, and acting on it
     removes a path something depends on while freeing nothing. They are folded
     out before anything else runs.
  1. **Group by exact size.** Free; the walk already collected it. Files of
     different sizes cannot be identical.
  2. **Quick digest** of head + tail + size. Reads 128 KB per candidate and
     eliminates most same-size-different-content groups. Media files with
     shared containers are the reason the size is folded into the digest.
  3. **Full digest**, but only for what survives stage 2.

Concurrency is a thread pool because the work is latency-bound - CPython
releases the GIL around file reads, so threads genuinely overlap. The width is
not a constant: `linuxfs.suggested_hash_workers` reads
/sys/block/<dev>/queue/rotational and clamps to 2 on spinning disks, where
fanning out converts a sequential read into a seek storm.

**Which copy survives.** Not "the first one found" - that makes the result
depend on directory iteration order, so two runs over an unchanged disk can
recommend deleting opposite copies. The keeper is scored: a file in a
deliberate location (~/Documents) beats one in ~/Downloads or a cache, an older
file beats a newer one, and a shallower path beats a deeper one, with the path
itself as the final tie-break so the outcome is fully deterministic.
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .hashing import full_hash, quick_hash
from .scanner import ScanCancelled

ProgressFn = Callable[[str, float, int], None]

# Path fragments that mark a copy as incidental rather than deliberate. A file
# in ~/Downloads is where the browser put it; the same file in ~/Documents is
# where the user put it. When both exist, the second one is the original.
TRANSIENT_MARKERS = (
    "/downloads/", "/tmp/", "/temp/", "/.cache/", "/cache/", "/trash/",
    "/.trash", "/recovered", "/duplicate", "/copy of ", "/backup/", "/.local/share/trash/",
)
COPY_NAME_HINTS = (" copy", "copy of ", " (1)", " (2)", "-copy", "_copy", ".dup", " (copy)")


@dataclass
class DuplicateGroup:
    """One set of byte-identical files."""

    digest: str
    size: int
    paths: list[str]
    keeper: str
    file_ids: list[int] = field(default_factory=list)

    @property
    def redundant_count(self) -> int:
        return len(self.paths) - 1

    @property
    def wasted_bytes(self) -> int:
        """Bytes recoverable by keeping one copy. Never counts the keeper."""
        return self.size * self.redundant_count


# eq=False so instances hash by identity: they are used as dict keys across the
# hashing pool, and two distinct rows must never collide just because their
# fields happen to match.
@dataclass(eq=False)
class Candidate:
    """Minimal file view the cascade needs - keeps it independent of the DB."""

    file_id: int
    path: str
    size: int
    alloc: int
    inode: int
    dev: int
    nlink: int
    mtime: float
    ctime: float


def _keeper_score(path: str, mtime: float, ctime: float) -> tuple:
    """Sort key: lower is better. Fully deterministic, ties broken by path."""
    lowered = path.lower()
    transient = any(marker in lowered for marker in TRANSIENT_MARKERS)
    looks_like_copy = any(hint in os.path.basename(lowered) for hint in COPY_NAME_HINTS)
    depth = path.count(os.sep)
    # Oldest content wins, so age sorts ascending on the timestamp itself.
    age_key = min(mtime, ctime)
    return (int(transient), int(looks_like_copy), age_key, depth, path)


def choose_keeper(candidates: Sequence[Candidate]) -> str:
    return min(
        candidates,
        key=lambda c: _keeper_score(c.path, c.mtime, c.ctime),
    ).path


def collapse_hard_links(candidates: Iterable[Candidate]) -> tuple[list[Candidate], int]:
    """Fold (dev, inode) groups down to one representative.

    Returns the reduced list and the number of extra names dropped, which the
    scan reports separately: 'you have 340 hard-linked names' is useful
    information, it is just not reclaimable space.

    The representative is *chosen*, not taken as whichever name the walk
    reached first. Keeping the first arrival made the whole result depend on
    directory iteration order: with `report.pdf` hard-linked to
    `hardlink.pdf`, two runs over an unchanged disk nominated different
    survivors, and the user was told to delete a different file each time. The
    same scoring the keeper election uses settles it, so the outcome is a
    property of the filesystem rather than of readdir().
    """
    by_inode: dict[tuple[int, int], list[Candidate]] = defaultdict(list)
    unlinked: list[Candidate] = []
    for c in candidates:
        if c.nlink > 1 and c.inode:
            by_inode[(c.dev, c.inode)].append(c)
        else:
            unlinked.append(c)

    dropped = 0
    kept: list[Candidate] = []
    for names in by_inode.values():
        best = min(names, key=lambda c: _keeper_score(c.path, c.mtime, c.ctime))
        kept.append(best)
        dropped += len(names) - 1
    return unlinked + kept, dropped


def find_duplicates(
    candidates: Iterable[Candidate],
    *,
    min_size: int = 64 * 1024,
    workers: int = 8,
    cancel: threading.Event | None = None,
    progress: ProgressFn | None = None,
) -> tuple[list[DuplicateGroup], dict]:
    """Run the cascade. Returns (groups, statistics)."""
    pool = [c for c in candidates if c.size >= min_size]
    pool, hard_linked = collapse_hard_links(pool)

    by_size: dict[int, list[Candidate]] = defaultdict(list)
    for c in pool:
        by_size[c.size].append(c)
    stage1 = [group for group in by_size.values() if len(group) > 1]
    stage1_files = [c for group in stage1 for c in group]

    stats = {
        "considered": len(pool),
        "hard_linked_names": hard_linked,
        "size_candidates": len(stage1_files),
        "quick_hashed": 0,
        "full_hashed": 0,
        "bytes_read": 0,
        "unreadable": 0,
    }
    if not stage1_files:
        return [], stats

    # --- stage 2: quick digest ------------------------------------------
    quick = _hash_pass(stage1_files, quick_hash_worker, workers, cancel, progress, "quick-hash", stats)
    stats["quick_hashed"] = len(quick)
    by_quick: dict[tuple[int, str], list[Candidate]] = defaultdict(list)
    for cand, digest in quick.items():
        by_quick[(cand.size, digest)].append(cand)
    stage2_files = [c for group in by_quick.values() if len(group) > 1 for c in group]

    # A file at or below 128 KB was read end to end by the quick hash, so its
    # quick digest *is* a full digest. Re-reading it would be pure waste.
    small = [c for c in stage2_files if c.size <= 2 * 64 * 1024]
    large = [c for c in stage2_files if c.size > 2 * 64 * 1024]

    # --- stage 3: full digest -------------------------------------------
    full: dict[Candidate, str] = {c: quick[c] for c in small}
    if large:
        full.update(_hash_pass(large, full_hash_worker, workers, cancel, progress, "full-hash", stats))
    stats["full_hashed"] = len(large)

    by_digest: dict[tuple[int, str], list[Candidate]] = defaultdict(list)
    for cand, digest in full.items():
        by_digest[(cand.size, digest)].append(cand)

    groups: list[DuplicateGroup] = []
    for (size, digest), members in by_digest.items():
        if len(members) < 2:
            continue
        keeper = choose_keeper(members)
        groups.append(DuplicateGroup(
            digest=digest,
            size=size,
            paths=sorted(c.path for c in members),
            keeper=keeper,
            file_ids=[c.file_id for c in members],
        ))
    groups.sort(key=lambda g: -g.wasted_bytes)
    stats["groups"] = len(groups)
    stats["wasted_bytes"] = sum(g.wasted_bytes for g in groups)
    return groups, stats


def quick_hash_worker(c: Candidate) -> str:
    return quick_hash(c.path, c.size)


def full_hash_worker(c: Candidate) -> str:
    return full_hash(c.path)


def _hash_pass(
    items: list[Candidate],
    fn: Callable[[Candidate], str],
    workers: int,
    cancel: threading.Event | None,
    progress: ProgressFn | None,
    phase: str,
    stats: dict,
) -> dict[Candidate, str]:
    """Run one hashing stage across a thread pool, cancellable between futures."""
    results: dict[Candidate, str] = {}
    total = len(items)
    if total == 0:
        return results

    width = max(1, min(workers, total))
    done = 0
    with ThreadPoolExecutor(max_workers=width) as pool:
        futures = {pool.submit(fn, item): item for item in items}
        for future in as_completed(futures):
            item = futures[future]
            done += 1
            if cancel is not None and cancel.is_set():
                # Drop the remaining work rather than waiting it out; the pool
                # shuts down as the context manager exits.
                for pending in futures:
                    pending.cancel()
                raise ScanCancelled(f"cancelled during {phase}")
            try:
                results[item] = future.result()
                stats["bytes_read"] += item.size if phase == "full-hash" else min(item.size, 128 * 1024)
            except (OSError, PermissionError):
                # A file vanished or is unreadable mid-scan. Normal on a live
                # system - browsers and build tools churn temp files constantly.
                stats["unreadable"] += 1
            if progress is not None and done % 64 == 0:
                progress(phase, done / total, done)
    if progress is not None:
        progress(phase, 1.0, done)
    return results


# --- database plumbing -----------------------------------------------------

def load_candidates(conn, scan_id: int, min_size: int) -> list[Candidate]:
    rows = conn.execute(
        "SELECT id, path, size, alloc, inode, dev, nlink, mtime, ctime "
        "FROM files WHERE scan_id=? AND size>=?",
        (scan_id, min_size),
    ).fetchall()
    return [
        Candidate(
            file_id=r["id"], path=r["path"], size=r["size"], alloc=r["alloc"],
            inode=r["inode"] or 0, dev=r["dev"] or 0, nlink=r["nlink"] or 1,
            mtime=r["mtime"] or 0.0, ctime=r["ctime"] or 0.0,
        )
        for r in rows
    ]


def persist_groups(conn, scan_id: int, groups: list[DuplicateGroup]) -> None:
    """Write group membership back onto the file rows.

    Two bulk UPDATEs by path rather than per-row writes: on a 60k-file scan the
    per-row version spent more time in SQLite than the hashing spent on disk.
    """
    from ..db import transaction

    members: list[tuple] = []
    keepers: list[tuple] = []
    for g in groups:
        for path in g.paths:
            is_keeper = path == g.keeper
            # `reclaim` is what removing *this* row would return: zero for the
            # copy we keep, the file's size for each redundant one.
            members.append((g.digest, 1 if is_keeper else 0, 0 if is_keeper else g.size,
                            scan_id, path))
            if is_keeper:
                keepers.append((scan_id, path))
    with transaction(conn):
        conn.executemany(
            "UPDATE files SET dup_group=?, dup_keeper=?, reclaim=? WHERE scan_id=? AND path=?",
            members,
        )
