"""Scan orchestration: one function that runs every phase in order.

Phases are sequential and each writes its results to the database before the
next begins. That is deliberate. A scan of a large home directory takes minutes,
and if the cold-prediction model fails on some pathological input, the walk and
the duplicate detection that already succeeded should still be there - the scan
is degraded, not lost. Every analytical phase is therefore wrapped: it records
its failure on the scan row and the pipeline continues.

Progress is reported as (phase, fraction, count) so a caller - CLI progress bar
or dashboard poller - can show something honest during the long parts, which are
hashing and, on a first run, the cold-prediction fit.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .ai import advisor, anomaly, cluster, coldpredict, forecast as forecast_mod, staleness
from .ai.features import build as build_features
from .ai.llm import LocalLLM
from .config import Settings
from .core import duplicates, linuxfs, neardup, oscaches, reflink, scanner
from .db import insert, transaction, update
from .util import human_bytes, now_ts

log = logging.getLogger(__name__)

ProgressFn = Callable[[str, float, int], None]

PHASES = ("walking", "hashing", "similarity", "scoring", "learning",
          "profiling", "forecasting", "advising", "done")


@dataclass
class ScanOptions:
    root: str
    one_filesystem: bool = True
    follow_symlinks: bool = False
    max_depth: int = 40
    min_dup_size: int = 64 * 1024
    workers: int = 8
    near_duplicates: bool = True
    use_llm: bool = True            # local model reachable for natural-language queries
    llm_rewrite: bool = False       # let it restate findings; off by default, see advisor
    detect_os_caches: bool = True

    def as_json(self) -> str:
        return json.dumps(self.__dict__)


@dataclass
class ScanResult:
    scan_id: int
    root: str
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _set_phase(conn, scan_id: int, phase: str, progress: float = 0.0) -> None:
    conn.execute("UPDATE scans SET phase=?, progress=? WHERE id=?", (phase, progress, scan_id))


def run_scan(
    conn,
    options: ScanOptions,
    settings: Settings | None = None,
    *,
    cancel: threading.Event | None = None,
    progress: ProgressFn | None = None,
) -> ScanResult:
    """Walk, analyse and advise. Returns once every phase has been attempted."""
    settings = settings or Settings.load()
    root = os.path.abspath(os.path.expanduser(options.root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"{root} is not a directory")

    usage = linuxfs.disk_usage(root)
    mount = linuxfs.mount_for_path(root)
    atime_confidence = mount.atime_confidence if mount else 0.5

    scan_id = insert(conn, "scans", {
        "root": root,
        "host": platform.node(),
        "started_at": now_ts(),
        "status": "running",
        "phase": "walking",
        "disk_total": usage.total,
        "disk_used": usage.used,
        "disk_free": usage.free,
        "mountpoint": usage.mountpoint,
        "fs_type": usage.fstype,
        "device": usage.device,
        "options": options.as_json(),
    })
    result = ScanResult(scan_id=scan_id, root=root)

    def report(phase: str, fraction: float, count: int) -> None:
        _set_phase(conn, scan_id, phase, fraction)
        if progress is not None:
            progress(phase, fraction, count)

    try:
        # --- 1. walk ------------------------------------------------------
        walk_stats = scanner.scan_into_db(
            conn, scan_id, root,
            one_filesystem=options.one_filesystem,
            follow_symlinks=options.follow_symlinks,
            max_depth=options.max_depth,
            cancel=cancel,
            progress=report,
        )
        with transaction(conn):
            update(conn, "scans", scan_id,
                   file_count=walk_stats.files,
                   dir_count=walk_stats.dirs,
                   apparent_bytes=walk_stats.apparent_bytes,
                   allocated_bytes=walk_stats.allocated_bytes,
                   total_bytes=walk_stats.effective_bytes)
        result.stats["walk"] = {
            "files": walk_stats.files, "dirs": walk_stats.dirs,
            "apparent_bytes": walk_stats.apparent_bytes,
            "allocated_bytes": walk_stats.allocated_bytes,
            "blocks_unreliable": walk_stats.blocks_unreliable,
            "symlinks": walk_stats.symlinks,
            "permission_errors": walk_stats.permission_errors,
            "crossed_mounts": walk_stats.crossed_mounts,
        }
        if walk_stats.permission_errors:
            result.warnings.append(
                f"{walk_stats.permission_errors} directories were unreadable and skipped"
            )

        # --- 2. exact duplicates -----------------------------------------
        report("hashing", 0.0, walk_stats.files)
        workers = linuxfs.suggested_hash_workers(usage.device, options.workers)
        candidates = duplicates.load_candidates(conn, scan_id, options.min_dup_size)
        groups, dup_stats = duplicates.find_duplicates(
            candidates, min_size=options.min_dup_size, workers=workers,
            cancel=cancel, progress=report,
        )
        duplicates.persist_groups(conn, scan_id, groups)
        dup_stats["workers"] = workers
        result.stats["duplicates"] = dup_stats

        # --- 3. near duplicates ------------------------------------------
        if options.near_duplicates:
            result.stats["near_duplicates"] = _phase(
                result, "near-duplicates",
                lambda: _near_duplicates(conn, scan_id, groups, report),
            )

        # --- 4. staleness -------------------------------------------------
        report("scoring", 0.0, walk_stats.files)
        result.stats["staleness"] = staleness.apply_to_scan(conn, scan_id, atime_confidence)

        # --- 5. supervised cold prediction --------------------------------
        report("learning", 0.0, walk_stats.files)
        cold_model = _phase(result, "cold-prediction",
                            lambda: coldpredict.apply_to_scan(conn, scan_id, atime_confidence))
        result.stats["cold_model"] = (
            {"method": cold_model.method, "auc": round(cold_model.auc, 3),
             "trained_on": cold_model.trained_on, "blend": round(cold_model.blend, 3),
             "explanation": cold_model.explanation(), "importances": cold_model.importances}
            if cold_model else {"method": "unavailable"}
        )

        # --- 6. behaviour clusters ----------------------------------------
        report("profiling", 0.0, walk_stats.files)
        clusters = _phase(result, "clustering", lambda: _cluster(conn, scan_id)) or []
        result.stats["clusters"] = [
            {"name": c.name, "description": c.description, "count": c.count,
             "bytes": c.bytes, "human": human_bytes(c.bytes),
             "median_idle_days": round(c.median_idle_days, 1),
             "category": c.dominant_category}
            for c in clusters
        ]

        # --- 7. capacity snapshot, forecast, anomalies --------------------
        report("forecasting", 0.0, walk_stats.files)
        insert(conn, "snapshots", {
            "host": platform.node(), "mountpoint": usage.mountpoint, "ts": now_ts(),
            "total": usage.total, "used": usage.used, "free": usage.free, "source": "scan",
        })
        series = forecast_mod.build_series(conn, scan_id, usage.mountpoint, usage.used)
        model = forecast_mod.fit(series)
        projection = forecast_mod.project(
            series, model, capacity=usage.total, current_used=usage.used,
            threshold=settings.full_threshold,
        )
        result.stats["forecast"] = {
            "model": projection.model, "source": projection.source,
            "days_until_full": projection.days_until_full,
            "full_date": projection.full_date,
            "growth_per_month": projection.growth_per_month,
            "confidence": projection.confidence,
            "summary": projection.summary(),
        }
        growth = _phase(result, "growth-attribution", lambda: anomaly.analyze(conn, scan_id)) or {}
        result.stats["growth"] = growth

        # --- 8. OS caches --------------------------------------------------
        cache_findings = []
        if options.detect_os_caches:
            cache_findings = _phase(result, "os-caches", oscaches.detect) or []
            result.stats["os_caches"] = oscaches.summarize(cache_findings)

        # --- 9. recommendations -------------------------------------------
        report("advising", 0.0, walk_stats.files)
        llm = LocalLLM(settings.ollama_url, settings.ollama_model,
                       settings.ollama_timeout, settings.llm_enabled) if options.use_llm else None
        environment = {
            "reflink_supported": reflink.supports_reflink(root)[0],
            "atime_policy": mount.atime_policy if mount else "unknown",
            "fs_type": usage.fstype,
        }
        result.stats["environment"] = environment
        findings = _phase(
            result, "recommendations",
            lambda: advisor.generate(
                conn, scan_id, forecast=projection,
                anomalies=growth.get("anomalies", []),
                cache_findings=cache_findings,
                environment=environment, llm=llm,
                use_llm=options.llm_rewrite,
            ),
        ) or []
        result.stats["recommendations"] = len(findings)
        if llm is not None:
            result.stats["llm"] = llm.status().as_dict()

        with transaction(conn):
            update(conn, "scans", scan_id, status="done", phase="done",
                   progress=1.0, finished_at=now_ts())

    except scanner.ScanCancelled as exc:
        with transaction(conn):
            update(conn, "scans", scan_id, status="cancelled", phase="cancelled",
                   finished_at=now_ts(), error=str(exc))
        result.warnings.append(str(exc))
    except Exception as exc:
        log.exception("scan failed")
        with transaction(conn):
            update(conn, "scans", scan_id, status="error", phase="error",
                   finished_at=now_ts(), error=f"{type(exc).__name__}: {exc}")
        raise

    return result


def _phase(result: ScanResult, name: str, fn):
    """Run one optional analytic. A failure degrades the scan, never fails it."""
    try:
        return fn()
    except Exception as exc:
        log.warning("%s phase failed: %s", name, exc)
        result.warnings.append(f"{name} unavailable: {type(exc).__name__}: {exc}")
        return None


def _near_duplicates(conn, scan_id: int, exact_groups, report) -> dict:
    report("similarity", 0.0, 0)
    rows = conn.execute(
        "SELECT id, path, size FROM files WHERE scan_id=? AND size >= ?",
        (scan_id, 32 * 1024),
    ).fetchall()
    exclude = {fid for g in exact_groups for fid in g.file_ids}
    groups, stats = neardup.find_near_duplicates(
        [(r["id"], r["path"], r["size"]) for r in rows], exclude_ids=exclude
    )
    updates = [(g.group_id, fid) for g in groups for fid in g.file_ids]
    if updates:
        with transaction(conn):
            conn.executemany("UPDATE files SET near_group=? WHERE id=?", updates)
    stats["potential_human"] = human_bytes(stats.get("potential_bytes", 0))
    return stats


def _cluster(conn, scan_id: int):
    rows = conn.execute("SELECT * FROM files WHERE scan_id=?", (scan_id,)).fetchall()
    features = build_features(rows)
    clusters = cluster.profile(features)
    cluster.persist(conn, scan_id, clusters)
    return clusters


# --- reading a finished scan ----------------------------------------------

def load_dashboard(conn, scan_id: int, settings: Settings | None = None) -> dict:
    """Everything the UI needs, in one round trip."""
    settings = settings or Settings.load()
    scan = conn.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
    if scan is None:
        raise KeyError(f"no scan {scan_id}")

    categories = conn.execute(
        "SELECT category, COUNT(*) AS files, SUM(size) AS bytes, "
        "AVG(COALESCE(cold_score, staleness/100.0)) AS coldness "
        "FROM files WHERE scan_id=? GROUP BY category ORDER BY bytes DESC",
        (scan_id,),
    ).fetchall()

    dup = conn.execute(
        "SELECT COUNT(*) AS copies, COALESCE(SUM(size),0) AS wasted, "
        "COUNT(DISTINCT dup_group) AS groups FROM files "
        "WHERE scan_id=? AND dup_group IS NOT NULL AND dup_keeper=0",
        (scan_id,),
    ).fetchone()

    largest = conn.execute(
        "SELECT path, name, size, category, COALESCE(cold_score, staleness/100.0) AS cold "
        "FROM files WHERE scan_id=? ORDER BY size DESC LIMIT 25",
        (scan_id,),
    ).fetchall()

    reclaimable = conn.execute(
        "SELECT path, name, size, category, COALESCE(cold_score, staleness/100.0) AS cold "
        "FROM files WHERE scan_id=? AND COALESCE(cold_score, staleness/100.0) >= 0.7 "
        "ORDER BY size * COALESCE(cold_score, staleness/100.0) DESC LIMIT 40",
        (scan_id,),
    ).fetchall()

    series = forecast_mod.build_series(conn, scan_id, scan["mountpoint"] or "/", scan["disk_used"])
    model = forecast_mod.fit(series)
    projection = forecast_mod.project(
        series, model, capacity=scan["disk_total"] or 0,
        current_used=scan["disk_used"] or 0, threshold=settings.full_threshold,
    )

    top_dirs = conn.execute(
        "SELECT top_dir, COUNT(*) AS files, SUM(size) AS bytes FROM files "
        "WHERE scan_id=? GROUP BY top_dir ORDER BY bytes DESC LIMIT 15",
        (scan_id,),
    ).fetchall()

    return {
        "scan": dict(scan),
        "options": json.loads(scan["options"] or "{}"),
        "capacity": {
            "total": scan["disk_total"], "used": scan["disk_used"], "free": scan["disk_free"],
            "percent": round(100.0 * (scan["disk_used"] or 0) / (scan["disk_total"] or 1), 1),
            "mountpoint": scan["mountpoint"], "fs_type": scan["fs_type"],
        },
        "categories": [dict(c) for c in categories],
        "top_dirs": [dict(d) for d in top_dirs],
        "duplicates": dict(dup) if dup else {},
        "largest": [dict(r) for r in largest],
        "reclaimable": [dict(r) for r in reclaimable],
        "forecast": {
            "model": projection.model, "source": projection.source,
            "confidence": projection.confidence,
            "days_until_full": projection.days_until_full,
            "full_date": projection.full_date,
            "growth_per_month": projection.growth_per_month,
            "points": projection.points, "history": projection.history,
            "note": projection.note, "summary": projection.summary(),
        },
        "growth": anomaly.analyze(conn, scan_id),
        "recommendations": advisor.load(conn, scan_id),
        "clusters": _load_clusters(conn, scan_id),
        "environment": linuxfs.describe_environment(),
    }


def _load_clusters(conn, scan_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT cluster, COUNT(*) AS files, SUM(size) AS bytes, "
        "AVG(COALESCE(cold_score, staleness/100.0)) AS coldness "
        "FROM files WHERE scan_id=? AND cluster IS NOT NULL GROUP BY cluster ORDER BY bytes DESC",
        (scan_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def latest_scan_id(conn, root: str | None = None) -> int | None:
    if root:
        row = conn.execute(
            "SELECT id FROM scans WHERE root=? AND status='done' ORDER BY started_at DESC LIMIT 1",
            (os.path.abspath(os.path.expanduser(root)),),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id FROM scans WHERE status='done' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    return int(row["id"]) if row else None
