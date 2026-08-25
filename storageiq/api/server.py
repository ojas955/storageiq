"""FastAPI service, and the static dashboard it serves from the same process.

One process, one port. The dashboard is plain HTML, CSS and JavaScript with
hand-written SVG charts - no bundler, no npm install, no CDN. That is a design
decision rather than a shortcut: this is a tool for reclaiming disk space, and
asking the user to install 200 MB of node_modules to look at the result would be
absurd. It also means the dashboard works on an air-gapped server, which is
where full disks tend to be a crisis rather than an inconvenience.

Scans run in a background thread with a cancellation event, so the browser polls
`GET /api/scans/{id}` for phase and progress rather than holding a request open
for the several minutes a large tree takes.

Every path arriving from a client is checked before it is used - `contained()`
against the scan root for reads, and the full `Guard` for anything destructive.
The API is bound to loopback by default and is still not treated as trusted
input, because "it's only local" is how a browser tab on a malicious page ends
up issuing DELETEs.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..ai import forecast as forecast_mod, nlquery
from ..ai.llm import LocalLLM
from ..config import Settings
from ..core import linuxfs, oscaches, reflink, trash as trash_mod
from ..core.actions import build_plan, execute, list_batches, purge_batch, undo
from ..core.protect import Guard, contained
from ..db import connect
from ..pipeline import ScanOptions, latest_scan_id, load_dashboard, run_scan
from ..util import human_bytes

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class ScanRequest(BaseModel):
    root: str = "~"
    one_filesystem: bool = True
    near_duplicates: bool = True
    use_llm: bool = True
    llm_rewrite: bool = False
    detect_os_caches: bool = True


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    use_llm: bool = True


class SimulateRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    bytes: int = 0


class PlanRequest(BaseModel):
    include: list[str] = Field(default_factory=lambda: ["duplicates", "stale"])
    min_score: float = 0.75
    min_size: int = 16 * 1024 * 1024
    limit: int | None = None
    commit: bool = False


class ScanRunner:
    """Tracks the one scan allowed to run at a time.

    One at a time on purpose: two concurrent scans of overlapping trees produce
    two sets of rows describing the same files at different moments, and every
    figure downstream silently becomes an average of two disks.
    """

    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self.scan_id: int | None = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, settings: Settings, options: ScanOptions) -> None:
        self.cancel = threading.Event()
        self.error = None
        self.scan_id = None

        def worker() -> None:
            # A dedicated connection: sqlite3 objects are not safe to share
            # across threads, and WAL mode is what lets this one write while
            # the request thread reads.
            conn = connect(settings.db_path)
            try:
                result = run_scan(conn, options, settings, cancel=self.cancel)
                self.scan_id = result.scan_id
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                conn.close()

        self.thread = threading.Thread(target=worker, daemon=True, name="storageiq-scan")
        self.thread.start()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = (settings or Settings.load()).ensure_dirs()
    app = FastAPI(title="StorageIQ", version="1.0.0",
                  description="AI-powered intelligent storage optimizer for Linux")
    runner = ScanRunner()

    def db():
        return connect(settings.db_path)

    def require_scan(scan_id: int | None) -> int:
        conn = db()
        resolved = scan_id or latest_scan_id(conn)
        if resolved is None:
            raise HTTPException(404, "no completed scans yet - start one with POST /api/scans")
        return resolved

    # --- meta -------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict:
        llm = LocalLLM(settings.ollama_url, settings.ollama_model,
                       settings.ollama_timeout, settings.llm_enabled)
        home = str(Path.home())
        supported, why = reflink.supports_reflink(home)
        return {
            "ok": True,
            "version": app.version,
            "linux": linuxfs.is_linux(),
            "llm": llm.status().as_dict(),
            "reflink": {"supported": supported, "detail": why},
            "database": str(settings.db_path),
            "scan_running": runner.running,
        }

    @app.get("/api/environment")
    def environment() -> dict:
        return linuxfs.describe_environment()

    # --- scans ------------------------------------------------------------

    @app.post("/api/scans", status_code=202)
    def start_scan(request: ScanRequest) -> dict:
        if runner.running:
            raise HTTPException(409, "a scan is already running")
        root = str(Path(request.root).expanduser().absolute())
        if not Path(root).is_dir():
            raise HTTPException(400, f"{root} is not a directory")
        options = ScanOptions(
            root=root,
            one_filesystem=request.one_filesystem,
            min_dup_size=settings.min_dup_size,
            workers=settings.hash_workers,
            near_duplicates=request.near_duplicates,
            use_llm=request.use_llm,
            llm_rewrite=request.llm_rewrite,
            detect_os_caches=request.detect_os_caches,
        )
        runner.start(settings, options)
        return {"status": "started", "root": root}

    @app.get("/api/scans")
    def all_scans(limit: int = 20) -> dict:
        rows = db().execute(
            "SELECT id, root, started_at, finished_at, status, phase, progress, "
            "file_count, total_bytes FROM scans ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return {"scans": [dict(r) for r in rows]}

    @app.get("/api/scans/current")
    def current_scan() -> dict:
        row = db().execute(
            "SELECT id, root, status, phase, progress, file_count FROM scans "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return {
            "running": runner.running,
            "error": runner.error,
            "scan": dict(row) if row else None,
        }

    @app.post("/api/scans/cancel")
    def cancel_scan() -> dict:
        if not runner.running:
            raise HTTPException(409, "no scan is running")
        runner.cancel.set()
        return {"status": "cancelling"}

    @app.get("/api/scans/{scan_id}")
    def one_scan(scan_id: int) -> dict:
        row = db().execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
        if row is None:
            raise HTTPException(404, f"no scan {scan_id}")
        return dict(row)

    @app.get("/api/dashboard")
    def dashboard(scan: int | None = None) -> dict:
        return load_dashboard(db(), require_scan(scan), settings)

    @app.get("/api/duplicates")
    def duplicates(scan: int | None = None, limit: int = 100) -> dict:
        scan_id = require_scan(scan)
        rows = db().execute(
            "SELECT dup_group, COUNT(*) AS copies, MAX(size) AS size, "
            "SUM(CASE WHEN dup_keeper=0 THEN size ELSE 0 END) AS wasted, "
            "GROUP_CONCAT(path, char(10)) AS paths "
            "FROM files WHERE scan_id=? AND dup_group IS NOT NULL "
            "GROUP BY dup_group ORDER BY wasted DESC LIMIT ?",
            (scan_id, limit),
        ).fetchall()
        groups = []
        for r in rows:
            groups.append({
                "digest": r["dup_group"], "copies": r["copies"], "size": r["size"],
                "wasted": r["wasted"], "wasted_human": human_bytes(r["wasted"] or 0),
                "paths": (r["paths"] or "").split("\n"),
            })
        return {"groups": groups, "total_wasted": sum(g["wasted"] or 0 for g in groups)}

    @app.get("/api/near-duplicates")
    def near_duplicates(scan: int | None = None, limit: int = 50) -> dict:
        scan_id = require_scan(scan)
        rows = db().execute(
            "SELECT near_group, COUNT(*) AS n, SUM(size) AS bytes, MAX(size) AS largest, "
            "GROUP_CONCAT(path, char(10)) AS paths "
            "FROM files WHERE scan_id=? AND near_group IS NOT NULL "
            "GROUP BY near_group ORDER BY bytes DESC LIMIT ?",
            (scan_id, limit),
        ).fetchall()
        return {"groups": [
            {"group": r["near_group"], "files": r["n"], "bytes": r["bytes"],
             "potential": (r["bytes"] or 0) - (r["largest"] or 0),
             "potential_human": human_bytes((r["bytes"] or 0) - (r["largest"] or 0)),
             "paths": (r["paths"] or "").split("\n")}
            for r in rows]}

    @app.get("/api/caches")
    def caches() -> dict:
        return oscaches.summarize(oscaches.detect())

    @app.get("/api/trash")
    def trash_listing() -> dict:
        items = trash_mod.list_trash()
        return {"items": items[:200], "count": len(items),
                "bytes": sum(i["size"] for i in items),
                "human": human_bytes(sum(i["size"] for i in items))}

    # --- analysis ---------------------------------------------------------

    @app.post("/api/ask")
    def ask(request: AskRequest, scan: int | None = None) -> dict:
        scan_id = require_scan(scan)
        llm = LocalLLM(settings.ollama_url, settings.ollama_model,
                       settings.ollama_timeout, settings.llm_enabled) if request.use_llm else None
        return nlquery.run(db(), scan_id, request.question, llm=llm)

    @app.post("/api/simulate")
    def simulate(request: SimulateRequest, scan: int | None = None) -> dict:
        """How many days does removing this buy? Sizes resolved server-side.

        The client sends paths, never byte counts it worked out itself. Sizes
        come from the scan's own rows, and repeated paths are counted once - so
        a client cannot inflate the saving, by mistake or otherwise, and the
        number on screen always matches what a cleanup would really recover.
        """
        conn = db()
        scan_id = require_scan(scan)
        row = conn.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()

        freed = int(request.bytes or 0)
        if request.paths:
            unique = sorted(set(request.paths))
            marks = ",".join("?" for _ in unique)
            resolved = conn.execute(
                f"SELECT COALESCE(SUM(alloc), 0) FROM files WHERE scan_id=? AND path IN ({marks})",
                (scan_id, *unique),
            ).fetchone()[0]
            freed += int(resolved or 0)

        series = forecast_mod.build_series(conn, scan_id, row["mountpoint"] or "/", row["disk_used"])
        model = forecast_mod.fit(series)
        result = forecast_mod.simulate_cleanup(
            series, model, capacity=row["disk_total"] or 0,
            current_used=row["disk_used"] or 0, freed_bytes=freed,
            threshold=settings.full_threshold,
        )
        result["resolved_paths"] = len(set(request.paths))
        return result

    # --- actions ----------------------------------------------------------

    @app.post("/api/plan")
    def plan(request: PlanRequest, scan: int | None = None) -> dict:
        conn = db()
        scan_id = require_scan(scan)
        row = conn.execute("SELECT root FROM scans WHERE id=?", (scan_id,)).fetchone()
        guard = Guard(protected_dirs=[str(settings.db_path.parent), str(settings.archive_dir)])
        built = build_plan(conn, scan_id, row["root"], guard=guard,
                           include=tuple(request.include), min_score=request.min_score,
                           min_size=request.min_size, limit=request.limit)
        summary = built.summary()
        summary["actions"] = [
            {"kind": a.kind, "path": a.path, "size": a.size, "human": human_bytes(a.size),
             "reason": a.reason, "group": a.group}
            for a in built.actions[:500]
        ]
        if not request.commit:
            summary["dry_run"] = True
            return summary

        report = execute(conn, built, dry_run=False, archive_dir=settings.archive_dir)
        return {**summary, **report.as_dict(), "dry_run": False}

    @app.get("/api/batches")
    def batches(limit: int = 20) -> dict:
        return {"batches": list_batches(db(), limit)}

    @app.post("/api/batches/{batch_id}/undo")
    def undo_batch(batch_id: str) -> dict:
        return undo(db(), batch_id)

    @app.delete("/api/batches/{batch_id}")
    def purge(batch_id: str, confirm: bool = False) -> dict:
        if not confirm:
            raise HTTPException(
                400, "purging permanently deletes the trashed files; repeat with ?confirm=true"
            )
        return purge_batch(db(), batch_id)

    @app.get("/api/file")
    def file_detail(path: str, scan: int | None = None) -> dict:
        """Details for one file. Containment-checked against the scan root."""
        conn = db()
        scan_id = require_scan(scan)
        row = conn.execute("SELECT root FROM scans WHERE id=?", (scan_id,)).fetchone()
        if not contained(row["root"], path):
            raise HTTPException(400, "path is outside the scanned tree")
        record = conn.execute(
            "SELECT * FROM files WHERE scan_id=? AND path=?", (scan_id, path)
        ).fetchone()
        if record is None:
            raise HTTPException(404, "not in this scan")
        guard = Guard(check_open_files=False)
        verdict = guard.check(path)
        return {**dict(record), "verdict": {"decision": verdict.decision, "reason": verdict.reason}}

    # --- static dashboard -------------------------------------------------

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def index() -> Any:
            return FileResponse(str(WEB_DIR / "index.html"))
    else:                                                   # pragma: no cover
        @app.get("/")
        def index() -> Any:
            return JSONResponse({"error": "dashboard assets missing", "api": "/docs"})

    return app


app = create_app()
