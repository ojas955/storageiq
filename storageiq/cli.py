"""Command line interface.

The CLI is the primary interface, not a wrapper around the web dashboard. A
storage tool gets used over SSH on a server with no browser at least as often as
it gets used on a desktop, and `storageiq scan /var && storageiq plan` has to be
a complete workflow on its own.

Two conventions run through every subcommand:

* **Nothing destructive happens without `--commit`.** `clean` prints exactly
  what it would do and exits. This is the opposite of the usual `--dry-run`
  flag, and deliberately so: the safe mode is the one you get by forgetting.
* **Staged and freed are always reported separately**, because moving files to
  the trash does not give the disk back and saying otherwise is the single most
  common lie in this category of tool.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

from . import __version__
from .config import Settings
from .db import connect
from .util import human_bytes, human_duration

try:
    from rich.console import Console
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from rich.table import Table
    RICH = True
except ImportError:                                   # pragma: no cover
    RICH = False
    Console = None                                    # type: ignore[assignment]


class Out:
    """Thin console wrapper so the CLI degrades to plain print without rich."""

    def __init__(self) -> None:
        self.console = Console() if RICH else None

    def print(self, *args, **kwargs) -> None:
        if self.console:
            self.console.print(*args, **kwargs)
        else:
            print(*[_strip(a) for a in args])

    def rule(self, text: str) -> None:
        if self.console:
            self.console.rule(f"[bold]{text}")
        else:
            print(f"\n== {text} ==")

    def table(self, title: str, columns: list[str], rows: list[list[str]],
              styles: list[str] | None = None) -> None:
        if not rows:
            self.print(f"[dim]{title}: nothing to show[/dim]")
            return
        if self.console:
            table = Table(title=title, header_style="bold cyan", title_justify="left")
            for index, column in enumerate(columns):
                table.add_column(column, style=(styles[index] if styles else None),
                                 justify="right" if index and column.endswith(("size", "bytes", "files", "%")) else "left")
            for row in rows:
                table.add_row(*[str(c) for c in row])
            self.console.print(table)
        else:
            print(f"\n{title}")
            print(" | ".join(columns))
            for row in rows:
                print(" | ".join(str(c) for c in row))


def _strip(value) -> str:
    import re
    return re.sub(r"\[/?[a-z0-9 #_]+\]", "", str(value))


PRIORITY_STYLE = {"critical": "bold red", "high": "yellow", "medium": "cyan", "low": "dim"}


# --- commands --------------------------------------------------------------

def cmd_scan(args, settings: Settings, out: Out) -> int:
    from .pipeline import ScanOptions, run_scan

    root = os.path.abspath(os.path.expanduser(args.path))
    out.print(f"[bold]Scanning[/bold] {root}")
    conn = connect(settings.db_path)
    cancel = threading.Event()

    options = ScanOptions(
        root=root,
        one_filesystem=not args.cross_filesystems,
        min_dup_size=args.min_dup_size or settings.min_dup_size,
        workers=args.workers or settings.hash_workers,
        near_duplicates=not args.no_similarity,
        use_llm=not args.no_llm,
        llm_rewrite=args.llm_rewrite,
        detect_os_caches=not args.no_caches,
    )

    started = time.time()
    if RICH and not args.quiet:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TextColumn("{task.fields[detail]}"), TimeElapsedColumn(),
                      console=out.console) as progress:
            task = progress.add_task("starting", total=100, detail="")

            def report(phase: str, fraction: float, count: int) -> None:
                progress.update(task, description=phase,
                                completed=min(100, int(fraction * 100)),
                                detail=f"{count:,} files")
            result = run_scan(conn, options, settings, cancel=cancel, progress=report)
    else:
        result = run_scan(conn, options, settings, cancel=cancel)

    elapsed = time.time() - started
    walk = result.stats.get("walk", {})
    out.print(f"\n[green]Scanned[/green] {walk.get('files', 0):,} files "
              f"({human_bytes(walk.get('allocated_bytes', 0))}) in {elapsed:.1f}s "
              f"- scan id [bold]{result.scan_id}[/bold]")
    for warning in result.warnings:
        out.print(f"  [yellow]warning:[/yellow] {warning}")

    _print_summary(conn, result.scan_id, settings, out)
    return 0


def _print_summary(conn, scan_id: int, settings: Settings, out: Out) -> None:
    from .ai import advisor
    from .pipeline import load_dashboard

    data = load_dashboard(conn, scan_id, settings)
    capacity = data["capacity"]
    forecast = data["forecast"]

    out.rule("Capacity")
    out.print(f"{capacity['mountpoint']} ({capacity['fs_type']}): "
              f"{human_bytes(capacity['used'])} used of {human_bytes(capacity['total'])} "
              f"({capacity['percent']}%), {human_bytes(capacity['free'])} free")
    out.print(f"Forecast: {forecast['summary']}  "
              f"[dim]({forecast['model']} model, {forecast['source']} history, "
              f"{forecast['confidence']} confidence)[/dim]")

    out.rule("What is taking the space")
    out.table("By category", ["Category", "Files", "Size", "Avg coldness"],
              [[c["category"], f"{c['files']:,}", human_bytes(c["bytes"] or 0),
                f"{(c['coldness'] or 0) * 100:.0f}%"] for c in data["categories"][:10]])

    out.rule("Recommendations")
    recommendations = advisor.load(conn, scan_id)
    if not recommendations:
        out.print("[dim]nothing to recommend - this tree looks tidy[/dim]")
    for r in recommendations[:8]:
        style = PRIORITY_STYLE.get(r["priority"], "")
        out.print(f"\n[{style}]{r['priority'].upper():8}[/{style}] [bold]{r['title']}[/bold]")
        out.print(f"         {r['body']}")
        if r["command"]:
            out.print(f"         [cyan]$ {r['command']}[/cyan]")
        if r["source"] == "llm":
            out.print("         [dim](explanation rephrased by local model)[/dim]")


def cmd_report(args, settings: Settings, out: Out) -> int:
    from .pipeline import latest_scan_id
    conn = connect(settings.db_path)
    scan_id = args.scan or latest_scan_id(conn, args.path)
    if scan_id is None:
        out.print("[red]no completed scans yet[/red] - run `storageiq scan ~`")
        return 1
    _print_summary(conn, scan_id, settings, out)
    return 0


def cmd_ask(args, settings: Settings, out: Out) -> int:
    from .ai.llm import LocalLLM
    from .ai import nlquery
    from .pipeline import latest_scan_id

    conn = connect(settings.db_path)
    scan_id = args.scan or latest_scan_id(conn)
    if scan_id is None:
        out.print("[red]no completed scans yet[/red] - run `storageiq scan ~`")
        return 1

    llm = None if args.no_llm else LocalLLM(settings.ollama_url, settings.ollama_model,
                                            settings.ollama_timeout, settings.llm_enabled)
    answer = nlquery.run(conn, scan_id, " ".join(args.question), llm=llm)

    out.print(f"[dim]understood as:[/dim] {answer['interpretation']} "
              f"[dim]({answer['source']})[/dim]")
    out.table(f"{answer['count']} files, {answer['total_human']}",
              ["Size", "Cold", "Path"],
              [[human_bytes(r["size"]), f"{(r['cold_score'] or r['staleness'] / 100 or 0) * 100:.0f}%",
                _shorten(r["path"])] for r in answer["results"][:args.limit]])
    return 0


def _shorten(path: str, width: int = 74) -> str:
    home = os.path.expanduser("~")
    if path.startswith(home):
        path = "~" + path[len(home):]
    if len(path) <= width:
        return path
    head, tail = path[: width // 3], path[-(width - width // 3 - 3):]
    return f"{head}...{tail}"


def cmd_plan(args, settings: Settings, out: Out) -> int:
    return _plan_or_clean(args, settings, out, commit=False)


def cmd_clean(args, settings: Settings, out: Out) -> int:
    return _plan_or_clean(args, settings, out, commit=args.commit)


def _plan_or_clean(args, settings: Settings, out: Out, commit: bool) -> int:
    from .core.actions import build_plan, execute
    from .core.protect import Guard
    from .pipeline import latest_scan_id

    conn = connect(settings.db_path)
    scan_id = args.scan or latest_scan_id(conn)
    if scan_id is None:
        out.print("[red]no completed scans yet[/red] - run `storageiq scan ~`")
        return 1
    scan = conn.execute("SELECT root FROM scans WHERE id=?", (scan_id,)).fetchone()

    include = []
    if args.duplicates or not (args.duplicates or args.stale):
        include.append("duplicates")
    if args.stale or not (args.duplicates or args.stale):
        include.append("stale")

    guard = Guard(protected_dirs=[str(settings.db_path.parent), str(settings.archive_dir)])
    plan = build_plan(conn, scan_id, scan["root"], guard=guard, include=tuple(include),
                      min_score=args.min_score, min_size=args.min_size, limit=args.limit)
    summary = plan.summary()

    out.rule(f"Cleanup plan {plan.batch_id}")
    out.table("Planned actions", ["Kind", "Size", "Reason", "Path"],
              [[a.kind, human_bytes(a.size), a.reason[:44], _shorten(a.path, 52)]
               for a in plan.actions[:args.show]])
    if len(plan.actions) > args.show:
        out.print(f"[dim]... and {len(plan.actions) - args.show:,} more[/dim]")

    out.print(f"\n[bold]{len(plan.actions):,} files[/bold] - "
              f"{summary['staged_human']} would move to the trash, "
              f"{summary['freed_human']} freed immediately")
    if plan.refused:
        out.print(f"[yellow]{len(plan.refused)} refused by the safety guard[/yellow]")
        for refusal in summary["refusals"][:5]:
            out.print(f"  [dim]{_shorten(refusal['path'], 50)} - {refusal['reason']}[/dim]")

    if not commit:
        out.print("\n[dim]This was a plan. Re-run with `storageiq clean --commit` to carry it out.[/dim]")
        return 0

    report = execute(conn, plan, dry_run=False, archive_dir=settings.archive_dir)
    out.print(f"\n[green]Done.[/green] {report.succeeded} succeeded, {report.failed} failed")
    out.print(f"Staged in trash: {human_bytes(report.staged_bytes)}  |  "
              f"Freed now: {human_bytes(report.freed_bytes)}  |  "
              f"Filesystem reports: {human_bytes(report.measured_free_delta)}")
    for note in report.notes:
        out.print(f"  [dim]{note}[/dim]")
    for error in report.errors[:5]:
        out.print(f"  [red]{_shorten(error['path'], 50)}: {error['error']}[/red]")
    return 0 if report.failed == 0 else 2


def cmd_batches(args, settings: Settings, out: Out) -> int:
    from .core.actions import list_batches
    conn = connect(settings.db_path)
    rows = list_batches(conn, args.limit)
    out.table("Cleanup batches", ["Batch", "When", "State", "Files", "Size", "Freed"],
              [[b["id"], time.strftime("%Y-%m-%d %H:%M", time.localtime(b["created_at"])),
                b["state"], f"{b['file_count']:,}", human_bytes(b["bytes"] or 0),
                human_bytes(b["reclaimed"] or 0)] for b in rows])
    return 0


def cmd_undo(args, settings: Settings, out: Out) -> int:
    from .core.actions import undo
    conn = connect(settings.db_path)
    result = undo(conn, args.batch)
    out.print(f"restored {result['restored']} files from batch {args.batch}")
    if result.get("reflinks_left_in_place"):
        out.print(f"[dim]{result['reflinks_left_in_place']} reflinks left in place - "
                  f"those files still exist unchanged at their original paths[/dim]")
    for failure in result.get("failed", [])[:10]:
        out.print(f"  [red]{_shorten(failure['path'], 50)}: {failure['error']}[/red]")
    return 0


def cmd_purge(args, settings: Settings, out: Out) -> int:
    from .core.actions import purge_batch
    conn = connect(settings.db_path)
    if not args.yes:
        out.print(f"[yellow]This permanently deletes the trashed files in batch {args.batch}.[/yellow]")
        out.print("Re-run with --yes to confirm.")
        return 1
    result = purge_batch(conn, args.batch)
    out.print(f"[green]Freed {result['freed_human']}[/green] from batch {args.batch}")
    return 0


def cmd_caches(args, settings: Settings, out: Out) -> int:
    from .core import oscaches
    findings = oscaches.detect()
    out.table("Reclaimable OS and user caches",
              ["Size", "What", "Safety", "How to reclaim"],
              [[f.human, f.title, f.safety, f.command] for f in findings])
    summary = oscaches.summarize(findings)
    out.print(f"\nTotal {human_bytes(summary['total_bytes'])} - "
              f"{human_bytes(summary['system_bytes'])} system, "
              f"{human_bytes(summary['user_bytes'])} user-owned")
    if not findings:
        out.print("[dim]none found (this detector is Linux-specific)[/dim]")
    return 0


def cmd_doctor(args, settings: Settings, out: Out) -> int:
    """Report what this machine supports, and what that costs in accuracy."""
    from .ai.llm import LocalLLM
    from .core import linuxfs, reflink

    out.rule("Environment")
    environment = linuxfs.describe_environment()
    out.print(f"System: {environment['system']} {environment['kernel']}")
    if not environment["linux"]:
        out.print("[yellow]Not Linux.[/yellow] The kernel-level features - /proc/mounts, "
                  "atime policy, reflink, inotify, OS cache detection - are inactive here.")

    rows = []
    for mount in environment["mounts"][:12]:
        rows.append([mount["mountpoint"], mount["fstype"], mount["atime_policy"],
                     f"{mount['atime_confidence']:.2f}",
                     "yes" if mount["supports_reflink"] else "no",
                     {True: "hdd", False: "ssd", None: "?"}[mount["rotational"]]])
    out.table("Mounts", ["Mount", "FS", "atime", "trust", "reflink?", "device"], rows)

    target = os.path.expanduser(args.path or "~")
    supported, why = reflink.supports_reflink(target)
    out.print(f"\nReflink at {target}: "
              + ("[green]supported[/green]" if supported else f"[yellow]unavailable[/yellow] ({why})"))

    status = LocalLLM(settings.ollama_url, settings.ollama_model,
                      settings.ollama_timeout, settings.llm_enabled).status()
    out.print("Local model: " + ("[green]" + status.reason + "[/green]" if status.available
                                 else f"[yellow]{status.reason}[/yellow]"
                                      + (f" - fix: {status.fix}" if status.fix else "")))
    out.print(f"State database: {settings.db_path}")
    out.print(f"Archives: {settings.archive_dir}")

    mount = linuxfs.mount_for_path(target)
    if mount and mount.atime_policy == "noatime":
        out.print("\n[yellow]This mount is noatime[/yellow], so read access is not recorded at all. "
                  "Staleness falls back to modification time and the cold-prediction model will "
                  "refuse to train. Run `storageiq agent --install` to collect real access "
                  "telemetry instead.")
    return 0


def cmd_serve(args, settings: Settings, out: Out) -> int:
    try:
        import uvicorn
    except ImportError:
        out.print("[red]uvicorn is not installed[/red] - pip install 'storageiq[dev]'")
        return 1
    from .api.server import create_app

    out.print(f"[bold]StorageIQ[/bold] dashboard on http://{args.host}:{args.port}")
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_agent(args, settings: Settings, out: Out) -> int:
    from .agent import install_units, run_once, watch
    if args.install:
        paths = install_units()
        out.print("[green]installed[/green] systemd user units:")
        for path in paths:
            out.print(f"  {path}")
        out.print("\nEnable them with:\n"
                  "  systemctl --user daemon-reload\n"
                  "  systemctl --user enable --now storageiq-snapshot.timer\n"
                  "  systemctl --user enable --now storageiq-watch.service")
        return 0
    if args.watch:
        out.print(f"[bold]Watching[/bold] {args.path} for access events (Ctrl-C to stop)")
        return watch(settings, args.path)
    count = run_once(settings)
    out.print(f"recorded capacity snapshots for {count} mounts")
    return 0


def cmd_trash(args, settings: Settings, out: Out) -> int:
    from .core import trash
    items = trash.list_trash()
    out.table("Desktop trash (freedesktop.org)", ["Size", "Age", "Name", "Came from"],
              [[human_bytes(i["size"]), human_duration(i["age_days"]), i["name"],
                _shorten(i["original_path"] or "?", 46)] for i in items[:args.limit]])
    total = sum(i["size"] for i in items)
    out.print(f"\n{len(items)} items, {human_bytes(total)} still occupying the disk")
    return 0


# --- argument parsing ------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="storageiq",
        description="AI-powered intelligent storage optimizer for Linux",
    )
    parser.add_argument("--version", action="version", version=f"storageiq {__version__}")
    parser.add_argument("--db", help="override the state database path")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="walk a directory and analyse it")
    scan.add_argument("path", nargs="?", default="~")
    scan.add_argument("--cross-filesystems", action="store_true",
                      help="descend into other mounts (off by default)")
    scan.add_argument("--min-dup-size", type=int, help="smallest file considered for duplicates")
    scan.add_argument("--workers", type=int, help="hashing threads (auto-clamped for spinning disks)")
    scan.add_argument("--no-similarity", action="store_true", help="skip near-duplicate detection")
    scan.add_argument("--no-llm", action="store_true", help="do not contact the local model at all")
    scan.add_argument("--llm-rewrite", action="store_true",
                      help="let the local model restate findings (off by default: see advisor.polish)")
    scan.add_argument("--no-caches", action="store_true", help="skip OS cache detection")
    scan.add_argument("--quiet", action="store_true")
    scan.set_defaults(func=cmd_scan)

    report = sub.add_parser("report", help="show the last scan's findings")
    report.add_argument("path", nargs="?")
    report.add_argument("--scan", type=int)
    report.set_defaults(func=cmd_report)

    ask = sub.add_parser("ask", help='ask in English: storageiq ask "big videos I never watch"')
    ask.add_argument("question", nargs="+")
    ask.add_argument("--scan", type=int)
    ask.add_argument("--limit", type=int, default=20)
    ask.add_argument("--no-llm", action="store_true")
    ask.set_defaults(func=cmd_ask)

    for name, func, helptext in (("plan", cmd_plan, "show what a cleanup would do"),
                                 ("clean", cmd_clean, "carry out a cleanup (needs --commit)")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--scan", type=int)
        p.add_argument("--duplicates", action="store_true", help="duplicates only")
        p.add_argument("--stale", action="store_true", help="cold files only")
        p.add_argument("--min-score", type=float, default=0.75, help="coldness threshold 0-1")
        p.add_argument("--min-size", type=int, default=16 * 1024 * 1024)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--show", type=int, default=20, help="rows to print")
        if name == "clean":
            p.add_argument("--commit", action="store_true",
                           help="actually do it; without this nothing is touched")
        p.set_defaults(func=func)

    batches = sub.add_parser("batches", help="list past cleanup batches")
    batches.add_argument("--limit", type=int, default=20)
    batches.set_defaults(func=cmd_batches)

    undo_parser = sub.add_parser("undo", help="restore a batch from the trash")
    undo_parser.add_argument("batch")
    undo_parser.set_defaults(func=cmd_undo)

    purge = sub.add_parser("purge", help="permanently delete a batch's trashed files")
    purge.add_argument("--batch", required=True)
    purge.add_argument("--yes", action="store_true")
    purge.set_defaults(func=cmd_purge)

    caches = sub.add_parser("caches", help="find reclaimable OS and user caches")
    caches.set_defaults(func=cmd_caches)

    trash_parser = sub.add_parser("trash", help="list the desktop trash")
    trash_parser.add_argument("--limit", type=int, default=25)
    trash_parser.set_defaults(func=cmd_trash)

    doctor = sub.add_parser("doctor", help="what this machine supports, and what it costs")
    doctor.add_argument("path", nargs="?")
    doctor.set_defaults(func=cmd_doctor)

    serve = sub.add_parser("serve", help="run the web dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=cmd_serve)

    agent = sub.add_parser("agent", help="capacity snapshots and access telemetry")
    agent.add_argument("--install", action="store_true", help="write systemd user units")
    agent.add_argument("--watch", action="store_true", help="run the inotify watcher in the foreground")
    agent.add_argument("--path", default="~")
    agent.set_defaults(func=cmd_agent)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.load()
    if getattr(args, "db", None):
        from pathlib import Path
        settings.db_path = Path(args.db)
    settings.ensure_dirs()

    out = Out()
    try:
        return args.func(args, settings, out)
    except KeyboardInterrupt:
        out.print("\n[yellow]interrupted[/yellow]")
        return 130
    except (NotADirectoryError, FileNotFoundError, PermissionError) as exc:
        out.print(f"[red]{exc}[/red]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
