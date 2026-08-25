#!/usr/bin/env python3
"""Render the architecture diagram to PNG.

Generated rather than drawn by hand so it cannot drift from the code: the module
names below are the module names that exist, and regenerating after a rename is
one command.

    python scripts/make_architecture.py --out docs/architecture.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#16202a"
MUTED = "#5b6b7c"
ACCENT = "#12805e"
ACCENT_BG = "#e7f5ef"
BLUE = "#1f6fb2"
BLUE_BG = "#e8f1f9"
AMBER = "#a8700c"
AMBER_BG = "#fdf3e0"
VIOLET = "#6b4fbb"
VIOLET_BG = "#efeafb"
SLATE_BG = "#f0f3f6"
BORDER = "#c9d3dc"


# The axes are 132 x 94 units across 13.2 x 9.4 inches, i.e. exactly 10 units
# per inch. A 10 pt line of text is about 14 pt tall, which is 0.19 in, which is
# 1.9 units - so every vertical offset below is expressed in those units. The
# first version of this used fractional offsets (0.30, 0.245) as if the axes
# were in inches, and every label in every box stacked on the same baseline.
UNITS_PER_INCH = 10.0
TITLE_DROP = 1.9          # box top to title baseline
ITEM_TOP = 4.3            # box top to the first item baseline
ITEM_STEP = 2.15          # baseline to baseline


def box(ax, x, y, w, h, title, items=(), *, edge=BORDER, face="white",
        title_colour=INK, title_size=10.5, item_size=8.2, dashed=False,
        radius=0.5, align="center"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=1.2, edgecolor=edge, facecolor=face,
        linestyle=(0, (4, 3)) if dashed else "solid", zorder=2,
    ))
    ax.text(x + w / 2, y + h - TITLE_DROP, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=title_colour, zorder=3)

    left = align == "left"
    text_x = x + 1.6 if left else x + w / 2
    for index, item in enumerate(items):
        ax.text(text_x, y + h - ITEM_TOP - index * ITEM_STEP, item,
                ha="left" if left else "center", va="center",
                fontsize=item_size, color=MUTED, zorder=3,
                family="DejaVu Sans Mono" if left else None)


def caption(ax, x, y, w, text, *, size=7.2, colour=MUTED):
    """Multi-line centred caption inside a small box, below its title."""
    ax.text(x + w / 2, y, text, ha="center", va="top", fontsize=size,
            color=colour, linespacing=1.6, zorder=3)


def arrow(ax, start, end, colour=MUTED, style="-|>", lw=1.3, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=11, linewidth=lw,
        color=colour, zorder=4, shrinkA=2, shrinkB=2,
        linestyle=(0, (3, 3)) if dashed else "solid",
        connectionstyle=f"arc3,rad={rad}",
    ))


def build(out_path: Path, dpi: int = 150) -> Path:
    fig, ax = plt.subplots(figsize=(13.2, 9.4))
    ax.set_xlim(0, 132)
    ax.set_ylim(0, 94)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # --- title -----------------------------------------------------------
    ax.text(2, 90.6, "StorageIQ", fontsize=20, fontweight="bold", color=INK, va="center")
    ax.text(23, 90.4, "AI-Powered Intelligent Storage Optimizer for Linux",
            fontsize=11, color=MUTED, va="center")
    ax.text(130, 91.4, "Everything runs on the machine being analysed.", fontsize=8.4,
            color=ACCENT, ha="right", va="center")
    ax.text(130, 89.2, "No network, no accounts, no telemetry.", fontsize=8.4,
            color=ACCENT, ha="right", va="center")
    ax.plot([2, 130], [87.4, 87.4], color=BORDER, linewidth=1.1)

    # --- 1. interfaces ---------------------------------------------------
    ax.text(2, 85.4, "INTERFACES", fontsize=8.2, color=MUTED, fontweight="bold", va="center")
    box(ax, 2, 75.4, 40, 8.2, "Command line  ·  storageiq",
        ("scan · report · ask · plan · clean · undo",
         "purge · caches · trash · doctor · agent"),
        edge=BLUE, face=BLUE_BG, title_colour=BLUE, item_size=8.0)
    box(ax, 46, 75.4, 40, 8.2, "Web dashboard  ·  serve",
        ("hand-written HTML / CSS / SVG",
         "no bundler, no npm, no CDN"),
        edge=BLUE, face=BLUE_BG, title_colour=BLUE, item_size=8.0)
    box(ax, 90, 75.4, 40, 8.2, "REST API  ·  FastAPI",
        ("/scans /dashboard /ask /simulate",
         "/plan /batches /caches /health"),
        edge=BLUE, face=BLUE_BG, title_colour=BLUE, item_size=8.0)

    # --- 2. orchestration ------------------------------------------------
    box(ax, 2, 67.8, 128, 6.0, "Orchestration  ·  pipeline.py", (
        "walking → hashing → similarity → scoring → learning → profiling → forecasting → advising"
        "   ·   each phase persists before the next; a failing analytic degrades the scan rather than losing it",
    ), edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, item_size=7.4)
    for x in (22, 66, 110):
        arrow(ax, (x, 75.4), (x, 73.8), colour=BLUE)

    # --- 3. the two engines ----------------------------------------------
    ax.text(2, 65.9, "ANALYSIS", fontsize=8.2, color=MUTED, fontweight="bold", va="center")
    box(ax, 2, 40.6, 62.5, 23.4, "AI / ML layer  ·  storageiq.ai", (
        "staleness     per-category horizons, weighted by atime policy",
        "coldpredict   HistGradientBoosting, labels from an elapsed",
        "              90-day window; leakage-guarded, refuses < AUC 0.60",
        "forecast      linear / damped / quadratic by holdout backtest;",
        "              history reconstructed from one scan, then anchored",
        "anomaly       growth per month per folder, IsolationForest + MAD",
        "cluster       KMeans profiles named from centroid rank",
        "advisor       rules own every number; model may only rephrase",
        "nlquery       English → validated filter → parameterised SQL",
    ), edge=VIOLET, face=VIOLET_BG, title_colour=VIOLET, item_size=7.6, align="left")

    box(ax, 67.5, 40.6, 62.5, 23.4, "Core engine  ·  storageiq.core", (
        "scanner       os.scandir, metadata only; apparent vs allocated",
        "hashing       BLAKE2b-128 + byte-for-byte pre-flight",
        "duplicates    hard links → size → quick digest → full digest",
        "neardup       dHash photos + SimHash documents, exact all-pairs",
        "reflink       FICLONE dedup — capability probed, never assumed",
        "trash         freedesktop.org spec; the desktop's Restore works",
        "archive       tar.zst, verified by read-back before release",
        "oscaches      apt · dnf · pacman · journald · docker · snap",
        "protect       the deny-list      actions   undo journal",
    ), edge=ACCENT, face="white", title_colour=ACCENT, item_size=7.6, align="left")

    arrow(ax, (33, 67.8), (33, 64.0), colour=VIOLET)
    arrow(ax, (99, 67.8), (99, 64.0), colour=ACCENT)
    arrow(ax, (64.5, 52), (67.5, 52), colour=MUTED, style="<|-|>")

    # --- 4. storage ------------------------------------------------------
    box(ax, 2, 30.4, 84, 8.0, "State  ·  SQLite (stdlib sqlite3, WAL, no ORM)", (
        "scans · files · snapshots · access_events · actions · batches · recommendations",
        "user-inspectable:  sqlite3 ~/.local/state/storageiq/state.db",
    ), edge=BORDER, face=SLATE_BG, item_size=7.8)
    box(ax, 90, 30.4, 40, 8.0, "Local model  ·  Ollama (optional)", (
        "loopback only · paths, sizes, timestamps",
        "never file contents · any failure → rules",
    ), edge=AMBER, face=AMBER_BG, title_colour=AMBER, dashed=True, item_size=7.6)

    arrow(ax, (44, 40.6), (44, 38.4), colour=MUTED)
    arrow(ax, (110, 40.6), (110, 38.4), colour=AMBER, dashed=True)

    # --- 5. the kernel ---------------------------------------------------
    ax.text(2, 29.2, "LINUX KERNEL INTEGRATION — the part that cannot be written portably",
            fontsize=8.2, color=MUTED, fontweight="bold", va="center")
    kernel = [
        ("/proc/mounts", "mount table and\nper-mount options"),
        ("atime policy", "relatime / noatime →\na confidence weight"),
        ("statvfs", "f_bavail vs f_bfree:\next4's 5% reservation"),
        ("/sys/block", "rotational → clamp\nhash threads to 2"),
        ("ioctl FICLONE", "share extents: bytes\nback, paths still work"),
        ("inotify", "real access events —\nrelatime makes\natime a lie"),
        ("/proc/*/fd", "never touch a file a\nlive process holds"),
        ("systemd units", "daily snapshots,\nPersistent=true"),
    ]
    width = 15.4
    for index, (title, detail) in enumerate(kernel):
        x = 2 + index * (width + 0.55)
        box(ax, x, 15.4, width, 11.4, title, (), edge=AMBER, face=AMBER_BG,
            title_colour=AMBER, title_size=8.4, radius=0.4)
        caption(ax, x, 22.4, width, detail.replace("\\n", "\n"), size=6.9)
    arrow(ax, (44, 30.4), (44, 26.8), colour=AMBER)
    arrow(ax, (110, 30.4), (110, 26.8), colour=AMBER)

    # --- 6. safety chain -------------------------------------------------
    ax.text(2, 13.0, "SAFETY — four independent layers, applied in this order",
            fontsize=8.2, color=MUTED, fontweight="bold", va="center")
    chain = [
        ("1.  Dry run by default",
         "--commit is required. The safe\nmode is the one you get by\nforgetting the flag."),
        ("2.  The deny-list",
         "OS trees · credentials · VCS\ninternals · setuid · open fds.\nRuns after all the scoring."),
        ("3.  Reversible action",
         "XDG trash plus an undo journal\nwritten before the action,\nnot after it."),
        ("4.  Honest accounting",
         "staged ≠ freed, and both are\ncross-checked against statvfs\nbefore and after."),
    ]
    width = 31.3
    for index, (title, detail) in enumerate(chain):
        x = 2 + index * (width + 0.9)
        box(ax, x, 1.8, width, 9.0, title, (), edge=ACCENT, face=ACCENT_BG,
            title_colour=ACCENT, title_size=9.0, radius=0.4)
        caption(ax, x, 7.5, width, detail.replace("\\n", "\n"), size=7.3)
        if index < len(chain) - 1:
            arrow(ax, (x + width, 6.3), (x + width + 0.9, 6.3), colour=ACCENT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2,
                facecolor="white")
    plt.close(fig)
    _shrink(out_path)
    return out_path


def _shrink(path: Path, limit_kb: int = 300) -> None:
    """Quantise to a palette so the file fits a submission size limit.

    The diagram uses about a dozen colours plus antialiasing, so an adaptive
    256-colour palette is visually indistinguishable from the 24-bit render and
    roughly a third of the size. Reducing DPI instead would cost real legibility
    on the small type, which is the part a reader actually needs.
    """
    try:
        from PIL import Image
    except ImportError:
        return
    if path.stat().st_size <= limit_kb * 1024:
        return
    for colours in (256, 128, 64):
        with Image.open(path) as image:
            image.convert("RGB").quantize(colors=colours, method=Image.MEDIANCUT).save(
                path, optimize=True)
        if path.stat().st_size <= limit_kb * 1024:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/architecture.png")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    path = build(Path(args.out), args.dpi)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
