#!/usr/bin/env python3
"""Render the submission deck to a compact vector PDF.

Vector text rather than rendered slides, so the whole deck stays well inside a
300 KB submission limit while remaining sharp at any zoom.

    python scripts/make_deck.py --out docs/StorageIQ.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

W, H = 13.333, 7.5
INK = "#16202a"
MUTED = "#54657a"
ACCENT = "#12805e"
ACCENT_BG = "#e7f5ef"
BLUE = "#1f6fb2"
BLUE_BG = "#e8f1f9"
AMBER = "#a8700c"
AMBER_BG = "#fdf3e0"
RED = "#b3363c"
RED_BG = "#fdecec"
BORDER = "#c9d3dc"
MONO = "DejaVu Sans Mono"


def slide(pdf, *, title=None, kicker=None, footer=True, page=None):
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    if kicker:
        ax.text(6, 90.5, kicker.upper(), fontsize=9.5, color=ACCENT,
                fontweight="bold", va="center")
    if title:
        ax.text(6, 84.2, title, fontsize=25, color=INK, fontweight="bold", va="center")
        ax.plot([6, 94], [78.6, 78.6], color=BORDER, linewidth=1.0)
    if footer:
        ax.text(6, 4, "StorageIQ  ·  AI-Powered Intelligent Storage Optimizer for Linux",
                fontsize=8, color=MUTED, va="center")
        if page:
            ax.text(94, 4, page, fontsize=8, color=MUTED, va="center", ha="right")
    return fig, ax


TITLE_DROP = 3.4      # card top to title baseline
BODY_TOP = 8.0        # card top to first body baseline
BODY_STEP = 3.9       # baseline to baseline
BODY_PAD = 3.2        # last baseline to card bottom

# Usable vertical band on a titled slide: the rule sits at 78.6 and the footer
# at 4, so content lives between roughly 74 and 8. Rows are chained downward
# from the top of that band, and every slide's content is trimmed to fit it -
# auto-sizing cards solved overlap between cards, not overflow off the page.
CONTENT_TOP = 74.0
CONTENT_BOTTOM = 8.0


def card_height(lines, *, minimum=0.0):
    """Height a card needs for its content.

    Sizing cards by eye is what put the last line of half the slides outside
    the box border. The height is derived from the line count instead, and the
    caller's value is treated as a minimum rather than the answer.
    """
    if not lines:
        return max(minimum, TITLE_DROP + BODY_PAD)
    needed = BODY_TOP + (len(lines) - 1) * BODY_STEP + BODY_PAD
    return max(minimum, needed)


def card(ax, x, y, w, h, title, lines, *, edge=BORDER, face="white",
         title_colour=INK, title_size=12, body_size=9.4, mono=False, radius=0.9):
    # Grow downward from a fixed top edge, so a card that needs more room does
    # not shift the row it is aligned with.
    top = y + h
    h = card_height(lines, minimum=h)
    y = top - h

    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=1.2, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + 2.2, top - TITLE_DROP, title, fontsize=title_size, color=title_colour,
            fontweight="bold", va="center", zorder=3)
    for index, line in enumerate(lines):
        ax.text(x + 2.2, top - BODY_TOP - index * BODY_STEP, line, fontsize=body_size,
                color=MUTED, va="center", zorder=3,
                family=MONO if mono else None)
    return y


def row(ax, top, specs, *, gap=4.0):
    """Draw cards side by side from a shared top edge; return the lowest bottom.

    Rows are chained through this rather than positioned at fixed y values.
    Once cards auto-size to their content, a fixed layout means any card that
    grows overlaps the row beneath it - which is precisely what the first
    version of this deck did on five of its twelve slides.
    """
    bottoms = []
    for spec in specs:
        spec = dict(spec)
        x, w = spec.pop("x"), spec.pop("w")
        title, lines = spec.pop("title"), spec.pop("lines")
        height = card_height(lines)
        bottoms.append(card(ax, x, top - height, w, height, title, lines, **spec))
    return min(bottoms) - gap


def bullets(ax, x, y, lines, *, size=12.5, step=6.0, colour=INK, bullet="—"):
    for index, line in enumerate(lines):
        ax.text(x, y - index * step, f"{bullet}  {line}", fontsize=size,
                color=colour, va="center")


def build(out_path: Path, diagram: Path | None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:

        # ---------------------------------------------------------- 1 title
        fig, ax = slide(pdf, footer=False)
        ax.text(6, 66, "StorageIQ", fontsize=58, color=INK, fontweight="bold", va="center")
        ax.text(6, 55.5, "AI-Powered Intelligent Storage\nOptimizer for Linux OS",
                fontsize=20, color=MUTED, va="center", linespacing=1.5)
        ax.plot([6, 46], [44, 44], color=ACCENT, linewidth=2.6)
        ax.text(6, 38, "Analyses file usage · finds duplicate and unused files\n"
                       "Predicts future storage needs · recommends cleanup and archiving",
                fontsize=13, color=INK, va="top", linespacing=1.9)
        ax.text(6, 24, "Integration of AI Capabilities in the OS Ecosystem (Linux based)",
                fontsize=11, color=ACCENT, va="center", fontweight="bold")
        ax.text(6, 18.5, "Ojas Bayas  ·  Sakshi Doifode", fontsize=12, color=MUTED, va="center")
        card(ax, 62, 30, 32, 42, "Runs entirely offline", [
            "No API keys, no accounts,",
            "no hosted services.",
            "",
            "The language model runs on",
            "your own machine and only",
            "ever sees paths, sizes and",
            "timestamps — never the",
            "contents of a file.",
        ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=10.5)
        pdf.savefig(fig); plt.close(fig)

        # ------------------------------------------------------- 2 the gap
        fig, ax = slide(pdf, kicker="the problem", page="2",
                        title="Every tool in this category asks the wrong question")
        card(ax, 6, 42, 42, 30, "What disk tools show you", [
            "A treemap of what is big right now.",
            "",
            '"You have 12 GB of duplicates."',
            "",
            "That is not a decision anyone can act",
            "on. Big is not the same as removable,",
            "and a number is not a plan.",
        ], edge=BORDER, body_size=10.5)
        card(ax, 52, 42, 42, 30, "What a full disk actually needs", [
            "When do I run out, and what moves it?",
            "",
            '"90% full on 5 November — this',
            ' cleanup moves it to 15 January."',
            "",
            "Cleanup and capacity planning are the",
            "same question, asked once.",
        ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=10.5)
        ax.text(6, 33, "And on Linux specifically, the standard approach is built on a timestamp the kernel stopped maintaining.",
                fontsize=13, color=INK, va="center")
        card(ax, 6, 10, 88, 18, "The relatime problem", [
            "Almost every Linux mount runs relatime: st_atime is only refreshed when it is already over 24 hours stale, or older than mtime.",
            "Flash-conscious setups run noatime, where it never moves at all — and the field still holds a plausible-looking timestamp,",
            "which is exactly why a naive reader trusts it. Every \"unused files\" heuristic in this category inherits that.",
        ], edge=AMBER, face=AMBER_BG, title_colour=AMBER, body_size=10.2)
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 3 linux-native
        fig, ax = slide(pdf, kicker="what makes this a linux tool", page="3",
                        title="Four things that cannot be written portably")
        first = row(ax, 72, [
            dict(x=6, w=42, title="1 · atime policy becomes a weight", lines=[
                "/proc/mounts is read for the real mount",
                "option, converted into a confidence:",
                "",
                "strictatime 1.00   ·   relatime 0.75",
                "noatime 0.00 → falls back to mtime,",
                "and the model refuses to train at all.",
            ], edge=AMBER, face=AMBER_BG, title_colour=AMBER, body_size=10.2),
            dict(x=52, w=42, title="2 · Reflink instead of delete", lines=[
                "On btrfs / XFS(reflink=1) / bcachefs,",
                "ioctl FICLONE shares extents between",
                "two independent inodes.",
                "",
                "delete 4 of 5 copies  → 1 path works",
                "reflink 4 of 5 copies → 5 paths work",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=10.2),
        ])
        row(ax, first, [
            dict(x=6, w=42, title="3 · The space a walk cannot see", lines=[
                "/var/cache/apt   ·  /var/log/journal",
                "/var/lib/docker  ·  snap revisions",
                "old kernels + their module trees",
                "",
                "Each has a correct reclamation command.",
                "Reported and explained — never executed.",
            ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=10.2),
            dict(x=52, w=42, title="4 · freedesktop.org Trash spec", lines=[
                "Files we remove appear in the user's own",
                "GNOME/KDE trash, with the desktop's own",
                "Restore button working on them.",
                "",
                "$topdir/.Trash-$uid for other volumes,",
                "so a delete never copies across a bus.",
            ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=10.2),
        ])
        pdf.savefig(fig); plt.close(fig)

        # ----------------------------------------------------- 4 architecture
        if diagram and diagram.is_file():
            fig, ax = slide(pdf, kicker="architecture", page="4",
                            title="One process, three interfaces, no network")
            image = plt.imread(str(diagram))
            inner = fig.add_axes([0.045, 0.09, 0.91, 0.66])
            inner.imshow(image)
            inner.axis("off")
            pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 5 duplicates
        fig, ax = slide(pdf, kicker="requirement · duplicate detection", page="5",
                        title="A cascade that spends I/O only where it pays")
        steps = [
            ("0", "Collapse hard links", "(st_dev, st_ino) is one file with several names.\n"
                                         "Reporting them as duplicates promises zero bytes\n"
                                         "and removes a path something depends on.", RED, RED_BG),
            ("1", "Group by exact size", "Free — the walk already collected it.\n"
                                         "Different sizes cannot be identical.", BLUE, BLUE_BG),
            ("2", "Quick digest", "BLAKE2b of head + tail + size.\n"
                                  "128 KB per candidate; kills most groups.", BLUE, BLUE_BG),
            ("3", "Full digest", "Whole file — but only for survivors of stage 2.\n"
                                 "Then a byte-for-byte check before anything\n"
                                 "irreversible happens.", ACCENT, ACCENT_BG),
        ]
        y = 58
        for number, title, detail, edge, face in steps:
            card(ax, 6, y, 88, 13.0, f"{number}   {title}", [], edge=edge, face=face,
                 title_colour=edge, title_size=13)
            ax.text(34, y + 6.4, detail, fontsize=9.6, color=MUTED, va="center", linespacing=1.7)
            y -= 14.6
        ax.text(6, 11, "The surviving copy is elected, not stumbled upon: a deliberate location beats ~/Downloads,\n"
                       "older beats newer, path as final tie-break — so two runs over an unchanged disk name the same file.",
                fontsize=10.4, color=INK, va="center", linespacing=1.8)
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 6 near-duplicates
        fig, ax = slide(pdf, kicker="beyond the brief", page="6",
                        title="The copies exact hashing is blind to")
        ax.text(6, 71, "Ten frames from one shutter press. report.docx, report_final.docx, report_final_v2.docx.\n"
                       "One changed EXIF field or one added sentence, and the digests share nothing.",
                fontsize=12.5, color=INK, va="top", linespacing=1.9)
        card(ax, 6, 34, 42, 26, "Photos · dHash", [
            "9×8 greyscale downscale, one bit per",
            "adjacent-pixel comparison.",
            "",
            "Encodes gradient structure, so it",
            "survives rescaling and re-compression.",
        ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=10.2)
        card(ax, 52, 34, 42, 26, "Documents · SimHash", [
            "64-bit weighted sum over word 4-grams.",
            "",
            "A changed shingle flips only the bits it",
            "contributed to, so near-identical",
            "documents land a few bits apart.",
        ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=10.2)
        card(ax, 6, 12, 88, 20, "Thresholds were measured, not asserted", [
            "light revisions of one report      3–6 bits          →  the original threshold of 3 was silently missing these",
            "heavy revision (10% of words)     17–21 bits         →  knowingly excluded: catching it means 21 against 22",
            "unrelated documents                 25+ bits         →  10 bits of margin at the chosen threshold of 12",
        ], edge=AMBER, face=AMBER_BG, title_colour=AMBER, body_size=9.6, mono=False)
        ax.text(6, 7.5, "These groups are never auto-removed — different bytes are different files, and a near-duplicate "
                        "can be the only full-resolution copy.",
                fontsize=9.8, color=INK, va="center")
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 7 forecasting
        fig, ax = slide(pdf, kicker="requirement · predicting future needs", page="7",
                        title="A deadline, not a trend line")
        after = row(ax, CONTENT_TOP, [
            dict(x=6, w=42, title="The cold-start problem", lines=[
                "Trending snapshots means the first run",
                "has one data point — and that is the run",
                "where a user decides whether to keep it.",
                "",
                "So history is reconstructed from a single",
                "scan: a file created on 2025-03-04 has",
                "occupied its bytes since that day.",
            ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=10.2),
            dict(x=52, w=42, title="Selection by backtest, not R²", lines=[
                "Fit statistics on the data the models",
                "were fitted to always reward the more",
                "flexible model — a quadratic cannot",
                "explain less variance than a line.",
                "",
                "Each candidate is scored on the part of",
                "the series it never saw, then refit.",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=10.2),
        ])
        row(ax, after, [
            dict(x=6, w=88, title='"This cleanup buys you 71 days"', lines=[
                "Selecting findings re-runs the forecast with those bytes removed and reports the difference; the chart draws a",
                "second dashed line, so the deadline visibly moves as boxes are ticked.",
                "",
                "The assumption is stated rather than hidden: a cleanup shifts the level of the curve, not its slope. Sizes are",
                "resolved server-side, so a client cannot inflate the saving.",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=9.8),
        ])
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 8 the ML
        fig, ax = slide(pdf, kicker="the machine learning", page="8",
                        title="Learning cold files — and refusing to, when it should")
        ax.text(6, 72, "The category-horizon rule encodes one opinion, identical on every machine. A media server and a build box do not agree,\n"
                       "and the evidence for what this user's files actually do is already in the scan.",
                fontsize=12, color=INK, va="top", linespacing=1.9)
        after = row(ax, 63, [
            dict(x=6, w=42, title="Labels from an elapsed window", lines=[
                "T0 = now − 90 days. Every file that",
                "existed then either was or was not",
                "touched in the 90 days since.",
                "",
                "No future data required — the window",
                "has already happened.",
            ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=10.2),
            dict(x=52, w=42, title="The leakage guard is the design", lines=[
                '"Days since modification" for a file',
                "modified inside the window is negative at",
                "T0. Clamping it to zero hands the model a",
                "perfect predictor of a label it was given.",
                "",
                "So: train only on files with mtime ≤ T0.",
            ], edge=RED, face=RED_BG, title_colour=RED, body_size=10.2),
        ])
        row(ax, after, [
            dict(x=6, w=88, title="Three refusals — each falls back to the rule and says which", lines=[
                "noatime mount              the labels would encode the mount option, not the user's behaviour",
                "< 300 usable examples      or a minority class under 5% — not enough signal to fit",
                "held-out AUC < 0.60        no better than the rule it would replace, so it is discarded",
                "Above the bar, scores are blended toward the heuristic in proportion to demonstrated skill.",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=9.6),
        ])
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 9 the LLM
        fig, ax = slide(pdf, kicker="the language model", page="9",
                        title="What we measured, and what we did about it")
        ax.text(6, 72.5, "The local model was originally asked to rephrase each finding. Run against real output, it produced three failures\n"
                         "the numeric quality gate could not catch — because it checks figures, and every figure in them was correct.",
                fontsize=11.5, color=INK, va="top", linespacing=1.9)
        rows = [
            ('"Large on Android projects; regenerated on build."',
             '→  "you have a large file CALLED LARGE on your Android projects"'),
            ('"Re-downloaded on the next build - can be slow."',
             '→  "THIS DISK was re-downloaded during the next build"'),
            ('duplicate finding, 3 of 4 copies redundant',
             '→  "we recommend DELETING ONE COPY"   — a wrong instruction'),
        ]
        y = 58
        for source, result in rows:
            ax.text(6, y, source, fontsize=9.6, color=MUTED, va="center", family=MONO)
            ax.text(6, y - 3.2, result, fontsize=9.6, color=RED, va="center", family=MONO)
            y -= 9.2
        row(ax, y + 2.0, [dict(x=6, w=88, title="The fix, and the demotion", lines=[
            "Findings carrying a command are never rewritten · bodies under 120 characters are never rewritten ·",
            "the action is withheld · the system prompt forbids saying what to do.",
            "The remaining rewrites are accurate — but the layer is opt-in rather than on by default, because a numeric gate",
            "cannot certify meaning. The model stays fully enabled for natural-language queries, where its output is",
            "validated field by field and cannot corrupt a finding.",
        ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=9.6)])
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 10 safety
        fig, ax = slide(pdf, kicker="safety", page="10",
                        title="Staged is not freed, and the report says so")
        ax.text(6, 71.5, "This is the number most tools in this category get wrong. Moving a file to the trash on the same filesystem is a rename:\n"
                         "the bytes have not moved and the disk is no emptier.",
                fontsize=12, color=INK, va="top", linespacing=1.9)
        after = row(ax, 62, [
            dict(x=6, w=88, title="What StorageIQ actually prints", lines=[
                "Staged in trash: 74.4 MB   |   Freed now: 0 B   |   Filesystem reports: -376.0 KB",
                "",
                "74.4 MB moved to the trash. That space is still on the volume — run",
                "`storageiq purge --batch <id>` to release it, or restore the batch if something is missing.",
            ], edge=AMBER, face=AMBER_BG, title_colour=AMBER, body_size=9.6, mono=True),
        ])
        row(ax, after, [
            dict(x=6, w=42, title="Three independent layers", lines=[
                "1  Dry run by default — --commit is",
                "   required, so the safe mode is the",
                "   one you get by forgetting.",
                "2  A deny-list that can only say no:",
                "   OS trees, credentials, setuid, and",
                "   files a live process holds open.",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=9.8),
            dict(x=52, w=42, title="Reversible by construction", lines=[
                "3  Every action is journalled before",
                "   it happens and updated after, so a",
                "   process killed mid-batch leaves a",
                "   record of what it was doing.",
                "   Files go to the desktop trash;",
                "   `storageiq undo <batch>` restores.",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=9.8),
        ])
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 11 rigour
        fig, ax = slide(pdf, kicker="engineering", page="11",
                        title="Eight bugs found by measuring, not reasoning")
        rows = [
            ("LSH banding found 8.6% of near-duplicate pairs",
             "4×16-bit bands only detect ~3-bit differences; the threshold was 12"),
            ("Text similarity threshold of 3 was guesswork",
             "measured: revisions 3–6, unrelated 25+ — it was missing real revisions"),
            ("Sparse files reported as fully allocated",
             "st_blocks == 0 is correct for a sparse file, not a missing field"),
            ("Hard-link survivor chosen by walk order",
             "two runs told the user to delete a different file each time"),
            ("Cluster labels all landed in one quadrant",
             "compared against the median file instead of the other centroids"),
            ("Anomaly detector flagged a 615 MB month",
             "IsolationForest is too eager on a tight distribution; MAD now confirms"),
            ("Guard bypassable by symlink on macOS",
             "realpath('/etc/hosts') is '/private/etc/hosts' — matched no deny entry"),
            ('"0 days until 90% full"',
             "true, but reads as a countdown that expired rather than a line crossed"),
        ]
        y = 68
        for symptom, cause in rows:
            ax.text(6, y, "▪", fontsize=10, color=ACCENT, va="center")
            ax.text(9, y, symptom, fontsize=10.6, color=INK, va="center", fontweight="bold")
            ax.text(52, y, cause, fontsize=9.8, color=MUTED, va="center")
            y -= 6.4
        card(ax, 6, 8, 88, 9, "149 hermetic tests · ~9 seconds · no network, no model", [
            "Every one has a regression test named after the symptom. Isolated XDG_DATA_HOME, so a \"send to trash\" in a test "
            "cannot land in the developer's real desktop trash.",
        ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=9.8)
        pdf.savefig(fig); plt.close(fig)

        # -------------------------------------------------- 12 close
        fig, ax = slide(pdf, kicker="running it", page="12", title="Three commands")
        after = row(ax, CONTENT_TOP, [
            dict(x=6, w=88, title="Install and run", lines=[
                "$ ./install.sh              virtualenv, pip install, optional systemd user units",
                "$ storageiq doctor          what this machine supports, and what each gap costs",
                "$ storageiq scan ~          walk, analyse, recommend",
                "$ storageiq serve           dashboard on http://127.0.0.1:8765",
            ], edge=BLUE, face=BLUE_BG, title_colour=BLUE, body_size=9.8, mono=True),
        ])
        row(ax, after, [
            dict(x=6, w=42, title="Stack", lines=[
                "Python 3.9+ · stdlib sqlite3, no ORM",
                "scikit-learn · NumPy",
                "FastAPI · Uvicorn · argparse · rich",
                "Ollama (optional, loopback only)",
                "",
                "Dashboard: hand-written HTML/CSS/SVG",
                "— no bundler, no npm, no CDN, so it",
                "works on an air-gapped server.",
            ], edge=BORDER, body_size=10),
            dict(x=52, w=42, title="Team", lines=[
                "Ojas Bayas  ·  Sakshi Doifode",
                "",
                "Problem statement: Integration of AI",
                "Capabilities in the OS Ecosystem",
                "(Linux based) — AI-Powered Intelligent",
                "Storage Optimizer for Linux OS",
                "",
                "MIT licensed.",
            ], edge=ACCENT, face=ACCENT_BG, title_colour=ACCENT, body_size=10),
        ])
        pdf.savefig(fig); plt.close(fig)

    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/StorageIQ.pdf")
    parser.add_argument("--diagram", default="docs/architecture.png")
    args = parser.parse_args()
    diagram = Path(args.diagram)
    path = build(Path(args.out), diagram if diagram.is_file() else None)
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
