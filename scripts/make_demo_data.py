#!/usr/bin/env python3
"""Build a synthetic home directory with known properties, for demos and tests.

Scanning a real home directory during a demo is a gamble: you do not know what
is in it, the interesting findings may not be there, and the numbers on screen
are personal. This builds a tree where the right answers are known in advance -
five sets of byte-identical duplicates, a photo burst that is visually but not
byte-identical, document revisions, a hard-linked pair that must *not* be
reported as reclaimable, and timestamps spread across two years so the growth
curve and the forecast have something real to fit.

Default footprint is about 250 MB. Written outside the repository by default.

    python scripts/make_demo_data.py [--dest ~/storageiq-demo] [--scale 1.0]
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import time
from pathlib import Path

DAY = 86400
NOW = time.time()

# (relative path, extension, count, size_kb, age_days_range, read_recently)
#
# `read_recently` is the fraction of files in that folder that have been opened
# in the last 90 days without being modified. It is what gives the cold-
# prediction model two classes to learn from, and the values encode a plausible
# machine: an active project is read constantly, an archive folder never is.
LAYOUT = [
    ("Videos/holiday",        "mp4",  6, 9000,  (400, 900), 0.10),
    ("Videos/screencasts",    "mkv",  4, 6000,  (20, 120),  0.60),
    ("Pictures/2024",         "jpg", 40,  400,  (400, 800), 0.15),
    ("Pictures/screenshots",  "png", 60,  120,  (1, 200),   0.35),
    ("Documents/reports",     "pdf", 25,  600,  (100, 700), 0.30),
    ("Documents/notes",       "md",  40,   20,  (1, 400),   0.75),
    ("Downloads",             "deb", 12, 4000,  (60, 500),  0.05),
    ("Downloads/isos",        "iso",  3, 20000, (200, 600), 0.05),
    ("Projects/app/src",      "py",  80,   15,  (1, 300),   0.90),
    ("Projects/app/target",   "o",   90,  300,  (5, 200),   0.50),
    ("Projects/old-client",   "py",  40,   18,  (500, 900), 0.05),
    (".cache/pip/wheels",     "whl", 50,  800,  (30, 400),  0.20),
    (".cache/thumbnails",     "png",120,   30,  (1, 300),   0.45),
    ("var/log",               "log", 30,  900,  (10, 500),  0.10),
]


def write_file(path: Path, size_bytes: int, age_days: float, seed: int,
               access_days: float | None = None) -> None:
    """Write a file with reproducible content, an old mtime and a separate atime.

    atime is set independently of mtime on purpose. Setting both to the same
    value - the obvious thing - produces a tree in which no file was ever *read*
    without also being written, so the cold-prediction model finds every training
    example in one class and correctly refuses to fit. Real filesystems do not
    look like that: source files get read constantly and written rarely.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    # A repeating block keeps generation fast while still producing content that
    # differs between files - important, or everything would be a duplicate.
    block = bytes(rng.getrandbits(8) for _ in range(4096))
    with open(path, "wb") as fh:
        written = 0
        while written < size_bytes:
            chunk = block[: min(len(block), size_bytes - written)]
            fh.write(chunk)
            written += len(chunk)
    stamp = NOW - age_days * DAY
    accessed = NOW - (access_days if access_days is not None else age_days) * DAY
    os.utime(path, (accessed, stamp))


def build(dest: Path, scale: float) -> dict:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    rng = random.Random(20260825)
    counts = {"files": 0, "bytes": 0}

    for relative, ext, count, size_kb, age_range, read_recently in LAYOUT:
        n = max(1, int(count * scale))
        for index in range(n):
            size = int(size_kb * 1024 * (0.6 + rng.random() * 0.8) * scale)
            age = rng.uniform(*age_range)
            # Read recently means "opened but not rewritten" - atime moves,
            # mtime does not, which is exactly the case the model learns from.
            access = rng.uniform(1, 85) if rng.random() < read_recently else age
            path = dest / relative / f"{Path(relative).name}_{index:03d}.{ext}"
            write_file(path, size, age, seed=hash((relative, index)) & 0xFFFF,
                       access_days=min(access, age))
            counts["files"] += 1
            counts["bytes"] += size

    facts = {}

    # --- exact duplicates: same bytes, three locations, different ages -----
    duplicate_bytes = 0
    for i in range(5):
        size = int((3_000_000 + i * 900_000) * scale)
        original = dest / "Documents/reports" / f"annual_review_{i}.pdf"
        write_file(original, size, 600 - i * 40, seed=9000 + i)
        for copy_index, folder in enumerate(("Downloads", "Desktop/old", "Downloads/archive")):
            copy = dest / folder / f"annual_review_{i}{' (1)' if copy_index else ''}.pdf"
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, copy)
            stamp = NOW - (30 + copy_index * 20) * DAY
            os.utime(copy, (stamp, stamp))
            duplicate_bytes += size
    facts["exact_duplicate_bytes"] = duplicate_bytes
    facts["exact_duplicate_groups"] = 5

    # --- hard links: two names, one inode. Must never be called reclaimable.
    source = dest / "Videos/holiday/holiday_000.mp4"
    if source.exists():
        link = dest / "Videos/holiday_linked.mp4"
        try:
            os.link(source, link)
            facts["hard_linked_pairs"] = 1
        except OSError:
            facts["hard_linked_pairs"] = 0

    # --- near duplicates: same picture, three encodings -------------------
    facts["near_duplicate_images"] = _make_similar_images(dest / "Pictures/burst", scale)

    # --- document revisions: 98% shared text ------------------------------
    body = "Quarterly results were consistent with the forecast for the period. " * 900
    revisions = dest / "Documents/revisions"
    revisions.mkdir(parents=True, exist_ok=True)
    for index, suffix in enumerate(("draft", "final", "final_v2", "FINAL_reviewed")):
        path = revisions / f"q3_report_{suffix}.txt"
        path.write_text(body + f"\nRevision note {index}: minor edits.\n")
        stamp = NOW - (200 - index * 30) * DAY
        os.utime(path, (stamp, stamp))
    facts["document_revisions"] = 4

    # --- a file that must be refused: key material -------------------------
    ssh = dest / ".ssh"
    ssh.mkdir(exist_ok=True)
    (ssh / "id_rsa").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n")
    facts["protected_files"] = 1

    total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    facts["total_files"] = sum(1 for f in dest.rglob("*") if f.is_file())
    facts["total_bytes"] = total
    return facts


def _make_similar_images(directory: Path, scale: float) -> int:
    """Three encodings of one picture, plus an unrelated one as a control."""
    try:
        from PIL import Image
    except ImportError:
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    width, height = 800, 600
    base = Image.new("RGB", (width, height))
    pixels = base.load()
    grain = random.Random(17)
    for y in range(height):
        for x in range(width):
            # A gradient plus per-pixel grain. Without the grain the PNG
            # compresses to a couple of kilobytes, which no real photograph
            # does, and the demo then exercises a size regime that never occurs.
            jitter = grain.randint(-14, 14)
            pixels[x, y] = (
                max(0, min(255, (x * 7) % 256 + jitter)),
                max(0, min(255, (y * 11) % 256 + jitter)),
                max(0, min(255, ((x + y) * 3) % 256 + jitter)),
            )
    base.save(directory / "sunset.png")
    base.resize((width // 2, height // 2)).save(directory / "sunset_small.jpg", quality=72)
    base.save(directory / "sunset_copy.jpg", quality=88)

    rng = random.Random(4)
    noise = Image.new("RGB", (width, height))
    noise_pixels = noise.load()
    for y in range(height):
        for x in range(width):
            noise_pixels[x, y] = (rng.randint(0, 255),) * 3
    noise.save(directory / "unrelated.png")

    for path in directory.iterdir():
        stamp = NOW - rng.uniform(100, 500) * DAY
        os.utime(path, (stamp, stamp))
    return 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=str(Path.home() / "storageiq-demo"))
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiplier on file count and size (0.3 for a quick run)")
    args = parser.parse_args()

    dest = Path(args.dest).expanduser()
    print(f"building demo tree in {dest} (scale {args.scale}) ...")
    facts = build(dest, args.scale)
    for key, value in facts.items():
        if key.endswith("bytes"):
            print(f"  {key:26} {value / 1024 ** 2:,.1f} MB")
        else:
            print(f"  {key:26} {value}")
    print(f"\nScan it with:\n  storageiq scan {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
