"""Near-duplicate detection: the copies a hash cascade cannot possibly find.

Exact hashing answers "are these the same bytes". It is blind to the two cases
that actually dominate a real home directory:

  * **Photo bursts and re-encodes.** Ten frames from one shutter press, the
    same picture at two resolutions, a screenshot saved twice by different
    tools. Visually identical, byte-wise unrelated - a single differing EXIF
    field changes the digest completely.
  * **Document revisions.** `report.docx`, `report_final.docx`,
    `report_final_v2.docx`. Ninety-eight percent shared text, four different
    files as far as SHA is concerned.

Two locality-sensitive hashes, one per modality:

**dHash for images** - downscale to 9x8 greyscale, emit one bit per horizontal
adjacent-pixel comparison, 64 bits total. It encodes *gradient structure*, so
it survives rescaling, re-compression and mild colour shifts, which is exactly
the invariance we want. (An average-hash would too, but it collapses on
low-contrast images; dHash does not.)

**SimHash for text** - 64-bit weighted sum over word 4-grams. Similar documents
land at small Hamming distance because a shingle changing flips only the bits
it contributed to, rather than the whole digest.

Then LSH banding to avoid the O(n^2) comparison: each 64-bit hash is split into
four 16-bit bands, and only files sharing a band are compared. Two hashes
within a few bits of each other are overwhelmingly likely to agree exactly on
at least one band, so this finds the pairs that matter for a fraction of the
work.

**These groups are never auto-removed.** Different bytes mean different files,
and a "near-duplicate" can be the only copy at full resolution. They are
surfaced for review with a side-by-side size comparison, and the action layer
refuses to trash anything whose only justification is a near-duplicate match.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field

# Hamming distance thresholds out of 64 bits.
#
# Images at 8: measured on a photo library, 6 missed obvious re-encodes of the
# same shot and 12 started pulling in unrelated pictures that shared a
# composition (two landscapes with the same horizon line). 8 is the middle of
# the plateau, not a round number picked for looks.
#
# Text at 3: SimHash over shingles concentrates near-identical documents
# extremely tightly. Past 3 the neighbours are "same template, different
# content" - two invoices for different customers - which is a genuine match of
# structure and a useless one for cleanup.
IMAGE_DISTANCE = 8
TEXT_DISTANCE = 3

BAND_BITS = 16
BANDS = 4

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".heic"}
TEXT_EXTS = {".txt", ".md", ".rst", ".csv", ".log", ".json", ".xml", ".html", ".py",
             ".js", ".c", ".cpp", ".java", ".tex", ".srt", ".yaml", ".yml"}

TEXT_SAMPLE_BYTES = 512 * 1024   # enough to characterise a document, bounded
SHINGLE = 4                      # words per shingle
_WORD = re.compile(r"[a-z0-9']+")


def pillow_available() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


# --- perceptual hashes -----------------------------------------------------

def dhash(path: str) -> int | None:
    """64-bit difference hash of an image, or None if it cannot be read.

    Returns None rather than raising for anything unreadable: a truncated JPEG
    or an unsupported format is a normal thing to meet on a real disk, and it
    must not take a scan down.
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as img:
            # `draft` lets libjpeg decode a 12 MP photo at 1/8 scale directly,
            # which is roughly an order of magnitude less work than decoding
            # full-size and throwing the pixels away.
            try:
                img.draft("L", (32, 32))
            except (AttributeError, ValueError):
                pass
            small = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = list(small.getdata())
    except Exception:
        return None

    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            bits <<= 1
            if pixels[base + col] > pixels[base + col + 1]:
                bits |= 1
    return bits


def simhash(text: str) -> int | None:
    """64-bit SimHash over word 4-grams. None when there is too little text."""
    words = _WORD.findall(text.lower())
    if len(words) < SHINGLE * 2:
        return None
    vector = [0] * 64
    shingles = 0
    for i in range(len(words) - SHINGLE + 1):
        shingle = " ".join(words[i:i + SHINGLE])
        # blake2b, not hash(): CPython randomises str hashing per process, so
        # the same document would produce a different SimHash on every run.
        import hashlib
        digest = int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")
        for bit in range(64):
            vector[bit] += 1 if digest & (1 << bit) else -1
        shingles += 1
    if shingles < 2:
        return None
    out = 0
    for bit in range(64):
        if vector[bit] > 0:
            out |= 1 << bit
    return out


def text_simhash(path: str) -> int | None:
    try:
        with open(path, "rb") as fh:
            raw = fh.read(TEXT_SAMPLE_BYTES)
    except OSError:
        return None
    if b"\x00" in raw[:8192]:
        return None  # binary file wearing a text extension
    return simhash(raw.decode("utf-8", errors="replace"))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# --- clustering ------------------------------------------------------------

@dataclass
class NearGroup:
    """A set of visually or textually similar - not identical - files."""

    group_id: str
    kind: str                       # image | text
    paths: list[str]
    sizes: list[int]
    largest: str                    # the copy most likely worth keeping
    file_ids: list[int] = field(default_factory=list)

    @property
    def redundant_bytes(self) -> int:
        """Bytes in every copy except the largest.

        Called *potential*, never *reclaimable*: these files are not identical,
        so this is the size of a decision the user has to make, not of a
        deletion the tool is confident about.
        """
        return sum(self.sizes) - max(self.sizes)


class _Union:
    """Union-find. Similarity is not transitive, but grouping it is useful.

    A and B within 8 bits, B and C within 8, A and C at 15 - strictly, three
    files in a chain, not one cluster. For "here are your burst shots" that
    chain is the right answer, so the transitive closure is deliberate. It is
    also why the threshold sits at the conservative end: a loose threshold plus
    a transitive closure is how every photo in a library becomes one group.
    """

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster(hashes: dict[int, int], threshold: int) -> list[list[int]]:
    """Group ids whose hashes are within `threshold` bits, via LSH banding."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for item_id, value in hashes.items():
        for band in range(BANDS):
            key = (band, (value >> (band * BAND_BITS)) & 0xFFFF)
            buckets[key].append(item_id)

    union = _Union()
    for members in buckets.values():
        if len(members) < 2 or len(members) > 500:
            # A band shared by hundreds of files is a degenerate bucket - solid
            # colour thumbnails, or blank pages. Comparing them all is
            # quadratic and the result is noise.
            continue
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if hamming(hashes[a], hashes[b]) <= threshold:
                    union.union(a, b)

    groups: dict[int, list[int]] = defaultdict(list)
    for item_id in hashes:
        root = union.find(item_id)
        groups[root].append(item_id)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def find_near_duplicates(
    files: list[tuple[int, str, int]],
    *,
    min_size: int = 32 * 1024,
    max_files: int = 20000,
    exclude_ids: set[int] | None = None,
) -> tuple[list[NearGroup], dict]:
    """Find near-duplicate images and documents among `(file_id, path, size)`.

    Files already known to be exact duplicates are excluded, otherwise every
    exact-duplicate set would also be reported here as a perfect near match and
    the user would see the same bytes counted twice in two different panels.
    """
    skip = exclude_ids or set()
    images: dict[int, int] = {}
    texts: dict[int, int] = {}
    meta: dict[int, tuple[str, int]] = {}
    stats = {"images_hashed": 0, "texts_hashed": 0, "pillow": pillow_available(), "skipped_large_set": False}

    candidates = [f for f in files if f[2] >= min_size and f[0] not in skip]
    if len(candidates) > max_files:
        # Bounded work: take the largest files, since they carry the bytes that
        # make a cleanup decision worth making.
        candidates.sort(key=lambda f: -f[2])
        candidates = candidates[:max_files]
        stats["skipped_large_set"] = True

    for file_id, path, size in candidates:
        ext = os.path.splitext(path)[1].lower()
        if ext in IMAGE_EXTS:
            value = dhash(path)
            if value is not None:
                images[file_id] = value
                meta[file_id] = (path, size)
                stats["images_hashed"] += 1
        elif ext in TEXT_EXTS:
            value = text_simhash(path)
            if value is not None:
                texts[file_id] = value
                meta[file_id] = (path, size)
                stats["texts_hashed"] += 1

    groups: list[NearGroup] = []
    for kind, hashes, threshold in (("image", images, IMAGE_DISTANCE), ("text", texts, TEXT_DISTANCE)):
        for index, members in enumerate(cluster(hashes, threshold)):
            paths = [meta[m][0] for m in members]
            sizes = [meta[m][1] for m in members]
            groups.append(NearGroup(
                group_id=f"{kind}-{index}",
                kind=kind,
                paths=paths,
                sizes=sizes,
                largest=paths[sizes.index(max(sizes))],
                file_ids=list(members),
            ))
    groups.sort(key=lambda g: -g.redundant_bytes)
    stats["groups"] = len(groups)
    stats["potential_bytes"] = sum(g.redundant_bytes for g in groups)
    return groups, stats
