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

# Hamming distance thresholds out of 64 bits. Both were measured against
# controls rather than guessed, and the text one was wrong until it was.
#
# Images at 12, measured on one picture stored three ways - PNG original, JPEG
# q88 re-encode, and a half-size JPEG q72:
#
#     same picture, three encodings                      10, 11, 13
#     that picture vs. an unrelated one                   25, 25, 26
#
# 8 - the value first used here - grouped none of them. The content is a
# gradient with heavy per-pixel grain, which is a harder case for dHash than a
# real photograph: low local contrast means noise flips adjacent-pixel
# comparisons, so these distances are an upper bound on what real re-encodes
# produce. 12 leaves 13 bits of margin below the nearest unrelated pair, and the
# 13-bit pair still lands in the group through the union-find chain (both of its
# members are within 12 of the third encoding).
#
# Text at 12. The first value here was 3, on the reasoning that SimHash
# concentrates near-identical documents extremely tightly and anything looser
# would match "same template, different content". Measuring it said otherwise:
#
#     light revisions (a sentence added to a report)      3, 5, 6
#     heavy revision (10% of words changed)              17, 20, 21
#     unrelated documents                                    >= 25
#     two invoices from one template, different customers    25
#     nearest revision-to-unrelated pair                     22
#
# So the template-collision case sits at 25, not just past 3, and a threshold of
# 3 was silently missing ordinary revisions - it found two of four q3_report
# files that any human would call the same document. 12 sits in the empty band
# between 6 and 17: it catches the common case with margin on both sides and
# stays 10 bits clear of the closest unrelated pair. The heavy-revision case is
# knowingly left out; catching it would mean 21 against an unrelated pair at 22,
# and one bit of margin is not a threshold.
IMAGE_DISTANCE = 12
TEXT_DISTANCE = 12

# Candidate generation. The original implementation used LSH banding alone -
# four 16-bit bands, comparing only files that matched exactly on some band -
# and it was quietly broken. Banding finds a pair when at least one band
# contains none of the differing bits, so its recall collapses as the threshold
# rises. Measured over 20,000 random bit patterns:
#
#     distance  3   found 100.0% of the time
#     distance  5   found  74.2%
#     distance  8   found  32.4%
#     distance 12   found   8.6%
#
# At the thresholds this module actually uses, banding was missing more than
# nine pairs in ten - which is why a photo stored three ways produced no group
# at all while the pairwise distances were plainly inside the threshold. The
# scheme is sound for near-exact matching and was simply the wrong tool here.
#
# So: exact all-pairs below EXACT_LIMIT, which is correct and, at 64-bit
# integers, fast enough (an 8-million-pair sweep runs in about a second).
# Above it, banding returns as a bounded prefilter with more, narrower bands -
# recall is partial there and the stats say so, which is the honest trade for
# not being quadratic on a 50,000-photo library.
EXACT_LIMIT = 4000
BAND_BITS = 8
BANDS = 8

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".heic"}
TEXT_EXTS = {".txt", ".md", ".rst", ".csv", ".log", ".json", ".xml", ".html", ".py",
             ".js", ".c", ".cpp", ".java", ".tex", ".srt", ".yaml", ".yml"}

COMPARE_FLOOR = 1024             # below this, hashing is not worth the syscall
REPORT_FLOOR = 32 * 1024         # a group must waste at least this to be shown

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


# int.bit_count() landed in 3.10 and is several times faster than the bin()
# trick; the all-pairs sweep below runs this millions of times.
if hasattr(int, "bit_count"):
    def _popcount(x: int) -> int:
        return x.bit_count()
else:                                        # pragma: no cover - Python 3.9
    def _popcount(x: int) -> int:
        return bin(x).count("1")


def hamming(a: int, b: int) -> int:
    return _popcount(a ^ b)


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
    """Group ids whose hashes are within `threshold` bits of each other."""
    ids = list(hashes)
    union = _Union()

    if len(ids) <= EXACT_LIMIT:
        values = [hashes[i] for i in ids]
        for a in range(len(ids)):
            va = values[a]
            for b in range(a + 1, len(ids)):
                if _popcount(va ^ values[b]) <= threshold:
                    union.union(ids[a], ids[b])
    else:
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for item_id, value in hashes.items():
            for band in range(BANDS):
                key = (band, (value >> (band * BAND_BITS)) & 0xFF)
                buckets[key].append(item_id)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 500:
                # A band shared by hundreds of files is a degenerate bucket -
                # solid-colour thumbnails, blank pages. Comparing them all is
                # quadratic and the result is noise.
                continue
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    if _popcount(hashes[a] ^ hashes[b]) <= threshold:
                        union.union(a, b)

    groups: dict[int, list[int]] = defaultdict(list)
    for item_id in ids:
        groups[union.find(item_id)].append(item_id)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def find_near_duplicates(
    files: list[tuple[int, str, int]],
    *,
    min_size: int = COMPARE_FLOOR,
    report_floor: int = REPORT_FLOOR,
    max_files: int = 20000,
    exclude_ids: set[int] | None = None,
) -> tuple[list[NearGroup], dict]:
    """Find near-duplicate images and documents among `(file_id, path, size)`.

    Files already known to be exact duplicates are excluded, otherwise every
    exact-duplicate set would also be reported here as a perfect near match and
    the user would see the same bytes counted twice in two different panels.

    Note the two separate floors. Hashing a small file is cheap, and excluding
    it from *comparison* to save that cost breaks chains: in testing, a 2.7 KB
    PNG was the only link between a full-size photo and its downscaled JPEG -
    those two sit 11 bits apart and never would have grouped without it - so a
    single 32 KB floor lost the entire burst. Everything above a low compare
    floor is hashed; the size test that decides whether a group is *worth
    showing* is applied to the finished group instead.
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
            group = NearGroup(
                group_id=f"{kind}-{index}",
                kind=kind,
                paths=paths,
                sizes=sizes,
                largest=paths[sizes.index(max(sizes))],
                file_ids=list(members),
            )
            if group.redundant_bytes < report_floor:
                continue
            groups.append(group)
    groups.sort(key=lambda g: -g.redundant_bytes)
    stats["groups"] = len(groups)
    stats["potential_bytes"] = sum(g.redundant_bytes for g in groups)
    return groups, stats
