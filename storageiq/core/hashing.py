"""Content digests, and the byte-for-byte check that backs them.

BLAKE2b at a 128-bit digest, not SHA-256. It is in the standard library, it is
roughly twice as fast on the long reads that dominate here, and 128 bits puts
the birthday bound at 2^64 files - about eighteen quintillion - which is not
the risk anyone should be worrying about on a laptop.

Even so, `same_content()` exists and the action layer uses it before anything
irreversible. Hash equality is overwhelming evidence, and comparing two files
we are about to collapse costs one sequential read of data already in page
cache. When the operation is 'destroy one of these', evidence is cheaper than
certainty only until the moment it is wrong.
"""

from __future__ import annotations

import hashlib
import os
from typing import Callable

DIGEST_SIZE = 16              # 128-bit BLAKE2b
EDGE = 64 * 1024              # bytes hashed from each end for the quick digest
BLOCK = 1024 * 1024           # streaming block for the full digest


def _new():
    return hashlib.blake2b(digest_size=DIGEST_SIZE)


def quick_hash(path: str, size: int | None = None) -> str:
    """Digest of the first and last 64 KB, salted with the file size.

    The size goes into the digest so that two files sharing their head and tail
    but differing in length can never collide here - which is exactly what
    happens with padded or truncated media files, and would otherwise promote
    them into the expensive stage for nothing.

    For files at or below 128 KB this reads the whole file, so the result is
    already a full digest; `full_hash` skips the second read in that case.
    """
    if size is None:
        size = os.path.getsize(path)
    h = _new()
    h.update(str(size).encode())
    with open(path, "rb", buffering=0) as fh:
        head = fh.read(EDGE)
        h.update(head)
        if size > 2 * EDGE:
            fh.seek(-EDGE, os.SEEK_END)
            h.update(fh.read(EDGE))
    return h.hexdigest()


def full_hash(path: str, chunk_cb: Callable[[int], None] | None = None) -> str:
    """Digest of the entire file, streamed a megabyte at a time.

    Never reads the file into memory: this runs against 40 GB VM images and
    the whole point of the tool is not being the process that fills the disk.
    """
    h = _new()
    with open(path, "rb", buffering=0) as fh:
        while True:
            block = fh.read(BLOCK)
            if not block:
                break
            h.update(block)
            if chunk_cb is not None:
                chunk_cb(len(block))
    return h.hexdigest()


def same_content(path_a: str, path_b: str) -> bool:
    """True when two files are byte-identical. The pre-flight for destruction.

    Short-circuits on size, then on identity: if both paths resolve to the same
    inode on the same device they are one file with two names, and comparing it
    against itself would 'prove' a duplicate that does not exist.
    """
    try:
        sa, sb = os.stat(path_a), os.stat(path_b)
    except OSError:
        return False
    if sa.st_size != sb.st_size:
        return False
    if (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino):
        return True
    with open(path_a, "rb", buffering=0) as fa, open(path_b, "rb", buffering=0) as fb:
        while True:
            ba, bb = fa.read(BLOCK), fb.read(BLOCK)
            if ba != bb:
                return False
            if not ba:
                return True
