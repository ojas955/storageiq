"""The filesystem walk: metadata in, `files` rows out.

Three properties this phase is built around.

**Metadata only.** Not one byte of file content is read here. Hashing happens
later and only for the small minority of files that could possibly be
duplicates, which is what keeps a 200k-file home directory a sub-minute walk
instead of a full-disk read.

**Apparent size is not allocated size.** `st_size` is what the file claims;
`st_blocks * 512` is what the filesystem actually spent. They diverge in three
common Linux cases, all of which matter to a tool whose job is reporting
reclaimable bytes:

  * sparse files - a 50 GB qcow2 image occupying 4 GB
  * transparent compression - btrfs `compress=zstd` storing 1 GB in 300 MB
  * files already reflinked or deduplicated - shared extents counted once

We record both. Every "you will get back N bytes" figure uses the allocated
number, because that is what the volume returns.

**Interruptible.** The walk checks a cancel token between directories and the
progress callback is fired on a fixed interval rather than per file, so an
interactive scan can be stopped in about a second without the reporting itself
becoming the bottleneck.
"""

from __future__ import annotations

import os
import stat
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

from ..util import now_ts
from . import linuxfs
from .categories import categorize

ProgressFn = Callable[[str, float, int], None]  # phase, fraction, files seen

# Directories never descended into. Two kinds: kernel pseudo-filesystems where
# walking is meaningless or harmful, and trees whose contents are not a user
# cleanup decision (a duplicate inside .git/objects is git's business).
#
# Note what is deliberately *absent*: ~/.cache, node_modules, __pycache__.
# Those are the biggest reclaimable wins on a developer machine, and skipping
# them for speed would mean the tool cannot see the very thing it exists to
# find. They are walked, categorised, and offered - not hidden.
SKIP_DIR_NAMES = {
    ".git", ".svn", ".hg", ".bzr", "_darcs",
    "lost+found", ".Trash-0", ".fseventsd", ".Spotlight-V100",
}
SKIP_ABS_PREFIXES = (
    "/proc", "/sys", "/dev", "/run", "/var/run", "/var/lock",
    "/sys/fs/cgroup", "/snap", "/nix/store",
)


class ScanCancelled(Exception):
    """Raised to unwind out of a walk when the user cancels."""


@dataclass
class FileEntry:
    """One regular file. Mirrors the `files` table, minus the derived columns."""

    path: str
    parent: str
    name: str
    ext: str
    category: str
    size: int
    alloc: int
    mtime: float
    atime: float
    ctime: float
    inode: int
    dev: int
    nlink: int
    mode: int
    uid: int
    depth: int
    top_dir: str


@dataclass
class WalkStats:
    files: int = 0
    dirs: int = 0
    apparent_bytes: int = 0
    allocated_bytes: int = 0
    symlinks: int = 0
    skipped_dirs: int = 0
    permission_errors: int = 0
    crossed_mounts: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def blocks_unreliable(self) -> bool:
        """True when the filesystem appears not to report st_blocks at all.

        Decided from the whole walk: a tree containing real bytes whose files
        all report zero allocated blocks means the field is not implemented
        here, whereas a handful of zero-block files among many is just sparse
        files behaving normally.
        """
        return self.apparent_bytes > 0 and self.allocated_bytes == 0

    @property
    def effective_bytes(self) -> int:
        """The figure to report as occupied space, given the above."""
        return self.apparent_bytes if self.blocks_unreliable else self.allocated_bytes

    def note_error(self, message: str) -> None:
        # Cap the list: a scan of an unreadable tree can generate one error per
        # directory, and a 40k-entry list in the scan record helps nobody.
        if len(self.errors) < 50:
            self.errors.append(message)


def _should_skip_dir(path: str, name: str) -> bool:
    if name in SKIP_DIR_NAMES:
        return True
    return any(path == p or path.startswith(p + "/") for p in SKIP_ABS_PREFIXES)


def walk(
    root: str,
    *,
    one_filesystem: bool = True,
    follow_symlinks: bool = False,
    max_depth: int = 40,
    cancel: threading.Event | None = None,
    progress: ProgressFn | None = None,
    stats: WalkStats | None = None,
) -> Iterator[FileEntry]:
    """Yield every regular file under `root`.

    Iterative with an explicit stack rather than recursive: a deep tree - and
    `node_modules` alone routinely goes past 30 levels - would otherwise hit
    Python's recursion limit and abort a scan that was working fine.
    """
    root = os.path.abspath(root)
    st = stats if stats is not None else WalkStats()
    try:
        root_dev = os.stat(root).st_dev
    except OSError as exc:
        raise FileNotFoundError(f"cannot scan {root}: {exc.strerror}") from exc

    stack: list[tuple[str, int]] = [(root, 0)]
    last_report = 0.0

    while stack:
        current, depth = stack.pop()
        if cancel is not None and cancel.is_set():
            raise ScanCancelled(f"cancelled after {st.files} files")

        if depth > max_depth:
            st.skipped_dirs += 1
            continue

        try:
            entries = list(os.scandir(current))
        except PermissionError:
            st.permission_errors += 1
            continue
        except OSError as exc:
            st.note_error(f"{current}: {exc.strerror}")
            continue

        st.dirs += 1
        now = now_ts()
        if progress is not None and now - last_report > 0.25:
            progress("walking", 0.0, st.files)
            last_report = now

        for entry in entries:
            try:
                is_dir = entry.is_dir(follow_symlinks=follow_symlinks)
            except OSError:
                continue

            if is_dir:
                if _should_skip_dir(entry.path, entry.name):
                    st.skipped_dirs += 1
                    continue
                if one_filesystem:
                    try:
                        if entry.stat(follow_symlinks=False).st_dev != root_dev:
                            # A separate mount under the root: /home on its own
                            # partition, an NFS share, a mounted USB disk. Left
                            # alone unless asked for, because "scan my home
                            # folder" should not become a network crawl.
                            st.crossed_mounts += 1
                            continue
                    except OSError:
                        continue
                stack.append((entry.path, depth + 1))
                continue

            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue

            if stat.S_ISLNK(info.st_mode):
                # Counted, never sized: a symlink's bytes belong to its target,
                # and adding both is how a total ends up larger than the disk.
                st.symlinks += 1
                continue
            if not stat.S_ISREG(info.st_mode):
                continue

            # st_blocks is in 512-byte units by POSIX definition, regardless of
            # the filesystem's own block size, and it is taken at face value.
            #
            # An earlier version substituted st_size whenever st_blocks was 0,
            # on the theory that some filesystem somewhere might not report it.
            # That is exactly backwards: a fully sparse file reports 0 blocks
            # *correctly*, and so does a small file stored inline in its inode
            # on ext4 or btrfs. The fallback turned the one case this field
            # exists to expose - a 50 GB disk image occupying almost nothing -
            # into a 50 GB reclaim estimate that would never materialise.
            #
            # Whether st_blocks is meaningful at all is a property of the
            # filesystem, not of one file, so it is decided once per walk from
            # the totals (see WalkStats.blocks_unreliable) instead of guessed
            # per entry.
            alloc = int(getattr(info, "st_blocks", 0) or 0) * 512

            st.files += 1
            st.apparent_bytes += info.st_size
            st.allocated_bytes += alloc

            rel = os.path.relpath(entry.path, root)
            top = rel.split(os.sep)[0] if os.sep in rel else "."

            yield FileEntry(
                path=entry.path,
                parent=current,
                name=entry.name,
                ext=os.path.splitext(entry.name)[1].lower(),
                category=categorize(entry.path, entry.name),
                size=info.st_size,
                alloc=alloc,
                mtime=info.st_mtime,
                atime=info.st_atime,
                ctime=info.st_ctime,
                inode=info.st_ino,
                dev=info.st_dev,
                nlink=info.st_nlink,
                mode=info.st_mode,
                uid=info.st_uid,
                depth=depth,
                top_dir=top,
            )

    if progress is not None:
        progress("walking", 1.0, st.files)


# --- persistence -----------------------------------------------------------

FILE_COLUMNS = (
    "scan_id", "path", "parent", "name", "ext", "category", "size", "alloc",
    "mtime", "atime", "ctime", "inode", "dev", "nlink", "mode", "uid",
    "depth", "top_dir",
)
INSERT_CHUNK = 5000


def _row(scan_id: int, e: FileEntry) -> tuple:
    return (
        scan_id, e.path, e.parent, e.name, e.ext, e.category, e.size, e.alloc,
        e.mtime, e.atime, e.ctime, e.inode, e.dev, e.nlink, e.mode, e.uid,
        e.depth, e.top_dir,
    )


def scan_into_db(
    conn,
    scan_id: int,
    root: str,
    *,
    one_filesystem: bool = True,
    follow_symlinks: bool = False,
    max_depth: int = 40,
    cancel: threading.Event | None = None,
    progress: ProgressFn | None = None,
) -> WalkStats:
    """Walk `root` and bulk-insert the results, committing in chunks.

    Chunked commits, not one transaction for the whole walk: a scan of a large
    tree can run for minutes, and holding a single write transaction open that
    long blocks the agent's snapshot writes and leaves nothing on disk if the
    process is killed. Chunking bounds both.
    """
    from ..db import insert_many, transaction

    stats = WalkStats()
    buffer: list[tuple] = []

    def flush() -> None:
        if not buffer:
            return
        with transaction(conn):
            insert_many(conn, "files", FILE_COLUMNS, buffer)
        buffer.clear()

    for entry in walk(
        root,
        one_filesystem=one_filesystem,
        follow_symlinks=follow_symlinks,
        max_depth=max_depth,
        cancel=cancel,
        progress=progress,
        stats=stats,
    ):
        buffer.append(_row(scan_id, entry))
        if len(buffer) >= INSERT_CHUNK:
            flush()
    flush()
    return stats


def quick_summary(root: str, limit_seconds: float = 2.0) -> dict:
    """A bounded sample of a tree, for the CLI's 'is this worth scanning?' hint.

    Stops at a wall-clock deadline instead of a file count, because the useful
    guarantee is "this returns fast", not "this looks at N files".
    """
    deadline = time.monotonic() + limit_seconds
    stats = WalkStats()
    by_category: dict[str, int] = {}
    for entry in walk(root, stats=stats):
        by_category[entry.category] = by_category.get(entry.category, 0) + entry.alloc
        if time.monotonic() > deadline:
            break
    return {
        "sampled_files": stats.files,
        "sampled_bytes": stats.allocated_bytes,
        "complete": time.monotonic() <= deadline,
        "by_category": dict(sorted(by_category.items(), key=lambda kv: -kv[1])),
    }
