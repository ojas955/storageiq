"""Copy-on-write deduplication: reclaim duplicate bytes without losing a file.

On btrfs, XFS (formatted with reflink=1) and bcachefs, two files can share the
same physical extents while remaining independent inodes. Write to one and the
kernel copies the affected extent first, so neither file notices. That makes a
strictly better answer available for exact duplicates than "delete four of the
five copies":

    delete:  the bytes come back, four paths stop existing
    reflink: the bytes come back, all five paths still work

Every application that referenced those paths keeps working. Nothing has to be
restored later. This is the single most Linux-specific thing StorageIQ does,
and on a btrfs root it converts duplicate detection from a destructive
operation into a free one.

**Capability is probed, never assumed.** The obvious implementation checks the
filesystem type against a list, and it is wrong on XFS: reflink support is a
mkfs-time feature (`reflink=1`), default only since xfsprogs 5.1, so a
perfectly ordinary older XFS volume reports "xfs" and rejects the ioctl.
`supports_reflink()` therefore clones two throwaway files in the actual target
directory and reports what the kernel actually did.

**The write is never done in place.** `FICLONE` replaces the destination's
contents, so cloning directly into the duplicate means truncating a real user
file and hoping the ioctl succeeds. Instead the clone goes to a temporary file
beside the target, metadata is copied across, and the result is moved into
place with `os.rename` - atomic on POSIX. Every failure path leaves the
original untouched, because until that rename it was never opened for writing.
"""

from __future__ import annotations

import errno
import fcntl
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .hashing import same_content

# FICLONE from linux/fs.h: _IOW(0x94, 9, int). Cloning the whole file; the
# ranged variant (FICLONERANGE) is not needed for whole-file duplicates.
FICLONE = 0x40049409


@dataclass
class ReflinkResult:
    source: str
    target: str
    ok: bool
    bytes_shared: int = 0
    error: str = ""


def _clone_fd(src_fd: int, dst_fd: int) -> None:
    fcntl.ioctl(dst_fd, FICLONE, src_fd)


def supports_reflink(directory: str | os.PathLike[str]) -> tuple[bool, str]:
    """Probe whether this directory's filesystem can clone. (supported, reason).

    Runs the real ioctl on two temporary files rather than trusting the
    filesystem name, because 'xfs' alone does not answer the question - an XFS
    volume made before reflink=1 became the default will refuse.
    """
    if not hasattr(fcntl, "ioctl") or os.name != "posix":
        return False, "not a POSIX system"
    directory = Path(directory)
    if not directory.is_dir():
        directory = directory.parent
    try:
        with tempfile.TemporaryDirectory(dir=str(directory), prefix=".storageiq-probe-") as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            src.write_bytes(b"storageiq reflink probe\n" * 64)
            with open(src, "rb") as s, open(dst, "wb") as d:
                _clone_fd(s.fileno(), d.fileno())
            return True, "FICLONE succeeded"
    except OSError as exc:
        if exc.errno in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL, errno.EXDEV):
            return False, f"filesystem does not support FICLONE ({errno.errorcode.get(exc.errno, exc.errno)})"
        return False, f"probe failed: {exc.strerror}"
    except Exception as exc:            # pragma: no cover - defensive
        return False, f"probe failed: {exc}"


def free_space(path: str | os.PathLike[str]) -> int:
    st = os.statvfs(str(path))
    return st.f_bavail * (st.f_frsize or st.f_bsize)


def reflink(source: str, target: str, *, verify: bool = True) -> ReflinkResult:
    """Replace `target` with a copy-on-write clone of `source`.

    Preconditions checked, in this order, because each one is a way this
    operation could silently destroy data:

    1. Both are regular files on the same device (FICLONE cannot cross one).
    2. They are byte-identical - verified by reading, not by trusting an
       earlier hash. This is the last moment before a user file is replaced,
       and a file can change between the scan and the action.
    3. The target is not a symlink, and not multiply hard-linked (replacing it
       by rename would break the other names rather than update them).
    """
    src_path, dst_path = Path(source), Path(target)

    try:
        src_stat = src_path.lstat()
        dst_stat = dst_path.lstat()
    except OSError as exc:
        return ReflinkResult(source, target, False, error=f"stat failed: {exc.strerror}")

    if not (stat.S_ISREG(src_stat.st_mode) and stat.S_ISREG(dst_stat.st_mode)):
        return ReflinkResult(source, target, False, error="not both regular files")
    if src_stat.st_dev != dst_stat.st_dev:
        return ReflinkResult(source, target, False, error="different filesystems - FICLONE cannot cross")
    if (src_stat.st_dev, src_stat.st_ino) == (dst_stat.st_dev, dst_stat.st_ino):
        return ReflinkResult(source, target, False, error="already the same inode")
    if dst_stat.st_nlink > 1:
        return ReflinkResult(source, target, False,
                             error=f"target has {dst_stat.st_nlink} hard links - replacing it "
                                   "would orphan the other names")
    if verify and not same_content(str(src_path), str(dst_path)):
        return ReflinkResult(source, target, False, error="contents differ - refusing to clone")

    before = free_space(dst_path.parent)
    tmp_fd = None
    tmp_name = ""
    try:
        tmp_fd, tmp_name = tempfile.mkstemp(dir=str(dst_path.parent), prefix=".storageiq-clone-")
        with open(str(src_path), "rb") as src_file:
            _clone_fd(src_file.fileno(), tmp_fd)
        os.close(tmp_fd)
        tmp_fd = None

        # Carry the target's identity across: the file keeps its own mode,
        # owner and timestamps, and only its extents are now shared.
        shutil.copystat(str(dst_path), tmp_name)
        try:
            os.chown(tmp_name, dst_stat.st_uid, dst_stat.st_gid)
        except (PermissionError, OSError):
            pass  # not root; the file is already owned by us in the normal case

        os.rename(tmp_name, str(dst_path))   # atomic on POSIX
        tmp_name = ""
    except OSError as exc:
        if tmp_fd is not None:
            os.close(tmp_fd)
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        detail = errno.errorcode.get(exc.errno, str(exc.errno))
        return ReflinkResult(source, target, False, error=f"FICLONE failed ({detail}): {exc.strerror}")

    after = free_space(dst_path.parent)
    # Measured, not assumed. After a clone both inodes still report the full
    # st_blocks - shared extents are charged to every reference - so the only
    # honest figure for space recovered is the change in filesystem free space.
    return ReflinkResult(source, target, True, bytes_shared=max(0, after - before))


def reflink_group(paths: list[str], keeper: str, *, verify: bool = True) -> dict:
    """Point every copy in a duplicate group at the keeper's extents."""
    results = [reflink(keeper, path, verify=verify) for path in paths if path != keeper]
    return {
        "keeper": keeper,
        "attempted": len(results),
        "succeeded": sum(1 for r in results if r.ok),
        "bytes_reclaimed": sum(r.bytes_shared for r in results),
        "failures": [{"target": r.target, "error": r.error} for r in results if not r.ok],
    }
