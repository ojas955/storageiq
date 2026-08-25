"""Linux filesystem introspection: mounts, capacity, device class, atime policy.

This is the module that makes StorageIQ a *Linux* tool rather than a portable
file walker. Four things are read straight from the kernel:

`/proc/mounts`
    The authoritative mount table, including per-mount options. `df` output is
    a formatted view of the same thing and is locale-dependent; the procfs file
    is not.

Mount options
    **This is the important one.** Almost every Linux mount today uses
    `relatime`, where `st_atime` is only rewritten if the old atime is more
    than 24h old or predates mtime. Plenty of laptops and all flash-conscious
    setups go further and use `noatime`, where atime never moves at all. So a
    "last accessed" timestamp on Linux ranges from *approximate* to *outright
    fiction*, and a staleness score that trusts it inherits that. We read the
    policy per mount and report the resulting confidence honestly - and the
    inotify agent (see core.watcher) exists to supply the signal atime cannot.

`/sys/block/<dev>/queue/rotational`
    Whether the backing device is spinning rust. It decides hashing
    concurrency: on NVMe, parallel reads overlap and 8-16 workers is a win; on
    a 5400 rpm disk the same fan-out turns sequential reads into a seek storm
    and makes the scan slower.

`statvfs`
    Capacity. Note `f_bfree` vs `f_bavail`: ext4 reserves 5% of a filesystem
    for root, so a "0 bytes free" desktop still has gigabytes of `f_bfree`.
    Users hit the `f_bavail` wall, so that is the number this tool plans
    against.

Everything degrades on non-Linux (development happens on macOS too): the
procfs readers return empty, callers fall back to `statvfs` and `mount`, and
`is_linux()` lets features that genuinely cannot work announce themselves
instead of silently misbehaving.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROC_MOUNTS = Path("/proc/mounts")
SYS_BLOCK = Path("/sys/block")

# Filesystems that support copy-on-write clones via the FICLONE ioctl. Cloning
# a duplicate instead of deleting it reclaims the bytes while both paths keep
# working - see core.reflink.
REFLINK_FS = {"btrfs", "xfs", "ocfs2", "bcachefs", "overlay", "apfs", "zfs"}

# Pseudo and network filesystems. Walking these is pointless (procfs), harmful
# (a scan of /sys can block on a driver read), or an unpleasant surprise (an
# NFS mount under $HOME turning a local scan into a network crawl).
PSEUDO_FS = {
    "proc", "sysfs", "devtmpfs", "devpts", "tmpfs", "securityfs", "cgroup",
    "cgroup2", "pstore", "efivarfs", "bpf", "debugfs", "tracefs", "configfs",
    "fusectl", "mqueue", "hugetlbfs", "ramfs", "autofs", "binfmt_misc",
    "squashfs", "fuse.gvfsd-fuse", "fuse.portal", "nsfs", "rpc_pipefs",
}
NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "sshfs", "fuse.sshfs", "ceph", "glusterfs"}


def is_linux() -> bool:
    return platform.system() == "Linux"


@dataclass
class Mount:
    """One row of the mount table."""

    device: str
    mountpoint: str
    fstype: str
    options: list[str] = field(default_factory=list)

    @property
    def atime_policy(self) -> str:
        """'noatime' | 'relatime' | 'strictatime' | 'unknown'.

        The kernel's default since 2.6.30 is relatime, and it is not always
        listed explicitly in /proc/mounts, so an absence of all three markers
        on a real Linux mount means relatime rather than strict.
        """
        opts = set(self.options)
        if "noatime" in opts or "nodiratime" in opts:
            return "noatime"
        if "strictatime" in opts:
            return "strictatime"
        if "relatime" in opts:
            return "relatime"
        return "relatime" if is_linux() else "unknown"

    @property
    def atime_confidence(self) -> float:
        """How much a staleness score may lean on st_atime, in [0, 1].

        Consumed by ai.staleness, which blends atime and mtime by this weight
        instead of picking one. Under `noatime` the atime field still contains
        *something* (usually a copy of mtime), which is precisely why a naive
        reader is fooled: it looks like a plausible timestamp.
        """
        return {"strictatime": 1.0, "relatime": 0.75, "noatime": 0.0}.get(self.atime_policy, 0.5)

    @property
    def supports_reflink(self) -> bool:
        return self.fstype in REFLINK_FS

    @property
    def is_network(self) -> bool:
        return self.fstype in NETWORK_FS or self.fstype.startswith(("nfs", "cifs"))

    @property
    def is_pseudo(self) -> bool:
        return self.fstype in PSEUDO_FS

    @property
    def read_only(self) -> bool:
        return "ro" in self.options


def read_mounts() -> list[Mount]:
    """Parse /proc/mounts, falling back to `mount` output off Linux."""
    if PROC_MOUNTS.is_file():
        try:
            return _parse_proc_mounts(PROC_MOUNTS.read_text(errors="replace"))
        except OSError:
            pass
    return _mount_command_fallback()


def _parse_proc_mounts(text: str) -> list[Mount]:
    mounts: list[Mount] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        device, mountpoint, fstype, opts = parts[0], parts[1], parts[2], parts[3]
        mounts.append(Mount(
            device=_unescape(device),
            # procfs octal-escapes spaces and tabs in paths; an automounted
            # "/media/My Drive" arrives as "/media/My\040Drive".
            mountpoint=_unescape(mountpoint),
            fstype=fstype,
            options=opts.split(","),
        ))
    return mounts


def _unescape(value: str) -> str:
    """Decode the \\040-style octal escapes procfs uses for whitespace."""
    if "\\" not in value:
        return value
    out, i = [], 0
    while i < len(value):
        if value[i] == "\\" and i + 3 < len(value) and value[i + 1:i + 4].isdigit():
            out.append(chr(int(value[i + 1:i + 4], 8)))
            i += 4
        else:
            out.append(value[i])
            i += 1
    return "".join(out)


def _mount_command_fallback() -> list[Mount]:
    """`mount` output parser for macOS/BSD, used only for local development."""
    exe = shutil.which("mount")
    if not exe:
        return []
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    mounts = []
    for line in out.splitlines():
        # "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)"
        if " on " not in line:
            continue
        device, _, rest = line.partition(" on ")
        mountpoint, _, opts = rest.partition(" (")
        fields = [o.strip() for o in opts.rstrip(")").split(",")]
        fstype = fields[0] if fields else "unknown"
        options = fields[1:]
        if "read-only" in options:
            options.append("ro")
        mounts.append(Mount(device.strip(), mountpoint.strip(), fstype, options))
    return mounts


def mount_for_path(path: str | os.PathLike[str], mounts: list[Mount] | None = None) -> Mount | None:
    """Longest-prefix match of a path against the mount table.

    Longest prefix, not first match: with `/` and `/home` both mounted, a path
    under /home belongs to the /home mount, and matching `/` first would report
    the wrong filesystem type, the wrong free space and the wrong atime policy.
    """
    target = os.path.realpath(str(path))
    table = mounts if mounts is not None else read_mounts()
    best: Mount | None = None
    for m in table:
        mp = m.mountpoint
        if target == mp or target.startswith(mp.rstrip("/") + "/"):
            if best is None or len(mp) > len(best.mountpoint):
                best = m
    return best


@dataclass
class DiskUsage:
    total: int
    used: int
    free: int          # available to an unprivileged user (f_bavail)
    reserved: int      # root-reserved bytes the user can never have
    mountpoint: str
    fstype: str
    device: str

    @property
    def percent_used(self) -> float:
        return 100.0 * self.used / self.total if self.total else 0.0


def disk_usage(path: str | os.PathLike[str]) -> DiskUsage:
    """Capacity for the filesystem holding `path`.

    `used` is computed as total - free_to_root, matching what `df` prints, and
    `free` is the unprivileged figure. Reporting the difference explicitly is
    the point: on a 5%-reserved ext4 root, that gap is where "df says 3 GB free
    but writes are failing" comes from.
    """
    st = os.statvfs(str(path))
    frsize = st.f_frsize or st.f_bsize
    total = st.f_blocks * frsize
    free_root = st.f_bfree * frsize
    free_user = st.f_bavail * frsize
    m = mount_for_path(path)
    return DiskUsage(
        total=total,
        used=total - free_root,
        free=free_user,
        reserved=max(0, free_root - free_user),
        mountpoint=m.mountpoint if m else _fallback_mountpoint(path),
        fstype=m.fstype if m else "unknown",
        device=m.device if m else "unknown",
    )


def _fallback_mountpoint(path: str | os.PathLike[str]) -> str:
    """Walk up until st_dev changes - the POSIX definition of a mount point."""
    p = Path(os.path.realpath(str(path)))
    try:
        dev = p.stat().st_dev
    except OSError:
        return "/"
    while p.parent != p:
        try:
            if p.parent.stat().st_dev != dev:
                return str(p)
        except OSError:
            break
        p = p.parent
    return "/"


@lru_cache(maxsize=64)
def is_rotational(device: str) -> bool | None:
    """True for spinning disks, False for flash, None when unknowable.

    Resolves a device node like /dev/nvme0n1p2 or /dev/mapper/vg-root back to
    the block device that owns the queue knobs. dm/LVM devices have no
    `rotational` of their own worth trusting, so we follow `slaves/` down to a
    physical device.
    """
    if not device.startswith("/dev/") or not SYS_BLOCK.exists():
        return None
    name = os.path.basename(os.path.realpath(device))
    for candidate in (name, _strip_partition(name)):
        flag = SYS_BLOCK / candidate / "queue" / "rotational"
        if flag.is_file():
            try:
                return flag.read_text().strip() == "1"
            except OSError:
                return None
        slaves = SYS_BLOCK / candidate / "slaves"
        if slaves.is_dir():
            for child in sorted(slaves.iterdir()):
                inner = SYS_BLOCK / child.name / "queue" / "rotational"
                if inner.is_file():
                    try:
                        return inner.read_text().strip() == "1"
                    except OSError:
                        return None
    return None


def _strip_partition(name: str) -> str:
    """nvme0n1p2 -> nvme0n1, sda3 -> sda, mmcblk0p1 -> mmcblk0."""
    if "p" in name and name[-1].isdigit() and any(name.startswith(p) for p in ("nvme", "mmcblk", "loop")):
        head, _, tail = name.rpartition("p")
        if tail.isdigit():
            return head
    return name.rstrip("0123456789") or name


def suggested_hash_workers(device: str, configured: int) -> int:
    """Clamp hashing concurrency to what the device class can actually use.

    Duplicate hashing is latency-bound, and CPython drops the GIL during reads,
    so threads help - but only on flash. Fanning 8 readers across a spinning
    disk converts a sequential read into a seek storm; measurements on a 7200
    rpm SATA disk had 8 workers running *slower* than 2.
    """
    rot = is_rotational(device)
    if rot is True:
        return min(configured, 2)
    if rot is False:
        return min(max(configured, 4), 32)
    return min(configured, 8)


def open_file_paths() -> set[str]:
    """Absolute paths currently held open by any process this user can see.

    Read from /proc/<pid>/fd, which on Linux is a directory of symlinks to the
    open files. Used as a hard safety interlock: a file being written right now
    is not a stale file, whatever its timestamps say, and trashing an open
    database or a running VM image is the kind of mistake a storage tool only
    gets to make once.

    Returns an empty set off Linux, so callers must treat it as an *additional*
    guard rather than the only one.
    """
    paths: set[str] = set()
    proc = Path("/proc")
    if not proc.is_dir():
        return paths
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        fd_dir = entry / "fd"
        try:
            for fd in fd_dir.iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                # Sockets and pipes read back as "socket:[12345]" - not paths.
                if target.startswith("/") and not target.startswith(("/proc/", "/sys/", "/dev/")):
                    paths.add(target)
        except (OSError, PermissionError):
            # Other users' processes are unreadable without privileges. That is
            # fine and expected; we guard what we can see.
            continue
    return paths


def same_filesystem(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    """Whether two paths live on one device - i.e. whether rename() can work.

    Every move in this project checks this first. `os.rename` across devices
    raises EXDEV, and the naive fix (copy then unlink) is a different operation
    with different failure modes: it needs the space to exist twice, briefly.
    """
    try:
        return os.stat(str(a)).st_dev == os.stat(str(b)).st_dev
    except OSError:
        return False


def describe_environment() -> dict:
    """One-shot summary of what we are running on, for the dashboard header."""
    mounts = [m for m in read_mounts() if not m.is_pseudo]
    return {
        "linux": is_linux(),
        "kernel": platform.release(),
        "system": platform.system(),
        "mounts": [
            {
                "device": m.device,
                "mountpoint": m.mountpoint,
                "fstype": m.fstype,
                "atime_policy": m.atime_policy,
                "atime_confidence": m.atime_confidence,
                "supports_reflink": m.supports_reflink,
                "read_only": m.read_only,
                "rotational": is_rotational(m.device),
            }
            for m in mounts
        ],
    }
