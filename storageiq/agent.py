"""Background telemetry: capacity snapshots on a timer, access events via inotify.

Two jobs, both of which exist because a point-in-time scan cannot answer the
questions users actually have.

**Capacity snapshots** turn forecasting from extrapolating a curve reconstructed
out of file timestamps into trending a real measured series. A systemd timer
firing daily costs a statvfs call per mount and, after a fortnight, upgrades
every forecast on the machine from "low confidence" to "high".

**Access events** are the answer to Linux's `relatime` problem. The kernel only
refreshes `st_atime` when the stored value is over 24h old or predates mtime,
and on a `noatime` mount it never refreshes it at all - so the timestamp this
entire category of tool leans on is somewhere between coarse and fictional.
inotify reports the opens as they happen. Running a watcher for a week produces
ground truth about what is actually being used, which is a strictly better input
than a heuristic over a timestamp the kernel stopped maintaining.

inotify is called through ctypes rather than a third-party binding. It is three
syscalls, the dependency would be one more thing to install on a server, and
being explicit about the buffer parsing makes the watch-limit behaviour - the
part that actually bites in production - visible rather than hidden.
"""

from __future__ import annotations

import ctypes
import os
import platform
import struct
import time
from pathlib import Path

from .config import Settings
from .core import linuxfs
from .db import connect, insert, transaction
from .util import now_ts

# From <sys/inotify.h>
IN_ACCESS = 0x00000001
IN_MODIFY = 0x00000002
IN_ATTRIB = 0x00000004
IN_OPEN = 0x00000020
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_IGNORED = 0x00008000
IN_ISDIR = 0x40000000
IN_NONBLOCK = 0x00000800

WATCH_MASK = IN_OPEN | IN_MODIFY | IN_ATTRIB | IN_CREATE
EVENT_HEADER = struct.Struct("iIII")     # wd, mask, cookie, len

# One row per path per hour is plenty: the question this data answers is "was
# this touched in the last N days", and recording every open of a file a build
# reads in a loop would write tens of thousands of identical rows.
DEDUPE_SECONDS = 3600
FLUSH_SECONDS = 30
FLUSH_ROWS = 500


# --- capacity snapshots ----------------------------------------------------

def run_once(settings: Settings | None = None) -> int:
    """Record one capacity reading per real mount. This is the timer's job."""
    settings = (settings or Settings.load()).ensure_dirs()
    conn = connect(settings.db_path)
    host = platform.node()
    recorded = 0

    seen: set[str] = set()
    for mount in linuxfs.read_mounts():
        if mount.is_pseudo or mount.is_network or mount.read_only:
            continue
        if mount.mountpoint in seen:
            continue
        seen.add(mount.mountpoint)
        try:
            usage = linuxfs.disk_usage(mount.mountpoint)
        except OSError:
            continue
        if usage.total <= 0:
            continue
        with transaction(conn):
            insert(conn, "snapshots", {
                "host": host, "mountpoint": usage.mountpoint, "ts": now_ts(),
                "total": usage.total, "used": usage.used, "free": usage.free,
                "source": "agent",
            })
        recorded += 1

    # Off Linux there is no /proc/mounts, so fall back to the filesystem holding
    # $HOME. One useful reading beats none.
    if recorded == 0:
        usage = linuxfs.disk_usage(str(Path.home()))
        with transaction(conn):
            insert(conn, "snapshots", {
                "host": host, "mountpoint": usage.mountpoint, "ts": now_ts(),
                "total": usage.total, "used": usage.used, "free": usage.free,
                "source": "agent",
            })
        recorded = 1
    return recorded


# --- inotify watcher -------------------------------------------------------

class InotifyUnavailable(RuntimeError):
    pass


class Inotify:
    """Minimal inotify wrapper over libc via ctypes."""

    def __init__(self) -> None:
        if platform.system() != "Linux":
            raise InotifyUnavailable("inotify is a Linux kernel interface")
        self.libc = ctypes.CDLL("libc.so.6", use_errno=True)
        self.fd = self.libc.inotify_init1(0)
        if self.fd < 0:
            raise InotifyUnavailable(os.strerror(ctypes.get_errno()))
        self.watches: dict[int, str] = {}

    def add(self, path: str, mask: int = WATCH_MASK) -> int | None:
        wd = self.libc.inotify_add_watch(self.fd, path.encode(), mask)
        if wd < 0:
            errno = ctypes.get_errno()
            if errno == 28:      # ENOSPC - the watch limit, not a full disk
                raise InotifyUnavailable(
                    "ran out of inotify watches. Each watched directory costs one, and the "
                    "default limit is 8192 on many distributions. Raise it with:\n"
                    "  sudo sysctl fs.inotify.max_user_watches=262144"
                )
            return None
        self.watches[wd] = path
        return wd

    def add_tree(self, root: str, max_watches: int = 8000) -> int:
        """Watch a directory and its subdirectories, bounded.

        inotify is not recursive - one watch covers one directory. A whole home
        directory can be tens of thousands of directories, so the count is
        capped and the shortfall reported rather than silently watching a
        random subset.
        """
        added = 0
        for current, dirnames, _files in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in {".git", "node_modules", "__pycache__"}]
            if self.add(current) is not None:
                added += 1
            if added >= max_watches:
                break
        return added

    def read_events(self, buffer_size: int = 8192) -> list[tuple[str, int]]:
        """Block until events arrive; return (path, mask) pairs."""
        data = os.read(self.fd, buffer_size)
        events: list[tuple[str, int]] = []
        offset = 0
        while offset + EVENT_HEADER.size <= len(data):
            wd, mask, _cookie, length = EVENT_HEADER.unpack_from(data, offset)
            offset += EVENT_HEADER.size
            raw_name = data[offset:offset + length].split(b"\x00", 1)[0]
            offset += length
            directory = self.watches.get(wd)
            if directory is None or mask & IN_IGNORED:
                continue
            name = raw_name.decode("utf-8", errors="replace")
            path = os.path.join(directory, name) if name else directory
            if mask & IN_ISDIR:
                # A new subdirectory needs its own watch or everything created
                # inside it afterwards is invisible.
                if mask & IN_CREATE:
                    self.add(path)
                continue
            events.append((path, mask))
        return events

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


def _kind(mask: int) -> str:
    if mask & IN_MODIFY:
        return "modify"
    if mask & IN_ATTRIB:
        return "attrib"
    return "open"


def watch(settings: Settings | None = None, path: str = "~") -> int:
    """Run the watcher in the foreground until interrupted."""
    settings = (settings or Settings.load()).ensure_dirs()
    root = os.path.abspath(os.path.expanduser(path))
    conn = connect(settings.db_path)

    try:
        notifier = Inotify()
    except InotifyUnavailable as exc:
        print(f"inotify unavailable: {exc}")
        return 1

    watched = notifier.add_tree(root)
    print(f"watching {watched:,} directories under {root}")

    pending: list[tuple[str, float, str]] = []
    last_seen: dict[str, float] = {}
    last_flush = time.monotonic()

    def flush() -> None:
        if not pending:
            return
        with transaction(conn):
            conn.executemany(
                "INSERT INTO access_events (path, ts, kind) VALUES (?,?,?)", pending
            )
        pending.clear()

    try:
        while True:
            for event_path, mask in notifier.read_events():
                now = time.time()
                if now - last_seen.get(event_path, 0.0) < DEDUPE_SECONDS:
                    continue
                last_seen[event_path] = now
                pending.append((event_path, now, _kind(mask)))
            if len(pending) >= FLUSH_ROWS or time.monotonic() - last_flush > FLUSH_SECONDS:
                flush()
                last_flush = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        flush()
        notifier.close()
    return 0


# --- systemd integration ---------------------------------------------------

SNAPSHOT_SERVICE = """[Unit]
Description=StorageIQ capacity snapshot
Documentation=https://github.com/{repo}

[Service]
Type=oneshot
ExecStart={executable} -m storageiq.cli agent
# The agent only reads statvfs and writes to the user's own state directory.
PrivateTmp=true
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths={state_dir}
"""

SNAPSHOT_TIMER = """[Unit]
Description=Daily StorageIQ capacity snapshot

[Timer]
OnCalendar=daily
# Without this, a machine that is asleep at the scheduled time simply skips the
# reading, and the forecast quietly develops gaps exactly on the days a laptop
# was not in use.
Persistent=true
RandomizedDelaySec=30m

[Install]
WantedBy=timers.target
"""

WATCH_SERVICE = """[Unit]
Description=StorageIQ access telemetry (inotify)
Documentation=https://github.com/{repo}

[Service]
Type=simple
ExecStart={executable} -m storageiq.cli agent --watch --path %h
Restart=on-failure
RestartSec=30
Nice=10
# Watching is idle almost all the time; keep it out of the way of real work.
IOSchedulingClass=idle
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths={state_dir}

[Install]
WantedBy=default.target
"""

REPO = "ojasbayas/storageiq"


def install_units(target_dir: str | os.PathLike[str] | None = None) -> list[str]:
    """Write systemd *user* units. No root, no system-wide install.

    User units, deliberately: this watches one person's home directory and
    writes to one person's state directory. A system unit would need root for
    something that needs no privileges at all, and on a shared machine it would
    be the wrong scope entirely.
    """
    settings = Settings.load().ensure_dirs()
    directory = Path(target_dir) if target_dir else Path.home() / ".config/systemd/user"
    directory.mkdir(parents=True, exist_ok=True)

    import sys
    context = {
        "executable": sys.executable,
        "state_dir": str(settings.db_path.parent),
        "repo": REPO,
    }
    written = []
    for name, template in (("storageiq-snapshot.service", SNAPSHOT_SERVICE),
                           ("storageiq-snapshot.timer", SNAPSHOT_TIMER),
                           ("storageiq-watch.service", WATCH_SERVICE)):
        path = directory / name
        path.write_text(template.format(**context), encoding="utf-8")
        written.append(str(path))
    return written
