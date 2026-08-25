"""The reclaimable space a file-tree walk structurally cannot find.

On a real Linux desktop the largest recoverable wins are usually not duplicate
photos. They are the operating system's own bookkeeping:

    /var/cache/apt/archives     every .deb downloaded since install
    /var/log/journal            systemd's binary journal, capped but generous
    /var/lib/docker/overlay2    dangling layers from images built months ago
    ~/.cache/pip, ~/.npm        package caches with no upper bound at all
    /var/lib/snapd/snaps        two superseded revisions of every snap
    ~/.cache/thumbnails         a thumbnail for every image ever opened

A generic scanner sees these as ordinary files and, at best, offers to delete
some of them - which is the wrong answer twice over. Deleting individual .deb
files out of apt's cache leaves its database inconsistent. Removing a docker
overlay directory by hand corrupts the image store. Each of these subsystems
has a *correct* reclamation command, and knowing that is the difference between
a file browser and a tool that understands the machine it runs on.

So this module identifies, sizes and explains - and hands over the right
command. The system-level entries are deliberately never executed by StorageIQ:
most need root, all of them belong to another tool's state, and a storage
optimizer that runs `docker system prune` on its own initiative is a support
ticket. User-level caches under $HOME are different: they are the user's own
files, reversible through the trash, and those are offered as actions.

Every path is resolved under a `prefix` so this is testable against a synthetic
tree instead of only ever on the machine it happens to run on.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from ..util import human_bytes


@dataclass
class CacheFinding:
    """One reclaimable subsystem."""

    key: str
    title: str
    paths: list[str]
    bytes: int
    file_count: int
    safety: str                  # safe | review | root-required
    command: str                 # the correct way to reclaim it
    detail: str
    owner: str = "system"        # system | user
    actionable: bool = False     # may StorageIQ move these itself?
    extra: dict = field(default_factory=dict)

    @property
    def human(self) -> str:
        return human_bytes(self.bytes)


def _tree_size(path: Path, max_entries: int = 400_000) -> tuple[int, int]:
    """Allocated bytes and file count under a path, bounded.

    Uses st_blocks like the scanner, so a finding's figure agrees with the rest
    of the tool. Bounded because /var/lib/docker on a busy build host has
    millions of entries and this runs during an interactive scan.
    """
    total = 0
    count = 0
    stack = [path]
    while stack and count < max_entries:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            blocks = int(getattr(st, "st_blocks", 0) or 0) * 512
                            total += blocks or st.st_size
                            count += 1
                    except OSError:
                        continue
        except (OSError, PermissionError):
            continue
    return total, count


def _exists(prefix: str, path: str) -> Path | None:
    candidate = Path(prefix) / path.lstrip("/")
    return candidate if candidate.is_dir() else None


def _has(command: str) -> bool:
    return shutil.which(command) is not None


# --- individual detectors --------------------------------------------------
# Each returns a CacheFinding or None. Kept separate so a distro-specific
# addition is a new function, not a branch inside a growing one.

def _apt(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/cache/apt/archives")
    if path is None:
        return None
    size, count = _tree_size(path)
    if size == 0:
        return None
    return CacheFinding(
        key="apt-cache", title="APT package cache", paths=[str(path)],
        bytes=size, file_count=count, safety="root-required",
        command="sudo apt-get clean",
        detail="Every .deb APT has downloaded since installation. Debian and Ubuntu "
               "never clear this automatically. Removing individual files by hand "
               "leaves APT's cache index inconsistent - use the command.",
    )


def _dnf(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/cache/dnf") or _exists(prefix, "/var/cache/yum")
    if path is None:
        return None
    size, count = _tree_size(path)
    if size == 0:
        return None
    return CacheFinding(
        key="dnf-cache", title="DNF package cache", paths=[str(path)],
        bytes=size, file_count=count, safety="root-required",
        command="sudo dnf clean packages",
        detail="Downloaded RPMs and repository metadata. Safe to clear; DNF "
               "re-fetches metadata on the next transaction.",
    )


def _pacman(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/cache/pacman/pkg")
    if path is None:
        return None
    size, count = _tree_size(path)
    if size == 0:
        return None
    return CacheFinding(
        key="pacman-cache", title="Pacman package cache", paths=[str(path)],
        bytes=size, file_count=count, safety="root-required",
        command="sudo paccache -rk2" if _has("paccache") else "sudo pacman -Sc",
        detail="Arch keeps every version of every package ever installed. paccache -rk2 "
               "keeps the two most recent of each, which preserves the ability to "
               "downgrade a broken update - the reason the cache exists.",
    )


def _journal(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/log/journal")
    if path is None:
        return None
    size, count = _tree_size(path)
    if size == 0:
        return None
    return CacheFinding(
        key="journald", title="systemd journal", paths=[str(path)],
        bytes=size, file_count=count, safety="root-required",
        command="sudo journalctl --vacuum-size=200M",
        detail="systemd's binary logs. The default cap is 10% of the filesystem, so on "
               "a 1 TB disk journald will happily hold 100 GB. Vacuuming by size keeps "
               "recent logs and drops the oldest; deleting the files directly while "
               "journald has them open frees nothing until it restarts.",
        extra={"config_hint": "Set SystemMaxUse=200M in /etc/systemd/journald.conf to keep it capped."},
    )


def _coredumps(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/lib/systemd/coredump")
    if path is None:
        return None
    size, count = _tree_size(path)
    if size == 0:
        return None
    return CacheFinding(
        key="coredumps", title="systemd core dumps", paths=[str(path)],
        bytes=size, file_count=count, safety="root-required",
        command="sudo coredumpctl --vacuum-size=0" if _has("coredumpctl") else
                "sudo rm -f /var/lib/systemd/coredump/*",
        detail="Crash dumps of processes that died. A single dump of a browser can be "
               "several gigabytes. Useful only if you are actively debugging that crash.",
    )


def _snap(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/lib/snapd/snaps")
    if path is None:
        return None
    size, count = _tree_size(path)
    if size == 0:
        return None
    disabled = _disabled_snap_revisions()
    return CacheFinding(
        key="snap-revisions", title="Superseded snap revisions", paths=[str(path)],
        bytes=size, file_count=count, safety="root-required",
        command="sudo snap set system refresh.retain=2",
        detail="snapd keeps up to three revisions of every installed snap by default, "
               "each a full squashfs image. Lowering retain to 2 removes the oldest on "
               "the next refresh."
               + (f" {len(disabled)} disabled revisions are present now." if disabled else ""),
        extra={"disabled_revisions": disabled},
    )


def _disabled_snap_revisions() -> list[str]:
    """Snap revisions marked disabled - the superseded copies, precisely."""
    if not _has("snap"):
        return []
    try:
        out = subprocess.run(["snap", "list", "--all"], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 6 and "disabled" in fields[5]:
            found.append(f"{fields[0]} rev {fields[2]}")
    return found


def _flatpak(prefix: str) -> CacheFinding | None:
    path = _exists(prefix, "/var/lib/flatpak")
    home_path = Path.home() / ".local/share/flatpak"
    paths = [str(p) for p in (path, home_path if home_path.is_dir() else None) if p]
    if not paths:
        return None
    size = count = 0
    for p in paths:
        s, c = _tree_size(Path(p))
        size += s
        count += c
    if size == 0:
        return None
    return CacheFinding(
        key="flatpak-unused", title="Flatpak runtimes", paths=paths,
        bytes=size, file_count=count, safety="review",
        command="flatpak uninstall --unused",
        detail="Flatpak runtimes are shared between apps, so an unused runtime is only "
               "unused until you install something that needs it again. The command "
               "removes exactly the ones nothing currently depends on.",
    )


def _containers(prefix: str) -> CacheFinding | None:
    docker = _exists(prefix, "/var/lib/docker")
    podman = Path.home() / ".local/share/containers"
    targets = [p for p in (docker, podman if podman.is_dir() else None) if p]
    if not targets:
        return None
    size = count = 0
    for p in targets:
        s, c = _tree_size(Path(p))
        size += s
        count += c
    if size == 0:
        return None
    engine = "docker" if docker else "podman"
    return CacheFinding(
        key="container-images", title=f"{engine.title()} images and layers",
        paths=[str(p) for p in targets], bytes=size, file_count=count,
        safety="review", command=f"{engine} system prune -a --volumes",
        detail="Build layers, stopped containers and dangling images. Never remove these "
               "files directly - the overlay store is a database and hand-editing it "
               "corrupts every image on the machine. Note that `-a` removes images no "
               "container currently uses, which includes ones you will pull again.",
    )


def _old_kernels(prefix: str) -> CacheFinding | None:
    boot = _exists(prefix, "/boot")
    if boot is None:
        return None
    try:
        current = os.uname().release
    except AttributeError:
        return None
    kernels = sorted(p for p in boot.glob("vmlinuz-*") if p.is_file())
    stale = [p for p in kernels if current not in p.name]
    if len(kernels) <= 2 or not stale:
        return None
    size = 0
    modules = _exists(prefix, "/lib/modules")
    for p in stale:
        try:
            size += p.stat().st_size
        except OSError:
            continue
        if modules is not None:
            version = p.name.replace("vmlinuz-", "")
            module_dir = modules / version
            if module_dir.is_dir():
                size += _tree_size(module_dir)[0]
    if size == 0:
        return None
    return CacheFinding(
        key="old-kernels", title="Superseded kernels", paths=[str(boot)],
        bytes=size, file_count=len(stale), safety="root-required",
        command="sudo apt-get autoremove --purge" if _has("apt-get") else
                "sudo dnf remove --oldinstallonly",
        detail=f"{len(stale)} kernels other than the running {current}, plus their module "
               "trees. Keep at least one previous kernel: it is what you boot when an "
               "update leaves the new one unable to start.",
        extra={"running": current, "others": [p.name for p in stale]},
    )


# --- user-level caches -----------------------------------------------------
# These live under $HOME, belong to the user, and are reversible through the
# trash, so they are the ones StorageIQ will actually act on.

USER_CACHES = [
    (".cache/thumbnails", "Thumbnail cache", "Regenerated on demand by the file manager."),
    (".cache/pip", "pip wheel cache", "Rebuilt on the next install; `pip cache purge` also works."),
    (".npm/_cacache", "npm cache", "`npm cache clean --force` is equivalent."),
    (".cache/yarn", "Yarn cache", "Re-downloaded on the next install."),
    (".cache/go-build", "Go build cache", "`go clean -cache`. Rebuilds are slower once."),
    (".cargo/registry/cache", "Cargo registry cache", "Re-downloaded on the next build."),
    (".gradle/caches", "Gradle cache", "Large on Android projects; regenerated on build."),
    (".m2/repository", "Maven repository", "Re-downloaded on the next build - can be slow."),
    (".cache/huggingface", "Hugging Face model cache", "Model weights; re-downloading may be gigabytes."),
    (".cache/torch", "PyTorch hub cache", "Downloaded checkpoints."),
    (".cache/mozilla", "Firefox cache", "Browser cache; regenerated while browsing."),
    (".cache/google-chrome", "Chrome cache", "Browser cache; regenerated while browsing."),
    (".cache/chromium", "Chromium cache", "Browser cache; regenerated while browsing."),
    (".cache/JetBrains", "JetBrains caches", "Indexes; the IDE rebuilds them on next open."),
    (".local/share/Trash", "Desktop trash", "Files already deleted, still occupying the disk."),
]
USER_CACHE_FLOOR = 32 * 1024 * 1024      # below this, not worth a line on screen


def _user_caches(home: Path) -> list[CacheFinding]:
    findings = []
    for relative, title, detail in USER_CACHES:
        path = home / relative
        if not path.is_dir():
            continue
        size, count = _tree_size(path)
        if size < USER_CACHE_FLOOR:
            continue
        findings.append(CacheFinding(
            key=f"user-cache:{relative}", title=title, paths=[str(path)],
            bytes=size, file_count=count,
            safety="safe" if "huggingface" not in relative and "m2" not in relative else "review",
            command=f"storageiq clean --cache '{relative}'",
            detail=detail, owner="user", actionable=True,
        ))
    return findings


DETECTORS = (_apt, _dnf, _pacman, _journal, _coredumps, _snap, _flatpak,
             _containers, _old_kernels)


def detect(prefix: str = "/", home: str | os.PathLike[str] | None = None) -> list[CacheFinding]:
    """Find every reclaimable OS subsystem, largest first."""
    findings: list[CacheFinding] = []
    for detector in DETECTORS:
        try:
            found = detector(prefix)
        except Exception:
            # A detector that trips over an unreadable path or an odd distro
            # layout must not take the scan with it.
            continue
        if found is not None:
            findings.append(found)

    home_path = Path(home) if home is not None else Path.home()
    findings.extend(_user_caches(home_path))
    findings.sort(key=lambda f: -f.bytes)
    return findings


def summarize(findings: list[CacheFinding]) -> dict:
    system = [f for f in findings if f.owner == "system"]
    user = [f for f in findings if f.owner == "user"]
    return {
        "total_bytes": sum(f.bytes for f in findings),
        "system_bytes": sum(f.bytes for f in system),
        "user_bytes": sum(f.bytes for f in user),
        "actionable_bytes": sum(f.bytes for f in findings if f.actionable),
        "count": len(findings),
        "findings": [
            {
                "key": f.key, "title": f.title, "paths": f.paths, "bytes": f.bytes,
                "human": f.human, "files": f.file_count, "safety": f.safety,
                "command": f.command, "detail": f.detail, "owner": f.owner,
                "actionable": f.actionable, "extra": f.extra,
            }
            for f in findings
        ],
    }
