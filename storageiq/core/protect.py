"""The safety interlock: what this tool refuses to touch, and why.

Every recommendation in StorageIQ is produced by a heuristic or a model, and
neither is ever going to be right often enough to earn unsupervised delete
permission on a Linux system. So the destructive path is gated by a deny-list
that runs *after* all the clever scoring and can only ever say no.

The rules fall into five groups:

1. **The OS itself.** /boot, /etc, /usr, /bin, package manager databases. A
   file under /usr/share can look exactly like a stale duplicate - it is a
   documentation file no one has opened in three years - and removing it
   corrupts a package. Files under these trees belong to the package manager,
   and the correct tool for reclaiming them is `apt`/`dnf`/`pacman`.

2. **Kernel pseudo-filesystems.** /proc, /sys, /dev. Reading these is
   meaningless and unlinking in them can wedge a driver.

3. **Credentials.** ~/.ssh, ~/.gnupg, ~/.aws, key material by name. Small
   files that will never show up as "big wins", but a heuristic that finds
   `id_rsa.old` unused for two years is technically correct and practically
   catastrophic.

4. **Live state.** Files a running process holds open, read from /proc/*/fd.
   Timestamps say a VM disk image or an active SQLite database is untouched;
   the open file descriptor says otherwise, and the fd is right.

5. **Our own state.** The scan database and quarantine directory. A storage
   optimizer that trashes its own undo journal has removed the ability to
   reverse the operation it is performing.

`nlink > 1` gets special handling rather than a refusal: removing one of five
hard links frees no space at all. That is not dangerous, it is *dishonest* - so
the guard downgrades the reclaim estimate to zero and says why, instead of
promising bytes that will not arrive.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import linuxfs

# --- group 1 & 2: the operating system ------------------------------------
SYSTEM_PREFIXES = (
    "/boot", "/efi", "/etc", "/usr", "/bin", "/sbin", "/lib", "/lib32",
    "/lib64", "/libx32", "/proc", "/sys", "/dev", "/run", "/nix", "/snap",
    "/var/lib/dpkg", "/var/lib/rpm", "/var/lib/pacman", "/var/lib/flatpak",
    "/var/lib/snapd", "/var/lib/systemd", "/var/db", "/System", "/Library",
    "/private/var/db",
)

# --- group 3: credentials and identity ------------------------------------
SECRET_DIR_NAMES = {
    ".ssh", ".gnupg", ".password-store", ".aws", ".kube", ".docker",
    ".config/gcloud", ".mozilla/firefox", ".pki", ".cert", ".age",
}
SECRET_NAME_HINTS = (
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "authorized_keys",
    "known_hosts", "credentials", "wallet.dat", "keystore", "secring",
    ".env", ".netrc", ".pgpass", ".my.cnf", "kubeconfig",
)
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keytab", ".gpg", ".kdbx")

# Shell and session files that live loose in $HOME. Small, often "unused" by
# atime for months, and losing one breaks the user's login environment.
HOME_CRITICAL = {
    ".bashrc", ".bash_profile", ".profile", ".zshrc", ".zprofile", ".zshenv",
    ".xinitrc", ".xsession", ".Xauthority", ".gitconfig", ".vimrc", ".inputrc",
    ".face", ".pam_environment",
}

# Repository internals. `.git/objects` is full of files that are old, opaque,
# and frequently identical across worktrees - a duplicate finder's dream and a
# developer's nightmare. `git gc` is the tool for that job, not this one.
VCS_DIR_NAMES = {".git", ".svn", ".hg", ".bzr", "_darcs"}

SEVERITY_ORDER = {"allow": 0, "caution": 1, "deny": 2}


@dataclass
class Verdict:
    """The outcome of guarding a single path."""

    path: str
    decision: str            # allow | caution | deny
    reason: str = ""
    reclaim_override: int | None = None   # set to 0 for extra hard links

    @property
    def allowed(self) -> bool:
        return self.decision != "deny"


@lru_cache(maxsize=1)
def _path_dirs() -> tuple[str, ...]:
    return tuple(p for p in os.environ.get("PATH", "").split(":") if p.startswith("/"))


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def _normalise(path: str) -> str:
    """Strip the /private prefix Darwin puts in front of /etc, /var and /tmp.

    Without this the deny-list is bypassable on macOS: realpath("/etc/hosts")
    returns "/private/etc/hosts", which matches no entry, so a symlink pointing
    at a system file resolved to something the guard happily allowed. Linux is
    unaffected - /etc is a real directory there - which is exactly why it went
    unnoticed until a test asserted it.
    """
    if path.startswith("/private/"):
        return path[len("/private"):]
    return path


class Guard:
    """Decides whether a path may be acted on. Constructed once per batch.

    The expensive input - the set of currently open files - is read once at
    construction and reused, because scanning /proc/*/fd for every candidate in
    a 4,000-file cleanup plan would dominate the runtime. The trade-off is a
    snapshot that can go stale during a long batch; `refresh_open_files()`
    exists for callers that want to re-check right before committing.
    """

    def __init__(
        self,
        *,
        protected_dirs: list[str] | None = None,
        check_open_files: bool = True,
        require_ownership: bool = True,
    ) -> None:
        self.extra_protected = [os.path.realpath(p) for p in (protected_dirs or [])]
        self.require_ownership = require_ownership
        self.uid = os.getuid()
        self.open_files: set[str] = linuxfs.open_file_paths() if check_open_files else set()
        self.mountpoints = {m.mountpoint for m in linuxfs.read_mounts()}
        self.home = str(Path.home())

    def refresh_open_files(self) -> None:
        self.open_files = linuxfs.open_file_paths()

    # -- the single entry point --------------------------------------------
    def check(self, path: str | os.PathLike[str]) -> Verdict:
        raw = str(path)
        p = os.path.abspath(raw)

        # Resolve symlinks for the *containment* tests only. We deliberately
        # act on the link itself, not its target, but a symlink pointing into
        # /etc must not be a way to smuggle a system path past the deny-list.
        real = os.path.realpath(p)

        for candidate in (p, real, _normalise(p), _normalise(real)):
            for prefix in SYSTEM_PREFIXES:
                if _under(candidate, prefix):
                    return Verdict(raw, "deny", f"system path owned by the OS or a package manager ({prefix})")

        if p in self.mountpoints or real in self.mountpoints:
            return Verdict(raw, "deny", "this is a mount point, not a file")

        if p in ("/", self.home):
            return Verdict(raw, "deny", "refusing to act on a filesystem root or the home directory itself")

        for protected in self.extra_protected:
            if _under(real, protected):
                return Verdict(raw, "deny", f"inside a protected directory ({protected})")

        parts = Path(p).parts
        if any(part in VCS_DIR_NAMES for part in parts):
            return Verdict(raw, "deny", "version-control internals - use `git gc` to reclaim these")

        # Credentials: match on the directory chain and on the file name, since
        # both `~/.ssh/anything` and a stray `backup-id_rsa` matter.
        rel_parts = set(parts)
        if rel_parts & {d.split("/")[0] for d in SECRET_DIR_NAMES} & set(parts):
            for secret_dir in SECRET_DIR_NAMES:
                if _under(p, os.path.join(self.home, secret_dir)):
                    return Verdict(raw, "deny", f"credential store ({secret_dir})")
        name = os.path.basename(p)
        lowered = name.lower()
        if lowered in HOME_CRITICAL and os.path.dirname(p) == self.home:
            return Verdict(raw, "deny", "shell or session configuration file")
        if any(hint in lowered for hint in SECRET_NAME_HINTS) or lowered.endswith(SECRET_SUFFIXES):
            return Verdict(raw, "deny", "looks like key material or credentials")

        try:
            st = os.lstat(p)
        except FileNotFoundError:
            return Verdict(raw, "deny", "no longer exists")
        except OSError as exc:
            return Verdict(raw, "deny", f"cannot stat: {exc.strerror}")

        if stat.S_ISDIR(st.st_mode):
            return Verdict(raw, "deny", "directories are never acted on individually")
        if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            return Verdict(raw, "deny", "not a regular file")

        if st.st_mode & (stat.S_ISUID | stat.S_ISGID):
            return Verdict(raw, "deny", "setuid/setgid binary")

        if self.require_ownership and st.st_uid != self.uid and self.uid != 0:
            return Verdict(raw, "deny", "owned by another user")

        if os.path.dirname(p) in _path_dirs():
            return Verdict(raw, "deny", "executable on $PATH")

        if p in self.open_files or real in self.open_files:
            return Verdict(raw, "deny", "currently open by a running process")

        # Not a refusal - an honesty correction. Removing one link of a
        # multiply-linked inode frees nothing until the last one goes.
        if not stat.S_ISLNK(st.st_mode) and st.st_nlink > 1:
            return Verdict(
                raw, "caution",
                f"hard-linked {st.st_nlink} times - removing this copy frees no space",
                reclaim_override=0,
            )

        return Verdict(raw, "allow")

    def filter(self, paths: list[str]) -> tuple[list[Verdict], list[Verdict]]:
        """Split a candidate list into (actionable, refused)."""
        verdicts = [self.check(p) for p in paths]
        return ([v for v in verdicts if v.allowed], [v for v in verdicts if not v.allowed])


def contained(root: str | os.PathLike[str], target: str | os.PathLike[str]) -> bool:
    """True when `target` resolves to somewhere inside `root`.

    Used on every path arriving from the HTTP API. `../` traversal, absolute
    paths and symlink escapes all reduce to the same question, and realpath on
    both sides is the answer to all three.
    """
    root_real = os.path.realpath(str(root))
    target_real = os.path.realpath(str(target))
    return _under(target_real, root_real)
