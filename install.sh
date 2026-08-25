#!/usr/bin/env bash
# StorageIQ installer.
#
# Deliberately boring: a virtualenv, a pip install, and an optional pair of
# systemd *user* units. No root anywhere in the default path - nothing this
# tool does needs privileges, and a storage optimizer asking for sudo on its
# first run has already made the wrong first impression.
set -euo pipefail

BLUE=$'\033[34m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RESET=$'\033[0m'
say()  { printf '%s==>%s %s\n' "$BLUE" "$RESET" "$1"; }
warn() { printf '%s warn%s %s\n' "$YELLOW" "$RESET" "$1"; }
ok()   { printf '%s  ok%s %s\n' "$GREEN" "$RESET" "$1"; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${STORAGEIQ_VENV:-$HERE/.venv}"

if [[ "$(uname -s)" != "Linux" ]]; then
  warn "This is not Linux. StorageIQ installs and runs, but the kernel-level"
  warn "features - /proc/mounts, atime policy, reflink, inotify, OS cache"
  warn "detection - stay inactive. 'storageiq doctor' will tell you which."
fi

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python3 not found. Install it with your package manager:" >&2
  echo "  apt install python3 python3-venv   # Debian/Ubuntu" >&2
  echo "  dnf install python3               # Fedora" >&2
  echo "  pacman -S python                  # Arch" >&2
  exit 1
fi

VERSION="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
say "Using $PYTHON ($VERSION)"

if [[ ! -d "$VENV" ]]; then
  say "Creating a virtualenv in $VENV"
  # python3-venv is a separate package on Debian and its absence is the single
  # most common failure here, so name it rather than letting venv's own error
  # be the whole explanation.
  "$PYTHON" -m venv "$VENV" 2>/dev/null || {
    echo "Could not create a virtualenv. On Debian/Ubuntu: apt install python3-venv" >&2
    exit 1
  }
fi

say "Installing StorageIQ and its dependencies"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet -e "$HERE"
ok "installed"

# Pillow is optional: without it, near-duplicate *image* detection is skipped
# and everything else works. Not worth failing an install over.
if "$VENV/bin/pip" install --quiet Pillow 2>/dev/null; then
  ok "Pillow present - perceptual image matching enabled"
else
  warn "Pillow unavailable - near-duplicate image detection will be skipped"
fi

command -v zstd >/dev/null 2>&1 && ok "zstd present - archives use zstd -19" \
  || warn "zstd not found - archives fall back to tar.xz (slower, same job)"

if [[ "${1:-}" == "--with-agent" ]]; then
  say "Installing systemd user units"
  "$VENV/bin/storageiq" agent --install
  systemctl --user daemon-reload
  systemctl --user enable --now storageiq-snapshot.timer
  ok "daily capacity snapshots enabled"
  echo
  echo "To also collect access telemetry (recommended on relatime/noatime mounts):"
  echo "  systemctl --user enable --now storageiq-watch.service"
fi

cat <<EOF

$(printf '%s' "$GREEN")StorageIQ is installed.$(printf '%s' "$RESET")

  $VENV/bin/storageiq doctor            what this machine supports
  $VENV/bin/storageiq scan ~            analyse your home directory
  $VENV/bin/storageiq plan              see what a cleanup would do
  $VENV/bin/storageiq serve             open the dashboard on :8765

Add it to your PATH with:
  echo 'export PATH="$VENV/bin:\$PATH"' >> ~/.bashrc

Nothing is ever deleted without --commit, and even then files go to your
desktop trash, not into the void.
EOF
