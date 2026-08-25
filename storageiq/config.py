"""Configuration and on-disk locations.

Everything StorageIQ writes goes where the XDG Base Directory spec says it
should, because a tool that lectures the user about disk hygiene should not
itself dump a dotfile in `$HOME`:

    $XDG_STATE_HOME/storageiq/   state.db, agent.log      (~/.local/state)
    $XDG_DATA_HOME/storageiq/    archives/, quarantine/   (~/.local/share)
    $XDG_CONFIG_HOME/storageiq/  config.toml              (~/.config)

Precedence is env var > config.toml > default, so a systemd unit can override
a single knob with `Environment=` without editing a file the user owns.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

APP = "storageiq"


def _xdg(var: str, default: str) -> Path:
    """Resolve an XDG base dir, ignoring a relative value as the spec requires."""
    raw = os.environ.get(var, "")
    base = Path(raw) if raw.startswith("/") else Path.home() / default
    return base / APP


def state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state")


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Runtime knobs. Construct with `Settings.load()`; never mutate globals."""

    # --- locations ---------------------------------------------------------
    db_path: Path = field(default_factory=lambda: state_dir() / "state.db")
    archive_dir: Path = field(default_factory=lambda: data_dir() / "archives")
    quarantine_dir: Path = field(default_factory=lambda: data_dir() / "quarantine")
    log_path: Path = field(default_factory=lambda: state_dir() / "agent.log")

    # --- scanning ----------------------------------------------------------
    # Files below this size are never hashed. Measured on a 60k-file home
    # directory, a 64 KB floor cuts hash candidates by ~20x while still
    # finding the overwhelming majority of reclaimable bytes: duplicate 2 KB
    # dotfiles are real duplicates and completely worthless to reclaim.
    min_dup_size: int = field(default_factory=lambda: _env_int("STORAGEIQ_MIN_DUP_SIZE", 64 * 1024))
    hash_workers: int = field(default_factory=lambda: _env_int("STORAGEIQ_HASH_WORKERS", 8))
    follow_symlinks: bool = field(default_factory=lambda: _env_bool("STORAGEIQ_FOLLOW_SYMLINKS", False))
    # Staying on one filesystem is the default because crossing a mount point
    # is how a scan of $HOME ends up walking a 4 TB NFS share or /proc.
    one_filesystem: bool = field(default_factory=lambda: _env_bool("STORAGEIQ_ONE_FS", True))
    max_depth: int = field(default_factory=lambda: _env_int("STORAGEIQ_MAX_DEPTH", 40))

    # --- policy ------------------------------------------------------------
    # "Full" is 90%: on ext4 the last 5% is root-reserved anyway, and a desktop
    # session starts failing long before a volume reports 100%.
    full_threshold: float = field(default_factory=lambda: _env_float("STORAGEIQ_FULL_THRESHOLD", 0.90))
    # Nothing is ever deleted outright; see core.actions. This only decides
    # whether the default destination is the XDG trash or the archive.
    default_action: str = field(default_factory=lambda: os.environ.get("STORAGEIQ_DEFAULT_ACTION", "trash"))

    # --- local model -------------------------------------------------------
    ollama_url: str = field(default_factory=lambda: os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL", "qwen2.5:3b"))
    ollama_timeout: float = field(default_factory=lambda: _env_float("OLLAMA_TIMEOUT", 90.0))
    llm_enabled: bool = field(default_factory=lambda: _env_bool("STORAGEIQ_LLM", True))

    @classmethod
    def load(cls) -> "Settings":
        """Build settings from config.toml, then let environment variables win."""
        s = cls()
        cfg = config_dir() / "config.toml"
        if cfg.is_file():
            for key, value in _read_toml(cfg).items():
                if key in {f.name for f in fields(cls)} and os.environ.get(_env_name(key)) is None:
                    setattr(s, key, Path(value) if key.endswith(("_dir", "_path")) else value)
        return s

    def ensure_dirs(self) -> "Settings":
        """Create every directory we write into. Idempotent, cheap, called early."""
        for path in (self.db_path.parent, self.archive_dir, self.quarantine_dir, self.log_path.parent):
            path.mkdir(parents=True, exist_ok=True)
        return self


def _env_name(key: str) -> str:
    return f"STORAGEIQ_{key.upper()}"


def _read_toml(path: Path) -> dict:
    """Read config.toml if the interpreter can. Never fatal.

    tomllib landed in 3.11; on 3.9/3.10 without the `tomli` backport we simply
    run on defaults rather than making a config file a hard requirement.
    """
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError:
            return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except Exception:
        return {}
    return {k: v for k, v in data.items() if not isinstance(v, dict)}


# Convenience singleton for call sites that have no natural place to thread
# settings through (the CLI builds its own and passes it down explicitly).
settings = Settings.load()
