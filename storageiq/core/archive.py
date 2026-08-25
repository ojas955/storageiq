"""Archiving: compress cold files into one container, verify, then release.

Archiving is the right answer for the large category of files that are clearly
dormant but obviously not disposable - last year's project, a finished client's
deliverables, the RAW files behind an exported album. Deleting them is wrong and
leaving them costs the disk.

Compression uses `zstd -19` when the binary is present and falls back to
stdlib `tar.xz`. zstd at high levels reaches xz-like ratios at several times the
speed, and it is present by default on every current distro; xz is the portable
floor, needing nothing but Python.

**Nothing is removed until the archive has been read back.** The failure this
guards against is not theoretical - a tar that reports success and then cannot
be extracted (a disk that filled mid-write, a file that changed underneath the
writer) turns "archived" into "deleted". So the sequence is: write the archive,
reopen it, confirm every expected member is present with the expected size, and
only then hand the originals to the trash. If verification fails, the archive is
removed and the originals are still exactly where they were.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..util import human_bytes


@dataclass
class ArchiveResult:
    path: str
    members: list[str] = field(default_factory=list)
    original_bytes: int = 0
    archive_bytes: int = 0
    verified: bool = False
    codec: str = ""
    error: str = ""

    @property
    def ratio(self) -> float:
        return self.archive_bytes / self.original_bytes if self.original_bytes else 1.0

    @property
    def saved_bytes(self) -> int:
        return max(0, self.original_bytes - self.archive_bytes)

    def summary(self) -> str:
        return (f"{len(self.members)} files, {human_bytes(self.original_bytes)} -> "
                f"{human_bytes(self.archive_bytes)} ({self.ratio:.0%}) via {self.codec}")


def zstd_available() -> bool:
    return shutil.which("zstd") is not None


def _archive_name(label: str) -> str:
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{label}"


def create(
    files: list[str],
    archive_dir: str | os.PathLike[str],
    *,
    label: str = "cold",
    base: str | None = None,
    level: int = 19,
) -> ArchiveResult:
    """Archive `files` into `archive_dir`, with a manifest, and verify the result.

    Paths are stored relative to `base` (defaulting to their common ancestor) so
    an extraction reproduces the original tree rather than dumping a flat pile of
    basenames into the current directory.
    """
    if not files:
        return ArchiveResult(path="", error="nothing to archive")

    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)

    existing = [f for f in files if os.path.isfile(f)]
    if not existing:
        return ArchiveResult(path="", error="none of the requested files exist")

    root = base or os.path.commonpath([os.path.dirname(f) for f in existing])
    original_bytes = 0
    members: list[str] = []
    manifest: list[dict] = []
    for f in existing:
        try:
            st = os.stat(f)
        except OSError:
            continue
        relative = os.path.relpath(f, root)
        members.append(relative)
        original_bytes += st.st_size
        manifest.append({
            "original": f, "relative": relative, "size": st.st_size,
            "mtime": st.st_mtime, "mode": st.st_mode,
        })

    stem = _archive_name(label)
    use_zstd = zstd_available()
    archive_path = archive_dir / (f"{stem}.tar.zst" if use_zstd else f"{stem}.tar.xz")
    manifest_path = archive_dir / f"{stem}.manifest.json"

    try:
        if use_zstd:
            _write_zstd(archive_path, root, members, level)
            codec = f"zstd -{level}"
        else:
            _write_xz(archive_path, root, members)
            codec = "xz"
    except (OSError, subprocess.SubprocessError, tarfile.TarError) as exc:
        archive_path.unlink(missing_ok=True)
        return ArchiveResult(path=str(archive_path), error=f"archive write failed: {exc}")

    result = ArchiveResult(
        path=str(archive_path),
        members=members,
        original_bytes=original_bytes,
        archive_bytes=archive_path.stat().st_size if archive_path.exists() else 0,
        codec=codec,
    )

    result.verified = verify(archive_path, {m["relative"]: m["size"] for m in manifest})
    if not result.verified:
        # An archive we cannot read back is worse than no archive, because the
        # next step would have deleted the originals against it.
        archive_path.unlink(missing_ok=True)
        result.error = "archive failed read-back verification; originals untouched"
        return result

    manifest_path.write_text(json.dumps({
        "archive": archive_path.name,
        "created_at": time.time(),
        "base": root,
        "codec": codec,
        "original_bytes": original_bytes,
        "archive_bytes": result.archive_bytes,
        "files": manifest,
    }, indent=2), encoding="utf-8")
    return result


def _write_zstd(archive_path: Path, root: str, members: list[str], level: int) -> None:
    """tar | zstd, streamed - never materialises an uncompressed copy on disk."""
    with open(archive_path, "wb") as out:
        zstd = subprocess.Popen(
            ["zstd", f"-{level}", "-T0", "-q", "-c"],
            stdin=subprocess.PIPE, stdout=out,
        )
        try:
            with tarfile.open(fileobj=zstd.stdin, mode="w|") as tar:
                for relative in members:
                    tar.add(os.path.join(root, relative), arcname=relative)
        finally:
            if zstd.stdin:
                zstd.stdin.close()
            if zstd.wait() != 0:
                raise OSError(f"zstd exited {zstd.returncode}")


def _write_xz(archive_path: Path, root: str, members: list[str]) -> None:
    with tarfile.open(archive_path, "w:xz", preset=6) as tar:
        for relative in members:
            tar.add(os.path.join(root, relative), arcname=relative)


def _open_for_read(archive_path: Path):
    if archive_path.suffix == ".zst":
        if not zstd_available():
            raise OSError("zstd binary needed to read this archive")
        process = subprocess.Popen(["zstd", "-d", "-q", "-c", str(archive_path)],
                                   stdout=subprocess.PIPE)
        return tarfile.open(fileobj=process.stdout, mode="r|"), process
    return tarfile.open(archive_path, "r:*"), None


def verify(archive_path: Path, expected: dict[str, int]) -> bool:
    """Reopen the archive and confirm every member is present at its size."""
    try:
        tar, process = _open_for_read(archive_path)
    except (OSError, tarfile.TarError):
        return False
    seen: dict[str, int] = {}
    try:
        with tar:
            for member in tar:
                if member.isfile():
                    seen[member.name] = member.size
    except (OSError, tarfile.TarError):
        return False
    finally:
        if process is not None:
            process.wait()
    return all(seen.get(name) == size for name, size in expected.items())


def restore(archive_path: str | os.PathLike[str], destination: str | os.PathLike[str] | None = None) -> list[str]:
    """Extract an archive back to its recorded base, or to `destination`.

    Extraction refuses any member whose resolved path escapes the target
    directory. A tar entry named `../../etc/cron.d/x` is the oldest trick there
    is, and this tool writes archives that other people's tools may also open.
    """
    archive_path = Path(archive_path)
    manifest_path = archive_path.parent / (archive_path.name.split(".tar")[0] + ".manifest.json")
    base = destination
    if base is None and manifest_path.is_file():
        base = json.loads(manifest_path.read_text()).get("base")
    if base is None:
        raise ValueError("no destination given and no manifest to read one from")

    target_root = Path(base).absolute()
    target_root.mkdir(parents=True, exist_ok=True)
    restored: list[str] = []

    tar, process = _open_for_read(archive_path)
    try:
        with tar:
            for member in tar:
                if not member.isfile():
                    continue
                out_path = (target_root / member.name).absolute()
                if not str(out_path).startswith(str(target_root) + os.sep):
                    continue    # path traversal attempt - skip it
                out_path.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                with open(out_path, "wb") as fh:
                    shutil.copyfileobj(extracted, fh)
                os.utime(out_path, (member.mtime, member.mtime))
                restored.append(str(out_path))
    finally:
        if process is not None:
            process.wait()
    return restored


def list_archives(archive_dir: str | os.PathLike[str]) -> list[dict]:
    archive_dir = Path(archive_dir)
    if not archive_dir.is_dir():
        return []
    out = []
    for manifest_path in sorted(archive_dir.glob("*.manifest.json"), reverse=True):
        try:
            data = json.loads(manifest_path.read_text())
        except (OSError, ValueError):
            continue
        archive_path = archive_dir / data.get("archive", "")
        # Report what is on disk, not what the manifest claims - the two drift
        # the moment someone removes an archive by hand.
        if not archive_path.is_file():
            continue
        out.append({
            "archive": str(archive_path),
            "created_at": data.get("created_at"),
            "files": len(data.get("files", [])),
            "original_bytes": data.get("original_bytes", 0),
            "archive_bytes": archive_path.stat().st_size,
            "base": data.get("base"),
            "codec": data.get("codec"),
        })
    return out
