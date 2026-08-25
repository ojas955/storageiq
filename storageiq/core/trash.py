"""XDG Trash - a full implementation of freedesktop.org's Trash spec 1.0.

Why implement the spec rather than move files into a private folder: a file
this tool trashes then appears in the user's own Files/Nautilus/Dolphin trash,
with the desktop's "Restore" button working on it. That is the difference
between a tool that participates in the Linux desktop and one that invents a
parallel recycle bin only it understands. It also means an uninstall cannot
strand the user's data somewhere they will never look.

The layout, per spec:

    $XDG_DATA_HOME/Trash/files/<name>       the file itself
    $XDG_DATA_HOME/Trash/info/<name>.trashinfo

and for files on a *different* filesystem than $HOME, a trash directory at the
top of that filesystem instead ($topdir/.Trash/$uid, or $topdir/.Trash-$uid),
because the spec forbids trashing across a filesystem boundary - a "delete"
that silently copies 8 GB across a USB bus is not a delete.

**The honest accounting.** Trashing a file on the same filesystem frees zero
bytes: it is a rename, and the data still occupies the volume until the trash
is emptied. A storage optimizer that reports "12 GB reclaimed" at that moment
is lying to its user. Every function here reports `reclaimed=0` for a move and
only `purge()` reports real bytes.
"""

from __future__ import annotations

import errno
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote

INFO_SUFFIX = ".trashinfo"


def home_trash_dir() -> Path:
    raw = os.environ.get("XDG_DATA_HOME", "")
    base = Path(raw) if raw.startswith("/") else Path.home() / ".local/share"
    return base / "Trash"


def _topdir_for(path: Path) -> Path:
    """The mount point of the filesystem holding `path` (st_dev boundary)."""
    p = path if path.is_dir() else path.parent
    p = Path(os.path.realpath(str(p)))
    try:
        dev = p.stat().st_dev
    except OSError:
        return Path("/")
    while p.parent != p:
        try:
            if p.parent.stat().st_dev != dev:
                return p
        except OSError:
            break
        p = p.parent
    return p


def _volume_trash_dir(topdir: Path) -> Path | None:
    """Resolve $topdir/.Trash/$uid or $topdir/.Trash-$uid, creating the latter.

    The spec's check on the shared `.Trash` is a real security requirement, not
    ceremony: the directory must exist, must not be a symlink, and must have
    the sticky bit set. Without sticky, any user on the machine can delete or
    replace another user's trashed files - and a symlink there would redirect
    an unsuspecting trash operation anywhere on the system.
    """
    uid = os.getuid()
    shared = topdir / ".Trash"
    try:
        if shared.is_dir() and not shared.is_symlink():
            st = shared.stat()
            if st.st_mode & 0o1000:  # sticky
                target = shared / str(uid)
                target.mkdir(mode=0o700, exist_ok=True)
                return target
    except OSError:
        pass
    fallback = topdir / f".Trash-{uid}"
    try:
        fallback.mkdir(mode=0o700, exist_ok=True)
        return fallback
    except OSError:
        return None


def trash_dir_for(path: str | os.PathLike[str]) -> Path:
    """Which trash directory a given path must go to.

    Same filesystem as the home trash -> home trash. Otherwise the volume's own
    trash, so the move stays a rename.
    """
    target = Path(path)
    home = home_trash_dir()
    try:
        home.mkdir(parents=True, exist_ok=True)
        (home / "files").mkdir(exist_ok=True)
        (home / "info").mkdir(exist_ok=True)
        if os.stat(str(target.parent)).st_dev == os.stat(str(home)).st_dev:
            return home
    except OSError:
        pass
    volume = _volume_trash_dir(_topdir_for(target))
    return volume if volume is not None else home


@dataclass
class TrashedItem:
    """A file that now lives in a trash directory."""

    original_path: str
    trashed_path: str
    info_path: str
    deleted_at: str
    size: int
    reclaimed: int = 0  # always 0 for a move; the bytes are still on the volume


def _claim_name(trash: Path, basename: str) -> tuple[Path, Path]:
    """Reserve a free <name> in files/ + info/ atomically.

    The info file is created with O_CREAT|O_EXCL and *that* is the claim on the
    name. Checking `exists()` and then writing is a race two concurrent trash
    operations lose - the second one overwrites the first's record and the
    first file becomes unrestorable, which is the exact failure mode a trash
    exists to prevent.
    """
    files_dir, info_dir = trash / "files", trash / "info"
    files_dir.mkdir(parents=True, exist_ok=True)
    info_dir.mkdir(parents=True, exist_ok=True)

    stem, dot, ext = basename.partition(".")
    for attempt in range(10000):
        name = basename if attempt == 0 else f"{stem}_{attempt}{dot}{ext}"
        info_path = info_dir / (name + INFO_SUFFIX)
        try:
            fd = os.open(str(info_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        except OSError:
            raise
        os.close(fd)
        return files_dir / name, info_path
    raise OSError(errno.EEXIST, f"no free name in trash for {basename}")


def _write_info(info_path: Path, original: Path, trash_root: Path, when: datetime) -> str:
    """Write the .trashinfo record.

    `Path` is URL-encoded but keeps its slashes, and is stored *relative to the
    volume's top directory* for a volume trash - so a removable disk trashed on
    one machine restores correctly when mounted elsewhere under a different
    path. For the home trash it is absolute.
    """
    if trash_root == home_trash_dir():
        recorded = str(original)
    else:
        topdir = _topdir_for(trash_root)
        try:
            recorded = str(original.relative_to(topdir))
        except ValueError:
            recorded = str(original)
    body = (
        "[Trash Info]\n"
        f"Path={quote(recorded, safe='/')}\n"
        f"DeletionDate={when.strftime('%Y-%m-%dT%H:%M:%S')}\n"
    )
    info_path.write_text(body, encoding="utf-8")
    return recorded


def send_to_trash(path: str | os.PathLike[str]) -> TrashedItem:
    """Move one file into the correct trash directory. Never copies.

    Raises rather than falling back to unlink() if the move fails. A trash
    implementation whose error path is "delete it anyway" is worse than no
    trash at all, because the user was promised reversibility.
    """
    src = Path(path).absolute()
    st = src.lstat()  # lstat: trashing a symlink moves the link, not its target
    size = st.st_size

    trash = trash_dir_for(src)
    dest, info_path = _claim_name(trash, src.name)
    when = datetime.now()
    try:
        _write_info(info_path, src, trash, when)
        os.rename(str(src), str(dest))
    except OSError as exc:
        # Roll the claim back so a failed attempt does not litter info/ with
        # records pointing at files that were never moved.
        info_path.unlink(missing_ok=True)
        if exc.errno == errno.EXDEV:
            raise OSError(
                errno.EXDEV,
                f"{src} is on a different filesystem than its trash ({trash}); "
                "refusing to copy across devices",
            ) from exc
        raise
    return TrashedItem(
        original_path=str(src),
        trashed_path=str(dest),
        info_path=str(info_path),
        deleted_at=when.isoformat(timespec="seconds"),
        size=size,
        reclaimed=0,
    )


def parse_info(info_path: str | os.PathLike[str]) -> dict:
    """Read a .trashinfo file into {path, deleted_at}. Tolerant by design.

    Other implementations write these too, and a strict parser that rejects an
    unexpected key would make our trash listing disagree with the desktop's.
    """
    out = {"path": None, "deleted_at": None}
    try:
        text = Path(info_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if not sep:
            continue
        if key.strip() == "Path":
            out["path"] = unquote(value.strip())
        elif key.strip() == "DeletionDate":
            out["deleted_at"] = value.strip()
    return out


def list_trash(trash: Path | None = None) -> list[dict]:
    """Enumerate trashed items, reporting what is *on disk*, not what info says.

    The listing walks files/ and looks up the matching info record, rather than
    walking info/ and trusting it. An orphaned info file - a record whose file
    was removed by something else - would otherwise inflate the reported trash
    size, and this tool's whole job is reporting byte figures the user acts on.
    """
    root = trash or home_trash_dir()
    files_dir, info_dir = root / "files", root / "info"
    if not files_dir.is_dir():
        return []
    items: list[dict] = []
    for entry in sorted(files_dir.iterdir()):
        info_path = info_dir / (entry.name + INFO_SUFFIX)
        info = parse_info(info_path) if info_path.is_file() else {"path": None, "deleted_at": None}
        try:
            size = _tree_size(entry)
            mtime = entry.lstat().st_mtime
        except OSError:
            continue
        items.append({
            "name": entry.name,
            "trashed_path": str(entry),
            "original_path": info["path"],
            "deleted_at": info["deleted_at"],
            "size": size,
            "orphan_info": not info_path.is_file(),
            "age_days": max(0.0, (datetime.now().timestamp() - mtime) / 86400.0),
        })
    return items


def _tree_size(path: Path) -> int:
    """Apparent size of a file, or the recursive total for a directory."""
    st = path.lstat()
    if not path.is_dir() or path.is_symlink():
        return st.st_size
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                continue
    return total


def restore(trashed_path: str | os.PathLike[str]) -> str:
    """Put a trashed item back where its info record says it came from.

    Refuses to overwrite: if something already occupies the original path, the
    restore lands beside it with a `.restored` suffix. Clobbering a newer file
    with an older one the user deleted on purpose is not a restore.
    """
    item = Path(trashed_path)
    root = item.parent.parent
    info_path = root / "info" / (item.name + INFO_SUFFIX)
    info = parse_info(info_path)
    if not info["path"]:
        raise FileNotFoundError(f"no trashinfo record for {item}")

    original = Path(info["path"])
    if not original.is_absolute():
        original = _topdir_for(root) / original
    original.parent.mkdir(parents=True, exist_ok=True)
    target = original
    if target.exists():
        target = original.with_name(original.name + ".restored")
        counter = 1
        while target.exists():
            target = original.with_name(f"{original.name}.restored.{counter}")
            counter += 1
    os.rename(str(item), str(target))
    info_path.unlink(missing_ok=True)
    return str(target)


def purge(trashed_path: str | os.PathLike[str]) -> int:
    """Permanently remove one trashed item. Returns the bytes actually freed.

    This is the only function in the project that destroys data, and it is
    deliberately the narrowest one: it takes a path *inside* a trash directory
    and refuses anything else, so no caller bug can turn it into an arbitrary
    recursive delete.
    """
    item = Path(trashed_path).absolute()
    if item.parent.name != "files" or not (item.parent.parent / "info").is_dir():
        raise ValueError(f"refusing to purge a path outside a trash directory: {item}")
    freed = _tree_size(item)
    if item.is_dir() and not item.is_symlink():
        import shutil
        shutil.rmtree(item)
    else:
        item.unlink()
    (item.parent.parent / "info" / (item.name + INFO_SUFFIX)).unlink(missing_ok=True)
    return freed


def trash_size(trash: Path | None = None) -> int:
    return sum(i["size"] for i in list_trash(trash))
