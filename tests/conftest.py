"""Shared fixtures. Everything is hermetic: temp trees, temp database, temp trash.

Nothing in this suite touches the real filesystem outside pytest's tmp_path, and
nothing needs a network or a local model. The destructive-path tests point
XDG_DATA_HOME at a temporary directory so a "send to trash" in a test cannot
land in the developer's actual desktop trash - which is not a hypothetical
concern for a suite that exercises deletion.
"""

from __future__ import annotations

import os
import time

import pytest

from storageiq.db import connect, insert

DAY = 86400


@pytest.fixture
def db(tmp_path):
    conn = connect(tmp_path / "state.db")
    yield conn
    conn.close()


@pytest.fixture
def scan_id(db, tmp_path):
    return insert(db, "scans", {
        "root": str(tmp_path), "started_at": time.time(), "status": "done",
        "disk_total": 500 * 1024 ** 3, "disk_used": 300 * 1024 ** 3,
        "disk_free": 200 * 1024 ** 3, "mountpoint": "/", "fs_type": "ext4",
    })


@pytest.fixture
def isolated_trash(tmp_path, monkeypatch):
    """Redirect the XDG trash into tmp_path for the whole test."""
    target = tmp_path / "xdg-data"
    target.mkdir(exist_ok=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(target))
    return target / "Trash"


@pytest.fixture
def tree(tmp_path):
    """A small synthetic tree with known contents."""
    root = tmp_path / "tree"
    (root / "docs").mkdir(parents=True)
    (root / "media").mkdir()
    (root / "cache").mkdir()
    (root / "docs" / "report.pdf").write_bytes(b"R" * 200_000)
    (root / "docs" / "notes.md").write_bytes(b"N" * 4_000)
    (root / "media" / "clip.mp4").write_bytes(b"M" * 900_000)
    (root / "cache" / "blob.tmp").write_bytes(b"T" * 50_000)
    return root


def make_file(path, size=1024, age_days=0.0, access_days=None, content=None):
    """Write a file with a controlled size, mtime and atime."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if content is not None else b"x" * size)
    now = time.time()
    mtime = now - age_days * DAY
    atime = now - (access_days if access_days is not None else age_days) * DAY
    os.utime(path, (atime, mtime))
    return path


def add_file_row(conn, scan_id, path, *, size=1024, category="document",
                 age_days=0.0, access_days=None, staleness=0.0, **extra):
    """Insert a `files` row directly, for tests that do not need a real file."""
    now = time.time()
    mtime = now - age_days * DAY
    atime = now - (access_days if access_days is not None else age_days) * DAY
    row = {
        "scan_id": scan_id, "path": str(path), "parent": os.path.dirname(str(path)),
        "name": os.path.basename(str(path)), "ext": os.path.splitext(str(path))[1],
        "category": category, "size": size, "alloc": size, "mtime": mtime,
        "atime": atime, "ctime": mtime, "depth": 2, "top_dir": "x",
        "nlink": 1, "staleness": staleness,
    }
    row.update(extra)
    return insert(conn, "files", row)
