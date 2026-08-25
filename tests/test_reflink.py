"""Copy-on-write dedup: the preconditions matter more than the happy path.

FICLONE is unavailable on most CI hosts and on macOS, so these tests assert the
*refusals* - which is where the risk lives. On btrfs or XFS with reflink=1 the
clone path runs and is covered by the round-trip test, which skips elsewhere.
"""

from __future__ import annotations

import os

import pytest

from storageiq.core import reflink

from .conftest import make_file


@pytest.fixture
def supported(tmp_path):
    ok, _ = reflink.supports_reflink(tmp_path)
    return ok


def test_capability_is_probed_not_guessed(tmp_path):
    """An XFS volume made before reflink=1 reports 'xfs' and refuses the ioctl."""
    ok, reason = reflink.supports_reflink(tmp_path)
    assert isinstance(ok, bool)
    assert reason


def test_differing_content_is_refused(tmp_path):
    a = make_file(tmp_path / "a.bin", content=b"A" * 100_000)
    b = make_file(tmp_path / "b.bin", content=b"B" * 100_000)
    result = reflink.reflink(str(a), str(b))
    assert result.ok is False
    assert "differ" in result.error
    assert b.read_bytes() == b"B" * 100_000


def test_a_hard_linked_target_is_refused(tmp_path):
    """Replacing it by rename would orphan the other names, not update them."""
    a = make_file(tmp_path / "a.bin", content=b"Z" * 100_000)
    b = make_file(tmp_path / "b.bin", content=b"Z" * 100_000)
    os.link(b, tmp_path / "b-alias.bin")
    result = reflink.reflink(str(a), str(b))
    assert result.ok is False
    assert "hard links" in result.error


def test_the_same_inode_is_refused(tmp_path):
    a = make_file(tmp_path / "a.bin", content=b"Q" * 50_000)
    os.link(a, tmp_path / "alias.bin")
    result = reflink.reflink(str(a), str(tmp_path / "alias.bin"))
    assert result.ok is False
    assert "same inode" in result.error


def test_a_failed_clone_leaves_no_temporary_files(tmp_path):
    a = make_file(tmp_path / "a.bin", content=b"A" * 10_000)
    b = make_file(tmp_path / "b.bin", content=b"A" * 10_000)
    reflink.reflink(str(a), str(b))
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".storageiq")]
    assert leftovers == []


def test_a_failed_clone_leaves_the_target_intact(tmp_path):
    """The clone is written beside the target and renamed into place, so no
    failure path can truncate a real file."""
    a = make_file(tmp_path / "a.bin", content=b"A" * 10_000)
    b = make_file(tmp_path / "b.bin", content=b"A" * 10_000)
    reflink.reflink(str(a), str(b))
    assert b.exists() and b.stat().st_size == 10_000


@pytest.mark.skipif(not reflink.supports_reflink(os.getcwd())[0],
                    reason="filesystem does not support FICLONE")
def test_clone_shares_extents_and_keeps_both_paths(tmp_path):
    payload = b"R" * 4_000_000
    a = make_file(tmp_path / "a.bin", content=payload)
    b = make_file(tmp_path / "b.bin", content=payload)
    result = reflink.reflink(str(a), str(b))
    assert result.ok is True
    assert a.read_bytes() == payload
    assert b.read_bytes() == payload
    assert a.stat().st_ino != b.stat().st_ino     # still two independent files
