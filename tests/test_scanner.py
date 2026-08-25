"""The walk: what it collects, what it skips, and what it refuses to double-count."""

from __future__ import annotations

import os

from storageiq.core.categories import categorize, compressibility, is_regenerable
from storageiq.core.scanner import WalkStats, walk


def test_walk_collects_regular_files_only(tree):
    stats = WalkStats()
    entries = list(walk(str(tree), stats=stats))
    names = sorted(e.name for e in entries)
    assert names == ["blob.tmp", "clip.mp4", "notes.md", "report.pdf"]
    assert stats.files == 4


def test_symlinks_are_counted_but_never_sized(tree):
    """A symlink's bytes belong to its target; adding both inflates the total."""
    os.symlink(tree / "media" / "clip.mp4", tree / "shortcut.mp4")
    stats = WalkStats()
    entries = list(walk(str(tree), stats=stats))
    assert stats.symlinks == 1
    assert "shortcut.mp4" not in {e.name for e in entries}
    assert stats.apparent_bytes == 200_000 + 4_000 + 900_000 + 50_000


def test_vcs_internals_are_skipped(tree):
    objects = tree / ".git" / "objects"
    objects.mkdir(parents=True)
    (objects / "deadbeef").write_bytes(b"z" * 5000)
    stats = WalkStats()
    entries = list(walk(str(tree), stats=stats))
    assert "deadbeef" not in {e.name for e in entries}
    assert stats.skipped_dirs >= 1


def test_cache_directories_are_walked_not_skipped(tree):
    """Deliberate: caches are the biggest reclaimable win, not noise to hide."""
    cache = tree / ".cache" / "pip"
    cache.mkdir(parents=True)
    (cache / "wheel.whl").write_bytes(b"w" * 9000)
    entries = list(walk(str(tree)))
    assert "wheel.whl" in {e.name for e in entries}


def test_sparse_file_reports_its_real_allocation(tmp_path):
    """Regression: a sparse file must not be reported as fully allocated.

    st_blocks == 0 on a 10 MB sparse file is correct, not a filesystem that
    forgot to fill the field in. An earlier version substituted st_size here and
    turned a 50 GB disk image occupying almost nothing into a 50 GB reclaim
    estimate that could never materialise.
    """
    sparse = tmp_path / "sparse.img"
    with open(sparse, "wb") as fh:
        fh.truncate(10 * 1024 * 1024)     # 10 MB apparent, ~0 allocated
    entry = next(iter(walk(str(tmp_path))))
    assert entry.size == 10 * 1024 * 1024
    assert entry.alloc < entry.size


def test_unreliable_block_counts_fall_back_at_the_walk_level(tmp_path):
    """A whole tree reporting zero blocks means the field is unimplemented."""
    sparse = tmp_path / "only-sparse.img"
    with open(sparse, "wb") as fh:
        fh.truncate(4 * 1024 * 1024)
    stats = WalkStats()
    list(walk(str(tmp_path), stats=stats))
    assert stats.blocks_unreliable is True
    assert stats.effective_bytes == stats.apparent_bytes


def test_max_depth_is_enforced(tmp_path):
    deep = tmp_path
    for level in range(12):
        deep = deep / f"L{level}"
    deep.mkdir(parents=True)
    (deep / "buried.txt").write_bytes(b"b")
    shallow = list(walk(str(tmp_path), max_depth=3))
    assert "buried.txt" not in {e.name for e in shallow}
    assert "buried.txt" in {e.name for e in walk(str(tmp_path), max_depth=40)}


def test_top_dir_is_the_first_component_under_root(tree):
    entries = {e.name: e.top_dir for e in walk(str(tree))}
    assert entries["report.pdf"] == "docs"
    assert entries["clip.mp4"] == "media"


class TestCategorize:
    def test_two_part_extensions_beat_the_last_one(self):
        assert categorize("/h/backup.tar.gz") == "archive"

    def test_name_rules_override_a_missing_extension(self):
        assert categorize("/h/core.1234") == "temp"
        assert categorize("/var/log/journal/x/system-00a1.journal") == "log"

    def test_linux_package_formats_are_their_own_category(self):
        assert categorize("/h/app.deb") == "package"
        assert categorize("/h/vm.qcow2") == "disk_image"
        assert categorize("/h/model.safetensors") == "model"

    def test_regenerable_categories_are_the_ones_that_rebuild(self):
        assert is_regenerable("cache") and is_regenerable("build")
        assert not is_regenerable("image") and not is_regenerable("document")

    def test_already_compressed_formats_are_not_worth_archiving(self):
        assert compressibility("video") > 0.9
        assert compressibility("log") < 0.2
