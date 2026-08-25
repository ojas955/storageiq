"""The cascade: correctness first, then the properties that make it stable."""

from __future__ import annotations

import os
import random

import pytest

from storageiq.core.duplicates import (
    Candidate, collapse_hard_links, find_duplicates,
)
from storageiq.core.hashing import full_hash, quick_hash, same_content

from .conftest import make_file


def candidate(path, file_id=0):
    st = os.stat(path)
    return Candidate(file_id, str(path), st.st_size, st.st_blocks * 512,
                     st.st_ino, st.st_dev, st.st_nlink, st.st_mtime, st.st_ctime)


@pytest.fixture
def duplicate_tree(tmp_path):
    payload = b"A" * 200_000
    make_file(tmp_path / "Documents" / "report.pdf", content=payload, age_days=300)
    make_file(tmp_path / "Downloads" / "report.pdf", content=payload, age_days=10)
    make_file(tmp_path / "Downloads" / "report (1).pdf", content=payload, age_days=5)
    # Same size, different final byte - must not match.
    make_file(tmp_path / "Documents" / "other.pdf", content=b"A" * 199_999 + b"B", age_days=100)
    return tmp_path


def test_identical_files_are_grouped(duplicate_tree):
    paths = list(duplicate_tree.rglob("*.pdf"))
    groups, _ = find_duplicates([candidate(p) for p in paths], min_size=1024)
    assert len(groups) == 1
    assert len(groups[0].paths) == 3
    assert groups[0].wasted_bytes == 200_000 * 2


def test_same_size_different_bytes_never_match(duplicate_tree):
    groups, _ = find_duplicates([candidate(p) for p in duplicate_tree.rglob("*.pdf")],
                                min_size=1024)
    assert not any("other.pdf" in p for g in groups for p in g.paths)


def test_keeper_prefers_a_deliberate_location(duplicate_tree):
    groups, _ = find_duplicates([candidate(p) for p in duplicate_tree.rglob("*.pdf")],
                                min_size=1024)
    assert "Documents" in groups[0].keeper


def test_result_is_independent_of_walk_order(duplicate_tree):
    """Two runs over an unchanged disk must nominate the same survivor."""
    items = [candidate(p) for p in duplicate_tree.rglob("*.pdf")]
    keepers = set()
    for _ in range(8):
        random.shuffle(items)
        groups, _ = find_duplicates(items, min_size=1024)
        keepers.add(groups[0].keeper)
    assert len(keepers) == 1


def test_hard_links_are_never_reported_as_duplicates(tmp_path):
    """The most damaging bug this module can have: the saving would be zero."""
    original = make_file(tmp_path / "video.mp4", content=b"V" * 300_000)
    os.link(original, tmp_path / "video-alias.mp4")
    items = [candidate(tmp_path / "video.mp4"), candidate(tmp_path / "video-alias.mp4")]
    groups, stats = find_duplicates(items, min_size=1024)
    assert groups == []
    assert stats["hard_linked_names"] == 1


def test_hard_link_representative_is_chosen_deterministically(tmp_path):
    """Regression: taking whichever name the walk reached first made the
    reported survivor depend on readdir order."""
    original = make_file(tmp_path / "b.bin", content=b"B" * 100_000)
    os.link(original, tmp_path / "a.bin")
    items = [candidate(tmp_path / "a.bin"), candidate(tmp_path / "b.bin")]
    forward, _ = collapse_hard_links(items)
    backward, _ = collapse_hard_links(list(reversed(items)))
    assert forward[0].path == backward[0].path


def test_size_floor_excludes_small_files(duplicate_tree):
    groups, stats = find_duplicates([candidate(p) for p in duplicate_tree.rglob("*.pdf")],
                                    min_size=10 * 1024 * 1024)
    assert groups == []
    assert stats["considered"] == 0


def test_small_files_are_not_hashed_twice(tmp_path):
    """A file under 128 KB is read whole by the quick hash; the full pass skips it."""
    payload = b"S" * 50_000
    make_file(tmp_path / "a.bin", content=payload)
    make_file(tmp_path / "b.bin", content=payload)
    items = [candidate(tmp_path / "a.bin"), candidate(tmp_path / "b.bin")]
    groups, stats = find_duplicates(items, min_size=1024)
    assert len(groups) == 1
    assert stats["full_hashed"] == 0


class TestHashing:
    def test_quick_hash_folds_in_the_size(self, tmp_path):
        """Head and tail can match while lengths differ; the digest must not."""
        a = make_file(tmp_path / "a", content=b"H" * 70_000 + b"T" * 70_000)
        b = make_file(tmp_path / "b", content=b"H" * 70_000 + b"P" * 5000 + b"T" * 70_000)
        assert quick_hash(str(a)) != quick_hash(str(b))

    def test_full_hash_matches_for_identical_content(self, tmp_path):
        a = make_file(tmp_path / "a", content=b"Z" * 300_000)
        b = make_file(tmp_path / "b", content=b"Z" * 300_000)
        assert full_hash(str(a)) == full_hash(str(b))

    def test_same_content_short_circuits_on_one_inode(self, tmp_path):
        original = make_file(tmp_path / "one", content=b"Q" * 1000)
        os.link(original, tmp_path / "two")
        assert same_content(str(original), str(tmp_path / "two")) is True

    def test_same_content_rejects_a_single_differing_byte(self, tmp_path):
        a = make_file(tmp_path / "a", content=b"Q" * 100_000)
        b = make_file(tmp_path / "b", content=b"Q" * 99_999 + b"R")
        assert same_content(str(a), str(b)) is False
