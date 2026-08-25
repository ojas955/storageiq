"""Trash, the guard, and archiving - everything between a decision and data loss."""

from __future__ import annotations

import os

import pytest

from storageiq.core import archive, trash
from storageiq.core.protect import Guard, contained

from .conftest import make_file


class TestTrash:
    def test_file_moves_and_records_where_it_came_from(self, tmp_path, isolated_trash):
        target = make_file(tmp_path / "work" / "report.pdf", size=5000)
        item = trash.send_to_trash(target)
        assert not target.exists()
        assert os.path.exists(item.trashed_path)
        info = trash.parse_info(item.info_path)
        assert info["path"] == str(target)
        assert info["deleted_at"]

    def test_a_move_reports_zero_reclaimed(self, tmp_path, isolated_trash):
        """Same filesystem: the bytes have not gone anywhere yet."""
        target = make_file(tmp_path / "big.bin", size=100_000)
        assert trash.send_to_trash(target).reclaimed == 0

    def test_two_files_of_one_name_do_not_overwrite(self, tmp_path, isolated_trash):
        first = make_file(tmp_path / "a" / "notes.txt", content=b"first")
        second = make_file(tmp_path / "b" / "notes.txt", content=b"second")
        one = trash.send_to_trash(first)
        two = trash.send_to_trash(second)
        assert one.trashed_path != two.trashed_path
        assert len(trash.list_trash()) == 2
        contents = {open(i["trashed_path"], "rb").read() for i in trash.list_trash()}
        assert contents == {b"first", b"second"}

    def test_restore_puts_it_back(self, tmp_path, isolated_trash):
        target = make_file(tmp_path / "work" / "keep.txt", content=b"data")
        item = trash.send_to_trash(target)
        restored = trash.restore(item.trashed_path)
        assert restored == str(target)
        assert target.read_bytes() == b"data"

    def test_restore_never_clobbers_a_newer_file(self, tmp_path, isolated_trash):
        target = make_file(tmp_path / "work" / "doc.txt", content=b"old")
        item = trash.send_to_trash(target)
        make_file(tmp_path / "work" / "doc.txt", content=b"new")
        restored = trash.restore(item.trashed_path)
        assert restored != str(target)
        assert (tmp_path / "work" / "doc.txt").read_bytes() == b"new"

    def test_listing_reports_disk_truth_not_the_manifest(self, tmp_path, isolated_trash):
        target = make_file(tmp_path / "gone.bin", size=4000)
        item = trash.send_to_trash(target)
        os.unlink(item.trashed_path)
        assert trash.list_trash() == []

    def test_purge_refuses_anything_outside_a_trash_directory(self, tmp_path, isolated_trash):
        outside = make_file(tmp_path / "precious.txt", content=b"do not delete")
        with pytest.raises(ValueError):
            trash.purge(outside)
        assert outside.exists()

    def test_purge_reports_the_bytes_it_actually_freed(self, tmp_path, isolated_trash):
        target = make_file(tmp_path / "big.bin", size=12_345)
        item = trash.send_to_trash(target)
        assert trash.purge(item.trashed_path) == 12_345
        assert trash.list_trash() == []


class TestGuard:
    @pytest.fixture
    def guard(self):
        return Guard(check_open_files=False)

    @pytest.mark.parametrize("path", [
        "/etc/passwd", "/usr/share/doc/readme", "/boot/vmlinuz-6.1.0",
        "/proc/1/status", "/var/lib/dpkg/status", "/sys/block/sda/size",
    ])
    def test_system_paths_are_refused(self, guard, path):
        assert guard.check(path).decision == "deny"

    def test_credentials_are_refused_by_name(self, guard, tmp_path):
        for name in ("id_rsa", "server.pem", "wallet.dat", ".netrc"):
            target = make_file(tmp_path / name, size=100)
            assert guard.check(target).decision == "deny"

    def test_vcs_internals_are_refused(self, guard, tmp_path):
        target = make_file(tmp_path / ".git" / "objects" / "ab" / "cdef", size=100)
        assert guard.check(target).decision == "deny"

    def test_ordinary_user_file_is_allowed(self, guard, tmp_path):
        target = make_file(tmp_path / "holiday.mp4", size=5000)
        assert guard.check(target).decision == "allow"

    def test_hard_linked_file_is_cautioned_with_zero_reclaim(self, guard, tmp_path):
        original = make_file(tmp_path / "one.bin", size=9000)
        os.link(original, tmp_path / "two.bin")
        verdict = guard.check(original)
        assert verdict.decision == "caution"
        assert verdict.reclaim_override == 0
        assert verdict.allowed is True

    def test_directories_are_never_acted_on(self, guard, tmp_path):
        assert guard.check(tmp_path).decision == "deny"

    def test_a_symlink_into_a_system_path_cannot_smuggle_it_through(self, guard, tmp_path):
        link = tmp_path / "innocent.conf"
        os.symlink("/etc/hosts", link)
        assert guard.check(link).decision == "deny"

    def test_extra_protected_directories_are_honoured(self, tmp_path):
        state = tmp_path / "state"
        target = make_file(state / "storageiq.db", size=100)
        guard = Guard(protected_dirs=[str(state)], check_open_files=False)
        assert guard.check(target).decision == "deny"

    def test_containment_rejects_traversal(self, tmp_path):
        assert contained(tmp_path, tmp_path / "a" / ".." / "b") is True
        assert contained(tmp_path, "/etc/passwd") is False


class TestArchive:
    def test_archive_round_trips(self, tmp_path):
        source = tmp_path / "project"
        files = [str(make_file(source / f"log{i}.txt",
                               content=b"repeating log line\n" * 2000)) for i in range(4)]
        result = archive.create(files, tmp_path / "archives", base=str(source))
        assert result.verified
        assert result.archive_bytes < result.original_bytes
        for path in files:
            os.remove(path)
        restored = archive.restore(result.path)
        assert len(restored) == 4
        assert all(os.path.exists(p) for p in restored)

    def test_verification_failure_removes_the_archive(self, tmp_path, monkeypatch):
        """Originals must survive an archive that cannot be read back."""
        files = [str(make_file(tmp_path / "src" / "a.txt", content=b"data" * 500))]
        monkeypatch.setattr(archive, "verify", lambda *a, **k: False)
        result = archive.create(files, tmp_path / "archives", base=str(tmp_path / "src"))
        assert not result.verified
        assert "verification" in result.error
        assert not os.path.exists(result.path)
        assert os.path.exists(files[0])

    def test_listing_reports_what_is_on_disk(self, tmp_path):
        files = [str(make_file(tmp_path / "src" / "a.txt", content=b"x" * 5000))]
        result = archive.create(files, tmp_path / "archives", base=str(tmp_path / "src"))
        assert len(archive.list_archives(tmp_path / "archives")) == 1
        os.remove(result.path)
        assert archive.list_archives(tmp_path / "archives") == []
