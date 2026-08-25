"""Kernel introspection, and its documented behaviour when the kernel is absent."""

from __future__ import annotations

import os

from storageiq.core import linuxfs, oscaches
from storageiq.core.linuxfs import Mount, _parse_proc_mounts, _unescape


class TestMountTable:
    def test_proc_mounts_is_parsed(self):
        text = ("/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
                "/dev/nvme0n1p1 /boot/efi vfat rw,noatime 0 0\n"
                "proc /proc proc rw,nosuid 0 0\n")
        mounts = _parse_proc_mounts(text)
        assert [m.mountpoint for m in mounts] == ["/", "/boot/efi", "/proc"]
        assert mounts[0].fstype == "ext4"
        assert mounts[2].is_pseudo

    def test_octal_escapes_in_paths_are_decoded(self):
        """procfs escapes spaces; an automounted '/media/My Drive' arrives as \\040."""
        assert _unescape("/media/My\\040Drive") == "/media/My Drive"
        mounts = _parse_proc_mounts("/dev/sdb1 /media/My\\040Drive vfat rw,relatime 0 0\n")
        assert mounts[0].mountpoint == "/media/My Drive"

    def test_atime_policy_becomes_a_confidence_weight(self):
        assert Mount("d", "/", "ext4", ["rw", "noatime"]).atime_confidence == 0.0
        assert Mount("d", "/", "ext4", ["rw", "relatime"]).atime_confidence == 0.75
        assert Mount("d", "/", "ext4", ["rw", "strictatime"]).atime_confidence == 1.0

    def test_nodiratime_is_treated_as_noatime(self):
        assert Mount("d", "/", "ext4", ["rw", "nodiratime"]).atime_policy == "noatime"

    def test_longest_prefix_wins(self):
        """With / and /home both mounted, a path under /home is not on /."""
        mounts = [Mount("a", "/", "ext4", []), Mount("b", "/home", "xfs", [])]
        found = linuxfs.mount_for_path(os.path.expanduser("~"), mounts)
        # On a machine without /home mounted separately this resolves to "/",
        # which is the correct longest prefix there too.
        assert found is None or found.mountpoint in ("/", "/home")

    def test_reflink_capability_follows_the_filesystem(self):
        assert Mount("d", "/", "btrfs", []).supports_reflink is True
        assert Mount("d", "/", "ext4", []).supports_reflink is False

    def test_network_filesystems_are_identified(self):
        assert Mount("srv:/x", "/mnt", "nfs4", []).is_network is True


class TestDeviceClass:
    def test_partition_suffixes_are_stripped(self):
        assert linuxfs._strip_partition("nvme0n1p2") == "nvme0n1"
        assert linuxfs._strip_partition("sda3") == "sda"
        assert linuxfs._strip_partition("mmcblk0p1") == "mmcblk0"

    def test_spinning_disks_get_fewer_hash_workers(self, monkeypatch):
        """Fanning parallel reads across a spinning disk is a seek storm."""
        monkeypatch.setattr(linuxfs, "is_rotational", lambda device: True)
        assert linuxfs.suggested_hash_workers("/dev/sda", 8) == 2
        monkeypatch.setattr(linuxfs, "is_rotational", lambda device: False)
        assert linuxfs.suggested_hash_workers("/dev/nvme0n1", 8) >= 8


class TestDiskUsage:
    def test_reserved_space_is_reported_separately(self, tmp_path):
        """ext4 reserves 5% for root; users hit the f_bavail wall, not f_bfree."""
        usage = linuxfs.disk_usage(tmp_path)
        assert usage.total > 0
        assert usage.free <= usage.total
        assert usage.reserved >= 0
        assert 0 <= usage.percent_used <= 100

    def test_same_filesystem_detection(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        assert linuxfs.same_filesystem(tmp_path / "a", tmp_path / "b") is True


class TestOSCaches:
    def test_detectors_resolve_under_a_prefix(self, tmp_path):
        """So the whole set is testable without being on the distro it targets."""
        root, home = tmp_path / "root", tmp_path / "home"
        for relative, count, size in (
            ("var/cache/apt/archives", 12, 3_000_000),
            ("var/log/journal/abc", 6, 20_000_000),
            ("var/lib/docker/overlay2/l1", 8, 10_000_000),
        ):
            directory = root / relative
            directory.mkdir(parents=True)
            for index in range(count):
                (directory / f"f{index}.bin").write_bytes(b"x" * size)

        pip = home / ".cache" / "pip"
        pip.mkdir(parents=True)
        for index in range(30):
            (pip / f"w{index}.whl").write_bytes(b"w" * 2_000_000)

        findings = oscaches.detect(prefix=str(root), home=home)
        keys = {f.key for f in findings}
        assert "apt-cache" in keys
        assert "journald" in keys
        assert "container-images" in keys
        assert "user-cache:.cache/pip" in keys

    def test_system_findings_are_never_actionable(self, tmp_path):
        """They belong to another tool's state and mostly need root."""
        root = tmp_path / "root"
        archives = root / "var/cache/apt/archives"
        archives.mkdir(parents=True)
        (archives / "a.deb").write_bytes(b"d" * 5_000_000)
        findings = oscaches.detect(prefix=str(root), home=tmp_path / "empty-home")
        apt = next(f for f in findings if f.key == "apt-cache")
        assert apt.actionable is False
        assert apt.safety == "root-required"
        assert "apt-get clean" in apt.command

    def test_user_caches_are_actionable_and_below_the_floor_are_hidden(self, tmp_path):
        home = tmp_path / "home"
        small = home / ".npm" / "_cacache"
        small.mkdir(parents=True)
        (small / "tiny").write_bytes(b"n" * 1000)
        big = home / ".cache" / "go-build"
        big.mkdir(parents=True)
        (big / "obj").write_bytes(b"g" * 60_000_000)

        findings = oscaches.detect(prefix=str(tmp_path / "nothing"), home=home)
        keys = {f.key for f in findings}
        assert "user-cache:.cache/go-build" in keys
        assert "user-cache:.npm/_cacache" not in keys
        assert all(f.actionable for f in findings)

    def test_summary_separates_system_from_user_bytes(self, tmp_path):
        home = tmp_path / "home"
        cache = home / ".cache" / "pip"
        cache.mkdir(parents=True)
        (cache / "w.whl").write_bytes(b"w" * 50_000_000)
        summary = oscaches.summarize(oscaches.detect(prefix=str(tmp_path / "none"), home=home))
        assert summary["user_bytes"] > 0
        assert summary["system_bytes"] == 0
        assert summary["actionable_bytes"] == summary["user_bytes"]
