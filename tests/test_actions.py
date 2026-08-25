"""Planning, execution, the journal, and the staged-versus-freed distinction."""

from __future__ import annotations

import os

from storageiq.core.actions import (
    KIND_ARCHIVE, KIND_TRASH, build_plan, execute, list_batches, new_batch_id,
    purge_batch, undo,
)
from storageiq.core.protect import Guard

from .conftest import add_file_row, make_file


def seeded_scan(db, scan_id, tmp_path, count=3):
    """A scan whose rows point at real files, so actions can act on them."""
    paths = []
    for index in range(count):
        path = make_file(tmp_path / "Downloads" / f"copy{index}.pdf",
                         content=b"D" * 300_000, age_days=200)
        add_file_row(db, scan_id, path, size=300_000, category="document",
                     age_days=200, dup_group="abc", dup_keeper=1 if index == 0 else 0)
        paths.append(path)
    return paths


def test_batch_ids_do_not_collide():
    """Regression: timestamp-only ids merged two cleanups started in one second,
    leaving the earlier batch unrestorable."""
    assert len({new_batch_id() for _ in range(200)}) == 200


def test_dry_run_touches_nothing(db, scan_id, tmp_path):
    paths = seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    report = execute(db, plan, dry_run=True)
    assert all(p.exists() for p in paths)
    assert report.dry_run is True
    assert "dry run" in " ".join(report.notes)
    assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0


def test_the_kept_copy_is_never_planned(db, scan_id, tmp_path):
    paths = seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    planned = {a.path for a in plan.actions}
    assert str(paths[0]) not in planned
    assert len(planned) == 2


def test_commit_moves_files_and_journals_every_one(db, scan_id, tmp_path, isolated_trash):
    seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    report = execute(db, plan, dry_run=False, archive_dir=tmp_path / "archives")
    assert report.succeeded == 2
    assert report.failed == 0
    rows = db.execute("SELECT status, kind, dst FROM actions WHERE batch_id=?",
                      (plan.batch_id,)).fetchall()
    assert len(rows) == 2
    assert all(r["status"] == "done" and r["dst"] for r in rows)


def test_trashing_reports_staged_not_freed(db, scan_id, tmp_path, isolated_trash):
    """The lie this project exists not to tell: a rename frees nothing."""
    seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    report = execute(db, plan, dry_run=False, archive_dir=tmp_path / "archives")
    assert report.staged_bytes == 600_000
    assert report.freed_bytes == 0
    assert "still on the volume" in " ".join(report.notes)


def test_undo_restores_every_trashed_file(db, scan_id, tmp_path, isolated_trash):
    paths = seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    execute(db, plan, dry_run=False, archive_dir=tmp_path / "archives")
    assert not paths[1].exists()
    result = undo(db, plan.batch_id)
    assert result["restored"] == 2
    assert all(p.exists() for p in paths)


def test_purge_is_the_step_that_frees_bytes(db, scan_id, tmp_path, isolated_trash):
    seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    execute(db, plan, dry_run=False, archive_dir=tmp_path / "archives")
    result = purge_batch(db, plan.batch_id)
    assert result["freed_bytes"] == 600_000


def test_guarded_paths_are_refused_not_planned(db, scan_id, tmp_path):
    key = make_file(tmp_path / "secrets" / "id_rsa", content=b"k" * 300_000)
    add_file_row(db, scan_id, key, size=300_000, dup_group="zzz", dup_keeper=0)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    assert str(key) not in {a.path for a in plan.actions}
    assert str(key) in {a.path for a in plan.refused}


def test_a_file_is_only_acted_on_once(db, scan_id, tmp_path):
    """A file can be both a duplicate and dormant; it must not be planned twice."""
    path = make_file(tmp_path / "Downloads" / "old.iso", content=b"I" * 400_000, age_days=900)
    add_file_row(db, scan_id, path, size=400_000, category="disk_image",
                 age_days=900, staleness=99.0, cold_score=0.99, dup_group="q", dup_keeper=0)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      min_size=1024)
    assert [a.path for a in plan.actions].count(str(path)) == 1


def test_regenerable_files_are_trashed_and_user_data_archived(db, scan_id, tmp_path):
    cache = make_file(tmp_path / "cache" / "blob.whl", content=b"C" * 400_000, age_days=900)
    photo = make_file(tmp_path / "Pictures" / "raw.dng", content=b"P" * 400_000, age_days=1500)
    add_file_row(db, scan_id, cache, size=400_000, category="cache",
                 age_days=900, cold_score=0.99)
    add_file_row(db, scan_id, photo, size=400_000, category="image",
                 age_days=1500, cold_score=0.99)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("stale",), min_size=1024)
    kinds = {a.path: a.kind for a in plan.actions}
    assert kinds[str(cache)] == KIND_TRASH
    assert kinds[str(photo)] == KIND_ARCHIVE


def test_a_failed_archive_leaves_originals_alone(db, scan_id, tmp_path, isolated_trash, monkeypatch):
    from storageiq.core import archive as archive_mod
    photo = make_file(tmp_path / "Pictures" / "raw.dng", content=b"P" * 400_000, age_days=1500)
    add_file_row(db, scan_id, photo, size=400_000, category="image",
                 age_days=1500, cold_score=0.99)
    monkeypatch.setattr(archive_mod, "verify", lambda *a, **k: False)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("stale",), min_size=1024)
    report = execute(db, plan, dry_run=False, archive_dir=tmp_path / "archives")
    assert photo.exists()
    assert report.failed == 1


def test_batches_are_listed_with_their_state(db, scan_id, tmp_path, isolated_trash):
    seeded_scan(db, scan_id, tmp_path)
    plan = build_plan(db, scan_id, str(tmp_path), guard=Guard(check_open_files=False),
                      include=("duplicates",))
    execute(db, plan, dry_run=False, archive_dir=tmp_path / "archives")
    batches = list_batches(db)
    assert batches[0]["id"] == plan.batch_id
    assert batches[0]["state"] == "committed"
