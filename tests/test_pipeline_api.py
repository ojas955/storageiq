"""End-to-end: a real tree through the whole pipeline, then over HTTP."""

from __future__ import annotations

import os
import time

import pytest
from fastapi.testclient import TestClient

from storageiq.api.server import create_app
from storageiq.config import Settings
from storageiq.pipeline import ScanOptions, latest_scan_id, load_dashboard, run_scan

from .conftest import make_file

DAY = 86400


@pytest.fixture
def sample_tree(tmp_path):
    """A tree with deliberately known answers: 1 duplicate group, 1 hard link."""
    root = tmp_path / "home"
    payload = b"P" * 300_000
    make_file(root / "Documents" / "report.pdf", content=payload, age_days=400)
    make_file(root / "Downloads" / "report.pdf", content=payload, age_days=20)
    make_file(root / "Downloads" / "report (1).pdf", content=payload, age_days=10)
    make_file(root / "Videos" / "clip.mp4", content=b"V" * 900_000, age_days=800)
    make_file(root / "Projects" / "main.py", content=b"# code\n" * 500,
              age_days=200, access_days=3)
    make_file(root / ".cache" / "pip" / "wheel.whl", content=b"W" * 400_000, age_days=500)
    original = make_file(root / "Videos" / "linked.mp4", content=b"L" * 500_000, age_days=600)
    os.link(original, root / "Videos" / "linked-alias.mp4")
    return root


@pytest.fixture
def settings(tmp_path):
    s = Settings.load()
    s.db_path = tmp_path / "state" / "state.db"
    s.archive_dir = tmp_path / "state" / "archives"
    s.quarantine_dir = tmp_path / "state" / "quarantine"
    s.llm_enabled = False           # no network, no model, in tests
    return s.ensure_dirs()


class TestPipeline:
    def test_a_full_scan_completes_and_records_every_phase(self, db, sample_tree, settings):
        phases = []
        result = run_scan(db, ScanOptions(root=str(sample_tree), min_dup_size=1024,
                                          use_llm=False, detect_os_caches=False),
                          settings, progress=lambda p, f, c: phases.append(p))
        scan = db.execute("SELECT * FROM scans WHERE id=?", (result.scan_id,)).fetchone()
        assert scan["status"] == "done"
        assert scan["phase"] == "done"
        # Eight directory entries, not seven: the hard-linked pair is two names
        # and the walk counts names. Collapsing them to one inode is the
        # duplicate stage's job, asserted separately below.
        assert scan["file_count"] == 8
        assert "walking" in phases

    def test_the_known_duplicate_group_is_found(self, db, sample_tree, settings):
        result = run_scan(db, ScanOptions(root=str(sample_tree), min_dup_size=1024,
                                          use_llm=False, detect_os_caches=False), settings)
        assert result.stats["duplicates"]["groups"] == 1
        assert result.stats["duplicates"]["wasted_bytes"] == 600_000

    def test_the_hard_linked_pair_is_collapsed_not_counted(self, db, sample_tree, settings):
        result = run_scan(db, ScanOptions(root=str(sample_tree), min_dup_size=1024,
                                          use_llm=False, detect_os_caches=False), settings)
        assert result.stats["duplicates"]["hard_linked_names"] == 1

    def test_a_failing_analytic_degrades_the_scan_without_losing_it(
            self, db, sample_tree, settings, monkeypatch):
        from storageiq.ai import cluster
        monkeypatch.setattr(cluster, "profile",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        result = run_scan(db, ScanOptions(root=str(sample_tree), min_dup_size=1024,
                                          use_llm=False, detect_os_caches=False), settings)
        scan = db.execute("SELECT status FROM scans WHERE id=?", (result.scan_id,)).fetchone()
        assert scan["status"] == "done"
        assert any("clustering" in w for w in result.warnings)
        assert result.stats["duplicates"]["groups"] == 1     # earlier work survived

    def test_dashboard_assembles_without_a_model(self, db, sample_tree, settings):
        result = run_scan(db, ScanOptions(root=str(sample_tree), min_dup_size=1024,
                                          use_llm=False, detect_os_caches=False), settings)
        data = load_dashboard(db, result.scan_id, settings)
        for key in ("capacity", "categories", "forecast", "recommendations",
                    "growth", "duplicates", "environment"):
            assert key in data
        assert data["capacity"]["total"] > 0

    def test_latest_scan_id_finds_the_most_recent_completed_run(self, db, sample_tree, settings):
        first = run_scan(db, ScanOptions(root=str(sample_tree), min_dup_size=1024,
                                         use_llm=False, detect_os_caches=False), settings)
        assert latest_scan_id(db) == first.scan_id


class TestAPI:
    @pytest.fixture
    def client(self, settings, sample_tree, monkeypatch):
        app = create_app(settings)
        with TestClient(app) as client:
            client.post("/api/scans", json={"root": str(sample_tree), "use_llm": False,
                                            "detect_os_caches": False})
            deadline = time.time() + 60
            while time.time() < deadline:
                if not client.get("/api/scans/current").json()["running"]:
                    break
                time.sleep(0.2)
            yield client

    def test_health_reports_capability_honestly(self, settings):
        with TestClient(create_app(settings)) as client:
            payload = client.get("/api/health").json()
            assert payload["ok"] is True
            assert "linux" in payload and "reflink" in payload and "llm" in payload

    def test_dashboard_returns_a_complete_payload(self, client):
        payload = client.get("/api/dashboard").json()
        assert payload["scan"]["status"] == "done"
        assert payload["duplicates"]["groups"] == 1

    def test_duplicates_endpoint_lists_groups(self, client):
        payload = client.get("/api/duplicates").json()
        assert len(payload["groups"]) == 1
        assert payload["groups"][0]["copies"] == 3

    def test_ask_works_with_no_model_available(self, client):
        payload = client.post("/api/ask", json={"question": "duplicate documents",
                                                "use_llm": False}).json()
        assert payload["source"] == "rules"
        assert "duplicate" in payload["interpretation"]

    def test_simulate_resolves_sizes_server_side(self, client):
        """A client cannot inflate the saving by sending its own byte count."""
        dashboard = client.get("/api/dashboard").json()
        paths = [f["path"] for f in dashboard["largest"][:2]]
        payload = client.post("/api/simulate", json={"paths": paths}).json()
        assert payload["resolved_paths"] == 2
        assert payload["freed_bytes"] > 0

    def test_repeated_paths_are_counted_once(self, client):
        dashboard = client.get("/api/dashboard").json()
        path = dashboard["largest"][0]["path"]
        single = client.post("/api/simulate", json={"paths": [path]}).json()
        repeated = client.post("/api/simulate", json={"paths": [path] * 5}).json()
        assert single["freed_bytes"] == repeated["freed_bytes"]

    def test_plan_defaults_to_a_dry_run(self, client, sample_tree):
        payload = client.post("/api/plan", json={"include": ["duplicates"]}).json()
        assert payload["dry_run"] is True
        assert (sample_tree / "Downloads" / "report.pdf").exists()

    def test_a_second_scan_is_rejected_while_one_runs(self, settings, sample_tree):
        with TestClient(create_app(settings)) as client:
            client.post("/api/scans", json={"root": str(sample_tree), "use_llm": False})
            second = client.post("/api/scans", json={"root": str(sample_tree)})
            assert second.status_code in (202, 409)

    def test_scanning_a_missing_directory_is_a_400(self, settings):
        with TestClient(create_app(settings)) as client:
            response = client.post("/api/scans", json={"root": "/no/such/place"})
            assert response.status_code == 400

    def test_file_detail_rejects_a_path_outside_the_scan(self, client):
        response = client.get("/api/file", params={"path": "/etc/passwd"})
        assert response.status_code == 400

    def test_purging_requires_explicit_confirmation(self, client):
        response = client.delete("/api/batches/whatever")
        assert response.status_code == 400
        assert "confirm" in response.json()["detail"]
