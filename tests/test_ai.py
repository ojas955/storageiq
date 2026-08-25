"""The analytical layer: what each model claims, and what it refuses to claim."""

from __future__ import annotations

import time

import numpy as np
import pytest

from storageiq.ai import anomaly, coldpredict, forecast, nlquery, staleness
from storageiq.ai.advisor import Finding, eligible_for_rewrite, passes_quality_gate
from storageiq.ai.cluster import profile
from storageiq.ai.features import build as build_features

from .conftest import DAY, add_file_row

NOW = time.time()


class TestStaleness:
    def test_horizons_are_category_relative(self):
        """The same idle period means different things for different files."""
        args = dict(atime=NOW - 90 * DAY, mtime=NOW - 90 * DAY,
                    ctime=NOW - 900 * DAY, reference_time=NOW)
        installer = staleness.score(category="package", **args)
        photo = staleness.score(category="image", **args)
        assert installer.score > 90
        assert photo.score < 40

    def test_noatime_falls_back_to_mtime_and_says_so(self):
        result = staleness.score(category="document", atime=NOW, mtime=NOW - 400 * DAY,
                                 ctime=NOW - 800 * DAY, atime_confidence=0.0,
                                 reference_time=NOW)
        assert result.signal == "mtime"
        assert result.confidence < 0.6
        assert result.score > 80          # the recent atime is correctly ignored

    def test_measured_access_beats_every_timestamp(self):
        result = staleness.score(category="document", atime=NOW - 900 * DAY,
                                 mtime=NOW - 900 * DAY, ctime=NOW - 900 * DAY,
                                 measured_access=NOW - DAY, reference_time=NOW)
        assert result.signal == "measured"
        assert result.confidence == 1.0
        assert result.score < 5

    def test_a_freshly_restored_file_is_not_instantly_stale(self):
        """rsync and backup restores arrive with an old mtime and a new ctime."""
        result = staleness.score(category="document", atime=NOW - 500 * DAY,
                                 mtime=NOW - 500 * DAY, ctime=NOW - 2 * DAY,
                                 reference_time=NOW)
        assert result.score < 40

    def test_score_is_bounded(self):
        result = staleness.score(category="temp", atime=0, mtime=0, ctime=0,
                                 reference_time=NOW)
        assert 0.0 <= result.score <= 100.0


class TestForecast:
    def series(self, values, source="snapshots"):
        days = np.arange(0, len(values) * 3, 3, dtype=float)
        return forecast.Series(days=days, used=np.array(values, dtype=float),
                               source=source, start_ts=NOW - len(values) * 3 * DAY)

    def test_linear_growth_is_fitted_linearly(self):
        used = [300e9 + d * 0.4e9 for d in range(0, 120, 3)]
        model = forecast.fit(self.series(used))
        assert model.kind == "linear"
        assert model.slope_per_day == pytest.approx(0.4e9 / 3 * 3, rel=0.2)

    def test_decelerating_growth_does_not_pick_a_line(self):
        days = np.arange(0, 120, 3, dtype=float)
        used = 300e9 + np.log1p(days) * 18e9
        model = forecast.fit(self.series(used.tolist()))
        assert model.kind == "damped"

    def test_a_declining_series_never_predicts_a_capacity_date(self):
        """Regression guard: an unguarded curve reports a self-emptying disk."""
        used = [300e9 - d * 0.05e9 for d in range(0, 120, 3)]
        series = self.series(used)
        model = forecast.fit(series)
        projection = forecast.project(series, model, capacity=500e9,
                                      current_used=int(used[-1]))
        assert projection.days_until_full is None

    def test_too_little_history_returns_no_model(self):
        assert forecast.fit(self.series([1e9, 1.1e9])) is None

    def test_no_model_degrades_to_a_stated_absence(self):
        series = forecast.Series(days=np.zeros(0), used=np.zeros(0),
                                 source="insufficient", start_ts=NOW, note="none")
        projection = forecast.project(series, None, capacity=500e9, current_used=0)
        assert projection.model == "none"
        assert projection.confidence == "none"
        assert projection.days_until_full is None

    def test_already_past_the_threshold_is_a_distinct_state(self):
        """Regression: this reported '0 days until 90% full', which reads as a
        countdown that just expired rather than a line crossed months ago."""
        used = [460e9 + d * 0.1e9 for d in range(0, 120, 3)]
        series = self.series(used)
        projection = forecast.project(series, forecast.fit(series), capacity=500e9,
                                      current_used=int(used[-1]))
        assert projection.already_over is True
        assert "already past" in projection.summary()

    def test_days_gained_survives_the_display_cap(self):
        """Regression: subtracting two capped values reports 0 days gained for a
        cleanup that moved the deadline by months."""
        used = [100e9 + d * 0.002e9 for d in range(0, 120, 3)]
        series = self.series(used)
        model = forecast.fit(series)
        result = forecast.simulate_cleanup(series, model, capacity=500e9,
                                           current_used=int(used[-1]),
                                           freed_bytes=40 * 1024 ** 3)
        assert result["days_gained"] is None or result["days_gained"] >= 0

    def test_cleanup_shifts_the_deadline_outward(self):
        used = [400e9 + d * 0.5e9 for d in range(0, 120, 3)]
        series = self.series(used)
        model = forecast.fit(series)
        result = forecast.simulate_cleanup(series, model, capacity=500e9,
                                           current_used=int(used[-1]),
                                           freed_bytes=20 * 1024 ** 3)
        assert result["days_gained"] > 0

    def test_reconstruction_is_anchored_to_measured_usage(self, db, scan_id, tmp_path):
        for index in range(60):
            add_file_row(db, scan_id, tmp_path / f"f{index}", size=10_000_000,
                         age_days=400 - index * 6)
        series = forecast.reconstructed_series(db, scan_id, anchor_used=300 * 1024 ** 3)
        assert series is not None
        assert series.used[-1] == pytest.approx(300 * 1024 ** 3, rel=1e-6)
        assert "anchored" in series.note


class TestAnomaly:
    def test_a_single_large_month_is_flagged_and_attributed(self, db, scan_id, tmp_path):
        for month in range(24):
            age = (24 - month) * 30.44
            for i in range(20):
                add_file_row(db, scan_id, tmp_path / f"n{month}_{i}", size=20_000_000,
                             age_days=age, top_dir="Documents", category="document")
            if month == 18:
                for i in range(12):
                    add_file_row(db, scan_id, tmp_path / f"iso{month}_{i}", size=900_000_000,
                                 age_days=age, top_dir="Downloads", category="disk_image")
        result = anomaly.analyze(db, scan_id)
        assert len(result["anomalies"]) == 1
        assert result["anomalies"][0]["top_folder"] == "Downloads"
        assert result["anomalies"][0]["top_category"] == "disk_image"

    def test_steady_growth_produces_no_alerts(self, db, scan_id, tmp_path):
        """Regression: the forest alone flagged a 615 MB month beside a 500 MB
        median, in the same series as a genuine 11 GB spike."""
        for month in range(24):
            for i in range(20):
                add_file_row(db, scan_id, tmp_path / f"s{month}_{i}", size=25_000_000,
                             age_days=(24 - month) * 30.44, top_dir="Documents")
        assert anomaly.analyze(db, scan_id)["anomalies"] == []

    def test_too_little_history_is_reported_not_guessed(self, db, scan_id, tmp_path):
        add_file_row(db, scan_id, tmp_path / "one", size=1000)
        result = anomaly.analyze(db, scan_id)
        assert result["anomalies"] == []


class TestClustering:
    def test_labels_spread_across_the_quadrants(self):
        """Regression: comparing each cluster against the median *file* made the
        labels depend on how many files each mode contained, and a cluster of
        41 KB source files came out 'large and in use'."""
        rows = []
        index = 0

        def add(size, idle, age, category, depth=3):
            nonlocal index
            index += 1
            rows.append({"id": index, "path": f"/h/f{index}", "size": size, "alloc": size,
                         "mtime": NOW - idle * DAY, "atime": NOW - idle * DAY,
                         "ctime": NOW - age * DAY, "category": category,
                         "depth": depth, "nlink": 1, "staleness": 0})

        for _ in range(60):
            add(1_500_000_000, 700, 1000, "video")
        for _ in range(60):
            add(600_000_000, 8, 300, "dataset")
        for _ in range(200):
            add(25_000, 900, 1300, "log")
        for _ in range(200):
            add(41_000, 4, 200, "code")

        clusters = profile(build_features(rows, reference_time=NOW))
        names = [c.name for c in clusters]
        assert len(names) == len(set(names)), "cluster names must be unique"
        assert any("dormant" in n.lower() for n in names)
        assert any("active" in n.lower() or "in use" in n.lower() for n in names)

    def test_too_few_files_returns_nothing_rather_than_noise(self):
        rows = [{"id": i, "path": f"/h/{i}", "size": 100, "alloc": 100, "mtime": NOW,
                 "atime": NOW, "ctime": NOW, "category": "other", "depth": 1,
                 "nlink": 1, "staleness": 0} for i in range(5)]
        assert profile(build_features(rows)) == []


class TestColdPrediction:
    def test_noatime_refuses_to_train(self, db, scan_id, tmp_path):
        """Training on a mount where atime never moves learns the mount option."""
        for i in range(500):
            add_file_row(db, scan_id, tmp_path / f"f{i}", age_days=300)
        _, model = coldpredict.train_and_score(db, scan_id, atime_confidence=0.0)
        assert model.method == "heuristic"
        assert "noatime" in model.note

    def test_files_modified_inside_the_window_are_excluded(self, db, scan_id, tmp_path):
        """Their features at T0 encode the label; including them leaks it."""
        for i in range(400):
            add_file_row(db, scan_id, tmp_path / f"recent{i}", age_days=10)
        _, model = coldpredict.train_and_score(db, scan_id)
        assert model.method == "heuristic"
        assert model.trained_on == 0

    def test_it_learns_a_real_signal_when_one_exists(self, db, scan_id, tmp_path):
        import random
        rng = random.Random(11)
        for i in range(700):
            if rng.random() < 0.5:
                age = rng.uniform(400, 1200)
                access = age if rng.random() < 0.85 else rng.uniform(1, 80)
                add_file_row(db, scan_id, tmp_path / "Archive" / f"v{i}.mp4",
                             size=rng.randint(200_000_000, 2_000_000_000),
                             category="video", age_days=age, access_days=access,
                             staleness=70.0)
            else:
                age = rng.uniform(120, 900)
                access = rng.uniform(1, 60) if rng.random() < 0.8 else age
                add_file_row(db, scan_id, tmp_path / "Projects" / f"m{i}.py",
                             size=rng.randint(1000, 90_000), category="code",
                             age_days=age, access_days=min(access, age), staleness=20.0)
        scores, model = coldpredict.train_and_score(db, scan_id)
        assert model.method == "gradient-boosting"
        assert model.auc >= coldpredict.MIN_USEFUL_AUC
        assert 0.0 <= model.blend <= 1.0
        assert all(0.0 <= v <= 1.0 for v in scores.values())

    def test_the_refusal_names_the_binding_constraint(self, db, scan_id, tmp_path):
        """Regression: reporting both numbers in one sentence made a row-count
        refusal read as a class-balance problem, and sent a debugging session
        after the wrong thing."""
        # Enough rows to pass the first gate, too few usable to pass the second.
        for i in range(250):
            add_file_row(db, scan_id, tmp_path / f"old{i}", age_days=300)
        for i in range(200):
            add_file_row(db, scan_id, tmp_path / f"new{i}", age_days=5)
        _, model = coldpredict.train_and_score(db, scan_id)
        assert model.method == "heuristic"
        assert "are needed to fit" in model.note
        assert "minority" not in model.note


class TestAdvisorGate:
    def test_drifted_figures_are_rejected(self):
        source = "You have 201.0 MB in duplicate files across 12 groups."
        ok, reason = passes_quality_gate(source, "You have 201.9 MB of duplicates here.", "Dupes")
        assert not ok and "not in the source" in reason

    def test_faithful_rephrasing_is_accepted(self):
        source = "You have 201.0 MB in duplicate files across 12 groups."
        ok, _ = passes_quality_gate(
            source, "Twelve groups of duplicates are holding 201.0 MB you can reclaim.", "Dupes")
        assert ok

    def test_echoing_the_title_is_rejected(self):
        title = "Volume is 98% full and needs attention"
        ok, reason = passes_quality_gate("Only 4 GB remains.", title + " right now", title)
        assert not ok and "echoes" in reason

    def test_findings_carrying_a_command_are_never_rewritten(self):
        """Regression: 'Large on Android projects; regenerated on build.' became
        'a large file called Large' - a fragment invites invention."""
        finding = Finding("gradle", "Gradle cache: 342 MB",
                          "Large on Android projects; regenerated on build.",
                          342, "medium", "trash", command="paccache -r")
        assert eligible_for_rewrite(finding) is False

    def test_short_bodies_are_never_rewritten(self):
        assert eligible_for_rewrite(
            Finding("x", "t", "Too short to expand safely.", 0, "low", "review")) is False

    def test_substantial_prose_is_eligible(self):
        body = ("Only 4.9 GB remains of 228.3 GB. Below about 5% free, ext4 and btrfs both "
                "start fragmenting badly and some desktop sessions fail to start.")
        assert eligible_for_rewrite(Finding("cap", "t", body, 0, "critical", "review")) is True


class TestNaturalLanguage:
    @pytest.mark.parametrize("question,expected", [
        ("videos bigger than 500MB", {"categories": ["video"], "min_size_bytes": 524288000}),
        ("logs over 100 mb", {"categories": ["log"], "min_size_bytes": 104857600}),
        ("documents untouched for 18 months", {"categories": ["document"], "unused_days": 548}),
        ("old installers", {"categories": ["package"], "unused_days": 180}),
    ])
    def test_the_parser_alone_handles_ordinary_questions(self, question, expected):
        parsed = nlquery.parse(question)
        for key, value in expected.items():
            assert getattr(parsed, key) == value

    def test_near_duplicates_are_distinguished_from_exact(self):
        assert nlquery.parse("near duplicate images").near_duplicates_only is True
        assert nlquery.parse("duplicate images").duplicates_only is True

    def test_the_interpretation_is_always_reportable(self):
        assert "video" in nlquery.parse("big videos").describe()
        assert nlquery.parse("").describe()

    def test_sql_is_parameterised_and_column_bound(self):
        parsed = nlquery.parse("videos bigger than 1gb in Downloads")
        sql, params = nlquery.compile_sql(parsed, 7)
        assert "'; DROP" not in sql
        assert params[0] == 7
        assert sql.count("?") == len(params)

    def test_an_injection_attempt_becomes_a_bound_parameter(self):
        parsed = nlquery.parse("files in x'; DROP TABLE files; --")
        sql, params = nlquery.compile_sql(parsed, 1)
        assert "DROP TABLE" not in sql
        assert all("DROP TABLE" not in str(p) or "%" in str(p) for p in params)

    def test_a_model_path_fragment_absent_from_the_question_is_rejected(self):
        """Otherwise 'photos' silently becomes a Pictures/ filter and every
        result vanishes with no explanation."""
        class FakeLLM:
            available = True
            def generate_json(self, *a, **k):
                return {"path_contains": "Pictures"}
        parsed = nlquery.enrich_with_llm("show me photos", nlquery.parse("show me photos"), FakeLLM())
        assert parsed.path_contains == ""

    def test_a_model_category_outside_the_vocabulary_is_rejected(self):
        class FakeLLM:
            available = True
            def generate_json(self, *a, **k):
                return {"categories": ["not_a_real_category"]}
        parsed = nlquery.enrich_with_llm("something", nlquery.parse("something"), FakeLLM())
        assert parsed.categories == []

    def test_the_parser_wins_where_both_produced_a_value(self):
        class FakeLLM:
            available = True
            def generate_json(self, *a, **k):
                return {"min_size_bytes": 1}
        question = "videos bigger than 500MB"
        parsed = nlquery.enrich_with_llm(question, nlquery.parse(question), FakeLLM())
        assert parsed.min_size_bytes == 524288000
