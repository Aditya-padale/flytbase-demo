"""Tests for SQLite + FTS5 indexing, time-range filtering, and object search."""

from pathlib import Path

from backend.app.index import FrameIndex
from backend.app.pipeline import SecurityPipeline


def test_index_query_by_object_truck_returns_only_truck_frames(tmp_path: Path):
    idx = FrameIndex(str(tmp_path / "idx.db"))
    pipe = SecurityPipeline(idx)
    pipe.process_scenario_sync("normal_day")

    truck_frames = idx.query_frames(scenario_id="normal_day", object_query="truck")
    assert len(truck_frames) >= 6
    assert all(
        any(o["type"] == "truck" for o in f["objects"]) or "f150" in f["description"].lower()
        for f in truck_frames
    )
    # Ensure non-truck frames (like silver Toyota Camry) are excluded
    assert not any("camry" in f["description"].lower() for f in truck_frames)
    idx.close()


def test_index_query_by_time_range(tmp_path: Path):
    idx = FrameIndex(str(tmp_path / "idx_time.db"))
    pipe = SecurityPipeline(idx)
    pipe.process_scenario_sync("midnight_intruder")

    early_night = idx.query_frames(
        scenario_id="midnight_intruder",
        from_ts="00:00",
        to_ts="00:05",
    )
    assert len(early_night) > 0
    for f in early_night:
        hhmm = f["timestamp"][11:16]
        assert "00:00" <= hhmm <= "00:05"
    idx.close()


def test_index_query_by_zone_and_severity(tmp_path: Path):
    idx = FrameIndex(str(tmp_path / "idx_sev.db"))
    pipe = SecurityPipeline(idx)
    pipe.process_scenario_sync("emergency")

    crit_garage = idx.query_frames(scenario_id="emergency", zone="garage", severity="critical")
    assert len(crit_garage) > 0
    assert all(f["zone"] == "garage" and f["severity_max"] == "critical" for f in crit_garage)
    idx.close()


def test_concurrent_reads_are_thread_safe(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    idx = FrameIndex(str(tmp_path / "concurrent.db"))
    pipe = SecurityPipeline(idx)
    pipe.process_scenario_sync("normal_day")

    def read_all(_i: int):
        idx.query_frames(scenario_id="normal_day", limit=250)
        idx.get_alerts("normal_day")
        idx.get_logs("normal_day")
        idx.get_tracks("normal_day")
        idx.get_latest_run("normal_day")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(read_all, range(32)))
    idx.close()
