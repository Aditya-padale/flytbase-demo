"""Tests for entity tracking, re-entry counting, zone dwell loitering, and rolling summary."""

from datetime import datetime, timedelta

from backend.app.memory import AgentMemory
from backend.app.models import SimulationFrame, Telemetry
from backend.app.perception import fallback_perceive
from backend.app.simulation import load_scenario


def _frame(idx: int, desc: str, zone: str = "main_gate", base_hour: int = 11) -> SimulationFrame:
    ts = (datetime(2026, 12, 18, base_hour, 0, 0) + timedelta(seconds=15 * idx)).isoformat()
    return SimulationFrame(
        frame_id=f"m_{idx:03d}",
        timestamp=ts,
        telemetry=Telemetry(
            lat=37.4212,
            lon=-122.0840,
            altitude_m=24.0,
            zone=zone,
            battery_pct=90.0,
            speed=4.0,
        ),
        description=desc,
    )


def test_truck_reentry_counted_as_two():
    mem = AgentMemory(loitering_dwell_frames=4, reentry_gap_frames=4, rolling_interval=5)
    sequence = [
        _frame(1, "Blue Ford F150 entering main gate.", "main_gate"),
        _frame(2, "Blue Ford F150 driving across parking lot.", "parking_lot"),
        _frame(3, "Blue Ford F150 exiting main gate.", "main_gate"),
        _frame(4, "Quiet patrol over perimeter fence.", "perimeter_fence"),
        _frame(5, "Quiet patrol over main building.", "main_building"),
        _frame(6, "Quiet patrol over parking lot.", "parking_lot"),
        _frame(7, "Quiet patrol over garage.", "garage"),
        _frame(8, "Blue Ford F150 entering main gate.", "main_gate"),
        _frame(9, "Blue Ford F150 spotted at garage.", "garage"),
    ]
    for f in sequence:
        p = fallback_perceive(f)
        mem.update(f, p)

    tracks = mem.get_tracks()
    assert len(tracks) == 1
    truck = tracks[0]
    assert truck.label == "Blue Ford F150"
    assert truck.entry_count == 2
    assert set(truck.zones_visited) == {"main_gate", "parking_lot", "garage"}


def test_normal_day_scenario_memory_two_entries_no_loitering():
    sc = load_scenario("normal_day")
    mem = AgentMemory()
    for f in sc.frames:
        mem.update(f, fallback_perceive(f))

    f150 = [t for t in mem.get_tracks() if "F150" in t.label]
    assert len(f150) == 1
    assert f150[0].entry_count == 2
    assert all(not st.is_loitering for st in mem.dwell_states.values())
    assert "Blue Ford F150" in mem.rolling_summary


def test_dwell_loitering_vs_daytime_brief_presence():
    mem_day = AgentMemory(loitering_dwell_frames=4)
    for i in range(2):
        f = _frame(i, "Daytime courier person walking toward main gate.", "main_gate", base_hour=13)
        mem_day.update(f, fallback_perceive(f))
    assert not mem_day.dwell_states["main_gate"].is_loitering

    mem_night = AgentMemory(loitering_dwell_frames=4)
    for i in range(5):
        f = _frame(i, "Person standing near main gate keypad.", "main_gate", base_hour=0)
        mem_night.update(f, fallback_perceive(f))
    assert mem_night.dwell_states["main_gate"].is_loitering
    assert mem_night.dwell_states["main_gate"].consecutive_frames == 5
