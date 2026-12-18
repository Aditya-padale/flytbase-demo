"""Tests for declarative alert rules engine, escalation, deduplication, and telemetry anomalies."""

from datetime import datetime, timedelta
from pathlib import Path

from backend.app.index import FrameIndex
from backend.app.memory import AgentMemory
from backend.app.models import SimulationFrame, Telemetry
from backend.app.perception import fallback_perceive
from backend.app.pipeline import SecurityPipeline
from backend.app.rules import AlertRulesEngine


def _make_frame(
    idx: int,
    desc: str,
    zone: str = "main_gate",
    ts: str | None = None,
    battery_pct: float = 85.0,
    altitude_m: float = 24.0,
    lat: float = 37.4212,
    lon: float = -122.0840,
) -> SimulationFrame:
    stamp = ts or (datetime(2026, 12, 19, 0, 1, 0) + timedelta(seconds=15 * idx)).isoformat()
    return SimulationFrame(
        frame_id=f"r_{idx:03d}",
        timestamp=stamp,
        telemetry=Telemetry(
            lat=lat,
            lon=lon,
            altitude_m=altitude_m,
            zone=zone,
            battery_pct=battery_pct,
            speed=4.0,
        ),
        description=desc,
    )


def test_loitering_at_0001_raises_critical_alert_and_dedups():
    mem = AgentMemory(loitering_dwell_frames=4)
    rules = AlertRulesEngine()
    raised = []
    for i in range(10):
        f = _make_frame(i, "Person loitering outside main gate keypad.", zone="main_gate")
        p = fallback_perceive(f)
        mem.update(f, p)
        raised.extend(rules.evaluate(f, p, mem))

    loiter_alerts = [a for a in raised if a.rule_id == "loitering_gate_perimeter"]
    assert len(loiter_alerts) == 1  # Deduped across 10 consecutive frames
    assert loiter_alerts[0].severity == "critical"
    assert len(loiter_alerts[0].evidence_frame_ids) >= 1
    assert loiter_alerts[0].recommended_action


def test_no_loitering_alert_for_daytime_brief_presence():
    mem = AgentMemory(loitering_dwell_frames=4)
    rules = AlertRulesEngine()
    raised = []
    for i in range(2):
        ts = (datetime(2026, 12, 18, 13, 10, 0) + timedelta(seconds=15 * i)).isoformat()
        f = _make_frame(i, "Delivery person walking past main gate.", zone="main_gate", ts=ts)
        p = fallback_perceive(f)
        mem.update(f, p)
        raised.extend(rules.evaluate(f, p, mem))

    assert not any(a.rule_id == "loitering_gate_perimeter" for a in raised)


def test_low_battery_and_geofence_and_altitude_and_gap_alerts():
    mem = AgentMemory()
    rules = AlertRulesEngine()

    # Low battery
    f1 = _make_frame(1, "Routine sweep.", zone="parking_lot", battery_pct=15.0)
    p1 = fallback_perceive(f1)
    mem.update(f1, p1)
    alerts1 = rules.evaluate(f1, p1, mem)
    assert any(a.rule_id == "low_battery" for a in alerts1)

    # Geofence breach + high altitude
    f2 = _make_frame(
        2,
        "Drone off-route.",
        zone="perimeter_fence",
        altitude_m=68.0,
        lat=37.4250,
        lon=-122.0880,
    )
    p2 = fallback_perceive(f2)
    mem.update(f2, p2)
    alerts2 = rules.evaluate(f2, p2, mem)
    rule_ids2 = {a.rule_id for a in alerts2}
    assert "geofence_breach" in rule_ids2
    assert "altitude_out_of_band" in rule_ids2

    # Telemetry gap (>120s)
    f3_ts = (datetime(2026, 12, 19, 0, 5, 30)).isoformat()
    f3 = _make_frame(3, "Link restored.", zone="garage", ts=f3_ts)
    p3 = fallback_perceive(f3)
    mem.update(f3, p3)
    alerts3 = rules.evaluate(f3, p3, mem)
    assert any(a.rule_id == "telemetry_gap" for a in alerts3)


def test_vehicle_seen_more_than_twice_raises_warning():
    mem = AgentMemory(reentry_gap_frames=2)
    rules = AlertRulesEngine()
    raised = []
    # 3 distinct entries separated by empty frames
    frames = [
        _make_frame(1, "Blue Ford F150 entering main gate.", ts="2026-12-18T09:00:00"),
        _make_frame(2, "Quiet scan.", ts="2026-12-18T09:00:15"),
        _make_frame(3, "Quiet scan.", ts="2026-12-18T09:00:30"),
        _make_frame(4, "Blue Ford F150 entering main gate.", ts="2026-12-18T11:00:00"),
        _make_frame(5, "Quiet scan.", ts="2026-12-18T11:00:15"),
        _make_frame(6, "Quiet scan.", ts="2026-12-18T11:00:30"),
        _make_frame(7, "Blue Ford F150 entering main gate.", ts="2026-12-18T14:00:00"),
    ]
    for f in frames:
        p = fallback_perceive(f)
        mem.update(f, p)
        raised.extend(rules.evaluate(f, p, mem))

    assert any(a.rule_id == "vehicle_repeat_sighting" for a in raised)


def test_scenarios_end_to_end_rules_behavior(tmp_path: Path):
    idx = FrameIndex(str(tmp_path / "test.db"))
    pipe = SecurityPipeline(idx)

    # Normal day should have 0 warning/critical alerts
    nd = pipe.process_scenario_sync("normal_day")
    assert nd["alert_count"] == 0

    # Midnight intruder should raise critical loitering at main gate + unknown vehicle night
    mi = pipe.process_scenario_sync("midnight_intruder")
    assert mi["alert_count"] >= 2
    mi_alerts = idx.get_alerts("midnight_intruder")
    assert any(a.rule_id == "loitering_gate_perimeter" and a.severity == "critical" for a in mi_alerts)
    assert any(a.rule_id == "unknown_vehicle_night" for a in mi_alerts)

    # Emergency should raise fire/smoke critical + geofence + battery + telemetry gap
    em = pipe.process_scenario_sync("emergency")
    assert em["alert_count"] >= 4
    em_rules = {a.rule_id for a in idx.get_alerts("emergency")}
    assert {"hazard_keyword", "geofence_breach", "low_battery", "telemetry_gap"}.issubset(em_rules)
    idx.close()
