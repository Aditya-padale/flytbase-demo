"""Tests for structured perception, LLM JSON retry, and regex/keyword fallback."""

from backend.app.models import SimulationFrame, Telemetry
from backend.app.perception import fallback_perceive, perceive_frame


def _make_frame(frame_id: str, desc: str, zone: str = "main_gate", ts: str = "2026-12-18T12:00:00") -> SimulationFrame:
    return SimulationFrame(
        frame_id=frame_id,
        timestamp=ts,
        telemetry=Telemetry(
            lat=37.4212,
            lon=-122.0840,
            altitude_m=24.0,
            zone=zone,
            battery_pct=85.0,
            speed=4.0,
        ),
        description=desc,
    )


def test_fallback_detects_blue_ford_f150():
    frame = _make_frame("f1", "Blue Ford F150 spotted at garage unloading maintenance tools.", zone="garage")
    res = fallback_perceive(frame)
    assert res.mode == "fallback"
    assert res.zone == "garage"
    assert len(res.objects) == 1
    obj = res.objects[0]
    assert obj.type == "truck"
    assert obj.color == "blue"
    assert obj.make_model == "Ford F150"
    assert obj.recognized is True


def test_fallback_detects_unknown_vehicle_and_hazards():
    frame = _make_frame(
        "f2",
        "Unknown white cargo van near garage; thick smoke and bright flames visible; person running.",
        zone="garage",
    )
    res = fallback_perceive(frame)
    types = {o.type for o in res.objects}
    assert "van" in types
    assert "fire" in types
    assert "smoke" in types
    van = next(o for o in res.objects if o.type == "van")
    assert van.recognized is False
    assert res.people[0].activity == "running"
    assert "fire_detected" in res.events
    assert "smoke_detected" in res.events


def test_llm_malformed_json_retries_and_succeeds():
    frame = _make_frame("f3", "Blue Ford F150 entering main gate.")
    calls = {"n": 0}

    def fake_llm(_prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "{not valid json!!!"
        return (
            '{"objects": [{"type": "truck", "color": "blue", "make_model": "Ford F150", "count": 1}],'
            ' "people": [], "events": ["vehicle_entering"], "zone": "main_gate", "confidence": 0.95,'
            ' "reasoning": "Blue Ford F150 observed."}'
        )

    res = perceive_frame(frame, max_retries=2, raw_llm_fn=fake_llm)
    assert calls["n"] == 2
    assert res.mode == "llm"
    assert res.objects[0].make_model == "Ford F150"


def test_llm_always_malformed_falls_back_gracefully():
    frame = _make_frame("f4", "Blue Ford F150 entering main gate.")

    def broken_llm(_prompt: str) -> str:
        return "totally broken output without json"

    res = perceive_frame(frame, max_retries=2, raw_llm_fn=broken_llm)
    assert res.mode == "fallback"
    assert res.objects[0].make_model == "Ford F150"
    assert "LLM parse failed after retries" in res.reasoning
