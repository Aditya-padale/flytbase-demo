"""Tests for FastAPI endpoints, SSE streaming, video upload, and grounded Q&A."""

from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_health_and_seeded_summary(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "api.db"), seed_demo=True)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        data = h.json()
        assert data["status"] == "ok"
        assert data["mode"] in ("llm", "fallback")
        assert data["active_scenario"] == "normal_day"
        assert data["indexed_frames"] == 72

        summary = client.get("/summary").json()
        assert "Normal Day" in summary["summary"] or "normal day" in summary["summary"].lower()


def test_sse_stream_and_query_endpoints(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "sse.db"), seed_demo=False)
    with TestClient(app) as client:
        with client.stream("POST", "/scenario/midnight_intruder/run?delay_ms=0") as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "event: run_started" in body
        assert "event: frame" in body
        assert "event: run_completed" in body

        alerts = client.get("/alerts?scenario_id=midnight_intruder").json()
        assert any(a["rule_id"] == "loitering_gate_perimeter" and a["severity"] == "critical" for a in alerts)

        frames_window = client.get("/frames?scenario_id=midnight_intruder&from=00:01&to=00:04").json()
        assert len(frames_window) > 0

        logs = client.get("/logs?scenario_id=midnight_intruder").json()
        assert len(logs) > 0


def test_qa_grounded_citations_and_not_seen(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "qa.db"), seed_demo=True)
    with TestClient(app) as client:
        # Present object: Blue Ford F150
        r_present = client.post(
            "/ask",
            json={"question": "How many times did the blue Ford F150 enter?", "scenario_id": "normal_day"},
        )
        assert r_present.status_code == 200
        ans_present = r_present.json()
        assert "2" in ans_present["answer"]
        assert len(ans_present["cited_frame_ids"]) > 0

        # Absent object: red bicycle
        r_absent = client.post(
            "/ask",
            json={"question": "Was a red bicycle seen?", "scenario_id": "normal_day"},
        )
        assert r_absent.status_code == 200
        ans_absent = r_absent.json()
        assert "not seen" in ans_absent["answer"].lower()
        assert ans_absent["cited_frame_ids"] == []


def test_video_upload_endpoint(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "vid.db"), seed_demo=False)
    video_file = tmp_path / "clip.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_file), fourcc, 10.0, (160, 120))
    for i in range(20):
        frame = np.full((120, 160, 3), (i * 10) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    with TestClient(app) as client:
        with video_file.open("rb") as fh:
            resp = client.post("/video/upload?max_frames=4", files={"file": ("clip.avi", fh, "video/x-msvideo")})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["scenario_id"] == "uploaded_video"
        assert payload["frame_count"] >= 2


def test_normal_day_plain_english_1200_log_and_spa_root(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "spa.db"), seed_demo=True)
    with TestClient(app) as client:
        logs = client.get("/logs?scenario_id=normal_day").json()
        assert any("Blue Ford F150 spotted at garage, 12:00." in l["message"] for l in logs)

        root = client.get("/")
        assert root.status_code == 200
        assert "FLYTBASE" in root.text


def test_hybrid_embedding_reranking(tmp_path: Path):
    from backend.app.index import FrameIndex
    from backend.app.models import PerceptionResult, ProcessedFrame, SimulationFrame, Telemetry

    idx = FrameIndex(str(tmp_path / "emb.db"))
    tel = Telemetry(lat=37.4212, lon=-122.0840, altitude_m=24.0, zone="garage", battery_pct=80.0, speed=3.0)
    f1 = ProcessedFrame(
        frame_id="e1",
        scenario_id="emb",
        timestamp="2026-12-18T12:00:00",
        telemetry=tel,
        description="Truck parked near garage",
        perception=PerceptionResult(zone="garage", events=["vehicle_parked"]),
    )
    f2 = ProcessedFrame(
        frame_id="e2",
        scenario_id="emb",
        timestamp="2026-12-18T12:01:00",
        telemetry=tel,
        description="Truck moving near garage",
        perception=PerceptionResult(zone="garage", events=["vehicle_entering"]),
    )
    idx.index_processed_frame(f1, embedding=[0.1, 0.9])
    idx.index_processed_frame(f2, embedding=[0.95, 0.05])

    ranked = idx.query_frames(scenario_id="emb", q="truck", query_embedding=[1.0, 0.0])
    assert ranked[0]["frame_id"] == "e2"
    idx.close()


def test_serverless_lazy_hydration_and_image_upload(tmp_path: Path):
    app = create_app(db_path=str(tmp_path / "cold.db"), seed_demo=False)
    with TestClient(app) as client:
        # Fresh cold start querying midnight_intruder lazily seeds & returns alerts
        alerts = client.get("/alerts?scenario_id=midnight_intruder").json()
        assert any(a["rule_id"] == "loitering_gate_perimeter" for a in alerts)

        # Single-frame JPG upload works without OpenCV
        img_bytes = np.zeros((64, 64, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img_bytes)
        assert ok
        resp = client.post(
            "/video/upload",
            files={"file": ("snap.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert resp.status_code == 200
        assert resp.json()["scenario_id"] == "uploaded_video"
        assert resp.json()["frame_count"] == 1

        # Verify /api/* prefix routes match root routes for Vercel Services rewrites
        api_health = client.get("/api/health")
        assert api_health.status_code == 200
        assert api_health.json()["status"] == "ok"
        api_ask = client.post(
            "/api/ask",
            json={"question": "Was a red bicycle seen?", "scenario_id": "normal_day"},
        )
        assert api_ask.status_code == 200
        assert "not seen" in api_ask.json()["answer"].lower()
