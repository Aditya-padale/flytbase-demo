"""Tests for simulation layer: scenario JSONs and OpenCV video sampling."""

from pathlib import Path
import cv2
import numpy as np

from backend.app.config import PROPERTY_ZONES
from backend.app.simulation import list_scenarios, load_scenario, sample_video_frames


def test_default_scenarios_exist_and_valid():
    scenarios = list_scenarios()
    ids = {s.scenario_id for s in scenarios}
    assert {"normal_day", "midnight_intruder", "emergency"}.issubset(ids)

    for sid in ("normal_day", "midnight_intruder", "emergency"):
        sc = load_scenario(sid)
        assert 60 <= len(sc.frames) <= 120
        zones_seen = {f.telemetry.zone for f in sc.frames}
        assert set(PROPERTY_ZONES.keys()).issubset(zones_seen)


def test_normal_day_contains_two_f150_entries_and_1200_garage():
    sc = load_scenario("normal_day")
    f150_frames = [f for f in sc.frames if "ford f150" in (f.description or "").lower()]
    assert len(f150_frames) >= 6
    garage_1200 = [
        f for f in f150_frames if "12:00:00" in f.timestamp and f.telemetry.zone == "garage"
    ]
    assert len(garage_1200) == 1


def test_video_sampling_with_opencv(tmp_path: Path):
    video_file = tmp_path / "sample.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_file), fourcc, 10.0, (160, 120))
    for idx in range(25):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :] = (idx * 8 % 255, 80, 180)
        writer.write(frame)
    writer.release()

    sc = sample_video_frames(str(video_file), scenario_id="test_vid", max_frames=5, fps_sample=1.0)
    assert len(sc.frames) >= 2
    assert sc.frames[0].image_path is not None
    assert sc.frames[0].precomputed_perception is not None
    assert "YOLOv8n" in (sc.frames[0].description or "")


def test_yolo_detector_loads_onnx():
    from backend.app.yolo_detector import YoloDetector

    det = YoloDetector()
    assert det.is_available
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    perception, desc, annotated = det.detect_frame(blank, zone="main_gate")
    assert perception.zone == "main_gate"
    assert "YOLOv8n" in desc
    assert annotated.shape == blank.shape
