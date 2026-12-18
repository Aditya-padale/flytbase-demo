"""Simulation layer: loads JSON patrol scenarios and samples real videos via OpenCV."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import AsyncGenerator, Optional

from .config import GEOFENCE_BOUNDS, PROPERTY_ZONES, normalize_zone, settings
from .models import ScenarioFile, ScenarioMetadata, SimulationFrame, Telemetry


def list_scenarios(scenarios_dir: Optional[str] = None) -> list[ScenarioMetadata]:
    """Return metadata for all scenario JSON files in the scenarios directory."""
    directory = Path(scenarios_dir or settings.scenarios_dir)
    if not directory.exists():
        return []

    items: list[ScenarioMetadata] = []
    for path in sorted(directory.glob("*.json")):
        scenario = load_scenario(path.stem, str(directory))
        if scenario.frames:
            start_time = scenario.frames[0].timestamp
            end_time = scenario.frames[-1].timestamp
        else:
            start_time = ""
            end_time = ""
        items.append(
            ScenarioMetadata(
                scenario_id=scenario.scenario_id,
                title=scenario.title,
                description=scenario.description,
                frame_count=len(scenario.frames),
                start_time=start_time,
                end_time=end_time,
            )
        )
    return items


def load_scenario(scenario_id: str, scenarios_dir: Optional[str] = None) -> ScenarioFile:
    """Load and validate a scenario JSON file by scenario_id."""
    directory = Path(scenarios_dir or settings.scenarios_dir)
    path = directory / f"{scenario_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Scenario '{scenario_id}' not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return ScenarioFile.model_validate(data)


async def stream_scenario_frames(
    scenario_id: str,
    delay_seconds: float = 0.0,
) -> AsyncGenerator[SimulationFrame, None]:
    """Yield scenario frames sequentially, optionally sleeping between frames for live SSE."""
    import asyncio

    scenario = load_scenario(scenario_id)
    for frame in scenario.frames:
        yield frame
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)


def sample_video_frames(
    video_path: str,
    scenario_id: str = "uploaded_video",
    max_frames: int = 30,
    fps_sample: float = 1.0,
    llm_describer=None,
    use_yolo: bool = True,
) -> ScenarioFile:
    """Sample an uploaded video at ~1 fps using OpenCV and build SimulationFrame objects.

    Runs local YOLOv8n ONNX detection on each frame (drawing bounding boxes and extracting
    structured objects/people). If `llm_describer` is provided and succeeds, enriches the
    description with Gemini Vision; if Gemini is unavailable or returns 503, YOLO handles
    detection completely offline.
    """
    import cv2
    from .yolo_detector import YoloDetector

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    yolo = YoloDetector() if use_yolo else None
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frame_interval = max(1, int(round(native_fps / max(0.2, fps_sample))))

    zone_cycle = list(PROPERTY_ZONES.keys())
    base_time = datetime(2026, 12, 18, 14, 0, 0)
    sampled: list[SimulationFrame] = []

    frame_dir = Path(settings.scenarios_dir).parent / "uploaded_frames" / scenario_id
    frame_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    saved_idx = 0
    vision_active = llm_describer is not None
    try:
        while saved_idx < max_frames:
            ret, img = cap.read()
            if not ret:
                break
            if idx % frame_interval == 0:
                zone_key = zone_cycle[saved_idx % len(zone_cycle)]
                zone_meta = PROPERTY_ZONES[zone_key]
                ts = (base_time + timedelta(seconds=saved_idx)).isoformat()
                frame_id = f"{scenario_id}_f{saved_idx + 1:03d}"

                yolo_perception = None
                img_to_save = img
                description = (
                    f"Aerial drone camera feed over {zone_meta['label']} at frame {saved_idx + 1}."
                )

                if yolo is not None and yolo.is_available:
                    yolo_perception, yolo_desc, img_to_save = yolo.detect_frame(
                        img, zone=zone_key, annotate=True
                    )
                    description = yolo_desc

                ok, buf = cv2.imencode(".jpg", img_to_save)
                img_path = frame_dir / f"{frame_id}.jpg"
                if ok:
                    img_bytes = buf.tobytes()
                    img_path.write_bytes(img_bytes)
                    if vision_active:
                        b64 = base64.b64encode(img_bytes).decode("ascii")
                        vision_desc = llm_describer(b64, zone_meta["label"], ts)
                        if vision_desc:
                            description = vision_desc
                        else:
                            # Circuit-break Gemini Vision for remaining frames if API returned 503/error
                            vision_active = False

                telemetry = Telemetry(
                    lat=round(zone_meta["lat"], 6),
                    lon=round(zone_meta["lon"], 6),
                    altitude_m=24.0,
                    zone=normalize_zone(zone_key),
                    battery_pct=round(max(15.0, 92.0 - saved_idx * 0.8), 1),
                    speed=4.2,
                )
                sampled.append(
                    SimulationFrame(
                        frame_id=frame_id,
                        timestamp=ts,
                        telemetry=telemetry,
                        description=description,
                        image_path=f"/api/uploaded_frames/{scenario_id}/{frame_id}.jpg",
                        precomputed_perception=yolo_perception,
                    )
                )
                saved_idx += 1
            idx += 1
    finally:
        cap.release()

    if not sampled:
        raise ValueError("Uploaded video contained zero readable frames.")

    return ScenarioFile(
        scenario_id=scenario_id,
        title="Uploaded Drone Footage",
        description=f"1 fps sampled stream ({len(sampled)} frames) from uploaded video.",
        frames=sampled,
    )


def build_default_scenarios(output_dir: Optional[str] = None) -> list[Path]:
    """Generate the 3 canonical simulation scenario JSON files (72 frames each)."""
    target_dir = Path(output_dir or settings.scenarios_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        _build_normal_day(),
        _build_midnight_intruder(),
        _build_emergency(),
    ]
    written: list[Path] = []
    for scenario in scenarios:
        out_path = target_dir / f"{scenario.scenario_id}.json"
        out_path.write_text(scenario.model_dump_json(indent=2), encoding="utf-8")
        written.append(out_path)
    return written


def _make_telemetry(
    zone_key: str,
    battery_pct: float,
    altitude_m: float = 24.0,
    speed: float = 4.5,
    lat_offset: float = 0.0,
    lon_offset: float = 0.0,
) -> Telemetry:
    meta = PROPERTY_ZONES[zone_key]
    return Telemetry(
        lat=round(meta["lat"] + lat_offset, 6),
        lon=round(meta["lon"] + lon_offset, 6),
        altitude_m=round(altitude_m, 1),
        zone=zone_key,
        battery_pct=round(max(1.0, min(100.0, battery_pct)), 1),
        speed=round(speed, 1),
    )


def _build_normal_day() -> ScenarioFile:
    """72 frames: daytime routine patrol with blue Ford F150 entering twice (2nd sighting at 12:00)."""
    base_ts = datetime(2026, 12, 18, 11, 45, 0)
    patrol_loop = ["main_gate", "parking_lot", "garage", "main_building", "perimeter_fence"]
    frames: list[SimulationFrame] = []

    for i in range(72):
        ts = (base_ts + timedelta(seconds=15 * i)).isoformat()
        battery = 96.0 - i * 0.45
        altitude = 24.0 + (i % 4) * 1.5
        speed = 4.5
        zone = patrol_loop[(i // 3) % len(patrol_loop)]
        desc = f"Clear daytime sweep over {PROPERTY_ZONES[zone]['label']}; perimeter quiet and normal."

        # Brief daytime delivery courier walking (2 frames only -> no loitering)
        if i == 4:
            zone = "main_building"
            desc = "Daytime courier person walking toward main building entrance with a parcel."
        elif i == 5:
            zone = "main_building"
            desc = "Delivery person walking back toward main gate after drop-off."

        # Entry 1: Blue Ford F150 enters main gate -> parking lot -> garage -> exits
        elif i == 10:
            zone = "main_gate"
            desc = "Blue Ford F150 pickup truck entering through the main gate during daytime shift."
        elif i == 11:
            zone = "parking_lot"
            desc = "Blue Ford F150 driving across the parking lot toward the service bay."
        elif i == 12:
            zone = "garage"
            desc = "Blue Ford F150 stopped briefly outside the garage while driver checks equipment."
        elif i == 13:
            zone = "main_gate"
            desc = "Blue Ford F150 exiting via the main gate onto the access road."

        # Midday quiet patrol + brief maintenance walk (1 frame)
        elif i == 30:
            zone = "perimeter_fence"
            desc = "Facility technician walking along the west perimeter fence for routine inspection."
        elif i == 42:
            zone = "parking_lot"
            desc = "Silver Toyota Camry parked motionless in visitor stall; no active movement."

        # Entry 2: Blue Ford F150 returns at 12:00:00 (frame 60)
        elif i == 58:
            zone = "main_gate"
            desc = "Blue Ford F150 entering through the main gate for midday supply run."
        elif i == 59:
            zone = "parking_lot"
            desc = "Blue Ford F150 crossing the parking lot toward the garage apron."
        elif i == 60:  # Exact 12:00:00 timestamp!
            zone = "garage"
            desc = "Blue Ford F150 spotted at garage unloading maintenance tools; driver walking beside truck."
        elif i == 61:
            zone = "garage"
            desc = "Blue Ford F150 parked in garage bay; routine daytime activity."

        frames.append(
            SimulationFrame(
                frame_id=f"nd_{i + 1:03d}",
                timestamp=ts,
                telemetry=_make_telemetry(zone, battery, altitude, speed),
                description=desc,
            )
        )

    return ScenarioFile(
        scenario_id="normal_day",
        title="Normal Day Patrol",
        description="Routine daytime property sweep with a recognized blue Ford F150 entering twice.",
        frames=frames,
    )


def _build_midnight_intruder() -> ScenarioFile:
    """72 frames: late-night patrol with loitering at main gate (00:01) + unrecognised vehicle."""
    base_ts = datetime(2026, 12, 18, 23, 55, 0)
    patrol_loop = ["main_building", "garage", "perimeter_fence", "parking_lot", "main_gate"]
    frames: list[SimulationFrame] = []

    for i in range(72):
        ts = (base_ts + timedelta(seconds=15 * i)).isoformat()
        battery = 91.0 - i * 0.5
        altitude = 22.0 + (i % 3) * 1.2
        speed = 4.2
        zone = patrol_loop[(i // 3) % len(patrol_loop)]
        desc = f"Night thermal-optical patrol over {PROPERTY_ZONES[zone]['label']}; area appears clear."

        # At 00:01:00 (i == 24) through 00:04:15 (i == 37), person loiters at main gate
        if 24 <= i <= 37:
            zone = "main_gate"
            speed = 1.5
            if i == 24:
                desc = "Person detected standing near the locked main gate keypad at 00:01."
            elif i < 29:
                desc = "Unidentified person pacing and loitering outside the main gate under floodlights."
            else:
                desc = "Same person still loitering at main gate, peering over the barrier."

        # Unknown dark sedan at night (frames 40-45)
        elif 40 <= i <= 45:
            zone = "main_gate" if i < 43 else "parking_lot"
            desc = (
                f"Unknown dark sedan with headlights off slowing near {PROPERTY_ZONES[zone]['label']} after midnight."
            )

        # Intruder briefly moves near perimeter fence after hours (frames 48-52)
        elif 48 <= i <= 52:
            zone = "perimeter_fence"
            desc = "Person walking along the darkened north perimeter fence inside restricted boundary."

        elif i == 55:
            zone = "main_gate"
            desc = "Unknown dark sedan reversing out of the main gate onto public road."

        frames.append(
            SimulationFrame(
                frame_id=f"mi_{i + 1:03d}",
                timestamp=ts,
                telemetry=_make_telemetry(zone, battery, altitude, speed),
                description=desc,
            )
        )

    return ScenarioFile(
        scenario_id="midnight_intruder",
        title="Midnight Intruder",
        description="Person loitering at main gate starting at 00:01 followed by an unknown dark sedan.",
        frames=frames,
    )


def _build_emergency() -> ScenarioFile:
    """72 frames: after-hours unknown vehicle, fire/smoke near garage, geofence/altitude spike, telemetry gap, low battery."""
    base_ts = datetime(2026, 12, 19, 2, 10, 0)
    patrol_loop = ["main_gate", "parking_lot", "main_building", "perimeter_fence", "garage"]
    frames: list[SimulationFrame] = []
    extra_gap_seconds = 0

    for i in range(72):
        # Introduce a 165-second telemetry gap at frame 49
        if i == 49:
            extra_gap_seconds += 165
        ts = (base_ts + timedelta(seconds=15 * i + extra_gap_seconds)).isoformat()

        battery = 34.0 - i * 0.33  # Drops below 20% around frame 43, down to ~10.6%
        altitude = 25.0 + (i % 3) * 1.5
        speed = 5.0
        lat_off = 0.0
        lon_off = 0.0
        zone = patrol_loop[(i // 3) % len(patrol_loop)]
        desc = f"Late-night sweep over {PROPERTY_ZONES[zone]['label']}; low-light sensors active."

        # Unknown white van after hours near garage (frames 14-22)
        if 14 <= i <= 22:
            zone = "main_gate" if i < 17 else "garage"
            desc = (
                f"Unknown white cargo van with obscured plates spotted at {PROPERTY_ZONES[zone]['label']} after hours."
            )

        # Fire & smoke emergency near garage (frames 25-40)
        elif 25 <= i <= 40:
            zone = "garage"
            if i < 30:
                desc = "Thick gray smoke billowing from behind the garage service bay; unknown white van nearby."
            elif i < 36:
                desc = "Active fire and bright flames visible near garage fuel storage; person running toward parking lot."
            else:
                desc = "Heavy smoke and fire near garage intensifying; thermal hotspot detected."

        # Thermal updraft causes altitude anomaly + geofence breach (frames 43-47)
        elif 43 <= i <= 47:
            zone = "perimeter_fence"
            altitude = 68.5
            speed = 11.2
            lat_off = GEOFENCE_BOUNDS["lat_max"] - PROPERTY_ZONES["perimeter_fence"]["lat"] + 0.0007
            lon_off = GEOFENCE_BOUNDS["lon_min"] - PROPERTY_ZONES["perimeter_fence"]["lon"] - 0.0007
            desc = "Drone buffeted off-route outside northwest geofence while monitoring garage smoke plume."

        elif i == 49:
            zone = "garage"
            desc = "Telemetry link re-established over garage after brief radio interference; smoke still visible."

        elif i >= 55:
            zone = "main_building" if i % 2 == 0 else "garage"
            desc = (
                f"Drone holding over {PROPERTY_ZONES[zone]['label']} with low battery warning while monitoring emergency perimeter."
            )

        frames.append(
            SimulationFrame(
                frame_id=f"em_{i + 1:03d}",
                timestamp=ts,
                telemetry=_make_telemetry(zone, battery, altitude, speed, lat_off, lon_off),
                description=desc,
            )
        )

    return ScenarioFile(
        scenario_id="emergency",
        title="Emergency Response",
        description="After-hours unknown van, fire/smoke near garage, geofence/altitude excursion, telemetry gap, and low battery.",
        frames=frames,
    )
