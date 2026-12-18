"""Application configuration, property geometry, and environment settings."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
WRITABLE_DATA_DIR = Path("/tmp/flytbase_data") if IS_SERVERLESS else (BASE_DIR / "data")

# Canonical property zones and map coordinates for the SVG property map & telemetry
PROPERTY_ZONES = {
    "main_gate": {
        "label": "Main Gate",
        "lat": 37.4212,
        "lon": -122.0840,
        "restricted_after_hours": False,
        "high_sensitivity": True,
        "map_pos": {"x": 50, "y": 84},
    },
    "parking_lot": {
        "label": "Parking Lot",
        "lat": 37.4216,
        "lon": -122.0835,
        "restricted_after_hours": False,
        "high_sensitivity": False,
        "map_pos": {"x": 76, "y": 66},
    },
    "garage": {
        "label": "Garage",
        "lat": 37.4222,
        "lon": -122.0833,
        "restricted_after_hours": True,
        "high_sensitivity": True,
        "map_pos": {"x": 78, "y": 28},
    },
    "main_building": {
        "label": "Main Building",
        "lat": 37.4221,
        "lon": -122.0841,
        "restricted_after_hours": True,
        "high_sensitivity": True,
        "map_pos": {"x": 46, "y": 44},
    },
    "perimeter_fence": {
        "label": "Perimeter Fence",
        "lat": 37.4226,
        "lon": -122.0847,
        "restricted_after_hours": True,
        "high_sensitivity": True,
        "map_pos": {"x": 20, "y": 22},
    },
}

ZONE_ALIASES = {
    "main gate": "main_gate",
    "main_gate": "main_gate",
    "gate": "main_gate",
    "garage": "garage",
    "perimeter fence": "perimeter_fence",
    "perimeter_fence": "perimeter_fence",
    "perimeter": "perimeter_fence",
    "fence": "perimeter_fence",
    "parking lot": "parking_lot",
    "parking_lot": "parking_lot",
    "parking": "parking_lot",
    "main building": "main_building",
    "main_building": "main_building",
    "building": "main_building",
}

# Geofence bounding box and safe telemetry bands
GEOFENCE_BOUNDS = {
    "lat_min": 37.4208,
    "lat_max": 37.4230,
    "lon_min": -122.0852,
    "lon_max": -122.0828,
}

SAFE_ALTITUDE_MIN_M = 8.0
SAFE_ALTITUDE_MAX_M = 60.0
LOW_BATTERY_THRESHOLD_PCT = 20.0
CRITICAL_BATTERY_THRESHOLD_PCT = 12.0
TELEMETRY_GAP_MAX_SECONDS = 120.0

AFTER_HOURS_START_HOUR = 22  # 22:00
AFTER_HOURS_END_HOUR = 5     # 05:00


def normalize_zone(zone: str) -> str:
    """Normalize free-text or snake_case zone names to canonical keys."""
    if not zone:
        return "main_gate"
    cleaned = zone.strip().lower().replace("-", " ")
    if cleaned in ZONE_ALIASES:
        return ZONE_ALIASES[cleaned]
    underscored = cleaned.replace(" ", "_")
    if underscored in PROPERTY_ZONES:
        return underscored
    for alias, canonical in ZONE_ALIASES.items():
        if alias in cleaned:
            return canonical
    return underscored


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    db_path: str = str(WRITABLE_DATA_DIR / "security_analyst.db")
    uploaded_frames_dir: str = str(WRITABLE_DATA_DIR / "uploaded_frames")
    rules_path: str = str(BASE_DIR / "config" / "alert_rules.yaml")
    scenarios_dir: str = str(BASE_DIR / "data" / "scenarios")
    enable_embeddings: bool = True
    rolling_summary_interval: int = 10
    loitering_dwell_frames: int = 4
    reentry_gap_frames: int = 4

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_llm_enabled(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


settings = Settings()
