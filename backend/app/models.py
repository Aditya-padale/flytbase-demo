"""Pydantic data contracts for telemetry, frames, perception, memory, alerts, and Q&A."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class Telemetry(BaseModel):
    """Drone telemetry snapshot attached to each frame."""

    lat: float
    lon: float
    altitude_m: float
    zone: str
    battery_pct: float = Field(ge=0.0, le=100.0)
    speed: float = Field(ge=0.0)


class SimulationFrame(BaseModel):
    """Input frame produced by a scenario file or uploaded video sampler."""

    frame_id: str
    timestamp: str
    telemetry: Telemetry
    description: Optional[str] = None
    image_path: Optional[str] = None
    precomputed_perception: Optional["PerceptionResult"] = None


class ScenarioMetadata(BaseModel):
    """Metadata describing a simulation scenario."""

    scenario_id: str
    title: str
    description: str
    frame_count: int
    start_time: str
    end_time: str


class ScenarioFile(BaseModel):
    """Full scenario JSON payload."""

    scenario_id: str
    title: str
    description: str
    frames: list[SimulationFrame]


class DetectedObject(BaseModel):
    """Structured object detected inside a frame."""

    type: str
    color: Optional[str] = None
    make_model: Optional[str] = None
    count: int = Field(default=1, ge=1)
    recognized: Optional[bool] = None

    @field_validator("type")
    @classmethod
    def normalize_type(cls, value: str) -> str:
        return value.strip().lower()


class DetectedPerson(BaseModel):
    """Structured people group and activity classification."""

    count: int = Field(default=1, ge=1)
    activity: Literal["walking", "loitering", "running", "standing", "working"] = "walking"


class PerceptionResult(BaseModel):
    """Validated structured perception output for a single frame."""

    objects: list[DetectedObject] = Field(default_factory=list)
    people: list[DetectedPerson] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    zone: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    reasoning: str = ""
    mode: Literal["llm", "fallback"] = "fallback"


class EntityTrack(BaseModel):
    """Persistent entity track across frames (vehicles or recurring objects)."""

    entity_id: str
    label: str
    entity_type: str
    color: Optional[str] = None
    make_model: Optional[str] = None
    recognized: bool = True
    entry_count: int = 1
    first_seen: str
    last_seen: str
    zones_visited: list[str] = Field(default_factory=list)
    last_zone: Optional[str] = None
    frame_ids: list[str] = Field(default_factory=list)
    currently_present: bool = True
    last_frame_idx: int = 0


class ZoneDwellState(BaseModel):
    """Tracks continuous person presence and dwell duration in a zone."""

    zone: str
    consecutive_frames: int = 0
    first_seen_ts: Optional[str] = None
    last_seen_ts: Optional[str] = None
    dwell_seconds: float = 0.0
    frame_ids: list[str] = Field(default_factory=list)
    is_loitering: bool = False


class Alert(BaseModel):
    """Security or telemetry alert raised by the rules engine."""

    alert_id: str
    timestamp: str
    severity: Literal["info", "warning", "critical"]
    rule_id: str
    title: str
    message: str
    zone: str
    evidence_frame_ids: list[str] = Field(default_factory=list)
    recommended_action: str
    reasoning: str = ""


class EventLogEntry(BaseModel):
    """Plain-English event log line shown in the dashboard and /logs."""

    log_id: str
    frame_id: str
    timestamp: str
    zone: str
    message: str
    category: Literal["object", "person", "telemetry", "alert", "patrol"] = "patrol"
    severity: Literal["info", "warning", "critical"] = "info"


class ProcessedFrame(BaseModel):
    """Complete pipeline output for a single ingested frame."""

    frame_id: str
    scenario_id: str
    timestamp: str
    telemetry: Telemetry
    description: str
    image_path: Optional[str] = None
    perception: PerceptionResult
    new_alerts: list[Alert] = Field(default_factory=list)
    new_logs: list[EventLogEntry] = Field(default_factory=list)
    entity_tracks: list[EntityTrack] = Field(default_factory=list)
    dwell_states: dict[str, ZoneDwellState] = Field(default_factory=dict)
    rolling_summary: str = ""
    agent_reasoning: str = ""


class AskRequest(BaseModel):
    """Follow-up question request payload."""

    question: str = Field(min_length=1, max_length=1000)
    scenario_id: Optional[str] = None


class AskResponse(BaseModel):
    """Grounded Q&A response citing indexed frames."""

    question: str
    answer: str
    cited_frame_ids: list[str] = Field(default_factory=list)
    matched_frames: list[dict] = Field(default_factory=list)
    mode: Literal["llm", "fallback"] = "fallback"
    reasoning: str = ""
