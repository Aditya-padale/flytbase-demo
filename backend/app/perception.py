"""Frame perception module: LLM structured JSON extraction with retry + regex/keyword fallback."""

from __future__ import annotations

import json
import re
from typing import Callable, Optional

from pydantic import ValidationError

from .config import normalize_zone
from .llm import GeminiClient
from .models import DetectedObject, DetectedPerson, PerceptionResult, SimulationFrame

VEHICLE_COLORS = (
    "blue",
    "silver",
    "white",
    "black",
    "dark",
    "red",
    "gray",
    "grey",
    "green",
    "yellow",
)

KNOWN_MODELS = [
    (re.compile(r"\bford\s*f[-\s]?150\b", re.IGNORECASE), "Ford F150", "truck"),
    (re.compile(r"\btoyota\s+camry\b", re.IGNORECASE), "Toyota Camry", "sedan"),
    (re.compile(r"\bhonda\s+civic\b", re.IGNORECASE), "Honda Civic", "sedan"),
    (re.compile(r"\bchevy\s+silverado\b", re.IGNORECASE), "Chevy Silverado", "truck"),
]

GENERIC_VEHICLES = [
    (re.compile(r"\bpickup\s+truck\b|\btruck\b", re.IGNORECASE), "truck"),
    (re.compile(r"\bcargo\s+van\b|\bvan\b", re.IGNORECASE), "van"),
    (re.compile(r"\bsedan\b", re.IGNORECASE), "sedan"),
    (re.compile(r"\bsuv\b", re.IGNORECASE), "suv"),
    (re.compile(r"\bmotorcycle\b", re.IGNORECASE), "motorcycle"),
    (re.compile(r"\bbus\b", re.IGNORECASE), "bus"),
    (re.compile(r"\bvehicle\b|\bcar\b", re.IGNORECASE), "car"),
    (re.compile(r"\bbicycle\b|\bbike\b", re.IGNORECASE), "bicycle"),
]

HAZARD_PATTERNS = [
    (re.compile(r"\bfire\b|\bflames?\b", re.IGNORECASE), "fire_detected"),
    (re.compile(r"\bsmoke\b", re.IGNORECASE), "smoke_detected"),
    (re.compile(r"\bweapon\b|\bgun\b|\bknife\b|\brifle\b", re.IGNORECASE), "weapon_like_object"),
    (re.compile(r"\boff-route\b|\bgeofence\b", re.IGNORECASE), "drone_off_route"),
    (re.compile(r"\bthermal\s+hotspot\b", re.IGNORECASE), "thermal_hotspot"),
]

PERSON_PATTERN = re.compile(
    r"\b(person|people|intruder|courier|driver|technician|worker|guard|suspect|individual)\b",
    re.IGNORECASE,
)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_llm_perception_json(raw: str, fallback_zone: str) -> PerceptionResult:
    """Parse and validate LLM JSON string into PerceptionResult, normalizing fields."""
    cleaned = _strip_json_fences(raw)
    data = json.loads(cleaned)
    if "zone" not in data or not data["zone"]:
        data["zone"] = fallback_zone
    data["zone"] = normalize_zone(str(data["zone"]))
    data["mode"] = "llm"
    return PerceptionResult.model_validate(data)


def fallback_perceive(frame: SimulationFrame) -> PerceptionResult:
    """Deterministic regex/keyword perception parser when no API key is set or LLM fails."""
    desc = frame.description or ""
    lower = desc.lower()
    zone = normalize_zone(frame.telemetry.zone)

    objects: list[DetectedObject] = []
    people: list[DetectedPerson] = []
    events: list[str] = []

    # 1. Detect vehicles (known make/model first, then generic vehicle types)
    color_found: Optional[str] = None
    for c in VEHICLE_COLORS:
        if re.search(rf"\b{c}\b", lower):
            color_found = "gray" if c == "grey" else c
            break

    is_unknown = bool(re.search(r"\b(unknown|unrecognised|unrecognized|obscured)\b", lower))
    matched_vehicle = False

    for pattern, model_name, vtype in KNOWN_MODELS:
        if pattern.search(desc):
            objects.append(
                DetectedObject(
                    type=vtype,
                    color=color_found,
                    make_model=model_name,
                    count=1,
                    recognized=not is_unknown,
                )
            )
            matched_vehicle = True
            break

    if not matched_vehicle:
        for pattern, vtype in GENERIC_VEHICLES:
            if pattern.search(desc):
                objects.append(
                    DetectedObject(
                        type=vtype,
                        color=color_found,
                        make_model=None,
                        count=1,
                        recognized=False if is_unknown else True,
                    )
                )
                matched_vehicle = True

    # 2. Detect people and activity
    if PERSON_PATTERN.search(desc):
        activity = "walking"
        if re.search(r"\b(loiter(?:ing)?|pacing|peering)\b", lower):
            activity = "loitering"
        elif re.search(r"\b(running|fleeing|sprinting)\b", lower):
            activity = "running"
        elif re.search(r"\b(standing|motionless|stationary)\b", lower):
            activity = "standing"
        elif re.search(r"\b(unloading|working|inspecting)\b", lower):
            activity = "working"

        # Determine approximate count if plural words appear
        count = 2 if re.search(r"\b(people|two)\b", lower) else 1
        people.append(DetectedPerson(count=count, activity=activity))

    # 3. Extract events and hazards
    for pattern, event_name in HAZARD_PATTERNS:
        if pattern.search(desc):
            events.append(event_name)
            if event_name in ("fire_detected", "smoke_detected", "weapon_like_object"):
                label = event_name.replace("_detected", "").replace("_", " ")
                objects.append(DetectedObject(type=label, count=1))

    if re.search(r"\benter(?:ing|ed)?\b", lower):
        events.append("vehicle_entering" if matched_vehicle else "entry")
    if re.search(r"\bexit(?:ing|ed)?\b|\breversing\s+out\b", lower):
        events.append("vehicle_exiting" if matched_vehicle else "exit")
    if re.search(r"\bloiter(?:ing)?\b", lower):
        events.append("person_loitering")
    if re.search(r"\bparked\b|\bstopped\b", lower) and matched_vehicle:
        events.append("vehicle_parked")
    if not events:
        events.append("routine_scan")

    obj_summary = ", ".join(
        " ".join(p for p in [o.color, o.make_model or o.type] if p) for o in objects
    ) or "no objects"
    ppl_summary = (
        ", ".join(f"{p.count} person ({p.activity})" for p in people)
        if people
        else "no people"
    )
    reasoning = (
        f"Fallback perception on {frame.frame_id} ({zone}): detected {obj_summary}; "
        f"{ppl_summary}; events={events}."
    )

    return PerceptionResult(
        objects=objects,
        people=people,
        events=events,
        zone=zone,
        confidence=0.86,
        reasoning=reasoning,
        mode="fallback",
    )


def perceive_frame(
    frame: SimulationFrame,
    llm_client: Optional[GeminiClient] = None,
    max_retries: int = 2,
    raw_llm_fn: Optional[Callable[[str], str]] = None,
) -> PerceptionResult:
    """Extract structured PerceptionResult from a frame using Gemini 2.5 Flash or fallback.

    Supports `raw_llm_fn` injection for deterministic unit testing of LLM JSON validation & retries.
    """
    zone = normalize_zone(frame.telemetry.zone)
    if frame.precomputed_perception is not None and (
        (frame.description or "").startswith("YOLOv8n") or llm_client is None or not llm_client.is_available
    ):
        return frame.precomputed_perception

    can_call_llm = raw_llm_fn is not None or (llm_client is not None and llm_client.is_available)

    if not can_call_llm:
        return frame.precomputed_perception or fallback_perceive(frame)

    base_prompt = (
        "Extract structured security observations from this drone frame.\n"
        f"Frame ID: {frame.frame_id}\n"
        f"Timestamp: {frame.timestamp}\n"
        f"Telemetry Zone: {zone}\n"
        f"Description: {frame.description or 'No description'}\n\n"
        "Return ONLY valid JSON matching this schema:\n"
        "{\n"
        '  "objects": [{"type": "truck|sedan|van|suv|car|bicycle|fire|smoke|...", "color": "blue|...", "make_model": "Ford F150|null", "count": 1, "recognized": true}],\n'
        '  "people": [{"count": 1, "activity": "walking|loitering|running|standing|working"}],\n'
        '  "events": ["short_snake_case_event"],\n'
        f'  "zone": "{zone}",\n'
        '  "confidence": 0.92,\n'
        '  "reasoning": "1-sentence explanation of visual cues"\n'
        "}"
    )

    prompt = base_prompt
    last_error = ""
    for attempt in range(max_retries + 1):
        raw = (
            raw_llm_fn(prompt)
            if raw_llm_fn is not None
            else llm_client.generate_json(
                prompt,
                system_instruction="You are a precise drone perception parser. Output strict JSON only.",
            )
        )
        if not raw:
            break
        try:
            return parse_llm_perception_json(raw, fallback_zone=zone)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
            prompt = (
                f"{base_prompt}\n\n"
                f"Your previous JSON output was invalid ({last_error}). "
                "Fix the JSON syntax/schema and return ONLY valid JSON."
            )

    # Graceful fallback after retries exhausted
    result = fallback_perceive(frame)
    if last_error:
        result.reasoning = f"LLM parse failed after retries ({last_error[:80]}); {result.reasoning}"
    return result
