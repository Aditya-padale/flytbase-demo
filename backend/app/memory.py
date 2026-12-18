"""Agent memory & context: entity re-identification, zone dwell/loitering, and rolling summary."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from .config import PROPERTY_ZONES, normalize_zone, settings
from .llm import GeminiClient
from .models import (
    DetectedObject,
    EntityTrack,
    EventLogEntry,
    PerceptionResult,
    SimulationFrame,
    ZoneDwellState,
)

TRACKABLE_VEHICLE_TYPES = {"truck", "sedan", "van", "suv", "car", "vehicle", "bicycle"}


def _parse_ts(ts: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _short_time(ts: str) -> str:
    dt = _parse_ts(ts)
    if dt is not None:
        return dt.strftime("%H:%M")
    return ts[11:16] if len(ts) >= 16 else ts


def _entity_key_and_label(obj: DetectedObject) -> tuple[str, str]:
    """Build canonical entity ID and readable label from object attributes."""
    color = (obj.color or "").strip().lower()
    make_model = (obj.make_model or "").strip()
    vtype = obj.type.strip().lower()
    prefix = "unknown_" if obj.recognized is False else ""

    parts_id = [p for p in [prefix.rstrip("_"), color, make_model.lower().replace(" ", "_") or vtype] if p]
    entity_id = re.sub(r"[^a-z0-9_]+", "_", "_".join(parts_id)).strip("_")

    label_parts = []
    if obj.recognized is False:
        label_parts.append("Unknown")
    if color:
        label_parts.append(color.capitalize())
    if make_model:
        label_parts.append(make_model)
    else:
        label_parts.append(vtype.capitalize() if vtype != "suv" else "SUV")

    return entity_id, " ".join(label_parts)


class AgentMemory:
    """Maintains cross-frame entity tracks, per-zone person dwell times, and rolling summary."""

    def __init__(
        self,
        loitering_dwell_frames: Optional[int] = None,
        reentry_gap_frames: Optional[int] = None,
        rolling_interval: Optional[int] = None,
    ):
        self.loitering_dwell_frames = loitering_dwell_frames or settings.loitering_dwell_frames
        self.reentry_gap_frames = reentry_gap_frames or settings.reentry_gap_frames
        self.rolling_interval = rolling_interval or settings.rolling_summary_interval

        self.frame_index: int = 0
        self.prev_frame_ts: Optional[datetime] = None
        self.prev_frame_id: Optional[str] = None
        self.telemetry_gap_seconds: float = 0.0

        self.tracks: dict[str, EntityTrack] = {}
        self.exited_entities: set[str] = set()
        self.dwell_states: dict[str, ZoneDwellState] = {}
        self.recent_observations: list[str] = []
        self.rolling_summary: str = "Monitoring initialized. Awaiting incoming telemetry and frames."

    def update(
        self,
        frame: SimulationFrame,
        perception: PerceptionResult,
        llm_client: Optional[GeminiClient] = None,
    ) -> tuple[list[EventLogEntry], str]:
        """Update memory with one frame + perception, returning plain-English logs and reasoning."""
        self.frame_index += 1
        zone = normalize_zone(perception.zone or frame.telemetry.zone)
        zone_label = PROPERTY_ZONES.get(zone, {}).get("label", zone.replace("_", " "))
        current_dt = _parse_ts(frame.timestamp)
        short_ts = _short_time(frame.timestamp)

        # Compute inter-frame telemetry gap
        if self.prev_frame_ts is not None and current_dt is not None:
            self.telemetry_gap_seconds = max(0.0, (current_dt - self.prev_frame_ts).total_seconds())
        else:
            self.telemetry_gap_seconds = 0.0
        self.prev_frame_ts = current_dt
        self.prev_frame_id = frame.frame_id

        logs: list[EventLogEntry] = []
        reasoning_notes: list[str] = []

        # 1. Update entity tracks for vehicles
        seen_entity_ids: set[str] = set()
        is_exiting = "vehicle_exiting" in perception.events or "exit" in perception.events
        is_entering = "vehicle_entering" in perception.events or "entry" in perception.events

        for obj in perception.objects:
            if obj.type not in TRACKABLE_VEHICLE_TYPES:
                continue
            entity_id, label = _entity_key_and_label(obj)
            seen_entity_ids.add(entity_id)

            if entity_id not in self.tracks:
                self.tracks[entity_id] = EntityTrack(
                    entity_id=entity_id,
                    label=label,
                    entity_type=obj.type,
                    color=obj.color,
                    make_model=obj.make_model,
                    recognized=obj.recognized is not False,
                    entry_count=1,
                    first_seen=frame.timestamp,
                    last_seen=frame.timestamp,
                    zones_visited=[zone],
                    last_zone=zone,
                    frame_ids=[frame.frame_id],
                    currently_present=not is_exiting,
                    last_frame_idx=self.frame_index,
                )
                msg = f"{label} spotted at {zone_label.lower()}, {short_ts}."
                logs.append(
                    EventLogEntry(
                        log_id=f"log_{frame.frame_id}_{entity_id}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        zone=zone,
                        message=msg,
                        category="object",
                        severity="warning" if obj.recognized is False else "info",
                    )
                )
                reasoning_notes.append(f"New track {label} created (entry #1).")
            else:
                track = self.tracks[entity_id]
                gap = self.frame_index - track.last_frame_idx
                reentered = (
                    (not track.currently_present)
                    or (gap >= self.reentry_gap_frames)
                    or (entity_id in self.exited_entities and is_entering)
                )
                prev_zone = track.last_zone

                if reentered:
                    track.entry_count += 1
                    self.exited_entities.discard(entity_id)
                    msg = (
                        f"{label} re-entered at {zone_label.lower()} "
                        f"(entry #{track.entry_count} today), {short_ts}."
                    )
                    logs.append(
                        EventLogEntry(
                            log_id=f"log_{frame.frame_id}_{entity_id}_reentry",
                            frame_id=frame.frame_id,
                            timestamp=frame.timestamp,
                            zone=zone,
                            message=msg,
                            category="object",
                            severity="warning" if track.entry_count > 2 else "info",
                        )
                    )
                    reasoning_notes.append(
                        f"Re-identified {label} after {gap} frames; entry_count={track.entry_count}."
                    )
                elif prev_zone != zone:
                    msg = f"{label} spotted at {zone_label.lower()}, {short_ts}."
                    logs.append(
                        EventLogEntry(
                            log_id=f"log_{frame.frame_id}_{entity_id}_move",
                            frame_id=frame.frame_id,
                            timestamp=frame.timestamp,
                            zone=zone,
                            message=msg,
                            category="object",
                            severity="info",
                        )
                    )
                    reasoning_notes.append(f"{label} moved to {zone}.")

                track.last_seen = frame.timestamp
                track.last_frame_idx = self.frame_index
                track.last_zone = zone
                if zone not in track.zones_visited:
                    track.zones_visited.append(zone)
                track.frame_ids.append(frame.frame_id)
                track.currently_present = not is_exiting

            if is_exiting:
                self.exited_entities.add(entity_id)

        # Mark entities absent beyond re-entry threshold as no longer currently present
        for eid, track in self.tracks.items():
            if eid not in seen_entity_ids and (self.frame_index - track.last_frame_idx) >= self.reentry_gap_frames:
                track.currently_present = False

        # 2. Update per-zone person dwell time & loitering state
        if perception.people:
            state = self.dwell_states.get(zone)
            if state is None or state.consecutive_frames == 0:
                state = ZoneDwellState(
                    zone=zone,
                    consecutive_frames=1,
                    first_seen_ts=frame.timestamp,
                    last_seen_ts=frame.timestamp,
                    dwell_seconds=0.0,
                    frame_ids=[frame.frame_id],
                    is_loitering=any(p.activity == "loitering" for p in perception.people),
                )
            else:
                state.consecutive_frames += 1
                state.last_seen_ts = frame.timestamp
                state.frame_ids.append(frame.frame_id)
                first_dt = _parse_ts(state.first_seen_ts or "")
                if first_dt and current_dt:
                    state.dwell_seconds = max(0.0, (current_dt - first_dt).total_seconds())
                if (
                    state.consecutive_frames >= self.loitering_dwell_frames
                    or (state.dwell_seconds >= 45.0 and state.consecutive_frames >= 2)
                    or any(p.activity == "loitering" for p in perception.people)
                ):
                    state.is_loitering = True

            self.dwell_states[zone] = state
            activities = ", ".join(sorted({p.activity for p in perception.people}))
            if state.consecutive_frames == 1 or state.is_loitering and state.consecutive_frames == self.loitering_dwell_frames:
                ppl_msg = (
                    f"Person ({activities}) detected at {zone_label.lower()}, {short_ts}"
                    + (f" (dwell {int(state.dwell_seconds)}s / {state.consecutive_frames} frames)." if state.is_loitering else ".")
                )
                logs.append(
                    EventLogEntry(
                        log_id=f"log_{frame.frame_id}_person",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        zone=zone,
                        message=ppl_msg,
                        category="person",
                        severity="warning" if state.is_loitering else "info",
                    )
                )
            reasoning_notes.append(
                f"Dwell in {zone}: {state.consecutive_frames} frames ({state.dwell_seconds:.0f}s), loitering={state.is_loitering}."
            )
        else:
            # Clear current zone dwell if nobody is present in the frame
            if zone in self.dwell_states and self.dwell_states[zone].consecutive_frames > 0:
                self.dwell_states[zone] = ZoneDwellState(zone=zone)

        # 3. Log notable hazard events directly
        for hazard in ("fire_detected", "smoke_detected", "weapon_like_object"):
            if hazard in perception.events:
                label = hazard.replace("_detected", "").replace("_", " ").capitalize()
                logs.append(
                    EventLogEntry(
                        log_id=f"log_{frame.frame_id}_{hazard}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        zone=zone,
                        message=f"{label} reported near {zone_label.lower()}, {short_ts}.",
                        category="alert",
                        severity="critical",
                    )
                )

        if not logs and self.frame_index % 12 == 1:
            logs.append(
                EventLogEntry(
                    log_id=f"log_{frame.frame_id}_patrol",
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    zone=zone,
                    message=f"Routine patrol scan over {zone_label.lower()}, {short_ts}; clear.",
                    category="patrol",
                    severity="info",
                )
            )

        # Store short observation for rolling window
        self.recent_observations.append(f"[{frame.frame_id} @ {short_ts} {zone}] {frame.description}")
        if len(self.recent_observations) > self.rolling_interval * 2:
            self.recent_observations = self.recent_observations[-self.rolling_interval * 2 :]

        # 4. Update rolling context summary every K frames
        if self.frame_index % self.rolling_interval == 0 or self.frame_index == 1:
            self.rolling_summary = self._build_rolling_summary(llm_client)

        reasoning = " ".join(reasoning_notes) if reasoning_notes else f"Routine scan in {zone}; no tracked changes."
        return logs, reasoning

    def _build_rolling_summary(self, llm_client: Optional[GeminiClient]) -> str:
        """Update rolling context window summary via Gemini Flash or deterministic fallback."""
        track_lines = [
            f"{t.label} (entries={t.entry_count}, zones={','.join(t.zones_visited)})"
            for t in self.tracks.values()
        ]
        loitering_zones = [
            f"{z} ({st.consecutive_frames}f/{st.dwell_seconds:.0f}s)"
            for z, st in self.dwell_states.items()
            if st.is_loitering
        ]

        if llm_client is not None and llm_client.is_available and len(self.recent_observations) >= 2:
            prompt = (
                "Summarize the drone security context window in 2 concise factual sentences.\n"
                f"Frames processed: {self.frame_index}\n"
                f"Tracked vehicles: {track_lines or ['none']}\n"
                f"Active loitering zones: {loitering_zones or ['none']}\n"
                "Recent frames:\n" + "\n".join(self.recent_observations[-self.rolling_interval :])
            )
            generated = llm_client.generate_text(
                prompt,
                system_instruction="Be concise, factual, and security-focused.",
            )
            if generated:
                return generated

        parts = [f"Processed {self.frame_index} frames."]
        if track_lines:
            parts.append("Tracked vehicles: " + "; ".join(track_lines) + ".")
        if loitering_zones:
            parts.append("Loitering detected in: " + ", ".join(loitering_zones) + ".")
        if not track_lines and not loitering_zones:
            parts.append("No persistent vehicles or loitering events in current window.")
        return " ".join(parts)

    def get_tracks(self) -> list[EntityTrack]:
        return list(self.tracks.values())
