"""Declarative YAML alert rules engine with deduplication, cooldown, and LLM actions."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

from .config import (
    AFTER_HOURS_END_HOUR,
    AFTER_HOURS_START_HOUR,
    GEOFENCE_BOUNDS,
    PROPERTY_ZONES,
    normalize_zone,
    settings,
)
from .llm import GeminiClient
from .memory import AgentMemory
from .models import Alert, PerceptionResult, SimulationFrame


def is_after_hours(ts: str, start_hour: int = AFTER_HOURS_START_HOUR, end_hour: int = AFTER_HOURS_END_HOUR) -> bool:
    """Return True if timestamp falls within the night window (default 22:00 - 05:00)."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        hour = dt.hour
    except ValueError:
        return False
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


class AlertRulesEngine:
    """Evaluates declarative rules against frame telemetry, perception, and agent memory."""

    def __init__(self, rules_path: Optional[str] = None):
        path = Path(rules_path or settings.rules_path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.rules: list[dict[str, Any]] = raw.get("rules", [])
        # Dedup map: (rule_id, scope_key) -> last frame_index when alert fired
        self._last_fired: dict[tuple[str, str], int] = {}
        self._alert_seq: int = 0

    def reset(self) -> None:
        self._last_fired.clear()
        self._alert_seq = 0

    def evaluate(
        self,
        frame: SimulationFrame,
        perception: PerceptionResult,
        memory: AgentMemory,
        llm_client: Optional[GeminiClient] = None,
    ) -> list[Alert]:
        """Evaluate all configured rules for the current frame and return new deduplicated alerts."""
        zone = normalize_zone(perception.zone or frame.telemetry.zone)
        zone_label = PROPERTY_ZONES.get(zone, {}).get("label", zone.replace("_", " "))
        alerts: list[Alert] = []

        for rule in self.rules:
            condition = rule.get("condition")
            triggered = self._check_condition(rule, condition, frame, perception, memory, zone, zone_label)
            if not triggered:
                continue

            scope_key, severity, message, evidence_ids, reasoning, fmt_ctx = triggered
            cooldown = int(rule.get("cooldown_frames", 10))
            dedup_key = (rule["id"], scope_key)
            last_idx = self._last_fired.get(dedup_key)

            if last_idx is not None and (memory.frame_index - last_idx) < cooldown:
                continue

            self._last_fired[dedup_key] = memory.frame_index
            self._alert_seq += 1

            default_action = rule.get("default_action", "Review footage and monitor zone.").format(**fmt_ctx)
            action = self._generate_recommended_action(
                rule_title=rule.get("title", rule["id"]),
                severity=severity,
                message=message,
                rolling_summary=memory.rolling_summary,
                default_action=default_action,
                llm_client=llm_client,
            )

            alerts.append(
                Alert(
                    alert_id=f"al_{frame.frame_id}_{self._alert_seq:03d}",
                    timestamp=frame.timestamp,
                    severity=severity,
                    rule_id=rule["id"],
                    title=rule.get("title", rule["id"]),
                    message=message,
                    zone=zone,
                    evidence_frame_ids=evidence_ids,
                    recommended_action=action,
                    reasoning=reasoning,
                )
            )

        return alerts

    def _check_condition(
        self,
        rule: dict[str, Any],
        condition: str,
        frame: SimulationFrame,
        perception: PerceptionResult,
        memory: AgentMemory,
        zone: str,
        zone_label: str,
    ) -> Optional[tuple[str, str, str, list[str], str, dict[str, Any]]]:
        """Return (scope_key, severity, message, evidence_ids, reasoning, format_ctx) if triggered."""
        after_hours = is_after_hours(
            frame.timestamp,
            int(rule.get("after_hours_start", AFTER_HOURS_START_HOUR)),
            int(rule.get("after_hours_end", AFTER_HOURS_END_HOUR)),
        )
        base_severity = rule.get("severity", "warning")

        if condition == "person_loitering":
            allowed_zones = {normalize_zone(z) for z in rule.get("zones", [])}
            dwell = memory.dwell_states.get(zone)
            if zone in allowed_zones and dwell and dwell.is_loitering:
                sev = rule.get("escalate_after_hours", base_severity) if after_hours else base_severity
                ctx = {
                    "zone_label": zone_label,
                    "dwell_frames": dwell.consecutive_frames,
                    "dwell_seconds": int(dwell.dwell_seconds),
                }
                msg = rule["message_template"].format(**ctx)
                reason = (
                    f"Rule {rule['id']} matched: dwell={dwell.consecutive_frames} frames in {zone}, "
                    f"after_hours={after_hours} -> severity={sev}."
                )
                return zone, sev, msg, list(dwell.frame_ids[-6:]), reason, ctx

        elif condition == "activity_in_restricted_zone_after_hours":
            restricted_zones = {normalize_zone(z) for z in rule.get("zones", [])}
            if after_hours and zone in restricted_zones and (perception.people or perception.objects):
                subjects = []
                if perception.people:
                    subjects.append("person")
                if perception.objects:
                    subjects.append(perception.objects[0].make_model or perception.objects[0].type)
                subject = " & ".join(subjects)
                ctx = {"zone_label": zone_label, "subject": subject}
                msg = rule["message_template"].format(**ctx)
                reason = f"Rule {rule['id']} matched: {subject} inside restricted {zone} during after-hours."
                return zone, base_severity, msg, [frame.frame_id], reason, ctx

        elif condition == "vehicle_entry_count_gt_2":
            min_entries = int(rule.get("min_entries", 3))
            for track in memory.tracks.values():
                if frame.frame_id in track.frame_ids and track.entry_count >= min_entries:
                    ctx = {
                        "vehicle_label": track.label,
                        "entry_count": track.entry_count,
                        "zone_label": zone_label,
                    }
                    msg = rule["message_template"].format(**ctx)
                    reason = f"Rule {rule['id']} matched: {track.label} entry_count={track.entry_count} >= {min_entries}."
                    return track.entity_id, base_severity, msg, list(track.frame_ids[-5:]), reason, ctx

        elif condition == "unknown_vehicle_at_night":
            if after_hours:
                for track in memory.tracks.values():
                    if frame.frame_id in track.frame_ids and not track.recognized:
                        ctx = {"vehicle_label": track.label, "zone_label": zone_label}
                        msg = rule["message_template"].format(**ctx)
                        reason = f"Rule {rule['id']} matched: unrecognised {track.label} seen after hours at {zone}."
                        return track.entity_id, base_severity, msg, list(track.frame_ids[-4:]), reason, ctx

        elif condition == "hazard_keyword_detected":
            desc_lower = (frame.description or "").lower()
            keywords = rule.get("keywords", [])
            matched = [kw for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", desc_lower)]
            if any(ev in perception.events for ev in ("fire_detected", "smoke_detected", "weapon_like_object")):
                for ev in perception.events:
                    if ev in ("fire_detected", "smoke_detected", "weapon_like_object"):
                        short = ev.replace("_detected", "").replace("_", " ")
                        if short not in matched:
                            matched.append(short)
            if matched:
                hazards = ", ".join(sorted(set(matched)))
                ctx = {"hazards": hazards, "zone_label": zone_label}
                msg = rule["message_template"].format(**ctx)
                reason = f"Rule {rule['id']} matched hazard keywords [{hazards}] in frame {frame.frame_id}."
                return zone, "critical", msg, [frame.frame_id], reason, ctx

        elif condition == "battery_below_threshold":
            pct = frame.telemetry.battery_pct
            thresh = float(rule.get("threshold_pct", 20.0))
            crit = float(rule.get("critical_threshold_pct", 12.0))
            if pct < thresh:
                sev = "critical" if pct < crit else base_severity
                ctx = {"battery_pct": round(pct, 1), "zone_label": zone_label}
                msg = rule["message_template"].format(**ctx)
                reason = f"Rule {rule['id']} matched: battery {pct:.1f}% < {thresh}%."
                return "battery", sev, msg, [frame.frame_id], reason, ctx

        elif condition == "altitude_outside_band":
            alt = frame.telemetry.altitude_m
            min_alt = float(rule.get("min_altitude_m", 8.0))
            max_alt = float(rule.get("max_altitude_m", 60.0))
            if alt < min_alt or alt > max_alt:
                ctx = {"altitude_m": round(alt, 1), "zone_label": zone_label}
                msg = rule["message_template"].format(**ctx)
                reason = f"Rule {rule['id']} matched: altitude {alt:.1f}m outside [{min_alt}, {max_alt}]m."
                return "altitude", base_severity, msg, [frame.frame_id], reason, ctx

        elif condition == "outside_geofence":
            lat, lon = frame.telemetry.lat, frame.telemetry.lon
            out = (
                lat < GEOFENCE_BOUNDS["lat_min"]
                or lat > GEOFENCE_BOUNDS["lat_max"]
                or lon < GEOFENCE_BOUNDS["lon_min"]
                or lon > GEOFENCE_BOUNDS["lon_max"]
                or "drone_off_route" in perception.events
            )
            if out:
                ctx = {"lat": lat, "lon": lon, "zone_label": zone_label}
                msg = rule["message_template"].format(**ctx)
                reason = f"Rule {rule['id']} matched: coordinates ({lat}, {lon}) outside geofence bounds."
                return "geofence", "critical", msg, [frame.frame_id], reason, ctx

        elif condition == "telemetry_gap_exceeded":
            max_gap = float(rule.get("max_gap_seconds", 120.0))
            if memory.telemetry_gap_seconds > max_gap:
                ctx = {
                    "gap_seconds": int(memory.telemetry_gap_seconds),
                    "frame_id": frame.frame_id,
                    "zone_label": zone_label,
                }
                msg = rule["message_template"].format(**ctx)
                reason = f"Rule {rule['id']} matched: inter-frame gap {memory.telemetry_gap_seconds:.0f}s > {max_gap:.0f}s."
                evidence = [fid for fid in [memory.prev_frame_id, frame.frame_id] if fid]
                return "telemetry_gap", base_severity, msg, evidence, reason, ctx

        return None

    def _generate_recommended_action(
        self,
        rule_title: str,
        severity: str,
        message: str,
        rolling_summary: str,
        default_action: str,
        llm_client: Optional[GeminiClient],
    ) -> str:
        """Return a one-line recommended action via Gemini Flash or deterministic fallback."""
        if llm_client is not None and llm_client.is_available:
            prompt = (
                f"Alert: [{severity.upper()}] {rule_title} — {message}\n"
                f"Context summary: {rolling_summary}\n"
                "Provide ONE concise actionable sentence (max 20 words) telling the security operator what to do next."
            )
            reply = llm_client.generate_text(
                prompt,
                system_instruction="You are a drone security operations advisor. Output a single short imperative sentence.",
            )
            if reply:
                return reply.splitlines()[0].strip()
        return default_action
