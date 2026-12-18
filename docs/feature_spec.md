# Feature Specification — Drone Security Analyst Agent

## Value to a Property Owner
Autonomous docked drones generate thousands of frames and continuous telemetry across daily patrols, yet human security operators rarely have time to scrub hours of routine video or correlate subtle cross-patrol patterns. The **Drone Security Analyst Agent** converts raw aerial feeds and flight telemetry into:
- **Zero-touch situational awareness**: Every patrol produces plain-English logs ("Blue Ford F150 spotted at garage, 12:00.") and a one-sentence mission briefing.
- **Immediate, non-spammy threat escalation**: Time-aware rules distinguish a 30-second daytime courier delivery from a person loitering at the main gate at `00:01`, while simultaneously catching drone safety anomalies (low battery, geofence excursion, RF telemetry gaps).
- **Auditable post-incident investigation**: Operators can search indexed footage by object, zone, severity, or time range and ask natural-language follow-up questions backed by exact frame citations.

## Three Key Requirements

### 1. Contextual Entity Memory & Dwell Reasoning
- **Requirement**: The agent must maintain state across frames rather than treating each frame in isolation.
- **Implementation**:
  - Vehicles are re-identified across visits by normalized attributes (`color`, `make_model`, `type`), accurately counting distinct property entries (`entry_count`) and zones visited without double-counting consecutive frames of the same visit.
  - Per-zone person dwell tracking measures consecutive presence and elapsed seconds to flag loitering only after crossing dwell thresholds (or explicit loitering cues), avoiding false alarms during brief daytime activity.
  - A rolling context summary refreshes every 10 frames so downstream alerts and Q&A incorporate recent patrol history.

### 2. Declarative, Deduplicated Security & Telemetry Alerting
- **Requirement**: Security and drone-health policies must be configurable without code changes, free of alert storms, and paired with clear evidence and operator guidance.
- **Implementation**:
  - Rules are defined declaratively in `backend/config/alert_rules.yaml` with severity levels (`info`, `warning`, `critical`), time-of-day escalation (`22:00-05:00`), and per-rule frame cooldowns.
  - Covers perimeter loitering, restricted-zone after-hours intrusion, repeat vehicle entries (`>2`), unrecognised night vehicles, critical hazard keywords (`fire`, `smoke`, `weapon`), and telemetry faults (`battery < 20%`, altitude band `[8m, 60m]`, geofence breach, telemetry gap `>120s`).
  - Every alert links clickable `evidence_frame_ids` and a one-line recommended action.

### 3. Grounded Search & Anti-Hallucination Q&A
- **Requirement**: Operators must be able to query historical patrols by time, zone, or object and ask free-form questions without risking fabricated sightings.
- **Implementation**:
  - Every ingested frame is indexed into SQLite FTS5 (`frames_fts`) with structured metadata (`ts`, `zone`, `severity_max`, `object_labels`).
  - `POST /ask` retrieves matching frames, entity tracks, and alerts first; if a queried entity has zero indexed matches (e.g., *"Was a red bicycle seen?"*), it responds `"Not seen in the recorded footage"` with zero citations instead of speculating.
