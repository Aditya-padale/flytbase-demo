# System Architecture — Drone Security Analyst Agent

## End-to-End Data Flow

```mermaid
flowchart LR
    T[Drone Telemetry Stream<br/>lat, lon, alt, zone, battery, speed] --> ING[Ingestion & SSE Streamer<br/>JSON Scenarios / OpenCV 1fps Video]
    V[Video / Frame Feed<br/>Text or Sampled JPEG] --> ING

    ING --> PER[Perception Layer<br/>Gemini 2.5 Flash + Pydantic Retry<br/>or Regex/Keyword Fallback]
    PER --> MEM[Agent Memory & Context<br/>Vehicle Re-ID Tracks, Zone Dwell,<br/>Rolling K-Frame Summary]
    MEM --> RUL[Declarative Rules Engine<br/>YAML Rules + Dedup/Cooldown +<br/>1-Line Action Advisor]

    RUL --> AL[Alerts Store<br/>Severity + Evidence Frame IDs]
    MEM --> IDX[SQLite + FTS5 Index<br/>Optional Gemini Embeddings]
    PER --> IDX
    RUL --> IDX

    AL --> API[FastAPI Server<br/>SSE + REST + Grounded /ask]
    IDX --> API
    API --> UI[Tactical Dark Control-Room UI<br/>React + Vite + SVG Map + GSAP]
```

## Module Responsibilities

1. **Simulation & Ingestion (`backend/app/simulation.py`)**
   - Loads 72-frame deterministic patrol scenarios (`normal_day`, `midnight_intruder`, `emergency`) across 5 canonical property zones (`main_gate`, `parking_lot`, `garage`, `main_building`, `perimeter_fence`).
   - Optionally samples real uploaded video files at 1 fps via OpenCV (`sample_video_frames`) and routes sampled JPEGs through Gemini Vision (`describe_image`).
2. **Structured Perception (`backend/app/perception.py`)**
   - Extracts strictly typed `PerceptionResult` JSON (`objects`, `people`, `events`, `zone`, `confidence`, `reasoning`) validated with Pydantic v2.
   - Retries malformed LLM JSON up to 2 times with corrective feedback, then gracefully falls back to a deterministic regex/keyword extractor so the pipeline never drops a frame.
3. **Agent Memory & Context (`backend/app/memory.py`)**
   - **Entity Tracking**: Normalizes vehicle attributes (`color`, `make_model`, `type`, `recognized`) into stable IDs (e.g., `blue_ford_f150`), tracks `last_zone` and `zones_visited`, and increments `entry_count` only across exit/absence gaps (`>= reentry_gap_frames`).
   - **Zone Dwell & Loitering**: Counts continuous person presence (`consecutive_frames`, `dwell_seconds`) per zone to distinguish brief daytime pass-throughs from sustained loitering.
   - **Rolling Context Window**: Refreshes a concise multi-frame summary every `K=10` frames, supplying temporal context to both alert recommendations and Q&A.
4. **Declarative Rules Engine (`backend/config/alert_rules.yaml`, `backend/app/rules.py`)**
   - Evaluates behavioral rules (night-escalated loitering, restricted-zone after-hours, `>2` repeat vehicle visits, unrecognised night vehicles, fire/smoke/weapon keywords) and telemetry rules (low battery `<20%`, altitude `<8m` or `>60m`, geofence breach, telemetry gap `>120s`).
   - Enforces per-`(rule_id, scope_key)` cooldown deduplication and attaches `evidence_frame_ids` + a one-line `recommended_action`.
5. **SQLite + FTS5 Indexing (`backend/app/index.py`)**
   - Stores normalized `frames`, `alerts`, `logs`, `entity_tracks`, and `runs`, backed by an `fts5` virtual table (`frames_fts`) indexing `zone`, `description`, `object_labels`, and `events_text`.
   - Supports time-window (`HH:MM` or ISO), object/keyword, zone, and severity filters plus optional cosine reranking with Gemini embeddings.
6. **API & Grounded Q&A (`backend/app/main.py`, `backend/app/qa.py`)**
   - Streams live frame processing over SSE (`POST /scenario/{id}/run`) and answers natural-language questions via retrieval -> grounded synthesis (`POST /ask`), explicitly returning `"Not seen"` when queried objects lack indexed evidence.
