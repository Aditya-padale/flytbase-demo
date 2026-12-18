# FlytBase Drone Security Analyst Agent

Deployable prototype for autonomous docked-drone property monitoring: streams telemetry + video frames via SSE, runs structured perception (Gemini 2.5 Flash or deterministic offline fallback), maintains cross-frame entity memory & zone dwell states, evaluates declarative YAML security/telemetry alert rules, indexes every frame into SQLite FTS5 (+ optional Gemini embeddings), and serves a tactical dark control-room dashboard + grounded Q&A.

## Features
- **3 Built-in Patrol Scenarios**:
  - `normal_day`: 72 daytime frames featuring a blue Ford F150 entering twice (with a 12:00 garage sighting) and brief daytime workers (zero false loitering alerts).
  - `midnight_intruder`: 72 night frames with a person loitering at the main gate at `00:01` (critical after-hours escalation) and an unrecognised dark sedan.
  - `emergency`: 72 after-hours frames combining an unknown white cargo van, smoke/fire near the garage, geofence breach, altitude anomaly, telemetry gap, and low battery.
- **Real Video Upload (Optional Innovation)**: `POST /video/upload` samples uploaded `.mp4`/`.avi` footage at 1 fps with OpenCV and describes frames with Gemini Vision (or fallback telemetry descriptions).
- **Zero-Key Demo Mode**: Works immediately with `GEMINI_API_KEY` unset (displays `FALLBACK MODE // DETERMINISTIC` badge) and upgrades seamlessly to `LLM MODE // GEMINI 2.5 FLASH` when `GEMINI_API_KEY` is set.
- **Single-Link Deployment**: FastAPI serves the built React + Vite dashboard (`frontend/dist`) directly, or deploy `frontend/` independently on Vercel with `VITE_API_URL`.

## Local Quickstart

```bash
# 1. Backend setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Optional: configure Gemini API key
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key

# 3. Build frontend (for single-link mode)
cd frontend && npm install && npm run build && cd ..

# 4. Start backend + UI on http://localhost:8000
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

For frontend hot-reload during development, run `cd frontend && npm run dev` in a second terminal (Vite proxies API routes to port `8000`).

## Running Tests

```bash
pytest backend/tests -v
python backend/tests/print_report.py
```

## API Endpoints
- `GET /health` — Service status, LLM/fallback mode, active scenario, frame/alert counts
- `GET /scenarios` — Available simulation scenarios
- `POST /scenario/{id}/run` — SSE stream of processed frames, memory tracks, and alerts (`?delay_ms=60`)
- `POST /video/upload` — Sample an uploaded video at 1 fps via OpenCV and ingest into index
- `GET /logs` — Plain-English security event logs
- `GET /alerts` — Deduplicated alerts with evidence frame IDs & recommended actions
- `GET /tracks` — Cross-frame entity tracks & rolling context summary
- `GET /frames?from=&to=&object=&zone=&severity=&q=` — SQLite FTS5 + hybrid search
- `GET /summary` — One-sentence patrol summary
- `POST /ask` — Grounded Q&A citing frame IDs (`"Not seen"` when absent)
# flytbase-demo
