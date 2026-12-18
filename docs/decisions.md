# Engineering Decisions & Tradeoffs

## 1. Why Gemini 2.5 Flash?
- **Latency & Cost**: Real-time security triage demands sub-second structured extraction per keyframe. Gemini 2.5 Flash supports native JSON mime-type output (`response_mime_type="application/json"`), multimodal image input for sampled drone video frames, and fast text synthesis for one-line operator recommendations and Q&A at a fraction of Pro-tier cost.
- **Graceful Degradation**: Wrapping the client with a deterministic regex/keyword perception parser and template synthesizer guarantees the entire prototype runs reliably even with zero API key or transient API failures.

## 2. Why SQLite + FTS5 First?
- **Single-link deployability**: Evaluators open one deployed URL. SQLite + FTS5 requires zero external database containers, starts in milliseconds, supports WAL concurrent reads, and provides native BM25 full-text search across descriptions, zones, events, and detected object labels.
- **Hybrid Upgrade Path**: Storing optional Gemini embedding vectors in `embedding_json` lets us demonstrate hybrid lexical + cosine reranking today while keeping a clean migration seam to Postgres + `pgvector`.

## 3. Why Cross-Frame Entity Tracks & Dwell State?
- A stateless frame-by-frame classifier cannot answer *"Did the blue Ford F150 enter twice?"* or distinguish a delivery driver walking past the gate in 20 seconds from an intruder loitering at `00:01` for 3 minutes.
- Separating `AgentMemory` from `perception` makes temporal reasoning inspectable, unit-testable, and visible in the dashboard's **Agent Reasoning** trace.

## 4. What Was Tried and Rejected
- **Using `zones_visited[-1]` for zone-transition logs**: Initially checked `track.zones_visited[-1] != zone` to emit plain-English movement logs. During testing, when the Ford F150 returned on Entry 2 and visited `main_gate -> parking_lot -> garage`, `zones_visited` stayed `["main_gate", "parking_lot", "garage"]` from Entry 1, suppressing the `12:00` garage log! Added explicit `last_zone` tracking on `EntityTrack` to fix this cleanly.
- **Static interval-only `telemetry_gap` across multi-shift timestamps**: Putting an 8-hour gap inside a single continuous flight array would falsely trip the `>120s` telemetry gap alert during normal daytime patrols. Keeping patrol segments at consistent 15s intervals (and introducing a deliberate 165s mid-flight gap in `emergency`) ensures `telemetry_gap` reflects real RF link dropouts.
- **Unfiltered FTS5 OR matching in Q&A**: Early Q&A queries like *"Was a red bicycle seen?"* risked matching unrelated frames if broad `OR` matching ran unchecked. Enforcing strict attribute verification before grounding ensures absent objects reliably return `"Not seen in the recorded footage."`

## 5. Known Limitations
- **Simulated text + 1 fps sampled clips**: Built-in scenarios use structured text frame descriptions (plus optional uploaded video via OpenCV) rather than live RTSP/MAVLink streams from physical hardware.
- **Fallback parser scope**: Without `GEMINI_API_KEY`, the regex/keyword parser handles common vehicle colors, makes/models, people activities, and hazards, whereas novel unseen objects rely on Gemini 2.5 Flash.
- **Single-process SQLite**: Suitable for single-node Render/Docker evaluation; multi-worker horizontal scaling should swap `FrameIndex` to Postgres + `pgvector`.
