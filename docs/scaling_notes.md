# Production Scaling Notes

Transitioning this single-node prototype to a multi-site commercial fleet requires separating ingestion, vision inference, state, and search into horizontally scalable tiers.

## 1. Stream Ingestion (Kafka / Redis Streams)
- **Current prototype**: Direct FastAPI SSE loop over local JSON / uploaded video.
- **Production**: Drones/docks publish telemetry (`protobuf`/`JSON`) and frame metadata pointers to **Kafka** or **Redis Streams** partitioned by `site_id` + `drone_id`. Partitioning guarantees in-order frame delivery per drone so dwell-time and telemetry-gap state remain consistent.

## 2. Per-Camera / Per-Site Workers
- Stateless perception workers consume frame batches, while stateful **entity-memory & rules actors** (e.g., keyed by `site_id` via Kafka Streams, Flink, or Ray actors) maintain rolling dwell counters, vehicle re-ID tracks, and cooldown timers in Redis with TTL checkpoints.

## 3. Edge Inference, Motion Gating & Keyframe Sampling (Cutting VLM Cost 80–95%)
- Sending every 30 fps frame to a cloud VLM is prohibitively expensive and slow.
- **Dock Edge Compute (Jetson Orin / TensorRT)**: Run lightweight object detection (`YOLOv8` / `RT-DETR`) + optical-flow motion gating directly on the drone dock.
- **Keyframe Policy**: Only escalate frames to Gemini 2.5 Flash when:
  1. A new bounding box enters or changes zone,
  2. Motion exceeds threshold inside a sensitive zone, or
  3. Periodic heartbeat keyframes (e.g. 1 frame every 10–15s) refresh the rolling summary.

## 4. Search & Vector Index (Postgres + pgvector or OpenSearch)
- **Current prototype**: Local SQLite + FTS5 + JSON embedding vectors.
- **Production**:
  - **PostgreSQL + pgvector + TimescaleDB** (or **OpenSearch** hybrid BM25 + HNSW k-NN) for multi-million-frame time-range partitioning, concurrent writes, and sub-50ms hybrid semantic + keyword retrieval.

## 5. Tiered Media & Telemetry Storage
- **Hot (0–7 days)**: NVMe-backed DB + recent alert thumbnails for instant dashboard scrubbing.
- **Warm (7–90 days)**: Compressed JPEG keyframes & Parquet telemetry logs in S3 / GCS.
- **Cold (90+ days)**: Glacier / Archive tier for compliance and legal retention, keeping only lightweight FTS metadata online.

## 6. Multi-Site Tenancy
- Enforce `tenant_id` and `site_id` row-level security (or per-tenant schema partitions) across DB tables, vector indices, and object-store prefixes.
- Allow per-site overrides of `alert_rules.yaml` (custom geofence polygons, local quiet hours, authorized license-plate allowlists).

## 7. Latency vs. Cost Tradeoffs
| Tier | Model / Engine | Typical Latency | Cost Profile | Role |
| :--- | :--- | :--- | :--- | :--- |
| Edge Dock CV | YOLOv8n / ByteTrack | ~15 ms/frame | Hardware amortized | Motion gating, bbox crop, drone safety |
| Fast Cloud VLM | Gemini 2.5 Flash | ~350–700 ms | Very low per keyframe | Rich semantic scene JSON, Q&A, summaries |
| Escalation VLM | Gemini 2.5 Pro | ~1.5–3 s | Higher | Complex multi-frame forensic review on critical alerts |
