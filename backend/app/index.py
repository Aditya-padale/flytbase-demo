"""SQLite + FTS5 indexer and hybrid semantic/keyword frame search."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

from .config import normalize_zone, settings
from .models import Alert, EntityTrack, EventLogEntry, ProcessedFrame

SEVERITY_RANK = {"info": 1, "warning": 2, "critical": 3}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _sanitize_fts_tokens(query: str, join_op: str = "AND") -> str:
    tokens = re.findall(r"[a-zA-Z0-9_]+", query.lower())
    if not tokens:
        return ""
    return f" {join_op} ".join(f"{t}*" for t in tokens)


class FrameIndex:
    """Persistent SQLite + FTS5 store for frames, alerts, logs, entity tracks, and summaries."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self.conn.cursor()
            cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                scenario_id TEXT PRIMARY KEY,
                title TEXT,
                started_at TEXT,
                summary TEXT,
                rolling_summary TEXT,
                frame_count INTEGER DEFAULT 0,
                alert_count INTEGER DEFAULT 0,
                mode TEXT DEFAULT 'fallback'
            );

            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                ts TEXT NOT NULL,
                zone TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                description TEXT NOT NULL,
                objects_json TEXT NOT NULL,
                people_json TEXT NOT NULL,
                events_json TEXT NOT NULL,
                perception_json TEXT NOT NULL,
                object_labels TEXT NOT NULL,
                severity_max TEXT NOT NULL DEFAULT 'info',
                reasoning TEXT NOT NULL DEFAULT '',
                embedding_json TEXT,
                UNIQUE(scenario_id, frame_id)
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                scenario_id UNINDEXED,
                frame_id UNINDEXED,
                zone,
                description,
                object_labels,
                events_text
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario_id TEXT NOT NULL,
                alert_id TEXT NOT NULL,
                ts TEXT NOT NULL,
                severity TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                zone TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                reasoning TEXT NOT NULL DEFAULT '',
                UNIQUE(scenario_id, alert_id)
            );

            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario_id TEXT NOT NULL,
                log_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                ts TEXT NOT NULL,
                zone TEXT NOT NULL,
                message TEXT NOT NULL,
                category TEXT NOT NULL,
                severity TEXT NOT NULL,
                UNIQUE(scenario_id, log_id)
            );

            CREATE TABLE IF NOT EXISTS entity_tracks (
                scenario_id TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                data_json TEXT NOT NULL,
                PRIMARY KEY (scenario_id, entity_id)
            );
            """
            )
            self.conn.commit()

    def clear_scenario(self, scenario_id: str) -> None:
        """Delete previous indexed data for a scenario before re-running."""
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("DELETE FROM frames_fts WHERE scenario_id = ?", (scenario_id,))
            cur.execute("DELETE FROM frames WHERE scenario_id = ?", (scenario_id,))
            cur.execute("DELETE FROM alerts WHERE scenario_id = ?", (scenario_id,))
            cur.execute("DELETE FROM logs WHERE scenario_id = ?", (scenario_id,))
            cur.execute("DELETE FROM entity_tracks WHERE scenario_id = ?", (scenario_id,))
            cur.execute("DELETE FROM runs WHERE scenario_id = ?", (scenario_id,))
            self.conn.commit()

    def upsert_run(
        self,
        scenario_id: str,
        title: str,
        started_at: str,
        summary: str,
        rolling_summary: str,
        frame_count: int,
        alert_count: int,
        mode: str,
    ) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO runs (scenario_id, title, started_at, summary, rolling_summary, frame_count, alert_count, mode)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scenario_id) DO UPDATE SET
                    title=excluded.title,
                    started_at=excluded.started_at,
                    summary=excluded.summary,
                    rolling_summary=excluded.rolling_summary,
                    frame_count=excluded.frame_count,
                    alert_count=excluded.alert_count,
                    mode=excluded.mode
                """,
                (scenario_id, title, started_at, summary, rolling_summary, frame_count, alert_count, mode),
            )
            self.conn.commit()

    def index_processed_frame(
        self,
        processed: ProcessedFrame,
        embedding: Optional[list[float]] = None,
    ) -> None:
        """Insert a processed frame, its FTS5 entry, alerts, logs, and latest entity tracks."""
        zone = normalize_zone(processed.perception.zone or processed.telemetry.zone)
        obj_labels_parts = []
        for o in processed.perception.objects:
            parts = [p for p in [o.color, o.make_model, o.type] if p]
            obj_labels_parts.append(" ".join(parts))
        for p in processed.perception.people:
            obj_labels_parts.append(f"person {p.activity}")
        object_labels = ", ".join(obj_labels_parts)
        events_text = " ".join(processed.perception.events)

        sev_max = "info"
        for al in processed.new_alerts:
            if SEVERITY_RANK.get(al.severity, 1) > SEVERITY_RANK.get(sev_max, 1):
                sev_max = al.severity

        with self._lock:
            cur = self.conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO frames (
                    scenario_id, frame_id, ts, zone, telemetry_json, description,
                    objects_json, people_json, events_json, perception_json,
                    object_labels, severity_max, reasoning, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    processed.scenario_id,
                    processed.frame_id,
                    processed.timestamp,
                    zone,
                    processed.telemetry.model_dump_json(),
                    processed.description,
                    json.dumps([o.model_dump() for o in processed.perception.objects]),
                    json.dumps([p.model_dump() for p in processed.perception.people]),
                    json.dumps(processed.perception.events),
                    processed.perception.model_dump_json(),
                    object_labels,
                    sev_max,
                    processed.agent_reasoning,
                    json.dumps(embedding) if embedding else None,
                ),
            )
            cur.execute(
                "DELETE FROM frames_fts WHERE scenario_id = ? AND frame_id = ?",
                (processed.scenario_id, processed.frame_id),
            )
            cur.execute(
                """
                INSERT INTO frames_fts (scenario_id, frame_id, zone, description, object_labels, events_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    processed.scenario_id,
                    processed.frame_id,
                    zone,
                    processed.description,
                    object_labels,
                    events_text,
                ),
            )

            for al in processed.new_alerts:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO alerts (
                        scenario_id, alert_id, ts, severity, rule_id, title,
                        message, zone, evidence_json, recommended_action, reasoning
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        processed.scenario_id,
                        al.alert_id,
                        al.timestamp,
                        al.severity,
                        al.rule_id,
                        al.title,
                        al.message,
                        al.zone,
                        json.dumps(al.evidence_frame_ids),
                        al.recommended_action,
                        al.reasoning,
                    ),
                )

            for lg in processed.new_logs:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO logs (
                        scenario_id, log_id, frame_id, ts, zone, message, category, severity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        processed.scenario_id,
                        lg.log_id,
                        lg.frame_id,
                        lg.timestamp,
                        lg.zone,
                        lg.message,
                        lg.category,
                        lg.severity,
                    ),
                )

            for track in processed.entity_tracks:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO entity_tracks (scenario_id, entity_id, data_json)
                    VALUES (?, ?, ?)
                    """,
                    (processed.scenario_id, track.entity_id, track.model_dump_json()),
                )

            self.conn.commit()

    def query_frames(
        self,
        scenario_id: Optional[str] = None,
        from_ts: Optional[str] = None,
        to_ts: Optional[str] = None,
        object_query: Optional[str] = None,
        zone: Optional[str] = None,
        severity: Optional[str] = None,
        q: Optional[str] = None,
        query_embedding: Optional[list[float]] = None,
        limit: int = 150,
    ) -> list[dict[str, Any]]:
        """Query indexed frames by time range, object/FTS5 text, zone, severity, or semantic embedding."""
        where_clauses: list[str] = []
        params: list[Any] = []

        if scenario_id:
            where_clauses.append("f.scenario_id = ?")
            params.append(scenario_id)

        if from_ts:
            if len(from_ts) <= 8 and ":" in from_ts:
                where_clauses.append("substr(f.ts, 12, ?) >= ?")
                params.extend([len(from_ts), from_ts])
            else:
                where_clauses.append("f.ts >= ?")
                params.append(from_ts)

        if to_ts:
            if len(to_ts) <= 8 and ":" in to_ts:
                where_clauses.append("substr(f.ts, 12, ?) <= ?")
                params.extend([len(to_ts), to_ts])
            else:
                where_clauses.append("f.ts <= ?")
                params.append(to_ts)

        if zone:
            where_clauses.append("f.zone = ?")
            params.append(normalize_zone(zone))

        if severity:
            where_clauses.append("f.severity_max = ?")
            params.append(severity.lower())

        text_terms = " ".join(p for p in [object_query, q] if p and p.strip()).strip()
        fts_expr = _sanitize_fts_tokens(text_terms, join_op="AND") if text_terms else ""

        with self._lock:
            if fts_expr:
                sql = """
                    SELECT f.*, bm25(frames_fts) AS fts_rank
                    FROM frames f
                    JOIN frames_fts ON frames_fts.scenario_id = f.scenario_id AND frames_fts.frame_id = f.frame_id
                    WHERE frames_fts MATCH ?
                """
                full_params: list[Any] = [fts_expr]
                if where_clauses:
                    sql += " AND " + " AND ".join(where_clauses)
                    full_params.extend(params)
                sql += " ORDER BY f.ts ASC LIMIT ?"
                full_params.append(limit)
                rows = self.conn.execute(sql, full_params).fetchall()

                # Broaden with OR if AND returned 0 and multiple terms exist
                if not rows and " AND " in fts_expr:
                    fts_or = _sanitize_fts_tokens(text_terms, join_op="OR")
                    full_params[0] = fts_or
                    rows = self.conn.execute(sql, full_params).fetchall()
            else:
                sql = "SELECT f.*, 0.0 AS fts_rank FROM frames f"
                if where_clauses:
                    sql += " WHERE " + " AND ".join(where_clauses)
                sql += " ORDER BY f.ts ASC LIMIT ?"
                full_params = [*params, limit]
                rows = self.conn.execute(sql, full_params).fetchall()

        results = [self._row_to_frame_dict(r) for r in rows]

        # Optional hybrid reranking when embeddings exist
        if query_embedding and results:
            for item in results:
                emb = item.pop("_embedding", None)
                sem = _cosine_similarity(query_embedding, emb) if emb else 0.0
                bm25_score = max(0.0, -float(item.get("fts_rank", 0.0)))
                item["hybrid_score"] = round(0.6 * sem + 0.4 * min(1.0, bm25_score / 5.0), 4)
            results.sort(key=lambda x: x.get("hybrid_score", 0.0), reverse=True)
        else:
            for item in results:
                item.pop("_embedding", None)

        return results

    def get_alerts(
        self, scenario_id: Optional[str] = None, severity: Optional[str] = None
    ) -> list[Alert]:
        sql = "SELECT * FROM alerts WHERE 1=1"
        params: list[Any] = []
        if scenario_id:
            sql += " AND scenario_id = ?"
            params.append(scenario_id)
        if severity:
            sql += " AND severity = ?"
            params.append(severity.lower())
        sql += " ORDER BY id ASC"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            Alert(
                alert_id=r["alert_id"],
                timestamp=r["ts"],
                severity=r["severity"],
                rule_id=r["rule_id"],
                title=r["title"],
                message=r["message"],
                zone=r["zone"],
                evidence_frame_ids=json.loads(r["evidence_json"]),
                recommended_action=r["recommended_action"],
                reasoning=r["reasoning"],
            )
            for r in rows
        ]

    def get_logs(self, scenario_id: Optional[str] = None, limit: int = 300) -> list[EventLogEntry]:
        sql = "SELECT * FROM logs"
        params: list[Any] = []
        if scenario_id:
            sql += " WHERE scenario_id = ?"
            params.append(scenario_id)
        sql += " ORDER BY id ASC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            EventLogEntry(
                log_id=r["log_id"],
                frame_id=r["frame_id"],
                timestamp=r["ts"],
                zone=r["zone"],
                message=r["message"],
                category=r["category"],
                severity=r["severity"],
            )
            for r in rows
        ]

    def get_tracks(self, scenario_id: Optional[str] = None) -> list[EntityTrack]:
        sql = "SELECT data_json FROM entity_tracks"
        params: list[Any] = []
        if scenario_id:
            sql += " WHERE scenario_id = ?"
            params.append(scenario_id)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [EntityTrack.model_validate_json(r["data_json"]) for r in rows]

    def get_latest_run(self, scenario_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            if scenario_id:
                row = self.conn.execute(
                    "SELECT * FROM runs WHERE scenario_id = ?", (scenario_id,)
                ).fetchone()
            else:
                row = self.conn.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()
            return dict(row) if row else None

    def _row_to_frame_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "scenario_id": row["scenario_id"],
            "frame_id": row["frame_id"],
            "timestamp": row["ts"],
            "zone": row["zone"],
            "telemetry": json.loads(row["telemetry_json"]),
            "description": row["description"],
            "objects": json.loads(row["objects_json"]),
            "people": json.loads(row["people_json"]),
            "events": json.loads(row["events_json"]),
            "object_labels": row["object_labels"],
            "severity_max": row["severity_max"],
            "reasoning": row["reasoning"],
            "fts_rank": float(row["fts_rank"]) if "fts_rank" in row.keys() else 0.0,
            "_embedding": json.loads(row["embedding_json"]) if row["embedding_json"] else None,
        }
