import React from "react";
import { Activity, Layers } from "lucide-react";

export default function EventLog({ logs, tracks, rollingSummary, onJumpToFrame }) {
  const recentLogs = [...logs].reverse();

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Activity size={16} /> Event Log & Entity Memory
        </h2>
        <span className="mono muted" style={{ fontSize: "0.72rem" }}>
          {tracks.length} TRACKS // {logs.length} EVENTS
        </span>
      </div>

      <div className="panel-body">
        {rollingSummary && (
          <div className="reasoning-box" style={{ borderLeftColor: "var(--amber)" }}>
            <strong style={{ color: "var(--amber)" }}>Rolling Context Window:</strong>
            {rollingSummary}
          </div>
        )}

        {tracks.length > 0 && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 8 }}>
            {tracks.map((t) => (
              <div key={t.entity_id} className="track-card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong style={{ color: t.recognized ? "var(--cyan)" : "var(--amber)" }}>
                    <Layers size={12} style={{ display: "inline", marginRight: 4 }} />
                    {t.label}
                  </strong>
                  <span className="sev-tag" style={{ background: "var(--bg-root)", color: "var(--text)", border: "1px solid var(--border-bright)" }}>
                    {t.entry_count} {t.entry_count === 1 ? "ENTRY" : "ENTRIES"}
                  </span>
                </div>
                <div className="mono muted" style={{ fontSize: "0.7rem" }}>
                  ZONES: {(t.zones_visited || []).join(" → ")}
                </div>
                <div className="mono muted" style={{ fontSize: "0.68rem" }}>
                  {t.first_seen?.slice(11, 19)} – {t.last_seen?.slice(11, 19)}
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="scroll-list" style={{ maxHeight: 220 }}>
          {recentLogs.length === 0 ? (
            <p className="muted mono" style={{ margin: 0 }}>No events logged yet.</p>
          ) : (
            recentLogs.map((lg) => (
              <div
                key={lg.log_id}
                className="log-row"
                onClick={() => onJumpToFrame(lg.frame_id)}
              >
                <span className="mono" style={{ fontSize: "0.72rem", color: "var(--amber)" }}>
                  {lg.timestamp?.slice(11, 19)}
                </span>
                <span className="mono muted" style={{ fontSize: "0.7rem" }}>
                  {lg.zone.toUpperCase()}
                </span>
                <span>{lg.message}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </section>
  );
}
