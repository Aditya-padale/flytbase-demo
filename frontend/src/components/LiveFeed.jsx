import React, { useEffect, useRef } from "react";
import gsap from "gsap";
import { Eye, Sparkles } from "lucide-react";

const API_BASE = import.meta.env.VITE_API_URL || "";

export default function LiveFeed({ frame, highlightedFrameIds }) {
  const cardRef = useRef(null);

  useEffect(() => {
    if (!frame || !cardRef.current) return;
    gsap.fromTo(
      cardRef.current,
      { opacity: 0.55, y: 4 },
      { opacity: 1, y: 0, duration: 0.22, ease: "power2.out" }
    );
  }, [frame?.frame_id]);

  if (!frame) {
    return (
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <Eye size={16} /> Live Drone Feed
          </h2>
        </div>
        <div className="panel-body">
          <p className="muted mono">No frame loaded. Click "Run Live SSE" to begin ingestion.</p>
        </div>
      </section>
    );
  }

  const objects = frame.perception?.objects || frame.objects || [];
  const people = frame.perception?.people || frame.people || [];
  const events = frame.perception?.events || frame.events || [];
  const zone = frame.perception?.zone || frame.zone || frame.telemetry?.zone;
  const confidence = frame.perception?.confidence ?? 0.86;
  const reasoning = frame.agent_reasoning || frame.reasoning || frame.perception?.reasoning || "";
  const isEvidence = highlightedFrameIds?.includes(frame.frame_id);

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Eye size={16} /> Live Drone Feed
        </h2>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {isEvidence && <span className="sev-tag sev-critical">EVIDENCE FRAME</span>}
          <span className="mono" style={{ fontSize: "0.75rem", color: "var(--amber)" }}>
            ID: {frame.frame_id}
          </span>
        </div>
      </div>

      <div className="panel-body">
        <div
          ref={cardRef}
          className="feed-viewport"
          style={isEvidence ? { borderColor: "var(--critical)" } : undefined}
        >
          <div className="feed-hud">
            <span>TS // {frame.timestamp}</span>
            <span>ZONE // {String(zone).toUpperCase().replace(/_/g, " ")}</span>
            <span>CONF // {(confidence * 100).toFixed(0)}%</span>
          </div>

          {frame.image_path && (
            <img
              src={`${API_BASE}${frame.image_path}`}
              alt={frame.frame_id}
              className="feed-image"
            />
          )}

          <p className="feed-description">{frame.description}</p>

          <div className="chips-row">
            {objects.map((o, idx) => {
              const label = [
                o.recognized === false ? "UNRECOGNISED" : null,
                o.color,
                o.make_model || o.type,
                o.count > 1 ? `x${o.count}` : null,
              ]
                .filter(Boolean)
                .join(" ");
              const isHazard = ["fire", "smoke", "weapon like object"].includes(o.type);
              const cls = isHazard
                ? "chip-hazard"
                : o.recognized === false
                ? "chip-unknown"
                : "chip-object";
              return (
                <span key={`obj-${idx}`} className={`chip ${cls}`}>
                  OBJ: {label}
                </span>
              );
            })}

            {people.map((p, idx) => (
              <span key={`ppl-${idx}`} className="chip chip-person">
                PERSON x{p.count} // {p.activity.toUpperCase()}
              </span>
            ))}

            {events.map((ev, idx) => (
              <span key={`ev-${idx}`} className="chip">
                EVT: {ev}
              </span>
            ))}
          </div>

          {reasoning && (
            <div className="reasoning-box">
              <strong>
                <Sparkles size={11} style={{ display: "inline", marginRight: 4 }} />
                Agent Reasoning:
              </strong>
              {reasoning}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
