import React, { useEffect, useRef } from "react";
import gsap from "gsap";
import { AlertTriangle } from "lucide-react";

export default function AlertsPanel({ alerts, onJumpToFrame }) {
  const listRef = useRef(null);

  useEffect(() => {
    if (!listRef.current || alerts.length === 0) return;
    const latest = listRef.current.firstElementChild;
    if (latest) {
      gsap.fromTo(
        latest,
        { x: -10, opacity: 0.4 },
        { x: 0, opacity: 1, duration: 0.25, ease: "power2.out" }
      );
    }
  }, [alerts.length]);

  const sorted = [...alerts].reverse();

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <AlertTriangle size={16} /> Security & Telemetry Alerts
        </h2>
        <span className="mono" style={{ fontSize: "0.75rem", color: alerts.length ? "var(--critical)" : "var(--ok)" }}>
          {alerts.length} ACTIVE
        </span>
      </div>

      <div className="panel-body">
        {sorted.length === 0 ? (
          <p className="muted mono" style={{ margin: 0 }}>
            Zero alerts raised. All property zones and telemetry parameters nominal.
          </p>
        ) : (
          <div className="scroll-list" ref={listRef}>
            {sorted.map((al) => (
              <div
                key={al.alert_id}
                className={`alert-card alert-${al.severity}`}
                onClick={() => al.evidence_frame_ids?.[0] && onJumpToFrame(al.evidence_frame_ids[0], al.evidence_frame_ids)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "center" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span className={`sev-tag sev-${al.severity}`}>{al.severity}</span>
                    <strong style={{ fontSize: "0.88rem" }}>{al.title}</strong>
                  </div>
                  <span className="mono muted" style={{ fontSize: "0.7rem" }}>
                    {al.timestamp?.slice(11, 19)} // {al.rule_id}
                  </span>
                </div>

                <p style={{ margin: "6px 0", fontSize: "0.84rem" }}>{al.message}</p>

                <div className="mono" style={{ fontSize: "0.74rem", color: "var(--ok)", marginBottom: 6 }}>
                  ACTION: {al.recommended_action}
                </div>

                <div style={{ display: "flex", flexWrap: "wrap", gap: 5, alignItems: "center" }}>
                  <span className="mono muted" style={{ fontSize: "0.68rem" }}>EVIDENCE:</span>
                  {(al.evidence_frame_ids || []).map((fid) => (
                    <button
                      key={fid}
                      className="evidence-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        onJumpToFrame(fid, al.evidence_frame_ids);
                      }}
                    >
                      [{fid}]
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
