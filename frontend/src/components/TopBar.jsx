import React, { useRef } from "react";
import { Play, Pause, Radio, RotateCcw, Upload, Cpu, ShieldAlert } from "lucide-react";

export default function TopBar({
  mode,
  geminiModel,
  scenarios,
  selectedScenario,
  onSelectScenario,
  summary,
  isStreaming,
  isPlaying,
  onTogglePlay,
  onRunLive,
  onReset,
  speed,
  onSpeedChange,
  currentIndex,
  totalFrames,
  onScrub,
  onUploadVideo,
  uploadingVideo,
}) {
  const fileInputRef = useRef(null);

  return (
    <header className="topbar">
      <div className="topbar-row">
        <div className="brand-block">
          <h1 className="brand-title">
            FLYTBASE // <span>SECURITY ANALYST</span>
          </h1>
          <span className="brand-sub">AUTONOMOUS DOCKED DRONE SURVEILLANCE CONSOLE</span>
        </div>

        <div className="status-group">
          {isStreaming && (
            <span className="badge badge-live">
              <Radio size={13} /> LIVE SSE INGEST
            </span>
          )}
          <span className={`badge ${mode === "llm" ? "badge-llm" : "badge-fallback"}`}>
            <Cpu size={13} />
            {mode === "llm"
              ? `LLM MODE // ${(geminiModel || "gemini-3.5-flash-lite").toUpperCase()}`
              : "FALLBACK MODE // DETERMINISTIC"}
          </span>
        </div>
      </div>

      <div className="summary-strip">
        <div style={{ display: "flex", alignItems: "center", flex: 1, minWidth: 260 }}>
          <span className="summary-label">AI VIDEO SUMMARY</span>
          <p className="summary-text">{summary || "Select or stream a patrol scenario to view summary."}</p>
        </div>
      </div>

      <div className="controls-bar">
        <select
          className="select"
          aria-label="Scenario selector"
          value={selectedScenario}
          onChange={(e) => onSelectScenario(e.target.value)}
        >
          {scenarios.map((s) => (
            <option key={s.scenario_id} value={s.scenario_id}>
              {s.title} ({s.frame_count}f)
            </option>
          ))}
        </select>

        <button className="btn btn-primary" onClick={onRunLive} disabled={isStreaming}>
          <ShieldAlert size={14} />
          {isStreaming ? "Streaming..." : "Run Live SSE"}
        </button>

        <button className="btn" onClick={onTogglePlay} disabled={totalFrames === 0}>
          {isPlaying ? <Pause size={14} /> : <Play size={14} />}
          {isPlaying ? "Pause" : "Play"}
        </button>

        <button className="btn" onClick={onReset} disabled={totalFrames === 0}>
          <RotateCcw size={14} />
          Reset
        </button>

        <div style={{ display: "inline-flex", gap: 4 }}>
          {[0.5, 1, 2, 5].map((sp) => (
            <button
              key={sp}
              className={`btn ${speed === sp ? "btn-active" : ""}`}
              style={{ padding: "6px 8px" }}
              onClick={() => onSpeedChange(sp)}
            >
              {sp}x
            </button>
          ))}
        </div>

        <div className="scrubber-wrap">
          <span className="mono muted" style={{ fontSize: "0.74rem", minWidth: 84 }}>
            FRM {totalFrames > 0 ? currentIndex + 1 : 0} / {totalFrames}
          </span>
          <input
            type="range"
            className="scrubber"
            min={0}
            max={Math.max(0, totalFrames - 1)}
            value={Math.min(currentIndex, Math.max(0, totalFrames - 1))}
            onChange={(e) => onScrub(Number(e.target.value))}
            disabled={totalFrames === 0}
          />
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept="video/*,image/*"
          style={{ display: "none" }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onUploadVideo(file);
            e.target.value = "";
          }}
        />
        <button
          className="btn"
          onClick={() => fileInputRef.current?.click()}
          disabled={uploadingVideo}
          title="Sample 1 fps with OpenCV + analyze"
        >
          <Upload size={14} />
          {uploadingVideo ? "Sampling..." : "Upload Video"}
        </button>
      </div>
    </header>
  );
}
