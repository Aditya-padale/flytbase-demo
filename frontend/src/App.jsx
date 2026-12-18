import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchAlerts,
  fetchHealth,
  fetchLogs,
  fetchScenarios,
  fetchSummary,
  fetchTracks,
  queryFrames,
  streamScenarioSSE,
  uploadVideo,
} from "./api";
import TopBar from "./components/TopBar";
import LiveFeed from "./components/LiveFeed";
import TelemetryMap from "./components/TelemetryMap";
import AlertsPanel from "./components/AlertsPanel";
import EventLog from "./components/EventLog";
import FrameSearch from "./components/FrameSearch";
import AgentChat from "./components/AgentChat";

export default function App() {
  const [mode, setMode] = useState("fallback");
  const [geminiModel, setGeminiModel] = useState("gemini-3.5-flash-lite");
  const [scenarios, setScenarios] = useState([]);
  const [selectedScenario, setSelectedScenario] = useState("normal_day");
  const [frames, setFrames] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [logs, setLogs] = useState([]);
  const [tracks, setTracks] = useState([]);
  const [summary, setSummary] = useState("");
  const [rollingSummary, setRollingSummary] = useState("");

  const [currentIndex, setCurrentIndex] = useState(0);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [highlightedIds, setHighlightedIds] = useState([]);
  const [uploadingVideo, setUploadingVideo] = useState(false);
  const [errorBanner, setErrorBanner] = useState("");

  const abortRef = useRef(null);

  const loadScenarioData = useCallback(async (scenarioId) => {
    try {
      const [frms, alts, lgs, trks, sum] = await Promise.all([
        queryFrames({ scenario_id: scenarioId, limit: 250 }),
        fetchAlerts(scenarioId),
        fetchLogs(scenarioId),
        fetchTracks(scenarioId),
        fetchSummary(scenarioId),
      ]);
      setFrames(frms);
      setAlerts(alts);
      setLogs(lgs);
      setTracks(trks.tracks || []);
      setRollingSummary(trks.rolling_summary || sum.rolling_summary || "");
      setSummary(sum.summary || "");
      setCurrentIndex(frms.length > 0 ? frms.length - 1 : 0);
      setHighlightedIds([]);
    } catch (err) {
      setErrorBanner(err.message);
    }
  }, []);

  useEffect(() => {
    async function init() {
      try {
        const [h, sc] = await Promise.all([fetchHealth(), fetchScenarios()]);
        setMode(h.mode || "fallback");
        if (h.gemini_model) setGeminiModel(h.gemini_model);
        setScenarios(sc);
        const initialSid = h.active_scenario || sc[0]?.scenario_id || "normal_day";
        setSelectedScenario(initialSid);
        await loadScenarioData(initialSid);
      } catch (err) {
        setErrorBanner("Backend unreachable. Start FastAPI on port 8000.");
      }
    }
    init();
  }, [loadScenarioData]);

  // Local timeline playback timer when Play is active on loaded frames
  useEffect(() => {
    if (!isPlaying || isStreaming || frames.length === 0) return;
    const intervalMs = Math.max(80, Math.round(650 / speed));
    const timer = setInterval(() => {
      setCurrentIndex((prev) => {
        if (prev >= frames.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);
    return () => clearInterval(timer);
  }, [isPlaying, isStreaming, frames.length, speed]);

  const handleRunLive = async (scenarioOverride) => {
    const sid = typeof scenarioOverride === "string" ? scenarioOverride : selectedScenario;
    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsPlaying(false);
    setIsStreaming(true);
    setErrorBanner("");
    setFrames([]);
    setAlerts([]);
    setLogs([]);
    setTracks([]);
    setHighlightedIds([]);
    setCurrentIndex(0);
    setSummary(`Streaming ${sid} via SSE...`);

    const delayMs = Math.max(15, Math.round(70 / speed));

    try {
      await streamScenarioSSE(
        sid,
        delayMs,
        (eventName, data) => {
          if (eventName === "frame" && data.frame) {
            const pf = data.frame;
            setFrames((prev) => {
              const next = [...prev, pf];
              setCurrentIndex(next.length - 1);
              return next;
            });
            if (pf.new_alerts?.length) {
              setAlerts((prev) => [...prev, ...pf.new_alerts]);
            }
            if (pf.new_logs?.length) {
              setLogs((prev) => [...prev, ...pf.new_logs]);
            }
            if (pf.entity_tracks) {
              setTracks(pf.entity_tracks);
            }
            if (pf.rolling_summary) {
              setRollingSummary(pf.rolling_summary);
            }
          } else if (eventName === "run_completed") {
            setSummary(data.summary || "");
            setRollingSummary(data.rolling_summary || "");
          }
        },
        controller.signal
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        setErrorBanner(err.message);
      }
    } finally {
      setIsStreaming(false);
    }
  };

  const handleSelectScenario = async (sid) => {
    if (abortRef.current) abortRef.current.abort();
    setIsStreaming(false);
    setIsPlaying(false);
    setSelectedScenario(sid);

    // Check if scenario already has indexed frames; if not, stream it live!
    const existing = await queryFrames({ scenario_id: sid, limit: 5 }).catch(() => []);
    if (existing.length > 0) {
      await loadScenarioData(sid);
    } else {
      await handleRunLive(sid);
    }
  };

  const handleTogglePlay = () => {
    if (frames.length === 0) return;
    if (currentIndex >= frames.length - 1) {
      setCurrentIndex(0);
    }
    setIsPlaying((p) => !p);
  };

  const handleReset = () => {
    setIsPlaying(false);
    setHighlightedIds([]);
    setCurrentIndex(0);
  };

  const handleJumpToFrame = (frameId, evidenceList = []) => {
    setIsPlaying(false);
    const idx = frames.findIndex((f) => f.frame_id === frameId);
    if (idx !== -1) {
      setCurrentIndex(idx);
      setHighlightedIds(evidenceList.length ? evidenceList : [frameId]);
    }
  };

  const handleUploadVideo = async (file) => {
    setUploadingVideo(true);
    setErrorBanner("");
    try {
      const res = await uploadVideo(file);
      const scList = await fetchScenarios();
      if (!scList.some((s) => s.scenario_id === res.scenario_id)) {
        scList.push({
          scenario_id: res.scenario_id,
          title: "Uploaded Drone Footage",
          frame_count: res.frame_count,
        });
      }
      setScenarios(scList);
      setSelectedScenario(res.scenario_id);
      await loadScenarioData(res.scenario_id);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setUploadingVideo(false);
    }
  };

  const activeFrame = frames[currentIndex] || null;
  const trailSlice = frames.slice(0, currentIndex + 1);

  return (
    <div className="app-shell">
      {errorBanner && (
        <div
          className="badge badge-live"
          style={{ justifyContent: "space-between", padding: "8px 14px" }}
        >
          <span>SYSTEM NOTICE: {errorBanner}</span>
          <button className="evidence-btn" onClick={() => setErrorBanner("")}>
            DISMISS
          </button>
        </div>
      )}

      <TopBar
        mode={mode}
        geminiModel={geminiModel}
        scenarios={scenarios}
        selectedScenario={selectedScenario}
        onSelectScenario={handleSelectScenario}
        summary={summary}
        isStreaming={isStreaming}
        isPlaying={isPlaying}
        onTogglePlay={handleTogglePlay}
        onRunLive={() => handleRunLive(selectedScenario)}
        onReset={handleReset}
        speed={speed}
        onSpeedChange={setSpeed}
        currentIndex={currentIndex}
        totalFrames={frames.length}
        onScrub={(idx) => {
          setIsPlaying(false);
          setCurrentIndex(idx);
        }}
        onUploadVideo={handleUploadVideo}
        uploadingVideo={uploadingVideo}
      />

      <main className="grid-main">
        <div className="col-7" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <LiveFeed frame={activeFrame} highlightedFrameIds={highlightedIds} />
          <FrameSearch scenarioId={selectedScenario} onJumpToFrame={handleJumpToFrame} />
        </div>

        <div className="col-5" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <TelemetryMap frame={activeFrame} framesTrail={trailSlice} alerts={alerts} />
          <AlertsPanel alerts={alerts} onJumpToFrame={handleJumpToFrame} />
        </div>

        <div className="col-6">
          <EventLog
            logs={logs}
            tracks={tracks}
            rollingSummary={rollingSummary}
            onJumpToFrame={handleJumpToFrame}
          />
        </div>

        <div className="col-6">
          <AgentChat scenarioId={selectedScenario} onJumpToFrame={handleJumpToFrame} />
        </div>
      </main>
    </div>
  );
}
