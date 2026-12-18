const API_BASE = import.meta.env.VITE_API_URL || "";

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error("Failed to fetch health");
  return res.json();
}

export async function fetchScenarios() {
  const res = await fetch(`${API_BASE}/api/scenarios`);
  if (!res.ok) throw new Error("Failed to fetch scenarios");
  return res.json();
}

export async function fetchSummary(scenarioId) {
  const qs = scenarioId ? `?scenario_id=${encodeURIComponent(scenarioId)}` : "";
  const res = await fetch(`${API_BASE}/api/summary${qs}`);
  if (!res.ok) throw new Error("Failed to fetch summary");
  return res.json();
}

export async function fetchAlerts(scenarioId) {
  const qs = scenarioId ? `?scenario_id=${encodeURIComponent(scenarioId)}` : "";
  const res = await fetch(`${API_BASE}/api/alerts${qs}`);
  if (!res.ok) throw new Error("Failed to fetch alerts");
  return res.json();
}

export async function fetchLogs(scenarioId) {
  const qs = scenarioId ? `?scenario_id=${encodeURIComponent(scenarioId)}` : "";
  const res = await fetch(`${API_BASE}/api/logs${qs}`);
  if (!res.ok) throw new Error("Failed to fetch logs");
  return res.json();
}

export async function fetchTracks(scenarioId) {
  const qs = scenarioId ? `?scenario_id=${encodeURIComponent(scenarioId)}` : "";
  const res = await fetch(`${API_BASE}/api/tracks${qs}`);
  if (!res.ok) throw new Error("Failed to fetch tracks");
  return res.json();
}

export async function queryFrames(params = {}) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v).trim() !== "") {
      search.set(k, String(v).trim());
    }
  });
  const res = await fetch(`${API_BASE}/api/frames?${search.toString()}`);
  if (!res.ok) throw new Error("Failed to query frames");
  return res.json();
}

export async function askAgent(question, scenarioId) {
  const res = await fetch(`${API_BASE}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, scenario_id: scenarioId }),
  });
  if (!res.ok) throw new Error("Failed to ask agent");
  return res.json();
}

export async function uploadVideo(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/api/video/upload?max_frames=24`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Video upload failed");
  }
  return res.json();
}

/**
 * Stream a scenario via POST /api/scenario/{id}/run SSE endpoint.
 * Calls onEvent(eventName, parsedData) as frames arrive.
 */
export async function streamScenarioSSE(scenarioId, delayMs, onEvent, abortSignal) {
  const res = await fetch(
    `${API_BASE}/api/scenario/${encodeURIComponent(scenarioId)}/run?delay_ms=${delayMs}`,
    {
      method: "POST",
      signal: abortSignal,
    }
  );
  if (!res.ok || !res.body) {
    throw new Error(`Failed to stream scenario ${scenarioId}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";

    for (const chunk of chunks) {
      if (!chunk.trim()) continue;
      let eventName = "message";
      let dataStr = "";
      for (const line of chunk.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr += line.slice(5).trim();
        }
      }
      if (dataStr) {
        try {
          onEvent(eventName, JSON.parse(dataStr));
        } catch {
          // ignore partial chunks
        }
      }
    }
  }
}
