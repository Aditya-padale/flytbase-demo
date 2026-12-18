import React, { useState } from "react";
import { MessageSquare, Send } from "lucide-react";
import { askAgent } from "../api";

const SUGGESTED_QUESTIONS = [
  "What objects were in the video?",
  "How many times did the blue Ford F150 enter?",
  "What happened between 00:00 and 00:05?",
  "Was a red bicycle seen?",
];

export default function AgentChat({ scenarioId, onJumpToFrame }) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  async function submitQuestion(qText) {
    const trimmed = (qText || question).trim();
    if (!trimmed || loading) return;
    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setLoading(true);
    try {
      const res = await askAgent(trimmed, scenarioId);
      setMessages((prev) => [
        ...prev,
        {
          role: "agent",
          text: res.answer,
          cited: res.cited_frame_ids || [],
          reasoning: res.reasoning,
          mode: res.mode,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "agent", text: `Error querying agent: ${err.message}`, cited: [] },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <MessageSquare size={16} /> Ask the Security Agent
        </h2>
        <span className="mono muted" style={{ fontSize: "0.72rem" }}>
          GROUNDED IN INDEXED FRAMES
        </span>
      </div>

      <div className="panel-body">
        <div className="chips-row">
          {SUGGESTED_QUESTIONS.map((sq) => (
            <button
              key={sq}
              className="evidence-btn"
              style={{ color: "var(--text)" }}
              onClick={() => submitQuestion(sq)}
            >
              {sq}
            </button>
          ))}
        </div>

        <div className="chat-messages">
          {messages.length === 0 ? (
            <p className="muted mono" style={{ margin: 0 }}>
              Ask follow-up questions about vehicles, people, alerts, or specific time ranges. Answers cite frame IDs or report "Not seen".
            </p>
          ) : (
            messages.map((m, i) => (
              <div key={i} className={`chat-msg ${m.role === "user" ? "chat-user" : "chat-agent"}`}>
                <div className="mono muted" style={{ fontSize: "0.68rem", marginBottom: 4 }}>
                  {m.role === "user" ? "OPERATOR" : `AGENT (${(m.mode || "fallback").toUpperCase()})`}
                </div>
                <div>{m.text}</div>
                {m.cited?.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 6 }}>
                    {m.cited.map((fid) => (
                      <button
                        key={fid}
                        className="evidence-btn"
                        onClick={() => onJumpToFrame(fid)}
                      >
                        [{fid}]
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        <form
          style={{ display: "flex", gap: 8 }}
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion();
          }}
        >
          <input
            className="input"
            style={{ flex: 1 }}
            placeholder="Ask about events, vehicles, alerts, or times..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <button className="btn btn-primary" type="submit" disabled={loading || !question.trim()}>
            <Send size={14} />
            {loading ? "..." : "Ask"}
          </button>
        </form>
      </div>
    </section>
  );
}
