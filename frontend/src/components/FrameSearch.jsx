import React, { useState } from "react";
import { Search } from "lucide-react";
import { queryFrames } from "../api";

export default function FrameSearch({ scenarioId, onJumpToFrame }) {
  const [objectQ, setObjectQ] = useState("");
  const [zone, setZone] = useState("");
  const [severity, setSeverity] = useState("");
  const [fromTs, setFromTs] = useState("");
  const [toTs, setToTs] = useState("");
  const [results, setResults] = useState([]);
  const [searched, setSearched] = useState(false);
  const [loading, setLoading] = useState(false);

  async function handleSearch(e) {
    e?.preventDefault();
    setLoading(true);
    try {
      const data = await queryFrames({
        scenario_id: scenarioId,
        object: objectQ,
        zone,
        severity,
        from: fromTs,
        to: toTs,
        limit: 40,
      });
      setResults(data);
      setSearched(true);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Search size={16} /> Indexed Frame Search (SQLite FTS5)
        </h2>
        <span className="mono muted" style={{ fontSize: "0.72rem" }}>
          {searched ? `${results.length} MATCH(ES)` : "QUERY BY OBJECT / TIME / ZONE / SEVERITY"}
        </span>
      </div>

      <div className="panel-body">
        <form className="search-filters" onSubmit={handleSearch}>
          <input
            className="input"
            placeholder="Object or text (e.g. truck, F150, smoke, loitering)"
            value={objectQ}
            onChange={(e) => setObjectQ(e.target.value)}
          />
          <select className="select" value={zone} onChange={(e) => setZone(e.target.value)}>
            <option value="">All Zones</option>
            <option value="main_gate">Main Gate</option>
            <option value="parking_lot">Parking Lot</option>
            <option value="garage">Garage</option>
            <option value="main_building">Main Building</option>
            <option value="perimeter_fence">Perimeter Fence</option>
          </select>
          <select className="select" value={severity} onChange={(e) => setSeverity(e.target.value)}>
            <option value="">Any Severity</option>
            <option value="critical">Critical</option>
            <option value="warning">Warning</option>
            <option value="info">Info</option>
          </select>
          <input
            className="input"
            placeholder="From (00:00)"
            value={fromTs}
            onChange={(e) => setFromTs(e.target.value)}
          />
          <input
            className="input"
            placeholder="To (01:00)"
            value={toTs}
            onChange={(e) => setToTs(e.target.value)}
          />
          <button className="btn btn-primary" type="submit" disabled={loading}>
            {loading ? "..." : "Search"}
          </button>
        </form>

        {searched && (
          <div className="scroll-list" style={{ maxHeight: 210 }}>
            {results.length === 0 ? (
              <p className="muted mono" style={{ margin: 0 }}>
                No indexed frames matched your query.
              </p>
            ) : (
              <table className="frame-table">
                <thead>
                  <tr>
                    <th>Frame</th>
                    <th>Time</th>
                    <th>Zone</th>
                    <th>Objects</th>
                    <th>Description</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.frame_id} onClick={() => onJumpToFrame(r.frame_id)}>
                      <td className="mono" style={{ color: "var(--amber)" }}>
                        {r.frame_id}
                      </td>
                      <td className="mono">{r.timestamp?.slice(11, 19)}</td>
                      <td className="mono">{r.zone}</td>
                      <td className="mono" style={{ color: "var(--cyan)" }}>
                        {r.object_labels || "-"}
                      </td>
                      <td>{r.description}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
