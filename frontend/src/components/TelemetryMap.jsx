import React from "react";
import { Compass } from "lucide-react";

const ZONES = [
  { id: "perimeter_fence", label: "PERIMETER FENCE", x: 56, y: 42 },
  { id: "main_building", label: "MAIN BUILDING", x: 180, y: 92 },
  { id: "garage", label: "GARAGE", x: 320, y: 54 },
  { id: "parking_lot", label: "PARKING LOT", x: 306, y: 148 },
  { id: "main_gate", label: "MAIN GATE", x: 180, y: 178 },
];

const LAT_MIN = 37.4208;
const LAT_MAX = 37.4230;
const LON_MIN = -122.0852;
const LON_MAX = -122.0828;

function projectCoords(lat, lon) {
  const nx = (lon - LON_MIN) / (LON_MAX - LON_MIN);
  const ny = 1 - (lat - LAT_MIN) / (LAT_MAX - LAT_MIN);
  const x = Math.max(12, Math.min(388, 36 + nx * 328));
  const y = Math.max(12, Math.min(198, 22 + ny * 166));
  return { x, y };
}

export default function TelemetryMap({ frame, framesTrail, alerts }) {
  const tel = frame?.telemetry || {
    zone: "main_gate",
    altitude_m: 0,
    battery_pct: 100,
    speed: 0,
    lat: 37.4212,
    lon: -122.084,
  };

  const activeZone = frame?.perception?.zone || tel.zone;
  const dronePos = projectCoords(tel.lat, tel.lon);
  const outOfGeofence =
    tel.lat < LAT_MIN || tel.lat > LAT_MAX || tel.lon < LON_MIN || tel.lon > LON_MAX;

  const trailPoints = (framesTrail || [])
    .slice(-14)
    .map((f) => {
      const p = projectCoords(f.telemetry.lat, f.telemetry.lon);
      return `${p.x},${p.y}`;
    })
    .join(" ");

  const alertZones = new Set((alerts || []).map((a) => a.zone));
  const batteryColor =
    tel.battery_pct < 20 ? "var(--critical)" : tel.battery_pct < 35 ? "var(--amber)" : "var(--ok)";

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Compass size={16} /> Telemetry & Property Map
        </h2>
        <span className="mono muted" style={{ fontSize: "0.72rem" }}>
          {tel.lat.toFixed(4)}, {tel.lon.toFixed(4)}
        </span>
      </div>

      <div className="panel-body">
        <div className="telemetry-stats">
          <div className="stat-box">
            <div className="stat-label">Active Zone</div>
            <div className="stat-value" style={{ fontSize: "1.1rem", color: "var(--amber)" }}>
              {String(activeZone).replace(/_/g, " ").toUpperCase()}
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Altitude</div>
            <div
              className="stat-value"
              style={{
                color: tel.altitude_m < 8 || tel.altitude_m > 60 ? "var(--critical)" : "var(--text)",
              }}
            >
              {tel.altitude_m}m
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Battery</div>
            <div className="stat-value" style={{ color: batteryColor }}>
              {tel.battery_pct}%
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Speed</div>
            <div className="stat-value">{tel.speed} m/s</div>
          </div>
        </div>

        <svg viewBox="0 0 400 210" className="map-svg" role="img" aria-label="Property Zone Map">
          {/* Geofence boundary */}
          <rect
            x="32"
            y="18"
            width="336"
            height="174"
            fill="none"
            stroke={outOfGeofence ? "#ff3b1f" : "#27303a"}
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text x="38" y="30" fill="#5b6878" fontSize="8" fontFamily="JetBrains Mono">
            GEOFENCE PERIMETER {outOfGeofence ? "[BREACH]" : "[ACTIVE]"}
          </text>

          {/* Zone nodes */}
          {ZONES.map((z) => {
            const isActive = z.id === activeZone;
            const hasAlert = alertZones.has(z.id);
            const stroke = hasAlert ? "#ff3b1f" : isActive ? "#f59e0b" : "#3e4c5c";
            const fill = isActive ? "#2a1f08" : "#12171d";
            return (
              <g key={z.id}>
                <rect
                  x={z.x - 42}
                  y={z.y - 14}
                  width="84"
                  height="28"
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={isActive ? 2 : 1}
                />
                <text
                  x={z.x}
                  y={z.y + 3}
                  textAnchor="middle"
                  fill={isActive ? "#fbbf24" : "#cbd5e1"}
                  fontSize="8.5"
                  fontFamily="JetBrains Mono"
                  fontWeight={isActive ? "700" : "500"}
                >
                  {z.label}
                </text>
              </g>
            );
          })}

          {/* Flight trail */}
          {trailPoints && (
            <polyline
              points={trailPoints}
              fill="none"
              stroke="#38bdf8"
              strokeWidth="1.5"
              strokeOpacity="0.55"
            />
          )}

          {/* Drone marker */}
          <g transform={`translate(${dronePos.x}, ${dronePos.y})`}>
            <circle r="10" fill="none" stroke={outOfGeofence ? "#ff3b1f" : "#38bdf8"} strokeWidth="1.2" />
            <circle r="4" fill={outOfGeofence ? "#ff3b1f" : "#f59e0b"} />
            <text
              x="12"
              y="3"
              fill="#38bdf8"
              fontSize="8"
              fontFamily="JetBrains Mono"
              fontWeight="700"
            >
              DRONE-01
            </text>
          </g>
        </svg>
      </div>
    </section>
  );
}
