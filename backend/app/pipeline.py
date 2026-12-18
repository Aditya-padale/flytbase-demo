"""Orchestration pipeline: ingestion -> perception -> memory -> rules -> SQLite FTS5 index."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import AsyncGenerator, Optional

from .config import normalize_zone
from .index import FrameIndex
from .llm import GeminiClient
from .memory import AgentMemory
from .models import PerceptionResult, ProcessedFrame, ScenarioFile, SimulationFrame
from .perception import fallback_perceive, perceive_frame
from .rules import AlertRulesEngine
from .simulation import load_scenario


def generate_video_summary(
    scenario: ScenarioFile,
    memory: AgentMemory,
    alerts: list,
    llm_client: Optional[GeminiClient] = None,
) -> str:
    """Produce a crisp one-sentence video/patrol summary grounded in memory & alerts."""
    tracks = memory.get_tracks()
    track_str = ", ".join(f"{t.label} ({t.entry_count}x)" for t in tracks) or "no vehicles"
    crit_count = sum(1 for a in alerts if a.severity == "critical")
    warn_count = sum(1 for a in alerts if a.severity == "warning")

    if llm_client is not None and llm_client.is_available:
        prompt = (
            f"Scenario: {scenario.title} ({len(scenario.frames)} frames).\n"
            f"Rolling context: {memory.rolling_summary}\n"
            f"Tracked vehicles: {track_str}.\n"
            f"Alerts raised ({len(alerts)} total: {crit_count} critical, {warn_count} warning): "
            + "; ".join(f"[{a.severity}] {a.message}" for a in alerts[:6])
            + "\nWrite ONE concise factual sentence summarizing this entire drone patrol video."
        )
        reply = llm_client.generate_text(
            prompt,
            system_instruction="Output exactly one crisp factual sentence.",
        )
        if reply:
            return reply.splitlines()[0].strip()

    if not alerts:
        return (
            f"Routine {scenario.title.lower()} across {len(scenario.frames)} frames recorded "
            f"{track_str} with zero security or telemetry alerts."
        )

    top_titles = "; ".join(dict.fromkeys(a.title for a in alerts[:3]))
    return (
        f"{scenario.title} ({len(scenario.frames)} frames) detected {track_str} and raised "
        f"{len(alerts)} alert(s) ({crit_count} critical, {warn_count} warning): {top_titles}."
    )


class SecurityPipeline:
    """Runs simulation or uploaded frames through perception, memory, rules, and indexing."""

    def __init__(self, index: FrameIndex, llm_client: Optional[GeminiClient] = None):
        self.index = index
        self.llm_client = llm_client or GeminiClient()
        self._perception_cache: dict[tuple[str, str], PerceptionResult] = {}

    def process_scenario_sync(
        self,
        scenario_id: str,
        scenario_obj: Optional[ScenarioFile] = None,
        use_llm: bool = True,
    ) -> dict:
        """Process an entire scenario synchronously and store all indexed artifacts."""
        scenario = scenario_obj or load_scenario(scenario_id)
        self.index.clear_scenario(scenario.scenario_id)

        active_llm = self.llm_client if use_llm else None
        memory = AgentMemory()
        rules = AlertRulesEngine()
        all_alerts = []
        processed_frames: list[ProcessedFrame] = []
        llm_state = {"enabled": bool(active_llm and active_llm.is_available)}

        for frame in scenario.frames:
            processed = self._process_single_frame(
                scenario.scenario_id,
                frame,
                memory,
                rules,
                llm_client=active_llm,
                llm_state=llm_state,
            )
            processed_frames.append(processed)
            all_alerts.extend(processed.new_alerts)

        summary = generate_video_summary(scenario, memory, all_alerts, active_llm)
        mode = "llm" if (self.llm_client.is_available) else "fallback"
        self.index.upsert_run(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            started_at=datetime.now(timezone.utc).isoformat(),
            summary=summary,
            rolling_summary=memory.rolling_summary,
            frame_count=len(processed_frames),
            alert_count=len(all_alerts),
            mode=mode,
        )
        return {
            "scenario_id": scenario.scenario_id,
            "title": scenario.title,
            "summary": summary,
            "rolling_summary": memory.rolling_summary,
            "frame_count": len(processed_frames),
            "alert_count": len(all_alerts),
            "mode": mode,
        }

    async def stream_scenario(
        self,
        scenario_id: str,
        delay_seconds: float = 0.08,
        scenario_obj: Optional[ScenarioFile] = None,
    ) -> AsyncGenerator[dict, None]:
        """Async generator yielding processed frame events for SSE streaming."""
        scenario = scenario_obj or load_scenario(scenario_id)
        self.index.clear_scenario(scenario.scenario_id)

        memory = AgentMemory()
        rules = AlertRulesEngine()
        all_alerts = []
        mode = "llm" if self.llm_client.is_available else "fallback"
        llm_state = {"enabled": self.llm_client.is_available}

        yield {
            "event": "run_started",
            "data": {
                "scenario_id": scenario.scenario_id,
                "title": scenario.title,
                "total_frames": len(scenario.frames),
                "mode": mode,
            },
        }

        for idx, frame in enumerate(scenario.frames):
            processed = self._process_single_frame(
                scenario.scenario_id,
                frame,
                memory,
                rules,
                llm_client=self.llm_client,
                llm_state=llm_state,
            )
            all_alerts.extend(processed.new_alerts)

            yield {
                "event": "frame",
                "data": {
                    "index": idx,
                    "total_frames": len(scenario.frames),
                    "frame": processed.model_dump(),
                },
            }
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        summary = generate_video_summary(scenario, memory, all_alerts, self.llm_client)
        self.index.upsert_run(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            started_at=datetime.now(timezone.utc).isoformat(),
            summary=summary,
            rolling_summary=memory.rolling_summary,
            frame_count=len(scenario.frames),
            alert_count=len(all_alerts),
            mode=mode,
        )

        yield {
            "event": "run_completed",
            "data": {
                "scenario_id": scenario.scenario_id,
                "summary": summary,
                "rolling_summary": memory.rolling_summary,
                "frame_count": len(scenario.frames),
                "alert_count": len(all_alerts),
                "mode": mode,
            },
        }

    def _process_single_frame(
        self,
        scenario_id: str,
        frame: SimulationFrame,
        memory: AgentMemory,
        rules: AlertRulesEngine,
        llm_client: Optional[GeminiClient] = None,
        llm_state: Optional[dict] = None,
    ) -> ProcessedFrame:
        active_llm = llm_client if (llm_state is None or llm_state.get("enabled", True)) else None
        cache_key = (normalize_zone(frame.telemetry.zone), frame.description or "")

        if active_llm is None:
            perception = frame.precomputed_perception or fallback_perceive(frame)
        elif cache_key in self._perception_cache:
            perception = self._perception_cache[cache_key]
        else:
            perception = perceive_frame(frame, llm_client=active_llm)
            if perception.mode == "llm":
                self._perception_cache[cache_key] = perception
            elif llm_state is not None and active_llm.is_available:
                # Circuit-break per-frame LLM calls on transient 503/rate-limit errors
                llm_state["enabled"] = False
                active_llm = None

        new_logs, mem_reasoning = memory.update(frame, perception, llm_client=active_llm)
        new_alerts = rules.evaluate(frame, perception, memory, llm_client=active_llm)

        alert_reasoning = " | ".join(a.reasoning for a in new_alerts)
        combined_reasoning = f"{perception.reasoning} | {mem_reasoning}"
        if alert_reasoning:
            combined_reasoning += f" | {alert_reasoning}"

        processed = ProcessedFrame(
            frame_id=frame.frame_id,
            scenario_id=scenario_id,
            timestamp=frame.timestamp,
            telemetry=frame.telemetry,
            description=frame.description or "",
            image_path=frame.image_path,
            perception=perception,
            new_alerts=new_alerts,
            new_logs=new_logs,
            entity_tracks=memory.get_tracks(),
            dwell_states=dict(memory.dwell_states),
            rolling_summary=memory.rolling_summary,
            agent_reasoning=combined_reasoning,
        )

        embedding = None
        if active_llm is not None and active_llm.is_available:
            embedding = active_llm.embed_text(
                f"{processed.telemetry.zone}: {processed.description}"
            )
        self.index.index_processed_frame(processed, embedding=embedding)
        return processed
