"""FastAPI application: SSE scenario streaming, query endpoints, video upload, Q&A, and SPA hosting."""

from __future__ import annotations

import json
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, settings
from .index import FrameIndex
from .llm import GeminiClient
from .models import AskRequest, AskResponse
from .pipeline import SecurityPipeline
from .qa import answer_question
from .simulation import build_default_scenarios, list_scenarios, load_scenario, sample_video_frames


def create_app(db_path: Optional[str] = None, seed_demo: bool = True) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    index = FrameIndex(db_path=db_path or settings.db_path)
    llm_client = GeminiClient()
    pipeline = SecurityPipeline(index=index, llm_client=llm_client)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Ensure scenario JSON files exist and seed default run so deployed link works immediately
        scenarios_dir = Path(settings.scenarios_dir)
        if not list(scenarios_dir.glob("*.json")):
            build_default_scenarios(str(scenarios_dir))
        if seed_demo and index.get_latest_run() is None:
            pipeline.process_scenario_sync("normal_day")
        yield
        index.close()

    app = FastAPI(
        title="FlytBase Drone Security Analyst Agent",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.index = index
    app.state.llm_client = llm_client
    app.state.pipeline = pipeline

    uploaded_frames_dir = Path(settings.scenarios_dir).parent / "uploaded_frames"
    uploaded_frames_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/api/uploaded_frames",
        StaticFiles(directory=str(uploaded_frames_dir)),
        name="uploaded_frames",
    )

    @app.get("/health")
    def health():
        latest = index.get_latest_run()
        active_sid = latest["scenario_id"] if latest else None
        frames = index.query_frames(scenario_id=active_sid, limit=500) if active_sid else []
        alerts = index.get_alerts(scenario_id=active_sid) if active_sid else []
        return {
            "status": "ok",
            "mode": "llm" if llm_client.is_available else "fallback",
            "gemini_model": settings.gemini_model,
            "active_scenario": active_sid,
            "indexed_frames": len(frames),
            "alerts_count": len(alerts),
        }

    @app.get("/scenarios")
    def get_scenarios():
        return [s.model_dump() for s in list_scenarios()]

    @app.post("/scenario/{scenario_id}/run")
    async def run_scenario(
        scenario_id: str,
        delay_ms: int = Query(default=60, ge=0, le=2000),
        sync: bool = Query(default=False),
    ):
        try:
            load_scenario(scenario_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if sync:
            return pipeline.process_scenario_sync(scenario_id)

        async def event_generator():
            async for event in pipeline.stream_scenario(
                scenario_id=scenario_id,
                delay_seconds=delay_ms / 1000.0,
            ):
                yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/video/upload")
    async def upload_video(
        file: UploadFile = File(...),
        max_frames: int = Query(default=24, ge=1, le=60),
    ):
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            describer = llm_client.describe_image if llm_client.is_available else None
            scenario = sample_video_frames(
                video_path=tmp_path,
                scenario_id="uploaded_video",
                max_frames=max_frames,
                fps_sample=1.0,
                llm_describer=describer,
            )
            result = pipeline.process_scenario_sync("uploaded_video", scenario_obj=scenario)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @app.get("/logs")
    def get_logs(scenario_id: Optional[str] = None, limit: int = Query(default=300, ge=1, le=1000)):
        target = _resolve_scenario(index, scenario_id)
        return [l.model_dump() for l in index.get_logs(scenario_id=target, limit=limit)]

    @app.get("/alerts")
    def get_alerts(scenario_id: Optional[str] = None, severity: Optional[str] = None):
        target = _resolve_scenario(index, scenario_id)
        return [a.model_dump() for a in index.get_alerts(scenario_id=target, severity=severity)]

    @app.get("/tracks")
    def get_tracks(scenario_id: Optional[str] = None):
        target = _resolve_scenario(index, scenario_id)
        latest = index.get_latest_run(target)
        return {
            "scenario_id": target,
            "tracks": [t.model_dump() for t in index.get_tracks(scenario_id=target)],
            "rolling_summary": latest["rolling_summary"] if latest else "",
        }

    @app.get("/frames")
    def get_frames(
        from_ts: Optional[str] = Query(default=None, alias="from"),
        to_ts: Optional[str] = Query(default=None, alias="to"),
        object_query: Optional[str] = Query(default=None, alias="object"),
        zone: Optional[str] = None,
        severity: Optional[str] = None,
        q: Optional[str] = None,
        scenario_id: Optional[str] = None,
        limit: int = Query(default=150, ge=1, le=500),
    ):
        target = _resolve_scenario(index, scenario_id)
        return index.query_frames(
            scenario_id=target,
            from_ts=from_ts,
            to_ts=to_ts,
            object_query=object_query,
            zone=zone,
            severity=severity,
            q=q,
            limit=limit,
        )

    @app.get("/summary")
    def get_summary(scenario_id: Optional[str] = None):
        target = _resolve_scenario(index, scenario_id)
        run = index.get_latest_run(target)
        if not run:
            return {
                "scenario_id": None,
                "title": "No active patrol",
                "summary": "Run a patrol scenario to generate a mission summary.",
                "rolling_summary": "",
                "frame_count": 0,
                "alert_count": 0,
                "mode": "llm" if llm_client.is_available else "fallback",
            }
        return run

    @app.post("/ask", response_model=AskResponse)
    def ask_agent(req: AskRequest):
        return answer_question(
            question=req.question,
            index=index,
            scenario_id=req.scenario_id,
            llm_client=llm_client,
        )

    # Serve built React frontend in single-service deployments (Docker / Render)
    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

        @app.get("/")
        def serve_spa_root():
            return FileResponse(str(dist_dir / "index.html"))

    return app


def _resolve_scenario(index: FrameIndex, scenario_id: Optional[str]) -> Optional[str]:
    if scenario_id == "all":
        return None
    if scenario_id:
        return scenario_id
    latest = index.get_latest_run()
    return latest["scenario_id"] if latest else None


app = create_app()
