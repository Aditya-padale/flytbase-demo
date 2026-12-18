"""FastAPI application: SSE scenario streaming, query endpoints, video upload, Q&A, and SPA hosting."""

from __future__ import annotations

import base64
import json
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, PROPERTY_ZONES, settings
from .index import FrameIndex
from .llm import GeminiClient
from .models import AskRequest, AskResponse, ScenarioFile, SimulationFrame, Telemetry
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
        scenarios_dir = Path(settings.scenarios_dir)
        if not list(scenarios_dir.glob("*.json")):
            build_default_scenarios(str(scenarios_dir))
        if seed_demo and index.get_latest_run() is None:
            pipeline.process_scenario_sync("normal_day", use_llm=False)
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

    uploaded_frames_dir = Path(settings.uploaded_frames_dir)
    uploaded_frames_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/api/uploaded_frames",
        StaticFiles(directory=str(uploaded_frames_dir)),
        name="uploaded_frames",
    )

    def _ensure_scenario_indexed(scenario_id: Optional[str]) -> Optional[str]:
        target = _resolve_scenario(index, scenario_id)
        if target is None and seed_demo:
            pipeline.process_scenario_sync("normal_day", use_llm=False)
            target = "normal_day"
        elif target and target != "all" and index.get_latest_run(target) is None:
            try:
                load_scenario(target)
                pipeline.process_scenario_sync(target, use_llm=False)
            except FileNotFoundError:
                pass
        return target

    router = APIRouter()

    @router.get("/health")
    def health():
        _ensure_scenario_indexed(None)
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

    @router.get("/scenarios")
    def get_scenarios():
        return [s.model_dump() for s in list_scenarios()]

    @router.post("/scenario/{scenario_id}/run")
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

    @router.post("/video/upload")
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
            if suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                zone_meta = PROPERTY_ZONES["main_gate"]
                b64 = base64.b64encode(content).decode("ascii")
                desc = (
                    describer(b64, zone_meta["label"], "2026-12-18T14:00:00")
                    if describer
                    else "Uploaded surveillance snapshot over Main Gate."
                )
                out_dir = uploaded_frames_dir / "uploaded_video"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_img = out_dir / f"uploaded_f001{suffix.lower()}"
                out_img.write_bytes(content)
                scenario = ScenarioFile(
                    scenario_id="uploaded_video",
                    title="Uploaded Snapshot",
                    description="Uploaded surveillance image frame.",
                    frames=[
                        SimulationFrame(
                            frame_id="uploaded_f001",
                            timestamp="2026-12-18T14:00:00",
                            telemetry=Telemetry(
                                lat=zone_meta["lat"],
                                lon=zone_meta["lon"],
                                altitude_m=24.0,
                                zone="main_gate",
                                battery_pct=92.0,
                                speed=0.0,
                            ),
                            description=desc or "Uploaded surveillance snapshot over Main Gate.",
                            image_path=f"/api/uploaded_frames/uploaded_video/{out_img.name}",
                        )
                    ],
                )
            else:
                scenario = sample_video_frames(
                    video_path=tmp_path,
                    scenario_id="uploaded_video",
                    max_frames=max_frames,
                    fps_sample=1.0,
                    llm_describer=describer,
                )
            return pipeline.process_scenario_sync("uploaded_video", scenario_obj=scenario)
        except ModuleNotFoundError as exc:
            raise HTTPException(
                status_code=400,
                detail="Multi-frame video decoding requires OpenCV (available locally/Docker, or enable VERCEL_SUPPORT_LARGE_FUNCTIONS=1). You can also upload a .jpg/.png frame directly.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @router.get("/logs")
    def get_logs(scenario_id: Optional[str] = None, limit: int = Query(default=300, ge=1, le=1000)):
        target = _ensure_scenario_indexed(scenario_id)
        return [l.model_dump() for l in index.get_logs(scenario_id=target, limit=limit)]

    @router.get("/alerts")
    def get_alerts(scenario_id: Optional[str] = None, severity: Optional[str] = None):
        target = _ensure_scenario_indexed(scenario_id)
        return [a.model_dump() for a in index.get_alerts(scenario_id=target, severity=severity)]

    @router.get("/tracks")
    def get_tracks(scenario_id: Optional[str] = None):
        target = _ensure_scenario_indexed(scenario_id)
        latest = index.get_latest_run(target)
        return {
            "scenario_id": target,
            "tracks": [t.model_dump() for t in index.get_tracks(scenario_id=target)],
            "rolling_summary": latest["rolling_summary"] if latest else "",
        }

    @router.get("/frames")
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
        target = _ensure_scenario_indexed(scenario_id)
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

    @router.get("/summary")
    def get_summary(scenario_id: Optional[str] = None):
        target = _ensure_scenario_indexed(scenario_id)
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

    @router.post("/ask", response_model=AskResponse)
    def ask_agent(req: AskRequest):
        _ensure_scenario_indexed(req.scenario_id)
        return answer_question(
            question=req.question,
            index=index,
            scenario_id=req.scenario_id,
            llm_client=llm_client,
        )

    # Mount routes both at root (for API spec & single-container deploy) and /api (for Vercel Services routing)
    app.include_router(router)
    app.include_router(router, prefix="/api")

    # Serve built React frontend in single-service deployments (Docker / Render / local uvicorn)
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
