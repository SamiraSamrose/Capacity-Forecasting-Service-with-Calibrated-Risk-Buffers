"""FastAPI wrapper: JSON logs, Prometheus metrics, request ids, server-side timeout, graceful degradation."""
import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .config import Settings
from .logging_setup import setup
from .service import ForecastService

_CFG = Settings.from_env()
setup(_CFG.log_level)
log = logging.getLogger("capfc.api")

REQS = Counter("capfc_requests_total", "HTTP requests", ["endpoint", "status"])
LAT = Histogram("capfc_request_latency_seconds", "Latency", ["endpoint"],
                buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
FCS = Counter("capfc_forecasts_total", "Forecasts served", ["target", "model"])
FB = Counter("capfc_feedback_observations_total", "Feedback actuals", ["target"])
FBC = Counter("capfc_feedback_covered_total", "Actuals under buffer", ["target", "level"])
ROLL = Gauge("capfc_rolling_coverage", "Rolling empirical coverage", ["target", "level"])
ALARM = Gauge("capfc_coverage_alarm", "1 if rolling coverage below alarm floor", ["target"])
MODEL = Gauge("capfc_model_info", "Loaded model", ["version"])


class Item(BaseModel):
    ts: str
    tier: str
    region: str
    n_shards: float
    replicas: float
    fanout: float
    history: Optional[List[float]] = Field(None, description="last >=24 hourly observations up to the forecast origin")


class ForecastReq(BaseModel):
    target: Literal["cpu", "mem"] = "cpu"
    items: List[Item] = Field(..., min_length=1, max_length=_CFG.max_items)


class Feedback(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=128)
    target: Literal["cpu", "mem"]
    actual: float
    p90: float
    p99: float


def create_app(service: Optional[ForecastService] = None, settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    art = Path(cfg.artifact_dir)
    app = FastAPI(title="Capacity Forecasting Service", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in cfg.cors_origins.split(",")],
                       allow_methods=["*"], allow_headers=["*"])
    app.state.svc = service
    if service is None:
        try:
            app.state.svc = ForecastService.load(art / "model.joblib", art / "model.prev.joblib", settings=cfg)
        except Exception as e:  # noqa: BLE001
            log.error("startup without model", extra={"ctx": {"err": repr(e)}})
    if app.state.svc is not None:
        MODEL.labels(app.state.svc.version).set(1)

    @app.middleware("http")
    async def obs(request: Request, call_next):
        rid, t0, ep = request.headers.get("x-request-id", uuid.uuid4().hex[:12]), time.time(), request.url.path
        try:
            resp = await asyncio.wait_for(call_next(request), timeout=cfg.request_timeout_s)
            status = resp.status_code
        except asyncio.TimeoutError:
            log.error("request timed out", extra={"ctx": {"rid": rid, "path": ep, "budget_s": cfg.request_timeout_s}})
            resp, status = JSONResponse({"detail": "request timed out"}, 504), 504
        except Exception:  # noqa: BLE001
            log.exception("unhandled", extra={"ctx": {"rid": rid, "path": ep}})
            resp, status = JSONResponse({"detail": "internal error"}, 500), 500
        dt = time.time() - t0
        REQS.labels(ep, str(status)).inc()
        LAT.labels(ep).observe(dt)
        log.info("request", extra={"ctx": {"rid": rid, "path": ep, "status": status, "ms": round(dt * 1000, 1)}})
        resp.headers["x-request-id"] = rid
        return resp

    def svc() -> ForecastService:
        if app.state.svc is None:
            raise HTTPException(503, "model not loaded")
        return app.state.svc

    @app.get("/health")
    def health():
        s = app.state.svc
        return {"status": "ok" if s else "degraded", "model": s.version if s else None}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/forecast")
    def forecast(req: ForecastReq):
        s = svc()
        try:
            out = s.forecast(req.target, [i.model_dump() for i in req.items])
        except ValueError as e:
            raise HTTPException(422, str(e))
        for o in out:
            FCS.labels(req.target, o["model"]).inc()
        return {"target": req.target, "horizon_h": s.horizon, "forecasts": out}

    @app.post("/v1/plan")
    def plan(req: ForecastReq):
        try:
            return svc().plan(req.target, [i.model_dump() for i in req.items])
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/v1/feedback")
    def feedback(fb: Feedback):
        try:
            r = svc().feedback(fb.event_id, fb.target, fb.actual, fb.p90, fb.p99)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if r["accepted"]:
            FB.labels(fb.target).inc()
            if fb.actual <= fb.p90:
                FBC.labels(fb.target, "p90").inc()
            if fb.actual <= fb.p99:
                FBC.labels(fb.target, "p99").inc()
        if r["cov90"] is not None:
            ROLL.labels(fb.target, "p90").set(r["cov90"])
            ROLL.labels(fb.target, "p99").set(r["cov99"])
        ALARM.labels(fb.target).set(1 if r["alarm"] else 0)
        return r

    def _artifact(name):
        p = art / name
        if not p.exists():
            raise HTTPException(404, f"{name} not found; run scripts/benchmark.py")
        return JSONResponse(json.loads(p.read_text()))

    @app.get("/v1/dashboard/results")
    def dash_results():
        return _artifact("results.json")

    @app.get("/v1/dashboard/series")
    def dash_series():
        return _artifact("series_sample.json")

    dist = Path(cfg.dashboard_dist)
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app


app = create_app()
