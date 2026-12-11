"""FastAPI app: JSON API under /api, dashboard at /."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .agent import agent_llm_info, run_shopping_agent
from .audit import Ledger
from .db import Database
from .intent import intent_backend_info
from .rail import MockPaymentRail, PaymentError
from .risk_model import get_risk_model
from .schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AuditEntry,
    DecisionIn,
    Mandate,
    MandateCreate,
    MandateSummary,
    ProposalCreate,
    ProposalRecord,
    Stats,
    Status,
    VerifyResult,
)
from .service import Conflict, GuardService, NotFound
from .simulator import scenarios

STATIC_DIR = Path(__file__).parent / "static"


def _flag(value: Optional[bool], env: str, default: str) -> bool:
    if value is not None:
        return value
    return os.getenv(env, default).lower() in ("1", "true", "yes")


def seed_demo(service: GuardService) -> None:
    service.create_mandate(MandateCreate(
        title="NYC client trip hotel", user_id="alex", category="hotel", max_total=450,
        allowed_merchants=["The Langham", "Marriott Marquis"], party_size=1,
        auto_approve_under=250, expires_in_minutes=60 * 24 * 7,
    ))
    service.create_mandate(MandateCreate(
        title="Team dinner on Friday", user_id="alex", category="dining", max_total=200,
        allowed_merchants=["Trattoria Rosa", "Osteria Blu"], party_size=4,
        auto_approve_under=120, expires_in_minutes=60 * 24 * 7,
    ))


def create_app(db_path: Optional[str] = None, demo_mode: Optional[bool] = None,
               seed: Optional[bool] = None, clock: Callable[[], float] = time.time) -> FastAPI:
    # Warm up ML risk scorer and optional ONNX intent embedder outside DB write locks
    get_risk_model()
    intent_backend_info()

    db = Database(db_path or os.getenv("DB_PATH", "data/agent_guard.db"))
    service = GuardService(db, Ledger(db, clock), MockPaymentRail(), clock)
    demo = _flag(demo_mode, "DEMO_MODE", "1")
    if _flag(seed, "SEED_DEMO", "1") and db.count_mandates() == 0:
        seed_demo(service)

    app = FastAPI(title="Agent Guard", version="1.1.0",
                  description="Trust layer & ML risk guardrails for AI shopping agents.")
    app.state.service = service

    @app.exception_handler(NotFound)
    async def _nf(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(Conflict)
    async def _cf(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(PaymentError)
    async def _pe(_, exc):
        return JSONResponse({"detail": f"Payment failed: {exc}"}, status_code=502)

    # ---- meta -------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/config")
    def config():
        return {"demo_mode": demo}

    @app.get("/api/model")
    def model_info():
        return {
            **get_risk_model().metadata(),
            "hf_models": {
                "intent_embeddings": intent_backend_info(),
                "agent_planner": agent_llm_info(),
            },
        }

    # ---- mandates ---------------------------------------------------------
    @app.post("/api/mandates", response_model=Mandate, status_code=201)
    def create_mandate(body: MandateCreate):
        return service.create_mandate(body)

    @app.get("/api/mandates", response_model=list[MandateSummary])
    def list_mandates():
        return service.list_summaries()

    @app.get("/api/mandates/{mandate_id}", response_model=MandateSummary)
    def get_mandate(mandate_id: str):
        return service.summary(mandate_id)

    # ---- proposals --------------------------------------------------------
    @app.post("/api/mandates/{mandate_id}/proposals", response_model=ProposalRecord, status_code=201)
    def submit(mandate_id: str, body: ProposalCreate):
        return service.submit(mandate_id, body)

    @app.get("/api/mandates/{mandate_id}/proposals", response_model=list[ProposalRecord])
    def list_proposals(mandate_id: str, status: Optional[Status] = None,
                       limit: int = Query(100, ge=1, le=500)):
        return service.list_proposals(mandate_id, status.value if status else None, limit)

    @app.post("/api/mandates/{mandate_id}/simulate", response_model=list[ProposalRecord], status_code=201)
    def simulate(mandate_id: str):
        m = service.get_mandate(mandate_id)
        return [service.submit(mandate_id, s) for s in scenarios(m)]

    @app.post("/api/mandates/{mandate_id}/agent-run", response_model=AgentRunResponse, status_code=201)
    def agent_run(mandate_id: str, body: AgentRunRequest = AgentRunRequest()):
        return run_shopping_agent(service, mandate_id, profile=body.profile, use_llm=body.use_llm)

    @app.post("/api/proposals/{proposal_id}/decision", response_model=ProposalRecord)
    def decide(proposal_id: str, body: DecisionIn):
        return service.decide(proposal_id, body)

    @app.get("/api/stats", response_model=Stats)
    def stats(mandate_id: Optional[str] = None):
        return service.stats(mandate_id)

    # ---- audit ledger -----------------------------------------------------
    @app.get("/api/audit", response_model=list[AuditEntry])
    def audit(limit: int = Query(100, ge=1, le=1000)):
        rows = db.audit_rows(limit=limit, newest_first=True)
        return [AuditEntry(**{**r, "event": json.loads(r["event"])}) for r in rows]

    @app.get("/api/audit/verify", response_model=VerifyResult)
    @app.get("/audit/verify", response_model=VerifyResult, include_in_schema=False)
    def verify():
        return service.ledger.verify()

    # ---- demo tools (disable with DEMO_MODE=0) ------------------------------
    if demo:
        @app.post("/api/demo/tamper")
        def tamper():
            return {"edited_entry": service.tamper()}

        @app.post("/api/demo/reset", status_code=204)
        def reset():
            db.reset()
            if _flag(seed, "SEED_DEMO", "1"):
                seed_demo(service)

    # ---- dashboard --------------------------------------------------------
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
