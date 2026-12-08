"""Wide Angle REST API.

Run:   uvicorn backend.app:app --reload        (from the project root)
Docs:  http://127.0.0.1:8000/docs              (interactive, auto-generated)

Engine outputs (outputs/flags.csv, outputs/scored_deals.csv) are loaded once at startup; if they
don't exist the engine is run first. Set WIDEANGLE_OUT_DIR / WIDEANGLE_DB to override paths.
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from wideangle import config as C
from wideangle import queries as Q
from wideangle.queries import QueryError

from .briefs import case_brief, digest, digest_intro
from .chat import run_chat
from .chat_cache import ChatCache, cached_chat, fingerprint
from .decisions import DECISIONS, DecisionLog
from .llm_client import LLMClient, LLMUnavailable
from .tools import TOOLS, run_tool

STATE: dict = {}


def _paths() -> tuple[Path, str]:
    out_dir = Path(os.environ.get("WIDEANGLE_OUT_DIR", C.DEFAULT_OUT_DIR))
    db = os.environ.get("WIDEANGLE_DB", str(out_dir / "decisions.sqlite"))
    return out_dir, db


@asynccontextmanager
async def lifespan(app: FastAPI):
    out_dir, db = _paths()
    STATE["data"] = Q.WideAngleData.load(out_dir)
    STATE["log"] = DecisionLog(db)
    STATE.setdefault("llm", LLMClient.from_env())
    STATE.setdefault("cache", ChatCache(out_dir / "chat_cache.json", fingerprint(STATE["data"])))
    yield
    STATE.clear()


app = FastAPI(title="Wide Angle API", version="0.2.0", lifespan=lifespan,
              description="Pattern-level F&I compliance screening. Flags are for human review.")
app.add_middleware(  # Vite dev server
    CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"])


def _data() -> Q.WideAngleData:
    return STATE["data"]


def _call(fn, *args, **kwargs):
    """Turn QueryError into 404 (unknown id) or 400 (bad parameter)."""
    try:
        return fn(*args, **kwargs)
    except QueryError as e:
        status = 404 if str(e).startswith(("Unknown flag", "Unknown advisor")) else 400
        raise HTTPException(status_code=status, detail=str(e)) from None


# ----------------------------------------------------------------------------- read endpoints
@app.get("/api/health")
def health():
    d = _data()
    return {"status": "ok", "deals": len(d.deals), "flags": len(d.flags),
            "advisors": int(d.deals["advisor_id"].nunique()),
            "stores": int(d.deals["store_id"].nunique())}


@app.get("/api/flags")
def flags(request: Request, risk_category: str | None = None, store_id: str | None = None,
          entity_id: str | None = None, limit: int = Query(50, ge=1, le=50)):
    ctx = role_context(request)
    if ctx["role"] == "store_manager":
        store_id = ctx["store_id"]
    elif ctx["role"] == "advisor":
        entity_id = ctx["advisor_id"]
    return Q.list_flags(_data(), risk_category, store_id, entity_id, limit, ctx)


@app.get("/api/flags/{flag_id}")
def case(flag_id: str):
    result = _call(Q.get_case, _data(), flag_id)
    result["decisions"] = STATE["log"].list(flag_id)
    return result


@app.get("/api/flags/{flag_id}/deals")
def flag_deals(flag_id: str, limit: int = Query(10, ge=1, le=10)):
    return _call(Q.get_deals, _data(), flag_id, limit)


@app.get("/api/entities")
def entities():
    return Q.list_entities(_data())


@app.get("/api/entities/{entity_id}/compare")
def compare(entity_id: str, metric: str):
    return _call(Q.compare_to_peers, _data(), entity_id, metric)


@app.get("/api/entities/{entity_id}/trend")
def trend(entity_id: str, metric: str):
    return _call(Q.get_trend, _data(), entity_id, metric)


@app.get("/api/entities/{entity_id}/breakdown")
def entity_breakdown(entity_id: str, metric: str, by: str, product: str | None = None):
    return _call(Q.breakdown, _data(), entity_id, metric, by, product)


@app.get("/api/heatmap")
def heatmap(metric: str = "rate_residual"):
    return _call(Q.heatmap, _data(), metric)


@app.get("/api/metrics")
def metrics():
    return Q.list_metrics()


@app.get("/api/methods/{risk_category}")
def method(risk_category: str):
    return _call(Q.explain_method, risk_category)


@app.post("/api/flags/{flag_id}/brief")
def flag_brief(flag_id: str):
    """A short written brief for compliance (LLM over the computed evidence; template fallback)."""
    return _call(case_brief, _data(), STATE["llm"], STATE.get("cache"), flag_id)


@app.get("/api/digest")
def get_digest(intro: bool = False):
    """What needs attention in the latest period. intro=true adds an AI-written opening."""
    dig = digest(_data(), STATE["log"].list())
    if intro:
        dig["intro"] = digest_intro(dig, STATE["llm"], STATE.get("cache"))
    return dig


# ----------------------------------------------------------------------------- decisions
class DecisionIn(BaseModel):
    flag_id: str
    decision: Literal[DECISIONS]  # type: ignore[valid-type]
    note: str = Field("", max_length=500)
    reviewer: str = Field("reviewer", max_length=80)
    source: Literal["ui", "chat"] = "ui"


@app.post("/api/decisions", status_code=201)
def add_decision(body: DecisionIn):
    _call(Q.get_deals, _data(), body.flag_id, 1)  # 404 if the flag doesn't exist
    return STATE["log"].add(body.flag_id, body.decision, body.note, body.reviewer, body.source)


@app.get("/api/decisions")
def list_decisions(flag_id: str | None = None):
    return {"decisions": STATE["log"].list(flag_id)}


# ----------------------------------------------------------------------------- chatbot tools
# Exposed for development: lets the frontend and tests call the exact functions the LLM will
# call.
@app.get("/api/tools")
def tools_schema():
    return {"tools": TOOLS}


class ToolCallIn(BaseModel):
    name: str
    arguments: dict | str = Field(default_factory=dict)


@app.post("/api/tools/run")
def tools_run(body: ToolCallIn):
    return run_tool(_data(), body.name, body.arguments)


# ----------------------------------------------------------------------------- chat
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatIn(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    channel: Literal["text", "voice"] = "text"


@app.get("/api/chat/status")
def chat_status():
    cache = STATE.get("cache")
    return {**STATE["llm"].status(),
            "cache": {"enabled": bool(cache and cache.enabled), "entries": len(cache) if cache else 0}}


@app.post("/api/chat")
def chat(body: ChatIn):
    """Server-sent events: one `data: {json}` line per event (see backend/chat.py)."""
    msgs = [m.model_dump() for m in body.messages]

    def stream():
        run = lambda: run_chat(_data(), STATE["llm"], msgs, body.channel)  # noqa: E731
        for event in cached_chat(STATE.get("cache"), run, msgs, body.channel):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


MAX_AUDIO_BYTES = 8 * 1024 * 1024  # ~4 minutes of browser audio; questions are a few seconds


@app.post("/api/transcribe")
async def transcribe(request: Request):
    """Raw audio body (audio/webm, audio/ogg, audio/mp4, audio/wav) -> {"text"} via Groq Whisper."""
    audio = await request.body()
    if not audio:
        raise HTTPException(400, "Empty recording.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Recording too long. Keep questions under a minute.")
    ctype = request.headers.get("content-type", "audio/webm").split(";")[0]
    ext = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4", "audio/mpeg": "mp3",
           "audio/wav": "wav", "audio/x-wav": "wav"}.get(ctype, "webm")
    try:
        text = STATE["llm"].transcribe(audio, f"question.{ext}")
    except LLMUnavailable as e:
        raise HTTPException(503, str(e)) from None
    return {"text": text}


ROLES = ("compliance_lead", "store_manager", "advisor")


def role_context(request: Request) -> dict:
    role = request.headers.get("X-Role", "compliance_lead")
    if role not in ROLES:
        raise HTTPException(status_code=403, detail="Invalid role")
    return {
        "role": role,
        "actor_name": request.headers.get("X-Actor", "Compliance lead").strip() or "Compliance lead",
        "store_id": request.headers.get("X-Store-Id", "").strip(),
        "advisor_id": request.headers.get("X-Advisor-Id", "").strip(),
    }


def enforce_scope(ctx: dict, flag: dict | None = None, decision: dict | None = None):
    if ctx["role"] == "store_manager":
        store_id = ctx["store_id"]
        if not store_id:
            raise HTTPException(status_code=403, detail="Store manager requires an assigned store")
        if flag and flag.get("store_id") not in (store_id, None):
            raise HTTPException(status_code=403, detail="Case outside assigned store")
        if decision and decision.get("store_id") not in (store_id, None):
            raise HTTPException(status_code=403, detail="Decision outside assigned store")
    elif ctx["role"] == "advisor":
        advisor_id = ctx["advisor_id"]
        if not advisor_id:
            raise HTTPException(status_code=403, detail="Advisor requires an assigned advisor")
        if flag and flag.get("entity_id") not in (advisor_id, None):
            raise HTTPException(status_code=403, detail="Case outside assigned advisor")
        if decision and decision.get("advisor_id") not in (advisor_id, None):
            raise HTTPException(status_code=403, detail="Decision outside assigned advisor")
