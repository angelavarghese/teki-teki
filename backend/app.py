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
from fastapi.middleware.gzip import GZipMiddleware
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
ROLES = ("compliance_lead", "store_manager", "advisor")


def role_context(request: Request) -> dict:
    role = request.headers.get("X-Role", "compliance_lead")
    if role not in ROLES:
        raise HTTPException(status_code=403, detail="Invalid role")
    actor = request.headers.get("X-Actor", "Compliance lead").strip() or "Compliance lead"
    ctx = {
        "role": role,
        "actor_name": actor,
        "store_id": request.headers.get("X-Store-Id", "").strip(),
        "advisor_id": request.headers.get("X-Advisor-Id", "").strip(),
    }
    if request.url.path != "/api/role-options":
        if role == "store_manager":
            if not ctx["store_id"]:
                raise HTTPException(status_code=403, detail="Store manager requires an assigned store")
            if STATE.get("data") and ctx["store_id"] not in set(STATE["data"].deals["store_id"]):
                raise HTTPException(status_code=403, detail="Unknown assigned store")
        if role == "advisor":
            if not ctx["advisor_id"]:
                raise HTTPException(status_code=403, detail="Advisor requires an assigned advisor")
            if STATE.get("data") and ctx["advisor_id"] not in set(STATE["data"].deals["advisor_id"]):
                raise HTTPException(status_code=403, detail="Unknown assigned advisor")
    return ctx


def _scoped_data(ctx: dict) -> Q.WideAngleData:
    data = _data()
    deals = data.deals
    if ctx["role"] == "store_manager":
        deals = deals[deals["store_id"] == ctx["store_id"]]
    elif ctx["role"] == "advisor":
        deals = deals[deals["advisor_id"] == ctx["advisor_id"]]
    flags = Q.apply_flag_scope(data, data.flags, ctx)
    return Q.WideAngleData(deals=deals, flags=flags)


def _scoped_flag(flag_id: str, ctx: dict) -> dict:
    try:
        flag = _data().flags.loc[_data().flags["flag_id"] == flag_id].iloc[0].to_dict()
    except IndexError:
        raise HTTPException(status_code=404, detail=f"Unknown flag '{flag_id}'.") from None
    try:
        allowed = not Q.apply_flag_scope(_data(), _data().flags[
            _data().flags["flag_id"] == flag_id], ctx).empty
    except QueryError as e:
        raise HTTPException(status_code=403, detail=str(e)) from None
    if not allowed:
        raise HTTPException(status_code=403, detail="Case outside assigned scope")
    return flag


def _scope_decisions(decisions: list[dict], ctx: dict) -> list[dict]:
    out = []
    for decision in decisions:
        try:
            flag = _scoped_flag(decision["flag_id"], ctx)
        except HTTPException as e:
            if e.status_code == 403:
                continue
            raise
        if ctx["role"] == "advisor" and decision["decision"] not in ("coach", "monitor"):
            continue
        out.append(decision)
    return out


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
frontend_origins = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys([
        "http://localhost:5173", "http://127.0.0.1:5173", *frontend_origins,
    ])),
    allow_methods=["*"], allow_headers=["*"])
# Compress JSON responses over 1 KB. Starlette skips text/event-stream, so chat still streams.
app.add_middleware(GZipMiddleware, minimum_size=1000)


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
def health(request: Request):
    ctx = role_context(request)
    d = _scoped_data(ctx)
    return {"status": "ok", "deals": len(d.deals), "flags": len(d.flags),
            "advisors": int(d.deals["advisor_id"].nunique()),
            "stores": int(d.deals["store_id"].nunique())}


@app.get("/api/role-options")
def role_options(request: Request):
    role_context(request)
    d = _data().deals
    return {
        "stores": sorted(d["store_id"].dropna().unique().tolist(),
                         key=lambda value: int(value.rsplit("_", 1)[-1])),
        "advisors": sorted(d["advisor_id"].dropna().unique().tolist(),
                           key=lambda value: int(value.rsplit("_", 1)[-1])),
        "advisor_store": d.drop_duplicates("advisor_id").set_index("advisor_id")["store_id"].to_dict(),
    }


@app.get("/api/flags")
def flags(request: Request, risk_category: str | None = None, store_id: str | None = None,
          entity_id: str | None = None, status: Literal["open", "reviewed"] | None = None,
          limit: int = Query(50, ge=1, le=100)):
    ctx = role_context(request)
    if ctx["role"] == "store_manager":
        if store_id and store_id != ctx["store_id"]:
            raise HTTPException(status_code=403, detail="Store outside assigned scope")
        store_id = ctx["store_id"]
    elif ctx["role"] == "advisor":
        if entity_id and entity_id != ctx["advisor_id"]:
            raise HTTPException(status_code=403, detail="Advisor outside assigned scope")
        entity_id = ctx["advisor_id"]
    reviewed_ids = {d["flag_id"] for d in STATE["log"].list()}
    return Q.list_flags(_data(), risk_category, store_id, entity_id, limit, ctx, status, reviewed_ids)


@app.get("/api/flags/{flag_id}")
def case(flag_id: str, request: Request):
    ctx = role_context(request)
    _scoped_flag(flag_id, ctx)
    result = _call(Q.get_case, _scoped_data(ctx), flag_id)
    result["decisions"] = _scope_decisions(STATE["log"].list(flag_id), ctx)
    return result


@app.get("/api/flags/{flag_id}/deals")
def flag_deals(flag_id: str, request: Request, limit: int = Query(10, ge=1, le=10)):
    ctx = role_context(request)
    _scoped_flag(flag_id, ctx)
    return _call(Q.get_deals, _scoped_data(ctx), flag_id, limit)


@app.get("/api/entities")
def entities(request: Request):
    return Q.list_entities(_scoped_data(role_context(request)))


@app.get("/api/entities/{entity_id}/compare")
def compare(entity_id: str, metric: str, request: Request):
    return _call(Q.compare_to_peers, _scoped_data(role_context(request)), entity_id, metric)


@app.get("/api/entities/{entity_id}/trend")
def trend(entity_id: str, metric: str, request: Request):
    return _call(Q.get_trend, _scoped_data(role_context(request)), entity_id, metric)


@app.get("/api/entities/{entity_id}/breakdown")
def entity_breakdown(entity_id: str, metric: str, by: str, request: Request, product: str | None = None):
    return _call(Q.breakdown, _scoped_data(role_context(request)), entity_id, metric, by, product)


@app.get("/api/heatmap")
def heatmap(request: Request, metric: str = "rate_residual"):
    ctx = role_context(request)
    # The data is fixed after startup, so cache each result. The key includes the role scope,
    # so a store manager or advisor never sees another scope's heatmap.
    key = (metric, ctx["role"], ctx["store_id"], ctx["advisor_id"])
    cache = STATE.setdefault("heatmap_cache", {})
    if key not in cache:
        cache[key] = _call(Q.heatmap, _scoped_data(ctx), metric)
    return cache[key]


@app.get("/api/metrics")
def metrics(request: Request):
    role_context(request)
    return Q.list_metrics()


@app.get("/api/methods/{risk_category}")
def method(risk_category: str, request: Request):
    role_context(request)
    return _call(Q.explain_method, risk_category)


@app.post("/api/flags/{flag_id}/brief")
def flag_brief(flag_id: str, request: Request):
    ctx = role_context(request)
    _scoped_flag(flag_id, ctx)
    return _call(case_brief, _scoped_data(ctx), STATE["llm"], STATE.get("cache"), flag_id, ctx)


@app.get("/api/digest")
def get_digest(request: Request, intro: bool = False):
    """What needs attention in the latest period. intro=true adds an AI-written opening."""
    ctx = role_context(request)
    scoped = _scoped_data(ctx)
    dig = digest(scoped, _scope_decisions(STATE["log"].list(), ctx))
    if intro:
        dig["intro"] = digest_intro(dig, STATE["llm"], STATE.get("cache"), ctx)
    return dig


# ----------------------------------------------------------------------------- decisions
class DecisionIn(BaseModel):
    flag_id: str
    decision: Literal[DECISIONS]  # type: ignore[valid-type]
    note: str = Field("", max_length=500)
    reviewer: str = Field("reviewer", max_length=80)
    source: Literal["ui", "chat"] = "ui"


@app.post("/api/decisions", status_code=201)
def add_decision(body: DecisionIn, request: Request):
    ctx = role_context(request)
    flag = _scoped_flag(body.flag_id, ctx)
    if ctx["role"] == "advisor":
        raise HTTPException(status_code=403, detail="Advisors cannot submit decisions")
    if ctx["role"] == "store_manager" and body.decision not in ("coach", "monitor"):
        raise HTTPException(status_code=403, detail="Store managers may only coach or monitor")
    return STATE["log"].add(body.flag_id, body.decision, body.note, ctx["actor_name"], body.source,
                            ctx["role"], ctx["actor_name"])


@app.get("/api/decisions")
def list_decisions(request: Request, flag_id: str | None = None):
    ctx = role_context(request)
    decisions = STATE["log"].list(flag_id)
    if flag_id:
        _scoped_flag(flag_id, ctx)
    return {"decisions": _scope_decisions(decisions, ctx)}


# ----------------------------------------------------------------------------- chatbot tools
# Exposed for development: lets the frontend and tests call the exact functions the LLM will
# call.
@app.get("/api/tools")
def tools_schema(request: Request):
    role_context(request)
    return {"tools": TOOLS}


class ToolCallIn(BaseModel):
    name: str
    arguments: dict | str = Field(default_factory=dict)


@app.post("/api/tools/run")
def tools_run(body: ToolCallIn, request: Request):
    return run_tool(_data(), body.name, body.arguments, role_context(request))


# ----------------------------------------------------------------------------- chat
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatIn(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    channel: Literal["text", "voice"] = "text"


@app.get("/api/chat/status")
def chat_status(request: Request):
    role_context(request)
    cache = STATE.get("cache")
    return {**STATE["llm"].status(),
            "cache": {"enabled": bool(cache and cache.enabled), "entries": len(cache) if cache else 0}}


@app.post("/api/chat")
def chat(body: ChatIn, request: Request):
    """Server-sent events: one `data: {json}` line per event (see backend/chat.py)."""
    ctx = role_context(request)
    msgs = [m.model_dump() for m in body.messages]

    def stream():
        run = lambda: run_chat(_data(), STATE["llm"], msgs, body.channel, ctx)  # noqa: E731
        cache_channel = f"{body.channel}:{ctx['role']}:{ctx['store_id']}:{ctx['advisor_id']}"
        for event in cached_chat(STATE.get("cache"), run, msgs, cache_channel):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


MAX_AUDIO_BYTES = 8 * 1024 * 1024  # ~4 minutes of browser audio; questions are a few seconds


@app.post("/api/transcribe")
async def transcribe(request: Request):
    """Raw audio body (audio/webm, audio/ogg, audio/mp4, audio/wav) -> {"text"} via Groq Whisper."""
    role_context(request)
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


