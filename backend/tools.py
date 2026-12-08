"""Chatbot tools: schemas (OpenAI function format, accepted by Groq and Gemini's OpenAI-compatible
endpoints) and one dispatcher, `run_tool`.

Design rules
* Tools only READ engine results through wideangle.queries. No free-form queries, no code.
* Every argument is validated here before anything runs; problems come back as
  {"error": "..."} with a message the model can correct from (never an exception).
* `log_decision` does NOT write. It returns a pending action that the UI must confirm; the write
  happens through POST /api/decisions after a human clicks. Nothing is automated against an advisor.
* Schemas avoid `anyOf`/`null` types and nested objects, which some providers' tool calling
  rejects or handles poorly with open models.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from wideangle import queries as Q
from wideangle.queries import BREAKDOWN_DIMS, METHODS, METRICS, QueryError, WideAngleData

from .decisions import DECISIONS

RISK_CATEGORIES = list(METHODS)
MAX_RESULT_CHARS = 12_000  # keep tool results small for free-tier context limits

# ----------------------------------------------------------------------------- argument models
RiskCat = Literal[tuple(RISK_CATEGORIES)]  # type: ignore[valid-type]
Metric = Literal[tuple(METRICS)]  # type: ignore[valid-type]
Dim = Literal[tuple(BREAKDOWN_DIMS)]  # type: ignore[valid-type]


class _Strict(BaseModel):
    model_config = {"extra": "forbid"}


class ListFlagsArgs(_Strict):
    risk_category: RiskCat | None = None
    store_id: str | None = None
    entity_id: str | None = None
    limit: int = Field(5, ge=1, le=20)


class FlagIdArgs(_Strict):
    flag_id: str


class GetDealsArgs(_Strict):
    flag_id: str
    limit: int = Field(5, ge=1, le=10)


class EntityMetricArgs(_Strict):
    entity_id: str
    metric: Metric


class BreakdownArgs(_Strict):
    entity_id: str
    metric: Metric
    by: Dim
    product: str | None = None


class RankArgs(_Strict):
    metric: Metric
    level: Literal["advisor", "store"] = "advisor"
    order: Literal["desc", "asc"] = "desc"
    limit: int = Field(5, ge=1, le=40)
    store_id: str | None = None


class EntityArgs(_Strict):
    entity_id: str


class ExplainArgs(_Strict):
    risk_category: RiskCat


class LogDecisionArgs(_Strict):
    flag_id: str
    decision: Literal[DECISIONS]  # type: ignore[valid-type]
    note: str = Field("", max_length=500)


# ----------------------------------------------------------------------------- schemas
def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_ENTITY = {"type": "string", "description": "Advisor id like 'adv_07' or store id like 'store_3'."}
_FLAG = {"type": "string", "description": "A flag_id exactly as returned by list_flags."}
_METRIC = {"type": "string", "enum": list(METRICS),
           "description": "; ".join(f"{k}: {v['label']}" for k, v in METRICS.items())}

TOOLS: list[dict] = [
    _fn("get_overview",
        "Size of the data and the big picture: number of deals, stores, advisors, months, "
        "products and customer segments; deals and flags per store; flag counts by kind; "
        "group-wide averages. Use for 'how many...' and general questions about the data.",
        {}, []),
    _fn("rank_entities",
        "Rank advisors (or stores) by a metric: 'who has the highest rate markup', 'lowest "
        "attach rate in store_2', 'top 5 advisors by cancellations'. Raw metrics are not adjusted "
        "for customer mix; prefer attach_oe, price_residual or rate_residual to judge fairness.",
        {"metric": _METRIC,
         "level": {"type": "string", "enum": ["advisor", "store"],
                   "description": "Rank advisors (default) or stores."},
         "order": {"type": "string", "enum": ["desc", "asc"],
                   "description": "desc = highest first (default), asc = lowest first."},
         "limit": {"type": "integer", "description": "How many to return (1-40, default 5)."},
         "store_id": {"type": "string", "description": "Optional: only advisors in this store."}},
        ["metric"]),
    _fn("get_profile",
        "One advisor or store at a glance: deals, months, open flags, and key metrics with the "
        "peer median and percentile. For a store, also its advisors. Use for 'tell me about "
        "advisor 12' or 'how is store_2 doing'.",
        {"entity_id": _ENTITY}, ["entity_id"]),
    _fn("list_flags",
        "List flagged patterns, most severe first. Use this first for questions like 'what should "
        "I look at' or 'is anything wrong in store_2'. Every flag needs human review; none is a "
        "conclusion.",
        {"risk_category": {"type": "string", "enum": RISK_CATEGORIES,
                           "description": "Only flags of this kind."},
         "store_id": {"type": "string", "description": "Only flags in this store, e.g. 'store_3'."},
         "entity_id": _ENTITY,
         "limit": {"type": "integer", "description": "How many flags (1-20, default 5)."}},
        []),
    _fn("get_case",
        "Full evidence for one flag: the flag's numbers, how the advisor or store compares with "
        "peers, the monthly trend, a breakdown, and how it was detected. Use for 'why was X "
        "flagged?'.",
        {"flag_id": _FLAG}, ["flag_id"]),
    _fn("compare_to_peers",
        "Compare one advisor with all other advisors (or one store with other stores) on a metric: "
        "value, peer median, peer interquartile range, percentile, sample size.",
        {"entity_id": _ENTITY, "metric": _METRIC}, ["entity_id", "metric"]),
    _fn("get_trend",
        "Monthly values of a metric for an advisor or store, next to the peer median per month, "
        "plus the detected onset month if there is one. Use for 'when did this start?'.",
        {"entity_id": _ENTITY, "metric": _METRIC}, ["entity_id", "metric"]),
    _fn("breakdown",
        "Split a metric for an advisor or store by one dimension (for example by customer segment, "
        "credit tier or age band), next to everyone else's value. Groups with fewer than 5 deals "
        "are hidden. 'advisor_id' only works for a store.",
        {"entity_id": _ENTITY, "metric": _METRIC,
         "by": {"type": "string", "enum": BREAKDOWN_DIMS},
         "product": {"type": "string",
                     "enum": ["VSC", "GAP", "MAINT", "TIRE_WHEEL", "PAINT", "KEY"],
                     "description": "Optional: only deals for this product."}},
        ["entity_id", "metric", "by"]),
    _fn("get_deals",
        "Example deals behind a flag (up to 10), so a reviewer can look at real cases.",
        {"flag_id": _FLAG,
         "limit": {"type": "integer", "description": "How many deals (1-10, default 5)."}},
        ["flag_id"]),
    _fn("explain_method",
        "Plain-language explanation of how a kind of risk is detected and what the thresholds are.",
        {"risk_category": {"type": "string", "enum": RISK_CATEGORIES}}, ["risk_category"]),
    _fn("log_decision",
        "Propose recording a reviewer's decision on a flag. This does NOT save anything: the user "
        "must confirm in the app. Only call this when the user clearly asks to record a decision.",
        {"flag_id": _FLAG,
         "decision": {"type": "string", "enum": list(DECISIONS),
                      "description": "escalate = send to compliance review; coach = coaching "
                                     "conversation; monitor = watch next month; dismiss = no "
                                     "action, with a reason in the note."},
         "note": {"type": "string", "description": "Short reason, in the user's words."}},
        ["flag_id", "decision"]),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


# ----------------------------------------------------------------------------- dispatcher
def _compact_case(data: WideAngleData, flag_id: str) -> dict:
    case = Q.get_case(data, flag_id)
    case.pop("example_deals", None)  # available through get_deals; keeps the result small
    keep = ["flag_id", "risk_category", "entity_id", "store_id", "segment", "product", "metric",
            "value", "baseline", "effect_size", "effect_unit", "threshold", "strength", "n",
            "q_value", "onset_month", "summary"]
    case["flag"] = {k: case["flag"].get(k) for k in keep}
    return case


def run_tool(data: WideAngleData, name: str, arguments: Any, ctx: dict | None = None) -> dict:
    """Run a tool by name. `arguments` may be a dict or a JSON string (as LLMs send it).
    Always returns a dict; problems come back as {"error": ...}."""
    if name not in TOOL_NAMES:
        return {"error": f"Unknown tool '{name}'. Available tools: {', '.join(TOOL_NAMES)}."}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return {"error": "Arguments were not valid JSON. Send a JSON object."}
    if not isinstance(arguments, dict):
        return {"error": "Arguments must be a JSON object."}
    # Open models sometimes send null or "" for optional fields; drop them.
    arguments = {k: v for k, v in arguments.items() if v not in (None, "")}
    ctx = ctx or Q.scope_context()
    for k in ("entity_id", "store_id"):  # 'advisor 7' / 'adv_7' -> 'adv_07'
        if isinstance(arguments.get(k), (str, int)):
            arguments[k] = Q.normalize_entity_id(data, arguments[k])

    if ctx["role"] == "store_manager":
        if not ctx.get("store_id"):
            return {"error": "Store manager requires an assigned store."}
        if arguments.get("store_id") not in (None, ctx["store_id"]):
            return {"error": "Store outside assigned scope."}
        if arguments.get("entity_id") and arguments["entity_id"] != ctx["store_id"]:
            if arguments["entity_id"] not in set(data.deals.loc[
                    data.deals["store_id"] == ctx["store_id"], "advisor_id"]):
                return {"error": "Entity outside assigned store scope."}
        scoped_deals = data.deals[data.deals["store_id"] == ctx["store_id"]]
    elif ctx["role"] == "advisor":
        if not ctx.get("advisor_id"):
            return {"error": "Advisor requires an assigned advisor."}
        if arguments.get("entity_id") not in (None, ctx["advisor_id"]):
            return {"error": "Entity outside assigned advisor scope."}
        if arguments.get("store_id"):
            return {"error": "Store queries are unavailable to advisors."}
        scoped_deals = data.deals[data.deals["advisor_id"] == ctx["advisor_id"]]
    else:
        scoped_deals = data.deals
    scoped_flags = Q.apply_flag_scope(data, data.flags, ctx)
    scoped_data = WideAngleData(deals=scoped_deals, flags=scoped_flags)

    try:
        if name == "get_overview":
            if arguments:
                return {"error": "get_overview takes no arguments."}
            result = Q.get_overview(scoped_data)
        elif name == "rank_entities":
            a = RankArgs(**arguments)
            if ctx["role"] == "store_manager":
                if a.level == "store":
                    return {"error": "Store managers may rank advisors within their assigned store."}
                a.store_id = ctx["store_id"]
            if ctx["role"] == "advisor":
                return {"error": "Advisor ranking is not available."}
            result = Q.rank_entities(scoped_data, a.metric, a.level, a.order, a.limit, a.store_id)
        elif name == "get_profile":
            result = Q.get_profile(scoped_data, EntityArgs(**arguments).entity_id)
        elif name == "list_flags":
            a = ListFlagsArgs(**arguments)
            result = Q.list_flags(data, a.risk_category, a.store_id, a.entity_id, a.limit, ctx)
        elif name == "get_case":
            result = _compact_case(scoped_data, FlagIdArgs(**arguments).flag_id)
        elif name == "compare_to_peers":
            a = EntityMetricArgs(**arguments)
            result = Q.compare_to_peers(scoped_data, a.entity_id, a.metric)
        elif name == "get_trend":
            a = EntityMetricArgs(**arguments)
            result = Q.get_trend(scoped_data, a.entity_id, a.metric)
        elif name == "breakdown":
            a = BreakdownArgs(**arguments)
            result = Q.breakdown(scoped_data, a.entity_id, a.metric, a.by, a.product)
        elif name == "get_deals":
            a = GetDealsArgs(**arguments)
            result = Q.get_deals(scoped_data, a.flag_id, a.limit)
        elif name == "explain_method":
            result = Q.explain_method(ExplainArgs(**arguments).risk_category)
        else:  # log_decision
            a = LogDecisionArgs(**arguments)
            flag = Q._flag_row(scoped_data, a.flag_id)
            if ctx["role"] == "advisor":
                return {"error": "Advisors cannot submit decisions."}
            if ctx["role"] == "store_manager" and a.decision not in ("coach", "monitor"):
                return {"error": "Store managers may only coach or monitor."}
            result = {"status": "needs_confirmation",
                      "pending_decision": {"flag_id": a.flag_id, "decision": a.decision,
                                           "note": a.note},
                      "message": "Nothing is saved yet. Ask the user to confirm in the app."}
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}"
                             for err in e.errors())
        return {"error": f"Invalid arguments for {name}: {problems}"}
    except QueryError as e:
        return {"error": str(e)}

    text = json.dumps(result)
    if len(text) > MAX_RESULT_CHARS:
        return {"error": f"Result too large ({len(text)} chars). Narrow the request, for example "
                         "with a lower limit or a product filter."}
    return result
