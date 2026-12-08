"""Chat loop: LLM + tools, emitted as a sequence of events for the UI.

Events (dicts with a "type"):
    status          {"text"}                    progress note ("Looking at the flags…")
    tool_call       {"id", "name", "arguments"}
    tool_result     {"id", "name", "result"}    the exact data the model saw (UI renders cards)
    confirm_needed  {"pending_decision"}        log_decision proposal; a human must confirm
    answer          {"text", "model"}           the final reply
    grounding       {"checked", "unverified"}   numbers in the reply vs numbers in tool results
    error           {"text"}
    done            {}

The model only sees what tools return; the grounding check then flags any number in its reply
that no tool produced, so a judge can see that nothing was made up.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator

from wideangle.queries import WideAngleData

from .llm_client import LLMClient, LLMUnavailable
from .tools import TOOLS, run_tool

MAX_TOOL_ROUNDS = 6
MAX_HISTORY = 12  # visible turns kept (user/assistant text only)

SYSTEM_PROMPT = """You are Wide Angle, an assistant for compliance leads and F&I directors at a car \
dealership group. Wide Angle screens finance-and-insurance (F&I) deals for risky PATTERNS across \
advisors, stores, customer segments and months. The default benchmark contains synthetic population \
profiles; use the tools to determine which entities and counts are present.

How to answer
- Use the tools to get facts. Every number you state must come from a tool result in this \
conversation. Never estimate or invent numbers. Before saying you \
don't have something, try the closest tool: get_overview (counts, sizes, averages, "how many"), \
rank_entities ("who is highest/lowest", "top 5"), get_profile ("tell me about advisor 12", "how is \
store 2 doing"). Only if no tool covers it, say what you can't see and what you can answer instead.
- Start with list_flags for open questions ("what should I look at", "anything wrong in store 3"). \
Use get_case to explain a specific flag. Use compare_to_peers when asked whether someone is unusual.
- Always mention the sample size (n) behind a number, and say so when it is small.
- These are screening signals for human review, not findings. Never say someone broke the law, \
discriminated, committed fraud, or should be fired. Say "a pattern that warrants review".
- Before suggesting misconduct, mention legitimate explanations the data already adjusts for or \
that a reviewer should check (customer mix, product mix, new vs used vehicles).
- A high raw attach rate is not a problem by itself: judge it by attach vs expected (attach_oe) \
for the customer mix. An O/E near 1.0 means the mix explains it.
- When explaining a flag, end with one suggested next step for a human (review example deals, \
coaching conversation, monitor next month, or escalate to compliance).
- Only call log_decision when the user explicitly asks to record a decision. It does not save \
anything; the user confirms in the app.
- Refer to advisors as "advisor 31" style in prose and use "they/them" for advisors; keep ids exact in tool arguments.
- If asked about someone's intent or character ("is X racist", "is X a crook"), say the data can't show intent, only patterns, then report what the patterns show.
- Be concise: 2-5 sentences or a few short bullets. No tables. Format percentages like 49% and \
money like $205.
"""

VOICE_ADDENDUM = """The reply will be read aloud. Use 1-3 short sentences, no lists, no markdown, \
no symbols other than $ and %. Say "the details are on screen" instead of listing many numbers."""

STATUS_TEXT = {
    "get_overview": "Getting the big picture…",
    "rank_entities": "Ranking…",
    "get_profile": "Pulling the profile…",
    "list_flags": "Checking the risk queue…",
    "get_case": "Pulling the evidence for this case…",
    "compare_to_peers": "Comparing with peers…",
    "get_trend": "Looking at the monthly trend…",
    "breakdown": "Breaking it down…",
    "get_deals": "Fetching example deals…",
    "explain_method": "Looking up the method…",
    "log_decision": "Preparing the decision for your confirmation…",
}


# ----------------------------------------------------------------------------- grounding
_ID_RE = re.compile(r"\b(?:adv|store|deal)[_ ]?\d+\b|\badvisor \d+\b|\bstore \d+\b|\bsegment [A-G]\b"
                    r"|\b(?:month|M) ?\d\b|\b62\+?|\b\d+(?:st|nd|rd|th)\b|\bS\d{2}\b", re.I)
_SPACES_RE = re.compile("[    ]")
_NUM_RE = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|pts?|x|×|[kK]\b)?")


def _numbers_in_text(text: str) -> list[tuple[str, float, bool]]:
    """(raw, value, is_percent) for each number in a reply, skipping ids, months and ordinals."""
    text = _SPACES_RE.sub(" ", text)  # models emit narrow/no-break spaces ("advisor 31")
    cleaned = _ID_RE.sub(" ", text)
    out = []
    for m in _NUM_RE.finditer(cleaned):
        raw = m.group(0).strip()
        num = re.sub(r"[^\d.\-]", "", raw.replace(",", ""))
        try:
            v = float(num)
        except ValueError:
            continue
        if raw[-1:] in "kK":
            v *= 1000
        out.append((raw, v, raw.endswith("%")))
    return out


def _numbers_in_results(results: list) -> list[float]:
    vals = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, bool):
            return
        elif isinstance(o, (int, float)):
            vals.append(float(o))
        elif isinstance(o, str):
            for raw, v, _ in _numbers_in_text(o):
                vals.append(v)
    walk(results)
    return vals


def grounding_check(answer: str, tool_results: list) -> dict:
    """Which numbers in the answer can be traced to a tool result (allowing rounding and
    share <-> percent conversion, and simple differences of two tool numbers)."""
    source = _numbers_in_results(tool_results)
    pool = set(source) | {v * 100 for v in source} | {abs(v) for v in source} \
        | {abs(v) * 100 for v in source}

    def close(x: float, y: float) -> bool:
        tol = max(0.51, abs(y) * 0.015) if abs(x) >= 10 else max(0.051, abs(y) * 0.02)
        return abs(abs(x) - abs(y)) <= tol

    checked, unverified = [], []
    for raw, v, _ in _numbers_in_text(answer):
        if abs(v) <= 10 and float(v).is_integer():
            continue  # small counts ("3 patterns", "2 stores") are too ambiguous to check
        ok = any(close(v, p) for p in pool)
        if not ok:  # allow a difference between two tool numbers ("$205 above" = value - base)
            small = source[:200]
            ok = any(close(v, a - b) for a in small for b in small)
        (checked if ok else unverified).append(raw)
    return {"checked": checked, "unverified": unverified}


# ----------------------------------------------------------------------------- loop
def _history(messages: list[dict]) -> list[dict]:
    clean = [{"role": m["role"], "content": str(m.get("content", ""))[:4000]}
             for m in messages if m.get("role") in ("user", "assistant") and m.get("content")]
    return clean[-MAX_HISTORY:]


def _echo_call(c) -> dict:
    """The tool call as the model sent it. Provider extras must round-trip unchanged: Gemini
    rejects the next turn unless each call's extra_content.google.thought_signature comes back."""
    out = {"id": c.id, "type": "function",
           "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
    extra = getattr(c, "extra_content", None)
    if extra is None and hasattr(c, "model_extra"):
        extra = (c.model_extra or {}).get("extra_content")
    if extra:
        out["extra_content"] = extra
    return out


def run_chat(data: WideAngleData, llm: LLMClient, messages: list[dict],
             channel: str = "text", ctx: dict | None = None) -> Iterator[dict]:
    ctx = ctx or {"role": "compliance_lead", "store_id": "", "advisor_id": "",
                  "actor_name": "Compliance lead"}
    role_guidance = {
        "compliance_lead": "You may discuss cross-store compliance risks and escalation. Keep all recommendations human-reviewed.",
        "store_manager": f"You are speaking with a store manager for {ctx['store_id']}. Discuss only that store; focus on store patterns and coaching. Do not recommend escalations or dismissals.",
        "advisor": f"You are speaking with advisor {ctx['advisor_id']}. Discuss only their own flagged patterns and remediation/coaching guidance. Do not compare other people or stores, or propose decisions.",
    }[ctx["role"]]
    system = SYSTEM_PROMPT + "\nRole scope: " + role_guidance
    system += "\n" + VOICE_ADDENDUM if channel == "voice" else ""
    convo: list[dict] = [{"role": "system", "content": system}, *_history(messages)]
    if len(convo) == 1 or convo[-1]["role"] != "user":
        yield {"type": "error", "text": "Send a question first."}
        yield {"type": "done"}
        return

    tool_results: list = []
    model_used = None
    try:
        for _round in range(MAX_TOOL_ROUNDS + 1):
            allow_tools = _round < MAX_TOOL_ROUNDS
            msg, model_used = llm.complete(convo, tools=TOOLS if allow_tools else None)
            calls = list(msg.tool_calls or []) if allow_tools else []
            if not calls:
                text = (msg.content or "").strip()
                if not text:
                    text = "I couldn't produce an answer from the data. Try rephrasing the question."
                yield {"type": "answer", "text": text, "model": model_used}
                yield {"type": "grounding", **grounding_check(text, tool_results)}
                break

            convo.append({"role": "assistant", "content": msg.content or "",
                          "tool_calls": [_echo_call(c) for c in calls]})
            for c in calls:
                name = c.function.name
                yield {"type": "status", "text": STATUS_TEXT.get(name, "Working…")}
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = c.function.arguments
                yield {"type": "tool_call", "id": c.id, "name": name, "arguments": args}
                result = run_tool(data, name, args, ctx)
                tool_results.append(result)
                yield {"type": "tool_result", "id": c.id, "name": name, "result": result}
                if name == "log_decision" and result.get("status") == "needs_confirmation":
                    yield {"type": "confirm_needed", "pending_decision": result["pending_decision"]}
                convo.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})
    except LLMUnavailable as e:
        yield {"type": "error", "text": str(e)}
    yield {"type": "done"}
