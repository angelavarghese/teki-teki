"""Two written outputs built on the engine's numbers:

* case_brief:  "Summarize this case": a short brief a reviewer can paste into an email to
  compliance. One LLM call over data fetched up front (no tool loop, so it is fast), grounded
  like chat answers, and cached. Without an AI key it falls back to a template brief.
* digest:      the "what needs attention" summary for the latest period: new problems, the top
  unreviewed flags, what's been decided, and advisors to watch before they cross a threshold.
  Built deterministically; an optional LLM intro paragraph is grounded and cached too.
"""
from __future__ import annotations

import hashlib
import json
import math

from wideangle import queries as Q
from wideangle.queries import WideAngleData

from .chat import grounding_check
from .chat_cache import ChatCache
from .llm_client import LLMClient, LLMUnavailable

NEXT_STEP = {
    "new_problem_recent_onset": "Review deals from the onset month and ask what changed then.",
    "rate_markup_gap": "Escalate to compliance for a fair-lending review of the example deals.",
    "useless_product": "Review the low-LTV GAP deals and hold a coaching conversation on suitability.",
    "payment_packing": "Escalate to compliance and review the store's menu and payment process.",
    "store_wide_problem": "Review store incentives and process with the store's F&I manager.",
    "pressure_selling": "Listen to recorded presentations and review the cancelled deals.",
    "skipped_menu": "Coaching conversation on presenting the full menu; monitor next month.",
    "menu_not_recorded": "Ask the advisor for the signed paper menus; if they are on file, dismiss with that reason.",
    "overcharging_everyone": "Review pricing on the example deals against the rate sheet.",
    "price_discrimination": "Escalate for a fair-pricing review; the sample is small, so check each deal.",
    "unknown_pattern": "Review the sample deals to name the pattern, then decide.",
    "high_attach_vs_expected": "Review example deals for customer fit; monitor next month.",
    "store_drift": "Ask the store what changed in the onset month (price sheet, process, incentives).",
}

BRIEF_PROMPT = """You write short case briefs for a compliance lead at a car dealership group. \
You get the computed evidence for one flagged pattern as JSON. Write the brief using ONLY numbers \
in that JSON; never estimate. Quote numbers as given (shares like 0.49 as 49%).

Format (plain text, no headings other than these three labels, at most 110 words):
**What the data shows:** 2 sentences with the key numbers and the sample size (n).
**Check before concluding:** 1-2 short bullets of legitimate explanations a reviewer should rule out.
**Suggested next step:** 1 sentence.

This is a screening signal for human review, not a finding: never say anyone broke the law, \
discriminated or committed fraud. Use the exact entity label provided in the evidence; never infer \
or substitute an advisor ID. Use they/them for advisors."""

DIGEST_PROMPT = """You write the 2-3 sentence opening of a weekly compliance digest for a car \
dealership group. You get the digest as JSON. Say what most needs attention and why, using ONLY \
numbers in the JSON (shares like 0.49 as 49%; never quote flag ids, ranks or scores). Plain \
sentences, no lists, no headings, at most 70 words. These are patterns for human review, not \
findings: do not speculate about motive or intent (no "manipulation", "fraud", "deliberate"); say \
the pattern warrants review. Prefer flags with no decision yet (latest_decision null); one already \
under a decision can be mentioned as "already being monitored" etc. End with the single most \
useful next step, as an action the compliance lead takes (for example "review the store 1 \
case"), never a task for an advisor. Refer to advisors as "advisor 9" and use they/them."""


def _readable(o, key: str = ""):
    """Round numbers the way a person would quote them, so the model copies sensible values
    (and the grounding check still finds them). q-values become text like "< 0.001"."""
    if isinstance(o, dict):
        return {k: _readable(v, k) for k, v in o.items()
                if k not in ("strength", "severity_rank", "p_value", "score")}
    if isinstance(o, list):
        return [_readable(v, key) for v in o]
    if isinstance(o, float):
        if key == "q_value":
            return "< 0.001" if o < 0.001 else round(o, 3)
        return round(o) if abs(o) >= 10 else round(o, 2)
    return o


def _cached_text(cache: ChatCache | None, key_text: str, channel: str):
    if cache is None:
        return None, None
    key = cache.key([{"role": "user", "content": key_text}], channel)
    hit = cache.get(key)
    if hit:
        ans = next(e for e in hit if e["type"] == "answer")
        g = next((e for e in hit if e["type"] == "grounding"), {"checked": [], "unverified": []})
        return key, {"text": ans["text"], "model": f"cache ({ans['model']})", "cached": True,
                     "grounding": {"checked": g["checked"], "unverified": g["unverified"]}}
    return key, None


def _is_structured_block(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith(("{", "[", "```"))


def _write(llm: LLMClient, cache: ChatCache | None, system: str, payload: dict, key_text: str,
           channel: str) -> dict | None:
    """One grounded LLM call, cached. None if no provider answers."""
    # the prompt is part of the key, so editing a prompt asks the model again
    key_text = f"{key_text} | prompt {hashlib.sha1(system.encode()).hexdigest()[:10]}"
    key, hit = _cached_text(cache, key_text, channel)
    if hit:
        return hit
    if not llm.available:
        return None
    readable_payload = _readable(payload)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(readable_payload)},
    ]
    try:
        msg, model = llm.complete(messages, max_tokens=600)
        text = (msg.content or "").strip()
        if not text:
            return None
        if _is_structured_block(text):
            retry_messages = [
                *messages,
                {
                    "role": "system",
                    "content": (
                        "Output ONLY plain narrative sentences. Do NOT output JSON objects, "
                        "key-value blocks, or markdown code fences (```)."
                    ),
                },
            ]
            msg, model = llm.complete(retry_messages, max_tokens=600)
            text = (msg.content or "").strip()
            if not text or _is_structured_block(text):
                return None
    except LLMUnavailable:
        return None
    g = grounding_check(text, [readable_payload])
    if cache is not None and key:
        cache.put(key, key_text, [{"type": "answer", "text": text, "model": model},
                                  {"type": "grounding", **g}])
    return {"text": text, "model": model, "cached": False, "grounding": g}

# ----------------------------------------------------------------------------- case brief
def _advisor_label(entity_id: str) -> str:
    import re

    match = re.fullmatch(r"(?:adv|advisor)_(\d+)", entity_id)
    return f"Advisor {match.group(1)}" if match else entity_id


def _brief_payload(data: WideAngleData, flag_id: str, ctx: dict | None = None) -> dict:
    ctx = ctx or {"role": "compliance_lead"}
    case = Q.get_case(data, flag_id)
    keep = ["flag_id", "risk_category", "entity_id", "store_id", "segment", "product", "metric",
            "value", "baseline", "effect_size", "effect_unit", "threshold", "n", "q_value",
            "onset_month", "summary"]
    deals = case.pop("example_deals")[:5]
    f = case["flag"]
    out = {"flag": {k: f.get(k) for k in keep},
           "breakdown": case["breakdown"]["groups"][:8],
           "example_deals": deals, "method": case["method"],
           "standard_next_step": NEXT_STEP.get(f["risk_category"])}
    if str(f.get("entity_id", "")).startswith(("adv_", "advisor_")):
        out["entity_label"] = _advisor_label(str(f["entity_id"]))
    if ctx["role"] == "store_manager":
        out["audience"] = "store manager; focus on store process and coaching, not compliance escalation"
        out["standard_next_step"] = "Review the store process and coach the team on the documented pattern."
    elif ctx["role"] == "advisor":
        out["audience"] = "advisor; focus on deal remediation and coaching, not peer comparisons or escalation"
        out["standard_next_step"] = "Review the example deals with your manager and follow the relevant process guidance."
    if f.get("onset_month"):
        # change over time: the story is before vs after, not the six-month average vs peers
        out["change_over_time"] = {
            "onset_month": f["onset_month"], "before_onset": f["baseline"],
            "since_onset": f["value"], "change": f["value"] - f["baseline"],
            "deals_since_onset": f["n"], "unit": case["peer_comparison"]["unit"]}
        for k in ("value", "baseline", "effect_size", "effect_unit", "threshold"):
            out["flag"].pop(k, None)
    elif ctx["role"] != "advisor":
        out["peer_comparison"] = case["peer_comparison"]
    return out


def template_brief(data: WideAngleData, flag_id: str, ctx: dict | None = None) -> str:
    p = _brief_payload(data, flag_id, ctx)
    f, pc = p["flag"], p.get("peer_comparison") or {}
    pct = pc.get("percentile")
    peer = (f" Compared with {pc['peer_count']} peers, this sits at the "
            f"{round(pct)}th percentile." if pct is not None else "")
    return (f"**What the data shows:** {f['summary']}{peer}\n"
            f"**Check before concluding:**\n- Customer and product mix in the example deals.\n"
            f"- Any documented reason (rate sheet, promotion, lender program).\n"
            f"**Suggested next step:** {p['standard_next_step'] or 'Review the example deals.'}")


def case_brief(data: WideAngleData, llm: LLMClient, cache: ChatCache | None,
               flag_id: str, ctx: dict | None = None) -> dict:
    ctx = ctx or {"role": "compliance_lead", "store_id": "", "advisor_id": ""}
    payload = _brief_payload(data, flag_id, ctx)  # raises QueryError for an unknown flag
    key_text = f"brief {ctx['role']}:{ctx.get('store_id')}:{ctx.get('advisor_id')} {flag_id} " + json.dumps(payload, sort_keys=True, default=str)
    prompt = BRIEF_PROMPT
    if ctx["role"] == "store_manager":
        prompt += " The audience is the assigned store manager: focus on store-level pattern review and coaching, never compliance escalation."
    elif ctx["role"] == "advisor":
        prompt += " The audience is the advisor: give deal remediation and coaching guidance, not peer comparisons or disciplinary recommendations. Use the exact entity_label from the JSON for the advisor's identity."
    out = _write(llm, cache, prompt, payload, key_text, f"brief:{ctx['role']}:{ctx.get('store_id')}:{ctx.get('advisor_id')}")
    if out:
        if payload.get("entity_label"):
            import re

            label = payload["entity_label"]
            out["text"] = re.sub(r"\b(?:advisor|adv)[_ ]?\d+\b", label, out["text"], flags=re.I)
        return {"flag_id": flag_id, **out}
    return {"flag_id": flag_id, "text": template_brief(data, flag_id, ctx), "model": "template",
            "cached": False, "grounding": {"checked": [], "unverified": []}}


# ----------------------------------------------------------------------------- digest
WATCH_METRICS = {"rate_residual": ("rate markup vs expected", "pts", 0.25),
                 "price_residual": ("product price vs expected", "$", 40.0),
                 "budget_hug_rate": ("payments within $5 of budget", "share", 0.08),
                 "cancel_90d_rate": ("90-day cancellations", "share", 0.06)}


def _watchlist(data: WideAngleData, limit: int = 3) -> list[dict]:
    """Unflagged advisors whose latest month moved most against their own earlier months, in
    units of the metric's watch step. Early warning, not a flag."""
    d = data.deals
    last = int(d["month"].max())
    flagged = set(data.flags["entity_id"])
    # a store-level flag already covers its advisors' movement on that metric
    covered = {(r.store_id, Q.STORE_DRIFT_VIEW.get(str(r.flag_id).rsplit(":", 1)[-1]))
               for r in data.flags[data.flags["risk_category"] == "store_drift"].itertuples()}
    covered |= {(s, "budget_hug_rate") for s in
                data.flags.loc[data.flags["risk_category"] == "payment_packing", "store_id"]}
    rows = []
    for adv, g in d.groupby("advisor_id"):
        if adv in flagged:
            continue
        now, before = g[g["month"] == last], g[g["month"] < last]
        for m, (label, unit, step) in WATCH_METRICS.items():
            if (g["store_id"].iat[0], m) in covered:
                continue
            v_now, n_now = Q._value(now, m)
            v_before, _ = Q._value(before, m)
            if math.isnan(v_now) or math.isnan(v_before) or n_now < 25:
                continue
            change = v_now - v_before
            if change > step:
                rows.append({"advisor_id": adv, "store_id": g["store_id"].iat[0], "metric": m,
                             "label": label, "unit": unit, "before": v_before,
                             "latest_month": v_now, "change": change, "n_latest": n_now,
                             "score": change / step})
    rows.sort(key=lambda r: -r["score"])
    return rows[:limit]


def digest(data: WideAngleData, decisions: list[dict]) -> dict:
    f = data.flags.sort_values("severity_rank")
    last = int(data.deals["month"].max())
    latest = {}
    for dec in sorted(decisions, key=lambda x: x["id"]):
        latest[dec["flag_id"]] = dec
    open_f = f[~f["flag_id"].isin(latest)]
    cols = ["flag_id", "severity_rank", "risk_category", "entity_id", "store_id", "strength",
            "summary"]
    recent = f[f["onset_month"].notna() & (f["onset_month"] >= last - 2)].copy()
    recent["latest_decision"] = recent["flag_id"].map(lambda i: latest.get(i, {}).get("decision"))
    counts = {}
    for dec in latest.values():
        counts[dec["decision"]] = counts.get(dec["decision"], 0) + 1
    return Q.clean({
        "period": f"month {last}", "latest_month": last,
        "deals_in_period": int((data.deals["month"] == last).sum()),
        "open_flags": len(open_f), "reviewed_flags": len(latest), "total_flags": len(f),
        "needs_attention": open_f[cols].head(3).to_dict("records"),
        "new_recently": recent[cols + ["onset_month", "latest_decision"]].to_dict("records"),
        "decisions_by_kind": counts,
        "escalated": [d["flag_id"] for d in latest.values() if d["decision"] == "escalate"],
        "watchlist": _watchlist(data),
        "note": "Patterns for human review, not findings. Watchlist items are not flags.",
    })


def digest_intro(dig: dict, llm: LLMClient, cache: ChatCache | None,
                 ctx: dict | None = None) -> dict | None:
    ctx = ctx or {"role": "compliance_lead", "store_id": "", "advisor_id": ""}
    slim = {k: dig[k] for k in ("period", "open_flags", "reviewed_flags", "needs_attention",
                                "new_recently", "decisions_by_kind", "watchlist")}
    common = (
        "Use ONLY numbers in the JSON (shares like 0.49 as 49%; never quote flag ids, ranks or scores). "
        "Write 2-3 plain sentences, no lists or headings, at most 70 words. Output ONLY plain prose "
        "sentences—never output JSON objects, key-value blocks, or markdown code fences (```). "
        "These are screening signals for human review, not findings. Do not speculate about motive or intent."
    )
    role_prompts = {
        "compliance_lead": "You write a cross-store compliance oversight summary for the compliance lead. "
        "Prioritize the most important patterns across the dealership group and end with one useful "
        "compliance review action.",
        "store_manager": f"You write a coaching summary only for {ctx.get('store_id')} and its advisors. "
        "Do not mention other stores or group-wide oversight. End with one store process or team coaching action.",
        "advisor": f"Address advisor {ctx.get('advisor_id')} personally. Summarize only this advisor's own "
        "deals, flags and activity. Do not reference the dealership group, other advisors, or store-level "
        "compliance oversight. End with one practical remediation or coaching action for this advisor.",
    }
    prompt = role_prompts[ctx["role"]] + " " + common
    scope = f"{ctx['role']}:{ctx.get('store_id', '')}:{ctx.get('advisor_id', '')}"
    slim["audience"] = role_prompts[ctx["role"]]
    slim["scope_id"] = ctx.get("store_id") if ctx["role"] == "store_manager" else (
        ctx.get("advisor_id") if ctx["role"] == "advisor" else "all"
    )
    key_text = f"digest_v2 {scope} " + json.dumps(slim, sort_keys=True, default=str)
    return _write(llm, cache, prompt, slim, key_text, f"digest:{scope}")
