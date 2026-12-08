"""Chat loop tests with a scripted fake LLM (no network, no API quota)."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from backend.chat import grounding_check, run_chat
from backend.llm_client import LLMUnavailable
from backend.tools import run_tool
from wideangle import config as C
from wideangle.queries import WideAngleData


class FakeLLM:
    """Replays scripted assistant messages; records what it was sent."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def complete(self, messages, tools=None, **kw):
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step, "fake:model"


def call(name, args, cid="c1"):
    return NS(content="", tool_calls=[NS(id=cid, function=NS(name=name, arguments=json.dumps(args)))])


def say(text):
    return NS(content=text, tool_calls=None)


@pytest.fixture(scope="module")
def data():
    out = C.DEFAULT_OUT_DIR
    if (out / "flags.csv").exists():
        return WideAngleData.load(out)
    from wideangle.engine import run_engine
    scored, flags = run_engine(
        pd.read_csv(C.DEFAULT_DEALS_CSV),
        reference_deals=pd.read_csv(C.V6_REFERENCE_DEALS_CSV),
    )
    return WideAngleData.from_frames(scored, flags)


def test_tool_then_answer_flow(data):
    result = run_tool(
        data, "compare_to_peers", {"entity_id": "adv_19", "metric": "price_residual"}
    )
    value = result["value"]
    peer_median = result["peer_median"]
    n = result["n"]
    llm = FakeLLM([call("compare_to_peers", {"entity_id": "adv_19", "metric": "price_residual"}),
                   say(f"Advisor 19 prices about ${value:.2f} above expectation, against a peer "
                       f"median of ${peer_median:.2f} (n={n}). Suggested next step: review "
                       "example deals.")])
    events = list(run_chat(data, llm, [{"role": "user", "content": "Is advisor 19 overcharging?"}]))
    types = [e["type"] for e in events]
    assert types == ["status", "tool_call", "tool_result", "answer", "grounding", "done"]
    assert events[2]["result"]["entity_id"] == "adv_19"
    g = events[4]
    assert g["unverified"] == [] and len(g["checked"]) >= 2
    # second LLM call must include the tool result message
    assert any(m["role"] == "tool" for m in llm.calls[1]["messages"])


def test_chat_tools_enforce_assigned_store_and_advisor_scope(data):
    from backend.tools import run_tool

    manager = {"role": "store_manager", "store_id": "store_1", "advisor_id": "",
               "actor_name": "Morgan"}
    result = run_tool(data, "list_flags", {"limit": 20}, manager)
    assert "error" not in result
    assert all(f["store_id"] == "store_1" for f in result["flags"])

    advisor_id = data.flags.loc[data.flags["scope"] != "store", "entity_id"].iat[0]
    advisor = {"role": "advisor", "store_id": "", "advisor_id": advisor_id,
               "actor_name": "Avery"}
    result = run_tool(data, "list_flags", {"limit": 20}, advisor)
    assert "error" not in result
    assert all(f["entity_id"] == advisor_id and f["scope"] != "store" for f in result["flags"])

    outside = data.flags.loc[
        (data.flags["scope"] != "store") & (data.flags["entity_id"] != advisor_id), "flag_id"
    ].iat[0]
    assert "error" in run_tool(data, "get_case", {"flag_id": outside}, advisor)
    assert "error" in run_tool(data, "log_decision", {
        "flag_id": outside, "decision": "escalate",
    }, manager)
    assert "error" in run_tool(data, "log_decision", {
        "flag_id": outside, "decision": "coach",
    }, advisor)


def test_chat_dispatch_passes_role_scope_to_tools(data):
    manager = {"role": "store_manager", "store_id": "store_1", "advisor_id": "",
               "actor_name": "Morgan"}
    llm = FakeLLM([
        call("list_flags", {"limit": 20}),
        say("Here are the patterns in your store for review."),
    ])
    events = list(run_chat(
        data, llm, [{"role": "user", "content": "What patterns should I review?"}], ctx=manager
    ))
    result = next(e["result"] for e in events if e["type"] == "tool_result")
    assert all(flag["store_id"] == "store_1" for flag in result["flags"])
    assert "store_1" in llm.calls[0]["messages"][0]["content"]


def test_invented_number_is_caught(data):
    llm = FakeLLM([call("compare_to_peers", {"entity_id": "adv_19", "metric": "price_residual"}),
                   say("Advisor 19 overcharges by $999 on 77% of deals.")])
    events = list(run_chat(data, llm, [{"role": "user", "content": "x"}]))
    g = next(e for e in events if e["type"] == "grounding")
    assert "$999" in g["unverified"] and "77%" in g["unverified"]


def test_bad_tool_arguments_go_back_to_model(data):
    llm = FakeLLM([call("get_case", {"flag_id": "nonsense"}),
                   call("list_flags", {"limit": 2}, "c2"),
                   say("Here are the top flags.")])
    events = list(run_chat(data, llm, [{"role": "user", "content": "why?"}]))
    results = [e for e in events if e["type"] == "tool_result"]
    assert "error" in results[0]["result"] and "error" not in results[1]["result"]
    assert events[-2]["type"] == "grounding"


def test_log_decision_needs_confirmation(data):
    llm = FakeLLM([call("log_decision", {"flag_id": "age_rate_gap:adv_31", "decision": "escalate",
                                         "note": "rate gap for 62+"}),
                   say("I've prepared an escalation for you to confirm.")])
    events = list(run_chat(data, llm, [{"role": "user", "content": "escalate advisor 31"}]))
    conf = [e for e in events if e["type"] == "confirm_needed"]
    assert conf and conf[0]["pending_decision"]["decision"] == "escalate"


def test_tool_rounds_are_capped(data):
    llm = FakeLLM([call("list_flags", {"limit": 1}, f"c{i}") for i in range(6)] + [say("Done.")])
    events = list(run_chat(data, llm, [{"role": "user", "content": "loop"}]))
    assert sum(e["type"] == "tool_call" for e in events) == 6
    assert llm.calls[-1]["tools"] is None   # final round forces a text answer


def test_provider_failure_is_a_clean_error(data):
    llm = FakeLLM([LLMUnavailable("The AI service is unavailable right now (groq: RateLimitError).")])
    events = list(run_chat(data, llm, [{"role": "user", "content": "hi"}]))
    assert [e["type"] for e in events] == ["error", "done"]


def test_voice_channel_changes_prompt(data):
    llm = FakeLLM([say("Short answer.")])
    list(run_chat(data, llm, [{"role": "user", "content": "hi"}], channel="voice"))
    assert "read aloud" in llm.calls[0]["messages"][0]["content"]


def test_grounding_ignores_ids_and_months():
    g = grounding_check("Advisor 31 in store 3 started in month 4 (adv_09, deal_00012).", [])
    assert g["unverified"] == []


def test_grounding_accepts_percent_of_share_and_differences():
    res = [{"value": 0.4857, "baseline": 0.066, "price": 230.05, "store": 24.84}]
    g = grounding_check("49% of payments vs 6.6%; about $205 above the store.", res)
    assert g["unverified"] == [], g


def test_grounding_k_suffix_and_tool_facts():
    g = grounding_check(
        "No flags across 14K deals and 40 advisors; 14,000 deals in total.",
        [{"deals": 14000, "advisors": 40}],
    )
    assert g["unverified"] == [], g


def test_gemini_style_bad_key_disables_link():
    import httpx
    import openai
    from backend.llm_client import Link, LLMClient

    class Raiser:
        def __init__(self, exc):
            self.chat = NS(completions=NS(create=lambda **kw: (_ for _ in ()).throw(exc)))

    req = httpx.Request("POST", "https://x")
    bad = openai.BadRequestError("Error code: 400", response=httpx.Response(400, request=req),
                                 body=[{"error": {"message": "Please pass a valid API key"}}])
    ok = Raiser(None)
    ok.chat = NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=say("hi"))])))
    llm = LLMClient([Link("gemini", "g", Raiser(bad)), Link("groq", "m", ok)])
    msg, used = llm.complete([{"role": "user", "content": "hi"}])
    assert used == "groq:m" and llm.links[0].disabled_reason == "key rejected"


def test_gemini_thought_signature_round_trips(data):
    sig = {"google": {"thought_signature": "abc"}}
    c = NS(id="g1", function=NS(name="list_flags", arguments='{"limit": 1}'), extra_content=sig)
    llm = FakeLLM([NS(content="", tool_calls=[c]), say("Done.")])
    list(run_chat(data, llm, [{"role": "user", "content": "x"}]))
    sent = next(m for m in llm.calls[1]["messages"] if m["role"] == "assistant")
    assert sent["tool_calls"][0]["extra_content"] == sig


def test_cache_replays_clean_runs_only(tmp_path):
    from backend.chat_cache import ChatCache, cached_chat
    cache = ChatCache(tmp_path / "c.json", "fp1")
    msgs = [{"role": "user", "content": "What needs my attention first?"}]
    good = [{"type": "answer", "text": "x", "model": "groq:m"},
            {"type": "grounding", "checked": [], "unverified": []}, {"type": "done"}]
    calls = []

    def run():
        calls.append(1)
        yield from good

    first = list(cached_chat(cache, run, msgs, "text", delay=0))
    same_q = [{"role": "user", "content": "what needs my attention first"}]  # case/punctuation
    second = list(cached_chat(cache, run, same_q, "text", delay=0))
    assert len(calls) == 1 and first == good
    assert second[0]["model"] == "cache (groq:m)" and second[0]["cached"]
    # survives a restart; another data fingerprint misses
    assert ChatCache(tmp_path / "c.json", "fp1").get(cache.key(msgs, "text"))
    other = ChatCache(tmp_path / "c.json", "fp2")
    assert not other.get(other.key(msgs, "text"))
    # unverified numbers or errors are never stored
    bad = [{"type": "answer", "text": "$999", "model": "m"},
           {"type": "grounding", "checked": [], "unverified": ["$999"]}]
    assert not cache.put("k2", "q", bad)
    assert not cache.put("k3", "q", [{"type": "error", "text": "x"}])


# ----------------------------------------------------------------------------- briefs & digest
class FakeAvailable(FakeLLM):
    available = ["fake:model"]


def test_case_brief_is_grounded_cached_and_rounded(data, tmp_path):
    from backend.briefs import case_brief
    from backend.chat_cache import ChatCache
    cache = ChatCache(tmp_path / "c.json", "fp")
    llm = FakeAvailable([say("**What the data shows:** Advisor 31's customers aged 62+ (n=33) pay "
                             "1.45 pts more. **Suggested next step:** escalate.")])
    b = case_brief(data, llm, cache, "age_rate_gap:adv_31")
    assert b["grounding"]["unverified"] == [] and "1.45 pts" in b["grounding"]["checked"]
    sent = json.loads(llm.calls[0]["messages"][1]["content"])
    assert "strength" not in sent["flag"] and sent["flag"]["q_value"] == "< 0.001"
    again = case_brief(data, FakeAvailable([]), cache, "age_rate_gap:adv_31")  # no LLM call left
    assert again["cached"] and again["text"] == b["text"]


def test_case_brief_falls_back_to_template(data):
    from backend.briefs import case_brief

    class NoLLM:
        available: list = []
    b = case_brief(data, NoLLM(), None, "unsuitable_gap:adv_12")
    assert b["model"] == "template" and "Suggested next step" in b["text"]
    with pytest.raises(Exception):
        case_brief(data, NoLLM(), None, "nope:adv_99")


def test_advisor_brief_preserves_full_id(data):
    from backend.briefs import case_brief

    deals = data.deals.copy()
    flags = data.flags.copy()
    deals["advisor_id"] = deals["advisor_id"].replace({"adv_31": "advisor_211"})
    flags["entity_id"] = flags["entity_id"].replace({"adv_31": "advisor_211"})
    flags["flag_id"] = flags["flag_id"].str.replace("adv_31", "advisor_211", regex=False)
    scoped = WideAngleData.from_frames(deals, flags)
    context = {"role": "advisor", "store_id": "", "advisor_id": "advisor_211"}
    llm = FakeAvailable([say("Advisor 31 should review their deals with a manager.")])

    brief = case_brief(scoped, llm, None, "age_rate_gap:advisor_211", context)
    payload = json.loads(llm.calls[0]["messages"][1]["content"])
    assert payload["entity_label"] == "Advisor 211"
    assert "Advisor 211" in brief["text"]
    assert "Advisor 31" not in brief["text"]


def test_digest_intro_prompt_and_payload_are_role_scoped(data):
    from backend.briefs import digest, digest_intro

    report = digest(data, [])
    contexts = [
        {"role": "compliance_lead", "store_id": "", "advisor_id": ""},
        {"role": "store_manager", "store_id": "store_1", "advisor_id": ""},
        {"role": "advisor", "store_id": "", "advisor_id": "adv_31"},
    ]
    llm = FakeAvailable([say("A scoped summary.") for _ in contexts])
    for context in contexts:
        digest_intro(report, llm, None, context)

    prompts = [call["messages"][0]["content"] for call in llm.calls]
    payloads = [json.loads(call["messages"][1]["content"]) for call in llm.calls]
    assert "cross-store compliance oversight" in prompts[0]
    assert "store_1" in prompts[1] and payloads[1]["scope_id"] == "store_1"
    assert "adv_31" in prompts[2] and payloads[2]["scope_id"] == "adv_31"
    assert "all stores" not in prompts[2].lower()


def test_digest_lists_new_problems_and_respects_decisions(data):
    from backend.briefs import digest
    d = digest(data, [])
    assert d["latest_month"] == 6 and d["open_flags"] == len(data.flags)
    assert {f["entity_id"] for f in d["new_recently"]} >= {"adv_09", "store_1"}
    top = d["needs_attention"][0]["flag_id"]
    d2 = digest(data, [{"id": 1, "flag_id": top, "decision": "escalate"}])
    assert top not in [f["flag_id"] for f in d2["needs_attention"]]
    assert d2["escalated"] == [top] and d2["decisions_by_kind"] == {"escalate": 1}
    flagged = set(data.flags["entity_id"])
    assert all(w["advisor_id"] not in flagged for w in d["watchlist"])


def test_transcribe_needs_groq():
    from backend.llm_client import LLMClient
    with pytest.raises(LLMUnavailable):
        LLMClient([]).transcribe(b"RIFF....")


def test_grounding_handles_unicode_spaces():
    g = grounding_check("Advisor 31 and store 3: 49 % of payments", [{"x": 0.49}])
    assert g == {"checked": ["49 %"], "unverified": []} or g["unverified"] == []
