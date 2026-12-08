"""API, decision log and chatbot tool tests."""
import json

import pytest
from fastapi.testclient import TestClient

from backend.tools import TOOL_NAMES, TOOLS, run_tool
from wideangle.queries import METRICS


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    out = tmp_path_factory.mktemp("out")
    monkeypatch_module.setenv("WIDEANGLE_OUT_DIR", str(out))      # engine runs fresh here
    monkeypatch_module.setenv("WIDEANGLE_DB", str(out / "decisions.sqlite"))
    from backend.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def data(client):
    from backend.app import STATE
    return STATE["data"]


# ----------------------------------------------------------------------------- API
def test_health(client, data):
    h = client.get("/api/health").json()
    assert h["deals"] == len(data.deals)
    assert h["advisors"] == data.deals["advisor_id"].nunique()
    assert h["stores"] == data.deals["store_id"].nunique()
    assert h["flags"] == len(data.flags) > 0


def test_flags_ranked_and_filtered(client):
    flags = client.get("/api/flags").json()["flags"]
    assert [f["severity_rank"] for f in flags] == sorted(f["severity_rank"] for f in flags)
    s3 = client.get("/api/flags", params={"store_id": "store_3"}).json()["flags"]
    assert s3 and all(f["store_id"] == "store_3" for f in s3)


def test_every_case_loads(client):
    for f in client.get("/api/flags").json()["flags"]:
        r = client.get(f"/api/flags/{f['flag_id']}")
        assert r.status_code == 200, f["flag_id"]
        body = r.json()
        assert {"flag", "peer_comparison", "trend", "breakdown", "example_deals", "method",
                "decisions"} <= body.keys()


def test_case_numbers_tell_the_story(client):
    c = client.get("/api/flags/age_rate_gap:adv_31").json()
    bands = {g["age_band"]: g["value"] for g in c["breakdown"]["groups"]}
    assert bands["62+"] > 1.0 and abs(bands["35-49"]) < 0.3
    t = client.get("/api/entities/adv_09/trend", params={"metric": "rate_residual"}).json()
    assert t["detected_onset_month"] == 4
    p = client.get("/api/entities/adv_19/compare", params={"metric": "price_residual"}).json()
    assert p["percentile"] > 95.0 and p["value"] > 150


def test_decoy_looks_normal_after_mix_adjustment(client):
    raw = client.get("/api/entities/adv_22/compare", params={"metric": "attach_rate"}).json()
    oe = client.get("/api/entities/adv_22/compare", params={"metric": "attach_oe"}).json()
    assert raw["percentile"] >= 90          # highest raw attach...
    assert oe["value"] < 1.35                # ...but explained by customer mix


def test_errors(client):
    assert client.get("/api/flags/nope").status_code == 404
    assert client.get("/api/entities/adv_99/trend", params={"metric": "attach_rate"}).status_code == 404
    r = client.get("/api/entities/adv_01/trend", params={"metric": "bogus"})
    assert r.status_code == 400 and "Valid metrics" in r.json()["detail"]


def test_heatmap(client, data):
    h = client.get("/api/heatmap", params={"metric": "rate_residual"}).json()
    assert len(h["cells"]) == len(data.deals.groupby(["advisor_id", "month"]))


def test_decisions_roundtrip(client):
    r = client.post("/api/decisions", json={"flag_id": "age_rate_gap:adv_31",
                                            "decision": "escalate", "note": "test"})
    assert r.status_code == 201 and r.json()["id"] > 0
    assert client.post("/api/decisions", json={"flag_id": "age_rate_gap:adv_31",
                                               "decision": "fire_them"}).status_code == 422
    assert client.post("/api/decisions", json={"flag_id": "nope",
                                               "decision": "monitor"}).status_code == 404
    hist = client.get("/api/flags/age_rate_gap:adv_31").json()["decisions"]
    assert hist[0]["decision"] == "escalate"


def test_flags_filter_combines_category_store_and_advisor(client):
    all_flags = client.get("/api/flags", params={"limit": 50}).json()

    for store_id in sorted({f["store_id"] for f in all_flags["flags"]},
                           key=lambda x: int(x.rsplit("_", 1)[1])):
        store_flags = client.get("/api/flags", params={"store_id": store_id, "limit": 50}).json()
        assert store_flags["matching"] == len(store_flags["flags"])
        assert all(f["store_id"] == store_id for f in store_flags["flags"])

    category = all_flags["flags"][0]["risk_category"]
    category_flags = client.get("/api/flags", params={"risk_category": category, "limit": 50}).json()
    assert category_flags["matching"] == len(category_flags["flags"])
    assert all(f["risk_category"] == category for f in category_flags["flags"])

    advisor_flags = client.get("/api/flags", params={"entity_id": "adv_31", "limit": 50}).json()
    assert advisor_flags["matching"] == len(advisor_flags["flags"])
    assert all(f["entity_id"] == "adv_31" for f in advisor_flags["flags"])


def test_flags_status_filter_reports_exact_filtered_count(client, data):
    decisions = client.get("/api/decisions").json()["decisions"]
    reviewed = {d["flag_id"] for d in decisions}
    category = data.flags.iloc[0]["risk_category"]
    matching = data.flags[data.flags["risk_category"] == category]
    expected_open = int((~matching["flag_id"].isin(reviewed)).sum())
    expected_reviewed = int(matching["flag_id"].isin(reviewed).sum())
    opened = client.get("/api/flags", params={"risk_category": category, "status": "open"}).json()
    reviewed_result = client.get("/api/flags", params={
        "risk_category": category, "status": "reviewed",
    }).json()
    assert opened["matching"] == expected_open
    assert reviewed_result["matching"] == expected_reviewed


def test_role_scoping_and_out_of_scope_case_forbidden(client, data):
    flags = data.flags
    lead = client.get("/api/flags", headers={"X-Role": "compliance_lead"}).json()
    assert lead["matching"] == len(data.flags)

    manager_headers = {
        "X-Role": "store_manager", "X-Actor": "Morgan", "X-Store-Id": "store_1",
    }
    manager = client.get("/api/flags", headers=manager_headers).json()
    assert all(f["store_id"] == "store_1" for f in manager["flags"])
    visible_ids = {f["flag_id"] for f in manager["flags"]}
    store_one_advisor_flags = flags.loc[
        (flags["store_id"] == "store_1") & (flags["scope"] != "store"), "flag_id"
    ]
    assert len(store_one_advisor_flags) > 0
    assert set(store_one_advisor_flags) <= visible_ids
    store_one_flags = flags.loc[
        (flags["store_id"] == "store_1") & (flags["scope"] == "store"), "flag_id"
    ]
    assert set(store_one_flags) <= visible_ids

    advisor_id = flags.loc[flags["scope"] != "store", "entity_id"].iat[0]
    advisor_headers = {
        "X-Role": "advisor", "X-Actor": "Avery", "X-Advisor-Id": advisor_id,
    }
    advisor = client.get("/api/flags", headers=advisor_headers).json()
    assert all(f["entity_id"] == advisor_id and f["scope"] != "store" for f in advisor["flags"])

    other_store_flag = flags.loc[flags["store_id"] != "store_1", "flag_id"].iat[0]
    assert client.get(f"/api/flags/{other_store_flag}", headers=manager_headers).status_code == 403
    other_advisor = flags.loc[(flags["scope"] != "store") & (flags["entity_id"] != advisor_id), "flag_id"].iat[0]
    assert client.get(f"/api/flags/{other_advisor}", headers=advisor_headers).status_code == 403

    advisor_case = client.get(f"/api/flags/{advisor['flags'][0]['flag_id']}",
                              headers=advisor_headers).json()
    assert advisor_case["advisor_store_id"] == advisor_case["flag"]["store_id"]

    manager_digest = client.get("/api/digest", headers=manager_headers).json()
    assert all(f["store_id"] == "store_1" for f in manager_digest["needs_attention"])
    assert all(w["store_id"] == "store_1" for w in manager_digest["watchlist"])
    advisor_digest = client.get("/api/digest", headers=advisor_headers).json()
    assert all(f["entity_id"] == advisor_id for f in advisor_digest["needs_attention"])
    assert all(f["advisor_id"] == advisor_id for f in advisor_digest["watchlist"])


def test_role_decision_permissions_and_audit_identity(client, data):
    allowed = data.flags.loc[
        (data.flags["store_id"] == "store_1")
        & data.flags["risk_category"].isin(
            ["store_wide_problem", "payment_packing", "price_discrimination", "store_drift"]
        ),
        "flag_id",
    ]
    assert len(allowed)
    flag_id = allowed.iat[0]
    manager_headers = {
        "X-Role": "store_manager", "X-Actor": "Taylor", "X-Store-Id": "store_1",
    }
    body = {"flag_id": flag_id, "decision": "escalate"}
    assert client.post("/api/decisions", json=body, headers=manager_headers).status_code == 403
    assert client.post("/api/decisions", json={**body, "decision": "dismiss"},
                       headers=manager_headers).status_code == 403
    saved = client.post("/api/decisions", json={**body, "decision": "coach"}, headers=manager_headers)
    assert saved.status_code == 201
    assert saved.json()["role"] == "store_manager"
    assert saved.json()["actor_name"] == "Taylor"

    own_advisor = data.flags.loc[data.flags["scope"] != "store", "entity_id"].iat[0]
    own_flag = data.flags.loc[data.flags["entity_id"] == own_advisor, "flag_id"].iat[0]
    advisor_headers = {
        "X-Role": "advisor", "X-Actor": "Riley", "X-Advisor-Id": own_advisor,
    }
    assert client.post("/api/decisions", json={"flag_id": own_flag, "decision": "monitor"},
                       headers=advisor_headers).status_code == 403
    assert client.get("/api/decisions", headers=manager_headers).json()["decisions"]


def test_decision_log_migrates_and_keeps_role_actor(tmp_path):
    import sqlite3

    from backend.decisions import DecisionLog

    path = tmp_path / "legacy.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, flag_id TEXT NOT NULL, "
        "decision TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', reviewer TEXT NOT NULL DEFAULT 'reviewer', "
        "source TEXT NOT NULL DEFAULT 'ui', created_at TEXT NOT NULL)"
    )
    connection.commit()
    connection.close()

    log = DecisionLog(path)
    row = log.add("flag-1", "coach", "follow up", "Jordan", "ui", "store_manager", "Jordan")
    assert row["role"] == "store_manager" and row["actor_name"] == "Jordan"
    assert not hasattr(log, "update") and not hasattr(log, "delete")


def test_heatmap_store_order_is_numeric(client):
    h = client.get("/api/heatmap", params={"metric": "rate_residual"}).json()
    assert h["stores"] == sorted(h["stores"], key=lambda x: int(x.rsplit("_", 1)[1]))


# ----------------------------------------------------------------------------- tools
def test_tool_schemas_are_provider_safe():
    for t in TOOLS:
        params = t["function"]["parameters"]
        assert params["type"] == "object"
        blob = json.dumps(params)
        assert "anyOf" not in blob and '"null"' not in blob and "$ref" not in blob
        for req in params["required"]:
            assert req in params["properties"]


def test_every_tool_runs(data):
    calls = {
        "list_flags": {"limit": 3},
        "get_case": {"flag_id": "rate_drift:adv_09"},
        "compare_to_peers": {"entity_id": "adv_19", "metric": "price_residual"},
        "get_trend": {"entity_id": "store_3", "metric": "budget_hug_rate"},
        "breakdown": {"entity_id": "adv_07", "metric": "price_residual", "by": "segment",
                      "product": "VSC"},
        "get_deals": {"flag_id": "unsuitable_gap:adv_12", "limit": 3},
        "explain_method": {"risk_category": "payment_packing"},
        "log_decision": {"flag_id": "unsuitable_gap:adv_12", "decision": "coach"},
        "get_overview": {},
        "rank_entities": {"metric": "rate_markup", "limit": 3},
        "get_profile": {"entity_id": "adv_31"},
    }
    assert set(calls) == set(TOOL_NAMES)
    for name, args in calls.items():
        res = run_tool(data, name, args)
        assert "error" not in res, (name, res)
        res2 = run_tool(data, name, json.dumps(args))  # LLMs send arguments as JSON strings
        assert res2 == res


def test_log_decision_never_writes(client, data):
    before = len(client.get("/api/decisions").json()["decisions"])
    res = run_tool(data, "log_decision", {"flag_id": "unsuitable_gap:adv_12",
                                          "decision": "escalate"})
    assert res["status"] == "needs_confirmation"
    assert len(client.get("/api/decisions").json()["decisions"]) == before


@pytest.mark.parametrize("name,args,expect", [
    ("get_case", {"flag_id": "made_up"}, "Unknown flag"),
    ("compare_to_peers", {"entity_id": "adv_07", "metric": "happiness"}, "metric"),
    ("breakdown", {"entity_id": "adv_07", "metric": "attach_rate", "by": "advisor_id"},
     "only works for a store"),
    ("list_flags", {"limit": 500}, "limit"),
    ("get_case", {}, "flag_id"),
    ("get_case", "{not json", "not valid JSON"),
    ("delete_everything", {}, "Unknown tool"),
    ("list_flags", {"sql": "DROP TABLE"}, "sql"),
])
def test_tool_errors_are_messages_not_exceptions(data, name, args, expect):
    res = run_tool(data, name, args)
    assert "error" in res and expect.lower() in res["error"].lower(), res


def test_optional_nulls_are_tolerated(data):
    res = run_tool(data, "list_flags", {"risk_category": None, "store_id": "", "limit": 2})
    assert "error" not in res and len(res["flags"]) == 2


def test_all_metrics_work_for_advisor_and_store(data):
    for m in METRICS:
        for ent in ("adv_15", "store_2"):
            assert "error" not in run_tool(data, "compare_to_peers",
                                           {"entity_id": ent, "metric": m}), (m, ent)


# ----------------------------------------------------------------------------- everyday questions
def test_overview_answers_counting_questions(data):
    o = run_tool(data, "get_overview", {})
    assert o["deals"] == len(data.deals)
    assert o["stores"] == data.deals["store_id"].nunique()
    assert o["advisors"] == data.deals["advisor_id"].nunique()
    assert o["months"] == data.deals["month"].nunique()
    assert sum(s["deals"] for s in o["per_store"]) == len(data.deals)
    assert o["flags_total"] == len(data.flags)
    assert run_tool(data, "get_overview", {"x": 1})["error"]


def test_rank_entities_orders_and_filters(data):
    r = run_tool(data, "rank_entities", {"metric": "price_residual", "limit": 3})
    vals = [t["value"] for t in r["top"]]
    assert vals == sorted(vals, reverse=True)
    assert r["top"][0]["value"] == max(t["value"] for t in r["top"])
    low = run_tool(data, "rank_entities", {"metric": "attach_rate", "order": "asc",
                                           "store_id": "store 2", "limit": 40})
    assert low["ranked"] == 10 and all(t["store_id"] == "store_2" for t in low["top"])
    assert "NOT adjusted" in low["note"]
    s = run_tool(data, "rank_entities", {"metric": "budget_hug_rate", "level": "store"})
    assert s["top"][0]["entity_id"] == "store_3"


def test_profile_and_loose_ids(data):
    p = run_tool(data, "get_profile", {"entity_id": "advisor 12"})
    assert p["entity_id"] == "adv_12" and p["store_id"] == "store_2"
    assert any(f["risk_category"] == "useless_product" for f in p["open_flags"])
    s = run_tool(data, "get_profile", {"entity_id": "Store_3"})
    assert s["entity_type"] == "store" and len(s["advisors"]) == 10
    assert "Unknown" in run_tool(data, "get_profile", {"entity_id": "adv_99"})["error"]


def test_brief_digest_and_transcribe_endpoints(client):
    from backend.app import STATE
    from backend.llm_client import LLMClient
    real = STATE["llm"]
    STATE["llm"] = LLMClient([])  # no network in tests: template brief, no AI intro, no STT
    try:
        b = client.post("/api/flags/unsuitable_gap:adv_12/brief").json()
        assert b["model"] == "template" and b["flag_id"] == "unsuitable_gap:adv_12"
        assert client.post("/api/flags/nope:adv_99/brief").status_code == 404
        d = client.get("/api/digest", params={"intro": "true"}).json()
        assert d["intro"] is None and d["needs_attention"]
        assert client.post("/api/transcribe", content=b"").status_code == 400
        r = client.post("/api/transcribe", content=b"x" * 10, headers={"Content-Type": "audio/wav"})
        assert r.status_code == 503 and "Groq" in r.json()["detail"]
    finally:
        STATE["llm"] = real
