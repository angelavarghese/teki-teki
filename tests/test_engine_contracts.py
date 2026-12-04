import pandas as pd

from engine.data import generate_synthetic_data
from engine.features import build_model_features
from engine.rules import detect_rule_flags, load_rulebook
from engine.types import ReviewFlag


def test_model_features_exclude_identity_segment_and_planted_labels():
    deals = generate_synthetic_data(seed=31).deals

    for target in ("attachment", "price_markup", "rate_markup"):
        features = build_model_features(deals, target)
        assert not {
            "advisor_id",
            "segment",
            "customer_age",
            "is_age_62_plus",
            "planted_scenario",
            "deal_id",
        }.intersection(features.columns)


def test_rule_engine_finds_seeded_breaches_without_flagging_clean_low_ltv_gap():
    deals = generate_synthetic_data(seed=11).deals
    flags = detect_rule_flags(deals)

    low_ltv_flags = [flag for flag in flags if flag.pattern_id == "unsuitable_gap"]
    assert {flag.entity_id for flag in low_ltv_flags} == {"adv_12"}

    menu_flags = [flag for flag in flags if flag.pattern_id == "skipped_menu"]
    assert {flag.entity_id for flag in menu_flags} == {"adv_04"}

    payment_flags = [flag for flag in flags if flag.pattern_id == "payment_packing"]
    assert {flag.entity_id for flag in payment_flags} == {"store_3"}


def test_payment_packing_compares_store_pattern_to_baseline_not_single_hits():
    deals = generate_synthetic_data(seed=0).deals

    flags = detect_rule_flags(deals)
    payment_flags = [flag for flag in flags if flag.pattern_id == "payment_packing"]

    assert {flag.entity_id for flag in payment_flags} == {"store_3"}
    store_flag = payment_flags[0]
    assert store_flag.evidence["budget_hugging_rate"] > 0
    assert store_flag.evidence["late_addition_rate"] > 0
    assert store_flag.evidence["comparison_store_rate"] < store_flag.evidence[
        "packing_rate"
    ]


def test_payment_packing_requires_both_budget_proximity_and_late_addition():
    rows = []
    for store in ("store_1", "store_2"):
        for index in range(100):
            packed = store == "store_1" and index < 20
            early_add = store == "store_1" and index == 20
            far_from_budget = store == "store_1" and index == 21
            rows.append(
                {
                    "deal_id": f"{store}_{index}",
                    "store_id": store,
                    "advisor_id": f"adv_{index % 10:02d}",
                    "month": 1,
                    "primary_product": "VSC",
                    "ltv": 1.0,
                    "product_attached": True,
                    "final_payment": 500.0,
                    "stated_budget": (
                        520.0
                        if far_from_budget
                        else 502.0
                        if packed or early_add
                        else 550.0
                    ),
                    "payment_agreed_at_sec": 1800,
                    "product_added_at_sec": (
                        1200 if early_add else 2000 if packed or far_from_budget else 1200
                    ),
                    "menu_shown": True,
                    "cancelled_within_90_days": False,
                }
            )
    deals = pd.DataFrame(rows)

    flags = detect_rule_flags(deals)
    packing = [flag for flag in flags if flag.pattern_id == "payment_packing"]

    assert len(packing) == 1
    assert packing[0].entity_id == "store_1"
    assert packing[0].support == 20
    assert packing[0].evidence["budget_hugging_rate"] == 0.21
    assert packing[0].evidence["late_addition_rate"] == 0.21


def test_review_flag_id_is_stable_for_the_same_scope_and_period():
    common = {
        "pattern_id": "payment_packing",
        "risk_category": "compliance",
        "entity_scope": "store",
        "entity_id": "store_3",
        "period": "month_4",
        "support": 10,
        "metric": "late_additions",
        "expected": None,
        "effect": None,
        "detector": "rule_payment_packing",
    }
    first = ReviewFlag(**common, observed=10.0)
    updated = ReviewFlag(**common, observed=14.0)
    next_period = ReviewFlag(**{**common, "period": "month_5"}, observed=14.0)

    assert first.to_dict()["flag_id"] == updated.to_dict()["flag_id"]
    assert first.to_dict()["flag_id"] != next_period.to_dict()["flag_id"]


def test_review_flag_id_distinguishes_product_and_segment_cells():
    common = {
        "pattern_id": "price_discrimination_segment_gap",
        "risk_category": "fairness",
        "entity_scope": "advisor",
        "entity_id": "adv_07",
        "period": "month_4_onward",
        "support": 20,
        "metric": "adjusted_price_markup_gap",
        "observed": 250.0,
        "expected": 0.0,
        "effect": 250.0,
        "detector": "glm_lightgbm",
    }
    gap = ReviewFlag(**common, evidence={"product": "VSC", "segment": "G"})
    other_segment = ReviewFlag(
        **common, evidence={"product": "VSC", "segment": "A"}
    )
    other_product = ReviewFlag(
        **common, evidence={"product": "GAP", "segment": "G"}
    )

    assert len({gap.flag_id, other_segment.flag_id, other_product.flag_id}) == 3


def test_review_flag_carries_engine_version_and_detector_thresholds():
    flag = ReviewFlag(
        pattern_id="payment_packing",
        risk_category="compliance",
        entity_scope="store",
        entity_id="store_3",
        period="all",
        support=20,
        metric="packing_rate",
        observed=0.2,
        expected=0.01,
        effect=0.19,
        detector="rule_payment_packing",
        thresholds={"minimum_store_packing_share": 0.08},
    )

    payload = flag.to_dict()
    assert payload["model_version"]
    assert payload["thresholds"]["minimum_store_packing_share"] == 0.08


def test_rulebook_captures_configurable_process_thresholds():
    rules = load_rulebook()

    assert rules["gap_low_ltv"]["ltv_threshold"] == 0.8
    assert rules["payment_packing"]["budget_tolerance"] == 5
    assert rules["store_wide_payment_packing"]["minimum_advisors"] == 10
    assert rules["shrinkage"]["prior_weight"] == 20
    for rule_id in (
        "gap_low_ltv",
        "payment_packing",
        "store_wide_payment_packing",
        "late_product_addition",
        "budget_hugging",
        "skipped_menu",
        "early_cancellation",
    ):
        citation = rules[rule_id]["citation"]
        assert citation["document"]
        assert citation["section"]
        assert citation["source"]
        assert citation["url"].startswith("https://")
