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


def test_payment_packing_requires_both_budget_proximity_and_late_addition():
    deals = pd.DataFrame(
        [
            {
                "deal_id": "early_add",
                "store_id": "store_1",
                "advisor_id": "adv_01",
                "month": 1,
                "primary_product": "VSC",
                "ltv": 1.0,
                "product_attached": True,
                "final_payment": 500.0,
                "stated_budget": 502.0,
                "payment_agreed_at_sec": 1800,
                "product_added_at_sec": 1200,
                "menu_shown": True,
                "cancelled_within_90_days": False,
            },
            {
                "deal_id": "far_from_budget",
                "store_id": "store_1",
                "advisor_id": "adv_02",
                "month": 1,
                "primary_product": "VSC",
                "ltv": 1.0,
                "product_attached": True,
                "final_payment": 500.0,
                "stated_budget": 520.0,
                "payment_agreed_at_sec": 1800,
                "product_added_at_sec": 2000,
                "menu_shown": True,
                "cancelled_within_90_days": False,
            },
            {
                "deal_id": "packed",
                "store_id": "store_1",
                "advisor_id": "adv_03",
                "month": 1,
                "primary_product": "VSC",
                "ltv": 1.0,
                "product_attached": True,
                "final_payment": 500.0,
                "stated_budget": 502.0,
                "payment_agreed_at_sec": 1800,
                "product_added_at_sec": 2000,
                "menu_shown": True,
                "cancelled_within_90_days": False,
            },
        ]
    )

    flags = detect_rule_flags(deals)
    packing = [flag for flag in flags if flag.pattern_id == "payment_packing"]

    assert len(packing) == 1
    assert packing[0].support == 1
    assert packing[0].evidence["deal_ids"] == ["packed"]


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


def test_rulebook_captures_configurable_process_thresholds():
    rules = load_rulebook()

    assert rules["gap_low_ltv"]["ltv_threshold"] == 0.8
    assert rules["payment_packing"]["budget_tolerance"] == 5
    assert rules["store_wide_payment_packing"]["minimum_advisors"] == 10
    assert rules["shrinkage"]["prior_weight"] == 20
