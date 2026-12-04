from __future__ import annotations

from importlib.resources import files

import pandas as pd
import yaml
from statsmodels.stats.proportion import proportions_ztest

from engine.statistics import benjamini_hochberg
from engine.types import ReviewFlag


def load_rulebook() -> dict:
    contents = files("engine").joinpath("rules.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(contents)
    if not isinstance(config, dict) or not isinstance(config.get("rules"), dict):
        raise ValueError("Rulebook must contain a rules mapping")
    return config["rules"]


def _flag(
    *,
    pattern_id: str,
    risk_category: str,
    entity_scope: str,
    entity_id: str,
    support: int,
    metric: str,
    observed: float | None,
    effect: float | None,
    detector: str,
    evidence: dict,
    thresholds: dict | None = None,
) -> ReviewFlag:
    return ReviewFlag(
        pattern_id=pattern_id,
        risk_category=risk_category,
        entity_scope=entity_scope,
        entity_id=str(entity_id),
        period="all",
        support=support,
        metric=metric,
        observed=observed,
        expected=None,
        effect=effect,
        detector=detector,
        evidence=evidence,
        thresholds=thresholds or {},
    )


def detect_rule_flags(
    deals: pd.DataFrame, rules: dict | None = None
) -> list[ReviewFlag]:
    """Find deterministic deal exceptions and high-support process patterns."""
    rules = rules or load_rulebook()
    flags: list[ReviewFlag] = []
    gap_threshold = float(rules["gap_low_ltv"]["ltv_threshold"])
    low_ltv_gap = deals[
        (deals["primary_product"] == "GAP")
        & deals["product_attached"].astype(bool)
        & (deals["ltv"] < gap_threshold)
    ]
    for advisor, group in low_ltv_gap.groupby("advisor_id", sort=True):
        flags.append(
            _flag(
                pattern_id="unsuitable_gap",
                risk_category="compliance",
                entity_scope="advisor",
                entity_id=advisor,
                support=len(group),
                metric="attached_gap_below_80_ltv",
                observed=float(len(group)),
                effect=None,
                detector="rule_gap_low_ltv",
                evidence={
                    "deal_ids": group["deal_id"].astype(str).tolist(),
                    "ltv_threshold": gap_threshold,
                },
                thresholds={"ltv_threshold": gap_threshold},
            )
        )

    packing_rule = rules["payment_packing"]
    budget_tolerance = float(packing_rule["budget_tolerance"])
    near_budget = (
        (deals["final_payment"] - deals["stated_budget"]).abs() <= budget_tolerance
    )
    late_addition = (
        deals["product_attached"].astype(bool)
        & deals["product_added_at_sec"].gt(deals["payment_agreed_at_sec"])
    )
    if not packing_rule["require_late_addition"]:
        late_addition = deals["product_attached"].astype(bool)
    packed = deals[near_budget & late_addition]
    packing_tests: list[dict] = []
    for store, group in deals.groupby("store_id", sort=True):
        peers = deals[deals["store_id"] != store]
        if len(group) < int(rules["budget_hugging"]["minimum_deals"]) or peers.empty:
            continue
        store_count = int((near_budget.loc[group.index] & late_addition.loc[group.index]).sum())
        peer_count = int((near_budget.loc[peers.index] & late_addition.loc[peers.index]).sum())
        statistic, p_value = proportions_ztest(
            [store_count, peer_count],
            [len(group), len(peers)],
            alternative="larger",
        )
        packing_tests.append(
            {
                "store": store,
                "group": group,
                "peers": peers,
                "store_count": store_count,
                "peer_count": peer_count,
                "store_rate": store_count / len(group),
                "peer_rate": peer_count / len(peers),
                "z_score": float(statistic),
                "p_value": float(p_value),
            }
        )

    q_values = benjamini_hochberg([item["p_value"] for item in packing_tests])
    for item, q_value in zip(packing_tests, q_values, strict=True):
        store = item["store"]
        group = item["group"]
        peers = item["peers"]
        store_rate = item["store_rate"]
        peer_rate = item["peer_rate"]
        packed_group = packed[packed["store_id"] == store]
        budget_hugging_rate = float(near_budget.loc[group.index].mean())
        peer_budget_hugging_rate = float(near_budget.loc[peers.index].mean())
        late_addition_rate = float(late_addition.loc[group.index].mean())
        peer_late_addition_rate = float(late_addition.loc[peers.index].mean())
        budget_rule = rules["budget_hugging"]
        late_rule = rules["late_product_addition"]
        if (
            len(group) < int(rules["payment_packing"]["minimum_store_deals"])
            or len(group) < int(budget_rule["minimum_deals"])
            or len(group) < int(late_rule["minimum_deals"])
            or budget_hugging_rate - peer_budget_hugging_rate
            < float(budget_rule["minimum_share_over_peers"])
            or late_addition_rate - peer_late_addition_rate
            < float(late_rule["minimum_share_over_peers"])
            or store_rate
            < float(rules["payment_packing"]["minimum_store_packing_share"])
            or store_rate <= peer_rate
            or q_value >= float(rules["multiple_testing"]["alpha"])
        ):
            continue
        flags.append(
            _flag(
                pattern_id="payment_packing",
                risk_category="compliance",
                entity_scope="store",
                entity_id=store,
                support=len(packed_group),
                metric="late_addition_and_budget_hugging_rate",
                observed=store_rate,
                effect=store_rate - peer_rate,
                detector="rule_payment_packing",
                evidence={
                    "deal_ids": packed_group["deal_id"].astype(str).tolist()[:100],
                    "affected_advisors": int(packed_group["advisor_id"].nunique()),
                    "budget_tolerance": budget_tolerance,
                    "budget_hugging_rate": float(
                        budget_hugging_rate
                    ),
                    "comparison_budget_hugging_rate": peer_budget_hugging_rate,
                    "late_addition_rate": float(
                        late_addition_rate
                    ),
                    "comparison_late_addition_rate": peer_late_addition_rate,
                    "packing_rate": store_rate,
                    "comparison_store_rate": peer_rate,
                    "z_score": item["z_score"],
                    "p_value": item["p_value"],
                    "q_value": float(q_value),
                },
                thresholds={
                    "minimum_store_packing_share": float(
                        rules["payment_packing"]["minimum_store_packing_share"]
                    ),
                    "minimum_component_share_over_peers": max(
                        float(budget_rule["minimum_share_over_peers"]),
                        float(late_rule["minimum_share_over_peers"]),
                    ),
                    "fdr_alpha": float(rules["multiple_testing"]["alpha"]),
                },
            )
        )

        per_advisor = packed_group.groupby("advisor_id")["deal_id"].size()
        store_rule = rules["store_wide_payment_packing"]
        advisors_with_pattern = int(
            (per_advisor >= int(store_rule["minimum_deals_per_advisor"])).sum()
        )
        if advisors_with_pattern >= int(store_rule["minimum_advisors"]):
            flags.append(
                _flag(
                    pattern_id="store_wide_payment_packing",
                    risk_category="compliance",
                    entity_scope="store",
                    entity_id=store,
                    support=len(packed_group),
                    metric="advisors_with_at_least_three_packing_deals",
                    observed=float(advisors_with_pattern),
                    effect=None,
                    detector="rule_store_aggregation",
                    evidence={
                        "affected_advisors": advisors_with_pattern,
                        "store_advisor_total": int(group["advisor_id"].nunique()),
                    },
                    thresholds={
                        "minimum_deals_per_advisor": int(
                            store_rule["minimum_deals_per_advisor"]
                        ),
                        "minimum_advisors": int(store_rule["minimum_advisors"]),
                    },
                )
            )

    menu_rule = rules["skipped_menu"]
    for advisor, group in deals.groupby("advisor_id", sort=True):
        if len(group) < int(menu_rule["minimum_deals"]):
            continue
        menu_rate = float((~group["menu_shown"].astype(bool)).mean())
        attach_rate = float(group["product_attached"].astype(bool).mean())
        if (
            menu_rate >= float(menu_rule["minimum_not_shown_rate"])
            and attach_rate >= float(menu_rule["minimum_attach_rate"])
        ):
            flags.append(
                _flag(
                    pattern_id="skipped_menu",
                    risk_category="compliance",
                    entity_scope="advisor",
                    entity_id=advisor,
                    support=len(group),
                    metric="menu_not_shown_rate",
                    observed=menu_rate,
                    effect=menu_rate,
                    detector="rule_menu_omission_rate",
                    evidence={"menu_not_shown_rate": menu_rate, "attach_rate": attach_rate},
                    thresholds={
                        "minimum_deals": int(menu_rule["minimum_deals"]),
                        "minimum_not_shown_rate": float(
                            menu_rule["minimum_not_shown_rate"]
                        ),
                        "minimum_attach_rate": float(menu_rule["minimum_attach_rate"]),
                    },
                )
            )

        attached = group[group["product_attached"].astype(bool)]
        cancellation_rule = rules["early_cancellation"]
        if len(attached) < int(cancellation_rule["minimum_attached_deals"]):
            continue
        cancellation_rate = float(attached["cancelled_within_90_days"].astype(bool).mean())
        if cancellation_rate >= float(cancellation_rule["minimum_cancellation_rate"]):
            flags.append(
                _flag(
                    pattern_id="pressure_selling",
                    risk_category="compliance",
                    entity_scope="advisor",
                    entity_id=advisor,
                    support=len(attached),
                    metric="cancellation_within_90_days_rate",
                    observed=cancellation_rate,
                    effect=cancellation_rate,
                    detector="rule_cancellation_rate",
                    evidence={"cancelled_deals": int(attached["cancelled_within_90_days"].sum())},
                    thresholds={
                        "minimum_attached_deals": int(
                            cancellation_rule["minimum_attached_deals"]
                        ),
                        "minimum_cancellation_rate": float(
                            cancellation_rule["minimum_cancellation_rate"]
                        ),
                    },
                )
            )

    return flags
