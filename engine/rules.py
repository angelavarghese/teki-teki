from __future__ import annotations

from importlib.resources import files

import pandas as pd
import yaml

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
            )
        )

    packing_rule = rules["payment_packing"]
    budget_tolerance = float(packing_rule["budget_tolerance"])
    packed = deals[
        (deals["final_payment"] - deals["stated_budget"]).abs().le(budget_tolerance)
        & deals["product_attached"].astype(bool)
    ]
    if packing_rule["require_late_addition"]:
        packed = packed[
            packed["product_added_at_sec"].gt(packed["payment_agreed_at_sec"])
        ]
    for store, group in packed.groupby("store_id", sort=True):
        flags.append(
            _flag(
                pattern_id="payment_packing",
                risk_category="compliance",
                entity_scope="store",
                entity_id=store,
                support=len(group),
                metric="late_additions_with_payment_within_5_dollars_of_budget",
                observed=float(len(group)),
                effect=None,
                detector="rule_payment_packing",
                evidence={
                    "deal_ids": group["deal_id"].astype(str).tolist()[:100],
                    "affected_advisors": int(group["advisor_id"].nunique()),
                    "budget_tolerance": budget_tolerance,
                },
            )
        )

        per_advisor = group.groupby("advisor_id")["deal_id"].size()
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
                    support=len(group),
                    metric="advisors_with_at_least_three_packing_deals",
                    observed=float(advisors_with_pattern),
                    effect=None,
                    detector="rule_store_aggregation",
                    evidence={"affected_advisors": advisors_with_pattern},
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
                )
            )

    return flags
