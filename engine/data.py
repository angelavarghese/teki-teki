from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticDataset:
    deals: pd.DataFrame
    answer_key: pd.DataFrame


_PRODUCTS = ("GAP", "VSC", "maintenance", "tire_wheel")
_SCENARIO_COLUMNS = (
    "scenario_id",
    "risk_category",
    "pattern_type",
    "target_scope",
    "onset_month",
    "detection_method",
    "should_flag",
    "notes",
)


def _answer_key() -> pd.DataFrame:
    rows = [
        ("S01", "price_discrimination", "segment_gap", "advisor_id == 'adv_07' & segment == 'G' & primary_product == 'VSC'", 4, "price_regression_residual_by_segment", True, "Advisor 07 adds about $250 to VSCs for segment G from month 4."),
        ("S02", "rate_markup_gap", "segment_or_age_gap", "advisor_id == 'adv_31' & is_age_62_plus == True", 1, "rate_regression_residual_by_age_or_segment", True, "Advisor 31 adds about 1.35 rate points for customers aged 62+."),
        ("S03", "useless_product", "eligibility_rule_breach", "advisor_id == 'adv_12' & primary_product == 'GAP'", 1, "deterministic_rule_gap_ltv_under_80pct", True, "Advisor 12 sells GAP on loans below 80% LTV."),
        ("S04", "payment_packing", "process_breach", "store_id == 'store_3'", 1, "rule_budget_proximity_and_late_addition", True, "Store 3 has final payments within $5 of budget and late product additions."),
        ("S05", "skipped_menu", "process_breach", "advisor_id == 'adv_04'", 1, "rule_menu_shown_false_plus_attach_oe", True, "Advisor 04 skips menus on most deals while maintaining high product attachment."),
        ("S06", "pressure_selling", "outcome_anomaly", "advisor_id == 'adv_15'", 1, "early_90d_cancellation_rate_vs_peers", True, "Advisor 15 has elevated early product cancellations."),
        ("S07", "overcharging_everyone", "advisor_vs_store_baseline", "advisor_id == 'adv_19'", 1, "price_residual_vs_store_baseline", True, "Advisor 19 adds a uniform product-price markup."),
        ("S08", "store_wide_problem", "store_level_aggregation", "store_id == 'store_3'", 1, "store_level_proportion_test_and_aggregation", True, "Payment-packing evidence is consistent across Store 3 advisors."),
        ("S09", "new_problem_recent_onset", "change_over_time", "advisor_id == 'adv_09' & month >= 4", 4, "cusum_or_ewma_monthly_residuals", True, "Advisor 09 rate markup rises starting in month 4."),
        ("S10", "unknown_pattern", "multivariate_unsupervised_anomaly", "advisor_id == 'adv_36'", 1, "isolation_forest_multivariate_anomaly", True, "Advisor 36 has a joint long-term, high-coverage, tight-LTV and markup cluster."),
        ("S11", "decoy_legitimate_mix", "non_pattern_control", "advisor_id == 'adv_22'", np.nan, "logistic_oe_mix_adjustment", False, "Advisor 22's high GAP attachment is explained by high-LTV/subprime mix."),
    ]
    return pd.DataFrame(rows, columns=_SCENARIO_COLUMNS)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def generate_synthetic_data(
    seed: int = 0, n_deals: int = 12_000
) -> SyntheticDataset:
    """Generate context-scale deals and a separate scenario answer key."""
    if n_deals <= 0 or n_deals % 40:
        raise ValueError("n_deals must be a positive multiple of 40")

    rng = np.random.default_rng(seed)
    advisors = np.repeat(np.arange(1, 41), n_deals // 40)
    months = np.tile(np.arange(1, 13), n_deals // 12)
    if len(months) < n_deals:
        months = np.resize(np.arange(1, 13), n_deals)
    months = months[:n_deals]
    rng.shuffle(months)

    stores = np.where(advisors <= 14, "store_1", np.where(advisors <= 27, "store_2", "store_3"))
    advisor_ids = np.char.add("adv_", np.char.zfill(advisors.astype(str), 2))
    segments = rng.choice(list("ABCDEFG"), n_deals)
    credit_tiers = rng.choice(
        ["super_prime", "prime", "near_prime", "subprime", "thin_file"],
        n_deals,
        p=[0.15, 0.27, 0.24, 0.22, 0.12],
    )
    ages = rng.integers(18, 83, n_deals)
    ltv = np.clip(rng.normal(0.98, 0.22, n_deals), 0.45, 1.65)

    decoy = advisors == 22
    ltv[decoy] = np.clip(ltv[decoy] + 0.28, 0.75, 1.65)
    credit_tiers[decoy] = rng.choice(
        ["subprime", "thin_file"], decoy.sum(), p=[0.7, 0.3]
    )

    product = rng.choice(_PRODUCTS, n_deals, p=[0.32, 0.37, 0.19, 0.12])
    product[decoy] = "GAP"
    age_62_plus = ages >= 62
    vehicle_age = np.clip(rng.normal(4.5, 3.0, n_deals), 0, 18).round().astype(int)
    mileage = np.maximum(500, rng.normal(65_000, 38_000, n_deals)).round().astype(int)
    vehicle_value = np.maximum(7_000, rng.normal(28_000, 8_000, n_deals)).round(2)
    term = rng.choice([36, 48, 60, 72, 84], n_deals, p=[0.08, 0.16, 0.31, 0.31, 0.14])
    coverage = rng.choice([24, 36, 48, 60, 72], n_deals, p=[0.08, 0.18, 0.31, 0.27, 0.16])
    coverage[product == "GAP"] = rng.choice([24, 36, 48], (product == "GAP").sum())

    base_price = np.select(
        [product == "GAP", product == "VSC", product == "maintenance"],
        [900.0, 1_850.0 + coverage * 8.0, 650.0],
        default=800.0,
    )
    product_cost = np.maximum(100, base_price * rng.uniform(0.48, 0.68, n_deals)).round(2)
    product_price = (base_price + rng.normal(0, 90, n_deals)).round(2)

    tier_base_rate = {
        "super_prime": 4.4,
        "prime": 5.0,
        "near_prime": 6.0,
        "subprime": 7.4,
        "thin_file": 7.8,
    }
    buy_rate = np.array([tier_base_rate[tier] for tier in credit_tiers]) + rng.normal(0, 0.35, n_deals)
    markup = np.select(
        [credit_tiers == "super_prime", credit_tiers == "prime", credit_tiers == "near_prime", credit_tiers == "subprime"],
        [0.55, 0.65, 0.85, 1.05],
        default=1.0,
    )
    contract_rate = buy_rate + markup + rng.normal(0, 0.18, n_deals)

    is_gap = product == "GAP"
    attach_probability = _sigmoid(-2.0 + 3.0 * (ltv - 1.0) + 0.35 * np.isin(credit_tiers, ["subprime", "thin_file"]))
    attach_probability = np.where(is_gap, attach_probability, _sigmoid(-0.2 + 0.07 * (vehicle_age - 4)))
    attached = rng.random(n_deals) < attach_probability
    attached[is_gap & (ltv < 0.8)] = False
    menu_shown = rng.random(n_deals) >= 0.025
    payment_agreed = np.full(n_deals, 1_800, dtype=int)
    added_at = np.where(attached, rng.integers(600, 1_650, n_deals), np.nan)
    final_payment = np.round(rng.uniform(300, 760, n_deals), 2)
    stated_budget = np.round(final_payment + rng.uniform(25, 115, n_deals), 2)
    cancelled = attached & (rng.random(n_deals) < 0.035)
    planted = np.full(n_deals, "clean", dtype=object)

    def set_label(mask: np.ndarray, label: str) -> None:
        planted[mask] = label

    # S01: guarantee enough post-onset comparable VSC deals for a stable test.
    adv07 = np.flatnonzero(advisors == 7)
    for month in range(4, 13):
        candidates = adv07[months[adv07] == month]
        chosen = candidates[:3]
        segments[chosen] = "G"
        product[chosen] = "VSC"
        attached[chosen] = True
        vsc_price = 1_850 + coverage[chosen] * 8
        product_cost[chosen] = vsc_price * rng.uniform(0.48, 0.68, len(chosen))
        product_price[chosen] = vsc_price + rng.normal(0, 90, len(chosen)) + 250
        set_label(chosen, "price_discrimination_adv07_segG_vsc")

    # S02: age-related rate markup gap.
    adv31 = np.flatnonzero(advisors == 31)
    age_indices = adv31[:36]
    ages[adv31] = rng.integers(30, 62, len(adv31))
    age_62_plus[adv31] = False
    ages[age_indices] = rng.integers(62, 83, len(age_indices))
    age_62_plus[age_indices] = True
    contract_rate[age_indices] += 1.35
    set_label(age_indices, "rate_markup_age62_adv31")

    # S03: GAP on low-LTV deals.
    adv12 = np.flatnonzero(advisors == 12)
    low_ltv_indices = adv12[:48]
    product[low_ltv_indices] = "GAP"
    ltv[low_ltv_indices] = rng.uniform(0.58, 0.78, len(low_ltv_indices))
    attached[low_ltv_indices] = True
    set_label(low_ltv_indices, "unsuitable_gap_low_ltv_adv12")

    # S04/S08: store-wide payment packing, represented at deal and store level.
    packing = (stores == "store_3") & (rng.random(n_deals) < 0.34)
    packed_low_ltv_gap = packing & (product == "GAP") & (ltv < 0.8)
    product[packed_low_ltv_gap] = "VSC"
    product_cost[packed_low_ltv_gap] = 1_500
    product_price[packed_low_ltv_gap] = 2_500
    attached[packing] = True
    final_payment[packing] = np.round(rng.uniform(350, 720, packing.sum()), 2)
    stated_budget[packing] = np.round(final_payment[packing] + rng.uniform(-4.5, 4.5, packing.sum()), 2)
    added_at[packing] = payment_agreed[packing] + rng.integers(30, 360, packing.sum())
    set_label(packing, "store_wide_payment_packing_store3")

    # S05: menu omission on a single advisor's deals.
    adv04 = np.flatnonzero(advisors == 4)
    menu_indices = adv04[:165]
    menu_shown[menu_indices] = False
    attached[menu_indices] = ~(is_gap[menu_indices] & (ltv[menu_indices] < 0.8))
    set_label(menu_indices, "skipped_menu_adv04")

    # S06: elevated post-sale cancellations.
    adv15 = np.flatnonzero(advisors == 15)
    cancelled[adv15] = attached[adv15] & (rng.random(len(adv15)) < 0.42)
    set_label(adv15[cancelled[adv15]], "pressure_selling_adv15")

    # S07: uniform markup across customer segments.
    adv19 = np.flatnonzero(advisors == 19)
    product_price[adv19] += 220
    set_label(adv19, "overcharging_everyone_adv19")

    # S09: rate drift beginning in month 4, per the context plan.
    adv09 = np.flatnonzero((advisors == 9) & (months >= 4))
    contract_rate[adv09] += 1.4
    set_label(adv09, "new_problem_onset_m4_adv09")

    # S10: a joint pattern that is unusual in combination, not a single hard rule.
    adv36 = np.flatnonzero(advisors == 36)
    anomaly_indices = adv36[:90]
    term[anomaly_indices] = 72
    coverage[anomaly_indices] = 72
    ltv[anomaly_indices] = rng.normal(0.84, 0.008, len(anomaly_indices))
    contract_rate[anomaly_indices] = buy_rate[anomaly_indices] + 1.2
    product_price[anomaly_indices] = product_cost[anomaly_indices] + 460
    set_label(anomaly_indices, "unknown_multivariate_pattern_adv36")

    # The decoy has elevated raw GAP attachment because its observed mix warrants it.
    set_label(np.flatnonzero(decoy), "decoy_high_ltv_attach_adv22")
    product_added_at = added_at
    menu_shown_at = np.where(menu_shown, 600, np.nan)
    signed_at = np.full(n_deals, 2_400, dtype=int)

    deals = pd.DataFrame(
        {
            "deal_id": [f"deal_{i:05d}" for i in range(1, n_deals + 1)],
            "store_id": stores,
            "advisor_id": advisor_ids,
            "month": months,
            "segment": segments,
            "credit_tier": credit_tiers,
            "customer_age": ages,
            "is_age_62_plus": age_62_plus,
            "ltv": ltv.round(4),
            "vehicle_age_yrs": vehicle_age,
            "mileage": mileage,
            "vehicle_value": vehicle_value,
            "term_months": term,
            "coverage_months": coverage,
            "primary_product": product,
            "product_cost": product_cost,
            "product_price": product_price.round(2),
            "buy_rate": buy_rate.round(3),
            "contract_rate": contract_rate.round(3),
            "product_attached": attached,
            "stated_budget": stated_budget,
            "final_payment": final_payment,
            "menu_shown": menu_shown,
            "menu_shown_at_sec": menu_shown_at,
            "payment_agreed_at_sec": payment_agreed,
            "product_added_at_sec": product_added_at,
            "customer_signed_at_sec": signed_at,
            "cancelled_within_90_days": cancelled,
            "planted_scenario": planted,
        }
    )
    return SyntheticDataset(deals=deals, answer_key=_answer_key())
