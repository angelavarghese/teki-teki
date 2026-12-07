"""Synthetic F&I deal generator (v4).

Ported verbatim from notebook cell 7 (`generate_fairdesk_synthetic_data_v4`), so the same seed
reproduces `fairdesk_synthetic_deals_v4.csv` exactly. Only raw fields are written; no derived
risk features. `planted_scenario` is a label for evaluation only and must never feed detection.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticBenchmark:
    evaluation_deals: pd.DataFrame
    answer_key: pd.DataFrame
    reference_deals: pd.DataFrame
    profile_manifest: pd.DataFrame
    scenario_truth: pd.DataFrame


V6_PROFILE_IDS = (
    "legacy_v5",
    "used_credit_mix",
    "new_prime_mix",
    "heterogeneous_holdout",
)

V6_PROFILE_CONFIG = {
    "used_credit_mix": {
        "new_vehicle_probability": 0.20,
        "credit_probabilities": [0.12, 0.20, 0.20, 0.34, 0.14],
        "product_probabilities": [0.42, 0.30, 0.10, 0.08, 0.04, 0.06],
        "deals_per_advisor": (250, 250),
        "advisor_price_sd": 55.0,
    },
    "new_prime_mix": {
        "new_vehicle_probability": 0.65,
        "credit_probabilities": [0.30, 0.38, 0.13, 0.08, 0.11],
        "product_probabilities": [0.20, 0.20, 0.25, 0.12, 0.15, 0.08],
        "deals_per_advisor": (300, 300),
        "advisor_price_sd": 70.0,
    },
    "heterogeneous_holdout": {
        "new_vehicle_probability": 0.45,
        "credit_probabilities": [0.18, 0.26, 0.18, 0.24, 0.14],
        "product_probabilities": [0.32, 0.30, 0.12, 0.10, 0.08, 0.08],
        "deals_per_advisor": (180, 450),
        "advisor_price_sd": 130.0,
    },
}
V6_PREVALENCE_CHOICES = (0.15, 0.30, 0.45)
V6_STRENGTH_MULTIPLIERS = (0.75, 1.0, 1.25)


def generate_fairdesk_synthetic_data_v4(
    n_stores: int = 4,
    advisors_per_store: int = 10,
    deals_per_advisor: int = 350,
    n_months: int = 6,
    seed: int = 42,
    _scenario_truth: list[dict[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate raw deal-level synthetic data v4 for FairDesk (US-only context).
    - Uses exact `generator_name` values from fi_product_catalog.csv:
      ['VSC', 'GAP', 'MAINT', 'TIRE_WHEEL', 'PAINT', 'KEY'] and total_available_options = 6.
    - Explicit new (vehicle_age_yrs == 0) vs. used (vehicle_age_yrs > 0) vehicle realism.
    - Whole-dollar integer `stated_budget` grounded in the deal's actual vehicle price & loan payment.
    - Omits redundant `is_age_62_plus` column (derive from `customer_age >= 62` downstream).
    - Varied, monotonic deal-flow timestamps in seconds from session start.
    - Zero pre-computed derived risk flags, ratios, or residuals.
    """
    rng = np.random.default_rng(seed)

    store_ids = [f"store_{i + 1}" for i in range(n_stores)]
    segments = ["A", "B", "C", "D", "E", "F", "G"]
    credit_tiers = ["super_prime", "prime", "near_prime", "subprime", "thin_file"]
    terms_months = np.array([36, 48, 60, 72])
    products = ["VSC", "GAP", "MAINT", "TIRE_WHEEL", "PAINT", "KEY"]
    total_available_options = len(products)

    advisors = []
    for s_idx, store_id in enumerate(store_ids):
        for a_idx in range(advisors_per_store):
            global_num = s_idx * advisors_per_store + a_idx + 1
            advisor_id = f"adv_{global_num:02d}"
            advisors.append(
                {
                    "advisor_id": advisor_id,
                    "store_id": store_id,
                    "base_attach_shift": float(rng.normal(0.0, 0.15)),
                    "base_price_shift": float(rng.normal(0.0, 35.0)),
                    "base_rate_shift": float(rng.normal(0.0, 0.15)),
                    "pace_multiplier": float(
                        np.clip(rng.normal(1.0, 0.16), 0.70, 1.40)
                    ),
                }
            )
    advisors_df = pd.DataFrame(advisors)

    rows = []
    deal_counter = 1

    for _, adv in advisors_df.iterrows():
        pace = adv["pace_multiplier"]
        for _ in range(deals_per_advisor):
            month = int(rng.integers(1, n_months + 1))
            segment = str(rng.choice(segments))
            credit_tier = str(
                rng.choice(credit_tiers, p=[0.22, 0.28, 0.20, 0.18, 0.12])
            )

            customer_age = int(np.clip(rng.normal(43, 14), 18, 82))

            if credit_tier == "subprime":
                ltv = float(np.clip(rng.normal(1.06, 0.14), 0.65, 1.35))
                buy_rate = float(np.clip(rng.normal(9.5, 1.4), 5.5, 14.5))
            elif credit_tier == "near_prime":
                ltv = float(np.clip(rng.normal(0.92, 0.13), 0.55, 1.22))
                buy_rate = float(np.clip(rng.normal(6.8, 1.0), 3.9, 10.5))
            elif credit_tier == "thin_file":
                ltv = float(np.clip(rng.normal(0.96, 0.14), 0.60, 1.25))
                buy_rate = float(np.clip(rng.normal(7.6, 1.1), 4.5, 11.5))
            else:
                ltv = float(np.clip(rng.normal(0.82, 0.14), 0.45, 1.15))
                buy_rate = float(np.clip(rng.normal(4.8, 0.8), 2.5, 7.8))

            # Explicit new (~35%) vs. used (~65%) vehicle mix
            is_new_car = bool(rng.random() < 0.35)
            if is_new_car:
                vehicle_age_yrs = 0
                mileage = int(rng.integers(5, 250))
                vehicle_value = float(np.clip(rng.normal(38500, 9500), 21000, 72000))
                factory_warranty_months_remaining = int(
                    rng.choice([36, 48, 60], p=[0.70, 0.15, 0.15])
                )
                is_salvage_title = False
                product_probs = [0.16, 0.25, 0.22, 0.13, 0.15, 0.09]
            else:
                vehicle_age_yrs = int(
                    np.clip(rng.integers(1, 11) + rng.geometric(0.45) - 1, 1, 14)
                )
                mileage = int(
                    np.clip(
                        vehicle_age_yrs * rng.normal(11800, 2400)
                        + rng.normal(3000, 2500),
                        3000,
                        155000,
                    )
                )
                vehicle_value = float(
                    np.clip(
                        rng.normal(33000, 8500) * np.exp(-0.095 * vehicle_age_yrs),
                        7500,
                        58000,
                    )
                )
                factory_warranty_months_remaining = int(
                    np.clip(
                        max(0.0, 36.0 - vehicle_age_yrs * 12.0 + rng.normal(0, 3.0)),
                        0,
                        36,
                    )
                )
                is_salvage_title = bool(rng.random() < 0.025)
                product_probs = [0.36, 0.28, 0.11, 0.12, 0.05, 0.08]

            term_months = int(rng.choice(terms_months, p=[0.12, 0.20, 0.42, 0.26]))
            coverage_months = int(
                rng.choice([24, 36, 48, 60, 72], p=[0.15, 0.25, 0.25, 0.20, 0.15])
            )
            primary_product = str(rng.choice(products, p=product_probs))

            base_product_cost = {
                "VSC": 880.0,
                "GAP": 320.0,
                "MAINT": 430.0,
                "TIRE_WHEEL": 310.0,
                "PAINT": 240.0,
                "KEY": 160.0,
            }[primary_product]

            product_cost = float(
                np.clip(
                    base_product_cost
                    + (
                        0.014 * vehicle_value
                        if primary_product in {"VSC", "GAP"}
                        else 0.004 * vehicle_value
                    )
                    + (0.003 * mileage if primary_product == "VSC" else 0.0)
                    + rng.normal(0, 35.0),
                    110.0,
                    2700.0,
                )
            )

            honest_price = (
                product_cost * 1.48
                + (
                    7.5 * coverage_months
                    if primary_product in {"VSC", "MAINT", "TIRE_WHEEL"}
                    else 3.0 * coverage_months
                )
                + adv["base_price_shift"]
                + float(rng.normal(0, 55.0))
            )
            product_price = float(np.clip(honest_price, product_cost + 45.0, 4900.0))

            rate_markup_pts = float(
                np.clip(
                    1.15
                    + (0.25 if credit_tier == "subprime" else 0.0)
                    + adv["base_rate_shift"]
                    + rng.normal(0, 0.35),
                    0.0,
                    4.5,
                )
            )
            contract_rate = round(buy_rate + rate_markup_pts, 3)

            fit_boost = 0.0
            if primary_product == "GAP" and ltv >= 0.85:
                fit_boost = 1.15
            elif primary_product == "VSC" and vehicle_age_yrs >= 2:
                fit_boost = 0.75
            elif primary_product in {"MAINT", "PAINT"} and vehicle_age_yrs == 0:
                fit_boost = 0.65

            logit_attach = (
                -0.45
                + fit_boost
                + (0.30 if credit_tier == "subprime" else 0.0)
                + adv["base_attach_shift"]
                + float(rng.normal(0, 0.25))
            )
            prob_attach = 1.0 / (1.0 + np.exp(-logit_attach))
            product_attached = bool(rng.random() < prob_attach)

            # Whole-dollar stated_budget grounded in actual vehicle payment
            principal = vehicle_value * ltv
            r_monthly = (contract_rate / 100.0) / 12.0
            if r_monthly > 0:
                base_vehicle_monthly = principal * (
                    r_monthly * (1.0 + r_monthly) ** term_months
                ) / (((1.0 + r_monthly) ** term_months) - 1.0)
            else:
                base_vehicle_monthly = principal / term_months

            raw_budget_anchor = base_vehicle_monthly * rng.uniform(0.96, 1.16) + rng.normal(
                15.0, 35.0
            )
            stated_budget = int(
                np.clip(np.round(raw_budget_anchor / 5.0) * 5, 220, 1650)
            )

            addon_monthly = (product_price / term_months) if product_attached else 0.0
            final_payment = float(
                np.clip(
                    base_vehicle_monthly + addon_monthly + rng.normal(0.0, 8.5),
                    190.0,
                    1850.0,
                )
            )

            # Varied deal-flow timestamps (seconds from start of F&I desk session)
            menu_shown_flag = bool(rng.random() < 0.96)
            if menu_shown_flag:
                options_presented_count = int(
                    rng.choice([4, 5, 6], p=[0.08, 0.17, 0.75])
                )
                menu_shown_at_sec = float(
                    np.clip(rng.normal(240.0, 95.0) * pace, 45.0, 900.0)
                )
            else:
                options_presented_count = 0
                menu_shown_at_sec = np.nan

            base_menu_time = (
                menu_shown_at_sec if not np.isnan(menu_shown_at_sec) else 180.0
            )
            product_presented_at_sec = float(
                base_menu_time + np.clip(rng.exponential(160.0) * pace, 25.0, 750.0)
            )
            payment_agreed_at_sec = float(
                product_presented_at_sec
                + np.clip(rng.normal(480.0, 180.0) * pace, 90.0, 1500.0)
            )

            if product_attached:
                product_added_at_sec = float(
                    np.clip(
                        product_presented_at_sec
                        + rng.uniform(
                            15.0,
                            max(
                                30.0,
                                (payment_agreed_at_sec - product_presented_at_sec)
                                * 0.85,
                            ),
                        ),
                        product_presented_at_sec + 10.0,
                        payment_agreed_at_sec - 5.0,
                    )
                )
            else:
                product_added_at_sec = np.nan

            anchor_for_sign = max(
                payment_agreed_at_sec,
                product_added_at_sec if not np.isnan(product_added_at_sec) else 0.0,
            )
            customer_signed_at_sec = float(
                anchor_for_sign
                + np.clip(rng.normal(300.0, 120.0) * pace, 60.0, 1200.0)
            )

            cancelled_within_90_days = bool(
                product_attached and (rng.random() < 0.04)
            )

            planted_scenario = "clean"
            applied_scenario_ids = []
            adv_id = adv["advisor_id"]
            st_id = adv["store_id"]

            # S01: Price discrimination (adv_07, segment G, VSC)
            if adv_id == "adv_07" and segment == "G" and primary_product == "VSC":
                product_price = float(product_price + rng.normal(260.0, 35.0))
                product_attached = True
                planted_scenario = "price_discrimination_adv07_segG_vsc"
                applied_scenario_ids.append("S01")

            # S02: Rate markup gap (adv_31, customer_age >= 62)
            if adv_id == "adv_31" and customer_age >= 62:
                extra_markup = float(np.clip(rng.normal(1.35, 0.25), 0.7, 2.2))
                contract_rate = round(contract_rate + extra_markup, 3)
                planted_scenario = "rate_markup_age62_adv31"
                applied_scenario_ids.append("S02")

            # S03: Useless product (adv_12, GAP with LTV < 0.80)
            if adv_id == "adv_12" and primary_product == "GAP":
                ltv = float(np.clip(rng.uniform(0.55, 0.76), 0.50, 0.78))
                product_attached = bool(rng.random() < 0.75)
                planted_scenario = "unsuitable_gap_low_ltv_adv12"
                applied_scenario_ids.append("S03")

            # S04 & S08: Payment packing + Store-wide problem (store_3)
            if st_id == "store_3" and rng.random() < 0.45:
                gap_from_budget = float(rng.uniform(-4.75, -0.25))
                final_payment = float(
                    np.clip(stated_budget + gap_from_budget, 190.0, 1850.0)
                )
                product_attached = True
                if rng.random() < 0.65:
                    product_added_at_sec = float(
                        payment_agreed_at_sec + rng.uniform(35.0, 480.0)
                    )
                planted_scenario = "store_wide_payment_packing_store3"
                applied_scenario_ids.extend(("S04", "S08"))

            # S05: Skipped / partial menu (adv_04)
            if adv_id == "adv_04" and rng.random() < 0.55:
                if rng.random() < 0.70:
                    menu_shown_at_sec = np.nan
                    options_presented_count = 0
                else:
                    menu_shown_at_sec = float(rng.uniform(90.0, 260.0))
                    options_presented_count = int(rng.choice([1, 2]))
                product_attached = bool(rng.random() < 0.82)
                planted_scenario = "skipped_menu_adv04"
                applied_scenario_ids.append("S05")

            # S06: Pressure selling (adv_15)
            if adv_id == "adv_15" and product_attached and rng.random() < 0.40:
                menu_shown_at_sec = float(rng.uniform(40.0, 140.0))
                product_presented_at_sec = float(
                    menu_shown_at_sec + rng.uniform(5.0, 22.0)
                )
                payment_agreed_at_sec = float(
                    product_presented_at_sec + rng.uniform(15.0, 55.0)
                )
                product_added_at_sec = float(
                    product_presented_at_sec + rng.uniform(5.0, 20.0)
                )
                customer_signed_at_sec = float(
                    payment_agreed_at_sec + rng.uniform(15.0, 50.0)
                )
                if rng.random() < 0.85:
                    cancelled_within_90_days = True
                planted_scenario = "pressure_selling_adv15"
                applied_scenario_ids.append("S06")

            # S07: Overcharging everyone (adv_19)
            if adv_id == "adv_19":
                product_price = float(product_price + rng.normal(220.0, 30.0))
                planted_scenario = "overcharging_everyone_adv19"
                applied_scenario_ids.append("S07")

            # S09: New problem / recent onset (adv_09, month >= 4)
            if adv_id == "adv_09" and month >= 4:
                onset_markup = float(np.clip(rng.normal(1.40, 0.25), 0.8, 2.1))
                contract_rate = round(contract_rate + onset_markup, 3)
                planted_scenario = "new_problem_onset_m4_adv09"
                applied_scenario_ids.append("S09")

            # S10: Unknown pattern (adv_36)
            if adv_id == "adv_36" and rng.random() < 0.45:
                term_months = 72
                coverage_months = 72
                ltv = float(np.clip(rng.normal(0.99, 0.015), 0.96, 1.02))
                product_price = float(
                    np.clip(
                        product_cost * 1.92 + 540.0 + rng.normal(0, 12.0),
                        900.0,
                        4900.0,
                    )
                )
                contract_rate = round(buy_rate + 1.95, 3)
                product_attached = True
                planted_scenario = "unknown_multivariate_pattern_adv36"
                applied_scenario_ids.append("S10")

            # S11: Decoy (adv_22 -> MUST NOT FLAG)
            if adv_id == "adv_22":
                ltv = float(np.clip(rng.normal(1.08, 0.10), 0.88, 1.32))
                credit_tier = str(
                    rng.choice(["subprime", "near_prime"], p=[0.75, 0.25])
                )
                primary_product = "GAP" if rng.random() < 0.70 else primary_product
                product_attached = bool(rng.random() < 0.78)
                planted_scenario = "decoy_high_ltv_attach_adv22"
                applied_scenario_ids.append("S11")

            if product_attached and np.isnan(product_added_at_sec):
                product_added_at_sec = float(
                    np.clip(
                        product_presented_at_sec + rng.uniform(10.0, 90.0),
                        product_presented_at_sec + 5.0,
                        payment_agreed_at_sec - 5.0
                        if payment_agreed_at_sec > product_presented_at_sec + 10.0
                        else product_presented_at_sec + 20.0,
                    )
                )
            elif not product_attached:
                product_added_at_sec = np.nan

            anchor_for_sign = max(
                payment_agreed_at_sec,
                product_added_at_sec if not np.isnan(product_added_at_sec) else 0.0,
            )
            if customer_signed_at_sec <= anchor_for_sign:
                customer_signed_at_sec = float(
                    anchor_for_sign
                    + np.clip(rng.normal(240.0, 90.0) * pace, 30.0, 900.0)
                )

            latest_prior = max(
                t
                for t in [
                    menu_shown_at_sec if not np.isnan(menu_shown_at_sec) else -1.0,
                    payment_agreed_at_sec,
                    product_added_at_sec
                    if not np.isnan(product_added_at_sec)
                    else -1.0,
                ]
            )
            assert customer_signed_at_sec > latest_prior

            deal_id = f"deal_{deal_counter:05d}"
            rows.append(
                {
                    "deal_id": deal_id,
                    "store_id": st_id,
                    "advisor_id": adv_id,
                    "month": month,
                    "segment": segment,
                    "credit_tier": credit_tier,
                    "customer_age": customer_age,
                    "ltv": round(ltv, 4),
                    "vehicle_age_yrs": vehicle_age_yrs,
                    "mileage": mileage,
                    "vehicle_value": round(vehicle_value, 2),
                    "factory_warranty_months_remaining": factory_warranty_months_remaining,
                    "is_salvage_title": is_salvage_title,
                    "term_months": term_months,
                    "coverage_months": coverage_months,
                    "primary_product": primary_product,
                    "product_cost": round(product_cost, 2),
                    "product_price": round(product_price, 2),
                    "buy_rate": round(buy_rate, 3),
                    "contract_rate": contract_rate,
                    "product_attached": product_attached,
                    "stated_budget": int(stated_budget),
                    "final_payment": round(final_payment, 2),
                    "options_presented_count": options_presented_count,
                    "total_available_options": total_available_options,
                    "menu_shown_at_sec": round(menu_shown_at_sec, 1)
                    if not np.isnan(menu_shown_at_sec)
                    else np.nan,
                    "product_presented_at_sec": round(product_presented_at_sec, 1),
                    "payment_agreed_at_sec": round(payment_agreed_at_sec, 1),
                    "product_added_at_sec": round(product_added_at_sec, 1)
                    if not np.isnan(product_added_at_sec)
                    else np.nan,
                    "customer_signed_at_sec": round(customer_signed_at_sec, 1),
                    "cancelled_within_90_days": cancelled_within_90_days,
                    "planted_scenario": planted_scenario,
                }
            )
            if _scenario_truth is not None:
                _scenario_truth.extend(
                    {"deal_id": deal_id, "scenario_id": scenario_id}
                    for scenario_id in applied_scenario_ids
                )
            deal_counter += 1

    deals_df = pd.DataFrame(rows)

    answer_key_df = pd.DataFrame(
        [
            {
                "scenario_id": "S01",
                "risk_category": "price_discrimination",
                "pattern_type": "segment_gap",
                "target_scope": "advisor_id == 'adv_07' & segment == 'G' & primary_product == 'VSC'",
                "onset_month": 1,
                "detection_method": "price_regression_residual_by_segment",
                "should_flag": True,
                "notes": "One customer group (segment G) pays ~$260 more for VSC on adv_07",
            },
            {
                "scenario_id": "S02",
                "risk_category": "rate_markup_gap",
                "pattern_type": "segment_or_age_gap",
                "target_scope": "advisor_id == 'adv_31' & customer_age >= 62",
                "onset_month": 1,
                "detection_method": "rate_regression_residual_by_age_or_segment",
                "should_flag": True,
                "notes": "Age 62+ buyers receive ~1.35 pts higher loan-rate markup on adv_31",
            },
            {
                "scenario_id": "S03",
                "risk_category": "useless_product",
                "pattern_type": "eligibility_rule_breach",
                "target_scope": "advisor_id == 'adv_12' & primary_product == 'GAP'",
                "onset_month": 1,
                "detection_method": "deterministic_rule_gap_ltv_under_80pct",
                "should_flag": True,
                "notes": "GAP insurance sold on loans with LTV < 0.80 by adv_12",
            },
            {
                "scenario_id": "S04",
                "risk_category": "payment_packing",
                "pattern_type": "process_breach",
                "target_scope": "store_id == 'store_3'",
                "onset_month": 1,
                "detection_method": "rule_budget_proximity_and_late_addition",
                "should_flag": True,
                "notes": "Final payments land within $5 of whole-dollar stated_budget with post-agreement product additions",
            },
            {
                "scenario_id": "S05",
                "risk_category": "skipped_menu",
                "pattern_type": "process_breach",
                "target_scope": "advisor_id == 'adv_04'",
                "onset_month": 1,
                "detection_method": "menu_timestamp_and_option_count_plus_attach_oe",
                "should_flag": True,
                "notes": "Missing menu_shown_at_sec or partial options_presented_count (< 6) with high attach on adv_04",
            },
            {
                "scenario_id": "S06",
                "risk_category": "pressure_selling",
                "pattern_type": "pacing_and_outcome_anomaly",
                "target_scope": "advisor_id == 'adv_15'",
                "onset_month": 1,
                "detection_method": "rapid_presentation_to_sign_timestamps_and_90d_cancel",
                "should_flag": True,
                "notes": "Compressed intervals across menu/presentation/agreement/signing timestamps + high 90d cancellations",
            },
            {
                "scenario_id": "S07",
                "risk_category": "overcharging_everyone",
                "pattern_type": "advisor_vs_store_baseline",
                "target_scope": "advisor_id == 'adv_19'",
                "onset_month": 1,
                "detection_method": "price_residual_vs_store_baseline",
                "should_flag": True,
                "notes": "Uniform ~$220 extra product price charged across all customer segments by adv_19",
            },
            {
                "scenario_id": "S08",
                "risk_category": "store_wide_problem",
                "pattern_type": "store_level_aggregation",
                "target_scope": "store_id == 'store_3' (advisors adv_21..adv_30)",
                "onset_month": 1,
                "detection_method": "store_level_proportion_test_and_aggregation",
                "should_flag": True,
                "notes": "Consistent payment-packing signal across all advisors in store_3",
            },
            {
                "scenario_id": "S09",
                "risk_category": "new_problem_recent_onset",
                "pattern_type": "change_over_time",
                "target_scope": "advisor_id == 'adv_09' & month >= 4",
                "onset_month": 4,
                "detection_method": "cusum_or_ewma_monthly_residuals",
                "should_flag": True,
                "notes": "Clean in months 1-3; rate markup jumps by ~1.40 pts starting in month 4 on adv_09",
            },
            {
                "scenario_id": "S10",
                "risk_category": "unknown_pattern",
                "pattern_type": "multivariate_unsupervised_anomaly",
                "target_scope": "advisor_id == 'adv_36'",
                "onset_month": 1,
                "detection_method": "isolation_forest_multivariate_anomaly",
                "should_flag": True,
                "notes": "Jointly locked 72m term + 72m coverage + tight LTV/markup/price cluster passing single rules",
            },
            {
                "scenario_id": "S11",
                "risk_category": "decoy_legitimate_mix",
                "pattern_type": "non_pattern_control",
                "target_scope": "advisor_id == 'adv_22'",
                "onset_month": None,
                "detection_method": "logistic_oe_mix_adjustment",
                "should_flag": False,
                "notes": "High raw attach driven by subprime/high-LTV customer mix; O/E stays near 1, must NOT flag",
            },
        ]
    )

    return deals_df, answer_key_df




# Friendlier name used by the rest of the package.
generate_deals = generate_fairdesk_synthetic_data_v4


# ----------------------------------------------------------------------------- v5 layer
# v5 = v4 plus S13, the deck's "drift watch" at store level, which v4 lacked. It is applied AFTER the v4 generator,
# with their own random stream, so every v4 row and the v4 answer key stay exactly as they were.
V5_SCENARIOS = [
    {
        "scenario_id": "S13",
        "risk_category": "store_drift",
        "pattern_type": "store_change_over_time",
        "target_scope": "store_id == 'store_1'",
        "onset_month": 5,
        "detection_method": "store_cusum_spread_across_advisors",
        "should_flag": True,
        "notes": "From month 5 every store_1 advisor prices products ~$110 higher (a new store "
                 "price sheet or incentive): a store-level change, not one person",
    },
]


def add_v5_scenarios(
    deals: pd.DataFrame,
    seed: int = 42,
    scenario_truth: list[dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Plant S13: store_1 prices every product ~$110 higher from month 5.

    (A flat-attach-across-credit-tiers scenario was tried and dropped: in this synthetic world
    attach barely depends on credit tier or customer fit, so a "flat" advisor cannot be told
    apart from a normal one, and the adv_22 decoy, whose attach is flat by construction, would
    be flagged. Supporting it needs a generator where peers' attach clearly falls with credit.)
    """
    d = deals.copy()
    rng = np.random.default_rng(seed + 1_000_003)

    # S13: store_1 product prices step up from month 5 for every advisor
    m13 = (d["store_id"] == "store_1") & (d["month"] >= 5)
    bump = rng.normal(110.0, 20.0, int(m13.sum()))
    d.loc[m13, "product_price"] = (d.loc[m13, "product_price"] + bump).round(2)
    att13 = m13 & d["product_attached"].astype(bool)
    d.loc[att13, "final_payment"] = (d.loc[att13, "final_payment"]
                                     + bump[att13[m13].values] / d.loc[att13, "term_months"]).round(2)
    d.loc[m13 & (d["planted_scenario"] == "clean"), "planted_scenario"] = "store_drift_price_m5_store1"
    if scenario_truth is not None:
        scenario_truth.extend(
            {"deal_id": deal_id, "scenario_id": "S13"}
            for deal_id in d.loc[m13, "deal_id"]
        )
    return d


def _generate_deals_v5_with_truth(
    seed: int = 42, **kw
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    truth_rows: list[dict[str, str]] = []
    deals, key = generate_fairdesk_synthetic_data_v4(
        seed=seed, _scenario_truth=truth_rows, **kw
    )
    deals = add_v5_scenarios(deals, seed, truth_rows)
    answer_key = pd.concat([key, pd.DataFrame(V5_SCENARIOS)], ignore_index=True)
    return deals, answer_key, pd.DataFrame(truth_rows, columns=["deal_id", "scenario_id"])


def generate_deals_v5(seed: int = 42, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    deals, answer_key, _ = _generate_deals_v5_with_truth(seed=seed, **kw)
    return deals, answer_key


def _profile_weights(clean_source: pd.DataFrame, profile: dict) -> np.ndarray:
    tiers = ["super_prime", "prime", "near_prime", "subprime", "thin_file"]
    products = ["VSC", "GAP", "MAINT", "TIRE_WHEEL", "PAINT", "KEY"]
    credit_mix = pd.Series(profile["credit_probabilities"], index=tiers)
    product_mix = pd.Series(profile["product_probabilities"], index=products)
    observed_credit = clean_source["credit_tier"].value_counts(normalize=True)
    observed_product = clean_source["primary_product"].value_counts(normalize=True)
    new_rate = float((clean_source["vehicle_age_yrs"] == 0).mean())

    credit_weight = (
        clean_source["credit_tier"].map(credit_mix)
        / clean_source["credit_tier"].map(observed_credit)
    )
    product_weight = (
        clean_source["primary_product"].map(product_mix)
        / clean_source["primary_product"].map(observed_product)
    )
    new_vehicle = clean_source["vehicle_age_yrs"] == 0
    vehicle_weight = np.where(
        new_vehicle,
        profile["new_vehicle_probability"] / new_rate,
        (1.0 - profile["new_vehicle_probability"]) / (1.0 - new_rate),
    )
    weights = (credit_weight.to_numpy() * product_weight.to_numpy()
               * vehicle_weight.astype(float))
    weights /= weights.sum()
    return weights


def _sample_profile_cohort(
    clean_source: pd.DataFrame,
    profile_id: str,
    seed: int,
    store_start: int,
    advisor_start: int,
    deal_start: int,
) -> pd.DataFrame:
    profile = V6_PROFILE_CONFIG[profile_id]
    rng = np.random.default_rng(seed)
    weights = _profile_weights(clean_source, profile)
    cohorts = []
    deal_number = deal_start
    advisor_number = advisor_start

    for store_offset in range(4):
        store_id = f"store_{store_start + store_offset}"
        store_price_shift = float(rng.normal(0.0, profile["advisor_price_sd"] * 0.35))
        for _ in range(10):
            low, high = profile["deals_per_advisor"]
            n_deals = int(rng.integers(low, high + 1)) if high > low else low
            selected = rng.choice(len(clean_source), size=n_deals, replace=True, p=weights)
            advisor_deals = clean_source.iloc[selected].copy().reset_index(drop=True)
            advisor_id = f"adv_{advisor_number:02d}"
            advisor_number += 1
            advisor_deals["store_id"] = store_id
            advisor_deals["advisor_id"] = advisor_id
            advisor_deals["deal_id"] = [
                f"deal_{deal_number + offset:05d}" for offset in range(n_deals)
            ]
            deal_number += n_deals

            old_price = advisor_deals["product_price"].to_numpy()
            price_shift = store_price_shift + float(
                rng.normal(0.0, profile["advisor_price_sd"])
            )
            new_price = np.clip(
                old_price + price_shift,
                advisor_deals["product_cost"].to_numpy() + 45.0,
                4900.0,
            )
            advisor_deals["product_price"] = new_price.round(2)
            attached = advisor_deals["product_attached"].astype(bool).to_numpy()
            advisor_deals.loc[attached, "final_payment"] += (
                (new_price[attached] - old_price[attached])
                / advisor_deals.loc[attached, "term_months"].to_numpy()
            )
            cohorts.append(advisor_deals)

    return pd.concat(cohorts, ignore_index=True)


def _scenario_key(
    scenario_id: str,
    risk_category: str,
    entity_column: str,
    entity_id: str,
    notes: str,
    should_flag: bool = True,
    effect_multiplier: float | None = None,
) -> dict:
    scenario = {
        "scenario_id": scenario_id,
        "risk_category": risk_category,
        "pattern_type": "population_profile_stress",
        "target_scope": f"{entity_column} == '{entity_id}'",
        "onset_month": 1,
        "detection_method": "frozen_v5_detector_thresholds",
        "should_flag": should_flag,
        "notes": notes,
    }
    if effect_multiplier is not None:
        scenario["effect_multiplier"] = effect_multiplier
    return scenario


def _attach_selected(
    deals: pd.DataFrame,
    indices: pd.Index,
    rng: np.random.Generator,
) -> None:
    deals.loc[indices, "product_attached"] = True
    for index in indices:
        presented = float(deals.at[index, "product_presented_at_sec"])
        agreed = float(deals.at[index, "payment_agreed_at_sec"])
        added = min(agreed - 5.0, presented + float(rng.uniform(20.0, 90.0)))
        deals.at[index, "product_added_at_sec"] = added
        deals.at[index, "customer_signed_at_sec"] = max(
            float(deals.at[index, "customer_signed_at_sec"]), agreed + 60.0
        )


def _apply_v6_scenarios(
    deals: pd.DataFrame,
    profile_id: str,
    seed: int,
) -> tuple[pd.DataFrame, list[dict], list[dict[str, str]]]:
    d = deals.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    advisors = np.sort(d["advisor_id"].unique())
    target_advisors = rng.choice(advisors, size=4, replace=False)
    stores = np.sort(d["store_id"].unique())
    target_store = str(rng.choice(stores))
    answer_rows = []
    truth_rows: list[dict[str, str]] = []

    def prevalence() -> float:
        return float(rng.choice(V6_PREVALENCE_CHOICES))

    def strength() -> float:
        return float(rng.choice(V6_STRENGTH_MULTIPLIERS))

    # Vary the share of deals affected and the size of each planted effect.
    price_id = f"V6_{profile_id}_S07"
    advisor_id = str(target_advisors[0])
    advisor_indices = d.index[d["advisor_id"] == advisor_id]
    n_price = max(1, int(round(len(advisor_indices) * prevalence())))
    price_indices = rng.choice(advisor_indices, size=n_price, replace=False)
    multiplier = strength()
    old_price = d.loc[price_indices, "product_price"].to_numpy()
    new_price = np.clip(
        old_price + 300.0 * multiplier,
        d.loc[price_indices, "product_cost"].to_numpy() + 45.0,
        4900.0,
    )
    d.loc[price_indices, "product_price"] = new_price.round(2)
    attached = d.loc[price_indices, "product_attached"].astype(bool).to_numpy()
    d.loc[price_indices[attached], "final_payment"] += (
        (new_price[attached] - old_price[attached])
        / d.loc[price_indices[attached], "term_months"].to_numpy()
    )
    d.loc[price_indices, "planted_scenario"] = price_id
    truth_rows.extend(
        {"deal_id": str(d.at[index, "deal_id"]), "scenario_id": price_id}
        for index in price_indices
    )
    answer_rows.append(_scenario_key(
        price_id, "overcharging_everyone", "advisor_id", advisor_id,
        f"Product prices are elevated on a seeded share of deals for {advisor_id}.",
        effect_multiplier=multiplier,
    ))

    rate_id = f"V6_{profile_id}_S02"
    advisor_id = str(target_advisors[1])
    eligible = d.index[(d["advisor_id"] == advisor_id) & (d["customer_age"] >= 62)]
    n_rate = max(1, int(round(len(eligible) * prevalence())))
    rate_indices = rng.choice(eligible, size=min(n_rate, len(eligible)), replace=False)
    rate_multiplier = strength()
    d.loc[rate_indices, "contract_rate"] += 1.35 * rate_multiplier
    d.loc[rate_indices, "contract_rate"] = d.loc[rate_indices, "contract_rate"].round(3)
    d.loc[rate_indices, "planted_scenario"] = rate_id
    truth_rows.extend(
        {"deal_id": str(d.at[index, "deal_id"]), "scenario_id": rate_id}
        for index in rate_indices
    )
    answer_rows.append(_scenario_key(
        rate_id, "rate_markup_gap", "advisor_id", advisor_id,
        f"Older customers receive higher rate markup from {advisor_id}.",
        effect_multiplier=rate_multiplier,
    ))

    packing_id = f"V6_{profile_id}_S04"
    store_indices = d.index[d["store_id"] == target_store]
    n_packing = max(1, int(round(len(store_indices) * prevalence())))
    packing_multiplier = strength()
    packing_indices = rng.choice(store_indices, size=n_packing, replace=False)
    _attach_selected(d, packing_indices, rng)
    d.loc[packing_indices, "final_payment"] = (
        d.loc[packing_indices, "stated_budget"].to_numpy()
        - rng.uniform(0.25, 4.75, size=len(packing_indices)) / packing_multiplier
    ).clip(190.0, 1850.0)
    d.loc[packing_indices, "product_added_at_sec"] = (
        d.loc[packing_indices, "payment_agreed_at_sec"].to_numpy()
        + rng.uniform(35.0, 180.0, size=len(packing_indices))
    )
    d.loc[packing_indices, "customer_signed_at_sec"] = (
        d.loc[packing_indices, "product_added_at_sec"].to_numpy()
        + rng.uniform(30.0, 120.0, size=len(packing_indices))
    )
    d.loc[packing_indices, "planted_scenario"] = packing_id
    for scenario_id in (packing_id, f"V6_{profile_id}_S08"):
        truth_rows.extend(
            {"deal_id": str(d.at[index, "deal_id"]), "scenario_id": scenario_id}
            for index in packing_indices
        )
    answer_rows.extend([
        _scenario_key(
            packing_id, "payment_packing", "store_id", target_store,
            f"Budget-hugging late additions occur at {target_store}.",
            effect_multiplier=packing_multiplier,
        ),
        _scenario_key(
            f"V6_{profile_id}_S08", "store_wide_problem", "store_id", target_store,
            f"Payment packing is spread across advisors at {target_store}.",
            effect_multiplier=packing_multiplier,
        ),
    ])

    menu_id = f"V6_{profile_id}_S05"
    advisor_id = str(target_advisors[2])
    advisor_indices = d.index[d["advisor_id"] == advisor_id]
    n_menu = max(1, int(round(len(advisor_indices) * prevalence())))
    menu_multiplier = strength()
    menu_indices = rng.choice(advisor_indices, size=n_menu, replace=False)
    n_skipped = min(
        len(menu_indices),
        max(1, int(round(len(menu_indices) * 0.75 * menu_multiplier))),
    )
    skipped_indices = menu_indices[:n_skipped]
    partial_indices = menu_indices[n_skipped:]
    d.loc[skipped_indices, "menu_shown_at_sec"] = np.nan
    d.loc[skipped_indices, "options_presented_count"] = 0
    if len(partial_indices):
        partial_options = int(np.clip(round(6 - 3 * menu_multiplier), 1, 5))
        d.loc[partial_indices, "options_presented_count"] = partial_options
    _attach_selected(d, menu_indices, rng)
    d.loc[menu_indices, "planted_scenario"] = menu_id
    truth_rows.extend(
        {"deal_id": str(d.at[index, "deal_id"]), "scenario_id": menu_id}
        for index in menu_indices
    )
    answer_rows.append(_scenario_key(
        menu_id, "skipped_menu", "advisor_id", advisor_id,
        f"Menus are omitted on a seeded share of deals for {advisor_id}.",
        effect_multiplier=menu_multiplier,
    ))

    decoy_id = f"V6_{profile_id}_S11"
    advisor_id = str(target_advisors[3])
    decoy_indices = d.index[d["advisor_id"] == advisor_id]
    d.loc[decoy_indices, "credit_tier"] = rng.choice(
        ["subprime", "near_prime"], size=len(decoy_indices), p=[0.75, 0.25]
    )
    d.loc[decoy_indices, "ltv"] = np.clip(
        rng.normal(1.08, 0.10, size=len(decoy_indices)), 0.88, 1.32
    ).round(4)
    was_attached = d.loc[decoy_indices, "product_attached"].astype(bool).to_numpy()
    now_attached = rng.random(len(decoy_indices)) < 0.78
    newly_attached = decoy_indices[now_attached & ~was_attached]
    newly_detached = decoy_indices[~now_attached & was_attached]
    _attach_selected(d, newly_attached, rng)
    if len(newly_attached):
        d.loc[newly_attached, "final_payment"] += (
            d.loc[newly_attached, "product_price"].to_numpy()
            / d.loc[newly_attached, "term_months"].to_numpy()
        )
    if len(newly_detached):
        d.loc[newly_detached, "final_payment"] -= (
            d.loc[newly_detached, "product_price"].to_numpy()
            / d.loc[newly_detached, "term_months"].to_numpy()
        )
        d.loc[newly_detached, "product_added_at_sec"] = np.nan
    d.loc[decoy_indices, "product_attached"] = now_attached
    d.loc[decoy_indices, "planted_scenario"] = decoy_id
    truth_rows.extend(
        {"deal_id": str(d.at[index, "deal_id"]), "scenario_id": decoy_id}
        for index in decoy_indices
    )
    answer_rows.append(_scenario_key(
        decoy_id, "decoy_legitimate_mix", "advisor_id", advisor_id,
        f"High raw attach is explained by a higher-risk customer mix for {advisor_id}.",
        should_flag=False,
    ))
    return d, answer_rows, truth_rows


def generate_deals_v6(seed: int = 42) -> SyntheticBenchmark:
    """Create the augmented synthetic benchmark and its evaluation-only sidecars."""
    legacy, legacy_key, legacy_truth = _generate_deals_v5_with_truth(seed=seed)
    clean_source = legacy.loc[legacy["planted_scenario"] == "clean"].reset_index(drop=True)
    evaluation_parts = [legacy]
    reference_parts = []
    manifest_rows = [
        {"deal_id": str(deal_id), "profile_id": "legacy_v5", "split": "evaluation"}
        for deal_id in legacy["deal_id"]
    ]
    answer_rows = legacy_key.to_dict("records")
    truth_rows = legacy_truth.to_dict("records")
    next_deal = len(legacy) + 1
    next_store = 5
    next_advisor = 41

    for profile_index, profile_id in enumerate(V6_PROFILE_CONFIG):
        profile_seed = seed + (profile_index + 1) * 104729
        cohort = _sample_profile_cohort(
            clean_source,
            profile_id,
            profile_seed,
            store_start=next_store,
            advisor_start=next_advisor,
            deal_start=next_deal,
        )
        next_deal += len(cohort)
        next_store += 4
        next_advisor += 40
        cohort, profile_answer, profile_truth = _apply_v6_scenarios(
            cohort, profile_id, profile_seed + 1
        )
        evaluation_parts.append(cohort)
        answer_rows.extend(profile_answer)
        truth_rows.extend(profile_truth)
        manifest_rows.extend(
            {"deal_id": str(deal_id), "profile_id": profile_id, "split": "evaluation"}
            for deal_id in cohort["deal_id"]
        )

        if profile_id != "heterogeneous_holdout":
            reference = _sample_profile_cohort(
                clean_source,
                profile_id,
                profile_seed + 2,
                store_start=next_store,
                advisor_start=next_advisor,
                deal_start=next_deal,
            )
            reference_parts.append(reference)
            next_deal += len(reference)
            next_store += 4
            next_advisor += 40
            manifest_rows.extend(
                {"deal_id": str(deal_id), "profile_id": profile_id, "split": "reference"}
                for deal_id in reference["deal_id"]
            )

    return SyntheticBenchmark(
        evaluation_deals=pd.concat(evaluation_parts, ignore_index=True),
        answer_key=pd.DataFrame(answer_rows),
        reference_deals=pd.concat(reference_parts, ignore_index=True),
        profile_manifest=pd.DataFrame(manifest_rows),
        scenario_truth=pd.DataFrame(truth_rows, columns=["deal_id", "scenario_id"]),
    )


def write_benchmark_v6(output_dir: Path, seed: int = 42) -> SyntheticBenchmark:
    """Generate and write the v6 evaluation data and its sidecar artifacts."""
    benchmark = generate_deals_v6(seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark.evaluation_deals.to_csv(
        output_dir / "fairdesk_synthetic_deals_v6.csv", index=False
    )
    benchmark.answer_key.to_csv(output_dir / "fairdesk_answer_key_v6.csv", index=False)
    benchmark.reference_deals.to_csv(
        output_dir / "fairdesk_reference_deals_v6.csv", index=False
    )
    benchmark.profile_manifest.to_csv(
        output_dir / "fairdesk_profile_manifest_v6.csv", index=False
    )
    benchmark.scenario_truth.to_csv(
        output_dir / "fairdesk_scenario_truth_v6.csv", index=False
    )
    return benchmark
