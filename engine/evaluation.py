from __future__ import annotations

import re
from collections.abc import Iterable

from engine.data import generate_synthetic_data
from engine.scoring import run_engine
from engine.types import ReviewFlag


_SCENARIO_PATTERNS = {
    "S01": "price_discrimination_segment_gap",
    "S02": "rate_markup_age_gap",
    "S03": "unsuitable_gap",
    "S04": "payment_packing",
    "S05": "skipped_menu",
    "S06": "pressure_selling",
    "S07": "overcharging_everyone",
    "S08": "store_wide_payment_packing",
    "S09": "recent_rate_drift",
    "S10": "multivariate_anomaly",
}


def _expected_pairs(answer_key) -> dict[str, tuple[str, str]]:
    expected: dict[str, tuple[str, str]] = {}
    for row in answer_key.to_dict(orient="records"):
        if not bool(row["should_flag"]):
            continue
        scenario_id = str(row["scenario_id"])
        match = re.search(
            r"(advisor_id|store_id)\s*==\s*'([^']+)'", str(row["target_scope"])
        )
        if not match:
            raise ValueError(f"Cannot resolve entity from answer-key row {scenario_id}")
        pattern_id = _SCENARIO_PATTERNS.get(scenario_id)
        if pattern_id is None:
            raise ValueError(f"Unknown positive scenario in answer key: {scenario_id}")
        expected[scenario_id] = (pattern_id, match.group(2))
    return expected


def evaluate_flags(
    flags: list[ReviewFlag], answer_key, seed: int | None = None
) -> dict:
    """Compare review findings to the separate planted-scenario answer key."""
    expected = _expected_pairs(answer_key)
    expected_pairs = set(expected.values())
    actual_pairs = {(flag.pattern_id, flag.entity_id) for flag in flags}
    true_pairs = expected_pairs & actual_pairs
    false_pairs = actual_pairs - expected_pairs
    missed = [
        scenario_id
        for scenario_id, pair in expected.items()
        if pair not in actual_pairs
    ]
    precision = len(true_pairs) / len(actual_pairs) if actual_pairs else 0.0
    recall = len(true_pairs) / len(expected_pairs) if expected_pairs else 0.0
    decoy_flagged = any(flag.entity_id == "adv_22" for flag in flags)

    onset = answer_key[answer_key["scenario_id"] == "S09"]
    onset_month = int(onset.iloc[0]["onset_month"]) if not onset.empty else None
    drift_flags = [
        flag for flag in flags if flag.pattern_id == "recent_rate_drift"
    ]
    detected_month = None
    detection_delay = None
    if drift_flags:
        month_match = re.search(r"month_(\d+)", drift_flags[0].period)
        if month_match:
            detected_month = int(month_match.group(1))
            if onset_month is not None:
                detection_delay = detected_month - onset_month

    return {
        "seed": seed,
        "expected_scenario_count": len(expected_pairs),
        "true_positive_count": len(true_pairs),
        "false_positive_count": len(false_pairs),
        "precision": precision,
        "recall": recall,
        "detected_scenarios": sorted(
            scenario_id
            for scenario_id, pair in expected.items()
            if pair in actual_pairs
        ),
        "missed_scenarios": sorted(missed),
        "false_positive_findings": [
            {"pattern_id": pattern, "entity_id": entity}
            for pattern, entity in sorted(false_pairs)
        ],
        "decoy_flagged": decoy_flagged,
        "rate_drift_onset_month": onset_month,
        "rate_drift_detected_month": detected_month,
        "rate_drift_detection_delay_months": detection_delay,
        "flags": [flag.to_dict() for flag in flags],
    }


def evaluate_seed(seed: int, n_deals: int = 12_000) -> dict:
    dataset = generate_synthetic_data(seed=seed, n_deals=n_deals)
    flags = run_engine(dataset.deals, seed=seed)
    return evaluate_flags(flags, dataset.answer_key, seed=seed)


def evaluate_seeds(seeds: Iterable[int] = range(5), n_deals: int = 12_000) -> list[dict]:
    return [evaluate_seed(seed, n_deals=n_deals) for seed in seeds]
