from __future__ import annotations

import pandas as pd


_FEATURES = {
    "attachment": (
        "credit_tier",
        "ltv",
        "vehicle_age_yrs",
        "mileage",
        "vehicle_value",
        "term_months",
        "coverage_months",
        "primary_product",
        "product_cost",
        "buy_rate",
        "store_id",
    ),
    "price_markup": (
        "credit_tier",
        "ltv",
        "vehicle_age_yrs",
        "mileage",
        "coverage_months",
        "primary_product",
        "product_cost",
        "store_id",
    ),
    "rate_markup": (
        "credit_tier",
        "ltv",
        "term_months",
        "buy_rate",
        "store_id",
    ),
}


def build_model_features(deals: pd.DataFrame, target: str) -> pd.DataFrame:
    """Return only permitted predictors for the requested outcome."""
    try:
        columns = _FEATURES[target]
    except KeyError as exc:
        raise ValueError(f"Unknown model target: {target}") from exc

    missing = sorted(set(columns) - set(deals.columns))
    if missing:
        raise ValueError(f"Missing model features for {target}: {', '.join(missing)}")
    return deals.loc[:, columns].copy()
