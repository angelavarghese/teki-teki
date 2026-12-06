"""Baseline ("expected") models (notebook cell 13).

None of the models sees advisor_id, store_id, segment or customer_age, so any gap tied to those
shows up in the residuals instead of being explained away.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

ATTACH_NUM = ["ltv", "vehicle_age_yrs", "mileage", "vehicle_value", "term_months",
              "coverage_months", "buy_rate"]
ATTACH_CAT = ["credit_tier"]
PRICE_NUM = ["product_cost", "coverage_months", "vehicle_age_yrs", "mileage", "vehicle_value",
             "ltv", "term_months"]
PRICE_CAT = ["credit_tier"]
RATE_NUM = ["ltv", "term_months", "buy_rate", "vehicle_age_yrs", "vehicle_value"]
RATE_CAT = ["credit_tier", "primary_product"]
ISO_FEATURES = ["ltv", "term_months", "coverage_months", "product_cost", "product_price",
                "buy_rate", "contract_rate", "vehicle_age_yrs", "mileage", "vehicle_value",
                "price_residual", "rate_residual"]


def _pre(num, cat):
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
    ])


def fit_baselines(deals: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Return a copy of `deals` (with features) plus model outputs:
    p_attach_hat, pred_price, price_residual, pred_rate_markup, rate_residual, is_iso_anomaly.
    """
    d = deals.copy()

    # 1. Attach probability per product -> expected attach for observed/expected ratios
    d["p_attach_hat"] = np.nan
    for _, grp in d.groupby("primary_product"):
        clf = Pipeline([("pre", _pre(ATTACH_NUM, ATTACH_CAT)),
                        ("lr", LogisticRegression(max_iter=1000))])
        X = grp[ATTACH_NUM + ATTACH_CAT]
        clf.fit(X, grp["product_attached"].astype(int))
        d.loc[grp.index, "p_attach_hat"] = clf.predict_proba(X)[:, 1]

    # 2. Product price per product -> price residual
    d["pred_price"] = np.nan
    for _, grp in d.groupby("primary_product"):
        reg = Pipeline([("pre", _pre(PRICE_NUM, PRICE_CAT)), ("ridge", Ridge(alpha=1.0))])
        X = grp[PRICE_NUM + PRICE_CAT]
        reg.fit(X, grp["product_price"])
        d.loc[grp.index, "pred_price"] = reg.predict(X)
    d["price_residual"] = d["product_price"] - d["pred_price"]

    # 3. Rate markup -> rate residual
    rate = Pipeline([("pre", _pre(RATE_NUM, RATE_CAT)), ("ridge", Ridge(alpha=1.0))])
    rate.fit(d[RATE_NUM + RATE_CAT], d["rate_markup"])
    d["pred_rate_markup"] = rate.predict(d[RATE_NUM + RATE_CAT])
    d["rate_residual"] = d["rate_markup"] - d["pred_rate_markup"]

    # 4. Multivariate anomaly detector
    X_iso = StandardScaler().fit_transform(d[ISO_FEATURES])
    iso = IsolationForest(n_estimators=200, contamination=C.ISO_CONTAMINATION, random_state=seed)
    d["is_iso_anomaly"] = iso.fit_predict(X_iso) == -1
    return d
