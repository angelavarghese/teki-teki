from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from engine.features import build_model_features


@dataclass(frozen=True)
class OutcomeModelResult:
    observed: np.ndarray
    glm_predictions: np.ndarray
    lightgbm_predictions: np.ndarray
    feature_names: tuple[str, ...]
    shap_importance: dict[str, float]
    row_indices: tuple[int, ...]


def _outcome_rows(
    deals: pd.DataFrame, target: str, product: str | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    if target == "attachment":
        if product is None:
            rows = deals
            observed = rows["product_attached"].astype(int).to_numpy()
        else:
            if product not in set(deals["primary_product"].dropna().astype(str)):
                raise ValueError(f"No deals found for product: {product}")
            rows = deals[deals["primary_product"] == product]
            observed = rows["product_attached"].astype(int).to_numpy()
    elif target == "price_markup":
        if product is not None:
            raise ValueError("product is only valid for attachment models")
        rows = deals[deals["product_attached"].astype(bool)]
        observed = (rows["product_price"] - rows["product_cost"]).to_numpy(dtype=float)
    elif target == "rate_markup":
        if product is not None:
            raise ValueError("product is only valid for attachment models")
        rows = deals
        observed = (rows["contract_rate"] - rows["buy_rate"]).to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown model target: {target}")
    if len(rows) < 20:
        raise ValueError(f"Not enough rows to fit {target}: {len(rows)}")
    return rows, observed


def fit_outcome_models(
    deals: pd.DataFrame,
    target: str,
    seed: int = 0,
    product: str | None = None,
) -> OutcomeModelResult:
    """Fit an explainable GLM and LightGBM without identity/segment features."""
    rows, observed = _outcome_rows(deals, target, product=product)
    features = build_model_features(rows, target)
    categorical = list(features.select_dtypes(include=["object", "category"]).columns)
    numeric = [column for column in features.columns if column not in categorical]
    transformer = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical),
            ("numeric", "passthrough", numeric),
        ],
        verbose_feature_names_out=False,
    )
    matrix = np.asarray(transformer.fit_transform(features), dtype=float)
    feature_names = tuple(str(name) for name in transformer.get_feature_names_out())
    design = sm.add_constant(matrix, has_constant="add")

    if target == "attachment":
        glm = sm.GLM(observed, design, family=sm.families.Binomial()).fit()
        lightgbm_model = lgb.LGBMClassifier(
            n_estimators=90,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
        lightgbm_model.fit(matrix, observed)
        glm_predictions = np.asarray(glm.predict(design), dtype=float)
        lightgbm_predictions = lightgbm_model.predict_proba(matrix)[:, 1]
    else:
        glm = sm.GLM(observed, design, family=sm.families.Gaussian()).fit()
        lightgbm_model = lgb.LGBMRegressor(
            n_estimators=90,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
        lightgbm_model.fit(matrix, observed)
        glm_predictions = np.asarray(glm.predict(design), dtype=float)
        lightgbm_predictions = lightgbm_model.predict(matrix)

    shap_explanation = shap.TreeExplainer(lightgbm_model)(matrix)
    shap_array = np.asarray(shap_explanation.values, dtype=float)
    if shap_array.ndim == 3:
        shap_array = shap_array[:, :, -1]
    shap_importance = {
        feature_names[index]: float(value)
        for index, value in enumerate(np.mean(np.abs(shap_array), axis=0))
    }

    return OutcomeModelResult(
        observed=observed,
        glm_predictions=glm_predictions,
        lightgbm_predictions=np.asarray(lightgbm_predictions, dtype=float),
        feature_names=feature_names,
        shap_importance=shap_importance,
        row_indices=tuple(int(index) for index in rows.index),
    )
