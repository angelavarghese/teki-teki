from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_ind
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from engine.models import OutcomeModelResult, fit_outcome_models
from engine.rules import detect_rule_flags, load_rulebook
from engine.statistics import benjamini_hochberg, shrink_proportion
from engine.types import ReviewFlag

_RULES = load_rulebook()
_ALPHA = float(_RULES["multiple_testing"]["alpha"])
_SHRINKAGE_PRIOR_WEIGHT = int(_RULES["shrinkage"]["prior_weight"])


_REQUIRED_COLUMNS = {
    "deal_id",
    "store_id",
    "advisor_id",
    "month",
    "segment",
    "credit_tier",
    "customer_age",
    "is_age_62_plus",
    "ltv",
    "vehicle_age_yrs",
    "mileage",
    "vehicle_value",
    "term_months",
    "coverage_months",
    "primary_product",
    "product_cost",
    "product_price",
    "buy_rate",
    "contract_rate",
    "product_attached",
    "stated_budget",
    "final_payment",
    "menu_shown",
    "payment_agreed_at_sec",
    "product_added_at_sec",
    "cancelled_within_90_days",
}


def _validate_deals(deals: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(_REQUIRED_COLUMNS - set(deals.columns))
    if missing:
        raise ValueError(f"Missing deal columns: {', '.join(missing)}")
    if deals.empty:
        raise ValueError("Cannot score an empty deal dataset")
    result = deals.reset_index(drop=True).copy()
    if result["deal_id"].isna().any() or result["deal_id"].duplicated().any():
        raise ValueError("deal_id values must be present and unique")
    return result


def _residuals(result: OutcomeModelResult, model: str) -> pd.Series:
    predictions = (
        result.glm_predictions if model == "glm" else result.lightgbm_predictions
    )
    return pd.Series(
        result.observed - predictions,
        index=result.row_indices,
        dtype=float,
    )


def _adjust_pvalues(items: list[dict]) -> None:
    if not items:
        return
    q_values = benjamini_hochberg([item["p_value"] for item in items])
    for item, q_value in zip(items, q_values, strict=True):
        item["q_value"] = float(q_value)


def _welch(left: pd.Series, right: pd.Series) -> tuple[float, float] | None:
    left = left.dropna().to_numpy(dtype=float)
    right = right.dropna().to_numpy(dtype=float)
    if len(left) < 10 or len(right) < 10:
        return None
    test = ttest_ind(left, right, equal_var=False)
    difference = float(left.mean() - right.mean())
    p_value = float(test.pvalue) if np.isfinite(test.pvalue) else 1.0
    return difference, p_value


def _agreement_flags(
    *,
    family: str,
    risk_category: str,
    comparisons: list[dict],
    detector: str,
    min_effect: float,
    exposure_multiplier: bool,
) -> list[ReviewFlag]:
    glm_items = [item for item in comparisons if item["model"] == "glm"]
    lgb_items = [item for item in comparisons if item["model"] == "lightgbm"]
    _adjust_pvalues(glm_items)
    _adjust_pvalues(lgb_items)
    by_key = {
        (item["model"], item["key"]): item
        for item in comparisons
    }

    flags: list[ReviewFlag] = []
    keys = sorted({item["key"] for item in comparisons})
    for key in keys:
        glm = by_key.get(("glm", key))
        lgbm = by_key.get(("lightgbm", key))
        if glm is None or lgbm is None:
            continue
        if (
            glm["q_value"] >= _ALPHA
            or lgbm["q_value"] >= _ALPHA
            or glm["effect"] * lgbm["effect"] <= 0
            or min(abs(glm["effect"]), abs(lgbm["effect"])) < min_effect
        ):
            continue
        evidence = {
            "glm_effect": glm["effect"],
            "lightgbm_effect": lgbm["effect"],
            "glm_q_value": glm["q_value"],
            "lightgbm_q_value": lgbm["q_value"],
            "shap_drivers": glm["shap_drivers"],
            **glm["evidence"],
        }
        effect = float((glm["effect"] + lgbm["effect"]) / 2)
        support = min(glm["support"], lgbm["support"])
        flags.append(
            ReviewFlag(
                pattern_id=family,
                risk_category=risk_category,
                entity_scope=glm["entity_scope"],
                entity_id=glm["entity_id"],
                period=glm["period"],
                support=support,
                metric=glm["metric"],
                observed=glm["observed"],
                expected=glm["expected"],
                effect=effect,
                detector=detector,
                evidence=evidence,
                p_value=max(glm["p_value"], lgbm["p_value"]),
                q_value=max(glm["q_value"], lgbm["q_value"]),
                exposure=max(effect, 0.0) * support if exposure_multiplier else None,
            )
        )
    return flags


def _model_comparisons(
    deals: pd.DataFrame,
    result: OutcomeModelResult,
    *,
    model: str,
    kind: str,
) -> list[dict]:
    residual = _residuals(result, model)
    rows = deals.loc[residual.index].copy()
    rows["_residual"] = residual.to_numpy()
    comparisons: list[dict] = []
    shap_drivers = sorted(
        result.shap_importance.items(), key=lambda item: (-item[1], item[0])
    )[:5]
    shap_drivers = [{"feature": name, "mean_abs_shap": value} for name, value in shap_drivers]

    if kind == "price":
        rows = rows[(rows["month"] >= 4) & (rows["product_attached"].astype(bool))]
        for (advisor, product), cohort in rows.groupby(
            ["advisor_id", "primary_product"], sort=True
        ):
            for segment, target in cohort.groupby("segment", sort=True):
                peers = cohort[cohort["segment"] != segment]
                result_test = _welch(target["_residual"], peers["_residual"])
                if result_test is None:
                    continue
                effect, p_value = result_test
                comparisons.append(
                    {
                        "model": model,
                        "key": ("segment_price", advisor, product, segment),
                        "effect": effect,
                        "p_value": p_value,
                        "support": len(target),
                        "entity_scope": "advisor",
                        "entity_id": str(advisor),
                        "period": "month_4_onward",
                        "metric": "adjusted_price_markup_gap",
                        "observed": float(target["_residual"].mean()),
                        "expected": float(peers["_residual"].mean()),
                        "shap_drivers": shap_drivers,
                        "evidence": {
                            "product": str(product),
                            "segment": str(segment),
                            "comparison_deals": len(peers),
                        },
                    }
                )
    elif kind == "rate_age":
        for advisor, cohort in rows.groupby("advisor_id", sort=True):
            older = cohort[cohort["is_age_62_plus"].astype(bool)]
            younger = cohort[~cohort["is_age_62_plus"].astype(bool)]
            result_test = _welch(older["_residual"], younger["_residual"])
            if result_test is None:
                continue
            effect, p_value = result_test
            comparisons.append(
                {
                    "model": model,
                    "key": ("age_rate", advisor),
                    "effect": effect,
                    "p_value": p_value,
                    "support": len(older),
                    "entity_scope": "advisor",
                    "entity_id": str(advisor),
                    "period": "all",
                    "metric": "adjusted_rate_markup_gap_age_62_plus",
                    "observed": float(older["_residual"].mean()),
                    "expected": float(younger["_residual"].mean()),
                    "shap_drivers": shap_drivers,
                    "evidence": {"comparison_deals": len(younger)},
                }
            )
    elif kind == "price_overall":
        for advisor, cohort in rows.groupby("advisor_id", sort=True):
            store = str(cohort["store_id"].iloc[0])
            peers = rows[(rows["store_id"] == store) & (rows["advisor_id"] != advisor)]
            result_test = _welch(cohort["_residual"], peers["_residual"])
            if result_test is None:
                continue
            effect, p_value = result_test
            comparisons.append(
                {
                    "model": model,
                    "key": ("advisor_price", advisor),
                    "effect": effect,
                    "p_value": p_value,
                    "support": len(cohort),
                    "entity_scope": "advisor",
                    "entity_id": str(advisor),
                    "period": "all",
                    "metric": "adjusted_price_markup_vs_store",
                    "observed": float(cohort["_residual"].mean()),
                    "expected": float(peers["_residual"].mean()),
                    "shap_drivers": shap_drivers,
                    "evidence": {"comparison_deals": len(peers), "store_id": store},
                }
            )
    return comparisons


def _attachment_oe_flags(
    deals: pd.DataFrame, result: OutcomeModelResult
) -> list[ReviewFlag]:
    model_tests: dict[str, list[dict]] = {"glm": [], "lightgbm": []}
    for model in model_tests:
        predictions = (
            result.glm_predictions if model == "glm" else result.lightgbm_predictions
        )
        indexed = pd.DataFrame(
            {
                "store_id": deals.loc[list(result.row_indices), "store_id"].to_numpy(),
                "advisor_id": deals.loc[list(result.row_indices), "advisor_id"].to_numpy(),
                "primary_product": deals.loc[list(result.row_indices), "primary_product"].to_numpy(),
                "attached": result.observed,
                "expected": predictions,
            }
        )
        for (store, advisor, product), group in indexed.groupby(
            ["store_id", "advisor_id", "primary_product"], sort=True
        ):
            if len(group) < 20:
                continue
            expected = float(group["expected"].sum())
            variance = float((group["expected"] * (1 - group["expected"])).sum())
            if variance <= 0:
                continue
            observed = int(group["attached"].sum())
            peers = indexed[
                (indexed["store_id"] == store)
                & (indexed["primary_product"] == product)
                & (indexed["advisor_id"] != advisor)
            ]
            prior_rate = float(peers["attached"].mean()) if not peers.empty else 0.3
            shrunk_rate = shrink_proportion(
                observed,
                len(group),
                prior_rate=prior_rate,
                prior_weight=_SHRINKAGE_PRIOR_WEIGHT,
            )
            shrunk_observed = shrunk_rate * len(group)
            z_score = (shrunk_observed - expected) / np.sqrt(variance)
            p_value = float(2 * norm.sf(abs(z_score)))
            model_tests[model].append(
                {
                    "key": (str(store), str(advisor), str(product)),
                    "advisor": str(advisor),
                    "product": str(product),
                    "support": len(group),
                    "observed": shrunk_observed,
                    "expected": expected,
                    "effect": shrunk_observed - expected,
                    "p_value": p_value,
                    "prior_rate": prior_rate,
                    "shrunken_rate": shrunk_rate,
                }
            )
        _adjust_pvalues(model_tests[model])

    by_key = {
        (model, item["key"]): item
        for model, items in model_tests.items()
        for item in items
    }
    flags: list[ReviewFlag] = []
    keys = sorted({item["key"] for items in model_tests.values() for item in items})
    for key in keys:
        glm = by_key.get(("glm", key))
        lgbm = by_key.get(("lightgbm", key))
        if glm is None or lgbm is None:
            continue
        if (
            glm["q_value"] >= _ALPHA
            or lgbm["q_value"] >= _ALPHA
            or glm["effect"] * lgbm["effect"] <= 0
        ):
            continue
        if key[2] != "GAP":
            continue
        flags.append(
            ReviewFlag(
                pattern_id="attach_oe",
                risk_category="compliance",
                entity_scope="advisor",
                entity_id=glm["advisor"],
                period="all",
                support=min(glm["support"], lgbm["support"]),
                metric="observed_minus_expected_attachment",
                observed=glm["observed"],
                expected=glm["expected"],
                effect=(glm["effect"] + lgbm["effect"]) / 2,
                detector="glm_lightgbm_attachment_oe",
                evidence={
                    "product": "GAP",
                    "shrinkage_prior_weight": _SHRINKAGE_PRIOR_WEIGHT,
                    "glm_shrunken_rate": glm["shrunken_rate"],
                    "lightgbm_shrunken_rate": lgbm["shrunken_rate"],
                    "glm_q_value": glm["q_value"],
                    "lightgbm_q_value": lgbm["q_value"],
                },
                p_value=max(glm["p_value"], lgbm["p_value"]),
                q_value=max(glm["q_value"], lgbm["q_value"]),
            )
        )
    return flags


def _rate_drift_flags(
    deals: pd.DataFrame,
    glm_result: OutcomeModelResult,
    lgbm_result: OutcomeModelResult,
) -> list[ReviewFlag]:
    residuals = {
        "glm": _residuals(glm_result, "glm"),
        "lightgbm": _residuals(lgbm_result, "lightgbm"),
    }
    candidates: dict[str, dict[str, dict]] = {"glm": {}, "lightgbm": {}}
    for model, residual in residuals.items():
        rows = deals.loc[residual.index, ["advisor_id", "month"]].copy()
        rows["_residual"] = residual.to_numpy()
        for advisor, group in rows.groupby("advisor_id", sort=True):
            baseline = group[group["month"] <= 3]["_residual"]
            if len(baseline) < 20:
                continue
            baseline_mean = float(baseline.mean())
            cumulative = 0.0
            detected_month = None
            for month in range(4, 13):
                current = group[group["month"] == month]["_residual"]
                if len(current) < 10:
                    continue
                cumulative = max(0.0, cumulative + float(current.mean()) - baseline_mean - 0.25)
                if cumulative >= 2.0:
                    detected_month = month
                    break
            post = group[group["month"] >= 4]["_residual"]
            test = _welch(post, baseline)
            if detected_month is None or test is None:
                continue
            effect, p_value = test
            candidates[model][str(advisor)] = {
                "effect": effect,
                "p_value": p_value,
                "detected_month": detected_month,
                "support": len(post),
            }
        items = list(candidates[model].values())
        _adjust_pvalues(items)

    flags: list[ReviewFlag] = []
    for advisor in sorted(set(candidates["glm"]) & set(candidates["lightgbm"])):
        glm = candidates["glm"][advisor]
        lgbm = candidates["lightgbm"][advisor]
        if glm["q_value"] >= _ALPHA or lgbm["q_value"] >= _ALPHA:
            continue
        if glm["effect"] <= 0.5 or lgbm["effect"] <= 0.5:
            continue
        flags.append(
            ReviewFlag(
                pattern_id="recent_rate_drift",
                risk_category="fairness",
                entity_scope="advisor",
                entity_id=advisor,
                period=f"month_{min(glm['detected_month'], lgbm['detected_month'])}",
                support=min(glm["support"], lgbm["support"]),
                metric="cusum_adjusted_rate_markup_residual",
                observed=float((glm["effect"] + lgbm["effect"]) / 2),
                expected=0.0,
                effect=float((glm["effect"] + lgbm["effect"]) / 2),
                detector="glm_lightgbm_cusum",
                evidence={
                    "glm_onset_month": glm["detected_month"],
                    "lightgbm_onset_month": lgbm["detected_month"],
                    "glm_q_value": glm["q_value"],
                    "lightgbm_q_value": lgbm["q_value"],
                },
                p_value=max(glm["p_value"], lgbm["p_value"]),
                q_value=max(glm["q_value"], lgbm["q_value"]),
            )
        )
    return flags


def _anomaly_flags(
    deals: pd.DataFrame,
    attach_result: OutcomeModelResult,
    price_result: OutcomeModelResult,
    rate_result: OutcomeModelResult,
    seed: int,
) -> list[ReviewFlag]:
    indexed = deals.copy()
    for name, result, model in (
        ("attach", attach_result, "glm"),
        ("price", price_result, "glm"),
        ("rate", rate_result, "glm"),
    ):
        residual = _residuals(result, model)
        indexed[f"{name}_residual"] = np.nan
        indexed.loc[residual.index, f"{name}_residual"] = residual

    grouped = indexed.groupby(["advisor_id", "month"], sort=True).agg(
        support=("deal_id", "size"),
        term_mean=("term_months", "mean"),
        coverage_mean=("coverage_months", "mean"),
        ltv_sd=("ltv", "std"),
        attach_residual=("attach_residual", "mean"),
        price_residual=("price_residual", "mean"),
        rate_residual=("rate_residual", "mean"),
    )
    grouped = grouped[grouped["support"] >= 10].fillna(0.0)
    if len(grouped) < 10:
        return []
    features = grouped[
        [
            "term_mean",
            "coverage_mean",
            "ltv_sd",
            "attach_residual",
            "price_residual",
            "rate_residual",
        ]
    ]
    scaled = StandardScaler().fit_transform(features)
    model = IsolationForest(
        n_estimators=300,
        contamination=0.03,
        random_state=seed,
        n_jobs=1,
    )
    labels = model.fit_predict(scaled)
    scores = model.decision_function(scaled)
    outliers = grouped.assign(is_outlier=labels < 0, anomaly_score=scores)

    flags: list[ReviewFlag] = []
    for advisor, group in outliers.groupby(level="advisor_id", sort=True):
        anomalies = group[group["is_outlier"]]
        if anomalies.empty:
            continue
        if len(anomalies) < 2:
            continue
        means = features.loc[anomalies.index].mean()
        flags.append(
            ReviewFlag(
                pattern_id="multivariate_anomaly",
                risk_category="review",
                entity_scope="advisor",
                entity_id=str(advisor),
                period="advisor_months",
                support=int(anomalies["support"].sum()),
                metric="isolation_forest_anomaly_score",
                observed=float(anomalies["anomaly_score"].mean()),
                expected=None,
                effect=None,
                detector="isolation_forest",
                evidence={
                    "outlier_months": [int(month) for _, month in anomalies.index],
                    "mean_features": {name: float(value) for name, value in means.items()},
                    "interpretation": "Unusual feature combination; requires human review.",
                },
            )
        )
    return flags


def _merge_related_signals(flags: list[ReviewFlag]) -> list[ReviewFlag]:
    supplementary = {"attach_oe", "multivariate_anomaly"}
    merged = list(flags)
    removed: set[int] = set()
    for index, signal in enumerate(merged):
        if signal.pattern_id not in supplementary:
            continue
        candidates = [
            candidate_index
            for candidate_index, primary in enumerate(merged[:index])
            if candidate_index not in removed
            and primary.pattern_id not in supplementary
            and primary.entity_id == signal.entity_id
        ]
        if not candidates:
            continue
        primary_index = candidates[0]
        primary = merged[primary_index]
        evidence = dict(primary.evidence)
        corroborating = list(evidence.get("corroborating_findings", []))
        corroborating.append(
            {
                "pattern_id": signal.pattern_id,
                "detector": signal.detector,
                "support": signal.support,
                "metric": signal.metric,
                "observed": signal.observed,
                "expected": signal.expected,
                "effect": signal.effect,
                "evidence": signal.evidence,
            }
        )
        evidence["corroborating_findings"] = corroborating
        merged[primary_index] = replace(primary, evidence=evidence)
        removed.add(index)
    return [flag for index, flag in enumerate(merged) if index not in removed]


def run_engine(deals: pd.DataFrame, seed: int = 0) -> list[ReviewFlag]:
    """Score deals and return ranked, human-review-only findings."""
    data = _validate_deals(deals)
    flags = detect_rule_flags(data)

    attachment = fit_outcome_models(data, target="attachment", seed=seed)
    price = fit_outcome_models(data, target="price_markup", seed=seed)
    rate = fit_outcome_models(data, target="rate_markup", seed=seed)
    flags.extend(_attachment_oe_flags(data, attachment))

    price_comparisons = _model_comparisons(
        data, price, model="glm", kind="price"
    ) + _model_comparisons(data, price, model="lightgbm", kind="price")
    flags.extend(
        _agreement_flags(
            family="price_discrimination_segment_gap",
            risk_category="fairness",
            comparisons=price_comparisons,
            detector="glm_lightgbm_adjusted_price_gap",
            min_effect=75.0,
            exposure_multiplier=True,
        )
    )

    rate_comparisons = _model_comparisons(
        data, rate, model="glm", kind="rate_age"
    ) + _model_comparisons(data, rate, model="lightgbm", kind="rate_age")
    flags.extend(
        _agreement_flags(
            family="rate_markup_age_gap",
            risk_category="fairness",
            comparisons=rate_comparisons,
            detector="glm_lightgbm_adjusted_rate_gap",
            min_effect=0.5,
            exposure_multiplier=False,
        )
    )

    overcharge_comparisons = _model_comparisons(
        data, price, model="glm", kind="price_overall"
    ) + _model_comparisons(data, price, model="lightgbm", kind="price_overall")
    flags.extend(
        _agreement_flags(
            family="overcharging_everyone",
            risk_category="compliance",
            comparisons=overcharge_comparisons,
            detector="glm_lightgbm_price_residual_vs_store",
            min_effect=75.0,
            exposure_multiplier=True,
        )
    )
    flags.extend(_rate_drift_flags(data, rate, rate))
    flags.extend(_anomaly_flags(data, attachment, price, rate, seed))
    flags = _merge_related_signals(flags)

    flags.sort(
        key=lambda flag: (
            -(flag.exposure or 0.0),
            flag.pattern_id,
            flag.entity_id,
            flag.period,
        )
    )
    return flags
