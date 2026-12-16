"""Read-only questions about scored deals and flags.

These functions are the single source of numbers for both the REST API (Phase 2) and the chatbot
tools (Phase 4). They return plain JSON-safe dicts and lists (no numpy types, NaN -> None).

Guardrails live here, not in the prompt:
* groups smaller than MIN_CELL_N are reported with value None ("too few deals"),
* every value carries the n behind it,
* raw deal access is limited to a flag's evidence deals (max 10, fixed columns).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C

# ----------------------------------------------------------------------------- metrics
# Each metric: fn(deals) -> (value, n)


def _mean(col: str, subset: Callable[[pd.DataFrame], pd.Series] | None = None):
    def fn(df: pd.DataFrame):
        x = df[subset(df)] if subset is not None else df
        return (float(x[col].mean()) if len(x) else math.nan), int(len(x))
    return fn


def _attach_oe(df: pd.DataFrame):
    exp = df["p_attach_hat"].sum()
    return (float(df["product_attached"].sum() / exp) if exp > 0 else math.nan), int(len(df))


_attached = lambda df: df["product_attached"]  # noqa: E731
_gap_sold = lambda df: (df["primary_product"] == "GAP") & df["product_attached"]  # noqa: E731

METRICS: dict[str, dict] = {
    "attach_rate": dict(fn=_mean("product_attached"), unit="share",
                        label="share of deals where a product was sold"),
    "attach_oe": dict(fn=_attach_oe, unit="ratio",
                      label="products sold vs expected for the customer mix (1.0 = as expected)"),
    "price_residual": dict(fn=_mean("price_residual"), unit="$",
                           label="product price above (+) or below (-) model expectation"),
    "rate_markup": dict(fn=_mean("rate_markup"), unit="pts",
                        label="loan rate charged minus lender buy rate"),
    "rate_residual": dict(fn=_mean("rate_residual"), unit="pts",
                          label="rate markup above (+) or below (-) model expectation"),
    "budget_hug_rate": dict(fn=_mean("is_budget_hugging"), unit="share",
                            label="share of final payments within $5 of the stated budget"),
    "late_addition_rate": dict(fn=_mean("is_late_addition"), unit="share",
                               label="share of deals with a product added after payment agreed"),
    "skipped_menu_rate": dict(fn=_mean("is_skipped_or_partial_menu"), unit="share",
                              label="share of deals with no menu or a partial menu"),
    "rushed_close_rate": dict(fn=_mean("is_rushed_close", _attached), unit="share",
                              label="share of sold deals signed < 150 s after presentation"),
    "cancel_90d_rate": dict(fn=_mean("cancelled_within_90_days", _attached), unit="share",
                            label="share of sold products cancelled within 90 days"),
    "unsuitable_gap_rate": dict(fn=_mean("is_unsuitable_gap", _gap_sold), unit="share",
                                label="share of GAP sales on loans with LTV below 0.80"),
    "anomaly_rate": dict(fn=_mean("is_iso_anomaly"), unit="share",
                         label="share of deals with an unusual combination of terms, price, rate"),
}

BREAKDOWN_DIMS = ["segment", "credit_tier", "primary_product", "age_band", "vehicle_type",
                  "month", "advisor_id"]

# Which metric / view best explains each kind of flag (used by get_case)
CASE_VIEW = {
    "overcharging_everyone": dict(metric="price_residual", by="primary_product"),
    "price_discrimination": dict(metric="price_residual", by="segment", product_filter=True),
    "rate_markup_gap": dict(metric="rate_residual", by="age_band"),
    "useless_product": dict(metric="unsuitable_gap_rate", by="credit_tier"),
    "payment_packing": dict(metric="budget_hug_rate", by="advisor_id"),
    "store_wide_problem": dict(metric="budget_hug_rate", by="advisor_id"),
    "skipped_menu": dict(metric="skipped_menu_rate", by="month"),
    "menu_not_recorded": dict(metric="skipped_menu_rate", by="month"),
    "pressure_selling": dict(metric="cancel_90d_rate", by="primary_product"),
    "new_problem_recent_onset": dict(metric="rate_residual", by="month"),
    "unknown_pattern": dict(metric="anomaly_rate", by="primary_product"),
    "high_attach_vs_expected": dict(metric="attach_oe", by="credit_tier"),
    "store_drift": dict(metric="price_residual", by="month"),
}

# store_drift flag column -> the metric that shows it
STORE_DRIFT_VIEW = {"price_residual": "price_residual", "rate_residual": "rate_residual",
                    "is_budget_hugging": "budget_hug_rate", "attach_resid": "attach_oe"}

METHODS = {
    "overcharging_everyone": "Each deal's product price is compared with a model of what that "
        "product should cost given its wholesale cost, coverage and vehicle. An advisor whose average "
        "difference is more than $120 above their store's average, and statistically significant "
        "after correcting for testing all advisors (Benjamini-Hochberg), is flagged.",
    "price_discrimination": "Within one advisor and one product, each customer segment's price "
        "residuals are compared with that advisor's other customers (one-sided Welch t-test, "
        "Benjamini-Hochberg across all cells, at least 5 deals per cell). The gap is shrunk towards "
        "zero for small groups and must exceed $45.",
    "rate_markup_gap": "Loan-rate markup is modelled from credit tier, LTV, term, buy rate and "
        "vehicle, without advisor, segment or age. For each advisor, customers 62+ are compared with "
        "under-62 customers (Welch t-test, Benjamini-Hochberg). Flagged if the gap exceeds 0.5 pts.",
    "useless_product": "GAP insurance mainly helps when the loan is larger than the car's value. "
        "An advisor is flagged when more than 35% of their GAP sales (at least 5) are on loans with "
        "LTV below 0.80 and the rate is significantly above other advisors' (binomial test, BH).",
    "payment_packing": "Payment packing means padding a payment with products up to the customer's "
        "budget. A store is flagged when its share of final payments within $5 of the stated budget "
        "is 15 points above the median store (significant by a proportion test) and more than 10% "
        "of deals get a product added after the payment was agreed.",
    "store_wide_problem": "After a store is flagged for packing, its advisors are checked one by "
        "one. If at least 70% show elevated budget-hugging, the issue is treated as store-wide "
        "(process or incentives) rather than one person.",
    "skipped_menu": "Advisors should present the full product menu. Flagged when an advisor's "
        "share of deals with no menu or a partial menu is 20 points above the median advisor while "
        "they still sell more than expected for their customer mix (observed/expected > 1.05).",
    "menu_not_recorded": "Some advisors present the menu on paper, so no digital menu record "
        "exists. When an advisor has no digital record on at least 80% of deals and sells more "
        "than expected for their customer mix, this low-priority check asks the reviewer to confirm "
        "paper menus are on file. It is a record-keeping check, not a misconduct signal.",
    "pressure_selling": "Flagged when more than 15% of an advisor's product sales are signed "
        "within 150 seconds of presentation and more than 15% are cancelled within 90 days.",
    "new_problem_recent_onset": "A CUSUM chart tracks each advisor's monthly rate-markup residual "
        "against their own first three months. It accumulates rises above a 0.3-pt allowance and "
        "flags the month the total passes 0.8, which gives an onset month.",
    "unknown_pattern": "An Isolation Forest scores every deal on 12 features at once and marks the "
        "most unusual 5%. It can find combinations no single rule checks. An advisor is flagged when "
        "their share of marked deals is at least 3 times the overall share and a binomial test "
        "against the overall share is significant after Benjamini-Hochberg correction.",
    "store_drift": "Each store's monthly averages (product price vs expected, rate markup vs "
        "expected, budget-hugging, products sold vs expected) are tracked with a CUSUM chart "
        "against the store's own first three months. A store is flagged only if the shift is "
        "spread across its advisors (at least 60% moved the same way), so a change driven by one "
        "person is left to the advisor-level checks. Gives an onset month.",
    "high_attach_vs_expected": "A model predicts how likely each customer is to buy a product, "
        "given credit tier, LTV, vehicle and loan terms. Observed sales are compared with expected "
        "sales (O/E). A high raw attach rate explained by customer mix gives O/E near 1 and is NOT "
        "flagged; O/E above 1.35, significant after BH correction, is.",
}

DEAL_COLUMNS = ["deal_id", "store_id", "advisor_id", "month", "segment", "credit_tier",
                "customer_age", "primary_product", "product_attached", "product_price",
                "price_residual", "ltv", "buy_rate", "contract_rate", "rate_residual",
                "stated_budget", "final_payment", "options_presented_count",
                "present_to_sign_sec", "cancelled_within_90_days", "is_iso_anomaly"]


# ----------------------------------------------------------------------------- errors / json
class QueryError(ValueError):
    """Bad input (unknown id, metric, dimension). Message is safe to show to users and LLMs."""


def clean(obj):
    """Make values JSON-safe: numpy -> python, NaN/inf -> None, round floats."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else round(f, 4)
    if obj is pd.NaT or obj is None:
        return None
    return obj


# ----------------------------------------------------------------------------- data holder
@dataclass
class WideAngleData:
    deals: pd.DataFrame   # scored deals (no planted label)
    flags: pd.DataFrame   # flags table

    @classmethod
    def load(
        cls,
        out_dir: Path = C.DEFAULT_OUT_DIR,
        input_csv: Path = C.DEFAULT_DEALS_CSV,
        reference_csv: Path | None = None,
    ):
        """Load matching engine outputs, or score the selected input/reference datasets."""
        from .cache import cache_manifest_matches, write_cache_manifest

        input_csv = Path(input_csv)
        if reference_csv is None and input_csv.resolve() == C.DEFAULT_DEALS_CSV.resolve():
            reference_csv = C.V6_REFERENCE_DEALS_CSV
        flags_p, deals_p = out_dir / "flags.csv", out_dir / "scored_deals.csv"
        manifest_p = out_dir / "engine_cache_manifest.json"
        if (
            flags_p.exists()
            and deals_p.exists()
            and cache_manifest_matches(manifest_p, input_csv, reference_csv)
        ):
            deals, flags = pd.read_csv(deals_p), pd.read_csv(flags_p)
        else:
            from .engine import run_engine

            reference = pd.read_csv(reference_csv) if reference_csv is not None else None
            deals, flags = run_engine(pd.read_csv(input_csv), reference_deals=reference)
            out_dir.mkdir(parents=True, exist_ok=True)
            deals.to_csv(deals_p, index=False)
            flags.to_csv(flags_p, index=False)
            write_cache_manifest(manifest_p, input_csv, reference_csv)
        return cls(_prepare(deals), flags)

    @classmethod
    def from_frames(cls, deals: pd.DataFrame, flags: pd.DataFrame):
        return cls(_prepare(deals), flags.copy())


def _prepare(deals: pd.DataFrame) -> pd.DataFrame:
    d = deals.drop(columns=[C.LABEL_COL], errors="ignore").copy()
    for col in ["product_attached", "cancelled_within_90_days", "is_budget_hugging",
                "is_late_addition", "is_unsuitable_gap", "is_skipped_or_partial_menu",
                "is_rushed_close", "is_iso_anomaly", "is_age_62_plus"]:
        if col in d.columns:
            d[col] = d[col].astype(str).str.lower().eq("true") if d[col].dtype == object \
                else d[col].astype(bool)
    d["age_band"] = pd.cut(d["customer_age"], [0, 34, 49, 61, 200],
                           labels=["under 35", "35-49", "50-61", "62+"]).astype(str)
    d["vehicle_type"] = np.where(d["vehicle_age_yrs"] == 0, "new", "used")
    return d


# ----------------------------------------------------------------------------- helpers
def _entity_kind(data: WideAngleData, entity_id: str) -> str:
    if entity_id in set(data.deals["advisor_id"]):
        return "advisor"
    if entity_id in set(data.deals["store_id"]):
        return "store"
    raise QueryError(f"Unknown advisor or store '{entity_id}'. "
                     f"Use ids like 'adv_07' or 'store_3'.")


def _metric(name: str) -> dict:
    if name not in METRICS:
        raise QueryError(f"Unknown metric '{name}'. Valid metrics: {', '.join(METRICS)}.")
    return METRICS[name]


def _value(df: pd.DataFrame, metric: str) -> tuple[float, int]:
    v, n = METRICS[metric]["fn"](df)
    if n < C.MIN_CELL_N:
        return math.nan, n
    return v, n


def _rows_of(data: WideAngleData, entity_id: str) -> pd.DataFrame:
    col = "advisor_id" if _entity_kind(data, entity_id) == "advisor" else "store_id"
    return data.deals[data.deals[col] == entity_id]


def _flag_row(data: WideAngleData, flag_id: str) -> pd.Series:
    m = data.flags[data.flags["flag_id"] == flag_id]
    if m.empty:
        raise QueryError(f"Unknown flag '{flag_id}'. Use list_flags to see valid flag ids.")
    return m.iloc[0]


_FLAG_BRIEF = ["flag_id", "severity_rank", "risk_category", "scope", "entity_id", "store_id",
               "segment", "product", "strength", "n", "q_value", "onset_month", "summary"]


# ----------------------------------------------------------------------------- queries
def scope_context(role: str = "compliance_lead", store_id: str = "", advisor_id: str = "") -> dict:
    if role not in ("compliance_lead", "store_manager", "advisor"):
        raise QueryError("Invalid role.")
    return {"role": role, "store_id": store_id, "advisor_id": advisor_id}


def apply_flag_scope(data: WideAngleData, flags: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    role = ctx.get("role", "compliance_lead")
    if role == "store_manager":
        assigned = ctx.get("store_id")
        if not assigned:
            raise QueryError("Store manager requires an assigned store.")
        flags = flags[flags["store_id"] == assigned]
    elif role == "advisor":
        assigned = ctx.get("advisor_id")
        if not assigned:
            raise QueryError("Advisor requires an assigned advisor.")
        flags = flags[(flags["entity_id"] == assigned) & (flags["scope"] != "store")]
    return flags


def list_flags(data: WideAngleData, risk_category: str | None = None,
               store_id: str | None = None, entity_id: str | None = None,
               limit: int = 10, ctx: dict | None = None, status: str | None = None,
               reviewed_ids: set[str] | None = None) -> dict:
    """Ranked flags (most severe first), optionally filtered."""
    scoped = apply_flag_scope(data, data.flags, ctx or scope_context())
    f = scoped
    if risk_category:
        f = f[f["risk_category"] == risk_category]
    if store_id:
        f = f[f["store_id"] == store_id]
    if entity_id:
        f = f[f["entity_id"] == entity_id]
    if status:
        if status not in ("open", "reviewed"):
            raise QueryError("status must be 'open' or 'reviewed'.")
        reviewed = reviewed_ids or set()
        is_reviewed = f["flag_id"].isin(reviewed)
        f = f[~is_reviewed] if status == "open" else f[is_reviewed]
    matching = len(f)
    limit = max(1, min(int(limit), 100))
    f = f.sort_values("severity_rank")[_FLAG_BRIEF].head(limit).copy()

    return clean({
        "total_flags": len(scoped), "matching": matching,
        "flags": f.to_dict("records"),
        "note": "Flags are for human review, not conclusions. strength = effect / threshold.",
    })


def compare_to_peers(data: WideAngleData, entity_id: str, metric: str) -> dict:
    """An advisor vs all other advisors (or a store vs other stores) on one metric."""
    kind = _entity_kind(data, entity_id)
    _metric(metric)
    col = "advisor_id" if kind == "advisor" else "store_id"
    vals = {}
    for eid, grp in data.deals.groupby(col):
        vals[eid] = _value(grp, metric)
    value, n = vals[entity_id]
    peers = np.array([v for k, (v, _) in vals.items() if k != entity_id and not math.isnan(v)])
    out = {
        "entity_id": entity_id, "entity_type": kind, "metric": metric,
        "metric_label": METRICS[metric]["label"], "unit": METRICS[metric]["unit"],
        "value": value, "n": n,
        "peer_count": int(len(peers)),
        "peer_median": float(np.median(peers)) if len(peers) else None,
        "peer_p25": float(np.percentile(peers, 25)) if len(peers) else None,
        "peer_p75": float(np.percentile(peers, 75)) if len(peers) else None,
        "percentile": (float((peers <= value).mean() * 100)
                       if len(peers) and not math.isnan(value) else None),
    }
    if kind == "advisor":
        store = data.deals.loc[data.deals["advisor_id"] == entity_id, "store_id"].iat[0]
        out["store_id"] = store
        out["store_value"], _ = _value(data.deals[data.deals["store_id"] == store], metric)
    return clean(out)


def get_trend(data: WideAngleData, entity_id: str, metric: str) -> dict:
    """Monthly values for the entity next to the median of its peers."""
    kind = _entity_kind(data, entity_id)
    _metric(metric)
    col = "advisor_id" if kind == "advisor" else "store_id"
    rows = []
    for month, mdf in data.deals.groupby("month"):
        own = mdf[mdf[col] == entity_id]
        v, n = _value(own, metric)
        peer_vals = [_value(g, metric)[0] for k, g in mdf.groupby(col) if k != entity_id]
        peer_vals = [x for x in peer_vals if not math.isnan(x)]
        rows.append({"month": int(month), "value": v, "n": n,
                     "peer_median": float(np.median(peer_vals)) if peer_vals else None})
    onset = data.flags.loc[(data.flags["entity_id"] == entity_id)
                           & data.flags["onset_month"].notna(), "onset_month"]
    return clean({"entity_id": entity_id, "metric": metric, "unit": METRICS[metric]["unit"],
                  "metric_label": METRICS[metric]["label"], "months": rows,
                  "detected_onset_month": int(onset.min()) if len(onset) else None})


def breakdown(data: WideAngleData, entity_id: str, metric: str, by: str,
              product: str | None = None) -> dict:
    """The metric for the entity split by one dimension, next to everyone else's value."""
    kind = _entity_kind(data, entity_id)
    _metric(metric)
    if by not in BREAKDOWN_DIMS:
        raise QueryError(f"Unknown dimension '{by}'. Valid: {', '.join(BREAKDOWN_DIMS)}.")
    if by == "advisor_id" and kind != "store":
        raise QueryError("Breakdown by advisor_id only works for a store.")
    col = "advisor_id" if kind == "advisor" else "store_id"
    d = data.deals if product is None else data.deals[data.deals["primary_product"] == product]
    if product is not None and d.empty:
        raise QueryError(f"Unknown product '{product}'.")
    own, others = d[d[col] == entity_id], d[d[col] != entity_id]
    groups = []
    order = {"under 35": 0, "35-49": 1, "50-61": 2, "62+": 3}
    for g in sorted(d[by].dropna().unique(), key=lambda x: (order.get(x, 99), str(x).zfill(4))):
        v, n = _value(own[own[by] == g], metric)
        if by == "advisor_id" and n == 0:
            continue
        pv, pn = _value(others[others[by] == g], metric)
        groups.append({by: g, "value": v, "n": n,
                       "others_value": pv if by != "advisor_id" else None,
                       "hidden_small_n": bool(n < C.MIN_CELL_N)})
    return clean({"entity_id": entity_id, "metric": metric, "unit": METRICS[metric]["unit"],
                  "metric_label": METRICS[metric]["label"], "by": by, "product": product,
                  "groups": groups,
                  "note": f"Groups with fewer than {C.MIN_CELL_N} deals show value null."})


def get_deals(data: WideAngleData, flag_id: str, limit: int = 10) -> dict:
    """Example deals behind a flag (its evidence deals only)."""
    f = _flag_row(data, flag_id)
    ids = [] if pd.isna(f["evidence_deal_ids"]) else str(f["evidence_deal_ids"]).split(";")
    ids = ids[: max(1, min(int(limit), C.MAX_EVIDENCE_DEALS))]
    rows = data.deals.set_index("deal_id").loc[ids].reset_index()
    cols = [c for c in DEAL_COLUMNS if c in rows.columns]
    return clean({"flag_id": flag_id, "deals": rows[cols].to_dict("records")})


def explain_method(risk_category: str) -> dict:
    if risk_category not in METHODS:
        raise QueryError(f"Unknown risk category '{risk_category}'. "
                         f"Valid: {', '.join(METHODS)}.")
    return {"risk_category": risk_category, "method": METHODS[risk_category]}


def get_case(data: WideAngleData, flag_id: str) -> dict:
    """Everything a reviewer needs for one flag: the flag, peer comparison, trend, breakdown,
    example deals, and how it was detected."""
    f = _flag_row(data, flag_id)
    view = CASE_VIEW.get(f["risk_category"], dict(metric="attach_oe", by="month"))
    entity, metric = f["entity_id"], view["metric"]
    if f["risk_category"] == "store_drift":  # flag_id "store_drift:<store>:<column>"
        metric = STORE_DRIFT_VIEW.get(str(f["flag_id"]).rsplit(":", 1)[-1], metric)
    product = f["product"] if view.get("product_filter") and not pd.isna(f["product"]) else None
    by = view["by"]
    if by == "advisor_id" and _entity_kind(data, entity) != "store":
        by = "month"
    result = {
        "flag": {k: f[k] for k in data.flags.columns},
        "peer_comparison": compare_to_peers(data, entity, metric),
        "trend": get_trend(data, entity, metric),
        "breakdown": breakdown(data, entity, metric, by, product=product),
        "example_deals": get_deals(data, flag_id)["deals"],
        "method": METHODS.get(f["risk_category"]),
    }
    if f.get("scope") != "store" and entity in set(data.deals["advisor_id"]):
        result["advisor_store_id"] = data.deals.loc[
            data.deals["advisor_id"] == entity, "store_id"
        ].iat[0]
    return clean(result)


def heatmap(data: WideAngleData, metric: str = "rate_residual") -> dict:
    """Advisors x months grid of one metric (the deck's cover-slide picture)."""
    _metric(metric)
    cells = []
    for (adv, month), g in data.deals.groupby(["advisor_id", "month"]):
        v, n = _value(g, metric)
        cells.append({"advisor_id": adv, "month": int(month), "value": v, "n": n})
    stores = (data.deals.drop_duplicates("advisor_id").set_index("advisor_id")["store_id"]
              .to_dict())

    def entity_number(entity_id: str) -> int:
        numbers = re.findall(r"\d+", str(entity_id))
        return int(numbers[-1]) if numbers else -1

    ordered_advisors = sorted(stores, key=lambda x: (entity_number(x), x))
    ordered_stores = sorted(set(stores.values()), key=lambda x: (entity_number(x), x))
    return clean({"metric": metric, "unit": METRICS[metric]["unit"],
                  "metric_label": METRICS[metric]["label"],
                  "advisors": ordered_advisors,
                  "stores": ordered_stores,
                  "advisor_store": stores,
                  "months": sorted(int(m) for m in data.deals["month"].unique()),
                  "cells": cells})


def list_entities(data: WideAngleData) -> dict:
    adv = (data.deals.groupby(["advisor_id", "store_id"]).size().reset_index(name="n_deals"))
    flagged = data.flags.groupby("entity_id").size().to_dict()
    adv["n_flags"] = adv["advisor_id"].map(flagged).fillna(0).astype(int)
    st = data.deals.groupby("store_id").agg(n_deals=("deal_id", "count"),
                                            n_advisors=("advisor_id", "nunique")).reset_index()
    st["n_flags"] = st["store_id"].map(flagged).fillna(0).astype(int)
    return clean({"advisors": adv.to_dict("records"), "stores": st.to_dict("records")})


def list_metrics() -> dict:
    return {"metrics": [{"name": k, "unit": v["unit"], "label": v["label"]}
                        for k, v in METRICS.items()],
            "breakdown_dimensions": BREAKDOWN_DIMS}


# ----------------------------------------------------------------------------- overview questions
# Answers to everyday questions ("how many stores?", "who has the highest markup?", "tell me about
# advisor 12") so the chatbot never has to say "I don't have that number".
PROFILE_METRICS = ["attach_rate", "attach_oe", "price_residual", "rate_markup", "rate_residual",
                   "budget_hug_rate", "skipped_menu_rate", "cancel_90d_rate"]


def get_overview(data: WideAngleData) -> dict:
    """Size of the data set, flag counts, and group-wide averages."""
    d, f = data.deals, data.flags
    stores = (d.groupby("store_id").agg(deals=("deal_id", "count"),
                                        advisors=("advisor_id", "nunique")).reset_index())
    flag_by_store = f.groupby("store_id").size().to_dict()
    stores["flags"] = stores["store_id"].map(flag_by_store).fillna(0).astype(int)
    overall = {}
    for m in ["attach_rate", "rate_markup", "price_residual", "budget_hug_rate",
              "skipped_menu_rate", "cancel_90d_rate"]:
        v, n = _value(d, m)
        overall[m] = {"value": v, "n": n, "unit": METRICS[m]["unit"]}
    overall["avg_product_price"] = {"value": float(d.loc[d["product_attached"], "product_price"]
                                                   .mean()), "unit": "$"}
    months = sorted(int(m) for m in d["month"].unique())
    return clean({
        "deals": len(d), "stores": int(d["store_id"].nunique()),
        "advisors": int(d["advisor_id"].nunique()),
        "months": len(months), "first_month": months[0], "last_month": months[-1],
        "products": sorted(d["primary_product"].dropna().unique().tolist()),
        "customer_segments": sorted(d["segment"].dropna().unique().tolist()),
        "credit_tiers": sorted(d["credit_tier"].dropna().unique().tolist()),
        "deals_with_product_sold": int(d["product_attached"].sum()),
        "per_store": stores.to_dict("records"),
        "flags_total": len(f),
        "flagged_advisors": int(f.loc[f["scope"] != "store", "entity_id"].nunique()),
        "flagged_stores": int(f.loc[f["scope"] == "store", "entity_id"].nunique()),
        "flags_by_category": f["risk_category"].value_counts().to_dict(),
        "group_averages": overall,
        "note": "Synthetic data. Flags are screening signals for human review.",
    })


def rank_entities(data: WideAngleData, metric: str, level: str = "advisor",
                  order: str = "desc", limit: int = 5, store_id: str | None = None) -> dict:
    """Advisors (or stores) ranked by a metric. Entities with too few deals are left out."""
    _metric(metric)
    if level not in ("advisor", "store"):
        raise QueryError("level must be 'advisor' or 'store'.")
    if order not in ("desc", "asc"):
        raise QueryError("order must be 'desc' (highest first) or 'asc' (lowest first).")
    d = data.deals
    if store_id:
        if store_id not in set(d["store_id"]):
            raise QueryError(f"Unknown store '{store_id}'. Use ids like 'store_3'.")
        d = d[d["store_id"] == store_id]
    col = "advisor_id" if level == "advisor" else "store_id"
    flagged = data.flags.groupby("entity_id").size().to_dict()
    rows = []
    for eid, grp in d.groupby(col):
        v, n = _value(grp, metric)
        if math.isnan(v):
            continue
        r = {"entity_id": eid, "value": v, "n": n, "open_flags": int(flagged.get(eid, 0))}
        if level == "advisor":
            r["store_id"] = grp["store_id"].iat[0]
        rows.append(r)
    rows.sort(key=lambda r: r["value"], reverse=(order == "desc"))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    vals = [r["value"] for r in rows]
    adjusted = metric in ("attach_oe", "price_residual", "rate_residual")
    return clean({
        "metric": metric, "metric_label": METRICS[metric]["label"],
        "unit": METRICS[metric]["unit"], "level": level, "order": order, "store_id": store_id,
        "ranked": len(rows), "median": float(np.median(vals)) if vals else None,
        "top": rows[: max(1, min(int(limit), 40))],
        "note": ("Adjusted for customer and deal mix." if adjusted else
                 "Raw value, NOT adjusted for customer mix; a high value alone is not a problem."),
    })


def get_profile(data: WideAngleData, entity_id: str) -> dict:
    """One advisor or store at a glance: size, open flags, key metrics with peer percentiles."""
    kind = _entity_kind(data, entity_id)
    rows = _rows_of(data, entity_id)
    metrics = {}
    for m in PROFILE_METRICS:
        c = compare_to_peers(data, entity_id, m)
        metrics[m] = {"value": c["value"], "n": c["n"], "peer_median": c["peer_median"],
                      "percentile": c["percentile"], "unit": c["unit"]}
    f = data.flags[data.flags["entity_id"] == entity_id].sort_values("severity_rank")
    out = {"entity_id": entity_id, "entity_type": kind, "deals": len(rows),
           "months_active": sorted(int(m) for m in rows["month"].unique()),
           "open_flags": f[["flag_id", "severity_rank", "risk_category", "summary"]]
           .to_dict("records"),
           "metrics": metrics,
           "note": "percentile = share of peers at or below this value."}
    if kind == "advisor":
        out["store_id"] = rows["store_id"].iat[0]
    else:
        out["advisors"] = sorted(rows["advisor_id"].unique().tolist())
        out["flags_on_its_advisors"] = int(data.flags[(data.flags["store_id"] == entity_id)
                                                      & (data.flags["scope"] != "store")].shape[0])
    return clean(out)


def normalize_entity_id(data: WideAngleData, raw: str) -> str:
    """'advisor 7', 'adv7', 'adv_7', '7' -> 'adv_07'; 'store 3', 'Store_3' -> 'store_3'."""
    s = str(raw).strip().lower()
    known_adv, known_store = set(data.deals["advisor_id"]), set(data.deals["store_id"])
    if s in known_adv or s in known_store:
        return s
    m = re.fullmatch(r"(adv(?:isor)?|store)?[\s_\-#]*0*(\d+)", s)
    if not m:
        return str(raw).strip()
    kind, num = m.group(1) or "adv", int(m.group(2))
    cand = f"store_{num}" if kind == "store" else f"adv_{num:02d}"
    return cand if cand in known_adv | known_store else str(raw).strip()
