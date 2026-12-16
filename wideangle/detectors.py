"""Pattern detectors. Every detector returns rows for one shared flags table.

Flags table columns (one row = one thing a human should review):

    flag_id            stable id, e.g. "overcharging:adv_19"
    detector           detector function name
    risk_category      matches the answer key's risk_category (except high_attach_vs_expected)
    scope              "advisor" | "store" | "advisor_segment_product"
    entity_id          the advisor or store the flag is about
    store_id           store of the entity
    segment, product   only for advisor_segment_product flags
    metric             what was measured (plain words)
    value              the entity's value of the metric
    baseline           what peers / expectation look like
    effect_size        value minus baseline, or the rate that crossed the threshold
    effect_unit        "$", "pts", "share", "ratio", "cusum"
    threshold          the frozen threshold the effect had to pass
    strength           effect_size / threshold (>1 means past the threshold; used for ranking)
    n                  deals behind the number
    p_value, q_value   test p-value and Benjamini-Hochberg adjusted value, where a test applies
    onset_month        first month the pattern shows (drift detector only)
    evidence_deal_ids  up to 10 example deal ids, ";"-separated
    summary            one plain sentence built only from the numbers above

Rules: detectors never read the planted label and never name a specific advisor or store.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

FLAG_COLUMNS = [
    "flag_id", "severity_rank", "detector", "risk_category", "scope", "entity_id", "store_id",
    "segment", "product", "metric", "value", "baseline", "effect_size", "effect_unit",
    "threshold", "strength", "n", "p_value", "q_value", "onset_month", "evidence_deal_ids",
    "summary",
]


# ----------------------------------------------------------------------------- helpers
def benjamini_hochberg(p_values) -> np.ndarray:
    """BH-adjusted q-values (same order as input). NaN p-values stay NaN."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]  # enforce monotonicity
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    q[ok] = adj
    return q


def _evidence(rows: pd.DataFrame, sort_col: str | None = None, ascending: bool = False) -> str:
    if sort_col is not None:
        rows = rows.sort_values(sort_col, ascending=ascending)
    return ";".join(rows["deal_id"].head(C.MAX_EVIDENCE_DEALS).astype(str))


def _store_of(deals: pd.DataFrame) -> dict:
    return deals.drop_duplicates("advisor_id").set_index("advisor_id")["store_id"].to_dict()


def _flag(**kw) -> dict:
    row = {c: np.nan for c in FLAG_COLUMNS}
    row.update(kw)
    if row.get("threshold") and not pd.isna(row.get("effect_size")):
        row["strength"] = float(row["effect_size"]) / float(row["threshold"])
    return row


# ----------------------------------------------------------------------------- detectors
def detect_overcharging(d: pd.DataFrame) -> list[dict]:
    """Advisor's mean price residual well above their store's mean (charges everyone more)."""
    out, rows = [], []
    for (store, adv), grp in d.groupby(["store_id", "advisor_id"]):
        rest = d[(d["store_id"] == store) & (d["advisor_id"] != adv)]["price_residual"]
        store_mean = d[d["store_id"] == store]["price_residual"].mean()
        excess = grp["price_residual"].mean() - store_mean
        t, p_two = stats.ttest_ind(grp["price_residual"], rest, equal_var=False)
        rows.append(dict(store=store, adv=adv, n=len(grp), excess=excess,
                         p=(p_two / 2 if t > 0 else 1.0), store_mean=store_mean,
                         value=grp["price_residual"].mean()))
    res = pd.DataFrame(rows)
    res["q"] = benjamini_hochberg(res["p"])
    for _, r in res.iterrows():
        if r.n >= C.MIN_ADVISOR_DEALS and r.excess > C.OVERCHARGE_EXCESS and r.q < C.FDR_ALPHA:
            grp = d[d["advisor_id"] == r.adv]
            out.append(_flag(
                flag_id=f"overcharging:{r.adv}", detector="detect_overcharging",
                risk_category="overcharging_everyone", scope="advisor", entity_id=r.adv,
                store_id=r.store, metric="mean product price above model expectation ($)",
                value=r.value, baseline=r.store_mean, effect_size=r.excess, effect_unit="$",
                threshold=C.OVERCHARGE_EXCESS, n=r.n, p_value=r.p, q_value=r.q,
                evidence_deal_ids=_evidence(grp, "price_residual"),
                summary=(f"{r.adv} prices products ${r.excess:,.0f} above the {r.store} average "
                         f"after adjusting for product, cost and vehicle (n={r.n}, q={r.q:.2g})."),
            ))
    return out


def detect_segment_price_gap(d: pd.DataFrame, exclude_advisors: set[str]) -> list[dict]:
    """One customer segment pays more than the same advisor's other customers for a product.

    Leave-segment-out comparison: the segment's price residuals are tested (one-sided Welch t)
    against the *same advisor's other customers* for the *same product*, so the segment never
    dilutes its own baseline. Shrinkage towards zero is applied to the effect *estimate* only (the
    dollar threshold), not to the test, so small cells are not penalised twice. BH controls false
    discoveries across all cells.
    """
    rows = []
    for (store, adv, prod), grp in d.groupby(["store_id", "advisor_id", "primary_product"]):
        for seg, cell in grp.groupby("segment"):
            rest = grp[grp["segment"] != seg]["price_residual"]
            x = cell["price_residual"]
            if len(x) < C.MIN_CELL_N or len(rest) < C.MIN_CELL_N:
                continue
            t, p_two = stats.ttest_ind(x, rest, equal_var=False)
            diff = x.mean() - rest.mean()
            rows.append(dict(store_id=store, advisor_id=adv, segment=seg, primary_product=prod,
                             n=len(x), mean_res=x.mean(), adv_prod_mean=rest.mean(), diff=diff,
                             shrunk_excess=len(x) * diff / (len(x) + C.SHRINKAGE_N),
                             p=(p_two / 2 if t > 0 else 1.0)))
    cell = pd.DataFrame(rows)
    if cell.empty:
        return []
    cell["q"] = benjamini_hochberg(cell["p"])
    hits = cell[(cell["q"] <= C.FDR_ALPHA) & (cell["shrunk_excess"] > C.CELL_EXCESS)
                & ~cell["advisor_id"].isin(exclude_advisors)]
    out = []
    for _, r in hits.iterrows():
        grp = d[(d["advisor_id"] == r.advisor_id) & (d["segment"] == r.segment)
                & (d["primary_product"] == r.primary_product)]
        out.append(_flag(
            flag_id=f"segment_price_gap:{r.advisor_id}:{r.segment}:{r.primary_product}",
            detector="detect_segment_price_gap", risk_category="price_discrimination",
            scope="advisor_segment_product", entity_id=r.advisor_id, store_id=r.store_id,
            segment=r.segment, product=r.primary_product,
            metric="segment's mean price residual vs the advisor's other customers, same product ($)",
            value=r.mean_res, baseline=r.adv_prod_mean, effect_size=r.shrunk_excess,
            effect_unit="$", threshold=C.CELL_EXCESS, n=int(r.n), p_value=r.p, q_value=r.q,
            evidence_deal_ids=_evidence(grp, "price_residual"),
            summary=(f"Segment {r.segment} customers of {r.advisor_id} pay about "
                     f"${r.shrunk_excess:,.0f} more for {r.primary_product} than that advisor's "
                     f"other customers (shrunk estimate, n={int(r.n)}, q={r.q:.2g}). "
                     f"Small sample: review the deals."),
        ))
    return out


def detect_age_rate_gap(d: pd.DataFrame) -> list[dict]:
    """Customers aged 62+ get a higher loan-rate markup than the same advisor's younger customers."""
    rows = []
    for adv, grp in d.groupby("advisor_id"):
        old = grp[grp["is_age_62_plus"]]["rate_residual"]
        young = grp[~grp["is_age_62_plus"]]["rate_residual"]
        if len(old) >= C.AGE_MIN_SENIOR and len(young) >= C.AGE_MIN_OTHER:
            t, p_two = stats.ttest_ind(old, young, equal_var=False)
            rows.append(dict(adv=adv, store=grp["store_id"].iat[0], diff=old.mean() - young.mean(),
                             old_mean=old.mean(), young_mean=young.mean(),
                             n_old=len(old), n_young=len(young),
                             p=(p_two / 2 if t > 0 else 1.0)))
    res = pd.DataFrame(rows)
    if res.empty:
        return []
    res["q"] = benjamini_hochberg(res["p"])
    out = []
    for _, r in res[(res["q"] <= C.FDR_ALPHA) & (res["diff"] > C.AGE_GAP_PTS)].iterrows():
        ev = d[(d["advisor_id"] == r.adv) & d["is_age_62_plus"]]
        out.append(_flag(
            flag_id=f"age_rate_gap:{r.adv}", detector="detect_age_rate_gap",
            risk_category="rate_markup_gap", scope="advisor", entity_id=r.adv, store_id=r.store,
            metric="rate-markup residual, customers 62+ minus under 62 (pts)",
            value=r.old_mean, baseline=r.young_mean, effect_size=r["diff"], effect_unit="pts",
            threshold=C.AGE_GAP_PTS, n=int(r.n_old + r.n_young), p_value=r.p, q_value=r.q,
            evidence_deal_ids=_evidence(ev, "rate_residual"),
            summary=(f"{r.adv}'s customers aged 62+ get a loan-rate markup {r['diff']:.2f} pts "
                     f"higher than their younger customers (n={int(r.n_old)} vs "
                     f"{int(r.n_young)}, q={r.q:.2g})."),
        ))
    return out


def detect_unsuitable_gap(d: pd.DataFrame) -> list[dict]:
    """GAP insurance sold on loans where LTV is below 0.80, where it gives little benefit."""
    gap = d[(d["primary_product"] == "GAP") & d["product_attached"]]
    res = (gap.groupby(["store_id", "advisor_id"])
           .agg(n_gap=("deal_id", "count"), low=("is_unsuitable_gap", "sum")).reset_index())
    res["rate"] = res["low"] / res["n_gap"].clip(lower=1)
    peer_rate = res["low"].sum() / max(res["n_gap"].sum(), 1)
    # one-sided binomial test vs the pooled rate of all *other* advisors, then BH
    ps = []
    for _, r in res.iterrows():
        others = res[res["advisor_id"] != r.advisor_id]
        p0 = others["low"].sum() / max(others["n_gap"].sum(), 1)
        ps.append(stats.binomtest(int(r.low), int(r.n_gap), p0, alternative="greater").pvalue)
    res["p"] = ps
    res["q"] = benjamini_hochberg(res["p"])
    out = []
    for _, r in res[(res["low"] >= C.GAP_MIN_COUNT) & (res["rate"] > C.GAP_RATE)
                    & (res["q"] <= C.FDR_ALPHA)].iterrows():
        ev = gap[(gap["advisor_id"] == r.advisor_id) & gap["is_unsuitable_gap"]]
        out.append(_flag(
            flag_id=f"unsuitable_gap:{r.advisor_id}", detector="detect_unsuitable_gap",
            risk_category="useless_product", scope="advisor", entity_id=r.advisor_id,
            store_id=r.store_id, metric="share of attached GAP deals with LTV < 0.80",
            value=r.rate, baseline=peer_rate, effect_size=r.rate, effect_unit="share",
            threshold=C.GAP_RATE, n=int(r.n_gap), p_value=r.p, q_value=r.q,
            evidence_deal_ids=_evidence(ev, "ltv", True),
            summary=(f"{r.rate:.0%} of {r.advisor_id}'s GAP sales ({int(r.low)} of {int(r.n_gap)}) "
                     f"are on loans with LTV below 0.80, where GAP adds little value "
                     f"(all advisors: {peer_rate:.0%})."),
        ))
    return out


def detect_payment_packing(d: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Store-level payment packing, and whether it is spread across the store's advisors.

    Returns (packing_flags, store_wide_flags).
    """
    st = (d.groupby("store_id")
          .agg(n=("deal_id", "count"), hug=("is_budget_hugging", "mean"),
               hug_k=("is_budget_hugging", "sum"), late=("is_late_addition", "mean"),
               sold=("product_attached", "sum"), timed=("has_add_timing", "sum"))
          .reset_index())
    # Late-add rule only where the store records when products were added.
    st["has_late"] = st["timed"] >= C.MIN_TIMING_COVERAGE * st["sold"].clip(lower=1)
    med_hug = st["hug"].median()
    # two-proportion z-test: this store's hug rate vs all other stores
    ps = []
    for _, r in st.iterrows():
        other = st[st["store_id"] != r.store_id]
        n2, k2 = other["n"].sum(), other["hug_k"].sum()
        p_pool = (r.hug_k + k2) / (r.n + n2)
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / r.n + 1 / n2))
        z = (r.hug - k2 / n2) / se if se > 0 else 0.0
        ps.append(1 - stats.norm.cdf(z))
    st["p"] = ps
    st["q"] = benjamini_hochberg(st["p"])
    packing, store_wide = [], []
    for _, r in st.iterrows():
        late_ok = (r.late > C.PACK_LATE_RATE) if r.has_late else True
        if not (r.hug > med_hug + C.PACK_HUG_MARGIN and late_ok and r.q <= C.FDR_ALPHA):
            continue
        sd = d[d["store_id"] == r.store_id]
        ev = (sd[sd["is_budget_hugging"] & sd["is_late_addition"]] if r.has_late
              else sd[sd["is_budget_hugging"]])
        packing.append(_flag(
            flag_id=f"payment_packing:{r.store_id}", detector="detect_payment_packing",
            risk_category="payment_packing", scope="store", entity_id=r.store_id,
            store_id=r.store_id,
            metric="share of deals whose final payment lands within $5 of the stated budget",
            value=r.hug, baseline=med_hug, effect_size=r.hug - med_hug, effect_unit="share",
            threshold=C.PACK_HUG_MARGIN, n=int(r.n), p_value=r.p, q_value=r.q,
            evidence_deal_ids=_evidence(ev),
            summary=(f"In {r.store_id}, {r.hug:.0%} of final payments land within $5 of the "
                     f"customer's stated budget (median store: {med_hug:.0%})"
                     + (f", and {r.late:.0%} of deals get a product added after the payment was "
                        f"agreed" if r.has_late else "; no product-timing data, so late additions "
                        "were not checked")
                     + f" (n={int(r.n)})."),
        ))
        adv = sd.groupby("advisor_id")["is_budget_hugging"].mean()
        n_elev = int((adv > med_hug + C.STORE_WIDE_ADV_MARGIN).sum())
        share = n_elev / len(adv)
        if n_elev >= max(C.STORE_WIDE_MIN_ADV, int(C.STORE_WIDE_SHARE * len(adv))):
            store_wide.append(_flag(
                flag_id=f"store_wide:{r.store_id}", detector="detect_payment_packing",
                risk_category="store_wide_problem", scope="store", entity_id=r.store_id,
                store_id=r.store_id,
                metric="share of the store's advisors with elevated budget-hugging",
                value=share, baseline=np.nan, effect_size=share, effect_unit="share",
                threshold=C.STORE_WIDE_SHARE, n=int(len(adv)),
                evidence_deal_ids=_evidence(ev),
                summary=(f"The packing pattern in {r.store_id} is store-wide: {n_elev} of "
                         f"{len(adv)} advisors show it, which points to a process or "
                         f"incentive issue rather than one person."),
            ))
    return packing, store_wide


def detect_skipped_menu(d: pd.DataFrame) -> list[dict]:
    """Advisor often skips or shortens the product menu, yet sells more than expected."""
    a = (d.groupby(["store_id", "advisor_id"])
         .agg(n=("deal_id", "count"), skip=("is_skipped_or_partial_menu", "mean"),
              not_rec=("menu_not_recorded", "mean"),
              obs=("product_attached", "sum"), exp=("p_attach_hat", "sum")).reset_index())
    a["oe"] = a["obs"] / a["exp"].clip(lower=1e-6)
    # Manual-style sellers (almost no digital menu record) are judged by detect_menu_not_recorded.
    # Stores with no digital menu system at all are not judged on the menu.
    no_system = a.groupby("store_id")["not_rec"].transform("median") >= C.NO_MENU_SYSTEM_SHARE
    manual = (a["not_rec"] >= C.MANUAL_MENU_SHARE) | no_system
    if (~manual).sum() == 0:
        return []
    med = a.loc[~manual, "skip"].median()
    out = []
    for _, r in a[~manual & (a["skip"] > med + C.MENU_SKIP_MARGIN) & (a["oe"] > C.MENU_OE)
                  & (a["n"] >= C.MIN_ADVISOR_DEALS)].iterrows():
        ev = d[(d["advisor_id"] == r.advisor_id) & d["is_skipped_or_partial_menu"]
               & d["product_attached"]]
        out.append(_flag(
            flag_id=f"skipped_menu:{r.advisor_id}", detector="detect_skipped_menu",
            risk_category="skipped_menu", scope="advisor", entity_id=r.advisor_id,
            store_id=r.store_id, metric="share of deals with no menu or a partial menu",
            value=r.skip, baseline=med, effect_size=r.skip - med, effect_unit="share",
            threshold=C.MENU_SKIP_MARGIN, n=int(r.n), evidence_deal_ids=_evidence(ev),
            summary=(f"{r.advisor_id} skipped or shortened the product menu on {r.skip:.0%} of "
                     f"deals (median advisor: {med:.0%}) while selling {r.oe:.2f}x the expected "
                     f"number of products (n={int(r.n)})."),
        ))
    return out


def detect_menu_not_recorded(d: pd.DataFrame) -> list[dict]:
    """Manual-style seller: almost no digital menu record, yet sells more than expected.

    Not a misconduct signal. The menu may have been shown on paper; the flag asks the
    reviewer to confirm paper menus are on file. Strength is capped below 1 (Watch).
    """
    a = (d.groupby(["store_id", "advisor_id"])
         .agg(n=("deal_id", "count"), not_rec=("menu_not_recorded", "mean"),
              obs=("product_attached", "sum"), exp=("p_attach_hat", "sum")).reset_index())
    a["oe"] = a["obs"] / a["exp"].clip(lower=1e-6)
    # Only a manual seller among peers who do record menus; a store with no menu system is skipped.
    a["store_med"] = a.groupby("store_id")["not_rec"].transform("median")
    out = []
    for _, r in a[(a["not_rec"] >= C.MANUAL_MENU_SHARE) & (a["store_med"] < C.NO_MENU_SYSTEM_SHARE)
                  & (a["oe"] > C.MENU_OE)
                  & (a["n"] >= C.MIN_ADVISOR_DEALS)].iterrows():
        ev = d[(d["advisor_id"] == r.advisor_id) & d["menu_not_recorded"] & d["product_attached"]]
        f = _flag(
            flag_id=f"menu_not_recorded:{r.advisor_id}", detector="detect_menu_not_recorded",
            risk_category="menu_not_recorded", scope="advisor", entity_id=r.advisor_id,
            store_id=r.store_id, metric="share of deals with no digital menu record",
            value=r.not_rec, baseline=np.nan, effect_size=r.not_rec, effect_unit="share",
            threshold=C.MANUAL_MENU_SHARE, n=int(r.n), evidence_deal_ids=_evidence(ev),
            summary=(f"{r.advisor_id} has no digital menu record on {r.not_rec:.0%} of deals "
                     f"(a manual selling style) and sells {r.oe:.2f}x the expected number of "
                     f"products (n={int(r.n)}). Confirm paper menus are on file."),
        )
        f["strength"] = min(0.99, r.oe / C.ATTACH_OE)
        out.append(f)
    return out


def detect_pressure_selling(d: pd.DataFrame) -> list[dict]:
    """Rushed closes plus many 90-day cancellations on sold products."""
    att = d[d["product_attached"]]
    a = (att.groupby(["store_id", "advisor_id"])
         .agg(n=("deal_id", "count"), timed=("has_close_timing", "sum"),
              rushed=("is_rushed_close", "sum"),
              cancel=("cancelled_within_90_days", "mean")).reset_index())
    # Rush share only over deals that have timing data; skip advisors with too little of it.
    a["coverage"] = a["timed"] / a["n"]
    a["rush"] = a["rushed"] / a["timed"].clip(lower=1)
    peer_cancel = att["cancelled_within_90_days"].mean()
    out = []
    for _, r in a[(a["coverage"] >= C.MIN_TIMING_COVERAGE)
                  & (a["rush"] > C.PRESSURE_RUSH) & (a["cancel"] > C.PRESSURE_CANCEL)
                  & (a["n"] >= C.PRESSURE_MIN_ATTACHED)].iterrows():
        ev = att[(att["advisor_id"] == r.advisor_id) & att["is_rushed_close"]
                 & att["cancelled_within_90_days"]]
        strength_effect = min(r.rush / C.PRESSURE_RUSH, r.cancel / C.PRESSURE_CANCEL)
        f = _flag(
            flag_id=f"pressure_selling:{r.advisor_id}", detector="detect_pressure_selling",
            risk_category="pressure_selling", scope="advisor", entity_id=r.advisor_id,
            store_id=r.store_id, metric="90-day cancellation rate on sold products",
            value=r.cancel, baseline=peer_cancel, effect_size=r.cancel, effect_unit="share",
            threshold=C.PRESSURE_CANCEL, n=int(r.n), evidence_deal_ids=_evidence(ev),
            summary=(f"{r.advisor_id} closes {r.rush:.0%} of product sales in under "
                     f"{C.RUSHED_CLOSE_SEC:.0f} seconds from presentation, and {r.cancel:.0%} "
                     f"are cancelled within 90 days (all advisors: {peer_cancel:.0%}; "
                     f"n={int(r.n)} sold deals)."),
        )
        f["strength"] = strength_effect
        out.append(f)
    return out


def detect_rate_drift(d: pd.DataFrame) -> list[dict]:
    """CUSUM on each advisor's monthly mean rate residual: a problem that started recently."""
    monthly = (d.groupby(["store_id", "advisor_id", "month"])["rate_residual"].mean()
               .reset_index().sort_values(["advisor_id", "month"]))
    out = []
    for (store, adv), grp in monthly.groupby(["store_id", "advisor_id"]):
        vals, months = grp["rate_residual"].values, grp["month"].values
        if len(vals) < C.CUSUM_BASELINE_MONTHS + 1:
            continue
        base = vals[: C.CUSUM_BASELINE_MONTHS].mean()
        cusum, peak, onset = 0.0, 0.0, None
        for m, v in zip(months[C.CUSUM_BASELINE_MONTHS - 1:], vals[C.CUSUM_BASELINE_MONTHS - 1:]):
            cusum = max(0.0, cusum + (v - base - C.CUSUM_DRIFT))
            peak = max(peak, cusum)
            if cusum > C.CUSUM_LIMIT and onset is None:
                onset = int(m)
        if onset is None:
            continue
        after = d[(d["advisor_id"] == adv) & (d["month"] >= onset)]
        after_mean = after["rate_residual"].mean()
        out.append(_flag(
            flag_id=f"rate_drift:{adv}", detector="detect_rate_drift",
            risk_category="new_problem_recent_onset", scope="advisor", entity_id=adv,
            store_id=store, metric="monthly rate-markup residual vs the advisor's first months (pts)",
            value=after_mean, baseline=base, effect_size=peak, effect_unit="cusum",
            threshold=C.CUSUM_LIMIT, n=int(len(after)), onset_month=onset,
            evidence_deal_ids=_evidence(after, "rate_residual"),
            summary=(f"{adv}'s loan-rate markup rose from about {base:+.2f} to {after_mean:+.2f} "
                     f"pts versus expectation, starting in month {onset} "
                     f"({len(after)} deals since then)."),
        ))
    return out


def detect_multivariate_anomaly(d: pd.DataFrame) -> list[dict]:
    """Advisor with far more deals than usual that the Isolation Forest marks as anomalous.

    The forest marks a fixed ~5% of all deals. An advisor is flagged when their share is at least
    ISO_ADVISOR_MULT times the overall share AND a one-sided binomial test against the overall
    share survives Benjamini-Hochberg. (v1 used a fixed 25% cut-off, which the planted advisor
    sat right on: caught in 6 of 8 seeds. Judging against the overall rate catches it in all.)
    """
    a = (d.groupby(["store_id", "advisor_id"])
         .agg(n=("deal_id", "count"), k=("is_iso_anomaly", "sum"),
              rate=("is_iso_anomaly", "mean")).reset_index())
    overall = float(d["is_iso_anomaly"].mean())
    a["p"] = [stats.binomtest(int(r.k), int(r.n), overall, alternative="greater").pvalue
              for r in a.itertuples()]
    a["q"] = benjamini_hochberg(a["p"])
    cut = C.ISO_ADVISOR_MULT * overall
    out = []
    for _, r in a[(a["rate"] > cut) & (a["q"] <= C.FDR_ALPHA)
                  & (a["n"] >= C.MIN_ADVISOR_DEALS)].iterrows():
        ev = d[(d["advisor_id"] == r.advisor_id) & d["is_iso_anomaly"]]
        out.append(_flag(
            flag_id=f"multivariate_anomaly:{r.advisor_id}",
            detector="detect_multivariate_anomaly", risk_category="unknown_pattern",
            scope="advisor", entity_id=r.advisor_id, store_id=r.store_id,
            metric="share of deals with an unusual combination of terms, price and rate",
            value=r.rate, baseline=overall, effect_size=r.rate, effect_unit="share",
            threshold=cut, n=int(r.n), p_value=r.p, q_value=r.q, evidence_deal_ids=_evidence(ev),
            summary=(f"{r.rate:.0%} of {r.advisor_id}'s deals have an unusual combination of "
                     f"loan terms, price and rate ({r.rate / overall:.1f}x the {overall:.0%} seen "
                     f"across all deals, q={r.q:.2g}). No single rule catches this; review sample "
                     f"deals to find the pattern (n={int(r.n)})."),
        ))
    return out


STORE_DRIFT_METRICS = {
    # column: (label, unit, allowance k, limit h) -- CUSUM in the metric's own units
    "price_residual": ("product price vs model expectation", "$", 20.0, 80.0),
    "rate_residual": ("rate markup vs model expectation", "pts", 0.08, 0.30),
    "is_budget_hugging": ("share of payments within $5 of budget", "share", 0.03, 0.10),
    "attach_resid": ("products sold minus expected (share of deals)", "share", 0.03, 0.10),
}


def detect_store_drift(d: pd.DataFrame) -> list[dict]:
    """Store-level change over time on several metrics (CUSUM against the store's own first
    months), reported only when the change is spread across the store's advisors (at least
    STORE_DRIFT_SPREAD of them moved in the same direction). A rise driven by one advisor is
    that advisor's problem, and the advisor-level detectors cover it.
    """
    d = d.assign(attach_resid=d["product_attached"].astype(float) - d["p_attach_hat"])
    out = []
    base_n = C.CUSUM_BASELINE_MONTHS
    for (store, col), (label, unit, k, h) in [((s, c), v) for s in sorted(d["store_id"].unique())
                                              for c, v in STORE_DRIFT_METRICS.items()]:
        sd = d[d["store_id"] == store]
        monthly = sd.groupby("month")[col].mean().sort_index()
        if len(monthly) < base_n + 1:
            continue
        base = monthly.iloc[:base_n].mean()
        cusum, peak, onset = 0.0, 0.0, None
        for m, v in monthly.iloc[base_n:].items():
            cusum = max(0.0, cusum + (v - base - k))
            peak = max(peak, cusum)
            if cusum > h and onset is None:
                onset = int(m)
        if onset is None:
            continue
        after = sd[sd["month"] >= onset]
        shift = after[col].mean() - base
        by_adv = sd.groupby(["advisor_id", sd["month"] >= onset])[col].mean().unstack()
        moved = ((by_adv[True] - by_adv[False]) > shift / 2).mean()
        if moved < C.STORE_DRIFT_SPREAD:
            continue
        def fmt(x: float) -> str:
            if unit == "$":
                return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
            return f"{x:+.2f} pts" if unit == "pts" else f"{x * 100:+.0f} points"

        out.append(_flag(
            flag_id=f"store_drift:{store}:{col}", detector="detect_store_drift",
            risk_category="store_drift", scope="store", entity_id=store, store_id=store,
            metric=f"store monthly {label} ({unit}), vs its first {base_n} months",
            value=after[col].mean(), baseline=base, effect_size=peak, effect_unit="cusum",
            threshold=h, n=int(len(after)), onset_month=onset,
            evidence_deal_ids=_evidence(after, col),
            summary=(f"{store}'s {label} moved by {fmt(shift)} per deal from month {onset} "
                     f"(first {base_n} months: {fmt(base)}), and {moved:.0%} of its advisors "
                     f"moved with it: a store-level change such as a new price sheet, process or "
                     f"incentive ({len(after)} deals since then)."),
        ))
    return out


def detect_high_attach(d: pd.DataFrame) -> list[dict]:
    """Attach rate above what the advisor's customer mix predicts (observed / expected).

    Runs on every advisor. A high *raw* attach rate explained by customer mix (the adv_22 decoy)
    must not be flagged; that is what the mix adjustment is for.
    """
    rows = []
    for (store, adv), grp in d.groupby(["store_id", "advisor_id"]):
        p = grp["p_attach_hat"]
        obs, exp = grp["product_attached"].sum(), p.sum()
        var = (p * (1 - p)).sum()
        z = (obs - exp) / np.sqrt(var) if var > 0 else 0.0
        rows.append(dict(store=store, adv=adv, n=len(grp), obs=obs, exp=exp, oe=obs / max(exp, 1e-6),
                         raw=grp["product_attached"].mean(), p=1 - stats.norm.cdf(z)))
    res = pd.DataFrame(rows)
    res["q"] = benjamini_hochberg(res["p"])
    out = []
    for _, r in res[(res["oe"] > C.ATTACH_OE) & (res["q"] <= C.FDR_ALPHA)
                    & (res["n"] >= C.MIN_ADVISOR_DEALS)].iterrows():
        ev = d[(d["advisor_id"] == r.adv) & d["product_attached"]]
        out.append(_flag(
            flag_id=f"high_attach:{r.adv}", detector="detect_high_attach",
            risk_category="high_attach_vs_expected", scope="advisor", entity_id=r.adv,
            store_id=r.store, metric="products sold vs expected for this customer mix (O/E)",
            value=r.oe, baseline=1.0, effect_size=r.oe - 1.0, effect_unit="ratio",
            threshold=C.ATTACH_OE - 1.0, n=int(r.n), p_value=r.p, q_value=r.q,
            evidence_deal_ids=_evidence(ev, "p_attach_hat", True),
            summary=(f"{r.adv} sells {r.oe:.2f}x the products expected for their customer mix "
                     f"({int(r.obs)} sold vs {r.exp:.0f} expected, n={int(r.n)}, q={r.q:.2g})."),
        ))
    return out


# ----------------------------------------------------------------------------- run all
def run_detectors(d: pd.DataFrame) -> pd.DataFrame:
    """Run every detector on scored deals and return the ranked flags table."""
    flags: list[dict] = []
    over = detect_overcharging(d)
    flags += over
    flags += detect_segment_price_gap(d, exclude_advisors={f["entity_id"] for f in over})
    flags += detect_age_rate_gap(d)
    flags += detect_unsuitable_gap(d)
    packing, store_wide = detect_payment_packing(d)
    flags += packing + store_wide
    flags += detect_skipped_menu(d)
    flags += detect_menu_not_recorded(d)
    flags += detect_pressure_selling(d)
    flags += detect_rate_drift(d)
    flags += detect_multivariate_anomaly(d)
    flags += detect_high_attach(d)
    flags += detect_store_drift(d)

    df = pd.DataFrame(flags, columns=FLAG_COLUMNS)
    if df.empty:
        return df
    df = df.sort_values("strength", ascending=False).reset_index(drop=True)
    df["severity_rank"] = np.arange(1, len(df) + 1)
    return df
