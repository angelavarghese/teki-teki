"""Entity-level evaluation against the answer key.

Stricter than the notebook, which counted a scenario as caught if its detector flagged *anything*:

* A scenario is a true positive only if a flag of the matching category names the right advisor
  or store (for S01 the segment and product must match too).
* Every flag is classified:
    expected        - matches a should_flag scenario
    cross_category  - names an entity that does have a planted problem, but a different one
                      (often legitimate: e.g. formula pricing also raises an advisor's prices)
    false_positive  - names an entity with no planted problem (the decoy adv_22 counts as clean)
* The decoy (S11) is tested by running the high-attach detector on all advisors and checking that
  adv_22 is not among those flagged, rather than by checking only adv_22.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

# answer-key risk_category -> flags-table risk_category
CATEGORY_MAP = {"decoy_legitimate_mix": "high_attach_vs_expected"}


def parse_scope(scope: str) -> dict:
    """Pull entity, segment and product out of an answer-key target_scope string."""
    out = {}
    if m := re.search(r"advisor_id == '([^']+)'", scope):
        out["entity_id"] = m.group(1)
    elif m := re.search(r"store_id == '([^']+)'", scope):
        out["entity_id"] = m.group(1)
    if m := re.search(r"segment == '([^']+)'", scope):
        out["segment"] = m.group(1)
    if m := re.search(r"primary_product == '([^']+)'", scope):
        out["product"] = m.group(1)
    return out


def planted_entities(raw_deals: pd.DataFrame) -> set[str]:
    """Advisors and stores that carry a real planted problem (decoy and clean excluded)."""
    lab = raw_deals[C.LABEL_COL].astype(str)
    bad = raw_deals[(lab != "clean") & ~lab.str.startswith("decoy")]
    ents = set(bad["advisor_id"])
    ents |= set(bad.loc[lab.loc[bad.index].str.startswith(("store_wide", "store_drift")), "store_id"])
    return ents


def evaluate(flags: pd.DataFrame, answer_key: pd.DataFrame,
             raw_deals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (scorecard per scenario, flags with an `eval_class` column, summary dict)."""
    flags = flags.copy()
    flags["eval_class"] = ""
    expected_pairs = set()
    rows = []

    for _, s in answer_key.iterrows():
        target = parse_scope(str(s["target_scope"]))
        cat = CATEGORY_MAP.get(s["risk_category"], s["risk_category"])
        should = str(s["should_flag"]).strip().lower() == "true"
        m = flags[(flags["risk_category"] == cat) & (flags["entity_id"] == target.get("entity_id"))]
        if "segment" in target:
            m = m[(m["segment"] == target["segment"]) & (m["product"] == target.get("product"))]
        hit = not m.empty
        if should:
            outcome = "TP" if hit else "FN"
            expected_pairs.add((cat, target.get("entity_id")))
        else:
            outcome = "FP" if hit else "TN"

        exp_onset = pd.to_numeric(s.get("onset_month"), errors="coerce")
        det_onset = m["onset_month"].min() if hit else np.nan
        if pd.isna(exp_onset) or exp_onset <= 1:
            onset_status = "n/a"  # only change-over-time scenarios carry a meaningful onset
        elif pd.isna(det_onset):
            onset_status = "missed"
        else:
            delta = int(det_onset - exp_onset)
            onset_status = "exact" if delta == 0 else f"off_by_{delta:+d}"

        rows.append({
            "scenario_id": s["scenario_id"], "risk_category": s["risk_category"],
            "expected_entity": target.get("entity_id"), "should_flag": should,
            "detected": hit, "outcome": outcome, "onset_status": onset_status,
            "flag_strength": float(m["strength"].max()) if hit else np.nan,
            "detail": "; ".join(m["summary"].head(2)) if hit else "",
        })

    planted = planted_entities(raw_deals)
    for i, f in flags.iterrows():
        if (f["risk_category"], f["entity_id"]) in expected_pairs:
            flags.at[i, "eval_class"] = "expected"
        elif f["entity_id"] in planted:
            flags.at[i, "eval_class"] = "cross_category"
        else:
            flags.at[i, "eval_class"] = "false_positive"

    card = pd.DataFrame(rows)
    tp, fn = (card["outcome"] == "TP").sum(), (card["outcome"] == "FN").sum()
    tn, fp = (card["outcome"] == "TN").sum(), (card["outcome"] == "FP").sum()
    n_flags = len(flags)
    summary = {
        "scenarios_caught": f"{tp}/{tp + fn}",
        "decoy_ok": bool(fp == 0 and tn > 0),
        "recall": round(float(tp / max(tp + fn, 1)), 3),
        "flags_total": int(n_flags),
        "flags_expected": int((flags["eval_class"] == "expected").sum()),
        "flags_cross_category": int((flags["eval_class"] == "cross_category").sum()),
        "flags_false_positive": int((flags["eval_class"] == "false_positive").sum()),
        # share of flags that point at an entity with a real planted problem
        "flag_precision": round(
            float((flags["eval_class"] != "false_positive").sum() / n_flags), 3) if n_flags else None,
    }
    return card, flags, summary
