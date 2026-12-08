# 03 — Detection Engine

> **Current default:** the `wideangle/` package scores the v6 synthetic benchmark. The original
> notebook and v4/v5 scorecards below are historical references; they are not v6 results.

The engine lives in the same Colab notebook in **two copies**:

- **Cell 7:** `score_and_evaluate(deals_df, answer_key_df)`, a single function that also creates the v4 CSV
- **Cells 8–17:** the same logic split into readable steps ("Cell 1" to "Cell 5" in the markdown
  headers), loaded from the CSV

Cell 18 re-runs the cells 8–17 logic on a **fresh holdout dataset** (seed 999), with the
thresholds frozen.

Stack: pandas, numpy, scipy.stats, scikit-learn (LogisticRegression, Ridge, IsolationForest,
StandardScaler, OneHotEncoder).

## Current v6 benchmark workflow

The v6 evaluation set preserves every v5 row and adds three synthetic population stress profiles.
The fit set is a separate clean reference sample from the two development profiles; the held-out
`heterogeneous_holdout` profile is excluded. No real or anonymized data is present, and the profile
mixes are not empirical estimates.

The reference-trained attach and price models are fit separately per product; rate markup and the
Isolation Forest are fit on the full reference sample. These models then score only the evaluation
deals. The planted label, profile metadata, scenario truth and answer key are evaluation-only and
never enter feature/model fitting or detection.

`fairdesk_scenario_truth_v6.csv` is multi-label: every planted scenario affecting a deal has its own
row, including overlapping scenarios. `fairdesk_profile_manifest_v6.csv` identifies each deal's
profile and split. The evaluator reports:

- **Exact flag precision:** matching risk category and target entity, including segment/product
  for scoped flags, divided by all flags.
- **Flag relevance precision:** exact flags plus cross-category flags on entities with any
  positively planted issue, divided by all flags.
- **Scenario recall:** positive answer-key scenarios detected exactly, divided by positive
  scenarios.
- The same flag precision, relevance, false-positive counts and scenario recall by profile.

Run `python -m wideangle.run` for the default v6 scorecard, or use `--seeds 42 999 7` for fresh
synthetic v6 runs with frozen thresholds. To reproduce the legacy scorecard, explicitly pass both
the v5 deals and answer-key paths. Real/anonymized data remains deferred.

Seed 42 on the checked-in assets produced **17/52 exact flags** (32.7% exact precision), **22/52
relevant flags** (42.3% relevance precision), and **17/26 positive scenarios detected exactly**
(65.4% recall). Per-profile results:

| Evaluation profile | Exact scenarios caught | Exact precision | Relevance precision | False-positive flags |
|---|---:|---:|---:|---:|
| `legacy_v5` | 10/11 | 45.5% | 59.1% | 9 |
| `used_credit_mix` | 3/5 | 60% | 60% | 2 |
| `new_prime_mix` | 2/5 | 13.3% | 20% | 12 |
| `heterogeneous_holdout` | 2/5 | 20% | 30% | 7 |

This single synthetic run is diagnostic, not a real-world performance estimate. In particular,
the holdout result shows that the current frozen detectors do not generalize consistently to the
synthetic stress profiles; thresholds were not adjusted against the holdout. The event-truth
classifier ties flags to the scenario's target entity type, so an advisor-level issue does not by
itself make a store-level flag relevant.

## Original notebook engine (historical)

## Step 1 — Load and remove the leakage column

`planted_scenario` is dropped right away and is never used for features or detection.

## Step 2 — Derived signals (one value per deal)

| Signal | Definition |
|---|---|
| `rate_markup` | `contract_rate - buy_rate` |
| `is_budget_hugging` | final payment within $5 of the stated budget |
| `is_late_addition` | attached product added **after** `payment_agreed_at_sec` |
| `is_unsuitable_gap` | GAP attached and LTV < 0.80 |
| `is_skipped_or_partial_menu` | menu timestamp missing, or fewer than 6 options shown |
| `present_to_sign_sec` / `is_rushed_close` | signed less than 150 s after the product was presented |
| `is_age_62_plus` | `customer_age >= 62` |

## Step 3 — Baseline ("expected") models (original notebook, fitted on the whole dataset)

1. **Attach model:** a logistic regression for each product. Inputs: LTV, vehicle age, mileage,
   value, term, coverage, buy rate, credit tier. Output: `p_attach_hat`, used for observed/expected
   (O/E) attach ratios.
2. **Price model:** a Ridge regression for each product. Inputs: cost, coverage, vehicle features,
   LTV, term, credit tier. Output: `price_residual = actual - predicted`.
3. **Rate-markup model:** one Ridge regression. Inputs: LTV, term, buy rate, vehicle age and value,
   credit tier, product. It **deliberately leaves out advisor, segment and age**, so any gap tied
   to those shows up in `rate_residual`.
4. **Isolation Forest:** 200 trees, contamination 0.05, on 12 standardised features (raw fields
   plus both residuals). Output: `is_iso_anomaly` for each deal.

## Step 4 — Scenario detectors

| ID | Detector | Threshold (frozen) |
|---|---|---|
| S07 | Mean advisor price residual minus the store mean | > $120 |
| S01 | Advisor × segment × product cells: excess over the advisor's own product mean, **shrunk** by n/(n+20), z-test, **Benjamini–Hochberg** FDR at 0.05. Advisors already flagged by S07 are skipped | shrunk excess > $45 |
| S02 | For each advisor, Welch t-test of rate residual, 62+ vs under 62 (needs ≥ 3 and ≥ 10 deals), one-sided, BH-corrected | diff > 0.5 pts |
| S03 | For each advisor, share of attached GAP deals with LTV < 0.80 | ≥ 5 deals and > 35% |
| S04 | Store budget-hugging rate vs the median store, plus late-addition rate | hug > median + 0.15 **and** late > 10% |
| S08 | Inside a flagged S04 store: count advisors whose hug rate is above median + 0.12 | ≥ 70% of advisors (at least 3) |
| S05 | For each advisor: skip/partial-menu rate vs the median, plus attach O/E | skip > median + 0.20 **and** O/E > 1.05 |
| S06 | For each advisor (attached deals only): rushed-close rate and 90-day cancel rate | both > 15% |
| S09 | **CUSUM** on monthly mean rate residual. Baseline = months 1–3, drift allowance 0.30, limit 0.80. Reports the onset month | CUSUM > 0.80 |
| S10 | For each advisor, the share of deals the Isolation Forest marks as anomalies | > 25% |
| S11 | Attach O/E for **adv_22 only** | flags if O/E > 1.35 (it should not) |

## Step 5 — Evaluation (original notebook)

Scoring is per **scenario**: a scenario counts as "predicted" if its detector produced *any* flag.
The script compares this with `should_flag` and reports TP/TN/FP/FN, precision, recall, F1 and
accuracy. Onset is compared only for S09.

## Results so far

| Run | Data | Result | Miss |
|---|---|---|---|
| Cell 7 `score_and_evaluate` | v4, seed 42, 14,000 deals | TP 9, TN 1, FP 0, FN 1 → P 1.00 / R 0.90 / F1 0.947 | **S10** (unknown pattern) missed; S09 onset detected at month 5 (expected 4) |
| Cells 9–17 | Same CSV | TP 9, TN 1, FP 0, FN 1 → P 1.00 / R 0.90 / F1 0.947 | **S01** (price discrimination) missed; S09 onset **exact** (month 4) |
| Cell 18 holdout | Fresh data, seed 999, 14,000 deals, frozen thresholds | All 10 TP, decoy TN | S07 also flagged **adv_36** (+$145.8) besides adv_19 |

Holdout flags as printed:
`adv_07|G|VSC (+$125.7)`, `adv_31 (+1.36 pts)`, `adv_12 (100%)`,
`store_3 (hug 47.6%, late 27.0%)`, `adv_04 (skip 64.9%, O/E 1.20)`,
`adv_15 (rush 36.8%, cancel 29.7%)`, `adv_19 (+$239.3), adv_36 (+$145.8)`,
`store_3 (10/10 advisors)`, `adv_09 (m>=4)`, `adv_36 (26.6%)`.

Why the two runs on the same data differ: cell 7 and cells 9–17 are separate copies of the code
and have drifted slightly apart. The miss moves between S01 (only 6 planted deals) and S10 (the
Isolation Forest rate sits close to the 25% threshold). Both scenarios are borderline.

## How this maps to the deck's promises

| Deck claim | In the engine? |
|---|---|
| Expected vs actual, peer-adjusted by credit tier and deal type | Yes: attach, price and rate models include credit tier and product |
| Minimum sample size | Partly: S02 (≥ 3 / ≥ 10), S03 (≥ 5), shrinkage in S01 |
| Multiple-comparison correction | Yes: Benjamini–Hochberg in S01 and S02 only |
| Drift watch over time | Yes: CUSUM for rate markup only (S09) |
| Decoy / mix adjustment | Yes: O/E for adv_22 |
| Ranked flags, case view, LLM summary, next step | **Not built** |
| Deal Guard override / gate events | **Not in the data** |
| Attach flat across credit tiers (the deck's example) | **No planted scenario or detector for it** |

---

## Phase 1 results (`wideangle/` package)

### Layout

| Module | Role |
|---|---|
| `wideangle/generate.py` | v4 generator, copied from notebook cell 7. Seed 42 reproduces the shipped CSV exactly (checked by a test) |
| `wideangle/features.py` | Per-deal signals (notebook cell 11) |
| `wideangle/models.py` | Attach, price and rate baselines plus the Isolation Forest (cell 13). No model sees advisor, store, segment or age |
| `wideangle/detectors.py` | 10 detectors, all writing to **one flags table** (schema in the module docstring) |
| `wideangle/engine.py` | `run_engine(raw_deals) -> (scored_deals, flags)`. Drops the label column first |
| `wideangle/evaluate.py` | Evaluation per advisor/store against the answer key |
| `wideangle/run.py` | Command line: `python -m wideangle.run [--input CSV] [--seeds ...]` |
| `wideangle/config.py` | All thresholds in one place |
| `tests/test_engine.py` | 6 tests: data reproduction, BH correctness, schema and ranking, label never used, scorecard |

Outputs go to `outputs/`: `flags.csv`, `scored_deals.csv`, `scorecard.csv`, `flags_evaluated.csv`,
plus `ms_tune/` and `ms_confirm/` from the multi-seed runs.

### Changes from the notebook

1. **One engine copy.** Ported from cells 9–17, the version that finds the exact onset month for S09.
2. **Flags table.** Each flag carries entity, metric, value, peer baseline, effect size, threshold,
   `strength` (effect ÷ threshold, used for ranking), n, p- and q-values, onset month, up to 10
   evidence deal IDs, and a one-sentence `summary` built only from those numbers. Phases 2 and 4
   (the API and the chatbot) read this table.
3. **Stricter evaluation.** A scenario counts only if the *right advisor or store* is flagged.
   Every flag is classed as `expected`, `cross_category` (an entity with a different planted
   problem) or `false_positive` (an innocent entity).
4. **General decoy test.** The high-attach (mix-adjusted O/E) detector runs on all 40 advisors.
   S11 passes only if adv_22 is not among those flagged. Nothing in the code names an advisor.
5. **More guardrails.** BH-tested p-values added to overcharging, payment packing, high attach and
   unsuitable GAP (a binomial test against other advisors). Minimum sample sizes added to skipped
   menu, pressure selling and the anomaly-rate check.
6. **S01 method fixed.** The segment price test now compares a segment with *the same advisor's
   other customers for the same product* (a leave-segment-out Welch t-test, BH across cells, at
   least 5 deals per cell). Before, the segment was part of its own baseline, the effect was shrunk
   *before* testing, and the spread was inflated by the segment itself: small groups were
   penalised three times. Shrinkage now only feeds the $45 effect threshold.

### Results

Shipped v4 data (seed 42): **9/10 caught, decoy not flagged, 0 false-positive flags**, 2
cross-category flags (adv_36 overcharging, which comes from its formula pricing; adv_30 high
attach, which comes from store_3 packing). S09 onset is exact (month 4).

Multi-seed, all fresh data with frozen thresholds. The S01 fix was made after looking at the first
5 seeds, so seeds 11, 31 and 2026 were held back as an untouched check:

| Scenario | 5 seeds used during the fix | 3 untouched seeds | Total |
|---|---|---|---|
| S01 price discrimination | 4/5 | 3/3 | **7/8** |
| S02–S09 | 5/5 each | 3/3 each | **8/8 each** |
| S10 unknown pattern | 5/5 | 1/3 | **6/8** |
| S11 decoy (not flagged) | 5/5 | 3/3 | **8/8** |
| False-positive flags (innocent entity) | 0 | 0 | **0** |

Before the S01 fix and the GAP test, the same 5 seeds gave S01 1/5 and one false positive
(adv_34, unsuitable GAP at 36% against a 35% cut-off).

### Known limits

- **S01 with very few deals.** Seed 42 has only 6 planted deals (a $243 gap). After BH across about
  1,500 cells, 6 deals isn't enough evidence. This is a real detection limit, and worth saying
  openly in the pitch.
- **S10 is fragile.** adv_36 is always the most anomalous advisor (22–32% of deals, against ≤ 14%
  for the next), but the fixed 25% cut-off misses it on some seeds. A peer-relative cut-off doesn't
  fix it either: the overcharger (adv_19), the drift advisor (adv_09) and, once, the decoy also look
  anomalous, because their prices and rates *are* unusual. Options for later: give the Isolation
  Forest only the features no rule detector covers (term/coverage/LTV structure), or report it as
  "the most anomalous advisor not explained by another flag". The threshold was kept frozen to avoid
  tuning on these seeds.
- **In-sample models.** Baselines are fitted on all deals, including the planted ones. For a pilot,
  fit them on a reference period or leave each advisor out.

## Update 6 Dec (evening): S10 fix and store-level drift (S13)

- **S10:** the advisor's share of unusual deals is judged against the overall share (at least 3×,
  binomial test, BH) instead of a fixed 25%. The old cut-off sat right on adv_36's 22–32%.
- **S13 (new, data v5):** store_1 prices every product ~$110 higher from month 5.
  `detect_store_drift` runs CUSUM on four store metrics and flags only when at least 60% of the
  store's advisors moved too (one advisor's change stays an advisor flag).
- **Flat attach across credit tiers:** tried and dropped; this synthetic world has almost no
  credit-tier gradient, so it is undetectable and it flagged the decoy.

Results over 11 fresh datasets (seeds 42 999 7 123 2024 11 31 2026, plus 101 202 303 never seen
while making these changes): S02–S10 and S13 **11/11**, S01 **10/11**, decoy never flagged,
**0** false-positive flags.
