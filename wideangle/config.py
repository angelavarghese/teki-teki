"""Frozen thresholds and paths.

Values come from the notebook's cells 9-17 engine (the version that found the exact onset month
for S09) and were held fixed for the seed-999 holdout. Change them only on purpose, and re-run the
multi-seed evaluation afterwards (`python -m wideangle.run --seeds ...`).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "tekiteki-assets-sat"
V4_DEALS_CSV = DATA_DIR / "fairdesk_synthetic_deals_v4.csv"      # original 11 scenarios
V4_ANSWER_KEY_CSV = DATA_DIR / "fairdesk_answer_key_v4.csv"
V5_DEALS_CSV = DATA_DIR / "fairdesk_synthetic_deals_v5.csv"       # v4 + S13 (store drift)
V5_ANSWER_KEY_CSV = DATA_DIR / "fairdesk_answer_key_v5.csv"
V6_DEALS_CSV = DATA_DIR / "fairdesk_synthetic_deals_v6.csv"
V6_ANSWER_KEY_CSV = DATA_DIR / "fairdesk_answer_key_v6.csv"
V6_REFERENCE_DEALS_CSV = DATA_DIR / "fairdesk_reference_deals_v6.csv"
V6_PROFILE_MANIFEST_CSV = DATA_DIR / "fairdesk_profile_manifest_v6.csv"
V6_SCENARIO_TRUTH_CSV = DATA_DIR / "fairdesk_scenario_truth_v6.csv"
DEFAULT_DEALS_CSV = V6_DEALS_CSV
DEFAULT_ANSWER_KEY_CSV = V6_ANSWER_KEY_CSV
DEFAULT_OUT_DIR = ROOT / "outputs"

# Column that holds the planted label. Evaluation only; never used for detection.
LABEL_COL = "planted_scenario"

# --- Statistical guardrails ------------------------------------------------------------------
FDR_ALPHA = 0.05            # Benjamini-Hochberg false discovery rate
SHRINKAGE_N = 20.0          # pseudo-count pulling small cells towards their advisor's mean
MIN_ADVISOR_DEALS = 30      # advisor-level tests need at least this many deals
MIN_CELL_N = 5              # advisor x segment x product cells need at least this many deals
MAX_EVIDENCE_DEALS = 10     # example deal ids stored per flag

# --- Deal-level signal definitions -----------------------------------------------------------
BUDGET_HUG_DOLLARS = 5.0    # final payment within $5 of stated budget
RUSHED_CLOSE_SEC = 150.0    # signed < 150 s after product presented
GAP_MIN_USEFUL_LTV = 0.80   # GAP sold below this LTV is treated as unsuitable
AGE_SENIOR = 62

# --- Detector thresholds -----------------------------------------------------------------------
OVERCHARGE_EXCESS = 120.0       # $ mean price residual above store mean        (overcharging)
CELL_EXCESS = 45.0              # $ shrunk excess for advisor x segment x product (price discr.)
AGE_GAP_PTS = 0.50              # rate-markup points, 62+ minus under-62          (rate gap)
AGE_MIN_SENIOR, AGE_MIN_OTHER = 3, 10
GAP_MIN_COUNT = 5               # unsuitable GAP deals                            (useless product)
GAP_RATE = 0.35                 # share of attached GAP deals with low LTV
PACK_HUG_MARGIN = 0.15          # store hug rate above median store               (payment packing)
PACK_LATE_RATE = 0.10           # store late-addition rate
STORE_WIDE_ADV_MARGIN = 0.12    # advisor hug rate above median store             (store-wide)
STORE_WIDE_SHARE = 0.70         # share of a store's advisors that must be elevated
STORE_WIDE_MIN_ADV = 3
MENU_SKIP_MARGIN = 0.20         # advisor skip rate above median advisor          (skipped menu)
MENU_OE = 1.05                  # with attach observed/expected above this
PRESSURE_RUSH = 0.15            # rushed-close rate on attached deals              (pressure)
PRESSURE_CANCEL = 0.15          # 90-day cancellation rate on attached deals
PRESSURE_MIN_ATTACHED = 20
MANUAL_MENU_SHARE = 0.80        # advisor with no digital menu record on >= 80% of deals = manual-style seller
MIN_TIMING_COVERAGE = 0.50      # timing rules need timing data on at least half of sold deals
NO_MENU_SYSTEM_SHARE = 0.50     # store whose median advisor has no digital menu on >= 50% of deals: no menu data
CUSUM_BASELINE_MONTHS = 3       # months used as each advisor's own baseline       (drift)
CUSUM_DRIFT = 0.30              # slack in rate-markup points before CUSUM accumulates
CUSUM_LIMIT = 0.80
ISO_CONTAMINATION = 0.05        # Isolation Forest expected anomaly share          (unknown)
ISO_ADVISOR_MULT = 3.0          # advisor's anomalous share vs the overall share (was a fixed 25%)
ATTACH_OE = 1.35                # mix-adjusted attach observed/expected            (high attach)
STORE_DRIFT_SPREAD = 0.60       # share of a store's advisors that moved with it  (store drift)
