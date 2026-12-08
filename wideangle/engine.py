"""One call from raw deals to (scored deals, flags table)."""
import pandas as pd

from . import config as C
from .detectors import run_detectors
from .features import add_features
from .models import fit_baselines

BENCHMARK_METADATA_COLUMNS = [C.LABEL_COL, "profile_id", "scenario_id", "split"]


def run_engine(
    raw_deals: pd.DataFrame,
    reference_deals: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score raw deals and run all detectors.

    The planted label column, if present, is dropped before anything else and is never seen by
    the models or detectors. If `reference_deals` is provided, the expected-value models and
    anomaly detector fit on that separate reference set and score `raw_deals`.
    """
    deals = raw_deals.drop(columns=BENCHMARK_METADATA_COLUMNS, errors="ignore")
    reference = None
    if reference_deals is not None:
        reference = reference_deals.drop(columns=BENCHMARK_METADATA_COLUMNS, errors="ignore")
        reference = add_features(reference)
    scored = fit_baselines(add_features(deals), reference_deals=reference)
    flags = run_detectors(scored)
    return scored, flags
