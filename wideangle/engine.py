"""One call from raw deals to (scored deals, flags table)."""
import pandas as pd

from . import config as C
from .detectors import run_detectors
from .features import add_features
from .models import fit_baselines


def run_engine(raw_deals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score raw deals and run all detectors.

    The planted label column, if present, is dropped before anything else and is never seen by
    the models or detectors.
    """
    deals = raw_deals.drop(columns=[C.LABEL_COL], errors="ignore")
    scored = fit_baselines(add_features(deals))
    flags = run_detectors(scored)
    return scored, flags
