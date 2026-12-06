"""Deal-level signals derived from raw columns (notebook cell 11)."""
import pandas as pd

from . import config as C


def add_features(deals: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `deals` with derived per-deal signals added."""
    d = deals.copy()
    d["rate_markup"] = d["contract_rate"] - d["buy_rate"]
    d["budget_gap_abs"] = (d["final_payment"] - d["stated_budget"]).abs()
    d["is_budget_hugging"] = d["budget_gap_abs"] <= C.BUDGET_HUG_DOLLARS
    d["is_late_addition"] = (
        d["product_attached"]
        & d["product_added_at_sec"].notna()
        & (d["product_added_at_sec"] > d["payment_agreed_at_sec"])
    )
    d["is_unsuitable_gap"] = (
        (d["primary_product"] == "GAP") & d["product_attached"] & (d["ltv"] < C.GAP_MIN_USEFUL_LTV)
    )
    d["is_skipped_or_partial_menu"] = d["menu_shown_at_sec"].isna() | (
        d["options_presented_count"] < d["total_available_options"]
    )
    d["present_to_sign_sec"] = d["customer_signed_at_sec"] - d["product_presented_at_sec"]
    d["is_rushed_close"] = d["present_to_sign_sec"] < C.RUSHED_CLOSE_SEC
    d["is_age_62_plus"] = d["customer_age"] >= C.AGE_SENIOR
    return d
