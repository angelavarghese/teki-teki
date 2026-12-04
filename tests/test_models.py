import numpy as np
import pytest

from engine.data import generate_synthetic_data
from engine.models import fit_outcome_models


@pytest.mark.parametrize("target", ["attachment", "price_markup", "rate_markup"])
def test_glm_and_lightgbm_fit_only_permitted_features(target):
    deals = generate_synthetic_data(seed=13, n_deals=1_200).deals

    result = fit_outcome_models(deals, target=target, seed=5)

    assert len(result.observed) == len(result.glm_predictions)
    assert len(result.observed) == len(result.lightgbm_predictions)
    assert np.isfinite(result.glm_predictions).all()
    assert np.isfinite(result.lightgbm_predictions).all()
    assert not {
        "advisor_id",
        "segment",
        "customer_age",
        "is_age_62_plus",
        "planted_scenario",
        "deal_id",
    }.intersection(result.feature_names)
    if target == "rate_markup":
        assert len(result.observed) == len(deals)


def test_product_attachment_model_is_per_product_without_product_choice_leakage():
    deals = generate_synthetic_data(seed=28, n_deals=1_200).deals

    result = fit_outcome_models(deals, target="attachment", product="GAP", seed=3)

    rows = deals.loc[list(result.row_indices)]
    assert rows["primary_product"].eq("GAP").all()
    expected = rows["product_attached"].astype(int)
    assert len(result.observed) == int(deals["primary_product"].eq("GAP").sum())
    assert np.array_equal(result.observed, expected.to_numpy())
    assert "primary_product" not in result.feature_names
    assert "product_cost" not in result.feature_names
