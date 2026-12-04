import pytest

from engine.statistics import shrink_proportion


def test_shrink_proportion_blends_small_cells_with_store_prior():
    assert shrink_proportion(3, 3, prior_rate=0.3, prior_weight=20) == pytest.approx(
        9 / 23
    )


def test_shrink_proportion_rejects_impossible_counts():
    with pytest.raises(ValueError, match="observed must be between zero and total"):
        shrink_proportion(4, 3, prior_rate=0.3, prior_weight=20)
