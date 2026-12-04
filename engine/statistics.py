from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from statsmodels.stats.multitest import multipletests


def shrink_proportion(
    observed: int,
    total: int,
    prior_rate: float,
    prior_weight: int = 20,
) -> float:
    if total < 0 or observed < 0 or observed > total:
        raise ValueError("observed must be between zero and total")
    if not 0 <= prior_rate <= 1:
        raise ValueError("prior_rate must be between zero and one")
    if prior_weight < 0:
        raise ValueError("prior_weight must be nonnegative")
    if total + prior_weight == 0:
        return prior_rate
    return (observed + prior_weight * prior_rate) / (total + prior_weight)


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    if not p_values:
        return np.array([], dtype=float)
    if any(not 0 <= value <= 1 for value in p_values):
        raise ValueError("p-values must be between zero and one")
    return multipletests(p_values, method="fdr_bh")[1]
