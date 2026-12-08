"""Wide Angle: pattern-level F&I compliance and fairness screening engine.

Typical use:

    import pandas as pd
    from wideangle import run_engine
    from wideangle.config import V6_DEALS_CSV, V6_REFERENCE_DEALS_CSV
    scored, flags = run_engine(
        pd.read_csv(V6_DEALS_CSV),
        reference_deals=pd.read_csv(V6_REFERENCE_DEALS_CSV),
    )
"""
from .engine import run_engine

__all__ = ["run_engine"]
