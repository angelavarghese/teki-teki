"""Wide Angle: pattern-level F&I compliance and fairness screening engine.

Typical use:

    import pandas as pd
    from wideangle import run_engine
    scored, flags = run_engine(pd.read_csv("tekiteki-assets-sat/fairdesk_synthetic_deals_v4.csv"))
"""
from .engine import run_engine

__all__ = ["run_engine"]
