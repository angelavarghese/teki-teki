"""Regression tests for the Wide Angle engine. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from wideangle import config as C
from wideangle.detectors import FLAG_COLUMNS, benjamini_hochberg
from wideangle.engine import run_engine
from wideangle.evaluate import evaluate, parse_scope
from wideangle.generate import generate_deals, generate_deals_v5


@pytest.fixture(scope="module")
def shipped():
    raw = pd.read_csv(C.DEFAULT_DEALS_CSV)
    key = pd.read_csv(C.DEFAULT_ANSWER_KEY_CSV)
    scored, flags = run_engine(raw)
    return raw, key, scored, flags


def _roundtrip(df):
    return pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False)))


def test_generator_reproduces_shipped_csvs():
    v4, _ = generate_deals(seed=42)
    pd.testing.assert_frame_equal(pd.read_csv(C.V4_DEALS_CSV), _roundtrip(v4),
                                  check_exact=False, rtol=1e-9)
    v5, key5 = generate_deals_v5(seed=42)
    pd.testing.assert_frame_equal(pd.read_csv(C.DEFAULT_DEALS_CSV), _roundtrip(v5),
                                  check_exact=False, rtol=1e-9)
    assert list(key5["scenario_id"])[-1] == "S13"


def test_v5_layer_leaves_v4_rows_alone():
    v4, _ = generate_deals(seed=42)
    v5, _ = generate_deals_v5(seed=42)
    touched = (v5["store_id"] == "store_1") & (v5["month"] >= 5)
    cols = [c for c in v4.columns if c not in ("product_price", "final_payment", C.LABEL_COL)]
    pd.testing.assert_frame_equal(v4[cols], v5[cols])
    pd.testing.assert_frame_equal(v4.loc[~touched], v5.loc[~touched])


def test_benjamini_hochberg_matches_textbook_example():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = benjamini_hochberg(p)
    # sorted p: .005 .01 .03 .04 (m=4) -> q: .02 .02 .04 .04
    np.testing.assert_allclose(q[:4], [0.02, 0.04, 0.04, 0.02])
    assert np.isnan(q[4])


def test_flags_table_schema_and_ranking(shipped):
    _, _, _, flags = shipped
    assert list(flags.columns) == FLAG_COLUMNS
    assert flags["flag_id"].is_unique
    assert list(flags["severity_rank"]) == list(range(1, len(flags) + 1))
    assert flags["strength"].is_monotonic_decreasing
    assert (flags["n"] > 0).all()
    assert flags["summary"].str.len().gt(20).all()


def test_label_column_is_never_used(shipped):
    raw, _, _, flags = shipped
    shuffled = raw.copy()
    shuffled[C.LABEL_COL] = np.random.default_rng(0).permutation(shuffled[C.LABEL_COL].values)
    _, flags2 = run_engine(shuffled)
    pd.testing.assert_frame_equal(flags, flags2)


def test_shipped_data_scorecard(shipped):
    raw, key, _, flags = shipped
    card, flags_eval, summary = evaluate(flags, key, raw)
    outcome = card.set_index("scenario_id")["outcome"]
    # all but S01 (only 6 planted deals in this seed) are caught
    for sid in ["S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S13"]:
        assert outcome[sid] == "TP", sid
    assert outcome["S11"] == "TN"            # decoy not flagged
    assert summary["flags_false_positive"] == 0
    assert card.set_index("scenario_id").at["S09", "onset_status"] == "exact"
    assert card.set_index("scenario_id").at["S13", "onset_status"] == "exact"


def test_parse_scope():
    s = "advisor_id == 'adv_07' & segment == 'G' & primary_product == 'VSC'"
    assert parse_scope(s) == {"entity_id": "adv_07", "segment": "G", "product": "VSC"}
    assert parse_scope("store_id == 'store_3' (advisors adv_21..adv_30)") == {"entity_id": "store_3"}
