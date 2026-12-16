"""Regression tests for the Wide Angle engine. Run: python -m pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest

import wideangle.generate as generate_module
import wideangle.evaluate as evaluate_module
from wideangle import config as C
from wideangle.detectors import FLAG_COLUMNS, benjamini_hochberg
from wideangle.engine import run_engine
from wideangle.evaluate import evaluate, parse_scope
from wideangle.features import add_features
from wideangle.generate import generate_deals, generate_deals_v5
from wideangle.models import fit_baselines


@pytest.fixture(scope="module")
def shipped():
    raw = pd.read_csv(C.DEFAULT_DEALS_CSV)
    key = pd.read_csv(C.DEFAULT_ANSWER_KEY_CSV)
    reference = pd.read_csv(C.V6_REFERENCE_DEALS_CSV)
    scored, flags = run_engine(raw, reference_deals=reference)
    return raw, key, scored, flags


@pytest.fixture(scope="module")
def shipped_v5():
    raw = pd.read_csv(C.V5_DEALS_CSV)
    key = pd.read_csv(C.V5_ANSWER_KEY_CSV)
    scored, flags = run_engine(raw)
    return raw, key, scored, flags


def _roundtrip(df):
    return pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False)))


@pytest.fixture(scope="module")
def benchmark_v6():
    assert hasattr(generate_module, "generate_deals_v6")
    return generate_module.generate_deals_v6(seed=42)


def test_v6_preserves_v5_rows_and_reproduces_assets(benchmark_v6):
    assert hasattr(generate_module, "generate_deals_v6")
    v5, _ = generate_deals_v5(seed=42)
    legacy = benchmark_v6.evaluation_deals.iloc[:len(v5)].reset_index(drop=True)
    pd.testing.assert_frame_equal(legacy, v5)
    artifacts = [
        ("fairdesk_synthetic_deals_v6.csv", benchmark_v6.evaluation_deals),
        ("fairdesk_answer_key_v6.csv", benchmark_v6.answer_key),
        ("fairdesk_reference_deals_v6.csv", benchmark_v6.reference_deals),
        ("fairdesk_profile_manifest_v6.csv", benchmark_v6.profile_manifest),
        ("fairdesk_scenario_truth_v6.csv", benchmark_v6.scenario_truth),
    ]
    for filename, generated in artifacts:
        stored = pd.read_csv(C.DATA_DIR / filename)
        pd.testing.assert_frame_equal(stored, _roundtrip(generated), check_exact=False)


def test_v6_profiles_have_distinct_distributions_and_unique_ids(benchmark_v6):
    manifest = benchmark_v6.profile_manifest
    evaluation_manifest = manifest[manifest["split"] == "evaluation"]

    assert evaluation_manifest["profile_id"].nunique() >= 4
    assert benchmark_v6.evaluation_deals["deal_id"].is_unique
    assert benchmark_v6.reference_deals["deal_id"].is_unique
    assert set(benchmark_v6.evaluation_deals["deal_id"]).isdisjoint(
        benchmark_v6.reference_deals["deal_id"]
    )
    assert not benchmark_v6.profile_manifest.loc[
        benchmark_v6.profile_manifest["profile_id"] == "heterogeneous_holdout", "split"
    ].eq("reference").any()
    if C.LABEL_COL in benchmark_v6.reference_deals:
        assert set(benchmark_v6.reference_deals[C.LABEL_COL]) == {"clean"}
    assert {"deal_id", "scenario_id"} <= set(benchmark_v6.scenario_truth.columns)
    assert benchmark_v6.scenario_truth.groupby("deal_id")["scenario_id"].nunique().max() > 1

    profiles = benchmark_v6.evaluation_deals.merge(
        evaluation_manifest[["deal_id", "profile_id"]],
        on="deal_id",
        validate="one_to_one",
    )
    new_car_rate = profiles.groupby("profile_id")["vehicle_age_yrs"].apply(
        lambda age: float((age == 0).mean())
    )
    assert abs(new_car_rate["used_credit_mix"] - new_car_rate["new_prime_mix"]) >= 0.25


def test_v6_records_effect_strength_for_injected_scenarios(benchmark_v6):
    injected = benchmark_v6.answer_key[
        benchmark_v6.answer_key["scenario_id"].astype(str).str.startswith("V6_")
    ]
    strength_categories = [
        "overcharging_everyone",
        "rate_markup_gap",
        "payment_packing",
        "store_wide_problem",
        "skipped_menu",
    ]
    strengths = injected[injected["risk_category"].isin(strength_categories)]

    assert strengths["effect_multiplier"].isin([0.75, 1.0, 1.25]).all()
    price_strengths = strengths.loc[
        strengths["risk_category"] == "overcharging_everyone", "effect_multiplier"
    ]
    assert price_strengths.nunique() > 1


def test_v6_strength_multipliers_scale_planted_effects(benchmark_v6):
    legacy = benchmark_v6.evaluation_deals.iloc[:14000]
    clean_source = legacy.loc[legacy[C.LABEL_COL] == "clean"].reset_index(drop=True)
    profile_seed = 42 + 2 * 104729
    cohort = generate_module._sample_profile_cohort(
        clean_source,
        "used_credit_mix",
        profile_seed,
        store_start=5,
        advisor_start=41,
        deal_start=20000,
    )
    cohort["menu_shown_at_sec"] = cohort["menu_shown_at_sec"].fillna(
        cohort["product_presented_at_sec"] - 30
    )
    cohort["options_presented_count"] = 6
    changed, answer_rows, truth_rows = generate_module._apply_v6_scenarios(
        cohort, "used_credit_mix", profile_seed + 1
    )
    answers = pd.DataFrame(answer_rows).set_index("scenario_id")
    truth = pd.DataFrame(truth_rows)
    before = cohort.set_index("deal_id")
    after = changed.set_index("deal_id")

    price_id = "V6_used_credit_mix_S07"
    price_multiplier = answers.at[price_id, "effect_multiplier"]
    price_ids = truth.loc[truth["scenario_id"] == price_id, "deal_id"]
    price_before = before.loc[price_ids]
    expected_price = np.clip(
        price_before["product_price"].to_numpy() + 300.0 * price_multiplier,
        price_before["product_cost"].to_numpy() + 45.0,
        4900.0,
    )
    np.testing.assert_allclose(
        after.loc[price_ids, "product_price"].to_numpy(),
        np.round(expected_price, 2),
    )

    rate_id = "V6_used_credit_mix_S02"
    rate_multiplier = answers.at[rate_id, "effect_multiplier"]
    rate_ids = truth.loc[truth["scenario_id"] == rate_id, "deal_id"]
    np.testing.assert_allclose(
        after.loc[rate_ids, "contract_rate"] - before.loc[rate_ids, "contract_rate"],
        1.35 * rate_multiplier,
    )

    packing_id = "V6_used_credit_mix_S04"
    packing_multiplier = answers.at[packing_id, "effect_multiplier"]
    packing_ids = truth.loc[truth["scenario_id"] == packing_id, "deal_id"]
    decoy_ids = set(
        truth.loc[
            truth["scenario_id"] == "V6_used_credit_mix_S11", "deal_id"
        ]
    )
    isolated_packing_ids = [deal_id for deal_id in packing_ids if deal_id not in decoy_ids]
    packing_rows = after.loc[isolated_packing_ids]
    interior = packing_rows[
        ~packing_rows["final_payment"].isin([190.0, 1850.0])
    ]
    budget_gaps = interior["stated_budget"] - interior["final_payment"]
    assert budget_gaps.min() >= 0.25 / packing_multiplier - 1e-8
    assert budget_gaps.max() <= 4.75 / packing_multiplier + 1e-8

    menu_id = "V6_used_credit_mix_S05"
    menu_multiplier = answers.at[menu_id, "effect_multiplier"]
    menu_ids = truth.loc[truth["scenario_id"] == menu_id, "deal_id"]
    menu_rows = after.loc[menu_ids]
    expected_skipped = min(
        len(menu_ids),
        max(1, int(round(len(menu_ids) * 0.75 * menu_multiplier))),
    )
    assert menu_rows["menu_shown_at_sec"].isna().sum() == expected_skipped
    partial_options = int(np.clip(round(6 - 3 * menu_multiplier), 1, 5))
    assert (menu_rows["options_presented_count"] == partial_options).sum() == (
        len(menu_ids) - expected_skipped
    )


def test_write_benchmark_v6_writes_all_artifacts(tmp_path):
    assert hasattr(generate_module, "write_benchmark_v6")
    benchmark = generate_module.write_benchmark_v6(tmp_path, seed=42)
    artifacts = [
        ("fairdesk_synthetic_deals_v6.csv", benchmark.evaluation_deals),
        ("fairdesk_answer_key_v6.csv", benchmark.answer_key),
        ("fairdesk_reference_deals_v6.csv", benchmark.reference_deals),
        ("fairdesk_profile_manifest_v6.csv", benchmark.profile_manifest),
        ("fairdesk_scenario_truth_v6.csv", benchmark.scenario_truth),
    ]
    for filename, expected in artifacts:
        actual = pd.read_csv(tmp_path / filename)
        pd.testing.assert_frame_equal(actual, _roundtrip(expected), check_exact=False)


def test_reference_fit_predictions_do_not_depend_on_evaluation_batch_size(benchmark_v6):
    evaluation = benchmark_v6.evaluation_deals.iloc[:1200]
    reference = benchmark_v6.reference_deals
    columns = [
        "p_attach_hat", "pred_price", "price_residual",
        "pred_rate_markup", "rate_residual", "is_iso_anomaly",
    ]

    scored = fit_baselines(add_features(evaluation), reference_deals=add_features(reference))
    expanded = fit_baselines(
        add_features(pd.concat([evaluation, evaluation.iloc[[0]]], ignore_index=True)),
        reference_deals=add_features(reference),
    )

    pd.testing.assert_frame_equal(
        scored[columns].reset_index(drop=True),
        expanded.iloc[:len(evaluation)][columns].reset_index(drop=True),
    )


def test_reference_fit_reports_missing_product(benchmark_v6):
    evaluation = benchmark_v6.evaluation_deals[
        benchmark_v6.evaluation_deals["primary_product"] == "VSC"
    ].head(20)
    reference = benchmark_v6.reference_deals[
        benchmark_v6.reference_deals["primary_product"] != "VSC"
    ]

    with pytest.raises(ValueError, match="No reference deals available for product 'VSC'"):
        fit_baselines(
            add_features(evaluation),
            reference_deals=add_features(reference),
        )


def test_v6_evaluation_separates_exact_matches_cross_category_and_false_positives():
    flags = pd.DataFrame([
        {"risk_category": "overcharging_everyone", "entity_id": "adv_01",
         "segment": None, "product": None, "onset_month": np.nan,
         "strength": 1.4, "summary": "expected"},
        {"risk_category": "rate_markup_gap", "entity_id": "adv_02",
         "segment": None, "product": None, "onset_month": np.nan,
         "strength": 1.2, "summary": "wrong category"},
        {"risk_category": "payment_packing", "entity_id": "adv_03",
         "segment": None, "product": None, "onset_month": np.nan,
         "strength": 1.1, "summary": "innocent entity"},
    ])
    answer_key = pd.DataFrame([
        {"scenario_id": "P1", "risk_category": "overcharging_everyone",
         "target_scope": "advisor_id == 'adv_01'", "onset_month": 1,
         "should_flag": True},
        {"scenario_id": "P2", "risk_category": "price_discrimination",
         "target_scope": "advisor_id == 'adv_02'", "onset_month": 1,
         "should_flag": True},
        {"scenario_id": "P3", "risk_category": "decoy_legitimate_mix",
         "target_scope": "advisor_id == 'adv_04'", "onset_month": None,
         "should_flag": False},
    ])
    deals = pd.DataFrame([
        {"deal_id": "d1", "advisor_id": "adv_01", "store_id": "store_01"},
        {"deal_id": "d2", "advisor_id": "adv_02", "store_id": "store_01"},
        {"deal_id": "d3", "advisor_id": "adv_03", "store_id": "store_02"},
        {"deal_id": "d4", "advisor_id": "adv_04", "store_id": "store_02"},
    ])
    truth = pd.DataFrame([
        {"deal_id": "d1", "scenario_id": "P1"},
        {"deal_id": "d2", "scenario_id": "P2"},
    ])
    manifest = pd.DataFrame([
        {"deal_id": "d1", "profile_id": "dev_a", "split": "evaluation"},
        {"deal_id": "d2", "profile_id": "dev_a", "split": "evaluation"},
        {"deal_id": "d3", "profile_id": "holdout", "split": "evaluation"},
        {"deal_id": "d4", "profile_id": "holdout", "split": "evaluation"},
    ])

    _, checked, summary, by_profile = evaluate_module.evaluate_v6(
        flags, answer_key, deals, truth, manifest
    )
    assert checked["eval_class"].tolist() == [
        "expected", "cross_category", "false_positive"
    ]
    assert summary["exact_flag_precision"] == pytest.approx(1 / 3)
    assert summary["flag_relevance_precision"] == pytest.approx(2 / 3)
    assert set(by_profile["profile_id"]) == {"dev_a", "holdout"}
    dev_a = by_profile.set_index("profile_id").loc["dev_a"]
    assert dev_a["scenarios_expected"] == 2
    assert dev_a["scenarios_caught"] == 1
    assert dev_a["scenario_recall"] == pytest.approx(0.5)


def test_v6_evaluation_handles_zero_flags_and_profiles_without_flags():
    answer_key = pd.DataFrame([
        {"scenario_id": "P1", "risk_category": "overcharging_everyone",
         "target_scope": "advisor_id == 'adv_01'", "onset_month": 1,
         "should_flag": True},
    ])
    deals = pd.DataFrame([
        {"deal_id": "d1", "advisor_id": "adv_01", "store_id": "store_01"},
        {"deal_id": "d2", "advisor_id": "adv_02", "store_id": "store_02"},
    ])
    truth = pd.DataFrame([{"deal_id": "d1", "scenario_id": "P1"}])
    manifest = pd.DataFrame([
        {"deal_id": "d1", "profile_id": "flagged_profile", "split": "evaluation"},
        {"deal_id": "d2", "profile_id": "quiet_profile", "split": "evaluation"},
    ])
    empty_flags = pd.DataFrame(columns=[
        "risk_category", "entity_id", "segment", "product", "onset_month",
        "strength", "summary",
    ])

    _, checked, summary, by_profile = evaluate_module.evaluate_v6(
        empty_flags, answer_key, deals, truth, manifest
    )
    assert checked.empty
    assert summary["exact_flag_precision"] is None
    assert summary["flag_relevance_precision"] is None
    quiet = by_profile.set_index("profile_id").loc["quiet_profile"]
    assert quiet["flags_total"] == 0
    assert quiet["exact_flag_precision"] is None


def test_v6_advisor_issue_does_not_make_store_flag_relevant():
    flags = pd.DataFrame([{
        "risk_category": "payment_packing",
        "entity_id": "store_01",
        "segment": None,
        "product": None,
        "onset_month": np.nan,
        "strength": 1.1,
        "summary": "store-level flag",
    }])
    answer_key = pd.DataFrame([{
        "scenario_id": "P1",
        "risk_category": "overcharging_everyone",
        "target_scope": "advisor_id == 'adv_01'",
        "onset_month": 1,
        "should_flag": True,
    }])
    deals = pd.DataFrame([
        {"deal_id": "d1", "advisor_id": "adv_01", "store_id": "store_01"},
        {"deal_id": "d2", "advisor_id": "adv_02", "store_id": "store_01"},
    ])
    truth = pd.DataFrame([{"deal_id": "d1", "scenario_id": "P1"}])
    manifest = pd.DataFrame([
        {"deal_id": "d1", "profile_id": "dev_a", "split": "evaluation"},
        {"deal_id": "d2", "profile_id": "dev_a", "split": "evaluation"},
    ])

    _, checked, _, _ = evaluate_module.evaluate_v6(
        flags, answer_key, deals, truth, manifest
    )
    assert checked["eval_class"].tolist() == ["false_positive"]


def test_default_paths_select_v6():
    assert C.DEFAULT_DEALS_CSV.name == "fairdesk_synthetic_deals_v6.csv"
    assert C.DEFAULT_ANSWER_KEY_CSV.name == "fairdesk_answer_key_v6.csv"
    assert C.V5_DEALS_CSV.name == "fairdesk_synthetic_deals_v5.csv"
    assert C.V5_ANSWER_KEY_CSV.name == "fairdesk_answer_key_v5.csv"


def test_wideangle_data_recomputes_stale_outputs(tmp_path, monkeypatch):
    from wideangle.queries import WideAngleData

    input_csv = tmp_path / "deals.csv"
    reference_csv = tmp_path / "reference.csv"
    pd.read_csv(C.DEFAULT_DEALS_CSV).head(2).to_csv(input_csv, index=False)
    pd.read_csv(C.DATA_DIR / "fairdesk_reference_deals_v6.csv").head(2).to_csv(
        reference_csv, index=False
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "flags.csv").write_text("stale flags")
    (out_dir / "scored_deals.csv").write_text("stale deals")
    (out_dir / "engine_cache_manifest.json").write_text(json.dumps({"input": "old"}))
    calls = []

    def fake_run_engine(raw_deals, reference_deals=None):
        calls.append((raw_deals, reference_deals))
        return raw_deals.drop(columns=[C.LABEL_COL], errors="ignore"), pd.DataFrame()

    monkeypatch.setattr("wideangle.engine.run_engine", fake_run_engine)
    loaded = WideAngleData.load(out_dir, input_csv, reference_csv=reference_csv)

    assert len(calls) == 1
    pd.testing.assert_frame_equal(calls[0][0], pd.read_csv(input_csv))
    pd.testing.assert_frame_equal(calls[0][1], pd.read_csv(reference_csv))
    assert len(loaded.deals) == 2
    assert json.loads((out_dir / "engine_cache_manifest.json").read_text())["files"]


def test_generator_reproduces_shipped_csvs():
    v4, _ = generate_deals(seed=42)
    pd.testing.assert_frame_equal(pd.read_csv(C.V4_DEALS_CSV), _roundtrip(v4),
                                  check_exact=False, rtol=1e-9)
    v5, key5 = generate_deals_v5(seed=42)
    pd.testing.assert_frame_equal(pd.read_csv(C.V5_DEALS_CSV), _roundtrip(v5),
                                  check_exact=False, rtol=1e-9)
    pd.testing.assert_frame_equal(pd.read_csv(C.V5_ANSWER_KEY_CSV), _roundtrip(key5),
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
    shuffled["profile_id"] = "injected"
    shuffled["scenario_id"] = "injected"
    shuffled["split"] = "injected"
    scored, flags2 = run_engine(
        shuffled, reference_deals=pd.read_csv(C.V6_REFERENCE_DEALS_CSV)
    )
    pd.testing.assert_frame_equal(flags, flags2)
    assert not {"profile_id", "scenario_id", "split", C.LABEL_COL} & set(scored.columns)


def test_shipped_data_scorecard(shipped_v5):
    raw, key, _, flags = shipped_v5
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


def test_query_filtering_and_heatmap_store_order(shipped):
    from wideangle.queries import WideAngleData, heatmap, list_flags

    _, _, scored, flags = shipped
    data = WideAngleData.from_frames(scored, flags)

    for store_id in sorted(scored["store_id"].drop_duplicates(),
                           key=lambda x: int(x.rsplit("_", 1)[1])):
        filtered = list_flags(data, store_id=store_id, limit=50)
        assert filtered["matching"] == len(filtered["flags"])
        assert all(f["store_id"] == store_id for f in filtered["flags"])

    if len(flags):
        first = flags.iloc[0]
        combined = list_flags(
            data,
            risk_category=first["risk_category"],
            store_id=first["store_id"],
            entity_id=first["entity_id"],
            limit=50,
        )
        assert combined["matching"] == len(combined["flags"])
        assert all(
            f["risk_category"] == first["risk_category"]
            and f["store_id"] == first["store_id"]
            and f["entity_id"] == first["entity_id"]
            for f in combined["flags"]
        )

    h = heatmap(data)
    assert h["stores"] == sorted(h["stores"], key=lambda x: int(x.rsplit("_", 1)[1]))


# ----------------------------------------------------------------------------- manual sellers and missing timing
def _manual_v5(seed_frac=0.45, paper=False):
    d = pd.read_csv(C.V5_DEALS_CSV)
    m = d["advisor_id"] == "adv_05"
    d.loc[m, ["menu_shown_at_sec", "product_presented_at_sec", "customer_signed_at_sec"]] = np.nan
    d.loc[m, "options_presented_count"] = 0
    idx = d[m & ~d["product_attached"]].sample(frac=seed_frac, random_state=1).index
    d.loc[idx, "product_attached"] = True
    if paper:
        d["paper_menu_on_file"] = m
    return d


def test_manual_seller_gets_records_check_not_skipped_menu():
    _, flags = run_engine(_manual_v5())
    ids = set(flags["flag_id"])
    assert "skipped_menu:adv_05" not in ids
    row = flags[flags["flag_id"] == "menu_not_recorded:adv_05"]
    assert len(row) == 1 and row["strength"].iloc[0] < 1.0


def test_paper_menu_on_file_clears_records_check():
    _, flags = run_engine(_manual_v5(paper=True))
    assert not flags["flag_id"].str.endswith("adv_05").any()


def test_engine_without_any_timestamps_keeps_outcome_flags_and_adds_no_menu_noise():
    d = pd.read_csv(C.V5_DEALS_CSV)
    for c in ["menu_shown_at_sec", "product_presented_at_sec", "payment_agreed_at_sec",
              "product_added_at_sec", "customer_signed_at_sec"]:
        d[c] = np.nan
    _, flags = run_engine(d)
    cats = set(flags["risk_category"])
    assert not cats & {"menu_not_recorded", "skipped_menu", "pressure_selling"}
    assert {"payment_packing", "useless_product", "rate_markup_gap"} <= cats
