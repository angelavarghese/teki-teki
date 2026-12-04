import pandas as pd

from engine.data import generate_synthetic_data


def test_generator_is_reproducible_and_matches_context_scale():
    first = generate_synthetic_data(seed=19)
    second = generate_synthetic_data(seed=19)

    pd.testing.assert_frame_equal(first.deals, second.deals)
    pd.testing.assert_frame_equal(first.answer_key, second.answer_key)
    assert len(first.deals) == 12_000
    assert first.deals["store_id"].nunique() == 3
    assert first.deals["advisor_id"].nunique() == 40
    assert set(first.deals["month"]) == set(range(1, 13))


def test_answer_key_has_all_plants_and_keeps_context_onset():
    generated = generate_synthetic_data(seed=4)
    key = generated.answer_key.set_index("scenario_id")

    assert len(key) == 11
    assert key["should_flag"].sum() == 10
    assert not bool(key.loc["S11", "should_flag"])
    assert key.loc["S01", "onset_month"] == 4
    assert key.loc["S09", "onset_month"] == 4
    assert generated.deals["planted_scenario"].eq("clean").any()
    assert generated.deals["planted_scenario"].ne("clean").any()


def test_honest_baseline_avoids_low_ltv_gap_and_preserves_decoy_mix():
    deals = generate_synthetic_data(seed=22).deals
    low_ltv_gap = (
        (deals["primary_product"] == "GAP")
        & (deals["ltv"] < 0.8)
        & deals["product_attached"]
        & (deals["advisor_id"] != "adv_12")
    )
    assert not low_ltv_gap.any()

    decoy = deals[deals["advisor_id"] == "adv_22"]
    peers = deals[deals["advisor_id"] != "adv_22"]
    decoy_gap = decoy[decoy["primary_product"] == "GAP"]
    peer_gap = peers[peers["primary_product"] == "GAP"]
    assert decoy_gap["product_attached"].mean() > peer_gap["product_attached"].mean()
    assert decoy_gap["ltv"].mean() > peer_gap["ltv"].mean()


def test_store_three_payment_packing_is_spread_across_advisors():
    deals = generate_synthetic_data(seed=7).deals
    packed = (
        (deals["store_id"] == "store_3")
        & ((deals["final_payment"] - deals["stated_budget"]).abs() <= 5)
        & (deals["product_added_at_sec"] > deals["payment_agreed_at_sec"])
    )
    assert deals.loc[packed, "advisor_id"].nunique() >= 10


def test_price_discrimination_plant_is_a_positive_markup_gap():
    deals = generate_synthetic_data(seed=41).deals
    cohort = deals[
        (deals["advisor_id"] == "adv_07")
        & (deals["primary_product"] == "VSC")
        & (deals["month"] >= 4)
        & deals["product_attached"]
    ]
    target = cohort[cohort["segment"] == "G"]
    peers = cohort[cohort["segment"] != "G"]
    markup_gap = (
        (target["product_price"] - target["product_cost"]).mean()
        - (peers["product_price"] - peers["product_cost"]).mean()
    )

    assert 180 <= markup_gap <= 320


def test_rate_markup_plant_applies_consistently_to_age_62_plus_cohort():
    deals = generate_synthetic_data(seed=41).deals
    cohort = deals[deals["advisor_id"] == "adv_31"]
    older = cohort[cohort["is_age_62_plus"]]
    younger = cohort[~cohort["is_age_62_plus"]]
    markup_gap = (
        (older["contract_rate"] - older["buy_rate"]).mean()
        - (younger["contract_rate"] - younger["buy_rate"]).mean()
    )

    assert 1.0 <= markup_gap <= 1.7
