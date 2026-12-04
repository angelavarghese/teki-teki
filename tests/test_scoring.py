from engine.data import generate_synthetic_data
from engine.scoring import run_engine


_EXPECTED = {
    "price_discrimination_segment_gap": "adv_07",
    "rate_markup_age_gap": "adv_31",
    "unsuitable_gap": "adv_12",
    "payment_packing": "store_3",
    "skipped_menu": "adv_04",
    "pressure_selling": "adv_15",
    "overcharging_everyone": "adv_19",
    "store_wide_payment_packing": "store_3",
    "recent_rate_drift": "adv_09",
    "multivariate_anomaly": "adv_36",
}


def test_engine_finds_all_ten_planted_patterns_and_keeps_decoy_clean():
    dataset = generate_synthetic_data(seed=2)

    flags = run_engine(dataset.deals, seed=2)
    findings = {(flag.pattern_id, flag.entity_id) for flag in flags}

    assert set(_EXPECTED.items()).issubset(findings)
    assert not any(flag.entity_id == "adv_22" for flag in flags)
    assert all(flag.disposition == "review" for flag in flags)
    assert all(flag.support > 0 for flag in flags)
    assert len({flag.flag_id for flag in flags}) == len(flags)
    assert not any(
        flag.pattern_id == "multivariate_anomaly" and flag.entity_id == "adv_09"
        for flag in flags
    )
    assert not any(
        flag.pattern_id == "attach_oe" and flag.entity_id in {"adv_04", "adv_12"}
        for flag in flags
    )
    assert not any(
        flag.pattern_id == "overcharging_everyone" and flag.entity_id == "adv_07"
        for flag in flags
    )
    unsuitable = next(
        flag
        for flag in flags
        if flag.pattern_id == "unsuitable_gap" and flag.entity_id == "adv_12"
    )
    assert any(
        finding["pattern_id"] == "attach_oe"
        for finding in unsuitable.evidence["corroborating_findings"]
    )
    price_gap = next(
        flag
        for flag in flags
        if flag.pattern_id == "price_discrimination_segment_gap"
        and flag.entity_id == "adv_07"
    )
    assert price_gap.evidence["segment"] == "G"
    assert not any(
        flag.pattern_id == "attach_oe" and flag.entity_id == "adv_07"
        for flag in flags
    )


def test_engine_flags_are_stable_for_same_seed():
    dataset = generate_synthetic_data(seed=8, n_deals=1_200)

    first = run_engine(dataset.deals, seed=8)
    second = run_engine(dataset.deals, seed=8)

    assert [flag.to_dict() for flag in first] == [flag.to_dict() for flag in second]
