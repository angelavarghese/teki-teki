from engine.data import generate_synthetic_data
from engine.evaluation import evaluate_flags
from engine.types import ReviewFlag


def _flag(pattern_id, entity_id):
    return ReviewFlag(
        pattern_id=pattern_id,
        risk_category="review",
        entity_scope="advisor",
        entity_id=entity_id,
        period="all",
        support=20,
        metric="test_metric",
        observed=1.0,
        expected=0.0,
        effect=1.0,
        detector="test",
    )


def test_evaluation_scores_expected_patterns_false_flags_and_decoy():
    answer_key = generate_synthetic_data(seed=2, n_deals=1_200).answer_key

    report = evaluate_flags(
        [
            _flag("price_discrimination_segment_gap", "adv_07"),
            _flag("pressure_selling", "adv_15"),
            _flag("multivariate_anomaly", "adv_22"),
        ],
        answer_key,
        seed=2,
    )

    assert report["true_positive_count"] == 2
    assert report["recall"] == 0.2
    assert report["false_positive_count"] == 1
    assert report["decoy_flagged"] is True
    assert report["missed_scenarios"] == [
        "S02",
        "S03",
        "S04",
        "S05",
        "S07",
        "S08",
        "S09",
        "S10",
    ]
