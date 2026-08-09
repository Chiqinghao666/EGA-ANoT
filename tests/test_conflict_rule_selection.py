import math

from conflict_rule_selection import (
    RuleSelectionConfig,
    build_rule_statistics,
    select_conflict_rules,
)
from mdl_conflict_miner import MDLConflictRule


def make_rule(conflict_relation, target_relation, gain):
    return MDLConflictRule(
        conflict_relation=conflict_relation,
        target_relation=target_relation,
        weight=0.5,
        conflict_type="mdl_pair",
        scope="pair",
        window=180,
        source="mdl",
        meta={"gain": float(gain), "support": 100.0},
    )


def test_build_rule_statistics_counts_unique_samples_and_computes_direction():
    rules = [make_rule(1, 2, 10.0)]
    hits = [
        {"rule_id": "mdl|pair|1|2|180|mdl_pair", "sample_id": "a", "label": 1},
        {"rule_id": "mdl|pair|1|2|180|mdl_pair", "sample_id": "a", "label": 1},
        {"rule_id": "mdl|pair|1|2|180|mdl_pair", "sample_id": "b", "label": 1},
        {"rule_id": "mdl|pair|1|2|180|mdl_pair", "sample_id": "c", "label": 0},
    ]

    stats = build_rule_statistics(rules, hits, positive_total=10, negative_total=20)

    assert len(stats) == 1
    assert stats[0].positive_hits == 2
    assert stats[0].negative_hits == 1
    assert stats[0].positive_hit_rate == 0.2
    assert stats[0].negative_hit_rate == 0.05
    assert math.isclose(stats[0].auc, 0.575)
    assert stats[0].anomaly_lift > 1.0


def test_select_conflict_rules_rejects_reverse_and_weak_candidates():
    rules = [
        make_rule(1, 2, 20.0),
        make_rule(3, 2, 15.0),
        make_rule(4, 2, 10.0),
    ]
    hits = []
    hits.extend(
        {"rule_id": "mdl|pair|1|2|180|mdl_pair", "sample_id": f"p{i}", "label": 1}
        for i in range(30)
    )
    hits.extend(
        {"rule_id": "mdl|pair|1|2|180|mdl_pair", "sample_id": f"n{i}", "label": 0}
        for i in range(5)
    )
    hits.extend(
        {"rule_id": "mdl|pair|3|2|180|mdl_pair", "sample_id": f"p{i}", "label": 1}
        for i in range(5)
    )
    hits.extend(
        {"rule_id": "mdl|pair|3|2|180|mdl_pair", "sample_id": f"n{i}", "label": 0}
        for i in range(30)
    )
    hits.extend(
        {"rule_id": "mdl|pair|4|2|180|mdl_pair", "sample_id": f"p{i}", "label": 1}
        for i in range(8)
    )

    selected, report = select_conflict_rules(
        rules,
        hits,
        positive_total=100,
        negative_total=100,
        config=RuleSelectionConfig(
            min_positive_hits=20,
            min_positive_hit_rate=0.0,
            min_rate_ratio=1.0,
            min_lift=1.25,
            min_auc=0.52,
            max_rules=100,
            min_weight=0.0,
        ),
    )

    assert [(r.conflict_relation, r.target_relation) for r in selected] == [(1, 2)]
    assert report["selected_rules"] == 1
    reasons = {item["conflict_relation"]: item["rejection_reasons"] for item in report["rules"]}
    assert "reverse_direction" in reasons[3]
    assert "insufficient_positive_hits" in reasons[4]


def test_selected_weights_use_normalized_mdl_gain_and_log_lift():
    rules = [make_rule(1, 2, 20.0), make_rule(3, 4, 10.0)]
    hits = []
    for rule_id in ("mdl|pair|1|2|180|mdl_pair", "mdl|pair|3|4|180|mdl_pair"):
        hits.extend(
            {"rule_id": rule_id, "sample_id": f"{rule_id}-p{i}", "label": 1}
            for i in range(40)
        )
        hits.extend(
            {"rule_id": rule_id, "sample_id": f"{rule_id}-n{i}", "label": 0}
            for i in range(5)
        )

    selected, _ = select_conflict_rules(
        rules,
        hits,
        positive_total=100,
        negative_total=100,
        config=RuleSelectionConfig(
            min_positive_hits=20,
            min_positive_hit_rate=0.0,
            min_rate_ratio=1.0,
            min_lift=1.0,
            min_auc=0.5,
            max_rules=100,
            min_weight=0.0,
        ),
    )

    by_pair = {(r.conflict_relation, r.target_relation): r for r in selected}
    assert by_pair[(1, 2)].weight > by_pair[(3, 4)].weight
    assert math.isclose(
        by_pair[(3, 4)].weight,
        by_pair[(1, 2)].weight * 0.5,
        rel_tol=1e-9,
    )
    assert by_pair[(1, 2)].meta["validation_auc"] > 0.5


def test_build_rule_statistics_rejects_hits_from_unknown_rule_file():
    rules = [make_rule(1, 2, 10.0)]
    hits = [{"rule_id": "stale-rule", "sample_id": "a", "label": 1}]

    try:
        build_rule_statistics(rules, hits, positive_total=10, negative_total=10)
    except ValueError as exc:
        assert "unknown rule IDs" in str(exc)
    else:
        raise AssertionError("Expected unknown rule IDs to be rejected")


def test_rate_ratio_remains_finite_when_rule_has_no_negative_hits():
    rules = [make_rule(1, 2, 10.0)]
    hits = [
        {
            "rule_id": "mdl|pair|1|2|180|mdl_pair",
            "sample_id": f"p{i}",
            "label": 1,
        }
        for i in range(5)
    ]

    stats = build_rule_statistics(rules, hits, positive_total=10, negative_total=10)

    assert math.isfinite(stats[0].rate_ratio)
    assert stats[0].rate_ratio > 1.0
