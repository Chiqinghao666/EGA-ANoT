import math

from atomic_conflict_graph import AtomicConflictRule, atomic_conflict_rule_id
from atomic_conflict_selection import (
    AtomicRuleSelectionConfig,
    beta_binomial_direction_stats,
    build_atomic_rule_statistics,
    select_atomic_conflict_rules,
)


PRE_A = (10, 1, 20, "out")
PRE_B = (10, 3, 20, "out")
TARGET = (10, 2, 20, "out")


def make_rule(predecessor, gain):
    return AtomicConflictRule(
        predecessor_rule=predecessor,
        target_rule=TARGET,
        weight=0.5,
        window=180,
        meta={"gain": float(gain), "support": 100.0},
    )


def hits_for(rule, positive_hits, negative_hits):
    rule_id = atomic_conflict_rule_id(rule)
    rows = [
        {"rule_id": rule_id, "sample_id": f"{rule_id}-p-{i}", "label": 1}
        for i in range(positive_hits)
    ]
    rows.extend(
        {"rule_id": rule_id, "sample_id": f"{rule_id}-n-{i}", "label": 0}
        for i in range(negative_hits)
    )
    return rows


def test_beta_binomial_direction_stats_reward_clear_positive_direction():
    stats = beta_binomial_direction_stats(
        positive_hits=30,
        positive_total=100,
        negative_hits=5,
        negative_total=100,
        credibility=0.95,
    )

    assert stats["posterior_direction_probability"] > 0.99
    assert stats["rate_difference_lower"] > 0.0
    assert stats["positive_rate_posterior_mean"] > stats["negative_rate_posterior_mean"]


def test_beta_binomial_lower_bound_rejects_sparse_four_zero_pattern():
    stats = beta_binomial_direction_stats(
        positive_hits=4,
        positive_total=100,
        negative_hits=0,
        negative_total=100,
        credibility=0.95,
    )

    assert stats["posterior_direction_probability"] > 0.5
    assert stats["rate_difference_lower"] < 0.0


def test_atomic_statistics_deduplicate_samples():
    rule = make_rule(PRE_A, 20.0)
    rule_id = atomic_conflict_rule_id(rule)
    hits = [
        {"rule_id": rule_id, "sample_id": "p1", "label": 1},
        {"rule_id": rule_id, "sample_id": "p1", "label": 1},
        {"rule_id": rule_id, "sample_id": "n1", "label": 0},
    ]

    stats = build_atomic_rule_statistics(
        [rule],
        hits,
        positive_total=10,
        negative_total=20,
    )

    assert stats[0].positive_hits == 1
    assert stats[0].negative_hits == 1


def test_atomic_selection_keeps_confident_rule_and_rejects_sparse_rule():
    strong = make_rule(PRE_A, 20.0)
    sparse = make_rule(PRE_B, 10.0)
    hits = hits_for(strong, 30, 5) + hits_for(sparse, 4, 0)

    selected, report = select_atomic_conflict_rules(
        [strong, sparse],
        hits,
        positive_total=100,
        negative_total=100,
        config=AtomicRuleSelectionConfig(
            min_positive_hits=4,
            min_lift=1.2,
            min_auc=0.5,
            min_direction_probability=0.9,
            min_rate_difference_lower=0.0,
            max_rules=100,
            min_weight=0.0,
        ),
    )

    assert [rule.predecessor_rule for rule in selected] == [PRE_A]
    sparse_report = next(
        row for row in report["rules"]
        if row["predecessor_rule"] == list(PRE_B)
    )
    assert "nonpositive_credible_difference" in sparse_report["rejection_reasons"]
    assert selected[0].meta["validation_posterior_direction_probability"] > 0.99


def test_atomic_selected_weight_combines_gain_lift_and_direction_probability():
    high_gain = make_rule(PRE_A, 20.0)
    low_gain = make_rule(PRE_B, 10.0)
    hits = hits_for(high_gain, 30, 5) + hits_for(low_gain, 30, 5)

    selected, _ = select_atomic_conflict_rules(
        [high_gain, low_gain],
        hits,
        positive_total=100,
        negative_total=100,
        config=AtomicRuleSelectionConfig(
            min_positive_hits=10,
            min_lift=1.2,
            min_auc=0.5,
            min_direction_probability=0.9,
            min_rate_difference_lower=0.0,
            max_rules=100,
            min_weight=0.0,
        ),
    )

    by_pre = {rule.predecessor_rule: rule for rule in selected}
    assert by_pre[PRE_A].weight > by_pre[PRE_B].weight
    assert math.isclose(
        by_pre[PRE_B].weight,
        by_pre[PRE_A].weight * 0.5,
        rel_tol=1e-6,
    )
