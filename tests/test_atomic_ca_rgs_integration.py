from types import SimpleNamespace

from scripts.evaluate_ca_rgs import CA_RGS_FEATURES, active_ca_features


def test_ca_rgs_includes_atomic_conflict_feature():
    assert "atomic_rule_conflict_feature" in CA_RGS_FEATURES


def test_no_atomic_ablation_removes_only_atomic_feature():
    args = SimpleNamespace(
        ablation="no_atomic",
        atomic_conflict_rules_path="rules.json",
        contrastive_conflict_rules_path=None,
    )

    features = active_ca_features(args, "time")

    assert "atomic_rule_conflict_feature" not in features
    assert "pair_relation_conflict_feature" in features
    assert "rule_successor_conflict_feature" in features
