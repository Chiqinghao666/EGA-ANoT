from types import SimpleNamespace

from scripts.evaluate_ca_rgs import active_ca_features, feature_sign


def test_conceptual_features_are_positive_evidence():
    assert feature_sign("conceptual_error_feature", "conceptual") == 1.0


def test_missing_contrastive_support_is_positive_evidence():
    assert feature_sign("missing_contrastive_support_feature", "missing") == 1.0


def test_no_new_paths_keeps_optional_features_disabled():
    args = SimpleNamespace(
        no_missing_support=True,
        missing_support_rules_path=None,
        no_missing_contrastive_support=True,
        missing_contrastive_support_rules_path=None,
        no_conceptual_error_rules=True,
        conceptual_error_rules_path=None,
        ablation="none",
    )

    assert "conceptual_error_feature" not in active_ca_features(args, "conceptual")
    assert "missing_contrastive_support_feature" not in active_ca_features(args, "missing")
