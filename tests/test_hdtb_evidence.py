import pickle
from types import SimpleNamespace

from hdtb_evidence import HDTBConfig, HDTBEvidenceBuilder, HDTBEvidenceExtractor, HDTBEvidenceModel


class TinyGraph:
    relation_list = (0, 1, 2, 3, 4, 5)

    def __init__(self, facts):
        self.fact_list = facts


def _graph_with_all_families():
    # Before target (1, 5, 2, 10), pair binding and two wings share mediator 3.
    return TinyGraph(
        [
            (1, 0, 2, 1),
            (1, 1, 3, 2),
            (2, 2, 3, 3),
            (1, 5, 2, 10),
            (1, 0, 2, 11),
            (1, 1, 3, 12),
            (2, 2, 3, 13),
            (1, 5, 2, 20),
        ]
    )


def test_builder_learns_all_five_relation_only_families():
    model = HDTBEvidenceBuilder(
        _graph_with_all_families(),
        HDTBConfig(window=30, min_support=1, min_confidence=0.0),
    ).build()
    families = {pattern[0] for pattern in model.pattern_support}
    assert set(("strict", "weak", "single_x", "single_y", "bind")).issubset(families)
    assert all(isinstance(value, int) for pattern in model.pattern_support for value in pattern[1:])


def test_same_timestamp_history_is_excluded_by_strict_causal_policy():
    graph = TinyGraph(
        [
            (1, 0, 2, 5),
            (1, 1, 3, 5),
            (2, 2, 3, 5),
            (1, 5, 2, 5),
        ]
    )
    model = HDTBEvidenceBuilder(graph, HDTBConfig(window=30, min_support=1, min_confidence=0.0)).build()
    assert not model.pattern_support


def test_query_does_not_observe_future_or_outside_window_history():
    graph = TinyGraph([(1, 0, 2, 1), (1, 1, 3, 2), (2, 2, 3, 3), (1, 5, 2, 10)])
    model = HDTBEvidenceBuilder(graph, HDTBConfig(window=5, min_support=1, min_confidence=0.0)).build()
    features = HDTBEvidenceExtractor(model).extract((1, 5, 2, 10))
    assert features["hdtb_coverage"] == 0.0


def test_artifact_round_trip_preserves_frozen_features(tmp_path):
    model = HDTBEvidenceBuilder(
        _graph_with_all_families(), HDTBConfig(window=30, min_support=1, min_confidence=0.0)
    ).build()
    path = tmp_path / "evidence.pkl"
    model.save(path)
    reloaded = HDTBEvidenceModel.load(path)
    edge = (1, 5, 2, 20)
    assert HDTBEvidenceExtractor(model).extract(edge) == HDTBEvidenceExtractor(reloaded).extract(edge)


def test_extractor_emits_multiscale_family_features():
    model = HDTBEvidenceBuilder(
        _graph_with_all_families(), HDTBConfig(window=30, min_support=1, min_confidence=0.0)
    ).build()
    features = HDTBEvidenceExtractor(model).extract((1, 5, 2, 20))
    for name in (
        "hdtb_conceptual_max_evidence",
        "hdtb_temporal_max_evidence",
        "hdtb_conceptual_family_coverage",
        "hdtb_strict_conceptual_evidence",
        "hdtb_weak_temporal_evidence",
    ):
        assert name in features
        assert 0.0 <= features[name] <= 1.0


def test_feature_is_not_active_without_explicit_artifact_flag():
    from scripts.evaluate_ca_rgs import active_ca_features

    args = SimpleNamespace(
        no_conceptual_error_rules=False,
        conceptual_error_rules_path="rules.json",
        no_missing_support=False,
        missing_support_rules_path="rules.json",
        no_missing_contrastive_support=False,
        missing_contrastive_support_rules_path="rules.json",
        atomic_conflict_rules_path="rules.json",
        contrastive_conflict_rules_path="rules.json",
        ablation="none",
        enable_hdtb_evidence=False,
    )
    assert all(not name.startswith("hdtb_") for name in active_ca_features(args, "time"))
    args.enable_hdtb_evidence = True
    assert "hdtb_temporal_evidence" in active_ca_features(args, "time")


def test_missing_hdtb_support_has_positive_anomaly_direction():
    from scripts.evaluate_ca_rgs import feature_sign

    assert feature_sign("hdtb_missing_evidence", "missing") == 1.0


def test_hdtb_candidates_extend_but_do_not_replace_strong_calibration_candidates():
    from scripts.evaluate_ca_rgs import _missing_model_candidate_specs, conceptual_fair_feature_sets

    conceptual_base = conceptual_fair_feature_sets(("conceptual_pair_unseen_feature",))
    assert set(conceptual_base) == {"novelty", "novelty_type", "novelty_role", "novelty_type_role", "rule_context"}
    conceptual_hdtb = conceptual_fair_feature_sets(
        ("conceptual_pair_unseen_feature", "hdtb_conceptual_evidence")
    )
    assert "novelty" in conceptual_hdtb
    assert "novelty_hdtb" in conceptual_hdtb

    specs = _missing_model_candidate_specs(("support_feature", "hdtb_missing_evidence"), (0.1,))
    assert any("hdtb_missing_evidence" in item["selected_features"] for item in specs)
    assert any("hdtb_missing_evidence" not in item["selected_features"] for item in specs)


def test_hdtb_guard_requires_valid_pareto_improvement():
    from scripts.evaluate_ca_rgs import hdtb_candidate_passes_guard

    baseline = {"f05": 0.70, "precision": 0.80, "auc": 0.90}
    assert hdtb_candidate_passes_guard({"f05": 0.703, "precision": 0.80, "auc": 0.90}, baseline, 0.002)
    assert not hdtb_candidate_passes_guard({"f05": 0.703, "precision": 0.79, "auc": 0.91}, baseline, 0.002)
    assert not hdtb_candidate_passes_guard({"f05": 0.701, "precision": 0.81, "auc": 0.91}, baseline, 0.002)


def test_time_hdtb_residual_selects_only_a_valid_improving_feature():
    from scripts.evaluate_ca_rgs import calibrate_time_hdtb_residual

    valid = [
        {"label": 0, "anot_score": 0.1, "hdtb_temporal_max_evidence": 0.0},
        {"label": 0, "anot_score": 0.8, "hdtb_temporal_max_evidence": 0.0},
        {"label": 1, "anot_score": 0.2, "hdtb_temporal_max_evidence": 1.0},
        {"label": 1, "anot_score": 0.9, "hdtb_temporal_max_evidence": 1.0},
    ]
    result = calibrate_time_hdtb_residual(
        valid,
        valid,
        {"weights": {"alpha": 1.0}, "threshold": 0.3},
        (),
        ("hdtb_temporal_max_evidence",),
        min_valid_gain=0.0,
    )
    assert result["weights"]["hdtb_selected"]
    assert result["weights"]["selected_hdtb_feature"] == "hdtb_temporal_max_evidence"


def test_parallel_weight_search_matches_serial_search():
    from scripts.evaluate_ca_rgs import search_weights

    rows = [
        {"label": 0, "anot_score": 0.10, "support_feature": 0.90},
        {"label": 0, "anot_score": 0.20, "support_feature": 0.80},
        {"label": 1, "anot_score": 0.80, "support_feature": 0.20},
        {"label": 1, "anot_score": 0.90, "support_feature": 0.10},
    ]
    kwargs = dict(
        feature_names=("support_feature",),
        kind="time",
        alpha_values=(0.5, 1.0),
        feature_values=(0.0, 0.5, 1.0),
        mode="exhaustive",
    )
    serial = search_weights(rows, num_workers=1, **kwargs)
    parallel = search_weights(rows, num_workers=2, **kwargs)
    assert serial["weights"] == parallel["weights"]
    assert serial["threshold"] == parallel["threshold"]
