import math
from types import SimpleNamespace

from conflict_evidence import (
    ConflictEvidenceConfig,
    ConflictEvidenceExtractor,
    ConflictRule,
    conflict_rule_id,
)


class FakeGraph:
    def __init__(self):
        self.triple_2_t = {}
        self.er_2_e_t = {}


def make_extractor(dataset="ICEWS14s"):
    graph = FakeGraph()
    detector = SimpleNamespace(
        temporal_model=SimpleNamespace(
            model=SimpleNamespace(graph=graph)
        )
    )
    return ConflictEvidenceExtractor(detector, dataset=dataset), graph


def test_pair_relation_conflict_uses_window_and_decay():
    extractor, graph = make_extractor("ICEWS14s")
    graph.triple_2_t[(10, 23, 20, "out")] = {95}
    graph.triple_2_t[(20, 23, 10, "in")] = {95}

    config = ConflictEvidenceConfig(pair_window=30, time_decay_lambda=0.01)
    features = extractor.extract((10, 1, 20, 100), config)

    assert features["pair_relation_conflict_feature"] > 0.0
    assert features["subject_state_conflict_feature"] == 0.0
    assert features["explicit_conflict_feature"] == features["pair_relation_conflict_feature"]
    assert features["pair_conflict_count"] == 1.0
    assert features["explicit_conflict_evidence_count"] == 1.0


def test_pair_relation_conflict_ignores_out_of_window_evidence():
    extractor, graph = make_extractor("ICEWS14s")
    graph.triple_2_t[(10, 23, 20, "out")] = {1}

    config = ConflictEvidenceConfig(pair_window=30, time_decay_lambda=0.01)
    features = extractor.extract((10, 1, 20, 100), config)

    assert features["pair_relation_conflict_feature"] == 0.0
    assert features["explicit_conflict_feature"] == 0.0
    assert features["pair_conflict_count"] == 0.0


def test_subject_state_conflict_is_terminal_for_yago():
    extractor, graph = make_extractor("YAGO")
    graph.er_2_e_t[(10, 7)] = {99: {50}}

    config = ConflictEvidenceConfig()
    features = extractor.extract((10, 1, 20, 100), config)

    assert features["subject_state_conflict_feature"] == 1.0 - math.exp(-1.0)
    assert features["pair_relation_conflict_feature"] == 0.0
    assert features["state_conflict_count"] == 1.0
    assert features["explicit_conflict_evidence_count"] == 1.0


def test_empty_conflict_rules_return_stable_zero_features():
    extractor, graph = make_extractor("UnknownDataset")

    config = ConflictEvidenceConfig()
    features = extractor.extract((10, 1, 20, 100), config)

    assert features["pair_relation_conflict_feature"] == 0.0
    assert features["subject_state_conflict_feature"] == 0.0
    assert features["explicit_conflict_feature"] == 0.0
    assert features["explicit_conflict_evidence_count"] == 0.0
    assert features["explicit_conflict_weight_sum"] == 0.0


from rule_graph_features import EvidenceConfig, RuleGraphEvidenceExtractor


def test_rule_graph_extractor_merges_explicit_conflict_features_for_unknown_nodes():
    conflict_extractor, graph = make_extractor("ICEWS14s")
    detector = SimpleNamespace(
        temporal_model=SimpleNamespace(
            model=SimpleNamespace(graph=graph),
            nodes=[],
            aft_to_pre={},
            pre_to_aft={},
            rule_to_time={},
        )
    )
    graph.node_list = set()

    extractor = RuleGraphEvidenceExtractor(detector, conflict_extractor=conflict_extractor)
    features = extractor.extract((10, 1, 20, 100), EvidenceConfig(hop=2, span=100, temporal_span=100, and_or="and"))

    assert "rule_successor_conflict_feature" in features
    assert "pair_relation_conflict_feature" in features
    assert "subject_state_conflict_feature" in features
    assert "explicit_conflict_feature" in features
    assert features["explicit_conflict_feature"] == 0.0


def test_rule_level_evidence_reports_stable_id_and_deduplicated_times():
    extractor, graph = make_extractor("UnknownDataset")
    rule = ConflictRule(23, 1, 0.7, "mdl_pair", "pair", 90, "mdl")
    extractor.rules = [rule]
    extractor.rules_by_target = extractor._index_by_target(extractor.rules)
    graph.triple_2_t[(10, 23, 20, "out")] = {95}
    graph.triple_2_t[(20, 23, 10, "in")] = {95}

    evidence = extractor.match_rule_evidence(
        (10, 1, 20, 100),
        ConflictEvidenceConfig(pair_window=90, time_decay_lambda=0.01),
    )

    assert len(evidence) == 1
    assert evidence[0].rule_id == conflict_rule_id(rule)
    assert evidence[0].evidence_count == 1
    assert evidence[0].deltas == (5,)
    assert evidence[0].weight_sum > 0.0
