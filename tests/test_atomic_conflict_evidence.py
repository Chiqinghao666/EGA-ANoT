import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

from atomic_conflict_evidence import (
    AtomicConflictEvidenceConfig,
    AtomicConflictEvidenceExtractor,
)
from atomic_conflict_graph import AtomicConflictRule, write_atomic_conflict_rules_json
from rule_graph_features import EvidenceConfig, RuleGraphEvidenceExtractor


OUT_PRE = (10, 1, 20, "out")
OUT_TARGET = (10, 2, 20, "out")
IN_PRE = (20, 3, 10, "in")
IN_TARGET = (20, 4, 10, "in")


class FakeGraph:
    def __init__(self):
        self.triple_2_t = {}
        self.node_list = {100, 200}
        self.node_to_labels = {100: {10}, 200: {20}}
        self.e_2_t_list = {100: {95: None}, 200: {95: None}}
        self.candidates = {
            OUT_TARGET: {"ca_to_size": {100: 1}},
            IN_TARGET: {"ca_to_size": {200: 1}},
        }

    def labels(self, node):
        return self.node_to_labels.get(node, set())

    def nodes_with_type(self, typ, num_only=True):
        nodes = {
            node for node, labels in self.node_to_labels.items()
            if typ in labels
        }
        return len(nodes) if num_only else nodes


def make_detector(graph):
    return SimpleNamespace(
        temporal_model=SimpleNamespace(
            model=SimpleNamespace(
                graph=graph,
                subject_to_rules={10: {OUT_TARGET}, 20: {IN_TARGET}},
            ),
            nodes=[OUT_PRE, OUT_TARGET, IN_PRE, IN_TARGET],
            aft_to_pre={},
            pre_to_aft={},
            rule_to_time={},
        )
    )


def make_extractor(graph, rules):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "atomic.json"
        write_atomic_conflict_rules_json(path, rules)
        extractor = AtomicConflictEvidenceExtractor(make_detector(graph), path)
    return extractor


def test_atomic_evidence_projects_target_rule_and_matches_same_pair_history():
    graph = FakeGraph()
    graph.triple_2_t[(100, 1, 200, "out")] = {95}
    rule = AtomicConflictRule(OUT_PRE, OUT_TARGET, 0.8, 30)
    extractor = make_extractor(graph, [rule])

    evidence = extractor.match_rule_evidence(
        (100, 2, 200, 100),
        AtomicConflictEvidenceConfig(time_decay_lambda=0.01),
    )
    features = extractor.extract(
        (100, 2, 200, 100),
        AtomicConflictEvidenceConfig(time_decay_lambda=0.01),
    )

    assert len(evidence) == 1
    assert evidence[0].deltas == (5,)
    assert math.isclose(evidence[0].weight_sum, 0.8 * math.exp(-0.05))
    assert features["atomic_rule_conflict_count"] == 1.0
    assert features["atomic_rule_conflict_feature"] > 0.0


def test_atomic_evidence_handles_in_direction_and_window():
    graph = FakeGraph()
    graph.triple_2_t[(200, 3, 100, "in")] = {80, 98}
    rule = AtomicConflictRule(IN_PRE, IN_TARGET, 1.0, 10)
    extractor = make_extractor(graph, [rule])

    evidence = extractor.match_rule_evidence(
        (100, 4, 200, 100),
        AtomicConflictEvidenceConfig(time_decay_lambda=0.0),
    )

    assert len(evidence) == 1
    assert evidence[0].deltas == (2,)


def test_atomic_evidence_does_not_project_wrong_entity_types():
    graph = FakeGraph()
    graph.node_to_labels[100] = {99}
    graph.triple_2_t[(100, 1, 200, "out")] = {95}
    extractor = make_extractor(
        graph,
        [AtomicConflictRule(OUT_PRE, OUT_TARGET, 1.0, 30)],
    )

    features = extractor.extract(
        (100, 2, 200, 100),
        AtomicConflictEvidenceConfig(),
    )

    assert features["atomic_rule_conflict_feature"] == 0.0
    assert features["atomic_rule_conflict_count"] == 0.0


def test_atomic_evidence_returns_zero_for_unseen_valid_entity():
    graph = FakeGraph()
    graph.node_list.add(3308)
    extractor = make_extractor(
        graph,
        [AtomicConflictRule(OUT_PRE, OUT_TARGET, 1.0, 30)],
    )

    features = extractor.extract(
        (100, 2, 3308, 100),
        AtomicConflictEvidenceConfig(),
    )

    assert features["atomic_rule_conflict_feature"] == 0.0
    assert features["atomic_rule_conflict_count"] == 0.0


def test_rule_graph_features_merge_atomic_conflict_features():
    graph = FakeGraph()
    graph.triple_2_t[(100, 1, 200, "out")] = {95}
    detector = make_detector(graph)
    atomic_extractor = make_extractor(
        graph,
        [AtomicConflictRule(OUT_PRE, OUT_TARGET, 1.0, 30)],
    )
    extractor = RuleGraphEvidenceExtractor(
        detector,
        atomic_conflict_extractor=atomic_extractor,
    )

    features = extractor.extract(
        (100, 2, 200, 100),
        EvidenceConfig(
            hop=2,
            span=100,
            temporal_span=100,
            and_or="and",
            enable_atomic_conflict=True,
        ),
    )

    assert features["atomic_rule_conflict_feature"] > 0.0
    assert features["atomic_rule_conflict_count"] == 1.0
