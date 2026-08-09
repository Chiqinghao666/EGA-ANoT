from conflict_evidence import load_conflict_rules
from mdl_conflict_miner import (
    MDLConflictMiner,
    MDLConflictMinerConfig,
    MDLConflictRule,
    length_binomial,
    mdl_gain,
    write_rules_json,
)


class FakeGraph:
    def __init__(self):
        self.triple_2_t = {}
        self.num_edge_labels = 4


class FakeTemporalModel:
    def __init__(self, graph):
        self.model = type("Model", (), {"graph": graph})()


def add_fact(graph, s, r, o, t):
    graph.triple_2_t.setdefault((s, r, o, "out"), set()).add(t)
    graph.triple_2_t.setdefault((o, r, s, "in"), set()).add(t)


def test_length_binomial_matches_small_values():
    assert length_binomial(5, 0) == 0.0
    assert round(length_binomial(5, 1), 6) == round(2.321928094887362, 6)
    assert round(length_binomial(5, 2), 6) == round(3.321928094887362, 6)


def test_mdl_gain_rewards_low_violation_and_penalizes_high_violation():
    good = mdl_gain(n=100, k=2, num_relations=100, num_conflict_types=1)
    bad = mdl_gain(n=100, k=50, num_relations=100, num_conflict_types=1)
    assert good > 0.0
    assert bad < 0.0
    assert good > bad


def test_pair_stats_detect_suppressed_target_after_conflict_relation():
    graph = FakeGraph()
    for i in range(50):
        add_fact(graph, i, 1, i + 100, 10)
    for i in range(2):
        add_fact(graph, i, 2, i + 100, 20)
    for i in range(30):
        add_fact(graph, i + 200, 3, i + 300, 10)
        add_fact(graph, i + 200, 2, i + 300, 20)

    miner = MDLConflictMiner(FakeTemporalModel(graph), MDLConflictMinerConfig(window=30, min_support=10))
    stats = miner.score_pair_candidate(1, 2)

    assert stats["support"] == 50
    assert stats["violations"] == 2
    assert stats["after_rate"] == 0.04
    assert stats["base_rate"] > stats["after_rate"]
    assert stats["suppression"] > 0.0


def test_mine_pair_rules_filters_non_suppressed_candidates():
    graph = FakeGraph()
    for i in range(40):
        add_fact(graph, i, 1, i + 100, 10)
        if i < 1:
            add_fact(graph, i, 2, i + 100, 20)
    for i in range(40):
        add_fact(graph, i + 200, 3, i + 300, 10)
        add_fact(graph, i + 200, 2, i + 300, 20)

    config = MDLConflictMinerConfig(window=30, min_support=10, min_suppression=0.1, max_after_rate=0.2)
    miner = MDLConflictMiner(FakeTemporalModel(graph), config)
    rules = miner.mine_pair_rules()

    assert any(rule.conflict_relation == 1 and rule.target_relation == 2 for rule in rules)
    assert not any(rule.conflict_relation == 3 and rule.target_relation == 2 for rule in rules)


def test_exported_mdl_rules_load_as_conflict_rules(tmp_path):
    rule = MDLConflictRule(
        conflict_relation=1,
        target_relation=2,
        weight=0.75,
        conflict_type="mdl_pair",
        scope="pair",
        window=180,
        source="mdl",
        meta={"gain": 12.0, "support": 40.0, "violations": 1.0},
    )
    path = tmp_path / "rules.json"
    write_rules_json(path, [rule])

    loaded = load_conflict_rules(path)

    assert len(loaded) == 1
    assert loaded[0].conflict_relation == 1
    assert loaded[0].target_relation == 2
    assert loaded[0].weight == 0.75
    assert loaded[0].scope == "pair"
    assert loaded[0].source == "mdl"
