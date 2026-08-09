import tempfile
from pathlib import Path
from types import SimpleNamespace

from atomic_conflict_graph import (
    AtomicConflictMiner,
    AtomicConflictMinerConfig,
    AtomicConflictRule,
    atomic_conflict_rule_id,
    load_atomic_conflict_rules,
    oriented_rule_events,
    write_atomic_conflict_rules_json,
)


PRE = (10, 1, 20, "out")
TARGET = (10, 2, 20, "out")
OTHER = (10, 3, 20, "out")
IN_RULE = (20, 4, 10, "in")
OTHER_CONTEXT = (11, 5, 20, "out")


class FakeGraph:
    def __init__(self):
        self.candidates = {}
        self.num_edge_labels = 8


def add_rule(graph, rule, facts):
    graph.candidates[rule] = {
        "facts": set(facts),
        "ca_to_size": {},
    }


def make_temporal_model(graph, rules):
    return SimpleNamespace(
        model=SimpleNamespace(graph=graph),
        nodes=list(rules),
    )


def test_atomic_rule_id_is_stable_and_json_round_trips():
    rule = AtomicConflictRule(
        predecessor_rule=PRE,
        target_rule=TARGET,
        weight=0.75,
        window=180,
        source="atomic_mdl",
        meta={"gain": 12.0},
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rules.json"
        write_atomic_conflict_rules_json(path, [rule])
        loaded = load_atomic_conflict_rules(path)

    assert atomic_conflict_rule_id(rule) == "atomic|10:1:20:out|10:2:20:out|180"
    assert loaded == [rule]


def test_oriented_rule_events_respect_in_direction():
    graph = FakeGraph()
    add_rule(graph, IN_RULE, [(1, 4, 2, 30)])

    events = oriented_rule_events(graph, IN_RULE)

    assert events == [(2, 1, 30)]


def test_miner_groups_candidates_by_exact_atomic_context():
    graph = FakeGraph()
    add_rule(graph, PRE, [(i, 1, i + 100, 10) for i in range(20)])
    add_rule(
        graph,
        TARGET,
        [(i, 2, i + 100, 20) for i in range(2)]
        + [(i + 200, 2, i + 300, 20) for i in range(20)],
    )
    add_rule(graph, OTHER, [(i + 200, 3, i + 300, 10) for i in range(20)])
    add_rule(graph, OTHER_CONTEXT, [(i, 5, i + 100, 15) for i in range(20)])
    model = make_temporal_model(graph, [PRE, TARGET, OTHER, OTHER_CONTEXT])
    miner = AtomicConflictMiner(
        model,
        AtomicConflictMinerConfig(
            window=30,
            min_support=10,
            min_suppression=0.01,
            max_after_rate=0.2,
            max_rules=100,
        ),
    )

    rules = miner.mine()

    assert any(
        rule.predecessor_rule == PRE and rule.target_rule == TARGET
        for rule in rules
    )
    assert not any(rule.predecessor_rule == OTHER_CONTEXT for rule in rules)


def test_context_background_filters_target_that_is_rare_everywhere():
    graph = FakeGraph()
    add_rule(graph, PRE, [(i, 1, i + 100, 10) for i in range(20)])
    add_rule(graph, TARGET, [])
    add_rule(graph, OTHER, [(i + 200, 3, i + 300, 10) for i in range(20)])
    model = make_temporal_model(graph, [PRE, TARGET, OTHER])
    miner = AtomicConflictMiner(
        model,
        AtomicConflictMinerConfig(
            window=30,
            min_support=10,
            min_suppression=0.01,
            max_after_rate=0.2,
            max_rules=100,
        ),
    )

    stats = miner.score_candidate(PRE, TARGET)
    rules = miner.mine()

    assert stats["base_rate"] == 0.0
    assert stats["suppression"] == 0.0
    assert not any(rule.predecessor_rule == PRE and rule.target_rule == TARGET for rule in rules)
