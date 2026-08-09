from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from atomic_conflict_graph import (
    AtomicConflictRule,
    atomic_conflict_rule_id,
    load_atomic_conflict_rules,
)


Fact = Tuple[int, int, int, int]


@dataclass(frozen=True)
class AtomicConflictEvidenceConfig:
    time_decay_lambda: float = 0.01
    max_evidence_per_rule: int = 25

    def __post_init__(self):
        if self.time_decay_lambda < 0.0:
            raise ValueError("time_decay_lambda cannot be negative")
        if self.max_evidence_per_rule <= 0:
            raise ValueError("max_evidence_per_rule must be positive")


@dataclass(frozen=True)
class AtomicConflictEvidence:
    rule_id: str
    rule: AtomicConflictRule
    evidence_count: int
    weight_sum: float
    max_weight: float
    deltas: Tuple[int, ...]
    weights: Tuple[float, ...]


class AtomicConflictEvidenceExtractor:
    FEATURE_KEYS = (
        "atomic_rule_conflict_feature",
        "atomic_rule_conflict_count",
        "atomic_rule_conflict_evidence_count",
        "atomic_rule_conflict_weight_sum",
    )

    def __init__(self, detector, rules_path):
        self.detector = detector
        self.temporal_model = detector.temporal_model
        self.graph = detector.temporal_model.model.graph
        self.rules = load_atomic_conflict_rules(rules_path)
        self.rules_by_target: Dict[Tuple[int, int, int, str], List[AtomicConflictRule]] = {}
        for rule in self.rules:
            self.rules_by_target.setdefault(rule.target_rule, []).append(rule)

    def project_target_rules(self, edge: Fact) -> List[Tuple[AtomicConflictRule, int, int]]:
        sub, pred, obj, _ = tuple(map(int, edge))
        projected = []
        orientations = (
            ("out", sub, obj),
            ("in", obj, sub),
        )
        for direction, oriented_sub, oriented_obj in orientations:
            sub_types = self._labels(oriented_sub)
            obj_types = self._labels(oriented_obj)
            if not sub_types or not obj_types:
                continue
            for sub_type in sub_types:
                for obj_type in obj_types:
                    target_rule = (int(sub_type), pred, int(obj_type), direction)
                    for conflict_rule in self.rules_by_target.get(target_rule, ()):
                        projected.append((conflict_rule, oriented_sub, oriented_obj))
        return projected

    def _labels(self, node: int) -> set:
        node_to_labels = getattr(self.graph, "node_to_labels", None)
        if node_to_labels is not None:
            return set(node_to_labels.get(node, ()))
        try:
            return set(self.graph.labels(node))
        except KeyError:
            return set()

    def match_rule_evidence(
        self,
        edge: Fact,
        config: Optional[AtomicConflictEvidenceConfig] = None,
    ) -> List[AtomicConflictEvidence]:
        config = config or AtomicConflictEvidenceConfig()
        time = int(edge[3])
        result = []
        for rule, oriented_sub, oriented_obj in self.project_target_rules(edge):
            predecessor = rule.predecessor_rule
            key = (
                oriented_sub,
                predecessor[1],
                oriented_obj,
                predecessor[3],
            )
            matches = []
            for predecessor_time in sorted(
                self.graph.triple_2_t.get(key, set()),
                reverse=True,
            ):
                predecessor_time = int(predecessor_time)
                if predecessor_time >= time:
                    continue
                delta = time - predecessor_time
                if rule.window is not None and delta > rule.window:
                    continue
                weight = float(rule.weight) * float(
                    np.exp(-config.time_decay_lambda * delta)
                )
                matches.append((delta, weight))
                if len(matches) >= config.max_evidence_per_rule:
                    break
            if not matches:
                continue
            deltas = tuple(delta for delta, _ in matches)
            weights = tuple(weight for _, weight in matches)
            result.append(
                AtomicConflictEvidence(
                    rule_id=atomic_conflict_rule_id(rule),
                    rule=rule,
                    evidence_count=len(matches),
                    weight_sum=float(sum(weights)),
                    max_weight=float(max(weights)),
                    deltas=deltas,
                    weights=weights,
                )
            )
        return result

    def extract(
        self,
        edge: Fact,
        config: Optional[AtomicConflictEvidenceConfig] = None,
    ) -> Dict[str, float]:
        evidence = self.match_rule_evidence(edge, config)
        weights = [weight for item in evidence for weight in item.weights]
        total = float(sum(weights))
        return {
            "atomic_rule_conflict_feature": float(1.0 - np.exp(-total)) if total > 0.0 else 0.0,
            "atomic_rule_conflict_count": float(len(evidence)),
            "atomic_rule_conflict_evidence_count": float(len(weights)),
            "atomic_rule_conflict_weight_sum": total,
        }
