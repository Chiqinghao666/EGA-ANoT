from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from contrastive_conflict_rules import (
    ContrastiveConflictRule,
    contrastive_rule_id,
    load_contrastive_rules,
)


Fact = Tuple[int, int, int, int]


@dataclass(frozen=True)
class ContrastiveEvidence:
    rule_id: str
    rule: ContrastiveConflictRule
    gap: int
    weight: float


class ContrastiveConflictEvidenceExtractor:
    FEATURE_KEYS = (
        "contrastive_conflict_feature",
        "contrastive_conflict_count",
        "contrastive_conflict_weight_sum",
    )

    def __init__(self, detector, rules_path):
        self.detector = detector
        self.graph = detector.temporal_model.model.graph
        self.rules = load_contrastive_rules(rules_path)
        self.rules_by_target: Dict[Tuple[int, int, int, str], List[ContrastiveConflictRule]] = {}
        for rule in self.rules:
            self.rules_by_target.setdefault(rule.target_rule, []).append(rule)

    def _labels(self, node: int) -> set:
        mapping = getattr(self.graph, "node_to_labels", None)
        if mapping is not None:
            return set(mapping.get(node, ()))
        try:
            return set(self.graph.labels(node))
        except KeyError:
            return set()

    def _project(self, edge: Fact):
        sub, pred, obj, _ = tuple(map(int, edge))
        for direction, oriented_sub, oriented_obj in (
            ("out", sub, obj),
            ("in", obj, sub),
        ):
            sub_types = self._labels(oriented_sub)
            obj_types = self._labels(oriented_obj)
            if not sub_types or not obj_types:
                continue
            for sub_type in sub_types:
                for obj_type in obj_types:
                    target = (int(sub_type), pred, int(obj_type), direction)
                    for rule in self.rules_by_target.get(target, ()):
                        yield rule, oriented_sub, oriented_obj

    def match_rule_evidence(
        self,
        edge: Fact,
        time_decay_lambda: float = 0.0,
    ) -> List[ContrastiveEvidence]:
        time = int(edge[3])
        result = []
        for rule, oriented_sub, oriented_obj in self._project(edge):
            predecessor = rule.predecessor_rule
            times = self.graph.triple_2_t.get(
                (oriented_sub, predecessor[1], oriented_obj, predecessor[3]),
                set(),
            )
            prior = [int(value) for value in times if int(value) < time]
            if not prior:
                continue
            gap = time - max(prior)
            if gap < rule.gap_lower:
                continue
            if rule.gap_upper is not None and gap >= rule.gap_upper:
                continue
            weight = float(rule.weight) * float(np.exp(-time_decay_lambda * gap))
            result.append(
                ContrastiveEvidence(
                    rule_id=contrastive_rule_id(rule),
                    rule=rule,
                    gap=gap,
                    weight=weight,
                )
            )
        return result

    def extract(self, edge: Fact, time_decay_lambda: float = 0.0) -> Dict[str, float]:
        evidence = self.match_rule_evidence(edge, time_decay_lambda)
        total = float(sum(item.weight for item in evidence))
        return {
            "contrastive_conflict_feature": float(1.0 - np.exp(-total)) if total > 0.0 else 0.0,
            "contrastive_conflict_count": float(len(evidence)),
            "contrastive_conflict_weight_sum": total,
        }
