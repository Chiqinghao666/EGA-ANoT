from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from conceptual_error_rules import (
    ConceptualErrorRule,
    conceptual_rule_id,
    load_conceptual_rules,
)


Fact = Tuple[int, int, int, int]


class ConceptualErrorEvidenceExtractor:
    FEATURE_KEYS = (
        "conceptual_error_feature",
        "conceptual_error_rule_count",
        "conceptual_error_weight_sum",
        "conceptual_error_max_weight",
        "conceptual_counterpart_margin_feature",
        "conceptual_bad_rule_support_feature",
        "conceptual_coverage_deficit_feature",
        "conceptual_type_incompatibility_feature",
        "conceptual_type_rarity_feature",
        "conceptual_relation_support_feature",
        "conceptual_pair_unseen_feature",
        "conceptual_pair_relation_unseen_feature",
        "conceptual_generation_novelty_feature",
        "conceptual_subject_relation_unseen_feature",
        "conceptual_object_relation_unseen_feature",
        "conceptual_entity_relation_unseen_feature",
        "conceptual_relation_role_support_feature",
        "conceptual_low_neighbor_overlap_feature",
    )

    def __init__(self, detector, rules_path=None):
        self.detector = detector
        self.graph = detector.temporal_model.model.graph
        self.rules = load_conceptual_rules(rules_path) if rules_path else []
        self.rules_by_bad_rule = defaultdict(list)
        for rule in self.rules:
            self.rules_by_bad_rule[rule.bad_rule].append(rule)
        self.type_rule_counts = defaultdict(int)
        self.relation_direction_counts = defaultdict(int)
        self.relation_max_type_count = defaultdict(int)
        self.entity_neighbors = defaultdict(set)
        self.pair_relations = defaultdict(set)
        self.subject_relation_counts = defaultdict(int)
        self.object_relation_counts = defaultdict(int)
        self.max_subject_relation_count = 1
        self.max_object_relation_count = 1
        self._build_type_relation_profile()

    @classmethod
    def empty_features(cls) -> Dict[str, float]:
        return {key: 0.0 for key in cls.FEATURE_KEYS}

    def _labels(self, node: int) -> Tuple[int, ...]:
        return tuple(int(label) for label in self.graph.node_to_labels.get(int(node), ()))

    def _build_type_relation_profile(self) -> None:
        for sub, relation, obj, _ in self.graph.fact_list:
            sub = int(sub)
            relation = int(relation)
            obj = int(obj)
            self.entity_neighbors[sub].add(obj)
            self.entity_neighbors[obj].add(sub)
            self.pair_relations[(sub, obj)].add(relation)
            self.subject_relation_counts[(sub, relation)] += 1
            self.object_relation_counts[(obj, relation)] += 1
            self._index_type_rule(int(sub), int(relation), int(obj), "out")
            self._index_type_rule(int(obj), int(relation), int(sub), "in")
        for key, count in self.type_rule_counts.items():
            relation_key = (key[1], key[3])
            if count > self.relation_max_type_count[relation_key]:
                self.relation_max_type_count[relation_key] = count
        self.max_subject_relation_count = max(list(self.subject_relation_counts.values()) or [1])
        self.max_object_relation_count = max(list(self.object_relation_counts.values()) or [1])

    def _index_type_rule(self, src: int, relation: int, dst: int, direction: str) -> None:
        for src_type in self._labels(src):
            for dst_type in self._labels(dst):
                if src_type == dst_type:
                    continue
                rule = (int(src_type), int(relation), int(dst_type), direction)
                self.type_rule_counts[rule] += 1
                self.relation_direction_counts[(int(relation), direction)] += 1

    def _target_rules(self, edge: Fact) -> List[Tuple[int, int, int, str]]:
        sub, relation, obj, _ = tuple(map(int, edge))
        result = []
        for direction, src, dst in (("out", sub, obj), ("in", obj, sub)):
            for src_type in self._labels(src):
                for dst_type in self._labels(dst):
                    if src_type == dst_type:
                        continue
                    rule = (int(src_type), int(relation), int(dst_type), direction)
                    if rule in self.rules_by_bad_rule:
                        result.append(rule)
        return result

    def matched_rules(self, edge: Fact) -> List[ConceptualErrorRule]:
        if not self.rules:
            return []
        sub, _, obj, _ = tuple(map(int, edge))
        if sub not in self.graph.node_list or obj not in self.graph.node_list:
            return []
        matched = []
        for bad_rule in self._target_rules(edge):
            matched.extend(self.rules_by_bad_rule.get(bad_rule, ()))
        by_id = {conceptual_rule_id(rule): rule for rule in matched}
        return list(by_id.values())

    def extract(self, edge: Fact) -> Dict[str, float]:
        broad_features = self._type_relation_features(edge)
        matched = self.matched_rules(edge)
        if not matched:
            features = self.empty_features()
            features.update(broad_features)
            return features
        weights = [float(rule.weight) for rule in matched]
        margins = [float(rule.counterpart_margin) for rule in matched]
        bad_support = [float(rule.bad_rule_normal_support) for rule in matched]
        coverage_deficit = [
            1.0 if rule.feature_type == "coverage_deficit" else 0.0
            for rule in matched
        ]
        weight_sum = float(sum(weights))
        expected = max(1, len(matched))
        features = {
            "conceptual_error_feature": float(np.clip(weight_sum / expected, 0.0, 1.0)),
            "conceptual_error_rule_count": float(len(matched)),
            "conceptual_error_weight_sum": weight_sum,
            "conceptual_error_max_weight": float(max(weights)),
            "conceptual_counterpart_margin_feature": float(np.clip(np.mean(margins), 0.0, 1.0)),
            "conceptual_bad_rule_support_feature": float(np.clip(np.mean(bad_support) / 100.0, 0.0, 1.0)),
            "conceptual_coverage_deficit_feature": float(np.clip(np.mean(coverage_deficit), 0.0, 1.0)),
        }
        features.update(broad_features)
        return features

    def _type_relation_features(self, edge: Fact) -> Dict[str, float]:
        sub, relation, obj, _ = tuple(map(int, edge))
        novelty = self._generation_novelty_features(sub, relation, obj)
        if sub not in self.graph.node_list or obj not in self.graph.node_list:
            features = {
                "conceptual_type_incompatibility_feature": 1.0,
                "conceptual_type_rarity_feature": 1.0,
                "conceptual_relation_support_feature": 0.0,
            }
            features.update(novelty)
            return features

        probabilities = []
        counts = []
        relation_supports = []
        for direction, src, dst in (("out", sub, obj), ("in", obj, sub)):
            relation_total = float(self.relation_direction_counts.get((int(relation), direction), 0))
            if relation_total <= 0:
                probabilities.append(0.0)
                counts.append(0.0)
                relation_supports.append(0.0)
                continue
            max_count = float(max(1, self.relation_max_type_count.get((int(relation), direction), 1)))
            for src_type in self._labels(src):
                for dst_type in self._labels(dst):
                    if src_type == dst_type:
                        continue
                    rule = (int(src_type), int(relation), int(dst_type), direction)
                    count = float(self.type_rule_counts.get(rule, 0))
                    probabilities.append(count / relation_total)
                    counts.append(count)
                    relation_supports.append(count / max_count)

        if not probabilities:
            features = {
                "conceptual_type_incompatibility_feature": 1.0,
                "conceptual_type_rarity_feature": 1.0,
                "conceptual_relation_support_feature": 0.0,
            }
            features.update(novelty)
            return features

        best_probability = max(probabilities)
        best_count = max(counts)
        best_support = max(relation_supports)
        incompatibility = 1.0 - min(1.0, best_support)
        max_type_rule_count = max(list(self.type_rule_counts.values()) or [1])
        rarity = 1.0 - min(1.0, np.log1p(best_count) / np.log1p(max_type_rule_count))
        features = {
            "conceptual_type_incompatibility_feature": float(np.clip(incompatibility, 0.0, 1.0)),
            "conceptual_type_rarity_feature": float(np.clip(rarity, 0.0, 1.0)),
            "conceptual_relation_support_feature": float(np.clip(best_probability, 0.0, 1.0)),
        }
        features.update(novelty)
        return features

    def _generation_novelty_features(self, sub: int, relation: int, obj: int) -> Dict[str, float]:
        pair_unseen = 1.0 if obj not in self.entity_neighbors.get(sub, set()) else 0.0
        pair_relation_unseen = 1.0 if relation not in self.pair_relations.get((sub, obj), set()) else 0.0
        novelty = max(pair_unseen, pair_relation_unseen)
        subject_relation_count = float(self.subject_relation_counts.get((sub, relation), 0))
        object_relation_count = float(self.object_relation_counts.get((obj, relation), 0))
        subject_relation_unseen = 1.0 if subject_relation_count <= 0 else 0.0
        object_relation_unseen = 1.0 if object_relation_count <= 0 else 0.0
        subject_support = np.log1p(subject_relation_count) / np.log1p(max(1, self.max_subject_relation_count))
        object_support = np.log1p(object_relation_count) / np.log1p(max(1, self.max_object_relation_count))
        role_support = 0.5 * (subject_support + object_support)
        subject_neighbors = self.entity_neighbors.get(sub, set())
        object_neighbors = self.entity_neighbors.get(obj, set())
        if subject_neighbors and object_neighbors:
            overlap = len(subject_neighbors & object_neighbors) / float(
                max(1.0, np.sqrt(len(subject_neighbors) * len(object_neighbors)))
            )
        else:
            overlap = 0.0
        low_overlap = 1.0 - min(1.0, overlap)
        return {
            "conceptual_pair_unseen_feature": float(pair_unseen),
            "conceptual_pair_relation_unseen_feature": float(pair_relation_unseen),
            "conceptual_generation_novelty_feature": float(novelty),
            "conceptual_subject_relation_unseen_feature": float(subject_relation_unseen),
            "conceptual_object_relation_unseen_feature": float(object_relation_unseen),
            "conceptual_entity_relation_unseen_feature": float(max(subject_relation_unseen, object_relation_unseen)),
            "conceptual_relation_role_support_feature": float(np.clip(role_support, 0.0, 1.0)),
            "conceptual_low_neighbor_overlap_feature": float(np.clip(low_overlap, 0.0, 1.0)),
        }
