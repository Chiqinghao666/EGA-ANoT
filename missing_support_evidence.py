from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from missing_support_rules import (
    MissingSupportRule,
    load_missing_support_rules,
    missing_support_rule_id,
)
from protocol_guard import guard_no_self_support


Fact = Tuple[int, int, int, int]


class MissingSupportEvidenceExtractor:
    FEATURE_KEYS = (
        "missing_support_feature",
        "missing_support_rule_count",
        "missing_support_weight_sum",
        "missing_support_max_weight",
        "missing_context_coverage",
        "missing_entity_history_feature",
        "missing_relation_prior_feature",
        "missing_temporal_support_feature",
        "missing_broad_support_feature",
        "missing_pair_history_feature",
        "missing_entity_relation_support_feature",
        "missing_recent_context_feature",
    )

    def __init__(self, detector, rules_path=None):
        self.detector = detector
        self.graph = detector.temporal_model.model.graph
        self.rules = load_missing_support_rules(rules_path) if rules_path else []
        self.rules_by_target = defaultdict(list)
        for rule in self.rules:
            self.rules_by_target[rule.target_rule].append(rule)
        self.pair_index = defaultdict(list)
        self.subject_index = defaultdict(list)
        self.object_index = defaultdict(list)
        self.pair_fact_index = defaultdict(list)
        self.subject_fact_index = defaultdict(list)
        self.object_fact_index = defaultdict(list)
        self.relation_prior = defaultdict(int)
        self.pair_history_index = defaultdict(list)
        self.entity_relation_index = defaultdict(list)
        self.entity_history_index = defaultdict(list)
        self.max_pair_history = 1
        self.max_entity_relation_history = 1
        self.max_entity_history = 1
        self._build_indexes()

    @classmethod
    def empty_features(cls) -> Dict[str, float]:
        return {key: 0.0 for key in cls.FEATURE_KEYS}

    def _labels(self, node: int) -> Tuple[int, ...]:
        return tuple(int(label) for label in self.graph.node_to_labels.get(int(node), ()))

    def _build_indexes(self) -> None:
        for sub, relation, obj, time in self.graph.fact_list:
            fact = (int(sub), int(relation), int(obj), int(time))
            self._index_event(int(sub), int(relation), int(obj), int(time), "out", fact)
            self._index_event(int(obj), int(relation), int(sub), int(time), "in", fact)
            self.pair_history_index[(int(sub), int(obj))].append(int(time))
            self.pair_history_index[(int(obj), int(sub))].append(int(time))
            self.entity_relation_index[(int(sub), int(relation))].append(int(time))
            self.entity_relation_index[(int(obj), int(relation))].append(int(time))
            self.entity_history_index[int(sub)].append(int(time))
            self.entity_history_index[int(obj)].append(int(time))
        self.max_pair_history = max([len(values) for values in self.pair_history_index.values()] or [1])
        self.max_entity_relation_history = max([len(values) for values in self.entity_relation_index.values()] or [1])
        self.max_entity_history = max([len(values) for values in self.entity_history_index.values()] or [1])

    def _index_event(
        self,
        src: int,
        relation: int,
        dst: int,
        time: int,
        direction: str,
        fact: Fact,
    ) -> None:
        src_labels = self._labels(src)
        dst_labels = self._labels(dst)
        for src_type in src_labels:
            for dst_type in dst_labels:
                if src_type == dst_type:
                    continue
                rule = (src_type, int(relation), dst_type, direction)
                self.pair_index[(src, dst, rule)].append(time)
                self.subject_index[(src, rule)].append(time)
                self.object_index[(dst, rule)].append(time)
                self.pair_fact_index[(src, dst, rule)].append(fact)
                self.subject_fact_index[(src, rule)].append(fact)
                self.object_fact_index[(dst, rule)].append(fact)
                self.relation_prior[rule] += 1
        self.relation_prior[(None, int(relation), None, direction)] += 1

    def _target_rules(self, edge: Fact) -> List[Tuple[int, int, int, str]]:
        sub, relation, obj, _ = tuple(map(int, edge))
        result = []
        for direction, src, dst in (("out", sub, obj), ("in", obj, sub)):
            for src_type in self._labels(src):
                for dst_type in self._labels(dst):
                    if src_type == dst_type:
                        continue
                    rule = (src_type, int(relation), dst_type, direction)
                    if rule in self.rules_by_target:
                        result.append(rule)
        return result

    def _candidate_context_times(self, edge: Fact, rule: MissingSupportRule) -> Sequence[int]:
        sub, _, obj, _ = tuple(map(int, edge))
        direction = rule.target_rule[3]
        src, dst = (sub, obj) if direction == "out" else (obj, sub)
        if rule.role == "pair":
            return self.pair_index.get((src, dst, rule.context_rule), ())
        if rule.role == "subject":
            return self.subject_index.get((src, rule.context_rule), ())
        if rule.role == "object":
            return self.object_index.get((dst, rule.context_rule), ())
        return ()

    def _candidate_context_facts(self, edge: Fact, rule: MissingSupportRule) -> Sequence[Fact]:
        sub, _, obj, _ = tuple(map(int, edge))
        direction = rule.target_rule[3]
        src, dst = (sub, obj) if direction == "out" else (obj, sub)
        if rule.role == "pair":
            return self.pair_fact_index.get((src, dst, rule.context_rule), ())
        if rule.role == "subject":
            return self.subject_fact_index.get((src, rule.context_rule), ())
        if rule.role == "object":
            return self.object_fact_index.get((dst, rule.context_rule), ())
        return ()

    def _leave_one_out_context_times(self, edge: Fact, rule: MissingSupportRule) -> List[int]:
        target = tuple(map(int, edge))
        context_facts = [
            tuple(map(int, fact))
            for fact in self._candidate_context_facts(target, rule)
            if tuple(map(int, fact)) != target
        ]
        guard_no_self_support(target, context_facts)
        return [int(fact[3]) for fact in context_facts]

    def _matches_gap(self, edge_time: int, context_times: Iterable[int], rule: MissingSupportRule) -> bool:
        for context_time in context_times:
            delta = int(edge_time) - int(context_time)
            if delta < rule.gap_lower:
                continue
            if rule.gap_upper is not None and delta >= rule.gap_upper:
                continue
            if delta >= 0:
                return True
        return False

    def extract(self, edge: Fact) -> Dict[str, float]:
        broad_features = self._broad_support_features(edge)
        if not self.rules:
            features = self.empty_features()
            features.update(broad_features)
            return features
        sub, relation, obj, time = tuple(map(int, edge))
        if sub not in self.graph.node_list or obj not in self.graph.node_list:
            features = self.empty_features()
            features.update(broad_features)
            return features
        target_rules = self._target_rules(edge)
        if not target_rules:
            features = self.empty_features()
            features.update(broad_features)
            return features

        candidate_rules = [
            rule
            for target_rule in target_rules
            for rule in self.rules_by_target.get(target_rule, ())
        ]
        if not candidate_rules:
            features = self.empty_features()
            features.update(broad_features)
            return features

        matched = []
        matched_roles = set()
        matched_relations = set()
        for rule in candidate_rules:
            context_times = self._leave_one_out_context_times(edge, rule)
            if not context_times:
                continue
            if self._matches_gap(time, context_times, rule):
                matched.append(rule)
                matched_roles.add(rule.role)
                matched_relations.add(rule.context_rule[1])

        if not matched:
            features = self.empty_features()
            features.update(broad_features)
            return features

        weights = [float(rule.weight) for rule in matched]
        weight_sum = float(sum(weights))
        max_weight = float(max(weights))
        expected = len(candidate_rules)
        coverage = len({missing_support_rule_id(rule) for rule in matched}) / float(max(1, expected))
        entity_history = 1.0 if {"subject", "object"} & matched_roles else 0.0
        relation_prior = min(1.0, len(matched_relations) / float(max(1, len(target_rules))))
        temporal_support = float(np.clip(max_weight, 0.0, 1.0))
        feature = float(np.clip(weight_sum / float(max(1, expected)), 0.0, 1.0))
        features = {
            "missing_support_feature": feature,
            "missing_support_rule_count": float(len(matched)),
            "missing_support_weight_sum": weight_sum,
            "missing_support_max_weight": max_weight,
            "missing_context_coverage": float(np.clip(coverage, 0.0, 1.0)),
            "missing_entity_history_feature": entity_history,
            "missing_relation_prior_feature": float(np.clip(relation_prior, 0.0, 1.0)),
            "missing_temporal_support_feature": temporal_support,
        }
        features.update(broad_features)
        return features

    def _prior_count(self, times: Sequence[int], edge_time: int, window: int = None) -> int:
        count = 0
        for candidate_time in times:
            delta = int(edge_time) - int(candidate_time)
            if delta < 0:
                continue
            if delta == 0:
                continue
            if window is not None and delta > window:
                continue
            count += 1
        return count

    def _normalized_count(self, count: int, max_count: int) -> float:
        return float(np.clip(np.log1p(count) / np.log1p(max(1, max_count)), 0.0, 1.0))

    def _broad_support_features(self, edge: Fact) -> Dict[str, float]:
        sub, relation, obj, time = tuple(map(int, edge))
        pair_count = self._prior_count(self.pair_history_index.get((sub, obj), ()), time)
        subject_relation_count = self._prior_count(self.entity_relation_index.get((sub, relation), ()), time)
        object_relation_count = self._prior_count(self.entity_relation_index.get((obj, relation), ()), time)
        subject_recent = self._prior_count(self.entity_history_index.get(sub, ()), time, window=200)
        object_recent = self._prior_count(self.entity_history_index.get(obj, ()), time, window=200)

        pair_feature = self._normalized_count(pair_count, self.max_pair_history)
        entity_relation_feature = self._normalized_count(
            subject_relation_count + object_relation_count,
            2 * self.max_entity_relation_history,
        )
        recent_context_feature = self._normalized_count(
            subject_recent + object_recent,
            2 * self.max_entity_history,
        )
        broad_support = float(np.clip(
            0.35 * pair_feature
            + 0.40 * entity_relation_feature
            + 0.25 * recent_context_feature,
            0.0,
            1.0,
        ))
        return {
            "missing_broad_support_feature": broad_support,
            "missing_pair_history_feature": float(pair_feature),
            "missing_entity_relation_support_feature": float(entity_relation_feature),
            "missing_recent_context_feature": float(recent_context_feature),
        }
