from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np


Rule = Tuple[int, int, int, str]
Fact = Tuple[int, int, int, int]


@dataclass
class EvidenceConfig:
    hop: int
    span: int
    temporal_span: int
    and_or: str
    max_rule: int = 10000
    max_evidence_rules: int = 50
    max_common_entities: int = 50


class RuleGraphEvidenceExtractor:
    """Extract deterministic rule-graph evidence features for one TKG fact."""

    FEATURE_KEYS = (
        "support_feature",
        "missing_precursor_feature",
        "temporal_gap_feature",
        "conflict_feature",
        "rule_coverage_feature",
        "project_rule_count",
        "expected_precursor_count",
        "supported_precursor_count",
        "found_precursor_count",
        "checked_successor_count",
        "conflicting_successor_count",
    )

    def __init__(self, detector):
        self.detector = detector
        self.temporal_model = detector.temporal_model
        self.graph = detector.temporal_model.model.graph

    def extract(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        sub, pred, obj, time = tuple(map(int, edge))
        if sub not in self.graph.node_list or obj not in self.graph.node_list:
            return self._empty_features()

        projected = self._project_rules(sub, pred, obj, time, config)
        precursor_stats = self._precursor_stats(sub, obj, time, projected, config)
        conflict_stats = self._successor_conflict_stats(sub, obj, time, projected, config)

        project_rule_count = sum(len(rules) for rules in projected.values())
        expected_count = precursor_stats["expected_count"]
        supported_count = precursor_stats["supported_count"]
        found_count = precursor_stats["found_count"]

        support_feature = self._safe_ratio(supported_count, expected_count)
        missing_precursor_feature = 0.0 if expected_count == 0 else 1.0 - support_feature
        temporal_gap_feature = precursor_stats["gap_feature"]
        conflict_feature = self._safe_ratio(
            conflict_stats["conflict_count"],
            conflict_stats["checked_count"],
        )

        return {
            "support_feature": float(np.clip(support_feature, 0.0, 1.0)),
            "missing_precursor_feature": float(np.clip(missing_precursor_feature, 0.0, 1.0)),
            "temporal_gap_feature": float(np.clip(temporal_gap_feature, 0.0, 1.0)),
            "conflict_feature": float(np.clip(conflict_feature, 0.0, 1.0)),
            "rule_coverage_feature": float(np.clip(project_rule_count / float(config.max_evidence_rules or 1), 0.0, 1.0)),
            "project_rule_count": float(project_rule_count),
            "expected_precursor_count": float(expected_count),
            "supported_precursor_count": float(supported_count),
            "found_precursor_count": float(found_count),
            "checked_successor_count": float(conflict_stats["checked_count"]),
            "conflicting_successor_count": float(conflict_stats["conflict_count"]),
        }

    def _project_rules(self, sub: int, pred: int, obj: int, time: int, config: EvidenceConfig) -> Dict[str, List[Rule]]:
        out_rules = self._fast_project_one_direction(sub, pred, obj, time, config)
        in_rules = self._fast_project_one_direction(obj, pred, sub, time, config)
        return {
            "out": self._rank_rules(out_rules)[: config.max_evidence_rules],
            "in": self._rank_rules(in_rules)[: config.max_evidence_rules],
        }

    def _fast_project_one_direction(self, node: int, pred: int, node_2: int, time: int, config: EvidenceConfig) -> Set[Rule]:
        rules: Set[Rule] = set()
        for label in self.graph.labels(node):
            rules.update(self.temporal_model.model.subject_to_rules.get(label, set()))

        projected = set()
        for rule in rules:
            if rule[1] != pred or rule not in self.temporal_model.nodes:
                continue
            typed_nodes = self.graph.nodes_with_type(rule[2], False)
            if node_2 not in typed_nodes:
                continue
            if self._has_time_signal(node, node_2, time, config):
                projected.add(rule)
        return projected

    def _has_time_signal(self, node: int, node_2: int, time: int, config: EvidenceConfig) -> bool:
        time_list_1 = [abs(int(t) - int(time)) for t in self.graph.e_2_t_list.get(node, {}).keys()]
        time_list_2 = [abs(int(t) - int(time)) for t in self.graph.e_2_t_list.get(node_2, {}).keys()]
        signal_1 = len(time_list_1) > 0 and min(time_list_1) < config.span
        signal_2 = len(time_list_2) > 0 and min(time_list_2) < config.span
        if config.and_or == "and":
            return signal_1 and signal_2
        return signal_1 or signal_2

    def _rank_rules(self, rules: Iterable[Rule]) -> List[Rule]:
        existing = [rule for rule in rules if rule in self.temporal_model.nodes]
        return sorted(
            existing,
            reverse=True,
            key=lambda rule: len(self.graph.candidates[rule]["ca_to_size"])
            if rule in self.graph.candidates
            else 0,
        )

    def _precursor_stats(self, sub: int, obj: int, time: int, projected: Dict[str, List[Rule]], config: EvidenceConfig) -> Dict[str, float]:
        expected_count = 0
        supported_count = 0
        found_count = 0
        gap_scores: List[float] = []

        for direction, target_rules in projected.items():
            node_1, node_2 = (sub, obj) if direction == "out" else (obj, sub)
            for target_rule in target_rules:
                pre_rules = self.temporal_model.aft_to_pre.get(target_rule, [])
                for pre_rule in list(pre_rules)[: config.max_evidence_rules]:
                    expected_count += 1
                    if self._is_single_rule(pre_rule):
                        result = self._single_precursor_evidence(
                            node_1,
                            node_2,
                            time,
                            direction,
                            pre_rule,
                            target_rule,
                            config,
                        )
                    elif self._is_rule_pair(pre_rule):
                        result = self._pair_precursor_evidence(
                            node_1,
                            node_2,
                            time,
                            pre_rule,
                            target_rule,
                            config,
                        )
                    else:
                        continue

                    if result["found"]:
                        found_count += 1
                        gap_scores.append(result["gap_score"])
                    if result["supported"]:
                        supported_count += 1

        gap_feature = float(np.mean(gap_scores)) if gap_scores else (1.0 if expected_count > 0 else 0.0)
        return {
            "expected_count": float(expected_count),
            "supported_count": float(supported_count),
            "found_count": float(found_count),
            "gap_feature": float(np.clip(gap_feature, 0.0, 1.0)),
        }

    def _single_precursor_evidence(
        self,
        node_1: int,
        node_2: int,
        time: int,
        direction: str,
        pre_rule: Rule,
        target_rule: Rule,
        config: EvidenceConfig,
    ) -> Dict[str, float]:
        fact_keys = [
            (node_1, pre_rule[1], node_2, direction),
            (node_1, pre_rule[1], node_2, pre_rule[-1]),
        ]
        prior_times: List[int] = []
        for fact_key in fact_keys:
            if fact_key in self.graph.triple_2_t:
                prior_times.extend([int(t) for t in self.graph.triple_2_t[fact_key] if int(t) <= time])
        prior_times = sorted(set(prior_times))
        if not prior_times:
            return {"found": 0.0, "supported": 0.0, "gap_score": 1.0}

        closest_time = prior_times[-1]
        delta = max(0, time - closest_time)
        supported = 1.0 if delta <= config.temporal_span else 0.0
        gap_score = self._gap_deviation(delta, self.temporal_model.rule_to_time.get((pre_rule, target_rule), []))
        if not supported:
            gap_score = max(gap_score, 1.0)
        return {"found": 1.0, "supported": supported, "gap_score": gap_score}

    def _pair_precursor_evidence(
        self,
        node_1: int,
        node_2: int,
        time: int,
        pre_rule_pair: Tuple[Rule, Rule],
        target_rule: Rule,
        config: EvidenceConfig,
    ) -> Dict[str, float]:
        rule_1, rule_2 = pre_rule_pair
        candidates = [
            (self.graph.er_2_e_t.get((node_1, rule_1[1]), {}), self.graph.er_2_e_t.get((node_2, rule_2[1]), {})),
            (self.graph.er_2_e_t.get((node_1, rule_2[1]), {}), self.graph.er_2_e_t.get((node_2, rule_1[1]), {})),
        ]
        best_delta = None
        for left, right in candidates:
            if not left or not right:
                continue
            common_entities = list(set(left.keys()) & set(right.keys()))[: config.max_common_entities]
            for common in common_entities:
                left_prior = [int(t) for t in left[common] if int(t) <= time]
                right_prior = [int(t) for t in right[common] if int(t) <= time]
                if not left_prior or not right_prior:
                    continue
                delta = max(time - max(left_prior), time - max(right_prior))
                if best_delta is None or delta < best_delta:
                    best_delta = delta

        if best_delta is None:
            return {"found": 0.0, "supported": 0.0, "gap_score": 1.0}

        supported = 1.0 if best_delta <= config.temporal_span else 0.0
        gap_score = self._gap_deviation(
            best_delta,
            self.temporal_model.rule_to_time.get((pre_rule_pair, target_rule), []),
        )
        if not supported:
            gap_score = max(gap_score, 1.0)
        return {"found": 1.0, "supported": supported, "gap_score": gap_score}

    def _successor_conflict_stats(self, sub: int, obj: int, time: int, projected: Dict[str, List[Rule]], config: EvidenceConfig) -> Dict[str, float]:
        checked_count = 0
        conflict_count = 0
        for direction, target_rules in projected.items():
            node_1, node_2 = (sub, obj) if direction == "out" else (obj, sub)
            for target_rule in target_rules:
                aft_rules = self.temporal_model.pre_to_aft.get(target_rule, [])
                for aft_rule in list(aft_rules)[: config.max_evidence_rules]:
                    if not self._is_single_rule(aft_rule):
                        continue
                    checked_count += 1
                    keys = [
                        (node_1, aft_rule[1], node_2, direction),
                        (node_1, aft_rule[1], node_2, aft_rule[-1]),
                    ]
                    prior_successor_exists = False
                    for key in keys:
                        if key in self.graph.triple_2_t:
                            if any(int(t) < time for t in self.graph.triple_2_t[key]):
                                prior_successor_exists = True
                                break
                    if prior_successor_exists:
                        conflict_count += 1
        return {"checked_count": float(checked_count), "conflict_count": float(conflict_count)}

    def _gap_deviation(self, delta: int, history: Sequence[int]) -> float:
        if not history:
            return 0.5
        values = np.array([abs(float(v)) for v in history], dtype=float)
        if values.size == 0:
            return 0.5
        median = float(np.median(values))
        q1, q3 = np.percentile(values, [25, 75])
        iqr = max(float(q3 - q1), 1.0)
        distance = abs(float(delta) - median)
        if distance <= iqr:
            return 0.0
        return float(np.clip((distance - iqr) / (3.0 * iqr), 0.0, 1.0))

    def _empty_features(self) -> Dict[str, float]:
        return {key: 0.0 for key in self.FEATURE_KEYS}

    def _safe_ratio(self, numerator: float, denominator: float) -> float:
        if denominator <= 0:
            return 0.0
        return float(numerator) / float(denominator)

    def _is_single_rule(self, rule) -> bool:
        return isinstance(rule, tuple) and len(rule) == 4

    def _is_rule_pair(self, rule) -> bool:
        return isinstance(rule, tuple) and len(rule) == 2 and all(self._is_single_rule(item) for item in rule)
