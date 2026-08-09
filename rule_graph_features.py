from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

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
    pair_conflict_window: int = 90
    state_conflict_window: Optional[int] = None
    time_decay_lambda: float = 0.01
    max_conflict_evidence_per_rule: int = 25
    max_atomic_conflict_evidence_per_rule: int = 25
    enable_atomic_conflict: bool = False
    enable_contrastive_conflict: bool = False
    enable_missing_support: bool = False
    enable_conceptual_error: bool = False
    enable_missing_contrastive_support: bool = False


class RuleGraphEvidenceExtractor:
    """Extract deterministic rule-graph evidence features for one TKG fact."""

    FEATURE_KEYS = (
        "support_feature",
        "missing_precursor_feature",
        "temporal_gap_feature",
        "conflict_feature",
        "rule_successor_conflict_feature",
        "pair_relation_conflict_feature",
        "subject_state_conflict_feature",
        "explicit_conflict_feature",
        "rule_coverage_feature",
        "project_rule_count",
        "expected_precursor_count",
        "supported_precursor_count",
        "found_precursor_count",
        "checked_successor_count",
        "conflicting_successor_count",
        "pair_conflict_count",
        "state_conflict_count",
        "explicit_conflict_evidence_count",
        "explicit_conflict_weight_sum",
        "atomic_rule_conflict_feature",
        "atomic_rule_conflict_count",
        "atomic_rule_conflict_evidence_count",
        "atomic_rule_conflict_weight_sum",
        "contrastive_conflict_feature",
        "contrastive_conflict_count",
        "contrastive_conflict_weight_sum",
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
        "missing_contrastive_support_feature",
        "missing_contrastive_support_rule_count",
        "missing_contrastive_support_weight_sum",
        "missing_contrastive_support_max_weight",
        "missing_contrastive_context_coverage",
        "missing_contrastive_hard_negative_margin",
    )

    def __init__(
        self,
        detector,
        conflict_extractor=None,
        atomic_conflict_extractor=None,
        contrastive_conflict_extractor=None,
        missing_support_extractor=None,
        conceptual_error_extractor=None,
        missing_contrastive_support_extractor=None,
    ):
        self.detector = detector
        self.temporal_model = detector.temporal_model
        self.graph = detector.temporal_model.model.graph
        self.conflict_extractor = conflict_extractor
        self.atomic_conflict_extractor = atomic_conflict_extractor
        self.contrastive_conflict_extractor = contrastive_conflict_extractor
        self.missing_support_extractor = missing_support_extractor
        self.conceptual_error_extractor = conceptual_error_extractor
        self.missing_contrastive_support_extractor = missing_contrastive_support_extractor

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
        explicit_conflict_features = self._explicit_conflict_features(edge, config)
        atomic_conflict_features = self._atomic_conflict_features(edge, config)
        contrastive_conflict_features = self._contrastive_conflict_features(edge, config)
        missing_support_features = self._missing_support_features(edge, config)
        conceptual_error_features = self._conceptual_error_features(edge, config)
        missing_contrastive_features = self._missing_contrastive_support_features(edge, config)

        features = {
            "support_feature": float(np.clip(support_feature, 0.0, 1.0)),
            "missing_precursor_feature": float(np.clip(missing_precursor_feature, 0.0, 1.0)),
            "temporal_gap_feature": float(np.clip(temporal_gap_feature, 0.0, 1.0)),
            "conflict_feature": float(np.clip(conflict_feature, 0.0, 1.0)),
            "rule_successor_conflict_feature": float(np.clip(conflict_feature, 0.0, 1.0)),
            "rule_coverage_feature": float(np.clip(project_rule_count / float(config.max_evidence_rules or 1), 0.0, 1.0)),
            "project_rule_count": float(project_rule_count),
            "expected_precursor_count": float(expected_count),
            "supported_precursor_count": float(supported_count),
            "found_precursor_count": float(found_count),
            "checked_successor_count": float(conflict_stats["checked_count"]),
            "conflicting_successor_count": float(conflict_stats["conflict_count"]),
        }
        features.update(explicit_conflict_features)
        features.update(atomic_conflict_features)
        features.update(contrastive_conflict_features)
        features.update(missing_support_features)
        features.update(conceptual_error_features)
        features.update(missing_contrastive_features)
        return features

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

    def _explicit_conflict_features(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        if self.conflict_extractor is None:
            return {
                "pair_relation_conflict_feature": 0.0,
                "subject_state_conflict_feature": 0.0,
                "explicit_conflict_feature": 0.0,
                "pair_conflict_count": 0.0,
                "state_conflict_count": 0.0,
                "explicit_conflict_evidence_count": 0.0,
                "explicit_conflict_weight_sum": 0.0,
            }
        from conflict_evidence import ConflictEvidenceConfig

        conflict_config = ConflictEvidenceConfig(
            pair_window=config.pair_conflict_window,
            state_window=config.state_conflict_window,
            time_decay_lambda=config.time_decay_lambda,
            max_evidence_per_rule=config.max_conflict_evidence_per_rule,
        )
        return self.conflict_extractor.extract(edge, conflict_config)

    def _atomic_conflict_features(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        if self.atomic_conflict_extractor is None or not config.enable_atomic_conflict:
            return {
                "atomic_rule_conflict_feature": 0.0,
                "atomic_rule_conflict_count": 0.0,
                "atomic_rule_conflict_evidence_count": 0.0,
                "atomic_rule_conflict_weight_sum": 0.0,
            }
        from atomic_conflict_evidence import AtomicConflictEvidenceConfig

        return self.atomic_conflict_extractor.extract(
            edge,
            AtomicConflictEvidenceConfig(
                time_decay_lambda=config.time_decay_lambda,
                max_evidence_per_rule=config.max_atomic_conflict_evidence_per_rule,
            ),
        )

    def _contrastive_conflict_features(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        if self.contrastive_conflict_extractor is None or not config.enable_contrastive_conflict:
            return {
                "contrastive_conflict_feature": 0.0,
                "contrastive_conflict_count": 0.0,
                "contrastive_conflict_weight_sum": 0.0,
            }
        return self.contrastive_conflict_extractor.extract(edge)

    def _missing_support_features(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        if self.missing_support_extractor is None or not config.enable_missing_support:
            return {
                "missing_support_feature": 0.0,
                "missing_support_rule_count": 0.0,
                "missing_support_weight_sum": 0.0,
                "missing_support_max_weight": 0.0,
                "missing_context_coverage": 0.0,
                "missing_entity_history_feature": 0.0,
                "missing_relation_prior_feature": 0.0,
                "missing_temporal_support_feature": 0.0,
                "missing_broad_support_feature": 0.0,
                "missing_pair_history_feature": 0.0,
                "missing_entity_relation_support_feature": 0.0,
                "missing_recent_context_feature": 0.0,
            }
        return self.missing_support_extractor.extract(edge)

    def _conceptual_error_features(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        if self.conceptual_error_extractor is None or not config.enable_conceptual_error:
            return {
                "conceptual_error_feature": 0.0,
                "conceptual_error_rule_count": 0.0,
                "conceptual_error_weight_sum": 0.0,
                "conceptual_error_max_weight": 0.0,
                "conceptual_counterpart_margin_feature": 0.0,
                "conceptual_bad_rule_support_feature": 0.0,
                "conceptual_coverage_deficit_feature": 0.0,
                "conceptual_type_incompatibility_feature": 0.0,
                "conceptual_type_rarity_feature": 0.0,
                "conceptual_relation_support_feature": 0.0,
                "conceptual_pair_unseen_feature": 0.0,
                "conceptual_pair_relation_unseen_feature": 0.0,
                "conceptual_generation_novelty_feature": 0.0,
                "conceptual_subject_relation_unseen_feature": 0.0,
                "conceptual_object_relation_unseen_feature": 0.0,
                "conceptual_entity_relation_unseen_feature": 0.0,
                "conceptual_relation_role_support_feature": 0.0,
                "conceptual_low_neighbor_overlap_feature": 0.0,
            }
        return self.conceptual_error_extractor.extract(edge)

    def _missing_contrastive_support_features(self, edge: Fact, config: EvidenceConfig) -> Dict[str, float]:
        if self.missing_contrastive_support_extractor is None or not config.enable_missing_contrastive_support:
            return {
                "missing_contrastive_support_feature": 0.0,
                "missing_contrastive_support_rule_count": 0.0,
                "missing_contrastive_support_weight_sum": 0.0,
                "missing_contrastive_support_max_weight": 0.0,
                "missing_contrastive_context_coverage": 0.0,
                "missing_contrastive_hard_negative_margin": 0.0,
            }
        return self.missing_contrastive_support_extractor.extract(edge)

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
