from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from missing_support_evidence import MissingSupportEvidenceExtractor
from missing_support_rules import MissingSupportRule, missing_support_rule_id


Fact = Tuple[int, int, int, int]


class MissingContrastiveSupportEvidenceExtractor(MissingSupportEvidenceExtractor):
    FEATURE_KEYS = (
        "missing_contrastive_support_feature",
        "missing_contrastive_support_rule_count",
        "missing_contrastive_support_weight_sum",
        "missing_contrastive_support_max_weight",
        "missing_contrastive_context_coverage",
        "missing_contrastive_hard_negative_margin",
    )

    @classmethod
    def empty_features(cls) -> Dict[str, float]:
        return {key: 0.0 for key in cls.FEATURE_KEYS}

    def _matches_gap(self, edge_time: int, context_times: Iterable[int], rule: MissingSupportRule, target: Fact = None) -> bool:
        target_time = None if target is None else int(target[3])
        for context_time in context_times:
            context_time = int(context_time)
            if target_time is not None and context_time == target_time:
                continue
            delta = int(edge_time) - context_time
            if delta < rule.gap_lower:
                continue
            if rule.gap_upper is not None and delta >= rule.gap_upper:
                continue
            if delta >= 0:
                return True
        return False

    def matched_rules(self, edge: Fact) -> List[MissingSupportRule]:
        if not self.rules:
            return []
        sub, relation, obj, time = tuple(map(int, edge))
        if sub not in self.graph.node_list or obj not in self.graph.node_list:
            return []
        target_rules = self._target_rules(edge)
        if not target_rules:
            return []
        candidate_rules = [
            rule
            for target_rule in target_rules
            for rule in self.rules_by_target.get(target_rule, ())
        ]
        matched = []
        for rule in candidate_rules:
            context_times = self._leave_one_out_context_times(edge, rule)
            if context_times and self._matches_gap(time, context_times, rule, target=edge):
                matched.append(rule)
        by_id = {missing_support_rule_id(rule): rule for rule in matched}
        return list(by_id.values())

    def extract(self, edge: Fact) -> Dict[str, float]:
        matched = self.matched_rules(edge)
        if not matched:
            return self.empty_features()
        weights = [float(rule.weight) for rule in matched]
        margins = [float(rule.meta.get("valid_rate_difference_lower", rule.meta.get("train_rate_difference", 0.0))) for rule in matched]
        expected = max(1, len(matched))
        weight_sum = float(sum(weights))
        return {
            "missing_contrastive_support_feature": float(np.clip(weight_sum / expected, 0.0, 1.0)),
            "missing_contrastive_support_rule_count": float(len(matched)),
            "missing_contrastive_support_weight_sum": weight_sum,
            "missing_contrastive_support_max_weight": float(max(weights)),
            "missing_contrastive_context_coverage": float(np.clip(len({missing_support_rule_id(rule) for rule in matched}) / expected, 0.0, 1.0)),
            "missing_contrastive_hard_negative_margin": float(np.clip(np.mean(margins), 0.0, 1.0)),
        }
