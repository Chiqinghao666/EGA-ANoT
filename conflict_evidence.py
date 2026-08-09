import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np


Fact = Tuple[int, int, int, int]


@dataclass(frozen=True)
class ConflictRule:
    conflict_relation: int
    target_relation: int
    weight: float
    conflict_type: str
    scope: str
    window: Optional[int] = None
    source: str = "manual"


@dataclass(frozen=True)
class ConflictRuleEvidence:
    rule_id: str
    rule: ConflictRule
    evidence_count: int
    weight_sum: float
    max_weight: float
    deltas: Tuple[int, ...]
    weights: Tuple[float, ...]


@dataclass
class ConflictEvidenceConfig:
    pair_window: int = 90
    state_window: Optional[int] = None
    time_decay_lambda: float = 0.01
    max_evidence_per_rule: int = 25


ICEWS14S_CONFLICT_RULES = (
    ConflictRule(23, 1, 0.7, "soft", "pair", 90),
    ConflictRule(23, 12, 0.7, "soft", "pair", 90),
    ConflictRule(23, 13, 0.6, "soft", "pair", 90),
    ConflictRule(58, 1, 0.8, "soft", "pair", 90),
    ConflictRule(58, 12, 0.8, "soft", "pair", 90),
    ConflictRule(11, 1, 0.9, "soft", "pair", 90),
    ConflictRule(11, 12, 0.9, "soft", "pair", 90),
    ConflictRule(52, 40, 0.8, "soft", "pair", 180),
    ConflictRule(52, 64, 0.8, "soft", "pair", 180),
    ConflictRule(43, 40, 0.7, "soft", "pair", 180),
    ConflictRule(46, 16, 0.9, "soft", "pair", 180),
    ConflictRule(46, 17, 0.9, "soft", "pair", 180),
    ConflictRule(95, 12, 1.0, "soft", "pair", 180),
    ConflictRule(95, 17, 0.9, "soft", "pair", 180),
)


YAGO_CONFLICT_RULES = (
    ConflictRule(7, 1, 1.0, "terminal", "subject_state", None),
    ConflictRule(7, 2, 1.0, "terminal", "subject_state", None),
    ConflictRule(7, 4, 1.0, "terminal", "subject_state", None),
    ConflictRule(7, 8, 0.8, "terminal", "subject_state", None),
    ConflictRule(7, 9, 0.7, "terminal", "subject_state", None),
)


CONFLICT_RULES_BY_DATASET = {
    "ICEWS14s": ICEWS14S_CONFLICT_RULES,
    "YAGO": YAGO_CONFLICT_RULES,
}


def conflict_rule_id(rule: ConflictRule) -> str:
    window = "none" if rule.window is None else str(int(rule.window))
    return "|".join(
        (
            str(rule.source),
            str(rule.scope),
            str(int(rule.conflict_relation)),
            str(int(rule.target_relation)),
            window,
            str(rule.conflict_type),
        )
    )


def load_conflict_rules(path) -> List[ConflictRule]:
    path = Path(path)
    data = json.loads(path.read_text())
    rules = []
    for item in data:
        rules.append(
            ConflictRule(
                conflict_relation=int(item["conflict_relation"]),
                target_relation=int(item["target_relation"]),
                weight=float(item["weight"]),
                conflict_type=str(item.get("conflict_type", "mdl_pair")),
                scope=str(item["scope"]),
                window=item.get("window"),
                source=str(item.get("source", "mdl")),
            )
        )
    return rules


class ConflictEvidenceExtractor:
    FEATURE_KEYS = (
        "pair_relation_conflict_feature",
        "subject_state_conflict_feature",
        "explicit_conflict_feature",
        "pair_conflict_count",
        "state_conflict_count",
        "explicit_conflict_evidence_count",
        "explicit_conflict_weight_sum",
    )

    def __init__(self, detector, dataset: str, rules_path=None, include_manual: bool = True):
        self.detector = detector
        self.temporal_model = detector.temporal_model
        self.graph = detector.temporal_model.model.graph
        self.dataset = dataset
        rules = []
        if include_manual:
            rules.extend(CONFLICT_RULES_BY_DATASET.get(dataset, ()))
        if rules_path:
            rules.extend(load_conflict_rules(rules_path))
        self.rules = list(rules)
        self.rules_by_target = self._index_by_target(self.rules)

    def extract(self, edge: Fact, config: ConflictEvidenceConfig) -> Dict[str, float]:
        evidence = self.match_rule_evidence(edge, config)
        if not evidence:
            return self._empty_features()

        pair_weights = [
            weight
            for item in evidence
            if item.rule.scope == "pair"
            for weight in item.weights
        ]
        state_weights = [
            weight
            for item in evidence
            if item.rule.scope == "subject_state"
            for weight in item.weights
        ]

        pair_score = self._aggregate(pair_weights)
        state_score = self._aggregate(state_weights)
        all_weights = pair_weights + state_weights

        return {
            "pair_relation_conflict_feature": float(np.clip(pair_score, 0.0, 1.0)),
            "subject_state_conflict_feature": float(np.clip(state_score, 0.0, 1.0)),
            "explicit_conflict_feature": float(np.clip(self._aggregate(all_weights), 0.0, 1.0)),
            "pair_conflict_count": float(len(pair_weights)),
            "state_conflict_count": float(len(state_weights)),
            "explicit_conflict_evidence_count": float(len(all_weights)),
            "explicit_conflict_weight_sum": float(sum(all_weights)),
        }

    def match_rule_evidence(
        self,
        edge: Fact,
        config: ConflictEvidenceConfig,
    ) -> List[ConflictRuleEvidence]:
        sub, pred, obj, time = tuple(map(int, edge))
        target_rules = self.rules_by_target.get(pred, [])
        evidence: List[ConflictRuleEvidence] = []
        for rule in target_rules:
            if rule.scope == "pair":
                matches = self._pair_conflict_matches(sub, obj, time, rule, config)
            elif rule.scope == "subject_state":
                matches = self._subject_state_conflict_matches(sub, time, rule, config)
            else:
                continue
            if not matches:
                continue
            deltas = tuple(delta for delta, _ in matches)
            weights = tuple(weight for _, weight in matches)
            evidence.append(
                ConflictRuleEvidence(
                    rule_id=conflict_rule_id(rule),
                    rule=rule,
                    evidence_count=len(matches),
                    weight_sum=float(sum(weights)),
                    max_weight=float(max(weights)),
                    deltas=deltas,
                    weights=weights,
                )
            )
        return evidence

    def _pair_conflict_matches(
        self,
        sub: int,
        obj: int,
        time: int,
        rule: ConflictRule,
        config: ConflictEvidenceConfig,
    ) -> List[Tuple[int, float]]:
        window = rule.window if rule.window is not None else config.pair_window
        keys = [
            (sub, rule.conflict_relation, obj, "out"),
            (obj, rule.conflict_relation, sub, "in"),
        ]
        matches: List[Tuple[int, float]] = []
        seen_conflict_times = set()
        for key in keys:
            for conflict_time in sorted(self.graph.triple_2_t.get(key, set()), reverse=True):
                conflict_time = int(conflict_time)
                if conflict_time >= time:
                    continue
                if conflict_time in seen_conflict_times:
                    continue
                delta = int(time) - conflict_time
                if window is not None and delta > window:
                    continue
                seen_conflict_times.add(conflict_time)
                matches.append((delta, self._weight(rule, delta, config)))
                if len(matches) >= config.max_evidence_per_rule:
                    return matches
        return matches

    def _subject_state_conflict_matches(
        self,
        sub: int,
        time: int,
        rule: ConflictRule,
        config: ConflictEvidenceConfig,
    ) -> List[Tuple[int, float]]:
        entity_map: Mapping[int, Iterable[int]] = self.graph.er_2_e_t.get((sub, rule.conflict_relation), {})
        matches: List[Tuple[int, float]] = []
        for _, times in entity_map.items():
            for conflict_time in sorted(times, reverse=True):
                conflict_time = int(conflict_time)
                if conflict_time >= time:
                    continue
                delta = int(time) - conflict_time
                window = rule.window if rule.window is not None else config.state_window
                if window is not None and delta > window:
                    continue
                matches.append((delta, self._weight(rule, delta, config)))
                if len(matches) >= config.max_evidence_per_rule:
                    return matches
        return matches

    def _weight(self, rule: ConflictRule, delta: int, config: ConflictEvidenceConfig) -> float:
        if rule.conflict_type == "terminal":
            return float(rule.weight)
        return float(rule.weight) * float(np.exp(-config.time_decay_lambda * max(0, delta)))

    def _aggregate(self, weights: Iterable[float]) -> float:
        total = float(sum(weights))
        if total <= 0.0:
            return 0.0
        return float(1.0 - np.exp(-total))

    def _empty_features(self) -> Dict[str, float]:
        return {key: 0.0 for key in self.FEATURE_KEYS}

    def _index_by_target(self, rules: Iterable[ConflictRule]) -> Dict[int, List[ConflictRule]]:
        result: Dict[int, List[ConflictRule]] = {}
        for rule in rules:
            result.setdefault(rule.target_relation, []).append(rule)
        return result
