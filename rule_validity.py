from typing import Dict, Iterable, List, Tuple

import numpy as np


RuleEdge = Tuple[object, object]


class RuleValidityScorer:
    """Converts rule drift and recency into a current validity weight."""

    def __init__(
        self,
        stats_tracker,
        drift_monitor,
        decay_lambda: float = 0.001,
        min_validity: float = 0.05,
    ):
        self.stats_tracker = stats_tracker
        self.drift_monitor = drift_monitor
        self.decay_lambda = decay_lambda
        self.min_validity = min_validity
        self._cache: Dict[Tuple[RuleEdge, int], Dict[str, float]] = {}

    def invalidate(self, edges: Iterable[RuleEdge]):
        edge_set = set(edges)
        if not edge_set:
            return
        self._cache = {key: value for key, value in self._cache.items() if key[0] not in edge_set}

    def score(self, edge: RuleEdge, current_time: int) -> Dict[str, float]:
        key = (edge, int(current_time))
        if key in self._cache:
            return self._cache[key]

        stats = self.stats_tracker.get(edge)
        drift = self.drift_monitor.compute(edge)
        if stats is None:
            result = {
                "validity": 1.0,
                "confidence": 1.0,
                "age": 0.0,
                **drift,
            }
            self._cache[key] = result
            return result

        confidence = stats.conf_r if stats.support_r > 0 else stats.conf_h
        age = 0.0
        if stats.last_supported_time is not None:
            age = max(0.0, float(current_time) - float(stats.last_supported_time))
        recency = float(np.exp(-self.decay_lambda * age))
        validity = confidence * recency * (1.0 - drift["drift_score"])
        if stats.support_h > 0:
            validity = max(self.min_validity, validity)
        validity = float(np.clip(validity, 0.0, 1.0))
        result = {
            "validity": validity,
            "confidence": float(confidence),
            "age": float(age),
            **drift,
        }
        self._cache[key] = result
        return result

    def context(self, edges: List[RuleEdge], current_time: int) -> Dict[str, object]:
        if not edges:
            return {
                "drift_context": 0.0,
                "mean_validity": 1.0,
                "min_validity": 1.0,
                "max_drift": 0.0,
                "matched_rule_edge_ids": [],
                "rule_edge_details": [],
            }
        details = []
        for edge in edges:
            row = self.score(edge, current_time)
            item = dict(row)
            item["edge"] = repr(edge)
            details.append(item)
        validities = [row["validity"] for row in details]
        drifts = [row["drift_score"] for row in details]
        mean_validity = float(np.mean(validities)) if validities else 1.0
        return {
            "drift_context": float(np.clip(1.0 - mean_validity, 0.0, 1.0)),
            "mean_validity": mean_validity,
            "min_validity": float(np.min(validities)) if validities else 1.0,
            "max_drift": float(np.max(drifts)) if drifts else 0.0,
            "matched_rule_edge_ids": [repr(edge) for edge in edges],
            "rule_edge_details": details,
        }
