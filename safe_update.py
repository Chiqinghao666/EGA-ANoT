from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class SafeUpdateDecision:
    decision: str
    risk: float
    static_score: float
    temporal_score: float
    drift_context: float
    reason: str


class SafeUpdateRouter:
    """Routes facts to update, reject, or quarantine based on anomaly and drift risk."""

    def __init__(
        self,
        tau_low: float = 0.60,
        tau_high: float = 0.80,
        static_weight: float = 0.35,
        temporal_weight: float = 0.45,
        drift_weight: float = 0.20,
    ):
        if tau_low >= tau_high:
            raise ValueError("tau_low must be smaller than tau_high")
        self.tau_low = tau_low
        self.tau_high = tau_high
        total = static_weight + temporal_weight + drift_weight
        if total <= 0:
            raise ValueError("At least one risk weight must be positive")
        self.static_weight = static_weight / total
        self.temporal_weight = temporal_weight / total
        self.drift_weight = drift_weight / total

    def route(self, static_score: float, temporal_score: float, drift_context: float) -> SafeUpdateDecision:
        static_score = float(np.clip(static_score, 0.0, 1.0))
        temporal_score = float(np.clip(temporal_score, 0.0, 1.0))
        drift_context = float(np.clip(drift_context, 0.0, 1.0))
        risk = (
            self.static_weight * static_score
            + self.temporal_weight * temporal_score
            + self.drift_weight * drift_context
        )
        if risk < self.tau_low:
            decision = "update"
            reason = "low_risk"
        elif risk > self.tau_high:
            decision = "reject"
            reason = "high_risk"
        else:
            decision = "quarantine"
            reason = "uncertain_risk"
        return SafeUpdateDecision(
            decision=decision,
            risk=float(risk),
            static_score=static_score,
            temporal_score=temporal_score,
            drift_context=drift_context,
            reason=reason,
        )

    def as_dict(self) -> Dict[str, float]:
        return {
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "static_weight": self.static_weight,
            "temporal_weight": self.temporal_weight,
            "drift_weight": self.drift_weight,
        }
