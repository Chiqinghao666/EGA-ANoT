from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, MutableMapping, Optional, Sequence, Tuple

import numpy as np


RuleEdge = Tuple[object, object]


@dataclass
class RuleEdgeStats:
    """Historical and recent support statistics for one temporal rule edge."""

    edge: RuleEdge
    history_spans: List[float] = field(default_factory=list)
    recent_window_size: int = 200
    support_h: int = 0
    support_r: int = 0
    conf_h: float = 0.0
    conf_r: float = 0.0
    last_supported_time: Optional[int] = None
    recent_events: deque = field(default_factory=deque)

    def __post_init__(self):
        self.history_spans = [abs(float(v)) for v in self.history_spans]
        self.support_h = len(self.history_spans)
        self.conf_h = self._smoothed_confidence(self.support_h)
        self._refresh_recent()

    def add_recent(self, spans: Iterable[float], current_time: int):
        for span in spans:
            self.recent_events.append((int(current_time), abs(float(span))))
        while len(self.recent_events) > self.recent_window_size:
            self.recent_events.popleft()
        self.last_supported_time = int(current_time)
        self._refresh_recent()

    def recent_spans(self) -> List[float]:
        return [span for _, span in self.recent_events]

    def _refresh_recent(self):
        self.support_r = len(self.recent_events)
        self.conf_r = self._smoothed_confidence(self.support_r)

    @staticmethod
    def _smoothed_confidence(support: int, prior: float = 10.0) -> float:
        return float(support) / float(support + prior) if support > 0 else 0.0


class RuleStatsTracker:
    """Tracks temporal rule-edge support without scanning the full rule graph per fact."""

    def __init__(self, temporal_model, recent_window_size: int = 200):
        self.temporal_model = temporal_model
        self.recent_window_size = recent_window_size
        self.stats: Dict[RuleEdge, RuleEdgeStats] = {}
        self._build_from_temporal_model()

    def _build_from_temporal_model(self):
        for edge, spans in self.temporal_model.rule_to_time.items():
            self.stats[edge] = RuleEdgeStats(
                edge=edge,
                history_spans=list(spans),
                recent_window_size=self.recent_window_size,
            )

    def ensure_edge(self, edge: RuleEdge) -> RuleEdgeStats:
        if edge not in self.stats:
            self.stats[edge] = RuleEdgeStats(edge=edge, recent_window_size=self.recent_window_size)
        return self.stats[edge]

    def get(self, edge: RuleEdge) -> Optional[RuleEdgeStats]:
        return self.stats.get(edge)

    def update_recent_from_proj(self, proj_rules: MutableMapping, current_time: int) -> List[RuleEdge]:
        """Update recent support using projected rule-edge spans returned by ANoT temporal scoring."""
        touched = []
        for edge, spans in proj_rules.items():
            if not isinstance(edge, tuple) or len(edge) != 2:
                continue
            if not spans:
                continue
            stats = self.ensure_edge(edge)
            stats.add_recent(spans, current_time)
            touched.append(edge)
        return touched


class RuleDriftMonitor:
    """Computes cached drift scores for temporal rule edges."""

    def __init__(
        self,
        stats_tracker: RuleStatsTracker,
        alpha: float = 0.4,
        beta: float = 0.4,
        gamma: float = 0.2,
        hist_bins: int = 10,
    ):
        self.stats_tracker = stats_tracker
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.hist_bins = hist_bins
        self._drift_cache: Dict[RuleEdge, Dict[str, float]] = {}

    def invalidate(self, edges: Iterable[RuleEdge]):
        for edge in edges:
            self._drift_cache.pop(edge, None)

    def compute(self, edge: RuleEdge) -> Dict[str, float]:
        if edge in self._drift_cache:
            return self._drift_cache[edge]

        stats = self.stats_tracker.get(edge)
        if stats is None:
            result = self._empty_result(edge)
            self._drift_cache[edge] = result
            return result

        conf_h = stats.conf_h
        conf_r = stats.conf_r if stats.support_r > 0 else conf_h
        confidence_shift = abs(conf_h - conf_r)
        timespan_shift = self._timespan_jsd(stats.history_spans, stats.recent_spans())
        support_drop = self._support_drop(stats.support_h, stats.support_r)
        drift_score = np.clip(
            self.alpha * confidence_shift + self.beta * timespan_shift + self.gamma * support_drop,
            0.0,
            1.0,
        )
        result = {
            "drift_score": float(drift_score),
            "support_h": float(stats.support_h),
            "support_r": float(stats.support_r),
            "conf_h": float(conf_h),
            "conf_r": float(conf_r),
            "confidence_shift": float(confidence_shift),
            "timespan_shift": float(timespan_shift),
            "support_drop": float(support_drop),
        }
        self._drift_cache[edge] = result
        return result

    def summarize(self, edges: Sequence[RuleEdge]) -> Dict[str, float]:
        if not edges:
            return {
                "matched_rule_edge_count": 0.0,
                "mean_drift": 0.0,
                "max_drift": 0.0,
                "mean_support_h": 0.0,
                "mean_support_r": 0.0,
            }
        rows = [self.compute(edge) for edge in edges]
        return {
            "matched_rule_edge_count": float(len(edges)),
            "mean_drift": float(np.mean([row["drift_score"] for row in rows])),
            "max_drift": float(np.max([row["drift_score"] for row in rows])),
            "mean_support_h": float(np.mean([row["support_h"] for row in rows])),
            "mean_support_r": float(np.mean([row["support_r"] for row in rows])),
        }

    def all_drift_scores(self) -> List[float]:
        return [self.compute(edge)["drift_score"] for edge in self.stats_tracker.stats.keys()]

    def _timespan_jsd(self, history: Sequence[float], recent: Sequence[float]) -> float:
        if not history or not recent:
            return 0.0
        values = np.array(list(history) + list(recent), dtype=float)
        if values.size == 0 or float(np.max(values)) == float(np.min(values)):
            return 0.0
        hist_range = (float(np.min(values)), float(np.max(values)))
        p, _ = np.histogram(history, bins=self.hist_bins, range=hist_range)
        q, _ = np.histogram(recent, bins=self.hist_bins, range=hist_range)
        return self._js_divergence(p.astype(float), q.astype(float))

    @staticmethod
    def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
        p = p + 1e-12
        q = q + 1e-12
        p = p / np.sum(p)
        q = q / np.sum(q)
        m = 0.5 * (p + q)
        kl_pm = np.sum(p * np.log2(p / m))
        kl_qm = np.sum(q * np.log2(q / m))
        return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))

    @staticmethod
    def _support_drop(support_h: int, support_r: int) -> float:
        if support_h <= 0:
            return 0.0
        if support_r <= 0:
            return 0.0
        expected_recent = min(float(support_h), 200.0)
        return float(np.clip(1.0 - (float(support_r) / expected_recent), 0.0, 1.0))

    @staticmethod
    def _empty_result(edge: RuleEdge) -> Dict[str, float]:
        return {
            "drift_score": 0.0,
            "support_h": 0.0,
            "support_r": 0.0,
            "conf_h": 0.0,
            "conf_r": 0.0,
            "confidence_shift": 0.0,
            "timespan_shift": 0.0,
            "support_drop": 0.0,
        }
