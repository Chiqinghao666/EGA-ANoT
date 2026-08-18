import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from atomic_conflict_graph import AtomicRule, normalize_atomic_rule
from missing_support_rules import (
    MissingSupportRule,
    bucket_gap,
    missing_support_rule_id,
)


Fact = Tuple[int, int, int, int]
Event = Tuple[int, int, int, int, str]
ContextKey = Tuple[str, AtomicRule, int, Optional[int]]
PatternKey = Tuple[str, AtomicRule, AtomicRule, int, Optional[int]]


@dataclass(frozen=True)
class MissingSupportMiningConfig:
    gap_bounds: Tuple[int, ...] = (0, 30, 90, 150, 365)
    max_context_gap: int = 365
    max_context_events_per_role: int = 25
    min_support: int = 10
    min_context_count: int = 20
    min_lift: float = 1.10
    max_rules: int = 3000
    min_weight: float = 0.05
    max_weight: float = 1.0

    def __post_init__(self):
        bounds = tuple(sorted(set(int(value) for value in self.gap_bounds)))
        if bounds != tuple(self.gap_bounds) or not bounds or bounds[0] != 0:
            raise ValueError("gap_bounds must be sorted, unique, and start at 0")
        if self.max_context_gap <= 0:
            raise ValueError("max_context_gap must be positive")
        if self.max_context_events_per_role <= 0:
            raise ValueError("max_context_events_per_role must be positive")
        if self.min_support <= 0 or self.min_context_count <= 0:
            raise ValueError("minimum counts must be positive")
        if self.min_lift < 1.0:
            raise ValueError("min_lift must be at least 1.0")
        if self.max_rules <= 0:
            raise ValueError("max_rules must be positive")
        if not 0.0 <= self.min_weight <= self.max_weight:
            raise ValueError("min_weight must be within [0, max_weight]")


class TrainFactSupportMiner:
    def __init__(self, temporal_model, config: MissingSupportMiningConfig):
        self.temporal_model = temporal_model
        self.graph = temporal_model.model.graph
        self.config = config
        self.atomic_rules = {
            normalize_atomic_rule(rule)
            for rule in temporal_model.nodes
            if isinstance(rule, tuple) and len(rule) == 4
        }
        self.events = self._oriented_train_events()
        self.pair_history: Dict[Tuple[int, int, str], List[Event]] = defaultdict(list)
        self.subject_history: Dict[Tuple[int, str], List[Event]] = defaultdict(list)
        self.object_history: Dict[Tuple[int, str], List[Event]] = defaultdict(list)
        for event in self.events:
            src, rel, dst, time, direction = event
            self.pair_history[(src, dst, direction)].append(event)
            self.subject_history[(src, direction)].append(event)
            self.object_history[(dst, direction)].append(event)
        for mapping in (self.pair_history, self.subject_history, self.object_history):
            for key, values in mapping.items():
                mapping[key] = sorted(values, key=lambda item: item[3])
        self.history_times = {
            id(values): tuple(int(event[3]) for event in values)
            for mapping in (self.pair_history, self.subject_history, self.object_history)
            for values in mapping.values()
        }

    def _labels(self, node: int) -> Tuple[int, ...]:
        return tuple(int(label) for label in self.graph.node_to_labels.get(int(node), ()))

    def _oriented_train_events(self) -> List[Event]:
        events = []
        for sub, relation, obj, time in self.graph.fact_list:
            events.append((int(sub), int(relation), int(obj), int(time), "out"))
            events.append((int(obj), int(relation), int(sub), int(time), "in"))
        return sorted(events, key=lambda item: item[3])

    def _target_rules(self, event: Event) -> List[AtomicRule]:
        src, relation, dst, _, direction = event
        result = []
        for src_type in self._labels(src):
            for dst_type in self._labels(dst):
                if src_type == dst_type:
                    continue
                rule = (src_type, int(relation), dst_type, direction)
                if rule in self.atomic_rules:
                    result.append(rule)
        return result

    def _context_rules(self, event: Event) -> List[AtomicRule]:
        return self._target_rules(event)

    def _recent_events(self, values: Sequence[Event], current_time: int) -> List[Event]:
        if not values:
            return []
        lower = int(current_time) - self.config.max_context_gap
        times = self.history_times[id(values)]
        start = bisect_left(times, lower)
        end = bisect_left(times, int(current_time))
        return values[max(start, end - self.config.max_context_events_per_role) : end]

    def _context_patterns(self, target: Event) -> List[ContextKey]:
        src, _, dst, time, direction = target
        candidates = [
            ("pair", self.pair_history.get((src, dst, direction), ())),
            ("subject", self.subject_history.get((src, direction), ())),
            ("object", self.object_history.get((dst, direction), ())),
        ]
        patterns = set()
        for role, history in candidates:
            for context_event in self._recent_events(history, time):
                delta = int(time) - int(context_event[3])
                if delta <= 0:
                    continue
                lower, upper = bucket_gap(delta, self.config.gap_bounds)
                for context_rule in self._context_rules(context_event):
                    patterns.add((role, context_rule, lower, upper))
        return sorted(patterns)

    def mine(self, show_progress: bool = True) -> Tuple[List[MissingSupportRule], Dict]:
        target_counts = Counter()
        context_counts = Counter()
        joint_counts = Counter()
        total_targets = 0
        iterator: Iterable[Event] = self.events
        if show_progress:
            from tqdm import tqdm

            iterator = tqdm(self.events, desc="missing-support-train-patterns")
        for event in iterator:
            target_rules = self._target_rules(event)
            if not target_rules:
                continue
            contexts = self._context_patterns(event)
            if not contexts:
                continue
            total_targets += len(target_rules)
            for target_rule in target_rules:
                target_counts[target_rule] += 1
            for context in contexts:
                context_counts[context] += 1
                role, context_rule, lower, upper = context
                for target_rule in target_rules:
                    joint_counts[(role, context_rule, target_rule, lower, upper)] += 1

        candidates = []
        audit_rows = []
        for pattern, joint_count in joint_counts.items():
            role, context_rule, target_rule, lower, upper = pattern
            context_key = (role, context_rule, lower, upper)
            context_count = context_counts[context_key]
            target_count = target_counts[target_rule]
            if joint_count < self.config.min_support:
                continue
            if context_count < self.config.min_context_count:
                continue
            confidence = joint_count / float(context_count)
            base_rate = target_count / float(max(1, total_targets))
            lift = confidence / max(base_rate, 1e-12)
            if lift < self.config.min_lift:
                continue
            coverage = joint_count / float(max(1, target_count))
            score = math.log2(max(lift, 1.0)) * math.sqrt(joint_count) * max(coverage, 1e-12)
            weight = min(self.config.max_weight, max(self.config.min_weight, score))
            meta = {
                "train_joint_count": float(joint_count),
                "train_context_count": float(context_count),
                "train_target_count": float(target_count),
                "train_total_targets": float(total_targets),
                "train_confidence": float(confidence),
                "train_base_rate": float(base_rate),
                "train_lift": float(lift),
                "train_coverage": float(coverage),
                "train_score": float(score),
            }
            rule = MissingSupportRule(
                context_rule=context_rule,
                target_rule=target_rule,
                role=role,
                gap_lower=lower,
                gap_upper=upper,
                weight=float(weight),
                meta=meta,
            )
            candidates.append(rule)
            audit_rows.append((rule, score, joint_count, lift, confidence))
        candidates.sort(
            key=lambda rule: (
                rule.meta["train_score"],
                rule.meta["train_joint_count"],
                rule.meta["train_lift"],
                missing_support_rule_id(rule),
            ),
            reverse=True,
        )
        selected = candidates[: self.config.max_rules]
        return selected, {
            "config": asdict(self.config),
            "protocol": {
                "rule_source": "train_facts_only",
                "uses_test_facts": False,
                "uses_valid_facts": False,
                "uses_synthetic_train_labels": False,
                "threshold_source": "valid_only_in_evaluation",
                "final_metric_source": "test_only_in_evaluation",
            },
            "train_oriented_events": len(self.events),
            "train_total_targets": int(total_targets),
            "target_rules": len(target_counts),
            "context_patterns": len(context_counts),
            "joint_patterns": len(joint_counts),
            "eligible_rules": len(candidates),
            "selected_rules": len(selected),
            "top_rules": [
                {
                    "rule_id": missing_support_rule_id(rule),
                    "role": rule.role,
                    "context_rule": list(rule.context_rule),
                    "target_rule": list(rule.target_rule),
                    "gap_lower": rule.gap_lower,
                    "gap_upper": rule.gap_upper,
                    "weight": rule.weight,
                    **rule.meta,
                }
                for rule in selected[:20]
            ],
        }


def mine_missing_support_rules(
    temporal_model,
    config: MissingSupportMiningConfig,
    show_progress: bool = True,
) -> Tuple[List[MissingSupportRule], Dict]:
    return TrainFactSupportMiner(temporal_model, config).mine(show_progress=show_progress)


def write_missing_support_report(path, report: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
