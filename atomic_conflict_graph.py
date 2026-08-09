import csv
import json
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from mdl_conflict_miner import mdl_gain


AtomicRule = Tuple[int, int, int, str]
AtomicEvent = Tuple[int, int, int]


def normalize_atomic_rule(rule) -> AtomicRule:
    if len(rule) != 4:
        raise ValueError(f"Atomic rule must have four fields, got {rule!r}")
    direction = str(rule[3])
    if direction not in ("out", "in"):
        raise ValueError(f"Unsupported atomic rule direction: {direction!r}")
    return (int(rule[0]), int(rule[1]), int(rule[2]), direction)


def atomic_rule_key(rule: AtomicRule) -> str:
    rule = normalize_atomic_rule(rule)
    return f"{rule[0]}:{rule[1]}:{rule[2]}:{rule[3]}"


def atomic_rule_context(rule: AtomicRule) -> Tuple[int, int, str]:
    rule = normalize_atomic_rule(rule)
    return (rule[0], rule[2], rule[3])


@dataclass(frozen=True)
class AtomicConflictRule:
    predecessor_rule: AtomicRule
    target_rule: AtomicRule
    weight: float
    window: Optional[int]
    conflict_type: str = "mdl_atomic"
    scope: str = "atomic_rule"
    source: str = "atomic_mdl"
    meta: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "predecessor_rule", normalize_atomic_rule(self.predecessor_rule))
        object.__setattr__(self, "target_rule", normalize_atomic_rule(self.target_rule))


@dataclass(frozen=True)
class AtomicConflictMinerConfig:
    window: int = 180
    min_support: int = 20
    min_suppression: float = 0.05
    max_after_rate: float = 0.35
    max_rules: int = 1000
    min_weight: float = 0.05


def atomic_conflict_rule_id(rule: AtomicConflictRule) -> str:
    window = "none" if rule.window is None else str(int(rule.window))
    return (
        f"atomic|{atomic_rule_key(rule.predecessor_rule)}|"
        f"{atomic_rule_key(rule.target_rule)}|{window}"
    )


def oriented_rule_events(graph, rule: AtomicRule) -> List[AtomicEvent]:
    rule = normalize_atomic_rule(rule)
    candidate = graph.candidates.get(rule, {})
    facts = candidate.get("facts", set())
    events = []
    for sub, _, obj, time in facts:
        if rule[3] == "out":
            events.append((int(sub), int(obj), int(time)))
        else:
            events.append((int(obj), int(sub), int(time)))
    return sorted(set(events))


def _rule_to_dict(rule: AtomicConflictRule) -> Dict:
    data = asdict(rule)
    data["predecessor_rule"] = list(rule.predecessor_rule)
    data["target_rule"] = list(rule.target_rule)
    return data


def write_atomic_conflict_rules_json(path, rules: Sequence[AtomicConflictRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([_rule_to_dict(rule) for rule in rules], indent=2, sort_keys=True))


def load_atomic_conflict_rules(path) -> List[AtomicConflictRule]:
    data = json.loads(Path(path).read_text())
    return [
        AtomicConflictRule(
            predecessor_rule=tuple(item["predecessor_rule"]),
            target_rule=tuple(item["target_rule"]),
            weight=float(item["weight"]),
            window=item.get("window"),
            conflict_type=str(item.get("conflict_type", "mdl_atomic")),
            scope=str(item.get("scope", "atomic_rule")),
            source=str(item.get("source", "atomic_mdl")),
            meta={key: float(value) for key, value in item.get("meta", {}).items()},
        )
        for item in data
    ]


def write_atomic_conflict_rules_csv(path, rules: Sequence[AtomicConflictRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rule_id",
        "predecessor_rule",
        "target_rule",
        "weight",
        "window",
        "source",
        "gain",
        "support",
        "violations",
        "after_rate",
        "base_support",
        "base_violations",
        "base_rate",
        "suppression",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rule in rules:
            row = {
                "rule_id": atomic_conflict_rule_id(rule),
                "predecessor_rule": atomic_rule_key(rule.predecessor_rule),
                "target_rule": atomic_rule_key(rule.target_rule),
                "weight": rule.weight,
                "window": rule.window,
                "source": rule.source,
            }
            for field_name in fields:
                if field_name not in row:
                    row[field_name] = rule.meta.get(field_name, "")
            writer.writerow(row)


class AtomicConflictMiner:
    def __init__(
        self,
        temporal_model,
        config: Optional[AtomicConflictMinerConfig] = None,
    ):
        self.temporal_model = temporal_model
        self.graph = temporal_model.model.graph
        self.config = config or AtomicConflictMinerConfig()
        if self.config.window <= 0:
            raise ValueError("window must be positive")
        if self.config.min_support <= 0:
            raise ValueError("min_support must be positive")
        if not 0.0 <= self.config.min_suppression <= 1.0:
            raise ValueError("min_suppression must be within [0, 1]")
        if not 0.0 <= self.config.max_after_rate <= 1.0:
            raise ValueError("max_after_rate must be within [0, 1]")
        if self.config.max_rules <= 0:
            raise ValueError("max_rules must be positive")
        if not 0.0 <= self.config.min_weight <= 1.0:
            raise ValueError("min_weight must be within [0, 1]")
        self.rules = sorted(
            {
                normalize_atomic_rule(rule)
                for rule in temporal_model.nodes
                if isinstance(rule, tuple) and len(rule) == 4
                and rule in self.graph.candidates
            }
        )
        self.rules_by_context: Dict[Tuple[int, int, str], List[AtomicRule]] = {}
        for rule in self.rules:
            self.rules_by_context.setdefault(atomic_rule_context(rule), []).append(rule)
        self._events = {
            rule: oriented_rule_events(self.graph, rule)
            for rule in self.rules
        }
        self._target_times: Dict[AtomicRule, Dict[Tuple[int, int], Tuple[int, ...]]] = {}
        self._context_events: Dict[Tuple[int, int, str], List[AtomicEvent]] = {}
        self._base_stats: Dict[AtomicRule, Tuple[int, int, float]] = {}

    def _times_by_pair(self, rule: AtomicRule) -> Dict[Tuple[int, int], Tuple[int, ...]]:
        if rule in self._target_times:
            return self._target_times[rule]
        result: Dict[Tuple[int, int], List[int]] = {}
        for sub, obj, time in self._events.get(rule, []):
            result.setdefault((sub, obj), []).append(time)
        frozen = {pair: tuple(sorted(set(times))) for pair, times in result.items()}
        self._target_times[rule] = frozen
        return frozen

    def _events_for_context(self, context: Tuple[int, int, str]) -> List[AtomicEvent]:
        if context in self._context_events:
            return self._context_events[context]
        events = [
            event
            for rule in self.rules_by_context.get(context, [])
            for event in self._events.get(rule, [])
        ]
        result = sorted(events)
        self._context_events[context] = result
        return result

    def _has_target_after(
        self,
        trigger: AtomicEvent,
        target_rule: AtomicRule,
    ) -> bool:
        sub, obj, time = trigger
        times = self._times_by_pair(target_rule).get((sub, obj), ())
        index = bisect_right(times, time)
        return bool(
            index < len(times)
            and times[index] - time <= self.config.window
        )

    def _base_statistics(self, target_rule: AtomicRule) -> Tuple[int, int, float]:
        if target_rule in self._base_stats:
            return self._base_stats[target_rule]
        base_triggers = self._events_for_context(atomic_rule_context(target_rule))
        base_support = len(base_triggers)
        base_violations = sum(
            self._has_target_after(event, target_rule)
            for event in base_triggers
        )
        base_rate = base_violations / float(max(base_support, 1))
        result = (base_support, base_violations, base_rate)
        self._base_stats[target_rule] = result
        return result

    def score_candidate(
        self,
        predecessor_rule: AtomicRule,
        target_rule: AtomicRule,
    ) -> Dict[str, float]:
        predecessor_rule = normalize_atomic_rule(predecessor_rule)
        target_rule = normalize_atomic_rule(target_rule)
        if atomic_rule_context(predecessor_rule) != atomic_rule_context(target_rule):
            raise ValueError("Atomic conflict candidates must share an exact context")
        triggers = self._events.get(predecessor_rule, [])
        support = len(triggers)
        violations = sum(self._has_target_after(event, target_rule) for event in triggers)
        base_support, base_violations, base_rate = self._base_statistics(target_rule)
        after_rate = violations / float(max(support, 1))
        return {
            "support": float(support),
            "violations": float(violations),
            "after_rate": float(after_rate),
            "base_support": float(base_support),
            "base_violations": float(base_violations),
            "base_rate": float(base_rate),
            "suppression": float(base_rate - after_rate),
            "gain": float(mdl_gain(support, violations, max(len(self.rules), 2))),
        }

    def mine(self, show_progress: bool = False) -> List[AtomicConflictRule]:
        candidates = []
        contexts = sorted(self.rules_by_context)
        if show_progress:
            from tqdm import tqdm

            contexts = tqdm(contexts, desc="atomic-mdl-contexts")
        for context in contexts:
            context_rules = self.rules_by_context[context]
            for predecessor_rule in context_rules:
                for target_rule in context_rules:
                    if predecessor_rule[1] == target_rule[1]:
                        continue
                    stats = self.score_candidate(predecessor_rule, target_rule)
                    if stats["support"] < self.config.min_support:
                        continue
                    if stats["after_rate"] > self.config.max_after_rate:
                        continue
                    if stats["suppression"] < self.config.min_suppression:
                        continue
                    if stats["gain"] <= 0.0:
                        continue
                    candidates.append((stats["gain"], predecessor_rule, target_rule, stats))
        candidates.sort(
            key=lambda item: (
                item[0],
                item[3]["suppression"],
                item[3]["support"],
                item[1],
                item[2],
            ),
            reverse=True,
        )
        selected = candidates[: self.config.max_rules]
        max_density = max(
            (gain / max(stats["support"], 1.0) for gain, _, _, stats in selected),
            default=1.0,
        )
        result = []
        for gain, predecessor_rule, target_rule, stats in selected:
            density = gain / max(stats["support"], 1.0)
            weight = max(
                self.config.min_weight,
                min(1.0, density / max(max_density, 1e-12)),
            )
            result.append(
                AtomicConflictRule(
                    predecessor_rule=predecessor_rule,
                    target_rule=target_rule,
                    weight=float(weight),
                    window=int(self.config.window),
                    meta={key: float(value) for key, value in stats.items()},
                )
            )
        return result
