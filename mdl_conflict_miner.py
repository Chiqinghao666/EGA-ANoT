import csv
import json
from dataclasses import asdict, dataclass, field
from math import log2
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import gammaln


@dataclass(frozen=True)
class MDLConflictRule:
    conflict_relation: int
    target_relation: int
    weight: float
    conflict_type: str
    scope: str
    window: Optional[int]
    source: str = "mdl"
    meta: Dict[str, float] = field(default_factory=dict)


@dataclass
class MDLConflictMinerConfig:
    window: int = 180
    min_support: int = 20
    min_suppression: float = 0.05
    max_after_rate: float = 0.35
    max_rules: int = 200
    min_weight: float = 0.1


def length_binomial(n: int, k: int) -> float:
    if n <= 0 or k < 0 or k > n:
        return 0.0
    if k == 0 or k == n:
        return 0.0
    return float((gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / np.log(2))


def mdl_gain(n: int, k: int, num_relations: int, num_conflict_types: int = 1) -> float:
    if n <= 0:
        return float("-inf")
    model_cost = 2.0 * log2(max(int(num_relations), 2)) + log2(max(int(num_conflict_types), 1))
    error_cost = log2(max(int(n), 2)) + length_binomial(int(n), int(k))
    return float(n - (model_cost + error_cost))


class MDLConflictMiner:
    def __init__(self, temporal_model, config: Optional[MDLConflictMinerConfig] = None):
        self.temporal_model = temporal_model
        self.graph = temporal_model.model.graph
        self.config = config or MDLConflictMinerConfig()
        self.relations = self._relations()
        self._out_triples_cache: Dict[int, List[Tuple[int, int, int]]] = {}
        self._base_triggers_cache: Optional[List[Tuple[int, int, int]]] = None

    def _relations(self) -> List[int]:
        rels = set()
        for _, rel, _, direction in self.graph.triple_2_t:
            if direction == "out":
                rels.add(int(rel))
        return sorted(rels)

    def _out_triples_by_relation(self, relation: int) -> List[Tuple[int, int, int]]:
        relation = int(relation)
        if relation in self._out_triples_cache:
            return self._out_triples_cache[relation]
        triples = []
        for (sub, rel, obj, direction), times in self.graph.triple_2_t.items():
            if direction != "out" or int(rel) != relation:
                continue
            for time in times:
                triples.append((int(sub), int(obj), int(time)))
        self._out_triples_cache[relation] = triples
        return triples

    def _base_triggers(self) -> List[Tuple[int, int, int]]:
        if self._base_triggers_cache is not None:
            return self._base_triggers_cache
        triggers = []
        for relation in self.relations:
            triggers.extend(self._out_triples_by_relation(relation))
        self._base_triggers_cache = triggers
        return triggers

    def _has_target_after(self, sub: int, obj: int, target_relation: int, time: int) -> bool:
        times = self.graph.triple_2_t.get((sub, int(target_relation), obj, "out"), set())
        for target_time in times:
            target_time = int(target_time)
            if target_time <= time:
                continue
            if target_time - time <= self.config.window:
                return True
        return False

    def score_pair_candidate(self, conflict_relation: int, target_relation: int) -> Dict[str, float]:
        triggers = self._out_triples_by_relation(conflict_relation)
        support = len(triggers)
        violations = sum(
            1 for sub, obj, time in triggers if self._has_target_after(sub, obj, target_relation, time)
        )
        base_triggers = self._base_triggers()
        base_support = len(base_triggers)
        base_violations = sum(
            1 for sub, obj, time in base_triggers if self._has_target_after(sub, obj, target_relation, time)
        )
        after_rate = violations / float(max(support, 1))
        base_rate = base_violations / float(max(base_support, 1))
        suppression = base_rate - after_rate
        gain = mdl_gain(support, violations, max(len(self.relations), getattr(self.graph, "num_edge_labels", 1)))
        return {
            "support": float(support),
            "violations": float(violations),
            "after_rate": float(after_rate),
            "base_support": float(base_support),
            "base_violations": float(base_violations),
            "base_rate": float(base_rate),
            "suppression": float(suppression),
            "gain": float(gain),
        }

    def mine_pair_rules(self) -> List[MDLConflictRule]:
        candidates = []
        for conflict_relation in self.relations:
            for target_relation in self.relations:
                if int(conflict_relation) == int(target_relation):
                    continue
                stats = self.score_pair_candidate(conflict_relation, target_relation)
                if stats["support"] < self.config.min_support:
                    continue
                if stats["after_rate"] > self.config.max_after_rate:
                    continue
                if stats["suppression"] < self.config.min_suppression:
                    continue
                if stats["gain"] <= 0.0:
                    continue
                candidates.append((stats["gain"], conflict_relation, target_relation, stats))

        candidates.sort(reverse=True, key=lambda item: item[0])
        selected = candidates[: self.config.max_rules]
        max_raw_weight = max((gain / max(stats["support"], 1.0) for gain, _, _, stats in selected), default=1.0)
        rules = []
        for gain, conflict_relation, target_relation, stats in selected:
            raw_weight = gain / max(stats["support"], 1.0)
            weight = max(self.config.min_weight, min(1.0, raw_weight / max(max_raw_weight, 1e-12)))
            rules.append(
                MDLConflictRule(
                    conflict_relation=int(conflict_relation),
                    target_relation=int(target_relation),
                    weight=float(weight),
                    conflict_type="mdl_pair",
                    scope="pair",
                    window=int(self.config.window),
                    source="mdl",
                    meta={key: float(value) for key, value in stats.items()},
                )
            )
        return rules


def write_rules_json(path: Path, rules: Sequence[MDLConflictRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump([asdict(rule) for rule in rules], f, indent=2, sort_keys=True)


def write_rules_csv(path: Path, rules: Sequence[MDLConflictRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "conflict_relation",
        "target_relation",
        "weight",
        "conflict_type",
        "scope",
        "window",
        "source",
        "gain",
        "support",
        "violations",
        "after_rate",
        "base_rate",
        "suppression",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rule in rules:
            row = {
                "conflict_relation": rule.conflict_relation,
                "target_relation": rule.target_relation,
                "weight": rule.weight,
                "conflict_type": rule.conflict_type,
                "scope": rule.scope,
                "window": rule.window,
                "source": rule.source,
            }
            row.update({key: rule.meta.get(key, "") for key in fieldnames if key not in row})
            writer.writerow(row)
