import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from atomic_conflict_graph import AtomicRule, atomic_rule_key, normalize_atomic_rule


DEFAULT_GAP_BOUNDS = (0, 30, 90, 180, 365)


@dataclass(frozen=True)
class ContrastiveConflictRule:
    predecessor_rule: AtomicRule
    target_rule: AtomicRule
    gap_lower: int
    gap_upper: Optional[int]
    weight: float
    source: str = "anot_train_contrastive"
    conflict_type: str = "contrastive_temporal_atomic"
    scope: str = "atomic_gap"
    meta: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "predecessor_rule", normalize_atomic_rule(self.predecessor_rule))
        object.__setattr__(self, "target_rule", normalize_atomic_rule(self.target_rule))
        if self.gap_lower < 0:
            raise ValueError("gap_lower cannot be negative")
        if self.gap_upper is not None and self.gap_upper <= self.gap_lower:
            raise ValueError("gap_upper must be greater than gap_lower")


def gap_interval(delta: int, bounds=DEFAULT_GAP_BOUNDS) -> Tuple[int, Optional[int]]:
    if delta < 0:
        raise ValueError("delta cannot be negative")
    values = tuple(sorted(set(int(value) for value in bounds)))
    if not values or values[0] != 0:
        raise ValueError("gap bounds must start at 0")
    for lower, upper in zip(values, values[1:]):
        if lower <= delta < upper:
            return lower, upper
    return values[-1], None


def contrastive_rule_id(rule: ContrastiveConflictRule) -> str:
    upper = "inf" if rule.gap_upper is None else str(rule.gap_upper)
    return (
        f"contrastive|{atomic_rule_key(rule.predecessor_rule)}|"
        f"{atomic_rule_key(rule.target_rule)}|{rule.gap_lower}:{upper}"
    )


def rule_to_dict(rule: ContrastiveConflictRule) -> Dict:
    data = asdict(rule)
    data["predecessor_rule"] = list(rule.predecessor_rule)
    data["target_rule"] = list(rule.target_rule)
    return data


def write_contrastive_rules_json(path, rules: Sequence[ContrastiveConflictRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([rule_to_dict(rule) for rule in rules], indent=2, sort_keys=True))


def load_contrastive_rules(path) -> list:
    return [
        ContrastiveConflictRule(
            predecessor_rule=tuple(item["predecessor_rule"]),
            target_rule=tuple(item["target_rule"]),
            gap_lower=int(item["gap_lower"]),
            gap_upper=None if item.get("gap_upper") is None else int(item["gap_upper"]),
            weight=float(item["weight"]),
            source=str(item.get("source", "anot_train_contrastive")),
            conflict_type=str(item.get("conflict_type", "contrastive_temporal_atomic")),
            scope=str(item.get("scope", "atomic_gap")),
            meta={key: float(value) for key, value in item.get("meta", {}).items()},
        )
        for item in json.loads(Path(path).read_text())
    ]


def write_contrastive_rules_csv(path, rules: Sequence[ContrastiveConflictRule]) -> None:
    fields = [
        "rule_id", "predecessor_rule", "target_rule", "gap_lower", "gap_upper",
        "weight", "source", "train_mdl_gain", "train_anomaly_hits",
        "train_normal_hits", "train_anomaly_hit_rate", "train_normal_hit_rate",
        "train_anomaly_lift", "train_auc", "train_posterior_direction_probability",
        "train_rate_difference_lower", "train_rate_difference_upper",
        "valid_anomaly_hits", "valid_normal_hits", "valid_anomaly_hit_rate",
        "valid_normal_hit_rate", "valid_anomaly_lift", "valid_auc",
        "valid_posterior_direction_probability", "valid_rate_difference_lower",
        "valid_rate_difference_upper", "normalized_train_mdl_gain",
        "raw_valid_weight",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rule in rules:
            row = {
                "rule_id": contrastive_rule_id(rule),
                "predecessor_rule": atomic_rule_key(rule.predecessor_rule),
                "target_rule": atomic_rule_key(rule.target_rule),
                "gap_lower": rule.gap_lower,
                "gap_upper": "" if rule.gap_upper is None else rule.gap_upper,
                "weight": rule.weight,
                "source": rule.source,
            }
            for field_name in fields:
                if field_name not in row:
                    row[field_name] = rule.meta.get(field_name, "")
            writer.writerow(row)
