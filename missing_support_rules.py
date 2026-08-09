import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from atomic_conflict_graph import AtomicRule, atomic_rule_key, normalize_atomic_rule
from contrastive_conflict_rules import DEFAULT_GAP_BOUNDS, gap_interval


SUPPORTED_ROLES = {"pair", "subject", "object"}


@dataclass(frozen=True)
class MissingSupportRule:
    context_rule: AtomicRule
    target_rule: AtomicRule
    role: str
    gap_lower: int
    gap_upper: Optional[int]
    weight: float
    source: str = "train_facts_only"
    scope: str = "missing_support"
    meta: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "context_rule", normalize_atomic_rule(self.context_rule))
        object.__setattr__(self, "target_rule", normalize_atomic_rule(self.target_rule))
        if self.role not in SUPPORTED_ROLES:
            raise ValueError(f"Unsupported missing support role: {self.role!r}")
        if self.gap_lower < 0:
            raise ValueError("gap_lower cannot be negative")
        if self.gap_upper is not None and self.gap_upper <= self.gap_lower:
            raise ValueError("gap_upper must be greater than gap_lower")
        if self.weight < 0.0:
            raise ValueError("weight cannot be negative")


def missing_support_rule_id(rule: MissingSupportRule) -> str:
    upper = "inf" if rule.gap_upper is None else str(int(rule.gap_upper))
    return (
        f"missing_support|{rule.role}|{atomic_rule_key(rule.context_rule)}|"
        f"{atomic_rule_key(rule.target_rule)}|{int(rule.gap_lower)}:{upper}"
    )


def rule_to_dict(rule: MissingSupportRule) -> Dict:
    data = asdict(rule)
    data["context_rule"] = list(rule.context_rule)
    data["target_rule"] = list(rule.target_rule)
    return data


def write_missing_support_rules_json(path, rules: Sequence[MissingSupportRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([rule_to_dict(rule) for rule in rules], indent=2, sort_keys=True))


def load_missing_support_rules(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    return [
        MissingSupportRule(
            context_rule=tuple(item["context_rule"]),
            target_rule=tuple(item["target_rule"]),
            role=str(item["role"]),
            gap_lower=int(item["gap_lower"]),
            gap_upper=None if item.get("gap_upper") is None else int(item["gap_upper"]),
            weight=float(item["weight"]),
            source=str(item.get("source", "train_facts_only")),
            scope=str(item.get("scope", "missing_support")),
            meta={key: float(value) for key, value in item.get("meta", {}).items()},
        )
        for item in json.loads(path.read_text())
    ]


def write_missing_support_rules_csv(path, rules: Sequence[MissingSupportRule]) -> None:
    fields = [
        "rule_id",
        "role",
        "context_rule",
        "target_rule",
        "gap_lower",
        "gap_upper",
        "weight",
        "source",
        "train_joint_count",
        "train_context_count",
        "train_target_count",
        "train_total_targets",
        "train_confidence",
        "train_base_rate",
        "train_lift",
        "train_coverage",
        "train_score",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rule in rules:
            row = {
                "rule_id": missing_support_rule_id(rule),
                "role": rule.role,
                "context_rule": atomic_rule_key(rule.context_rule),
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


def parse_gap_bounds(value) -> Tuple[int, ...]:
    bounds = tuple(int(item) for item in str(value).split(",") if item.strip())
    values = tuple(sorted(set(bounds)))
    if values != bounds or not values or values[0] != 0:
        raise ValueError("gap bounds must be sorted, unique, and start at 0")
    return values


def bucket_gap(delta: int, bounds=DEFAULT_GAP_BOUNDS) -> Tuple[int, Optional[int]]:
    return gap_interval(int(delta), bounds)
