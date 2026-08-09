import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from atomic_conflict_graph import AtomicRule, atomic_rule_key, normalize_atomic_rule


CONFLICT_AXES = {"subject_type_corruption", "object_type_corruption", "relation_corruption"}
FEATURE_TYPES = {"type_relation_incompatibility", "coverage_deficit"}


@dataclass(frozen=True)
class ConceptualErrorRule:
    bad_rule: AtomicRule
    normal_counterparts: Tuple[AtomicRule, ...]
    conflict_axis: str
    feature_type: str
    counterpart_support: int
    bad_rule_normal_support: int
    counterpart_margin: float
    weight: float
    source: str = "train_conceptual_perturbation"
    scope: str = "conceptual_atomic"
    meta: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "bad_rule", normalize_atomic_rule(self.bad_rule))
        object.__setattr__(
            self,
            "normal_counterparts",
            tuple(normalize_atomic_rule(rule) for rule in self.normal_counterparts),
        )
        if self.conflict_axis not in CONFLICT_AXES:
            raise ValueError(f"unsupported conceptual conflict axis: {self.conflict_axis!r}")
        if self.feature_type not in FEATURE_TYPES:
            raise ValueError(f"unsupported conceptual feature type: {self.feature_type!r}")
        if self.counterpart_support < 0 or self.bad_rule_normal_support < 0:
            raise ValueError("support counts cannot be negative")
        if self.weight < 0.0:
            raise ValueError("weight cannot be negative")
        clean_meta = {str(key): float(value) for key, value in self.meta.items()}
        object.__setattr__(self, "meta", clean_meta)


def conceptual_rule_id(rule: ConceptualErrorRule) -> str:
    counterparts = ",".join(atomic_rule_key(item) for item in rule.normal_counterparts)
    return (
        f"conceptual|{rule.conflict_axis}|{rule.feature_type}|"
        f"{atomic_rule_key(rule.bad_rule)}|{counterparts}"
    )


def rule_to_dict(rule: ConceptualErrorRule) -> Dict:
    data = asdict(rule)
    data["bad_rule"] = list(rule.bad_rule)
    data["normal_counterparts"] = [list(item) for item in rule.normal_counterparts]
    return data


def write_conceptual_rules_json(path, rules: Sequence[ConceptualErrorRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([rule_to_dict(rule) for rule in rules], indent=2, sort_keys=True))


def load_conceptual_rules(path) -> List[ConceptualErrorRule]:
    path = Path(path)
    if not path.exists():
        return []
    return [
        ConceptualErrorRule(
            bad_rule=tuple(item["bad_rule"]),
            normal_counterparts=tuple(tuple(rule) for rule in item.get("normal_counterparts", ())),
            conflict_axis=str(item["conflict_axis"]),
            feature_type=str(item.get("feature_type", "type_relation_incompatibility")),
            counterpart_support=int(item.get("counterpart_support", 0)),
            bad_rule_normal_support=int(item.get("bad_rule_normal_support", 0)),
            counterpart_margin=float(item.get("counterpart_margin", 0.0)),
            weight=float(item["weight"]),
            source=str(item.get("source", "train_conceptual_perturbation")),
            scope=str(item.get("scope", "conceptual_atomic")),
            meta={key: float(value) for key, value in item.get("meta", {}).items()},
        )
        for item in json.loads(path.read_text())
    ]


def write_conceptual_rules_csv(path, rules: Sequence[ConceptualErrorRule]) -> None:
    fields = [
        "rule_id",
        "bad_rule",
        "normal_counterparts",
        "conflict_axis",
        "feature_type",
        "counterpart_support",
        "bad_rule_normal_support",
        "counterpart_margin",
        "weight",
        "source",
        "train_anomaly_hits",
        "train_normal_hits",
        "train_lift",
        "train_auc",
        "train_mdl_gain",
        "valid_anomaly_hits",
        "valid_normal_hits",
        "valid_lift",
        "valid_auc",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rule in rules:
            row = {
                "rule_id": conceptual_rule_id(rule),
                "bad_rule": atomic_rule_key(rule.bad_rule),
                "normal_counterparts": ";".join(atomic_rule_key(item) for item in rule.normal_counterparts),
                "conflict_axis": rule.conflict_axis,
                "feature_type": rule.feature_type,
                "counterpart_support": rule.counterpart_support,
                "bad_rule_normal_support": rule.bad_rule_normal_support,
                "counterpart_margin": rule.counterpart_margin,
                "weight": rule.weight,
                "source": rule.source,
            }
            for field in fields:
                if field not in row:
                    row[field] = rule.meta.get(field, "")
            writer.writerow(row)
