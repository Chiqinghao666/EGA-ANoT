from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from cargo_agentic.io_utils import stable_hash


VALID_SOURCES = {"symbolic", "contrastive", "conceptual", "missing_support", "llm", "reflection"}
VALID_SCOPES = {"relation_pair", "atomic_rule", "atomic_gap", "conceptual_atomic", "missing_support"}
VALID_POLARITIES = {"conflict", "support", "uncertain"}
VALID_TEMPORAL_DIRECTIONS = {
    "precedent_before_target",
    "target_before_precedent",
    "bidirectional",
}
VALID_BINDING_TYPES = {
    "same_subject",
    "same_object",
    "same_pair",
    "shared_entity",
    "custom",
}


def _require_choice(name: str, value: str, choices: set) -> str:
    value = str(value)
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}, got {value!r}")
    return value


def _fact(value) -> List[int]:
    if len(value) != 4:
        raise ValueError(f"fact must have four integer fields, got {value!r}")
    return [int(item) for item in value]


@dataclass(frozen=True)
class CargoCandidate:
    candidate_id: str
    dataset: str
    dataset_hash: str
    source: str
    scope: str
    polarity: str
    precedent_rule: Any
    target_rule: Any
    temporal_direction: str
    binding_type: str
    binding: Dict[str, Any]
    gap_lower: Optional[int]
    gap_upper: Optional[int]
    confidence_prior: Optional[float]
    reason: str
    proposer_trace_id: str
    prompt_version: Optional[str]
    rule_version: str = "cargo_v1"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        _require_choice("source", self.source, VALID_SOURCES)
        _require_choice("scope", self.scope, VALID_SCOPES)
        _require_choice("polarity", self.polarity, VALID_POLARITIES)
        _require_choice(
            "temporal_direction",
            self.temporal_direction,
            VALID_TEMPORAL_DIRECTIONS,
        )
        _require_choice("binding_type", self.binding_type, VALID_BINDING_TYPES)
        if self.gap_lower is not None and int(self.gap_lower) < 0:
            raise ValueError("gap_lower cannot be negative")
        if (
            self.gap_upper is not None
            and self.gap_lower is not None
            and int(self.gap_upper) <= int(self.gap_lower)
        ):
            raise ValueError("gap_upper must be greater than gap_lower")

    @staticmethod
    def make_id(
        dataset: str,
        source: str,
        scope: str,
        precedent_rule,
        target_rule,
        binding_type: str,
        gap_lower=None,
        gap_upper=None,
    ) -> str:
        payload = {
            "dataset": dataset,
            "source": source,
            "scope": scope,
            "precedent_rule": precedent_rule,
            "target_rule": target_rule,
            "binding_type": binding_type,
            "gap_lower": gap_lower,
            "gap_upper": gap_upper,
        }
        return "cargo|" + stable_hash(payload)[:24]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CargoCandidate":
        return cls(**dict(data))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CargoEvidence:
    candidate_id: str
    split: str
    label: int
    target_fact: List[int]
    historical_fact: List[int]
    matched_rule: Any
    binding_match: bool
    time_gap: int
    evidence_weight: float
    source_scope: str
    sample_id: str = ""
    evidence_id: str = ""

    def __post_init__(self):
        if self.split not in {"train", "valid", "test"}:
            raise ValueError("split must be train, valid, or test")
        if int(self.label) not in (0, 1):
            raise ValueError("label must be 0 or 1")
        _fact(self.target_fact)
        _fact(self.historical_fact)
        if int(self.time_gap) < 0:
            raise ValueError("time_gap cannot be negative")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CargoEvidence":
        return cls(**dict(data))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CargoEvidenceSummary:
    candidate_id: str
    split: str
    normal_total: int
    anomaly_total: int
    normal_hits: int
    anomaly_hits: int
    normal_hit_rate: float
    anomaly_hit_rate: float
    lift: float
    auc: float
    anomaly_kind: str = "time"
    examples_normal: List[Dict[str, Any]] = field(default_factory=list)
    examples_anomaly: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CargoEvidenceSummary":
        return cls(**dict(data))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CargoValidation:
    candidate_id: str
    mdl_gain: float
    encoding_cost_before: float
    encoding_cost_after: float
    valid_lift: float
    valid_auc: float
    posterior_direction_probability: float
    rate_difference_lower: float
    accepted: bool
    rejection_reasons: List[str]
    final_weight: float
    source: str = ""
    scope: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CargoValidation":
        return cls(**dict(data))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CargoExplanation:
    sample_id: str
    target_fact: List[int]
    prediction_label: int
    final_score: float
    conflict_rule: Any
    historical_fact: List[int]
    time_gap: int
    evidence_ids: List[str]
    explanation_text: str
    faithfulness_checks: Dict[str, bool]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CargoExplanation":
        return cls(**dict(data))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CargoReflection:
    run_id: str
    failed_candidates: List[Dict[str, Any]]
    false_positive_rules: List[Dict[str, Any]]
    false_negative_cases: List[Dict[str, Any]]
    accepted_rule_failures: List[Dict[str, Any]]
    next_candidate_strategy: Dict[str, Any]
    memory_updates: List[Dict[str, Any]]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CargoReflection":
        return cls(**dict(data))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
