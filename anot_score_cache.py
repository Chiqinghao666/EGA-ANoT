"""Protocol-safe, atomic JSON cache for reusable ANoT score rows."""

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


_SCHEMA_VERSION = 1
_REQUIRED_ROW_FIELDS = frozenset({"kind", "s", "r", "o", "t", "label", "anot_score"})
_FINGERPRINT_RE = re.compile(r"[0-9a-f]{64}\Z")
_ALLOWED_KINDS = frozenset({"conceptual", "time", "missing"})
# Evidence names emitted by the current CA-RGS extractors.  Keeping this list
# here prevents a caller from smuggling calibrated/test-selected values into a
# reusable raw-score cache through an arbitrary feature_names argument.
_ALLOWED_EVIDENCE_FEATURES = frozenset({
    "missing_precursor_feature", "temporal_gap_feature", "temporal_conflict_feature", "rule_coverage_feature",
    "rule_successor_conflict_feature", "pair_relation_conflict_feature",
    "subject_state_conflict_feature", "atomic_rule_conflict_feature",
    "contrastive_conflict_feature", "support_feature", "missing_support_feature",
    "missing_context_coverage", "missing_entity_history_feature",
    "missing_relation_prior_feature", "missing_temporal_support_feature",
    "missing_broad_support_feature", "missing_pair_history_feature",
    "missing_entity_relation_support_feature", "missing_recent_context_feature",
    "missing_contrastive_support_feature", "missing_contrastive_context_coverage",
    "missing_contrastive_hard_negative_margin", "conceptual_error_feature",
    "conceptual_counterpart_margin_feature", "conceptual_bad_rule_support_feature",
    "conceptual_coverage_deficit_feature", "conceptual_type_incompatibility_feature",
    "conceptual_type_rarity_feature", "conceptual_relation_support_feature",
    "conceptual_pair_unseen_feature", "conceptual_pair_relation_unseen_feature",
    "conceptual_generation_novelty_feature", "conceptual_subject_relation_unseen_feature",
    "conceptual_object_relation_unseen_feature", "conceptual_entity_relation_unseen_feature",
    "conceptual_relation_role_support_feature", "conceptual_low_neighbor_overlap_feature",
})


def sha256_bytes(data: bytes) -> str:
    """Create a controlled SHA-256 input fingerprint from raw dataset bytes."""
    if not isinstance(data, bytes):
        raise TypeError("fingerprint input must be bytes")
    return hashlib.sha256(data).hexdigest()


def sha256_paths(paths: Sequence[str | Path]) -> str:
    """Create an ordered, boundary-safe fingerprint for the exact input files."""
    digest = hashlib.sha256()
    for path in paths:
        resolved = str(Path(path).resolve()).encode("utf-8")
        content = Path(path).read_bytes()
        digest.update(len(resolved).to_bytes(8, "big"))
        digest.update(resolved)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def build_cache_key(dataset, split, anot_params, input_fingerprint, feature_names=()) -> str:
    """Return a deterministic key for one exact raw-score cache input."""
    metadata = _validated_metadata(
        dataset=dataset,
        split=split,
        anot_params=anot_params,
        input_fingerprint=input_fingerprint,
        feature_names=feature_names,
    )
    return _stable_hash(metadata)


def write_score_cache(
    path,
    *,
    dataset,
    split,
    anot_params,
    input_fingerprint,
    feature_names,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Atomically write only whitelisted raw ANoT rows and declared features."""
    metadata = _validated_metadata(
        dataset=dataset,
        split=split,
        anot_params=anot_params,
        input_fingerprint=input_fingerprint,
        feature_names=feature_names,
    )
    validated_rows = [_validated_row(row, metadata["feature_names"]) for row in rows]
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "cache_key": _stable_hash(metadata),
        "metadata": metadata,
        "rows": validated_rows,
    }
    _atomic_json_write(Path(path), payload)


def load_score_cache(
    path,
    *,
    dataset,
    split,
    anot_params,
    input_fingerprint,
    feature_names,
) -> list[dict[str, Any]]:
    """Load a cache only when every protocol-relevant metadata field matches."""
    expected_metadata = _validated_metadata(
        dataset=dataset,
        split=split,
        anot_params=anot_params,
        input_fingerprint=input_fingerprint,
        feature_names=feature_names,
    )
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or set(payload) != {"schema_version", "cache_key", "metadata", "rows"}:
        raise ValueError("invalid ANoT score cache payload")
    if payload["schema_version"] != _SCHEMA_VERSION:
        raise ValueError("unsupported ANoT score cache schema")
    if payload["metadata"] != expected_metadata:
        raise ValueError("ANoT score cache metadata does not match the requested input")
    if payload["cache_key"] != _stable_hash(expected_metadata):
        raise ValueError("ANoT score cache key does not match the requested input")
    if not isinstance(payload["rows"], list):
        raise ValueError("ANoT score cache rows must be a list")
    return [_validated_row(row, expected_metadata["feature_names"]) for row in payload["rows"]]


def _validated_metadata(*, dataset, split, anot_params, input_fingerprint, feature_names) -> dict[str, Any]:
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("dataset must be a non-empty string")
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string")
    if not isinstance(anot_params, Mapping):
        raise ValueError("ANoT parameters must be a mapping")
    if not isinstance(input_fingerprint, str) or not _FINGERPRINT_RE.fullmatch(input_fingerprint):
        raise ValueError("input fingerprint must be a lowercase SHA-256 hex digest")
    if isinstance(feature_names, (str, bytes)) or not isinstance(feature_names, Sequence):
        raise ValueError("feature names must be a sequence of strings")
    if any(not isinstance(name, str) or not name for name in feature_names):
        raise ValueError("feature names must be non-empty strings")
    if len(set(feature_names)) != len(feature_names) or _REQUIRED_ROW_FIELDS.intersection(feature_names):
        raise ValueError("feature names must be unique and distinct from fixed row fields")
    if not set(feature_names).issubset(_ALLOWED_EVIDENCE_FEATURES):
        raise ValueError("feature names must be declared CA-RGS allowed evidence features")
    metadata = {
        "dataset": dataset,
        "split": split,
        "anot_params": dict(anot_params),
        "input_fingerprint": input_fingerprint,
        "feature_names": list(feature_names),
    }
    _stable_json(metadata)
    return metadata


def _validated_row(row: Mapping[str, Any], feature_names: Sequence[str]) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError("ANoT score cache rows must be objects")
    allowed_fields = _REQUIRED_ROW_FIELDS.union(feature_names)
    if set(row) != allowed_fields:
        raise ValueError("ANoT score cache row contains fields that are not allowed")
    normalized = dict(row)
    if normalized["kind"] not in _ALLOWED_KINDS:
        raise ValueError("ANoT score cache kind must be conceptual, time, or missing")
    for field in ("s", "r", "o", "t"):
        if type(normalized[field]) is not int:
            raise ValueError(f"ANoT score cache {field} must be an integer")
    if type(normalized["label"]) is not int or normalized["label"] not in {0, 1}:
        raise ValueError("ANoT score cache label must be binary 0 or 1")
    _require_finite_numeric(normalized["anot_score"], "anot_score")
    for feature_name in feature_names:
        _require_finite_numeric(normalized[feature_name], feature_name)
    return normalized


def _require_finite_numeric(value: Any, field: str) -> None:
    if type(value) not in {int, float} or not math.isfinite(value):
        raise ValueError(f"ANoT score cache {field} must be a finite numeric value")


def _is_json_scalar(value: Any) -> bool:
    return value is None or type(value) in {bool, int, float, str}


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".anot-score-cache-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
