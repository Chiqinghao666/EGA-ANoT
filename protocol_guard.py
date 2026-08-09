import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple


Fact = Tuple[int, int, int, int]


class ProtocolViolation(ValueError):
    """Raised when an experiment step violates the frozen ANoT protocol."""


def _to_plain(config: Any) -> Dict[str, Any]:
    if config is None:
        return {}
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    if hasattr(config, "__dict__"):
        return dict(vars(config))
    raise TypeError(f"Unsupported protocol config type: {type(config)!r}")


def _lower_paths(config: Mapping[str, Any]) -> Dict[str, str]:
    result = {}
    for key, value in config.items():
        if value is None:
            continue
        if "path" in str(key).lower() or "file" in str(key).lower() or "split" in str(key).lower():
            result[str(key)] = str(value).lower()
    return result


def _contains_any(value: str, tokens: Iterable[str]) -> bool:
    lowered = value.lower()
    return any(token in lowered for token in tokens)


def guard_train_mining(config: Any) -> Dict[str, bool]:
    """Validate that a mining step is train-only except collision filtering.

    Conceptual perturbation mining is allowed to read valid/test facts only as an
    exclusion filter so generated pseudo errors do not collide with known facts.
    It must not read valid/test labels, hits, thresholds, or selected rules.
    """

    payload = _to_plain(config)
    paths = _lower_paths(payload)
    for key, value in paths.items():
        if key in {"known_facts_path", "known_fact_paths", "collision_filter_paths"}:
            continue
        if "valid" in value or "test" in value:
            raise ProtocolViolation(f"train mining cannot consume valid/test artifact: {key}={value}")
        if "hit" in key and "train" not in value:
            raise ProtocolViolation(f"train mining hit path must be train-scoped: {key}={value}")
    return {
        "train_only_mining": True,
        "allows_known_fact_collision_filter": True,
        "uses_valid_labels": False,
        "uses_test_labels": False,
    }


def guard_valid_selection(config: Any) -> Dict[str, bool]:
    payload = _to_plain(config)
    paths = _lower_paths(payload)
    split = str(payload.get("split", "valid")).lower()
    if split != "valid":
        raise ProtocolViolation(f"selection must use valid split, got {split!r}")
    for key, value in paths.items():
        if "test" in value:
            raise ProtocolViolation(f"valid selection cannot consume test artifact: {key}={value}")
    return {
        "valid_only_selection": True,
        "uses_test_labels": False,
        "selection_split": True,
    }


def guard_test_evaluation(config: Any) -> Dict[str, bool]:
    payload = _to_plain(config)
    paths = _lower_paths(payload)
    publication_ready = bool(payload.get("publication_ready", False))
    if payload.get("test_update"):
        raise ProtocolViolation("test evaluation must not update the rule graph")
    if publication_ready and payload.get("reuse_baseline_rgs_from") and not payload.get("baseline_rgs_registry_path"):
        raise ProtocolViolation(
            "publication-ready baseline/RGS reuse requires --baseline-rgs-registry-path"
        )
    if publication_ready and not payload.get("write_predictions"):
        raise ProtocolViolation("publication-ready evaluation requires --write-predictions")
    for key, value in paths.items():
        if "candidate" in value and "filtered" not in value and "selected" not in value:
            raise ProtocolViolation(f"test evaluation must load frozen selected rules, got {key}={value}")
    return {
        "frozen_test_evaluation": True,
        "test_update_disabled": True,
        "publication_ready": publication_ready,
        "fresh_baseline_rgs_metrics": not bool(payload.get("reuse_baseline_rgs_from")),
    }


def fact_key(fact: Iterable[int]) -> Fact:
    s, r, o, t = tuple(fact)
    return int(s), int(r), int(o), int(t)


def guard_no_self_support(candidate_fact: Iterable[int], evidence_index: Any) -> Dict[str, bool]:
    target = fact_key(candidate_fact)
    if evidence_index is None:
        return {"self_support_excluded": True}
    if isinstance(evidence_index, Mapping):
        if target in evidence_index or target[:3] in evidence_index:
            raise ProtocolViolation(f"candidate fact appears in its own evidence index: {target}")
        for value in evidence_index.values():
            if _evidence_contains_fact(value, target):
                raise ProtocolViolation(f"candidate fact appears in nested evidence index: {target}")
    elif _evidence_contains_fact(evidence_index, target):
        raise ProtocolViolation(f"candidate fact appears in evidence index: {target}")
    return {"self_support_excluded": True}


def _evidence_contains_fact(value: Any, target: Fact) -> bool:
    if value is None:
        return False
    if isinstance(value, Mapping):
        return any(_evidence_contains_fact(item, target) for item in value.values())
    if isinstance(value, (str, bytes)):
        return False
    try:
        items = list(value)
    except TypeError:
        return False
    if len(items) in {3, 4}:
        try:
            ints = tuple(int(item) for item in items)
            return ints == target or ints == target[:3]
        except (TypeError, ValueError):
            pass
    return any(_evidence_contains_fact(item, target) for item in items)


def protocol_report(**flags: Any) -> Dict[str, Any]:
    return json.loads(json.dumps(flags, sort_keys=True, default=str))
