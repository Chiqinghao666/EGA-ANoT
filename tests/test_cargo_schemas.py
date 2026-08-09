import pytest

from cargo_agentic.io_utils import read_dataclass_jsonl, write_jsonl
from cargo_agentic.schemas import CargoCandidate


def make_candidate(**overrides):
    data = {
        "candidate_id": CargoCandidate.make_id("D", "symbolic", "relation_pair", 1, 2, "same_pair"),
        "dataset": "D",
        "dataset_hash": "hash",
        "source": "symbolic",
        "scope": "relation_pair",
        "polarity": "conflict",
        "precedent_rule": 1,
        "target_rule": 2,
        "temporal_direction": "precedent_before_target",
        "binding_type": "same_pair",
        "binding": {"subject": True, "object": True},
        "gap_lower": None,
        "gap_upper": None,
        "confidence_prior": None,
        "reason": "test",
        "proposer_trace_id": "trace",
        "prompt_version": None,
    }
    data.update(overrides)
    return CargoCandidate(**data)


def test_cargo_candidate_jsonl_roundtrip(tmp_path):
    path = tmp_path / "candidates.jsonl"
    candidate = make_candidate()

    write_jsonl(path, [candidate])
    loaded = list(read_dataclass_jsonl(path, CargoCandidate))

    assert loaded == [candidate]


def test_cargo_candidate_id_is_stable():
    first = CargoCandidate.make_id("D", "symbolic", "relation_pair", 1, 2, "same_pair")
    second = CargoCandidate.make_id("D", "symbolic", "relation_pair", 1, 2, "same_pair")

    assert first == second
    assert first.startswith("cargo|")


def test_invalid_candidate_source_is_rejected():
    with pytest.raises(ValueError, match="source"):
        make_candidate(source="bad")
