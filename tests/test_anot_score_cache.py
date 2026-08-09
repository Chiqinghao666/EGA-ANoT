import json
import math

import pytest

from anot_score_cache import (
    build_cache_key,
    load_score_cache,
    sha256_bytes,
    sha256_paths,
    write_score_cache,
)


def _metadata(**extra):
    metadata = {
        "dataset": "YAGO",
        "split": "valid",
        "anot_params": {"hop": 10, "span": 50},
        "input_fingerprint": sha256_bytes(b"YAGO valid facts"),
        "feature_names": ["temporal_conflict_feature"],
    }
    metadata.update(extra)
    return metadata


def _row(**extra):
    row = {
        "kind": "time",
        "s": 1,
        "r": 2,
        "o": 3,
        "t": 4,
        "label": 1,
        "anot_score": 0.75,
        "temporal_conflict_feature": 0.25,
    }
    row.update(extra)
    return row


def test_controlled_fingerprint_and_key_are_stable_for_parameter_dict_order(tmp_path):
    facts = tmp_path / "valid.txt"
    facts.write_bytes(b"YAGO valid facts")
    fingerprint = sha256_paths([facts])
    key = build_cache_key(**_metadata(input_fingerprint=fingerprint))

    assert fingerprint == sha256_bytes(b"YAGO valid facts")
    assert key == build_cache_key(**_metadata(anot_params={"span": 50, "hop": 10}, input_fingerprint=fingerprint))
    assert key != build_cache_key(**_metadata(split="test", input_fingerprint=fingerprint))
    with pytest.raises(ValueError, match="SHA-256"):
        build_cache_key(**_metadata(input_fingerprint="unverified-fingerprint"))


def test_path_fingerprint_encodes_path_and_content_boundaries(tmp_path):
    left = tmp_path / "ab" / "c"
    right = tmp_path / "a" / "bc"
    left.parent.mkdir()
    right.parent.mkdir()
    left.write_bytes(b"same-content")
    right.write_bytes(b"same-content")

    assert sha256_paths([left]) != sha256_paths([right])


def test_score_cache_round_trip_saves_and_verifies_all_metadata(tmp_path):
    path = tmp_path / "valid_scores.json"
    metadata = _metadata()

    write_score_cache(path, rows=[_row()], **metadata)

    assert load_score_cache(path, **metadata) == [_row()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["metadata"] == metadata
    assert payload["cache_key"] == build_cache_key(**metadata)


@pytest.mark.parametrize("field", ["unknown", "selected", "candidate_selected", "threshold"])
def test_score_cache_rejects_any_field_outside_explicit_whitelist(tmp_path, field):
    with pytest.raises(ValueError, match="not allowed"):
        write_score_cache(tmp_path / "unsafe.json", rows=[_row(**{field: 0.5})], **_metadata())


def test_score_cache_rejects_feature_names_outside_fixed_evidence_allowlist(tmp_path):
    with pytest.raises(ValueError, match="allowed evidence"):
        write_score_cache(
            tmp_path / "unsafe.json",
            rows=[_row(selected_weight=0.5)],
            **_metadata(feature_names=["selected_weight"]),
        )


@pytest.mark.parametrize("kind", [None, True, 1, "unknown"])
def test_score_cache_rejects_invalid_anomaly_kind(tmp_path, kind):
    with pytest.raises(ValueError, match="kind"):
        write_score_cache(tmp_path / "unsafe.json", rows=[_row(kind=kind)], **_metadata())


@pytest.mark.parametrize("field", ["s", "r", "o", "t"])
def test_score_cache_rejects_non_integer_entity_or_time_ids(tmp_path, field):
    with pytest.raises(ValueError, match="integer"):
        write_score_cache(tmp_path / "unsafe.json", rows=[_row(**{field: True})], **_metadata())


@pytest.mark.parametrize("label", [-1, 2, True, 0.5])
def test_score_cache_rejects_invalid_binary_labels(tmp_path, label):
    with pytest.raises(ValueError, match="label"):
        write_score_cache(tmp_path / "unsafe.json", rows=[_row(label=label)], **_metadata())


@pytest.mark.parametrize("field", ["anot_score", "temporal_conflict_feature"])
@pytest.mark.parametrize("value", [True, [], math.nan, math.inf, -math.inf])
def test_score_cache_rejects_non_finite_or_non_numeric_scores_and_features(tmp_path, field, value):
    with pytest.raises(ValueError, match="finite numeric"):
        write_score_cache(tmp_path / "unsafe.json", rows=[_row(**{field: value})], **_metadata())


@pytest.mark.parametrize("metadata_change", [{"dataset": "ICEWS14s"}, {"split": "test"}, {"anot_params": {"hop": 11, "span": 50}}, {"feature_names": []}])
def test_score_cache_rejects_any_requested_metadata_mismatch(tmp_path, metadata_change):
    path = tmp_path / "valid_scores.json"
    metadata = _metadata()
    write_score_cache(path, rows=[_row()], **metadata)

    requested = dict(metadata)
    requested.update(metadata_change)
    with pytest.raises(ValueError, match="metadata|cache key"):
        load_score_cache(path, **requested)


def test_failed_json_serialization_preserves_existing_cache_and_removes_temp_file(tmp_path):
    path = tmp_path / "valid_scores.json"
    path.write_text("existing cache", encoding="utf-8")
    metadata = _metadata(anot_params={"bad": {1, 2}})

    with pytest.raises(TypeError):
        write_score_cache(path, rows=[_row()], **metadata)

    assert path.read_text(encoding="utf-8") == "existing cache"
    assert list(tmp_path.glob(".anot-score-cache-*.tmp")) == []
