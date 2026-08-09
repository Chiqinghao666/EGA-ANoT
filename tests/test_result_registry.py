import pytest

from result_registry import (
    build_result_registry,
    sha256_file,
    source_snapshot,
    stable_hash,
    validate_reusable_baseline_registry,
    write_result_registry,
)


def test_stable_hash_is_order_independent():
    assert stable_hash({"b": 1, "a": 2}) == stable_hash({"a": 2, "b": 1})


def test_result_registry_writes_rule_hash(tmp_path):
    rule_path = tmp_path / "rules.json"
    rule_path.write_text("[]")
    registry = build_result_registry(
        repo_root=tmp_path,
        dataset="D",
        command="cmd",
        config={"x": 1},
        rule_paths={"rules": str(rule_path)},
        metrics={"m": 1},
        protocol_flags={"ok": True},
    )
    out = tmp_path / "registry.json"
    write_result_registry(out, registry)

    assert out.exists()
    assert registry["rule_sha256"]["rules"] == sha256_file(rule_path)
    assert registry["config_hash"] == stable_hash({"x": 1})


def test_result_registry_records_source_snapshot(tmp_path):
    (tmp_path / "module.py").write_text("VALUE = 1\n")
    registry = build_result_registry(
        repo_root=tmp_path,
        dataset="D",
        command="cmd",
        config={},
        rule_paths={},
        metrics={},
        protocol_flags={},
    )

    assert registry["source_snapshot"]["file_count"] == 1
    assert registry["source_snapshot"]["tree_sha256"]


def test_verified_baseline_registry_requires_matching_source_and_protocol(tmp_path):
    (tmp_path / "module.py").write_text("VALUE = 1\n")
    summary_path = tmp_path / "summary.json"
    summary_path.write_text("{}")
    registry = build_result_registry(
        repo_root=tmp_path,
        dataset="D",
        command="cmd",
        config={"params": {"hop": 1}},
        rule_paths={},
        metrics={"baseline": {}, "rule_graph_scoring": {}},
        protocol_flags={"frozen_test_evaluation": True, "test_update_disabled": True},
        output_artifacts={"summary_path": str(summary_path)},
    )
    registry_path = tmp_path / "registry.json"
    write_result_registry(registry_path, registry)

    validated = validate_reusable_baseline_registry(
        registry_path,
        dataset="D",
        params={"hop": 1},
        current_source_snapshot=source_snapshot(tmp_path),
        summary_path=summary_path,
    )

    assert validated["registry_hash"] == registry["registry_hash"]
    with pytest.raises(ValueError, match="source snapshot"):
        validate_reusable_baseline_registry(
            registry_path,
            dataset="D",
            params={"hop": 1},
            current_source_snapshot={"tree_sha256": "different"},
            summary_path=summary_path,
        )
