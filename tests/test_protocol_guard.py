import pytest

from protocol_guard import ProtocolViolation, guard_no_self_support, guard_test_evaluation, guard_train_mining, guard_valid_selection


def test_train_guard_allows_known_fact_collision_filter():
    flags = guard_train_mining({"known_facts_path": "data/D/valid.txt", "output_path": "conceptual_error_rules/D.json"})

    assert flags["train_only_mining"]
    assert flags["allows_known_fact_collision_filter"]


def test_train_guard_rejects_valid_hits():
    with pytest.raises(ProtocolViolation):
        guard_train_mining({"hits_path": "rules/D_valid_hits.json"})


def test_valid_guard_rejects_test_artifact():
    with pytest.raises(ProtocolViolation):
        guard_valid_selection({"split": "valid", "hits_path": "rules/D_test_hits.json"})


def test_test_guard_rejects_test_update():
    with pytest.raises(ProtocolViolation):
        guard_test_evaluation({"test_update": True})


def test_publication_guard_rejects_reused_baselines():
    with pytest.raises(ProtocolViolation, match="reuse"):
        guard_test_evaluation({"publication_ready": True, "reuse_baseline_rgs_from": "old.json"})


def test_publication_guard_allows_registry_verified_reuse():
    flags = guard_test_evaluation(
        {
            "publication_ready": True,
            "reuse_baseline_rgs_from": "summary.json",
            "baseline_rgs_registry_path": "registry.json",
            "write_predictions": True,
        }
    )

    assert flags["publication_ready"]


def test_publication_guard_requires_prediction_artifact():
    with pytest.raises(ProtocolViolation, match="write_predictions"):
        guard_test_evaluation({"publication_ready": True, "write_predictions": False})


def test_no_self_support_rejects_target_fact():
    with pytest.raises(ProtocolViolation):
        guard_no_self_support((1, 2, 3, 4), {(1, 2, 3, 4): [4]})
