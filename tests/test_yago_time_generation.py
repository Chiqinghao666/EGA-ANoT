import numpy as np

from scripts.generate_anomalies import (
    inspect_time_error_candidates,
    parse_args,
    resolve_time_candidate_mode,
)


def _time_data():
    train_by_time = {
        time: {(time, 0, time + 1000)}
        for time in range(1, 61)
    }
    return {
        "train_by_time": train_by_time,
        "time_array": np.array(sorted(train_by_time)),
    }


def test_yago_implicit_mode_uses_before_span_and_exceeds_early_pool():
    data = _time_data()
    implicit_mode = resolve_time_candidate_mode("YAGO", None)

    yago_stats = inspect_time_error_candidates(
        {(1, 1, 1)}, data, 1.0, 100, set(), 50, implicit_mode
    )
    early_stats = inspect_time_error_candidates(
        {(1, 1, 1)}, data, 1.0, 100, set(), 50, "early"
    )

    assert implicit_mode == "before_span"
    assert yago_stats["available"] > early_stats["available"]


def test_explicit_early_mode_keeps_the_legacy_fixed_pool_for_yago():
    args = parse_args(["--dataset", "YAGO", "--time-candidate-mode", "early"])
    data = _time_data()

    stats = inspect_time_error_candidates(
        {(1, 1, 1)}, data, 1.0, 100, set(), 50, args.time_candidate_mode
    )

    assert args.time_candidate_mode == "early"
    assert stats["candidate_times"] == 10
    assert stats["available"] == 10


def test_explicit_candidate_mode_takes_priority_over_dataset_default():
    assert resolve_time_candidate_mode("YAGO11k", "all_before") == "all_before"
    assert resolve_time_candidate_mode("ICEWS14s", None) == "early"
    assert parse_args(["--dataset", "YAGO11k"]).time_candidate_mode == "before_span"
