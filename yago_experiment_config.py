"""YAGO CA-RGS experiment defaults with a hard one-hour runtime budget."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeBudget:
    """Stage-level runtime allocations in seconds."""

    model_seconds: int = 600
    mining_seconds: int = 1_200
    evaluation_seconds: int = 1_500
    reserve_seconds: int = 300

    def __post_init__(self) -> None:
        stages = (
            self.model_seconds,
            self.mining_seconds,
            self.evaluation_seconds,
            self.reserve_seconds,
        )
        if any(type(seconds) is not int for seconds in stages):
            raise ValueError("All runtime budgets must be integers, not booleans.")
        if any(seconds <= 0 for seconds in stages[:3]):
            raise ValueError("Each execution-stage budget must be positive.")
        if self.reserve_seconds < 300:
            raise ValueError("Reserve budget must be at least 300 seconds.")
        if self.total_wall_clock_seconds > 3_600:
            raise ValueError("Total wall-clock budget must not exceed one hour.")

    @property
    def execution_seconds(self) -> int:
        return self.model_seconds + self.mining_seconds + self.evaluation_seconds

    @property
    def total_wall_clock_seconds(self) -> int:
        return self.execution_seconds + self.reserve_seconds


def yago_params() -> dict[str, int | bool | str]:
    """Return the YAGO-only defaults for the CA-RGS experiment path."""
    return {
        "run_rgs": False,
        "hop": 10,
        "span": 50,
        "span_t": 50,
        "span_m": 50,
        "step": 1,
        "aux_score": False,
        "aux_score_m": False,
        "distribution_aware": False,
        "and_or": "or",
        "update_sample_size": 20,
        "update_span": 20,
        "max_rule": 2_000,
        # Future runner mapping: TrainContrastiveConfig.max_rules.
        "mining_max_rules": 500,
        "max_evidence_rules": 200,
        "max_common_entities": 50,
        "max_candidate_rows": 5_000,
    }
