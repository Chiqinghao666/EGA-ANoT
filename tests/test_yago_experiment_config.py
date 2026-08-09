import pytest

from yago_experiment_config import RuntimeBudget, yago_params


def test_runtime_budget_reserves_startup_and_write_buffer_inside_one_hour():
    budget = RuntimeBudget()

    assert budget.model_seconds > 0
    assert budget.mining_seconds > 0
    assert budget.evaluation_seconds > 0
    assert budget.reserve_seconds >= 300
    assert budget.execution_seconds <= 3300
    assert budget.total_wall_clock_seconds <= 3600


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_seconds": 0},
        {"mining_seconds": -1},
        {"evaluation_seconds": 0},
        {"reserve_seconds": 299},
        {"model_seconds": 1.5},
        {"mining_seconds": "1200"},
        {"evaluation_seconds": True},
        {"reserve_seconds": False},
        {
            "model_seconds": 1000,
            "mining_seconds": 1200,
            "evaluation_seconds": 1200,
            "reserve_seconds": 300,
        },
    ],
)
def test_runtime_budget_rejects_non_positive_stages_or_wall_clock_overrun(kwargs):
    with pytest.raises(ValueError):
        RuntimeBudget(**kwargs)


def test_yago_params_cover_anot_yago_defaults_and_ca_rgs_guardrails():
    params = yago_params()

    assert params == {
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
        "max_rule": 2000,
        "mining_max_rules": 500,
        "max_evidence_rules": 200,
        "max_common_entities": 50,
        "max_candidate_rows": 5000,
    }
