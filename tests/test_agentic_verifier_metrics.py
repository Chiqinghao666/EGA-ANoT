from cargo_agentic.evaluation_agent import EvaluationAgent
from cargo_agentic.io_utils import write_json, write_jsonl
from cargo_agentic.schemas import CargoCandidate, CargoValidation


def _candidate(candidate_id, source="contrastive"):
    return CargoCandidate(
        candidate_id=candidate_id,
        dataset="D",
        dataset_hash="hash",
        source=source,
        scope="atomic_gap",
        polarity="conflict",
        precedent_rule=[1, 2, 3, "out"],
        target_rule=[1, 4, 3, "out"],
        temporal_direction="precedent_before_target",
        binding_type="same_pair",
        binding={},
        gap_lower=0,
        gap_upper=30,
        confidence_prior=0.5,
        reason="test",
        proposer_trace_id="trace",
        prompt_version=None,
    )


def _validation(candidate_id, accepted):
    return CargoValidation(
        candidate_id=candidate_id,
        mdl_gain=1.0,
        encoding_cost_before=2.0,
        encoding_cost_after=1.0,
        valid_lift=1.2,
        valid_auc=0.6,
        posterior_direction_probability=0.95,
        rate_difference_lower=0.01,
        accepted=accepted,
        rejection_reasons=[] if accepted else ["insufficient_auc"],
        final_weight=0.5,
        source="contrastive",
        scope="atomic_gap",
    )


def test_agentic_metrics_include_verifier_rates(tmp_path):
    candidates_path = tmp_path / "candidates.jsonl"
    validations_path = tmp_path / "validations.jsonl"
    write_jsonl(candidates_path, [_candidate("c1"), _candidate("c2")])
    write_jsonl(validations_path, [_validation("c1", True), _validation("c2", False)])
    agent = EvaluationAgent(tmp_path, run_id="eval")

    report = agent.run({"candidates_path": str(candidates_path), "validation_path": str(validations_path)})

    assert report["agentic_metrics"]["verifier_pass_rate"] == 0.5
    assert report["agentic_metrics"]["verifier_rejection_rate"] == 0.5
    assert report["agentic_metrics"]["update_routing_distribution"]["update"] == 1


def test_agentic_metrics_use_independent_explanation_verifier_report(tmp_path):
    candidates_path = tmp_path / "candidates.jsonl"
    validations_path = tmp_path / "validations.jsonl"
    verification_path = tmp_path / "verification.json"
    write_jsonl(candidates_path, [_candidate("c1")])
    write_jsonl(validations_path, [_validation("c1", True)])
    write_json(
        verification_path,
        {
            "evidence_faithfulness": 0.75,
            "hallucination_rate": 0.25,
            "total_explanations": 4,
        },
    )

    report = EvaluationAgent(tmp_path).run(
        {
            "candidates_path": str(candidates_path),
            "validation_path": str(validations_path),
            "explanation_verification_path": str(verification_path),
        }
    )

    assert report["agentic_metrics"]["explanation_faithfulness"] == 0.75
    assert report["agentic_metrics"]["hallucination_rate"] == 0.25
    assert report["agentic_metrics"]["explanation_metric_source"] == "independent_verifier"
