import csv

import pytest

from cargo_agentic.explanation_agent import ExplanationAgent, ExplanationVerifierAgent
from cargo_agentic.io_utils import write_jsonl
from cargo_agentic.schemas import CargoEvidence, CargoExplanation, CargoValidation


def test_explanation_verifier_detects_wrong_gap(tmp_path):
    evidence = CargoEvidence(
        candidate_id="c",
        split="valid",
        label=1,
        target_fact=[1, 2, 3, 10],
        historical_fact=[1, 4, 3, 5],
        matched_rule="r",
        binding_match=True,
        time_gap=5,
        evidence_weight=1.0,
        source_scope="relation_pair",
        sample_id="s",
        evidence_id="e",
    )
    explanation = CargoExplanation(
        sample_id="s",
        target_fact=[1, 2, 3, 10],
        prediction_label=1,
        final_score=0.9,
        conflict_rule="r",
        historical_fact=[1, 4, 3, 5],
        time_gap=4,
        evidence_ids=["e"],
        explanation_text="bad gap",
        faithfulness_checks={},
    )
    validation = CargoValidation(
        candidate_id="c",
        mdl_gain=1.0,
        encoding_cost_before=2.0,
        encoding_cost_after=1.0,
        valid_lift=2.0,
        valid_auc=0.7,
        posterior_direction_probability=0.99,
        rate_difference_lower=0.1,
        accepted=True,
        rejection_reasons=[],
        final_weight=0.5,
    )
    evidence_path = tmp_path / "evidence.jsonl"
    explanations_path = tmp_path / "explanations.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    write_jsonl(evidence_path, [evidence])
    write_jsonl(explanations_path, [explanation])
    write_jsonl(validation_path, [validation])

    report = ExplanationVerifierAgent(tmp_path).run(
        {
            "evidence_path": str(evidence_path),
            "explanations_path": str(explanations_path),
            "validation_path": str(validation_path),
        }
    )

    assert report["total_explanations"] == 1
    assert report["rows"][0]["faithful"] is False
    assert report["rows"][0]["temporal_gap_correct"] is False


def test_explanation_agent_rejects_ground_truth_label_as_prediction(tmp_path):
    evidence = CargoEvidence(
        candidate_id="c",
        split="valid",
        label=1,
        target_fact=[1, 2, 3, 10],
        historical_fact=[1, 4, 3, 5],
        matched_rule="r",
        binding_match=True,
        time_gap=5,
        evidence_weight=1.0,
        source_scope="conceptual_atomic",
        sample_id="valid|1|1|2|3|10",
        evidence_id="e",
    )
    validation = CargoValidation(
        candidate_id="c",
        mdl_gain=1.0,
        encoding_cost_before=2.0,
        encoding_cost_after=1.0,
        valid_lift=2.0,
        valid_auc=0.7,
        posterior_direction_probability=0.99,
        rate_difference_lower=0.1,
        accepted=True,
        rejection_reasons=[],
        final_weight=0.5,
    )
    evidence_path = tmp_path / "evidence.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    predictions_path = tmp_path / "predictions.csv"
    write_jsonl(evidence_path, [evidence])
    write_jsonl(validation_path, [validation])
    with predictions_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "final_score"])
        writer.writeheader()
        writer.writerow({"sample_id": evidence.sample_id, "label": 1, "final_score": 0.8})

    with pytest.raises(ValueError, match="prediction_label"):
        ExplanationAgent(tmp_path).run(
            {
                "evidence_path": str(evidence_path),
                "validation_path": str(validation_path),
                "predictions_path": str(predictions_path),
            }
        )


def test_explanation_agent_uses_model_prediction_not_evidence_label(tmp_path):
    evidence = CargoEvidence(
        candidate_id="c",
        split="valid",
        label=1,
        target_fact=[1, 2, 3, 10],
        historical_fact=[1, 4, 3, 5],
        matched_rule="r",
        binding_match=True,
        time_gap=5,
        evidence_weight=1.0,
        source_scope="missing_support",
        sample_id="valid|1|1|2|3|10",
        evidence_id="e",
    )
    validation = CargoValidation(
        candidate_id="c",
        mdl_gain=1.0,
        encoding_cost_before=2.0,
        encoding_cost_after=1.0,
        valid_lift=2.0,
        valid_auc=0.7,
        posterior_direction_probability=0.99,
        rate_difference_lower=0.1,
        accepted=True,
        rejection_reasons=[],
        final_weight=0.5,
    )
    evidence_path = tmp_path / "evidence.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    predictions_path = tmp_path / "predictions.csv"
    write_jsonl(evidence_path, [evidence])
    write_jsonl(validation_path, [validation])
    with predictions_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "prediction_label", "final_score"])
        writer.writeheader()
        writer.writerow({"sample_id": evidence.sample_id, "prediction_label": 0, "final_score": 0.2})

    explanations = ExplanationAgent(tmp_path).run(
        {
            "evidence_path": str(evidence_path),
            "validation_path": str(validation_path),
            "predictions_path": str(predictions_path),
        }
    )

    assert explanations[0].prediction_label == 0
    assert explanations[0].final_score == 0.2
    assert "support-style" in explanations[0].explanation_text
