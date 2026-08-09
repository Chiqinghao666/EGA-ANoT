from cargo_agentic.io_utils import write_jsonl
from cargo_agentic.schemas import CargoCandidate, CargoEvidenceSummary
from cargo_agentic.validation_agent import ValidationAgent


def make_candidate():
    return CargoCandidate(
        candidate_id=CargoCandidate.make_id("D", "symbolic", "relation_pair", 1, 2, "same_pair"),
        dataset="D",
        dataset_hash="hash",
        source="symbolic",
        scope="relation_pair",
        polarity="conflict",
        precedent_rule=1,
        target_rule=2,
        temporal_direction="precedent_before_target",
        binding_type="same_pair",
        binding={"subject": True, "object": True},
        gap_lower=None,
        gap_upper=None,
        confidence_prior=None,
        reason="test",
        proposer_trace_id="trace",
        prompt_version=None,
    )


def test_validation_accepts_directional_candidate(tmp_path):
    candidate = make_candidate()
    summary = CargoEvidenceSummary(
        candidate_id=candidate.candidate_id,
        split="valid",
        normal_total=100,
        anomaly_total=100,
        normal_hits=2,
        anomaly_hits=30,
        normal_hit_rate=0.02,
        anomaly_hit_rate=0.30,
        lift=4.0,
        auc=0.64,
    )
    candidates_path = tmp_path / "candidates.jsonl"
    summaries_path = tmp_path / "summaries.jsonl"
    write_jsonl(candidates_path, [candidate])
    write_jsonl(summaries_path, [summary])

    result = ValidationAgent(tmp_path).run(
        {
            "candidates_path": str(candidates_path),
            "summaries_path": str(summaries_path),
            "min_anomaly_hits": 1,
            "min_lift": 1.0,
            "min_auc": 0.5,
            "min_direction_probability": 0.1,
            "min_rate_difference_lower": -1.0,
            "min_mdl_gain": -100.0,
        }
    )

    assert result[0].accepted is True
    assert result[0].posterior_direction_probability > 0.1


def test_validation_rejects_reverse_direction(tmp_path):
    candidate = make_candidate()
    summary = CargoEvidenceSummary(
        candidate_id=candidate.candidate_id,
        split="valid",
        normal_total=100,
        anomaly_total=100,
        normal_hits=30,
        anomaly_hits=2,
        normal_hit_rate=0.30,
        anomaly_hit_rate=0.02,
        lift=0.2,
        auc=0.36,
    )
    candidates_path = tmp_path / "candidates.jsonl"
    summaries_path = tmp_path / "summaries.jsonl"
    write_jsonl(candidates_path, [candidate])
    write_jsonl(summaries_path, [summary])

    result = ValidationAgent(tmp_path).run(
        {
            "candidates_path": str(candidates_path),
            "summaries_path": str(summaries_path),
        }
    )

    assert result[0].accepted is False
    assert "reverse_direction" in result[0].rejection_reasons
