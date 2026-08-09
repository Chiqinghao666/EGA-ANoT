from cargo_agentic.schemas import CargoCandidate
from cargo_agentic.evidence_agent import EvidenceAgent


def test_cargo_accepts_conceptual_candidate_scope():
    candidate = CargoCandidate(
        candidate_id=CargoCandidate.make_id("D", "conceptual", "conceptual_atomic", [[1, 2, 3, "out"]], [1, 4, 3, "out"], "custom"),
        dataset="D",
        dataset_hash="hash",
        source="conceptual",
        scope="conceptual_atomic",
        polarity="conflict",
        precedent_rule=[[1, 2, 3, "out"]],
        target_rule=[1, 4, 3, "out"],
        temporal_direction="bidirectional",
        binding_type="custom",
        binding={"rule_axis": "relation_corruption"},
        gap_lower=None,
        gap_upper=None,
        confidence_prior=0.5,
        reason="test",
        proposer_trace_id="trace",
        prompt_version=None,
    )

    assert candidate.scope == "conceptual_atomic"


def test_cargo_accepts_missing_support_scope():
    candidate = CargoCandidate(
        candidate_id=CargoCandidate.make_id("D", "missing_support", "missing_support", [1, 2, 3, "out"], [1, 4, 3, "out"], "pair"),
        dataset="D",
        dataset_hash="hash",
        source="missing_support",
        scope="missing_support",
        polarity="support",
        precedent_rule=[1, 2, 3, "out"],
        target_rule=[1, 4, 3, "out"],
        temporal_direction="precedent_before_target",
        binding_type="same_pair",
        binding={"role": "pair"},
        gap_lower=0,
        gap_upper=30,
        confidence_prior=0.5,
        reason="test",
        proposer_trace_id="trace",
        prompt_version=None,
    )

    assert candidate.polarity == "support"


def test_cargo_routes_candidates_to_matching_anomaly_protocol(tmp_path):
    conceptual = CargoCandidate(
        candidate_id="conceptual",
        dataset="D",
        dataset_hash="hash",
        source="conceptual",
        scope="conceptual_atomic",
        polarity="conflict",
        precedent_rule=[[1, 2, 3, "out"]],
        target_rule=[1, 4, 3, "out"],
        temporal_direction="bidirectional",
        binding_type="custom",
        binding={},
        gap_lower=None,
        gap_upper=None,
        confidence_prior=0.5,
        reason="test",
        proposer_trace_id="trace",
        prompt_version=None,
    )
    missing = CargoCandidate(
        candidate_id="missing",
        dataset="D",
        dataset_hash="hash",
        source="missing_support",
        scope="missing_support",
        polarity="support",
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
    agent = EvidenceAgent(tmp_path)

    assert agent._candidate_anomaly_kind(conceptual, "auto") == "conceptual"
    assert agent._candidate_anomaly_kind(missing, "auto") == "missing"
