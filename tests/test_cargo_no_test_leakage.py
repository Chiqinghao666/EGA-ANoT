import pytest

from cargo_agentic.evidence_agent import EvidenceAgent
from cargo_agentic.schemas import CargoEvidence


def test_evidence_agent_refuses_test_split(tmp_path):
    agent = EvidenceAgent(tmp_path)

    with pytest.raises(ValueError, match="test split"):
        agent.validate({"evidence": [CargoEvidence(
            candidate_id="c",
            split="test",
            label=1,
            target_fact=[1, 2, 3, 4],
            historical_fact=[1, 5, 3, 1],
            matched_rule="r",
            binding_match=True,
            time_gap=3,
            evidence_weight=1.0,
            source_scope="atomic_gap",
        )], "summaries": []})
