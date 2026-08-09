from types import SimpleNamespace

from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.evidence_agent import EvidenceAgent


class EchoAgent(BaseCargoAgent):
    def __init__(self, output_dir):
        super().__init__("EchoAgent", output_dir, run_id="run")

    def _run(self, input_artifact):
        self.record_tool_call("echo", value=input_artifact["value"])
        return {"value": input_artifact["value"]}


def test_agent_writes_trace(tmp_path):
    agent = EchoAgent(tmp_path)

    output = agent.run({"value": 3})

    trace_path = tmp_path / "traces" / "run.jsonl"
    assert output == {"value": 3}
    assert trace_path.exists()
    assert "EchoAgent" in trace_path.read_text()


def test_evidence_retrieval_matches_each_fact_once_not_once_per_candidate(tmp_path):
    class CountingMatcher:
        def __init__(self):
            self.calls = []

        def match_all(self, edge, candidate_ids):
            self.calls.append((edge, frozenset(candidate_ids)))
            return []

    matcher = CountingMatcher()
    candidates = [SimpleNamespace(candidate_id=f"c{index}") for index in range(3000)]
    rows = [(0, (1, 2, 3, 4)), (1, (5, 6, 7, 8))]
    agent = EvidenceAgent(tmp_path)

    evidence = agent._retrieve_kind_evidence(
        matcher=matcher,
        candidates=candidates,
        rows=rows,
        split="valid",
        anomaly_kind="missing",
        dataset="D",
        show_progress=False,
    )

    assert evidence == []
    assert len(matcher.calls) == len(rows)
    assert all(len(candidate_ids) == 3000 for _, candidate_ids in matcher.calls)


def test_evidence_rows_normalize_three_field_missing_facts_with_bucket_time():
    assert EvidenceAgent._edge_at_time((1, 2, 3), 9) == (1, 2, 3, 9)
    assert EvidenceAgent._edge_at_time((1, 2, 3, 9), 9) == (1, 2, 3, 9)
