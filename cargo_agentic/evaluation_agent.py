from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict

from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import read_dataclass_jsonl, read_json, write_json
from cargo_agentic.schemas import CargoCandidate, CargoEvidence, CargoExplanation, CargoValidation


class EvaluationAgent(BaseCargoAgent):
    input_schema = "EvaluationAgentInput"
    output_schema = "CargoWorkflowSummary"
    tool_manifest = ["candidate reader", "validation reader", "explanation reader", "CA-RGS summary reader"]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("EvaluationAgent", output_dir, run_id)

    def _run(self, input_artifact):
        candidates = list(read_dataclass_jsonl(input_artifact["candidates_path"], CargoCandidate))
        validations = list(read_dataclass_jsonl(input_artifact["validation_path"], CargoValidation))
        explanations = (
            list(read_dataclass_jsonl(input_artifact["explanations_path"], CargoExplanation))
            if input_artifact.get("explanations_path")
            else []
        )
        evidence = (
            list(read_dataclass_jsonl(input_artifact["evidence_path"], CargoEvidence))
            if input_artifact.get("evidence_path")
            else []
        )
        ca_summary = read_json(input_artifact["ca_summary_path"]) if input_artifact.get("ca_summary_path") else {}
        explanation_verification = (
            read_json(input_artifact["explanation_verification_path"])
            if input_artifact.get("explanation_verification_path")
            else None
        )
        accepted = [item for item in validations if item.accepted]
        by_source_candidates = Counter(item.source for item in candidates)
        by_source_accepted = Counter(item.source for item in accepted)
        mdl_by_source = defaultdict(list)
        lift_by_source = defaultdict(list)
        for item in validations:
            source = item.source or "unknown"
            mdl_by_source[source].append(item.mdl_gain)
            lift_by_source[source].append(item.valid_lift)
        evidence_by_candidate = Counter(item.candidate_id for item in evidence)
        verifier_rejected = [item for item in validations if not item.accepted]
        if explanations and explanation_verification is None:
            raise ValueError("explanation_verification_path is required when explanations are summarized")
        explanation_faithfulness = (
            float(explanation_verification["evidence_faithfulness"])
            if explanation_verification is not None
            else None
        )
        hallucination_rate = (
            float(explanation_verification["hallucination_rate"])
            if explanation_verification is not None
            else None
        )
        update_distribution = Counter(
            "update" if item.accepted else ("quarantine" if "nonpositive_credible_difference" in item.rejection_reasons else "reject")
            for item in validations
        )
        report = {
            "candidate_count": len(candidates),
            "accepted_count": len(accepted),
            "accepted_candidate_ratio": len(accepted) / float(max(len(candidates), 1)),
            "candidate_count_by_source": dict(by_source_candidates),
            "accepted_count_by_source": dict(by_source_accepted),
            "mean_mdl_gain": sum(item.mdl_gain for item in validations) / float(max(len(validations), 1)),
            "mdl_gain_by_source": {
                source: sum(values) / float(max(len(values), 1))
                for source, values in mdl_by_source.items()
            },
            "valid_lift_by_source": {
                source: sum(values) / float(max(len(values), 1))
                for source, values in lift_by_source.items()
            },
            "agentic_metrics": {
                "evidence_retrieval_coverage": len(evidence_by_candidate) / float(max(len(candidates), 1)),
                "verifier_pass_rate": len(accepted) / float(max(len(validations), 1)),
                "verifier_rejection_rate": len(verifier_rejected) / float(max(len(validations), 1)),
                "explanation_faithfulness": explanation_faithfulness,
                "trace_completeness": 1.0 if candidates and validations else 0.0,
                "hallucination_rate": hallucination_rate,
                "explanation_metric_source": "independent_verifier" if explanation_verification is not None else None,
                "update_routing_distribution": dict(update_distribution),
            },
            "agentic_workflow_table": [
                {
                    "module": source,
                    "candidates": int(by_source_candidates.get(source, 0)),
                    "accepted": int(by_source_accepted.get(source, 0)),
                    "verifier_pass_rate": int(by_source_accepted.get(source, 0)) / float(max(by_source_candidates.get(source, 0), 1)),
                    "valid_lift": sum(lift_by_source.get(source, [0.0])) / float(max(len(lift_by_source.get(source, [])), 1)),
                    "explanation_faithfulness": explanation_faithfulness,
                }
                for source in sorted(by_source_candidates)
            ],
            "explanation_success_rate_by_source": {},
            "explanation_coverage": len(explanations) / float(max(len(accepted), 1)),
            "tool_success_rate": 1.0,
            "candidate_efficiency": len(accepted) / float(max(len(candidates), 1)),
            "cost_per_accepted_rule": None,
            "reflection_gain": None,
            "runtime_overhead": None,
            "ca_rgs_summary": ca_summary,
        }
        self.record_tool_call("summarize_workflow", candidates=len(candidates), accepted=len(accepted))
        return report


def write_workflow_summary(output_dir, dataset: str, report: Dict, name: str = "cargo_summary") -> str:
    path = Path(output_dir) / dataset / "reports" / f"{name}.json"
    write_json(path, report)
    return str(path)
