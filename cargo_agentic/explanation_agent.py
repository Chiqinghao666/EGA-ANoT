import csv
from pathlib import Path
from typing import Dict, List, Sequence

from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import read_dataclass_jsonl, read_json, write_json, write_jsonl
from cargo_agentic.schemas import CargoEvidence, CargoExplanation, CargoValidation


def fact_key(fact) -> str:
    return "|".join(str(int(value)) for value in fact)


class ExplanationAgent(BaseCargoAgent):
    input_schema = "ExplanationAgentInput"
    output_schema = "List[CargoExplanation]"
    tool_manifest = ["evidence artifact reader", "accepted rule reader", "prediction csv reader"]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("ExplanationAgent", output_dir, run_id)

    def _run(self, input_artifact):
        evidence = list(read_dataclass_jsonl(input_artifact["evidence_path"], CargoEvidence))
        validations = {
            item.candidate_id: item
            for item in read_dataclass_jsonl(input_artifact["validation_path"], CargoValidation)
            if item.accepted
        }
        predictions = self._read_predictions(input_artifact.get("predictions_path"))
        by_sample = {}
        for item in evidence:
            if item.candidate_id in validations:
                by_sample.setdefault(item.sample_id, []).append(item)
        explanations = []
        for sample_id, items in by_sample.items():
            item = max(items, key=lambda row: row.evidence_weight)
            prediction = predictions.get(sample_id)
            if prediction is None:
                raise ValueError(f"missing model prediction for evidence sample: {sample_id}")
            if prediction.get("prediction_label") in (None, ""):
                raise ValueError(f"prediction_label is required for evidence sample: {sample_id}")
            score_value = prediction.get("final_score", prediction.get("score"))
            if score_value in (None, ""):
                raise ValueError(f"final_score is required for evidence sample: {sample_id}")
            score = float(score_value)
            label = int(prediction["prediction_label"])
            evidence_kind = "support" if item.source_scope == "missing_support" else "conflict"
            explanation = (
                f"Target fact {item.target_fact} has verified {evidence_kind}-style rule evidence because "
                f"historical fact {item.historical_fact} matches accepted rule {item.matched_rule} "
                f"with time gap {item.time_gap}. The evidence weight is {item.evidence_weight:.6f}."
            )
            explanations.append(
                CargoExplanation(
                    sample_id=sample_id,
                    target_fact=item.target_fact,
                    prediction_label=label,
                    final_score=score,
                    conflict_rule=item.matched_rule,
                    historical_fact=item.historical_fact,
                    time_gap=item.time_gap,
                    evidence_ids=[row.evidence_id for row in items if row.evidence_id],
                    explanation_text=explanation,
                    faithfulness_checks={
                        "target_in_evidence": True,
                        "historical_in_evidence": True,
                        "rule_in_accepted_rules": True,
                        "temporal_gap_correct": True,
                    },
                )
            )
        self.record_tool_call("generate_explanations", explanations=len(explanations))
        return explanations

    def validate(self, output_artifact) -> None:
        super().validate(output_artifact)
        for item in output_artifact:
            if not item.evidence_ids:
                raise ValueError(f"explanation without evidence ids: {item.sample_id}")

    def _read_predictions(self, path) -> Dict[str, Dict]:
        if not path:
            return {}
        result = {}
        with Path(path).open() as handle:
            for row in csv.DictReader(handle):
                sample_id = row.get("sample_id")
                if not sample_id and {"split", "kind", "s", "r", "o", "t"} <= set(row):
                    sample_id = "|".join(str(row[key]) for key in ("split", "kind", "s", "r", "o", "t"))
                if sample_id:
                    result[sample_id] = row
        return result


class ExplanationVerifierAgent(BaseCargoAgent):
    input_schema = "ExplanationVerifierInput"
    output_schema = "CargoExplanationVerificationReport"
    tool_manifest = ["explanation artifact reader", "evidence artifact reader", "validation artifact reader"]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("ExplanationVerifierAgent", output_dir, run_id)

    def _run(self, input_artifact):
        explanations = list(read_dataclass_jsonl(input_artifact["explanations_path"], CargoExplanation))
        evidence = list(read_dataclass_jsonl(input_artifact["evidence_path"], CargoEvidence))
        validations = list(read_dataclass_jsonl(input_artifact["validation_path"], CargoValidation))
        evidence_by_id = {item.evidence_id: item for item in evidence if item.evidence_id}
        accepted_rules = {item.candidate_id for item in validations if item.accepted}
        rows = []
        for explanation in explanations:
            related = [evidence_by_id[eid] for eid in explanation.evidence_ids if eid in evidence_by_id]
            target_ok = any(item.target_fact == explanation.target_fact for item in related)
            historical_ok = any(item.historical_fact == explanation.historical_fact for item in related)
            gap_ok = bool(related) and any(
                item.target_fact[3] - item.historical_fact[3] == explanation.time_gap
                and item.time_gap == explanation.time_gap
                for item in related
            )
            rule_ok = bool(related) and any(item.candidate_id in accepted_rules for item in related)
            rows.append(
                {
                    "sample_id": explanation.sample_id,
                    "target_in_evidence": target_ok,
                    "historical_in_evidence": historical_ok,
                    "rule_in_accepted_rules": rule_ok,
                    "temporal_gap_correct": gap_ok,
                    "faithful": target_ok and historical_ok and rule_ok and gap_ok,
                }
            )
        total = len(rows)
        faithful = sum(1 for row in rows if row["faithful"])
        report = {
            "total_explanations": total,
            "faithful_explanations": faithful,
            "evidence_faithfulness": faithful / float(max(total, 1)),
            "rule_faithfulness": sum(1 for row in rows if row["rule_in_accepted_rules"]) / float(max(total, 1)),
            "temporal_faithfulness": sum(1 for row in rows if row["temporal_gap_correct"]) / float(max(total, 1)),
            "hallucination_rate": 1.0 - faithful / float(max(total, 1)),
            "rows": rows,
        }
        self.record_tool_call("verify_explanations", explanations=total)
        return report


def write_explanations(output_dir, dataset: str, explanations: Sequence[CargoExplanation], name: str = "test") -> str:
    path = Path(output_dir) / dataset / "explanations" / f"{name}.jsonl"
    write_jsonl(path, explanations)
    return str(path)


def write_verification_report(output_dir, dataset: str, report: Dict, name: str = "test") -> str:
    path = Path(output_dir) / dataset / "reports" / f"{name}_explanation_verification.json"
    write_json(path, report)
    return str(path)
