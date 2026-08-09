from collections import Counter
from pathlib import Path
from typing import Dict, Sequence

from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import read_dataclass_jsonl, write_json
from cargo_agentic.schemas import CargoReflection, CargoValidation


class ReflectionAgent(BaseCargoAgent):
    input_schema = "ReflectionAgentInput"
    output_schema = "CargoReflection"
    tool_manifest = ["validation reader", "prediction error reader", "memory writer"]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("ReflectionAgent", output_dir, run_id)

    def _run(self, input_artifact):
        validations = list(read_dataclass_jsonl(input_artifact["validation_path"], CargoValidation))
        failed = [item.to_dict() for item in validations if not item.accepted][:100]
        high_normal = [
            item.to_dict()
            for item in validations
            if item.accepted and item.metadata.get("normal_hit_rate", 0.0) > item.metadata.get("anomaly_hit_rate", 0.0)
        ]
        rejection_counts = Counter(reason for item in validations for reason in item.rejection_reasons)
        reflection = CargoReflection(
            run_id=self.run_id,
            failed_candidates=failed,
            false_positive_rules=high_normal,
            false_negative_cases=[],
            accepted_rule_failures=high_normal,
            next_candidate_strategy={
                "reduce_reasons": dict(rejection_counts),
                "recommendation": "increase evidence retrieval coverage for sources with high insufficient_anomaly_hits",
            },
            memory_updates=[
                {
                    "type": "rejection_summary",
                    "counts": dict(rejection_counts),
                }
            ],
        )
        self.record_tool_call("reflect", failed_candidates=len(failed), accepted_rule_failures=len(high_normal))
        return reflection


def write_reflection(output_dir, dataset: str, reflection: CargoReflection, name: str = "full") -> str:
    path = Path(output_dir) / dataset / "reports" / f"{name}_reflection.json"
    write_json(path, reflection.to_dict())
    return str(path)
