from pathlib import Path
from typing import Dict, List

from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import read_dataclass_jsonl, write_json
from cargo_agentic.schemas import CargoCandidate, CargoValidation
from tqdm import tqdm


class ScoringAgent(BaseCargoAgent):
    input_schema = "ScoringAgentInput"
    output_schema = "CargoScoringArtifacts"
    tool_manifest = ["accepted rule adapter", "CA-RGS command builder"]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("ScoringAgent", output_dir, run_id)

    def _run(self, input_artifact):
        dataset = input_artifact["dataset"]
        candidates = {
            item.candidate_id: item
            for item in read_dataclass_jsonl(input_artifact["candidates_path"], CargoCandidate)
        }
        validations = [
            item
            for item in read_dataclass_jsonl(input_artifact["validation_path"], CargoValidation)
            if item.accepted
        ]
        show_progress = bool(input_artifact.get("show_progress", True))
        base = Path(self.output_dir) / dataset / "rules"
        relation_rules = []
        atomic_rules = []
        contrastive_rules = []
        conceptual_rules = []
        missing_support_rules = []
        for validation in tqdm(
            validations,
            desc=f"{dataset}-cargo-rule-adapter",
            unit="rule",
            disable=not show_progress,
        ):
            candidate = candidates.get(validation.candidate_id)
            if candidate is None:
                continue
            if candidate.scope == "relation_pair":
                relation_rules.append(self._relation_rule(candidate, validation))
            elif candidate.scope == "atomic_rule":
                atomic_rules.append(self._atomic_rule(candidate, validation))
            elif candidate.scope == "atomic_gap":
                contrastive_rules.append(self._contrastive_rule(candidate, validation))
            elif candidate.scope == "conceptual_atomic":
                conceptual_rules.append(self._conceptual_rule(candidate, validation))
            elif candidate.scope == "missing_support":
                missing_support_rules.append(self._missing_support_rule(candidate, validation))
        paths = {}
        relation_path = base / "cargo_relation_conflicts.json"
        atomic_path = base / "cargo_atomic_conflicts.json"
        contrastive_path = base / "cargo_contrastive_conflicts.json"
        conceptual_path = base / "cargo_conceptual_error_rules.json"
        missing_support_path = base / "cargo_missing_support_rules.json"
        write_json(relation_path, relation_rules)
        write_json(atomic_path, atomic_rules)
        write_json(contrastive_path, contrastive_rules)
        write_json(conceptual_path, conceptual_rules)
        write_json(missing_support_path, missing_support_rules)
        paths["conflict_rules_path"] = str(relation_path)
        paths["atomic_conflict_rules_path"] = str(atomic_path)
        paths["contrastive_conflict_rules_path"] = str(contrastive_path)
        paths["conceptual_error_rules_path"] = str(conceptual_path)
        paths["missing_support_rules_path"] = str(missing_support_path)
        paths["evaluate_command"] = (
            "python scripts/evaluate_ca_rgs.py "
            f"--dataset {dataset} "
            f"--conflict-rules-path {relation_path} "
            f"--atomic-conflict-rules-path {atomic_path} "
            f"--contrastive-conflict-rules-path {contrastive_path} "
            f"--conceptual-error-rules-path {conceptual_path} "
            f"--missing-contrastive-support-rules-path {missing_support_path} "
            "--no-manual-conflict-rules "
            "--write-rows"
        )
        self.record_tool_call(
            "adapt_rules",
            relation_rules=len(relation_rules),
            atomic_rules=len(atomic_rules),
            contrastive_rules=len(contrastive_rules),
            conceptual_rules=len(conceptual_rules),
            missing_support_rules=len(missing_support_rules),
        )
        return paths

    def _relation_rule(self, candidate: CargoCandidate, validation: CargoValidation) -> Dict:
        return {
            "conflict_relation": int(candidate.precedent_rule),
            "target_relation": int(candidate.target_rule),
            "weight": float(validation.final_weight),
            "conflict_type": "cargo_relation",
            "scope": "pair" if candidate.binding_type in {"same_pair", "shared_entity"} else "subject_state",
            "window": candidate.gap_upper,
            "source": candidate.candidate_id,
            "meta": validation.to_dict(),
        }

    def _atomic_rule(self, candidate: CargoCandidate, validation: CargoValidation) -> Dict:
        return {
            "predecessor_rule": list(candidate.precedent_rule),
            "target_rule": list(candidate.target_rule),
            "weight": float(validation.final_weight),
            "window": candidate.gap_upper,
            "conflict_type": "cargo_atomic",
            "scope": "atomic_rule",
            "source": candidate.candidate_id,
            "meta": validation.to_dict(),
        }

    def _contrastive_rule(self, candidate: CargoCandidate, validation: CargoValidation) -> Dict:
        validation_payload = validation.to_dict()
        numeric_meta = {
            key: float(value)
            for key, value in validation_payload.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        numeric_meta.update(
            {
                f"cargo_{key}": float(value)
                for key, value in validation.metadata.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        return {
            "predecessor_rule": list(candidate.precedent_rule),
            "target_rule": list(candidate.target_rule),
            "gap_lower": int(candidate.gap_lower or 0),
            "gap_upper": candidate.gap_upper,
            "weight": float(validation.final_weight),
            "source": candidate.candidate_id,
            "conflict_type": "cargo_atomic_gap",
            "scope": "atomic_gap",
            "view_id": str(candidate.metadata.get("view_id", "cargo")),
            "view_weight": float(candidate.metadata.get("view_weight", 1.0)),
            "meta": numeric_meta,
        }

    def _conceptual_rule(self, candidate: CargoCandidate, validation: CargoValidation) -> Dict:
        return {
            "bad_rule": list((candidate.metadata or {}).get("bad_rule", candidate.target_rule)),
            "normal_counterparts": [list(item) for item in (candidate.metadata or {}).get("normal_counterparts", candidate.precedent_rule or [])],
            "conflict_axis": str((candidate.metadata or {}).get("conflict_axis", candidate.binding.get("rule_axis", "relation_corruption"))),
            "feature_type": str((candidate.metadata or {}).get("feature_type", candidate.binding.get("feature_type", "type_relation_incompatibility"))),
            "counterpart_support": int((candidate.metadata or {}).get("counterpart_support", 0)),
            "bad_rule_normal_support": int((candidate.metadata or {}).get("bad_rule_normal_support", 0)),
            "counterpart_margin": float((candidate.metadata or {}).get("counterpart_margin", 0.0)),
            "weight": float(validation.final_weight),
            "source": candidate.candidate_id,
            "scope": "conceptual_atomic",
            "meta": self._numeric_validation_meta(validation),
        }

    def _missing_support_rule(self, candidate: CargoCandidate, validation: CargoValidation) -> Dict:
        return {
            "context_rule": list((candidate.metadata or {}).get("context_rule", candidate.precedent_rule)),
            "target_rule": list((candidate.metadata or {}).get("target_rule", candidate.target_rule)),
            "role": str((candidate.metadata or {}).get("role", candidate.binding.get("role", "pair"))),
            "gap_lower": int(candidate.gap_lower or 0),
            "gap_upper": candidate.gap_upper,
            "weight": float(validation.final_weight),
            "source": candidate.candidate_id,
            "scope": "missing_contrastive_support",
            "meta": self._numeric_validation_meta(validation),
        }

    def _numeric_validation_meta(self, validation: CargoValidation) -> Dict:
        payload = validation.to_dict()
        numeric_meta = {
            key: float(value)
            for key, value in payload.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        numeric_meta.update(
            {
                f"cargo_{key}": float(value)
                for key, value in validation.metadata.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        return numeric_meta
