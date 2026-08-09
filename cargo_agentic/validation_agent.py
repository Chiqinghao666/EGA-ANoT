import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from atomic_conflict_selection import beta_binomial_direction_stats
from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import read_dataclass_jsonl, write_json, write_jsonl
from cargo_agentic.schemas import CargoCandidate, CargoEvidenceSummary, CargoValidation
from tqdm import tqdm


class ValidationAgent(BaseCargoAgent):
    input_schema = "ValidationAgentInput"
    output_schema = "List[CargoValidation]"
    tool_manifest = ["Beta-Binomial posterior", "MDL gain calculator", "valid enrichment filters"]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("ValidationAgent", output_dir, run_id)

    def _run(self, input_artifact):
        candidates = {
            item.candidate_id: item
            for item in read_dataclass_jsonl(input_artifact["candidates_path"], CargoCandidate)
        }
        summaries = list(read_dataclass_jsonl(input_artifact["summaries_path"], CargoEvidenceSummary))
        split = input_artifact.get("validation_split", "valid")
        requested_kind = str(input_artifact.get("anomaly_kind", "auto"))
        if requested_kind not in {"auto", "time", "conceptual", "missing"}:
            raise ValueError("anomaly_kind must be auto, time, conceptual, or missing")
        by_candidate = {}
        for item in summaries:
            if item.split != split:
                continue
            candidate = candidates.get(item.candidate_id)
            if candidate is None:
                continue
            expected_kind = self._candidate_anomaly_kind(candidate, requested_kind)
            if item.anomaly_kind == expected_kind:
                by_candidate[item.candidate_id] = item
        config = {
            "min_anomaly_hits": int(input_artifact.get("min_anomaly_hits", 10)),
            "min_lift": float(input_artifact.get("min_lift", 1.25)),
            "min_auc": float(input_artifact.get("min_auc", 0.505)),
            "min_direction_probability": float(input_artifact.get("min_direction_probability", 0.90)),
            "min_rate_difference_lower": float(input_artifact.get("min_rate_difference_lower", 0.0)),
            "credibility": float(input_artifact.get("credibility", 0.95)),
            "min_mdl_gain": float(input_artifact.get("min_mdl_gain", 0.0)),
            "min_weight": float(input_artifact.get("min_weight", 0.05)),
            "max_weight": float(input_artifact.get("max_weight", 1.0)),
        }
        show_progress = bool(input_artifact.get("show_progress", True))
        validations = []
        for candidate_id, candidate in tqdm(
            candidates.items(),
            total=len(candidates),
            desc=f"{input_artifact['dataset']}-{split}-cargo-validation",
            unit="cand",
            disable=not show_progress,
        ):
            summary = by_candidate.get(candidate_id)
            if summary is None:
                summary = CargoEvidenceSummary(
                    candidate_id=candidate_id,
                    split=split,
                    normal_total=0,
                    anomaly_total=0,
                    normal_hits=0,
                    anomaly_hits=0,
                    normal_hit_rate=0.0,
                    anomaly_hit_rate=0.0,
                    lift=0.0,
                    auc=0.5,
                )
            validations.append(self._validate_candidate(candidate, summary, config))
        self.record_tool_call("validate_candidates", split=split, candidates=len(validations))
        return validations

    @staticmethod
    def _candidate_anomaly_kind(candidate: CargoCandidate, requested_kind: str) -> str:
        if requested_kind != "auto":
            return requested_kind
        if candidate.scope == "conceptual_atomic":
            return "conceptual"
        if candidate.scope == "missing_support":
            return "missing"
        return "time"

    def validate(self, output_artifact) -> None:
        super().validate(output_artifact)
        for item in output_artifact:
            if item.accepted and item.rejection_reasons:
                raise ValueError(f"accepted validation has rejection reasons: {item.candidate_id}")

    def _validate_candidate(
        self,
        candidate: CargoCandidate,
        summary: CargoEvidenceSummary,
        config: Dict[str, float],
    ) -> CargoValidation:
        if summary.normal_total > 0 and summary.anomaly_total > 0:
            posterior = beta_binomial_direction_stats(
                summary.anomaly_hits,
                summary.anomaly_total,
                summary.normal_hits,
                summary.normal_total,
                config["credibility"],
            )
        else:
            posterior = {
                "posterior_direction_probability": 0.0,
                "rate_difference_lower": -1.0,
                "rate_difference_upper": 1.0,
            }
        model_cost = self._model_cost(candidate)
        before = self._encoding_cost(summary.normal_total + summary.anomaly_total, summary.anomaly_total)
        hit_total = summary.normal_hits + summary.anomaly_hits
        after = model_cost + self._encoding_cost(hit_total, summary.anomaly_hits)
        mdl_gain = float(before - after)
        reasons = []
        if summary.anomaly_hits < config["min_anomaly_hits"]:
            reasons.append("insufficient_anomaly_hits")
        if summary.anomaly_hit_rate <= summary.normal_hit_rate:
            reasons.append("reverse_direction")
        if summary.lift < config["min_lift"]:
            reasons.append("insufficient_lift")
        if summary.auc < config["min_auc"]:
            reasons.append("insufficient_auc")
        if posterior["posterior_direction_probability"] < config["min_direction_probability"]:
            reasons.append("insufficient_direction_probability")
        if posterior["rate_difference_lower"] <= config["min_rate_difference_lower"]:
            reasons.append("nonpositive_credible_difference")
        if mdl_gain <= config["min_mdl_gain"]:
            reasons.append("insufficient_mdl_gain")
        raw_weight = max(0.0, math.log2(max(summary.lift, 1.0))) * max(0.0, posterior["posterior_direction_probability"])
        final_weight = max(config["min_weight"], min(config["max_weight"], raw_weight)) if not reasons else 0.0
        return CargoValidation(
            candidate_id=candidate.candidate_id,
            mdl_gain=mdl_gain,
            encoding_cost_before=float(before),
            encoding_cost_after=float(after),
            valid_lift=float(summary.lift),
            valid_auc=float(summary.auc),
            posterior_direction_probability=float(posterior["posterior_direction_probability"]),
            rate_difference_lower=float(posterior["rate_difference_lower"]),
            accepted=not reasons,
            rejection_reasons=reasons,
            final_weight=float(final_weight),
            source=candidate.source,
            scope=candidate.scope,
            metadata={
                "normal_hits": summary.normal_hits,
                "anomaly_hits": summary.anomaly_hits,
                "normal_hit_rate": summary.normal_hit_rate,
                "anomaly_hit_rate": summary.anomaly_hit_rate,
            },
        )

    def _model_cost(self, candidate: CargoCandidate) -> float:
        scope_cost = {
            "relation_pair": 2.0,
            "atomic_rule": 4.0,
            "atomic_gap": 5.0,
            "conceptual_atomic": 5.0,
            "missing_support": 5.0,
        }[candidate.scope]
        source_cost = {
            "symbolic": 1.0,
            "contrastive": 1.5,
            "conceptual": 1.5,
            "missing_support": 1.5,
            "llm": 2.0,
            "reflection": 1.5,
        }[candidate.source]
        return scope_cost + source_cost

    def _encoding_cost(self, total: int, anomaly_hits: int) -> float:
        if total <= 0:
            return 0.0
        rate = max(1e-12, min(1.0 - 1e-12, anomaly_hits / float(total)))
        return float(-anomaly_hits * math.log2(rate) - (total - anomaly_hits) * math.log2(1.0 - rate))


def write_validations(output_dir, dataset: str, validations: Sequence[CargoValidation], name: str = "full") -> Dict[str, str]:
    base = Path(output_dir) / dataset
    validation_path = base / "validation" / f"{name}.jsonl"
    accepted_path = base / "rules" / f"{name}_accepted.json"
    write_jsonl(validation_path, validations)
    accepted = [item.to_dict() for item in validations if item.accepted]
    write_json(accepted_path, accepted)
    return {"validation": str(validation_path), "accepted_rules": str(accepted_path)}
