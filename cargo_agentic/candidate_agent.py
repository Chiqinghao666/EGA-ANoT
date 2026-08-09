import json
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from atomic_conflict_graph import atomic_rule_key
from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import dataset_hash, read_dataclass_jsonl, write_jsonl
from cargo_agentic.schemas import CargoCandidate
from conceptual_error_rules import load_conceptual_rules
from contrastive_conflict_rules import load_contrastive_rules
from missing_support_rules import load_missing_support_rules
from tqdm import tqdm


def read_relation_names(dataset_dir) -> Dict[int, str]:
    path = Path(dataset_dir) / "relation2id.txt"
    names = {}
    if not path.exists():
        return names
    with path.open() as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                names[int(parts[-1])] = parts[0]
    return names


def _rule_list(rule):
    return list(rule) if isinstance(rule, tuple) else rule


def _require_input_path(path_value, source: str, option_name: str) -> Path:
    if not path_value:
        raise ValueError(f"source '{source}' requires {option_name}")
    path = Path(path_value)
    if not path.exists():
        raise FileNotFoundError(
            f"source '{source}' input file not found: {path}. "
            f"Either generate/provide this artifact first, or remove '{source}' from --sources."
        )
    return path


def _contrastive_view_id(rule) -> str:
    return str(getattr(rule, "view_id", "default"))


def _contrastive_view_weight(rule) -> float:
    return float(getattr(rule, "view_weight", 1.0))


class CandidateAgent(BaseCargoAgent):
    input_schema = "CandidateAgentInput"
    output_schema = "List[CargoCandidate]"
    tool_manifest = [
        "relation2id reader",
        "temporal_model.pickle reader",
        "contrastive rule loader",
        "frozen llm jsonl loader",
    ]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("CandidateAgent", output_dir, run_id)

    def _run(self, input_artifact):
        dataset = input_artifact["dataset"]
        dataset_dir = Path(input_artifact.get("dataset_dir", "data")) / dataset
        sources = set(input_artifact.get("sources", ["symbolic", "contrastive", "llm"]))
        max_relation_pairs = int(input_artifact.get("max_relation_pairs", 500))
        max_atomic_pairs = int(input_artifact.get("max_atomic_pairs", 1000))
        show_progress = bool(input_artifact.get("show_progress", True))
        contrastive_rules_path = None
        conceptual_rules_path = None
        missing_support_rules_path = None
        llm_candidates_path = None
        if "contrastive" in sources:
            contrastive_rules_path = _require_input_path(
                input_artifact.get("contrastive_rules_path"),
                "contrastive",
                "--contrastive-rules-path",
            )
        if "llm" in sources:
            llm_candidates_path = _require_input_path(
                input_artifact.get("llm_candidates_path"),
                "llm",
                "--llm-candidates-path",
            )
        if "conceptual" in sources:
            conceptual_rules_path = _require_input_path(
                input_artifact.get("conceptual_error_rules_path"),
                "conceptual",
                "--conceptual-error-rules-path",
            )
        if "missing_support" in sources:
            missing_support_rules_path = _require_input_path(
                input_artifact.get("missing_support_rules_path"),
                "missing_support",
                "--missing-support-rules-path",
            )
        ds_hash = dataset_hash(dataset_dir)
        candidates: List[CargoCandidate] = []
        if "symbolic" in sources:
            candidates.extend(self._symbolic_relation_candidates(dataset, dataset_dir, ds_hash, max_relation_pairs, show_progress))
            candidates.extend(self._symbolic_atomic_candidates(dataset, dataset_dir, ds_hash, max_atomic_pairs, show_progress))
        if "contrastive" in sources:
            candidates.extend(
                self._contrastive_candidates(
                    dataset,
                    ds_hash,
                    contrastive_rules_path,
                    show_progress,
                )
            )
        if "conceptual" in sources:
            candidates.extend(self._conceptual_candidates(dataset, ds_hash, conceptual_rules_path, show_progress))
        if "missing_support" in sources:
            candidates.extend(self._missing_support_candidates(dataset, ds_hash, missing_support_rules_path, show_progress))
        if "llm" in sources:
            candidates.extend(
                self._llm_candidates(
                    dataset,
                    ds_hash,
                    llm_candidates_path,
                    show_progress,
                )
            )
        deduped = {}
        for candidate in candidates:
            deduped[candidate.candidate_id] = candidate
        result = list(deduped.values())
        self.record_tool_call(
            "build_candidates",
            dataset=dataset,
            sources=sorted(sources),
            candidates=len(result),
        )
        return result

    def validate(self, output_artifact) -> None:
        super().validate(output_artifact)
        seen = set()
        for candidate in output_artifact:
            if candidate.candidate_id in seen:
                raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
            seen.add(candidate.candidate_id)

    def _symbolic_relation_candidates(
        self,
        dataset: str,
        dataset_dir: Path,
        ds_hash: str,
        max_relation_pairs: int,
        show_progress: bool = True,
    ) -> List[CargoCandidate]:
        relation_names = read_relation_names(dataset_dir)
        relations = sorted(relation_names)
        candidates = []
        total_pairs = len(relations) * max(0, len(relations) - 1)
        progress_total = min(max_relation_pairs, total_pairs)
        progress = tqdm(
            total=progress_total,
            desc=f"{dataset}-cargo-symbolic-relation-candidates",
            unit="cand",
            disable=not show_progress,
        )
        try:
            for precedent in relations:
                for target in relations:
                    if precedent == target:
                        continue
                    reason = (
                        f"Symbolic relation-pair hypothesis: relation {relation_names.get(precedent, precedent)} "
                        f"may contradict later relation {relation_names.get(target, target)} under same-pair binding."
                    )
                    candidate_id = CargoCandidate.make_id(
                        dataset,
                        "symbolic",
                        "relation_pair",
                        precedent,
                        target,
                        "same_pair",
                    )
                    candidates.append(
                        CargoCandidate(
                            candidate_id=candidate_id,
                            dataset=dataset,
                            dataset_hash=ds_hash,
                            source="symbolic",
                            scope="relation_pair",
                            polarity="conflict",
                            precedent_rule=int(precedent),
                            target_rule=int(target),
                            temporal_direction="precedent_before_target",
                            binding_type="same_pair",
                            binding={"subject": True, "object": True, "allow_inverse": True},
                            gap_lower=None,
                            gap_upper=None,
                            confidence_prior=None,
                            reason=reason,
                            proposer_trace_id=self.run_id,
                            prompt_version=None,
                            metadata={
                                "precedent_relation_name": relation_names.get(precedent),
                                "target_relation_name": relation_names.get(target),
                            },
                        )
                    )
                    progress.update(1)
                    if len(candidates) >= max_relation_pairs:
                        return candidates
        finally:
            progress.close()
        return candidates

    def _conceptual_candidates(self, dataset: str, ds_hash: str, rules_path, show_progress: bool = True) -> List[CargoCandidate]:
        rules = load_conceptual_rules(rules_path)
        candidates = []
        for rule in tqdm(rules, desc=f"{dataset}-cargo-conceptual-candidates", unit="rule", disable=not show_progress):
            precedent = [list(item) for item in rule.normal_counterparts]
            target = _rule_list(rule.bad_rule)
            candidate_id = CargoCandidate.make_id(
                dataset,
                "conceptual",
                "conceptual_atomic",
                precedent,
                target,
                "custom",
            )
            candidates.append(
                CargoCandidate(
                    candidate_id=candidate_id,
                    dataset=dataset,
                    dataset_hash=ds_hash,
                    source="conceptual",
                    scope="conceptual_atomic",
                    polarity="conflict",
                    precedent_rule=precedent,
                    target_rule=target,
                    temporal_direction="bidirectional",
                    binding_type="custom",
                    binding={"rule_axis": rule.conflict_axis, "feature_type": rule.feature_type},
                    gap_lower=None,
                    gap_upper=None,
                    confidence_prior=float(rule.weight),
                    reason=f"Conceptual incompatibility candidate on {rule.conflict_axis}.",
                    proposer_trace_id=self.run_id,
                    prompt_version=None,
                    metadata={"rule": rule.to_dict() if hasattr(rule, "to_dict") else None, "source_path": str(rules_path)},
                )
            )
            candidates[-1].metadata["bad_rule"] = list(rule.bad_rule)
            candidates[-1].metadata["normal_counterparts"] = [list(item) for item in rule.normal_counterparts]
            candidates[-1].metadata["conflict_axis"] = rule.conflict_axis
            candidates[-1].metadata["feature_type"] = rule.feature_type
            candidates[-1].metadata["counterpart_support"] = rule.counterpart_support
            candidates[-1].metadata["bad_rule_normal_support"] = rule.bad_rule_normal_support
            candidates[-1].metadata["counterpart_margin"] = rule.counterpart_margin
        return candidates

    def _missing_support_candidates(self, dataset: str, ds_hash: str, rules_path, show_progress: bool = True) -> List[CargoCandidate]:
        rules = load_missing_support_rules(rules_path)
        candidates = []
        for rule in tqdm(rules, desc=f"{dataset}-cargo-missing-support-candidates", unit="rule", disable=not show_progress):
            candidate_id = CargoCandidate.make_id(
                dataset,
                "missing_support",
                "missing_support",
                _rule_list(rule.context_rule),
                _rule_list(rule.target_rule),
                rule.role,
                rule.gap_lower,
                rule.gap_upper,
            )
            candidates.append(
                CargoCandidate(
                    candidate_id=candidate_id,
                    dataset=dataset,
                    dataset_hash=ds_hash,
                    source="missing_support",
                    scope="missing_support",
                    polarity="support",
                    precedent_rule=_rule_list(rule.context_rule),
                    target_rule=_rule_list(rule.target_rule),
                    temporal_direction="precedent_before_target",
                    binding_type="same_pair" if rule.role == "pair" else "custom",
                    binding={"role": rule.role},
                    gap_lower=rule.gap_lower,
                    gap_upper=rule.gap_upper,
                    confidence_prior=float(rule.weight),
                    reason=f"Missing support candidate with {rule.role} context evidence.",
                    proposer_trace_id=self.run_id,
                    prompt_version=None,
                    metadata={
                        "role": rule.role,
                        "context_rule": list(rule.context_rule),
                        "target_rule": list(rule.target_rule),
                        "source_path": str(rules_path),
                    },
                )
            )
        return candidates

    def _symbolic_atomic_candidates(
        self,
        dataset: str,
        dataset_dir: Path,
        ds_hash: str,
        max_atomic_pairs: int,
        show_progress: bool = True,
    ) -> List[CargoCandidate]:
        model_path = dataset_dir / "temporal_model.pickle"
        if not model_path.exists():
            return []
        temporal_model = pickle.load(open(model_path, "rb"))
        atomic_rules = sorted(
            rule
            for rule in temporal_model.nodes
            if isinstance(rule, tuple) and len(rule) == 4
        )
        candidates = []
        by_context: Dict[tuple, List[tuple]] = {}
        for rule in atomic_rules:
            by_context.setdefault((rule[0], rule[2], rule[3]), []).append(rule)
        total_pairs = sum(len(rules) * max(0, len(rules) - 1) for rules in by_context.values())
        progress_total = min(max_atomic_pairs, total_pairs)
        progress = tqdm(
            total=progress_total,
            desc=f"{dataset}-cargo-symbolic-atomic-candidates",
            unit="cand",
            disable=not show_progress,
        )
        try:
            for context, rules in sorted(by_context.items()):
                for precedent in rules:
                    for target in rules:
                        if precedent == target:
                            continue
                        candidate_id = CargoCandidate.make_id(
                            dataset,
                            "symbolic",
                            "atomic_rule",
                            _rule_list(precedent),
                            _rule_list(target),
                            "same_pair",
                        )
                        candidates.append(
                            CargoCandidate(
                                candidate_id=candidate_id,
                                dataset=dataset,
                                dataset_hash=ds_hash,
                                source="symbolic",
                                scope="atomic_rule",
                                polarity="conflict",
                                precedent_rule=_rule_list(precedent),
                                target_rule=_rule_list(target),
                                temporal_direction="precedent_before_target",
                                binding_type="same_pair",
                                binding={"subject": True, "object": True, "allow_inverse": False},
                                gap_lower=None,
                                gap_upper=None,
                                confidence_prior=None,
                                reason=f"Symbolic atomic-rule hypothesis in context {context}.",
                                proposer_trace_id=self.run_id,
                                prompt_version=None,
                                metadata={
                                    "precedent_rule_key": atomic_rule_key(precedent),
                                    "target_rule_key": atomic_rule_key(target),
                                },
                            )
                        )
                        progress.update(1)
                        if len(candidates) >= max_atomic_pairs:
                            return candidates
        finally:
            progress.close()
        return candidates

    def _contrastive_candidates(self, dataset: str, ds_hash: str, rules_path, show_progress: bool = True) -> List[CargoCandidate]:
        rules = load_contrastive_rules(rules_path)
        candidates = []
        for rule in tqdm(
            rules,
            desc=f"{dataset}-cargo-contrastive-candidates",
            unit="rule",
            disable=not show_progress,
        ):
            candidate_id = CargoCandidate.make_id(
                dataset,
                "contrastive",
                "atomic_gap",
                _rule_list(rule.predecessor_rule),
                _rule_list(rule.target_rule),
                "same_pair",
                rule.gap_lower,
                rule.gap_upper,
            )
            candidates.append(
                CargoCandidate(
                    candidate_id=candidate_id,
                    dataset=dataset,
                    dataset_hash=ds_hash,
                    source="contrastive",
                    scope="atomic_gap",
                    polarity="conflict",
                    precedent_rule=_rule_list(rule.predecessor_rule),
                    target_rule=_rule_list(rule.target_rule),
                    temporal_direction="precedent_before_target",
                    binding_type="same_pair",
                    binding={"subject": True, "object": True, "allow_inverse": False},
                    gap_lower=rule.gap_lower,
                    gap_upper=rule.gap_upper,
                    confidence_prior=float(rule.weight),
                    reason=f"Contrastive time-error candidate from view {_contrastive_view_id(rule)}.",
                    proposer_trace_id=self.run_id,
                    prompt_version=None,
                    metadata={
                        "view_id": _contrastive_view_id(rule),
                        "view_weight": _contrastive_view_weight(rule),
                        "source_rule_weight": rule.weight,
                        "source_path": str(rules_path),
                    },
                )
            )
        return candidates

    def _llm_candidates(self, dataset: str, ds_hash: str, path, show_progress: bool = True) -> List[CargoCandidate]:
        result = []
        items = list(read_dataclass_jsonl(path, CargoCandidate))
        for item in tqdm(
            items,
            desc=f"{dataset}-cargo-llm-candidates",
            unit="cand",
            disable=not show_progress,
        ):
            if item.dataset != dataset:
                raise ValueError(f"LLM candidate dataset mismatch: {item.dataset} != {dataset}")
            if item.source != "llm":
                raise ValueError("LLM candidate file must contain source='llm'")
            if item.dataset_hash not in ("", ds_hash):
                raise ValueError("LLM candidate dataset_hash does not match current dataset")
            result.append(item)
        return result


def write_candidates_by_source(output_dir, dataset: str, candidates: Sequence[CargoCandidate]) -> Dict[str, str]:
    output_dir = Path(output_dir) / dataset / "candidates"
    output_dir.mkdir(parents=True, exist_ok=True)
    by_source: Dict[str, List[CargoCandidate]] = {}
    for candidate in candidates:
        by_source.setdefault(candidate.source, []).append(candidate)
    paths = {}
    for source, rows in by_source.items():
        path = output_dir / f"{source}.jsonl"
        write_jsonl(path, rows)
        paths[source] = str(path)
    full_path = output_dir / "full.jsonl"
    write_jsonl(full_path, candidates)
    paths["full"] = str(full_path)
    return paths
