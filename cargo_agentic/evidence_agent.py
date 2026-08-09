import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from anomaly_detector import AnomalyDetector
from atomic_conflict_evidence import AtomicConflictEvidenceExtractor
from atomic_conflict_graph import AtomicConflictRule, write_atomic_conflict_rules_json
from cargo_agentic.agents import BaseCargoAgent
from cargo_agentic.io_utils import read_dataclass_jsonl, stable_hash, write_jsonl
from cargo_agentic.schemas import CargoCandidate, CargoEvidence, CargoEvidenceSummary
from conceptual_error_evidence import ConceptualErrorEvidenceExtractor
from conceptual_error_rules import ConceptualErrorRule, write_conceptual_rules_json
from conflict_evidence import ConflictEvidenceConfig, ConflictEvidenceExtractor, ConflictRule
from contrastive_conflict_evidence import ContrastiveConflictEvidenceExtractor
from contrastive_conflict_rules import ContrastiveConflictRule, write_contrastive_rules_json
from missing_contrastive_support_evidence import MissingContrastiveSupportEvidenceExtractor
from missing_support_rules import MissingSupportRule, write_missing_support_rules_json
from scripts.evaluate_anot_valid_protocol import group_by_time, load_split_anomalies, read_facts
from tqdm import tqdm


Fact = Tuple[int, int, int, int]


def sample_id(split: str, anomaly_kind: str, edge: Fact) -> str:
    return "|".join((split, anomaly_kind, *(str(int(value)) for value in edge)))


def _candidate_rule_id(candidate: CargoCandidate) -> str:
    return candidate.candidate_id


def _as_atomic_rule(value):
    if len(value) != 4:
        raise ValueError(f"atomic rule must have four fields: {value!r}")
    return (int(value[0]), int(value[1]), int(value[2]), str(value[3]))


class CandidateEvidenceMatcher:
    def __init__(self, detector, candidates: Sequence[CargoCandidate], temp_dir):
        self.detector = detector
        self.graph = detector.temporal_model.model.graph
        self.temp_dir = Path(temp_dir)
        self.relation_rules = {}
        self.atomic_rules = {}
        self.atomic_gap_rules = {}
        self.conceptual_rules = {}
        self.missing_support_rules = {}
        for candidate in candidates:
            if candidate.scope == "relation_pair":
                self.relation_rules[candidate.candidate_id] = self._relation_rule(candidate)
            elif candidate.scope == "atomic_rule":
                self.atomic_rules[candidate.candidate_id] = self._atomic_rule(candidate)
            elif candidate.scope == "atomic_gap":
                self.atomic_gap_rules[candidate.candidate_id] = self._atomic_gap_rule(candidate)
            elif candidate.scope == "conceptual_atomic":
                self.conceptual_rules[candidate.candidate_id] = self._conceptual_rule(candidate)
            elif candidate.scope == "missing_support":
                self.missing_support_rules[candidate.candidate_id] = self._missing_support_rule(candidate)
        self.relation_extractor = self._relation_extractor()
        self.atomic_extractor = self._atomic_extractor()
        self.atomic_gap_extractor = self._atomic_gap_extractor()
        self.conceptual_extractor = self._conceptual_extractor()
        self.missing_support_extractor = self._missing_support_extractor()

    def _relation_rule(self, candidate: CargoCandidate) -> ConflictRule:
        return ConflictRule(
            conflict_relation=int(candidate.precedent_rule),
            target_relation=int(candidate.target_rule),
            weight=float(candidate.confidence_prior or 1.0),
            conflict_type="cargo_relation",
            scope="pair" if candidate.binding_type in {"same_pair", "shared_entity"} else "subject_state",
            window=candidate.gap_upper,
            source=candidate.candidate_id,
        )

    def _atomic_rule(self, candidate: CargoCandidate) -> AtomicConflictRule:
        return AtomicConflictRule(
            predecessor_rule=_as_atomic_rule(candidate.precedent_rule),
            target_rule=_as_atomic_rule(candidate.target_rule),
            weight=float(candidate.confidence_prior or 1.0),
            window=candidate.gap_upper,
            conflict_type="cargo_atomic",
            source=candidate.candidate_id,
            meta={"gap_lower": float(candidate.gap_lower or 0)},
        )

    def _atomic_gap_rule(self, candidate: CargoCandidate) -> ContrastiveConflictRule:
        kwargs = {
            "predecessor_rule": _as_atomic_rule(candidate.precedent_rule),
            "target_rule": _as_atomic_rule(candidate.target_rule),
            "gap_lower": int(candidate.gap_lower or 0),
            "gap_upper": None if candidate.gap_upper is None else int(candidate.gap_upper),
            "weight": float(candidate.confidence_prior or 1.0),
            "source": candidate.candidate_id,
            "conflict_type": "cargo_atomic_gap",
        }
        fields = getattr(ContrastiveConflictRule, "__dataclass_fields__", {})
        if "view_id" in fields:
            kwargs["view_id"] = str(candidate.metadata.get("view_id", "cargo"))
        if "view_weight" in fields:
            kwargs["view_weight"] = float(candidate.metadata.get("view_weight", 1.0))
        return ContrastiveConflictRule(**kwargs)

    def _conceptual_rule(self, candidate: CargoCandidate) -> ConceptualErrorRule:
        metadata = candidate.metadata or {}
        return ConceptualErrorRule(
            bad_rule=_as_atomic_rule(metadata.get("bad_rule", candidate.target_rule)),
            normal_counterparts=tuple(_as_atomic_rule(rule) for rule in metadata.get("normal_counterparts", candidate.precedent_rule or ())),
            conflict_axis=str(metadata.get("conflict_axis", candidate.binding.get("rule_axis", "relation_corruption"))),
            feature_type=str(metadata.get("feature_type", candidate.binding.get("feature_type", "type_relation_incompatibility"))),
            counterpart_support=int(metadata.get("counterpart_support", 0)),
            bad_rule_normal_support=int(metadata.get("bad_rule_normal_support", 0)),
            counterpart_margin=float(metadata.get("counterpart_margin", 0.0)),
            weight=float(candidate.confidence_prior or 1.0),
            source=candidate.candidate_id,
        )

    def _missing_support_rule(self, candidate: CargoCandidate) -> MissingSupportRule:
        role = str((candidate.metadata or {}).get("role", candidate.binding.get("role", "pair")))
        return MissingSupportRule(
            context_rule=_as_atomic_rule((candidate.metadata or {}).get("context_rule", candidate.precedent_rule)),
            target_rule=_as_atomic_rule((candidate.metadata or {}).get("target_rule", candidate.target_rule)),
            role=role,
            gap_lower=int(candidate.gap_lower or 0),
            gap_upper=None if candidate.gap_upper is None else int(candidate.gap_upper),
            weight=float(candidate.confidence_prior or 1.0),
            source=candidate.candidate_id,
            scope="missing_support",
        )

    def _relation_extractor(self):
        extractor = ConflictEvidenceExtractor(self.detector, dataset="CARGO", include_manual=False)
        extractor.rules = list(self.relation_rules.values())
        extractor.rules_by_target = extractor._index_by_target(extractor.rules)
        return extractor

    def _atomic_extractor(self):
        if not self.atomic_rules:
            return None
        path = self.temp_dir / "atomic_rules.json"
        write_atomic_conflict_rules_json(path, list(self.atomic_rules.values()))
        return AtomicConflictEvidenceExtractor(self.detector, path)

    def _atomic_gap_extractor(self):
        if not self.atomic_gap_rules:
            return None
        path = self.temp_dir / "atomic_gap_rules.json"
        write_contrastive_rules_json(path, list(self.atomic_gap_rules.values()))
        return ContrastiveConflictEvidenceExtractor(self.detector, path)

    def _conceptual_extractor(self):
        if not self.conceptual_rules:
            return None
        path = self.temp_dir / "conceptual_rules.json"
        write_conceptual_rules_json(path, list(self.conceptual_rules.values()))
        return ConceptualErrorEvidenceExtractor(self.detector, path)

    def _missing_support_extractor(self):
        if not self.missing_support_rules:
            return None
        path = self.temp_dir / "missing_support_rules.json"
        write_missing_support_rules_json(path, list(self.missing_support_rules.values()))
        return MissingContrastiveSupportEvidenceExtractor(self.detector, path)

    def match(self, candidate: CargoCandidate, edge: Fact) -> List[CargoEvidence]:
        if candidate.scope == "relation_pair":
            return self._match_relation(candidate, edge)
        if candidate.scope == "atomic_rule":
            return self._match_atomic(candidate, edge)
        if candidate.scope == "atomic_gap":
            return self._match_atomic_gap(candidate, edge)
        if candidate.scope == "conceptual_atomic":
            return self._match_conceptual(candidate, edge)
        if candidate.scope == "missing_support":
            return self._match_missing_support(candidate, edge)
        return []

    def match_all(self, edge: Fact, candidate_ids: Iterable[str] = None) -> List[CargoEvidence]:
        allowed = None if candidate_ids is None else set(candidate_ids)
        evidence = []
        if self._has_allowed(self.relation_rules, allowed):
            evidence.extend(self._match_all_relation(edge, allowed))
        if self._has_allowed(self.atomic_rules, allowed):
            evidence.extend(self._match_all_atomic(edge, allowed))
        if self._has_allowed(self.atomic_gap_rules, allowed):
            evidence.extend(self._match_all_atomic_gap(edge, allowed))
        if self._has_allowed(self.conceptual_rules, allowed):
            evidence.extend(self._match_all_conceptual(edge, allowed))
        if self._has_allowed(self.missing_support_rules, allowed):
            evidence.extend(self._match_all_missing_support(edge, allowed))
        return evidence

    @staticmethod
    def _allows(candidate_id: str, allowed) -> bool:
        return allowed is None or candidate_id in allowed

    @staticmethod
    def _has_allowed(rule_map: Dict[str, object], allowed) -> bool:
        return bool(rule_map) and (allowed is None or not rule_map.keys().isdisjoint(allowed))

    def _match_all_relation(self, edge: Fact, allowed) -> List[CargoEvidence]:
        evidence = []
        for item in self.relation_extractor.match_rule_evidence(edge, ConflictEvidenceConfig()):
            candidate_id = item.rule.source
            if candidate_id not in self.relation_rules or not self._allows(candidate_id, allowed):
                continue
            rule = self.relation_rules[candidate_id]
            for delta, weight in zip(item.deltas, item.weights):
                evidence.append(
                    CargoEvidence(
                        candidate_id=candidate_id,
                        split="train",
                        label=0,
                        target_fact=self._target_fact(edge),
                        historical_fact=[
                            int(edge[0]),
                            int(rule.conflict_relation),
                            int(edge[2]),
                            int(edge[3]) - int(delta),
                        ],
                        matched_rule=item.rule_id,
                        binding_match=True,
                        time_gap=int(delta),
                        evidence_weight=float(weight),
                        source_scope="relation_pair",
                    )
                )
        return evidence

    def _match_all_atomic(self, edge: Fact, allowed) -> List[CargoEvidence]:
        if self.atomic_extractor is None:
            return []
        evidence = []
        for item in self.atomic_extractor.match_rule_evidence(edge):
            candidate_id = item.rule.source
            if candidate_id not in self.atomic_rules or not self._allows(candidate_id, allowed):
                continue
            precedent = item.rule.predecessor_rule
            for delta, weight in zip(item.deltas, item.weights):
                evidence.append(
                    CargoEvidence(
                        candidate_id=candidate_id,
                        split="train",
                        label=0,
                        target_fact=self._target_fact(edge),
                        historical_fact=[
                            int(edge[0]),
                            int(precedent[1]),
                            int(edge[2]),
                            int(edge[3]) - int(delta),
                        ],
                        matched_rule=item.rule_id,
                        binding_match=True,
                        time_gap=int(delta),
                        evidence_weight=float(weight),
                        source_scope="atomic_rule",
                    )
                )
        return evidence

    def _match_all_atomic_gap(self, edge: Fact, allowed) -> List[CargoEvidence]:
        if self.atomic_gap_extractor is None:
            return []
        evidence = []
        for item in self.atomic_gap_extractor.match_rule_evidence(edge):
            candidate_id = item.rule.source
            if candidate_id not in self.atomic_gap_rules or not self._allows(candidate_id, allowed):
                continue
            precedent = item.rule.predecessor_rule
            evidence.append(
                CargoEvidence(
                    candidate_id=candidate_id,
                    split="train",
                    label=0,
                    target_fact=self._target_fact(edge),
                    historical_fact=[
                        int(edge[0]),
                        int(precedent[1]),
                        int(edge[2]),
                        int(edge[3]) - int(item.gap),
                    ],
                    matched_rule=item.rule_id,
                    binding_match=True,
                    time_gap=int(item.gap),
                    evidence_weight=float(item.weight),
                    source_scope="atomic_gap",
                )
            )
        return evidence

    def _match_all_conceptual(self, edge: Fact, allowed) -> List[CargoEvidence]:
        if self.conceptual_extractor is None:
            return []
        evidence = []
        for rule in self.conceptual_extractor.matched_rules(edge):
            candidate_id = rule.source
            if candidate_id not in self.conceptual_rules or not self._allows(candidate_id, allowed):
                continue
            evidence.append(
                CargoEvidence(
                    candidate_id=candidate_id,
                    split="train",
                    label=0,
                    target_fact=self._target_fact(edge),
                    historical_fact=self._target_fact(edge),
                    matched_rule=candidate_id,
                    binding_match=True,
                    time_gap=0,
                    evidence_weight=float(rule.weight),
                    source_scope="conceptual_atomic",
                )
            )
        return evidence

    def _match_all_missing_support(self, edge: Fact, allowed) -> List[CargoEvidence]:
        if self.missing_support_extractor is None:
            return []
        evidence = []
        for rule in self.missing_support_extractor.matched_rules(edge):
            candidate_id = rule.source
            if candidate_id not in self.missing_support_rules or not self._allows(candidate_id, allowed):
                continue
            evidence.append(
                CargoEvidence(
                    candidate_id=candidate_id,
                    split="train",
                    label=0,
                    target_fact=self._target_fact(edge),
                    historical_fact=[
                        int(edge[0]),
                        int(rule.context_rule[1]),
                        int(edge[2]),
                        max(0, int(edge[3]) - int(rule.gap_lower)),
                    ],
                    matched_rule=candidate_id,
                    binding_match=True,
                    time_gap=int(rule.gap_lower),
                    evidence_weight=float(rule.weight),
                    source_scope="missing_support",
                )
            )
        return evidence

    def _target_fact(self, edge: Fact) -> List[int]:
        return [int(edge[0]), int(edge[1]), int(edge[2]), int(edge[3])]

    def _match_relation(self, candidate: CargoCandidate, edge: Fact) -> List[CargoEvidence]:
        rule = self.relation_rules[candidate.candidate_id]
        evidence = []
        for item in self.relation_extractor.match_rule_evidence(edge, ConflictEvidenceConfig()):
            if item.rule.source != candidate.candidate_id:
                continue
            for delta, weight in zip(item.deltas, item.weights):
                historical_time = int(edge[3]) - int(delta)
                evidence.append(
                    CargoEvidence(
                        candidate_id=candidate.candidate_id,
                        split="train",
                        label=0,
                        target_fact=self._target_fact(edge),
                        historical_fact=[int(edge[0]), int(rule.conflict_relation), int(edge[2]), historical_time],
                        matched_rule=item.rule_id,
                        binding_match=True,
                        time_gap=int(delta),
                        evidence_weight=float(weight),
                        source_scope=candidate.scope,
                    )
                )
        return evidence

    def _match_atomic(self, candidate: CargoCandidate, edge: Fact) -> List[CargoEvidence]:
        if self.atomic_extractor is None:
            return []
        evidence = []
        for item in self.atomic_extractor.match_rule_evidence(edge):
            if item.rule.source != candidate.candidate_id:
                continue
            precedent = item.rule.predecessor_rule
            for delta, weight in zip(item.deltas, item.weights):
                evidence.append(
                    CargoEvidence(
                        candidate_id=candidate.candidate_id,
                        split="train",
                        label=0,
                        target_fact=self._target_fact(edge),
                        historical_fact=[int(edge[0]), int(precedent[1]), int(edge[2]), int(edge[3]) - int(delta)],
                        matched_rule=item.rule_id,
                        binding_match=True,
                        time_gap=int(delta),
                        evidence_weight=float(weight),
                        source_scope=candidate.scope,
                    )
                )
        return evidence

    def _match_atomic_gap(self, candidate: CargoCandidate, edge: Fact) -> List[CargoEvidence]:
        if self.atomic_gap_extractor is None:
            return []
        evidence = []
        for item in self.atomic_gap_extractor.match_rule_evidence(edge):
            if item.rule.source != candidate.candidate_id:
                continue
            precedent = item.rule.predecessor_rule
            evidence.append(
                CargoEvidence(
                    candidate_id=candidate.candidate_id,
                    split="train",
                    label=0,
                    target_fact=self._target_fact(edge),
                    historical_fact=[int(edge[0]), int(precedent[1]), int(edge[2]), int(edge[3]) - int(item.gap)],
                    matched_rule=item.rule_id,
                    binding_match=True,
                    time_gap=int(item.gap),
                    evidence_weight=float(item.weight),
                    source_scope=candidate.scope,
                )
            )
        return evidence

    def _match_conceptual(self, candidate: CargoCandidate, edge: Fact) -> List[CargoEvidence]:
        if self.conceptual_extractor is None:
            return []
        evidence = []
        for rule in self.conceptual_extractor.matched_rules(edge):
            if rule.source != candidate.candidate_id:
                continue
            evidence.append(
                CargoEvidence(
                    candidate_id=candidate.candidate_id,
                    split="train",
                    label=0,
                    target_fact=self._target_fact(edge),
                    historical_fact=self._target_fact(edge),
                    matched_rule=candidate.candidate_id,
                    binding_match=True,
                    time_gap=0,
                    evidence_weight=float(rule.weight),
                    source_scope=candidate.scope,
                )
            )
        return evidence

    def _match_missing_support(self, candidate: CargoCandidate, edge: Fact) -> List[CargoEvidence]:
        if self.missing_support_extractor is None:
            return []
        evidence = []
        for rule in self.missing_support_extractor.matched_rules(edge):
            if rule.source != candidate.candidate_id:
                continue
            historical_time = max(0, int(edge[3]) - int(rule.gap_lower))
            evidence.append(
                CargoEvidence(
                    candidate_id=candidate.candidate_id,
                    split="train",
                    label=0,
                    target_fact=self._target_fact(edge),
                    historical_fact=[int(edge[0]), int(rule.context_rule[1]), int(edge[2]), historical_time],
                    matched_rule=candidate.candidate_id,
                    binding_match=True,
                    time_gap=int(rule.gap_lower),
                    evidence_weight=float(rule.weight),
                    source_scope=candidate.scope,
                )
            )
        return evidence


class EvidenceAgent(BaseCargoAgent):
    input_schema = "EvidenceAgentInput"
    output_schema = "CargoEvidenceBundle"
    tool_manifest = [
        "AnomalyDetector",
        "ConflictEvidenceExtractor",
        "AtomicConflictEvidenceExtractor",
        "ContrastiveConflictEvidenceExtractor",
    ]

    def __init__(self, output_dir, run_id: str = None):
        super().__init__("EvidenceAgent", output_dir, run_id)

    def _run(self, input_artifact):
        dataset = input_artifact["dataset"]
        data_root = Path(input_artifact.get("data_root", "data"))
        dataset_dir = data_root / dataset
        candidates = list(read_dataclass_jsonl(input_artifact["candidates_path"], CargoCandidate))
        splits = [str(item) for item in input_artifact.get("splits", ["valid"])]
        anomaly_kind = str(input_artifact.get("anomaly_kind", "auto"))
        if anomaly_kind not in {"auto", "time", "conceptual", "missing"}:
            raise ValueError("anomaly_kind must be auto, time, conceptual, or missing")
        show_progress = bool(input_artifact.get("show_progress", True))
        if "test" in splits and not input_artifact.get("allow_test", False):
            raise ValueError("Evidence retrieval refuses test split unless allow_test=true")
        temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
        detector = AnomalyDetector(temporal_model)
        matcher = CandidateEvidenceMatcher(
            detector,
            candidates,
            Path(self.output_dir) / dataset / "tmp" / self.run_id,
        )
        all_evidence: List[CargoEvidence] = []
        all_summaries: List[CargoEvidenceSummary] = []
        for split in tqdm(
            splits,
            desc=f"{dataset}-cargo-evidence-splits",
            unit="split",
            disable=not show_progress,
        ):
            candidates_by_kind = defaultdict(list)
            for candidate in candidates:
                candidates_by_kind[self._candidate_anomaly_kind(candidate, anomaly_kind)].append(candidate)
            for resolved_kind, kind_candidates in sorted(candidates_by_kind.items()):
                rows, totals = self._split_rows(dataset_dir, split, resolved_kind)
                split_evidence = self._retrieve_kind_evidence(
                    matcher=matcher,
                    candidates=kind_candidates,
                    rows=rows,
                    split=split,
                    anomaly_kind=resolved_kind,
                    dataset=dataset,
                    show_progress=show_progress,
                )
                all_evidence.extend(split_evidence)
                all_summaries.extend(
                    self._summaries(kind_candidates, split, split_evidence, totals, resolved_kind)
                )
        self.record_tool_call("retrieve_evidence", dataset=dataset, splits=splits, evidence=len(all_evidence))
        return {"evidence": all_evidence, "summaries": all_summaries}

    def _retrieve_kind_evidence(
        self,
        *,
        matcher: CandidateEvidenceMatcher,
        candidates: Sequence[CargoCandidate],
        rows: Sequence[Tuple[int, Fact]],
        split: str,
        anomaly_kind: str,
        dataset: str,
        show_progress: bool,
    ) -> List[CargoEvidence]:
        candidate_ids = {candidate.candidate_id for candidate in candidates}
        evidence = []
        iterator = tqdm(
            rows,
            total=len(rows),
            desc=f"{dataset}-{split}-{anomaly_kind}-cargo-facts",
            unit="fact",
            leave=False,
            disable=not show_progress,
        )
        for label, edge in iterator:
            matched = matcher.match_all(edge, candidate_ids)
            for index, item in enumerate(matched):
                evidence_id = stable_hash(
                    {
                        "candidate_id": item.candidate_id,
                        "split": split,
                        "anomaly_kind": anomaly_kind,
                        "label": label,
                        "edge": edge,
                        "index": index,
                    }
                )[:24]
                evidence.append(
                    CargoEvidence(
                        candidate_id=item.candidate_id,
                        split=split,
                        label=int(label),
                        target_fact=item.target_fact,
                        historical_fact=item.historical_fact,
                        matched_rule=item.matched_rule,
                        binding_match=item.binding_match,
                        time_gap=item.time_gap,
                        evidence_weight=item.evidence_weight,
                        source_scope=item.source_scope,
                        sample_id=sample_id(split, anomaly_kind, edge),
                        evidence_id=evidence_id,
                    )
                )
            if show_progress and evidence:
                iterator.set_postfix(evidence=len(evidence), refresh=False)
        return evidence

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
        for evidence in output_artifact["evidence"]:
            if evidence.split == "test":
                raise ValueError("EvidenceAgent output contains forbidden test split evidence")

    def _split_rows(self, dataset_dir: Path, split: str, anomaly_kind: str = "time"):
        if split == "train":
            positives = read_facts(dataset_dir / "train.txt")
            rows = [(0, self._edge_at_time(edge, edge[3])) for edge in positives]
            return rows, Counter({0: len(rows), 1: 0})
        positives_by_time = group_by_time(read_facts(dataset_dir / f"{split}.txt"))
        conceptual_anomalies, time_anomalies, missing_pairs = load_split_anomalies(dataset_dir, split)
        if anomaly_kind == "conceptual":
            anomaly_map = conceptual_anomalies
            normal_map = positives_by_time
        elif anomaly_kind == "missing":
            anomaly_map = missing_pairs[1]
            normal_map = missing_pairs[0]
        else:
            anomaly_map = time_anomalies
            normal_map = positives_by_time
        rows = []
        for time in sorted(set(normal_map) | set(anomaly_map)):
            for fact in normal_map.get(time, []):
                rows.append((0, self._edge_at_time(fact, time)))
            for fact in anomaly_map.get(time, []):
                rows.append((1, self._edge_at_time(fact, time)))
        totals = Counter(label for label, _ in rows)
        return rows, totals

    @staticmethod
    def _edge_at_time(fact, time: int) -> Fact:
        values = tuple(int(value) for value in fact)
        if len(values) < 3:
            raise ValueError(f"fact must provide subject, relation, and object: {fact!r}")
        return int(values[0]), int(values[1]), int(values[2]), int(time)

    def _summaries(
        self,
        candidates: Sequence[CargoCandidate],
        split: str,
        evidence: Sequence[CargoEvidence],
        totals: Counter,
        anomaly_kind: str,
    ) -> List[CargoEvidenceSummary]:
        by_candidate = defaultdict(lambda: {0: set(), 1: set(), "examples": {0: [], 1: []}})
        for item in evidence:
            bucket = by_candidate[item.candidate_id]
            bucket[int(item.label)].add(item.sample_id)
            examples = bucket["examples"][int(item.label)]
            if len(examples) < 5:
                examples.append(item.to_dict())
        summaries = []
        normal_total = int(totals.get(0, 0))
        anomaly_total = int(totals.get(1, 0))
        base_rate = anomaly_total / float(max(normal_total + anomaly_total, 1))
        for candidate in candidates:
            bucket = by_candidate[candidate.candidate_id]
            normal_hits = len(bucket[0])
            anomaly_hits = len(bucket[1])
            normal_rate = normal_hits / float(max(normal_total, 1))
            anomaly_rate = anomaly_hits / float(max(anomaly_total, 1))
            hit_total = normal_hits + anomaly_hits
            hit_anomaly_rate = anomaly_hits / float(max(hit_total, 1))
            lift = hit_anomaly_rate / max(base_rate, 1e-12) if hit_total else 0.0
            auc = 0.5 * (anomaly_rate + 1.0 - normal_rate)
            summaries.append(
                CargoEvidenceSummary(
                    candidate_id=candidate.candidate_id,
                    split=split,
                    normal_total=normal_total,
                    anomaly_total=anomaly_total,
                    normal_hits=normal_hits,
                    anomaly_hits=anomaly_hits,
                    normal_hit_rate=float(normal_rate),
                    anomaly_hit_rate=float(anomaly_rate),
                    lift=float(lift),
                    auc=float(auc),
                    anomaly_kind=anomaly_kind,
                    examples_normal=bucket["examples"][0],
                    examples_anomaly=bucket["examples"][1],
                )
            )
        return summaries


def write_evidence_bundle(output_dir, dataset: str, bundle: Dict, name: str = "full") -> Dict[str, str]:
    base = Path(output_dir) / dataset
    evidence_path = base / "evidence" / f"{name}.jsonl"
    summary_path = base / "evidence" / f"{name}_summary.jsonl"
    write_jsonl(evidence_path, bundle["evidence"])
    write_jsonl(summary_path, bundle["summaries"])
    return {"evidence": str(evidence_path), "summaries": str(summary_path)}
