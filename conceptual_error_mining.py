import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from atomic_conflict_graph import AtomicRule, atomic_rule_key, normalize_atomic_rule
from atomic_conflict_selection import beta_binomial_direction_stats
from conceptual_error_rules import ConceptualErrorRule, conceptual_rule_id
from contrastive_conflict_mining import binary_partition_mdl_gain
from scripts.generate_anomalies import load_dataset


Fact = Tuple[int, int, int, int]
Sample = Tuple[Fact, str, Fact]


@dataclass(frozen=True)
class ConceptualMiningConfig:
    seed: int = 42
    conceptual_ratio: float = 0.3
    max_rules: int = 2000
    min_anomaly_hits: int = 10
    min_total_hits: int = 20
    min_lift: float = 1.25
    min_auc: float = 0.505
    min_direction_probability: float = 0.90
    min_rate_difference_lower: float = 0.0
    credibility: float = 0.95
    min_mdl_gain: float = 0.0
    min_weight: float = 0.05

    def __post_init__(self):
        if not 0.0 < self.conceptual_ratio <= 1.0:
            raise ValueError("conceptual_ratio must be within (0, 1]")
        if self.max_rules <= 0:
            raise ValueError("max_rules must be positive")
        if not 0.0 < self.credibility < 1.0:
            raise ValueError("credibility must be within (0, 1)")


class ConceptualPatternExtractor:
    def __init__(self, temporal_model):
        self.temporal_model = temporal_model
        self.graph = temporal_model.model.graph
        self.atomic_rules = {
            normalize_atomic_rule(rule)
            for rule in temporal_model.nodes
            if isinstance(rule, tuple) and len(rule) == 4
        }

    def labels(self, node: int) -> Tuple[int, ...]:
        return tuple(int(label) for label in self.graph.node_to_labels.get(int(node), ()))

    def target_rules(self, edge: Fact) -> List[AtomicRule]:
        sub, relation, obj, _ = tuple(map(int, edge))
        result = []
        for direction, src, dst in (("out", sub, obj), ("in", obj, sub)):
            for src_type in self.labels(src):
                for dst_type in self.labels(dst):
                    if src_type == dst_type:
                        continue
                    rule = (int(src_type), int(relation), int(dst_type), direction)
                    if rule in self.atomic_rules:
                        result.append(rule)
        return sorted(set(result))


def known_fact_set(data: Mapping) -> set:
    facts = set()
    for split_name in ("train_by_time", "valid_by_time", "test_by_time"):
        for time, triples in data[split_name].items():
            for s, r, o in triples:
                facts.add((int(s), int(r), int(o), int(time)))
                facts.add((int(s), int(r), int(o)))
    for item in data.get("valid_set", set()) | data.get("test_set", set()):
        facts.add(tuple(map(int, item)))
    return facts


def _sample_entities(pool: Sequence[int], forbidden: int, limit: int, rng: random.Random) -> List[int]:
    values = [int(item) for item in pool if int(item) != int(forbidden)]
    rng.shuffle(values)
    return values[:limit]


def generate_train_conceptual_samples(dataset_dir, config: ConceptualMiningConfig, show_progress: bool = False):
    data = load_dataset(Path(dataset_dir))
    known = known_fact_set(data)
    rng = random.Random(config.seed)
    seen_entities = sorted(int(item) for item in data["seen_e"])
    seen_relations = sorted(int(item) for item in data["seen_r"])
    samples = []
    normal_total = 0
    anomaly_total = 0
    times = sorted(data["train_by_time"])
    iterator = times
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(times, desc="train-conceptual-perturbations")
    for time in iterator:
        positives = sorted((int(s), int(r), int(o), int(time)) for s, r, o in data["train_by_time"][time])
        normal_total += len(positives)
        target = int(len(positives) * config.conceptual_ratio)
        generated = []
        for edge in positives:
            s, r, o, t = edge
            local = []
            subject_pool = sorted(data["e2e"].get(o, set())) or seen_entities
            object_pool = sorted(data["e2e"].get(s, set())) or seen_entities
            relation_pool = sorted(data["e2r"].get(s, set())) or seen_relations
            for new_s in _sample_entities(subject_pool, s, 3, rng):
                candidate = (new_s, r, o, t)
                if candidate not in known and candidate[:3] not in known:
                    local.append((candidate, "subject_type_corruption", edge))
            for new_o in _sample_entities(object_pool, o, 3, rng):
                candidate = (s, r, new_o, t)
                if candidate not in known and candidate[:3] not in known:
                    local.append((candidate, "object_type_corruption", edge))
            for new_r in _sample_entities(relation_pool, r, 3, rng):
                candidate = (s, new_r, o, t)
                if candidate not in known and candidate[:3] not in known:
                    local.append((candidate, "relation_corruption", edge))
            rng.shuffle(local)
            generated.extend(local[:3])
        rng.shuffle(generated)
        generated = generated[:target]
        if generated:
            samples.append({"time": int(time), "normal": positives, "anomaly": generated})
            anomaly_total += len(generated)
    return samples, {
        "seed": config.seed,
        "conceptual_ratio": config.conceptual_ratio,
        "normal_samples": normal_total,
        "synthetic_conceptual_anomalies": anomaly_total,
        "timestamps": len(samples),
        "collision_filter": "train_valid_test_facts_only_for_exclusion",
        "protocol": "train perturbation mining with known-fact collision filter",
    }


def _counterparts(extractor: ConceptualPatternExtractor, original: Fact) -> Tuple[AtomicRule, ...]:
    return tuple(extractor.target_rules(original))


def mine_conceptual_error_rules(
    temporal_model,
    batches: Sequence[Mapping],
    config: ConceptualMiningConfig,
    show_progress: bool = True,
):
    extractor = ConceptualPatternExtractor(temporal_model)
    hit_samples: Dict[Tuple[AtomicRule, str], Dict[int, set]] = defaultdict(lambda: {0: set(), 1: set()})
    counterparts: Dict[AtomicRule, Counter] = defaultdict(Counter)
    normal_support = Counter()
    totals = {0: 0, 1: 0}
    iterator = batches
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(batches, desc="train-conceptual-patterns")
    for batch in iterator:
        for edge in batch["normal"]:
            totals[0] += 1
            sample_id = f"train|normal|{edge[0]}|{edge[1]}|{edge[2]}|{edge[3]}"
            for rule in extractor.target_rules(edge):
                normal_support[rule] += 1
                hit_samples[(rule, "observed_normal")][0].add(sample_id)
        for edge, axis, original in batch["anomaly"]:
            totals[1] += 1
            sample_id = f"train|conceptual|{axis}|{edge[0]}|{edge[1]}|{edge[2]}|{edge[3]}"
            original_rules = _counterparts(extractor, original)
            for rule in extractor.target_rules(edge):
                hit_samples[(rule, axis)][1].add(sample_id)
                for counterpart in original_rules:
                    counterparts[rule][counterpart] += 1

    model_cost = math.log2(max(len(extractor.atomic_rules), 2))
    base_rate = totals[1] / float(max(totals[0] + totals[1], 1))
    rows = []
    selected = []
    for (bad_rule, axis), samples in hit_samples.items():
        if axis == "observed_normal":
            continue
        anomaly_hits = len(samples[1])
        normal_hits = len(hit_samples.get((bad_rule, "observed_normal"), {0: set(), 1: set()})[0])
        anomaly_rate = anomaly_hits / float(max(totals[1], 1))
        normal_rate = normal_hits / float(max(totals[0], 1))
        hit_total = anomaly_hits + normal_hits
        lift = (anomaly_hits / float(max(hit_total, 1))) / max(base_rate, 1e-12) if hit_total else 0.0
        auc = 0.5 * (anomaly_rate + 1.0 - normal_rate)
        gain = binary_partition_mdl_gain(totals[0], totals[1], normal_hits, anomaly_hits, model_cost)
        reasons = []
        if anomaly_hits < config.min_anomaly_hits:
            reasons.append("insufficient_anomaly_hits")
        if hit_total < config.min_total_hits:
            reasons.append("insufficient_total_hits")
        if anomaly_rate <= normal_rate:
            reasons.append("reverse_direction")
        if lift < config.min_lift:
            reasons.append("insufficient_anomaly_lift")
        if auc < config.min_auc:
            reasons.append("insufficient_auc")
        if gain <= config.min_mdl_gain:
            reasons.append("insufficient_mdl_gain")
        posterior = {
            "positive_rate_posterior_mean": 0.0,
            "negative_rate_posterior_mean": 0.0,
            "posterior_direction_probability": 0.0,
            "rate_difference_lower": -1.0,
            "rate_difference_upper": 1.0,
        }
        if totals[0] and totals[1]:
            posterior = beta_binomial_direction_stats(
                anomaly_hits,
                totals[1],
                normal_hits,
                totals[0],
                config.credibility,
            )
            if posterior["posterior_direction_probability"] < config.min_direction_probability:
                reasons.append("insufficient_direction_probability")
            if posterior["rate_difference_lower"] <= config.min_rate_difference_lower:
                reasons.append("nonpositive_credible_difference")
        counterpart_counts = counterparts.get(bad_rule, Counter())
        top_counterparts = tuple(rule for rule, _ in counterpart_counts.most_common(5))
        counterpart_support = int(sum(counterpart_counts.values()))
        margin = max(0.0, anomaly_rate - normal_rate)
        row = {
            "rule_id": f"conceptual|{axis}|{atomic_rule_key(bad_rule)}",
            "bad_rule": list(bad_rule),
            "normal_counterparts": [list(item) for item in top_counterparts],
            "conflict_axis": axis,
            "feature_type": "coverage_deficit" if normal_hits == 0 else "type_relation_incompatibility",
            "counterpart_support": counterpart_support,
            "bad_rule_normal_support": int(normal_hits),
            "counterpart_margin": margin,
            "train_anomaly_hits": anomaly_hits,
            "train_normal_hits": normal_hits,
            "train_anomaly_hit_rate": anomaly_rate,
            "train_normal_hit_rate": normal_rate,
            "train_lift": lift,
            "train_auc": auc,
            "train_mdl_gain": gain,
            "rejection_reasons": reasons,
            **posterior,
        }
        rows.append(row)
        if not reasons:
            weight = min(1.0, max(config.min_weight, margin * max(lift, 1.0)))
            selected.append(
                ConceptualErrorRule(
                    bad_rule=bad_rule,
                    normal_counterparts=top_counterparts,
                    conflict_axis=axis,
                    feature_type=row["feature_type"],
                    counterpart_support=counterpart_support,
                    bad_rule_normal_support=int(normal_hits),
                    counterpart_margin=float(margin),
                    weight=float(weight),
                    meta={key: float(value) for key, value in row.items() if isinstance(value, (int, float))},
                )
            )
    selected.sort(key=lambda rule: (rule.weight, rule.meta.get("train_mdl_gain", 0.0), conceptual_rule_id(rule)), reverse=True)
    selected = selected[: config.max_rules]
    rows.sort(key=lambda row: (not row["rejection_reasons"], row["train_auc"], row["train_anomaly_hits"]), reverse=True)
    return selected, {
        "config": asdict(config),
        "totals": totals,
        "candidate_rows": rows,
        "selected_rules": len(selected),
        "protocol": {
            "rule_source": "train_conceptual_perturbation",
            "uses_valid_labels": False,
            "uses_test_labels": False,
            "known_fact_filter_uses_valid_test_facts_for_collision_only": True,
        },
    }


def write_conceptual_report(path, report: Mapping) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
