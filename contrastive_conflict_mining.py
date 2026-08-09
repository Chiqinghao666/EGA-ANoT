import json
import math
import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from atomic_conflict_graph import AtomicRule
from atomic_conflict_selection import beta_binomial_direction_stats
from contrastive_conflict_rules import (
    DEFAULT_GAP_BOUNDS,
    ContrastiveConflictRule,
    contrastive_rule_id,
    gap_interval,
)
from mdl_conflict_miner import length_binomial
from scripts.generate_anomalies import load_dataset


Fact = Tuple[int, int, int, int]
PatternKey = Tuple[AtomicRule, AtomicRule, int, Optional[int]]


@dataclass(frozen=True)
class TrainContrastiveConfig:
    seed: int = 42
    anomaly_ratio: float = 0.3
    time_span: int = 200
    early_timestamps: int = 10
    gap_bounds: Tuple[int, ...] = DEFAULT_GAP_BOUNDS
    min_anomaly_hits: int = 10
    min_total_hits: int = 20
    min_lift: float = 1.25
    min_auc: float = 0.505
    min_direction_probability: float = 0.90
    min_rate_difference_lower: float = 0.0
    credibility: float = 0.95
    min_mdl_gain: float = 0.0
    max_rules: int = 2000
    min_weight: float = 0.05

    def __post_init__(self):
        if not 0.0 < self.anomaly_ratio <= 1.0:
            raise ValueError("anomaly_ratio must be within (0, 1]")
        if self.time_span <= 0 or self.early_timestamps <= 0:
            raise ValueError("time_span and early_timestamps must be positive")
        if self.min_anomaly_hits < 0 or self.min_total_hits < 0:
            raise ValueError("minimum hit counts cannot be negative")
        if self.max_rules <= 0:
            raise ValueError("max_rules must be positive")
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError("min_weight must be within [0, 1]")
        bounds = tuple(sorted(set(int(value) for value in self.gap_bounds)))
        if not bounds or bounds[0] != 0 or bounds != tuple(self.gap_bounds):
            raise ValueError("gap_bounds must be sorted, unique, and start at 0")
        for name in ("min_auc", "min_direction_probability", "credibility"):
            value = getattr(self, name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be within (0, 1]")
        if self.credibility == 1.0:
            raise ValueError("credibility must be below 1")


def generate_anot_train_time_samples(dataset_dir, config: TrainContrastiveConfig, show_progress: bool = False):
    data = load_dataset(Path(dataset_dir))
    train_by_time = data["train_by_time"]
    times = sorted(train_by_time)
    early_times = times[: config.early_timestamps]
    early_facts = set()
    for time in early_times:
        early_facts.update(train_by_time.get(time, set()))
    uncover = data["valid_set"] | data["test_set"]
    last_time_by_fact = {}
    for time, facts in train_by_time.items():
        for fact in facts:
            last_time_by_fact[fact] = max(int(time), last_time_by_fact.get(fact, int(time)))
    rng = np.random.RandomState(config.seed)
    batches = []
    generated_total = 0
    normal_total = 0
    iterator = times
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(times, desc="train-time-perturbations")
    for target_time in iterator:
        normal = sorted(train_by_time.get(target_time, set()))
        if not normal:
            continue
        threshold = target_time - config.time_span
        candidates = sorted(
            fact
            for fact in early_facts
            if last_time_by_fact.get(fact, -1) < threshold
            and fact not in uncover
        )
        target_count = int(len(normal) * config.anomaly_ratio)
        if target_count > 0 and candidates:
            indices = rng.choice(
                len(candidates),
                size=min(target_count, len(candidates)),
                replace=False,
            )
            anomalies = [candidates[int(index)] for index in sorted(indices.tolist())]
        else:
            anomalies = []
        if not anomalies:
            continue
        batches.append(
            {
                "time": int(target_time),
                "normal": [(s, r, o, int(target_time)) for s, r, o in normal],
                "anomaly": [(s, r, o, int(target_time)) for s, r, o in anomalies],
            }
        )
        normal_total += len(normal)
        generated_total += len(anomalies)
    return batches, {
        "seed": config.seed,
        "anomaly_ratio": config.anomaly_ratio,
        "time_span": config.time_span,
        "early_timestamps": config.early_timestamps,
        "early_timestamp_values": early_times,
        "early_fact_pool": len(early_facts),
        "normal_samples": normal_total,
        "synthetic_time_anomalies": generated_total,
        "timestamps": len(batches),
        "protocol": "ANoT early-10 select mode",
    }


def binary_partition_mdl_gain(
    normal_total: int,
    anomaly_total: int,
    normal_hits: int,
    anomaly_hits: int,
    model_cost: float,
) -> float:
    total = normal_total + anomaly_total
    anomaly_count = anomaly_total
    hit_total = normal_hits + anomaly_hits
    non_hit_total = total - hit_total
    non_hit_anomalies = anomaly_count - anomaly_hits
    null_cost = math.log2(max(total, 2)) + length_binomial(total, anomaly_count)
    hit_cost = math.log2(max(hit_total, 2)) + length_binomial(hit_total, anomaly_hits)
    non_hit_cost = (
        math.log2(max(non_hit_total, 2))
        + length_binomial(non_hit_total, non_hit_anomalies)
        if non_hit_total > 0
        else 0.0
    )
    return float(null_cost - (model_cost + hit_cost + non_hit_cost))


class TrainPatternExtractor:
    def __init__(self, temporal_model, gap_bounds=DEFAULT_GAP_BOUNDS):
        self.temporal_model = temporal_model
        self.graph = temporal_model.model.graph
        self.gap_bounds = tuple(gap_bounds)
        self.atomic_rules = {
            tuple(rule)
            for rule in temporal_model.nodes
            if isinstance(rule, tuple) and len(rule) == 4
        }

    def _labels(self, node):
        return set(getattr(self.graph, "node_to_labels", {}).get(node, ()))

    def patterns(self, edge: Fact) -> set:
        sub, relation, obj, time = tuple(map(int, edge))
        result = set()
        for direction, oriented_sub, oriented_obj in (
            ("out", sub, obj),
            ("in", obj, sub),
        ):
            sub_types = self._labels(oriented_sub)
            obj_types = self._labels(oriented_obj)
            if not sub_types or not obj_types:
                continue
            nearest_by_relation = {}
            for pre_relation, pre_time, pre_direction in self.graph.e_pair_to_rtd.get(
                (oriented_sub, oriented_obj),
                (),
            ):
                pre_time = int(pre_time)
                if pre_direction != direction or pre_time >= time:
                    continue
                previous = nearest_by_relation.get(int(pre_relation))
                if previous is None or pre_time > previous:
                    nearest_by_relation[int(pre_relation)] = pre_time
            for sub_type in sub_types:
                for obj_type in obj_types:
                    target_rule = (int(sub_type), relation, int(obj_type), direction)
                    if target_rule not in self.atomic_rules:
                        continue
                    for pre_relation, pre_time in nearest_by_relation.items():
                        predecessor_rule = (
                            int(sub_type),
                            pre_relation,
                            int(obj_type),
                            direction,
                        )
                        if predecessor_rule not in self.atomic_rules:
                            continue
                        lower, upper = gap_interval(time - pre_time, self.gap_bounds)
                        result.add((predecessor_rule, target_rule, lower, upper))
        return result


def _pattern_id(pattern: PatternKey) -> str:
    return contrastive_rule_id(
        ContrastiveConflictRule(
            predecessor_rule=pattern[0],
            target_rule=pattern[1],
            gap_lower=pattern[2],
            gap_upper=pattern[3],
            weight=0.0,
        )
    )


def mine_train_contrastive_rules(
    temporal_model,
    batches: Sequence[Mapping],
    config: TrainContrastiveConfig,
    show_progress: bool = True,
    report_rule_mode: str = "selected",
    max_report_rules: int = 5000,
    compute_rejected_posterior: bool = False,
):
    if report_rule_mode not in {"none", "selected", "all"}:
        raise ValueError("report_rule_mode must be one of: none, selected, all")
    extractor = TrainPatternExtractor(temporal_model, config.gap_bounds)
    hit_samples: Dict[PatternKey, Dict[int, set]] = defaultdict(lambda: {0: set(), 1: set()})
    totals = {0: 0, 1: 0}
    iterator = batches
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(batches, desc="train-contrastive-patterns")
    for batch in iterator:
        for label, key in ((0, "normal"), (1, "anomaly")):
            for edge in batch[key]:
                sample_id = f"train|{label}|{edge[0]}|{edge[1]}|{edge[2]}|{edge[3]}"
                totals[label] += 1
                for pattern in extractor.patterns(edge):
                    hit_samples[pattern][label].add(sample_id)

    atomic_count = max(len(extractor.atomic_rules), 2)
    model_cost = (
        2.0 * math.log2(atomic_count)
        + math.log2(max(len(config.gap_bounds), 2))
    )
    base_rate = totals[1] / float(max(totals[0] + totals[1], 1))
    report_rows = []
    eligible = []
    patterns_observed = 0
    posterior_evaluated = 0
    posterior_skipped = 0
    pattern_items = hit_samples.items()
    if show_progress:
        from tqdm import tqdm

        pattern_items = tqdm(
            hit_samples.items(),
            total=len(hit_samples),
            desc="train-contrastive-selection",
        )
    for pattern, samples in pattern_items:
        patterns_observed += 1
        normal_hits = len(samples[0])
        anomaly_hits = len(samples[1])
        normal_rate = normal_hits / float(max(totals[0], 1))
        anomaly_rate = anomaly_hits / float(max(totals[1], 1))
        hit_total = normal_hits + anomaly_hits
        hit_anomaly_rate = anomaly_hits / float(max(hit_total, 1))
        lift = hit_anomaly_rate / max(base_rate, 1e-12)
        auc = 0.5 * (anomaly_rate + 1.0 - normal_rate)
        gain = binary_partition_mdl_gain(
            totals[0],
            totals[1],
            normal_hits,
            anomaly_hits,
            model_cost,
        )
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
            "positive_rate_posterior_mean": None,
            "negative_rate_posterior_mean": None,
            "posterior_direction_probability": None,
            "rate_difference_lower": None,
            "rate_difference_upper": None,
        }
        needs_posterior = not reasons or compute_rejected_posterior
        if needs_posterior:
            posterior = beta_binomial_direction_stats(
                anomaly_hits,
                totals[1],
                normal_hits,
                totals[0],
                config.credibility,
            )
            posterior_evaluated += 1
            if posterior["posterior_direction_probability"] < config.min_direction_probability:
                reasons.append("insufficient_direction_probability")
            if posterior["rate_difference_lower"] <= config.min_rate_difference_lower:
                reasons.append("nonpositive_credible_difference")
        else:
            posterior_skipped += 1

        row = {
            "rule_id": _pattern_id(pattern),
            "predecessor_rule": list(pattern[0]),
            "target_rule": list(pattern[1]),
            "gap_lower": pattern[2],
            "gap_upper": pattern[3],
            "train_normal_hits": normal_hits,
            "train_anomaly_hits": anomaly_hits,
            "train_normal_hit_rate": normal_rate,
            "train_anomaly_hit_rate": anomaly_rate,
            "train_anomaly_lift": lift,
            "train_auc": auc,
            "train_mdl_gain": gain,
            "rejection_reasons": reasons,
            **{f"train_{key}": value for key, value in posterior.items()},
        }
        if report_rule_mode == "all":
            report_rows.append(row)
        if not reasons:
            eligible.append((pattern, row))

    eligible.sort(
        key=lambda item: (
            item[1]["train_mdl_gain"],
            item[1]["train_posterior_direction_probability"],
            item[1]["train_auc"],
            item[1]["train_anomaly_hits"],
        ),
        reverse=True,
    )
    eligible = eligible[: config.max_rules]
    max_gain = max((row["train_mdl_gain"] for _, row in eligible), default=1.0)
    selected = []
    selected_items = eligible
    if show_progress:
        from tqdm import tqdm

        selected_items = tqdm(eligible, desc="train-contrastive-weights")
    for pattern, row in selected_items:
        normalized_gain = row["train_mdl_gain"] / max(max_gain, 1e-12)
        raw_weight = (
            normalized_gain
            * max(0.0, math.log2(row["train_anomaly_lift"]))
            * row["train_posterior_direction_probability"]
        )
        meta = {
            key: float(value)
            for key, value in row.items()
            if key.startswith("train_") and isinstance(value, (int, float))
        }
        meta["normalized_train_mdl_gain"] = float(normalized_gain)
        meta["raw_train_weight"] = float(raw_weight)
        selected.append(
            ContrastiveConflictRule(
                predecessor_rule=pattern[0],
                target_rule=pattern[1],
                gap_lower=pattern[2],
                gap_upper=pattern[3],
                weight=float(max(config.min_weight, min(1.0, raw_weight))),
                meta=meta,
            )
        )
    selected_ids = {contrastive_rule_id(rule) for rule in selected}
    report_rules_truncated = False
    if report_rule_mode == "all":
        for row in report_rows:
            row["selected"] = row["rule_id"] in selected_ids
    elif report_rule_mode == "selected":
        selected_rows = []
        for _, row in eligible[:max_report_rules]:
            item = dict(row)
            item["selected"] = item["rule_id"] in selected_ids
            selected_rows.append(item)
        report_rules_truncated = len(eligible) > len(selected_rows)
        report_rows = selected_rows
    return selected, {
        "config": asdict(config),
        "normal_total": totals[0],
        "anomaly_total": totals[1],
        "patterns_observed": patterns_observed,
        "eligible_patterns": len(eligible),
        "selected_rules": len(selected),
        "posterior_evaluated": posterior_evaluated,
        "posterior_skipped_by_prefilter": posterior_skipped,
        "report_rule_mode": report_rule_mode,
        "reported_rules": len(report_rows),
        "report_rules_truncated": report_rules_truncated,
        "rules": report_rows,
    }


def write_train_report(path, report, pretty: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if pretty:
        payload = json.dumps(report, indent=2, sort_keys=True)
    else:
        payload = json.dumps(report, separators=(",", ":"), sort_keys=True)
    path.write_text(payload)


def write_train_report_csv(path, report) -> None:
    rows = report.get("rules", [])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            item = dict(row)
            item["rejection_reasons"] = ";".join(item["rejection_reasons"])
            writer.writerow(item)
