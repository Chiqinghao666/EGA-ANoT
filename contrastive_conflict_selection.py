import math
from dataclasses import asdict, dataclass, replace
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from atomic_conflict_selection import beta_binomial_direction_stats
from contrastive_conflict_rules import ContrastiveConflictRule, contrastive_rule_id


@dataclass(frozen=True)
class ContrastiveSelectionConfig:
    min_anomaly_hits: int = 10
    min_lift: float = 1.25
    min_auc: float = 0.505
    min_direction_probability: float = 0.90
    min_rate_difference_lower: float = 0.0
    credibility: float = 0.95
    max_rules: int = 500
    min_weight: float = 0.05
    max_weight: float = 1.0

    def __post_init__(self):
        if self.min_anomaly_hits < 0:
            raise ValueError("min_anomaly_hits cannot be negative")
        if not 0.0 < self.credibility < 1.0:
            raise ValueError("credibility must be within (0, 1)")
        if self.max_rules <= 0:
            raise ValueError("max_rules must be positive")
        if not 0.0 <= self.min_weight <= self.max_weight <= 1.0:
            raise ValueError("weights must satisfy 0 <= min_weight <= max_weight <= 1")


def _sample_id(hit: Mapping) -> str:
    return str(hit.get("sample_id") or "|".join(str(hit[key]) for key in ("s", "r", "o", "t")))


def select_contrastive_rules(
    rules: Sequence[ContrastiveConflictRule],
    hits: Iterable[Mapping],
    normal_total: int,
    anomaly_total: int,
    config: ContrastiveSelectionConfig,
) -> Tuple[list, Dict]:
    if normal_total <= 0 or anomaly_total <= 0:
        raise ValueError("normal_total and anomaly_total must both be positive")
    hits = list(hits)
    rule_ids = [contrastive_rule_id(rule) for rule in rules]
    if len(rule_ids) != len(set(rule_ids)):
        raise ValueError("Duplicate contrastive rule IDs")
    samples = {}
    for hit in hits:
        rule_id = str(hit["rule_id"])
        label = int(hit["label"])
        samples.setdefault(rule_id, {0: set(), 1: set()})[label].add(_sample_id(hit))
    unknown = set(samples) - set(rule_ids)
    if unknown:
        raise ValueError(f"Unknown contrastive rule IDs: {sorted(unknown)[:5]}")

    base_rate = anomaly_total / float(normal_total + anomaly_total)
    report_rows = []
    eligible = []
    for rule in rules:
        rule_id = contrastive_rule_id(rule)
        rule_samples = samples.get(rule_id, {0: set(), 1: set()})
        normal_hits = len(rule_samples[0])
        anomaly_hits = len(rule_samples[1])
        normal_rate = normal_hits / float(normal_total)
        anomaly_rate = anomaly_hits / float(anomaly_total)
        total_hits = normal_hits + anomaly_hits
        hit_anomaly_rate = anomaly_hits / float(max(total_hits, 1))
        lift = hit_anomaly_rate / max(base_rate, 1e-12)
        auc = 0.5 * (anomaly_rate + 1.0 - normal_rate)
        posterior = beta_binomial_direction_stats(
            anomaly_hits,
            anomaly_total,
            normal_hits,
            normal_total,
            config.credibility,
        )
        reasons = []
        if anomaly_hits < config.min_anomaly_hits:
            reasons.append("insufficient_anomaly_hits")
        if anomaly_rate <= normal_rate:
            reasons.append("reverse_direction")
        if lift < config.min_lift:
            reasons.append("insufficient_anomaly_lift")
        if auc < config.min_auc:
            reasons.append("insufficient_auc")
        if posterior["posterior_direction_probability"] < config.min_direction_probability:
            reasons.append("insufficient_direction_probability")
        if posterior["rate_difference_lower"] <= config.min_rate_difference_lower:
            reasons.append("nonpositive_credible_difference")
        row = {
            "rule_id": rule_id,
            "predecessor_rule": list(rule.predecessor_rule),
            "target_rule": list(rule.target_rule),
            "gap_lower": rule.gap_lower,
            "gap_upper": rule.gap_upper,
            "normal_hits": normal_hits,
            "anomaly_hits": anomaly_hits,
            "normal_hit_rate": normal_rate,
            "anomaly_hit_rate": anomaly_rate,
            "anomaly_lift": lift,
            "auc": auc,
            "rejection_reasons": reasons,
            **posterior,
        }
        report_rows.append(row)
        if not reasons:
            eligible.append((rule, row))

    eligible.sort(
        key=lambda item: (
            item[1]["posterior_direction_probability"],
            item[1]["rate_difference_lower"],
            item[1]["auc"],
            item[1]["anomaly_hits"],
        ),
        reverse=True,
    )
    eligible = eligible[: config.max_rules]
    max_train_gain = max(
        (rule.meta.get("train_mdl_gain", 0.0) for rule, _ in eligible),
        default=1.0,
    )
    selected = []
    for rule, row in eligible:
        normalized_gain = rule.meta.get("train_mdl_gain", 0.0) / max(max_train_gain, 1e-12)
        raw_weight = (
            normalized_gain
            * max(0.0, math.log2(row["anomaly_lift"]))
            * row["posterior_direction_probability"]
        )
        meta = dict(rule.meta)
        meta.update({
            "valid_normal_hits": float(row["normal_hits"]),
            "valid_anomaly_hits": float(row["anomaly_hits"]),
            "valid_normal_hit_rate": row["normal_hit_rate"],
            "valid_anomaly_hit_rate": row["anomaly_hit_rate"],
            "valid_anomaly_lift": row["anomaly_lift"],
            "valid_auc": row["auc"],
            "valid_posterior_direction_probability": row["posterior_direction_probability"],
            "valid_rate_difference_lower": row["rate_difference_lower"],
            "valid_rate_difference_upper": row["rate_difference_upper"],
            "normalized_train_mdl_gain": normalized_gain,
            "raw_valid_weight": raw_weight,
        })
        selected.append(replace(
            rule,
            weight=float(max(config.min_weight, min(config.max_weight, raw_weight))),
            source="anot_contrastive_validated",
            meta=meta,
        ))
    selected_ids = {contrastive_rule_id(rule) for rule in selected}
    weights = {contrastive_rule_id(rule): rule.weight for rule in selected}
    for row in report_rows:
        row["selected"] = row["rule_id"] in selected_ids
        row["selected_weight"] = weights.get(row["rule_id"])

    union_samples = {0: set(), 1: set()}
    for hit in hits:
        if str(hit["rule_id"]) in selected_ids:
            union_samples[int(hit["label"])].add(_sample_id(hit))
    union_normal = len(union_samples[0])
    union_anomaly = len(union_samples[1])
    union_normal_rate = union_normal / float(normal_total)
    union_anomaly_rate = union_anomaly / float(anomaly_total)
    union_posterior = beta_binomial_direction_stats(
        union_anomaly,
        anomaly_total,
        union_normal,
        normal_total,
        config.credibility,
    )
    return selected, {
        "config": asdict(config),
        "candidate_rules": len(rules),
        "eligible_rules": len(eligible),
        "selected_rules": len(selected),
        "normal_total": normal_total,
        "anomaly_total": anomaly_total,
        "selected_union": {
            "normal_hits": union_normal,
            "anomaly_hits": union_anomaly,
            "normal_hit_rate": union_normal_rate,
            "anomaly_hit_rate": union_anomaly_rate,
            "auc": 0.5 * (union_anomaly_rate + 1.0 - union_normal_rate),
            **union_posterior,
        },
        "rules": report_rows,
    }
