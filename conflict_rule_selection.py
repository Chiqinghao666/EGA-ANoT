import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from conflict_evidence import ConflictRule, conflict_rule_id
from mdl_conflict_miner import MDLConflictRule


@dataclass(frozen=True)
class RuleSelectionConfig:
    min_positive_hits: int = 20
    min_positive_hit_rate: float = 0.0
    min_rate_ratio: float = 1.0
    min_lift: float = 1.25
    min_auc: float = 0.52
    min_mdl_gain: float = 0.0
    max_rules: int = 200
    min_weight: float = 0.05
    max_weight: float = 1.0


@dataclass(frozen=True)
class RuleValidationStats:
    rule_id: str
    conflict_relation: int
    target_relation: int
    positive_hits: int
    negative_hits: int
    positive_total: int
    negative_total: int
    positive_hit_rate: float
    negative_hit_rate: float
    rate_difference: float
    rate_ratio: float
    hit_anomaly_rate: float
    base_anomaly_rate: float
    anomaly_lift: float
    auc: float
    mdl_gain: float


def _as_conflict_rule(rule: MDLConflictRule) -> ConflictRule:
    return ConflictRule(
        conflict_relation=rule.conflict_relation,
        target_relation=rule.target_relation,
        weight=rule.weight,
        conflict_type=rule.conflict_type,
        scope=rule.scope,
        window=rule.window,
        source=rule.source,
    )


def _sample_id(hit: Mapping) -> str:
    if hit.get("sample_id") not in (None, ""):
        return str(hit["sample_id"])
    return "|".join(str(hit[key]) for key in ("s", "r", "o", "t"))


def build_rule_statistics(
    rules: Sequence[MDLConflictRule],
    hits: Iterable[Mapping],
    positive_total: int,
    negative_total: int,
) -> List[RuleValidationStats]:
    if positive_total <= 0 or negative_total <= 0:
        raise ValueError("positive_total and negative_total must both be positive")

    rule_ids = [conflict_rule_id(_as_conflict_rule(rule)) for rule in rules]
    if len(rule_ids) != len(set(rule_ids)):
        raise ValueError("Candidate rules contain duplicate rule IDs")

    hit_samples: Dict[str, Dict[int, set]] = {}
    for hit in hits:
        rule_id = str(hit["rule_id"])
        label = int(hit["label"])
        if label not in (0, 1):
            raise ValueError(f"Unsupported label {label}; expected 0 or 1")
        hit_samples.setdefault(rule_id, {0: set(), 1: set()})[label].add(_sample_id(hit))
    unknown_rule_ids = sorted(set(hit_samples) - set(rule_ids))
    if unknown_rule_ids:
        preview = ", ".join(unknown_rule_ids[:5])
        raise ValueError(f"Hit file contains unknown rule IDs: {preview}")

    base_anomaly_rate = positive_total / float(positive_total + negative_total)
    result = []
    for rule in rules:
        rule_id = conflict_rule_id(_as_conflict_rule(rule))
        samples = hit_samples.get(rule_id, {0: set(), 1: set()})
        positive_hits = len(samples[1])
        negative_hits = len(samples[0])
        positive_hit_rate = positive_hits / float(positive_total)
        negative_hit_rate = negative_hits / float(negative_total)
        rate_difference = positive_hit_rate - negative_hit_rate
        smoothed_positive_rate = (positive_hits + 0.5) / float(positive_total + 1)
        smoothed_negative_rate = (negative_hits + 0.5) / float(negative_total + 1)
        rate_ratio = smoothed_positive_rate / smoothed_negative_rate
        total_hits = positive_hits + negative_hits
        hit_anomaly_rate = positive_hits / float(total_hits) if total_hits else 0.0
        anomaly_lift = hit_anomaly_rate / base_anomaly_rate if total_hits else 0.0
        auc = 0.5 * (positive_hit_rate + (1.0 - negative_hit_rate))
        result.append(
            RuleValidationStats(
                rule_id=rule_id,
                conflict_relation=int(rule.conflict_relation),
                target_relation=int(rule.target_relation),
                positive_hits=positive_hits,
                negative_hits=negative_hits,
                positive_total=int(positive_total),
                negative_total=int(negative_total),
                positive_hit_rate=float(positive_hit_rate),
                negative_hit_rate=float(negative_hit_rate),
                rate_difference=float(rate_difference),
                rate_ratio=float(rate_ratio),
                hit_anomaly_rate=float(hit_anomaly_rate),
                base_anomaly_rate=float(base_anomaly_rate),
                anomaly_lift=float(anomaly_lift),
                auc=float(auc),
                mdl_gain=float(rule.meta.get("gain", 0.0)),
            )
        )
    return result


def rejection_reasons(stats: RuleValidationStats, config: RuleSelectionConfig) -> List[str]:
    reasons = []
    if stats.positive_hits < config.min_positive_hits:
        reasons.append("insufficient_positive_hits")
    if stats.positive_hit_rate < config.min_positive_hit_rate:
        reasons.append("insufficient_positive_hit_rate")
    if stats.positive_hit_rate <= stats.negative_hit_rate:
        reasons.append("reverse_direction")
    if stats.rate_ratio < config.min_rate_ratio:
        reasons.append("insufficient_rate_ratio")
    if stats.anomaly_lift < config.min_lift:
        reasons.append("insufficient_anomaly_lift")
    if stats.auc < config.min_auc:
        reasons.append("insufficient_auc")
    if stats.mdl_gain <= config.min_mdl_gain:
        reasons.append("insufficient_mdl_gain")
    return reasons


def _stats_dict(stats: RuleValidationStats) -> Dict:
    return asdict(stats)


def _aggregate_selected_hits(
    selected_rule_ids: set,
    hits: Iterable[Mapping],
    positive_total: int,
    negative_total: int,
) -> Dict[str, float]:
    samples = {0: set(), 1: set()}
    for hit in hits:
        if str(hit["rule_id"]) not in selected_rule_ids:
            continue
        label = int(hit["label"])
        samples[label].add(_sample_id(hit))
    positive_hits = len(samples[1])
    negative_hits = len(samples[0])
    positive_rate = positive_hits / float(positive_total)
    negative_rate = negative_hits / float(negative_total)
    return {
        "positive_hits": positive_hits,
        "negative_hits": negative_hits,
        "positive_hit_rate": positive_rate,
        "negative_hit_rate": negative_rate,
        "auc": 0.5 * (positive_rate + 1.0 - negative_rate),
    }


def select_conflict_rules(
    rules: Sequence[MDLConflictRule],
    hits: Iterable[Mapping],
    positive_total: int,
    negative_total: int,
    config: RuleSelectionConfig,
) -> Tuple[List[MDLConflictRule], Dict]:
    if config.min_positive_hits < 0:
        raise ValueError("min_positive_hits cannot be negative")
    if not 0.0 <= config.min_positive_hit_rate <= 1.0:
        raise ValueError("min_positive_hit_rate must be within [0, 1]")
    if config.min_rate_ratio < 0.0:
        raise ValueError("min_rate_ratio cannot be negative")
    if config.min_lift < 0.0:
        raise ValueError("min_lift cannot be negative")
    if not 0.0 <= config.min_auc <= 1.0:
        raise ValueError("min_auc must be within [0, 1]")
    if config.max_rules <= 0:
        raise ValueError("max_rules must be positive")
    if config.min_weight < 0.0 or config.max_weight > 1.0:
        raise ValueError("weights must stay within [0, 1]")
    if config.min_weight > config.max_weight:
        raise ValueError("min_weight cannot exceed max_weight")
    hits = list(hits)
    stats = build_rule_statistics(rules, hits, positive_total, negative_total)
    stats_by_id = {item.rule_id: item for item in stats}
    rule_by_id = {conflict_rule_id(_as_conflict_rule(rule)): rule for rule in rules}

    eligible_ids = [
        item.rule_id
        for item in stats
        if not rejection_reasons(item, config)
    ]
    eligible_ids.sort(
        key=lambda rule_id: (
            stats_by_id[rule_id].auc,
            stats_by_id[rule_id].anomaly_lift,
            stats_by_id[rule_id].positive_hits,
            stats_by_id[rule_id].mdl_gain,
        ),
        reverse=True,
    )
    selected_ids = eligible_ids[: config.max_rules]
    max_gain = max((stats_by_id[rule_id].mdl_gain for rule_id in selected_ids), default=1.0)

    selected = []
    for rule_id in selected_ids:
        rule = rule_by_id[rule_id]
        item = stats_by_id[rule_id]
        normalized_gain = item.mdl_gain / max(max_gain, 1e-12)
        raw_weight = normalized_gain * max(0.0, math.log2(item.anomaly_lift))
        weight = min(config.max_weight, max(config.min_weight, raw_weight))
        meta = dict(rule.meta)
        meta.update(
            {
                "validation_positive_hits": float(item.positive_hits),
                "validation_negative_hits": float(item.negative_hits),
                "validation_positive_hit_rate": item.positive_hit_rate,
                "validation_negative_hit_rate": item.negative_hit_rate,
                "validation_rate_difference": item.rate_difference,
                "validation_rate_ratio": item.rate_ratio,
                "validation_hit_anomaly_rate": item.hit_anomaly_rate,
                "validation_base_anomaly_rate": item.base_anomaly_rate,
                "validation_anomaly_lift": item.anomaly_lift,
                "validation_auc": item.auc,
                "normalized_mdl_gain": normalized_gain,
                "raw_validation_weight": raw_weight,
            }
        )
        selected.append(
            replace(
                rule,
                weight=float(weight),
                source="mdl_validated",
                meta=meta,
            )
        )

    selected_original_ids = set(selected_ids)
    selected_weights = {
        rule_id: selected[index].weight
        for index, rule_id in enumerate(selected_ids)
    }
    report_rules = []
    for item in stats:
        reasons = rejection_reasons(item, config)
        if item.rule_id in eligible_ids[config.max_rules :]:
            reasons.append("max_rules_exceeded")
        row = _stats_dict(item)
        row["selected"] = item.rule_id in selected_original_ids
        row["selected_weight"] = selected_weights.get(item.rule_id)
        row["rejection_reasons"] = reasons
        report_rules.append(row)

    report = {
        "config": asdict(config),
        "candidate_rules": len(rules),
        "eligible_rules": len(eligible_ids),
        "selected_rules": len(selected),
        "positive_total": int(positive_total),
        "negative_total": int(negative_total),
        "selected_union": _aggregate_selected_hits(
            selected_original_ids,
            hits,
            positive_total,
            negative_total,
        ),
        "rules": report_rules,
    }
    return selected, report


def load_mdl_rules(path) -> List[MDLConflictRule]:
    data = json.loads(Path(path).read_text())
    return [
        MDLConflictRule(
            conflict_relation=int(item["conflict_relation"]),
            target_relation=int(item["target_relation"]),
            weight=float(item["weight"]),
            conflict_type=str(item.get("conflict_type", "mdl_pair")),
            scope=str(item.get("scope", "pair")),
            window=item.get("window"),
            source=str(item.get("source", "mdl")),
            meta=dict(item.get("meta", {})),
        )
        for item in data
    ]
