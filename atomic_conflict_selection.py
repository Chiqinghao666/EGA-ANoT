import math
from dataclasses import asdict, dataclass, replace
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from scipy.integrate import quad
from scipy.stats import beta

from atomic_conflict_graph import (
    AtomicConflictRule,
    atomic_conflict_rule_id,
)


@dataclass(frozen=True)
class AtomicRuleSelectionConfig:
    min_positive_hits: int = 10
    min_positive_hit_rate: float = 0.0
    min_rate_ratio: float = 1.0
    min_lift: float = 1.25
    min_auc: float = 0.505
    min_direction_probability: float = 0.90
    min_rate_difference_lower: float = 0.0
    credibility: float = 0.95
    min_mdl_gain: float = 0.0
    max_rules: int = 500
    min_weight: float = 0.05
    max_weight: float = 1.0


@dataclass(frozen=True)
class AtomicRuleValidationStats:
    rule_id: str
    predecessor_rule: Tuple[int, int, int, str]
    target_rule: Tuple[int, int, int, str]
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
    positive_rate_posterior_mean: float
    negative_rate_posterior_mean: float
    posterior_direction_probability: float
    rate_difference_lower: float
    rate_difference_upper: float
    mdl_gain: float


def beta_binomial_direction_stats(
    positive_hits: int,
    positive_total: int,
    negative_hits: int,
    negative_total: int,
    credibility: float = 0.95,
) -> Dict[str, float]:
    if positive_total <= 0 or negative_total <= 0:
        raise ValueError("positive_total and negative_total must both be positive")
    if not 0.0 < credibility < 1.0:
        raise ValueError("credibility must be within (0, 1)")
    if not 0 <= positive_hits <= positive_total:
        raise ValueError("positive_hits must be within [0, positive_total]")
    if not 0 <= negative_hits <= negative_total:
        raise ValueError("negative_hits must be within [0, negative_total]")

    pos_a = positive_hits + 0.5
    pos_b = positive_total - positive_hits + 0.5
    neg_a = negative_hits + 0.5
    neg_b = negative_total - negative_hits + 0.5
    alpha = 1.0 - credibility
    pos_lower = float(beta.ppf(alpha / 2.0, pos_a, pos_b))
    pos_upper = float(beta.ppf(1.0 - alpha / 2.0, pos_a, pos_b))
    neg_lower = float(beta.ppf(alpha / 2.0, neg_a, neg_b))
    neg_upper = float(beta.ppf(1.0 - alpha / 2.0, neg_a, neg_b))

    direction_probability, _ = quad(
        lambda value: beta.pdf(value, pos_a, pos_b)
        * beta.cdf(value, neg_a, neg_b),
        0.0,
        1.0,
        epsabs=1e-10,
        epsrel=1e-8,
        limit=200,
    )
    return {
        "positive_rate_posterior_mean": float(pos_a / (pos_a + pos_b)),
        "negative_rate_posterior_mean": float(neg_a / (neg_a + neg_b)),
        "posterior_direction_probability": float(
            min(1.0, max(0.0, direction_probability))
        ),
        "rate_difference_lower": float(pos_lower - neg_upper),
        "rate_difference_upper": float(pos_upper - neg_lower),
    }


def _sample_id(hit: Mapping) -> str:
    if hit.get("sample_id") not in (None, ""):
        return str(hit["sample_id"])
    return "|".join(str(hit[key]) for key in ("s", "r", "o", "t"))


def build_atomic_rule_statistics(
    rules: Sequence[AtomicConflictRule],
    hits: Iterable[Mapping],
    positive_total: int,
    negative_total: int,
    credibility: float = 0.95,
) -> List[AtomicRuleValidationStats]:
    rule_ids = [atomic_conflict_rule_id(rule) for rule in rules]
    if len(rule_ids) != len(set(rule_ids)):
        raise ValueError("Atomic candidate rules contain duplicate rule IDs")

    hit_samples: Dict[str, Dict[int, set]] = {}
    for hit in hits:
        rule_id = str(hit["rule_id"])
        label = int(hit["label"])
        if label not in (0, 1):
            raise ValueError(f"Unsupported label {label}; expected 0 or 1")
        hit_samples.setdefault(rule_id, {0: set(), 1: set()})[label].add(
            _sample_id(hit)
        )
    unknown = sorted(set(hit_samples) - set(rule_ids))
    if unknown:
        raise ValueError(f"Hit file contains unknown atomic rule IDs: {', '.join(unknown[:5])}")

    base_anomaly_rate = positive_total / float(positive_total + negative_total)
    result = []
    for rule in rules:
        rule_id = atomic_conflict_rule_id(rule)
        samples = hit_samples.get(rule_id, {0: set(), 1: set()})
        positive_hits = len(samples[1])
        negative_hits = len(samples[0])
        positive_rate = positive_hits / float(positive_total)
        negative_rate = negative_hits / float(negative_total)
        posterior = beta_binomial_direction_stats(
            positive_hits,
            positive_total,
            negative_hits,
            negative_total,
            credibility,
        )
        smoothed_positive = (positive_hits + 0.5) / float(positive_total + 1)
        smoothed_negative = (negative_hits + 0.5) / float(negative_total + 1)
        total_hits = positive_hits + negative_hits
        hit_anomaly_rate = positive_hits / float(total_hits) if total_hits else 0.0
        result.append(
            AtomicRuleValidationStats(
                rule_id=rule_id,
                predecessor_rule=rule.predecessor_rule,
                target_rule=rule.target_rule,
                positive_hits=positive_hits,
                negative_hits=negative_hits,
                positive_total=positive_total,
                negative_total=negative_total,
                positive_hit_rate=float(positive_rate),
                negative_hit_rate=float(negative_rate),
                rate_difference=float(positive_rate - negative_rate),
                rate_ratio=float(smoothed_positive / smoothed_negative),
                hit_anomaly_rate=float(hit_anomaly_rate),
                base_anomaly_rate=float(base_anomaly_rate),
                anomaly_lift=float(
                    hit_anomaly_rate / base_anomaly_rate if total_hits else 0.0
                ),
                auc=float(0.5 * (positive_rate + 1.0 - negative_rate)),
                mdl_gain=float(rule.meta.get("gain", 0.0)),
                **posterior,
            )
        )
    return result


def atomic_rejection_reasons(
    stats: AtomicRuleValidationStats,
    config: AtomicRuleSelectionConfig,
) -> List[str]:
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
    if stats.posterior_direction_probability < config.min_direction_probability:
        reasons.append("insufficient_direction_probability")
    if stats.rate_difference_lower <= config.min_rate_difference_lower:
        reasons.append("nonpositive_credible_difference")
    if stats.mdl_gain <= config.min_mdl_gain:
        reasons.append("insufficient_mdl_gain")
    return reasons


def _validate_config(config: AtomicRuleSelectionConfig) -> None:
    if config.min_positive_hits < 0:
        raise ValueError("min_positive_hits cannot be negative")
    for name in (
        "min_positive_hit_rate",
        "min_auc",
        "min_direction_probability",
        "credibility",
        "min_weight",
        "max_weight",
    ):
        value = getattr(config, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be within [0, 1]")
    if config.credibility in (0.0, 1.0):
        raise ValueError("credibility must be within (0, 1)")
    if config.min_weight > config.max_weight:
        raise ValueError("min_weight cannot exceed max_weight")
    if config.max_rules <= 0:
        raise ValueError("max_rules must be positive")


def _aggregate_union(
    selected_ids: set,
    hits: Sequence[Mapping],
    positive_total: int,
    negative_total: int,
    credibility: float,
) -> Dict[str, float]:
    samples = {0: set(), 1: set()}
    for hit in hits:
        if str(hit["rule_id"]) in selected_ids:
            samples[int(hit["label"])].add(_sample_id(hit))
    positive_hits = len(samples[1])
    negative_hits = len(samples[0])
    posterior = beta_binomial_direction_stats(
        positive_hits,
        positive_total,
        negative_hits,
        negative_total,
        credibility,
    )
    positive_rate = positive_hits / float(positive_total)
    negative_rate = negative_hits / float(negative_total)
    return {
        "positive_hits": positive_hits,
        "negative_hits": negative_hits,
        "positive_hit_rate": positive_rate,
        "negative_hit_rate": negative_rate,
        "auc": 0.5 * (positive_rate + 1.0 - negative_rate),
        **posterior,
    }


def select_atomic_conflict_rules(
    rules: Sequence[AtomicConflictRule],
    hits: Iterable[Mapping],
    positive_total: int,
    negative_total: int,
    config: AtomicRuleSelectionConfig,
) -> Tuple[List[AtomicConflictRule], Dict]:
    _validate_config(config)
    hits = list(hits)
    stats = build_atomic_rule_statistics(
        rules,
        hits,
        positive_total,
        negative_total,
        credibility=config.credibility,
    )
    stats_by_id = {item.rule_id: item for item in stats}
    rule_by_id = {atomic_conflict_rule_id(rule): rule for rule in rules}
    eligible_ids = [
        item.rule_id
        for item in stats
        if not atomic_rejection_reasons(item, config)
    ]
    eligible_ids.sort(
        key=lambda rule_id: (
            stats_by_id[rule_id].posterior_direction_probability,
            stats_by_id[rule_id].rate_difference_lower,
            stats_by_id[rule_id].auc,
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
        raw_weight = (
            normalized_gain
            * max(0.0, math.log2(item.anomaly_lift))
            * item.posterior_direction_probability
        )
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
                "validation_anomaly_lift": item.anomaly_lift,
                "validation_auc": item.auc,
                "validation_positive_rate_posterior_mean": item.positive_rate_posterior_mean,
                "validation_negative_rate_posterior_mean": item.negative_rate_posterior_mean,
                "validation_posterior_direction_probability": item.posterior_direction_probability,
                "validation_rate_difference_lower": item.rate_difference_lower,
                "validation_rate_difference_upper": item.rate_difference_upper,
                "normalized_mdl_gain": normalized_gain,
                "raw_validation_weight": raw_weight,
            }
        )
        selected.append(
            replace(
                rule,
                weight=float(weight),
                source="atomic_mdl_validated",
                meta=meta,
            )
        )

    selected_id_set = set(selected_ids)
    selected_weights = {
        rule_id: selected[index].weight
        for index, rule_id in enumerate(selected_ids)
    }
    report_rows = []
    for item in stats:
        row = asdict(item)
        row["predecessor_rule"] = list(item.predecessor_rule)
        row["target_rule"] = list(item.target_rule)
        row["selected"] = item.rule_id in selected_id_set
        row["selected_weight"] = selected_weights.get(item.rule_id)
        reasons = atomic_rejection_reasons(item, config)
        if item.rule_id in eligible_ids[config.max_rules :]:
            reasons.append("max_rules_exceeded")
        row["rejection_reasons"] = reasons
        report_rows.append(row)
    return selected, {
        "config": asdict(config),
        "candidate_rules": len(rules),
        "eligible_rules": len(eligible_ids),
        "selected_rules": len(selected),
        "positive_total": positive_total,
        "negative_total": negative_total,
        "selected_union": _aggregate_union(
            selected_id_set,
            hits,
            positive_total,
            negative_total,
            config.credibility,
        ),
        "rules": report_rows,
    }
