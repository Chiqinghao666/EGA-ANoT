from dataclasses import replace
from typing import Dict, Iterable, Mapping, Sequence

from atomic_conflict_selection import AtomicRuleSelectionConfig, beta_binomial_direction_stats
from missing_support_rules import MissingSupportRule, missing_support_rule_id


def _sample_id(hit: Mapping) -> str:
    if hit.get("sample_id") not in (None, ""):
        return str(hit["sample_id"])
    return "|".join(str(hit[key]) for key in ("s", "r", "o", "t"))


def select_missing_contrastive_support_rules(
    rules: Sequence[MissingSupportRule],
    hits: Iterable[Mapping],
    positive_total: int,
    negative_total: int,
    config: AtomicRuleSelectionConfig,
    show_progress: bool = False,
):
    rule_by_id = {missing_support_rule_id(rule): rule for rule in rules}
    samples: Dict[str, Dict[int, set]] = {rule_id: {0: set(), 1: set()} for rule_id in rule_by_id}
    negative_type_counts: Dict[str, Dict[str, int]] = {rule_id: {} for rule_id in rule_by_id}
    hit_iterator = hits
    if show_progress:
        from tqdm import tqdm

        total = len(hits) if hasattr(hits, "__len__") else None
        hit_iterator = tqdm(hits, total=total, desc="missing-select-index-hits", unit="hit", mininterval=1.0)
    for hit in hit_iterator:
        rule_id = str(hit["rule_id"])
        if rule_id not in samples:
            continue
        label = int(hit["label"])
        samples[rule_id][label].add(_sample_id(hit))
        if label == 0 and hit.get("negative_type"):
            key = str(hit["negative_type"])
            negative_type_counts[rule_id][key] = negative_type_counts[rule_id].get(key, 0) + 1

    base_rate = positive_total / float(max(positive_total + negative_total, 1))
    accepted = []
    rows = []
    rule_items = rule_by_id.items()
    if show_progress:
        from tqdm import tqdm

        rule_items = tqdm(rule_items, total=len(rule_by_id), desc="missing-select-rules", unit="rule", mininterval=1.0)
    for rule_id, rule in rule_items:
        positive_hits = len(samples[rule_id][1])
        negative_hits = len(samples[rule_id][0])
        positive_rate = positive_hits / float(max(positive_total, 1))
        negative_rate = negative_hits / float(max(negative_total, 1))
        total_hits = positive_hits + negative_hits
        hit_positive_rate = positive_hits / float(max(total_hits, 1))
        lift = hit_positive_rate / max(base_rate, 1e-12) if total_hits else 0.0
        auc = 0.5 * (positive_rate + 1.0 - negative_rate)
        posterior = beta_binomial_direction_stats(
            positive_hits,
            positive_total,
            negative_hits,
            negative_total,
            config.credibility,
        )
        reasons = []
        if positive_hits < config.min_positive_hits:
            reasons.append("insufficient_positive_hits")
        if positive_rate <= negative_rate:
            reasons.append("reverse_direction")
        if lift < config.min_lift:
            reasons.append("insufficient_lift")
        if auc < config.min_auc:
            reasons.append("insufficient_auc")
        if posterior["posterior_direction_probability"] < config.min_direction_probability:
            reasons.append("insufficient_direction_probability")
        if posterior["rate_difference_lower"] <= config.min_rate_difference_lower:
            reasons.append("nonpositive_credible_difference")
        row = {
            "rule_id": rule_id,
            "positive_hits": positive_hits,
            "negative_hits": negative_hits,
            "positive_total": positive_total,
            "negative_total": negative_total,
            "positive_hit_rate": positive_rate,
            "negative_hit_rate": negative_rate,
            "anomaly_lift": lift,
            "auc": auc,
            "negative_type_counts": negative_type_counts.get(rule_id, {}),
            "rejection_reasons": reasons,
            **posterior,
        }
        rows.append(row)
        if not reasons:
            meta = dict(rule.meta)
            meta.update(
                {
                    "valid_positive_hits": float(positive_hits),
                    "valid_negative_hits": float(negative_hits),
                    "valid_lift": float(lift),
                    "valid_auc": float(auc),
                    "valid_rate_difference_lower": float(posterior["rate_difference_lower"]),
                    "valid_posterior_direction_probability": float(posterior["posterior_direction_probability"]),
                }
            )
            weight = min(config.max_weight, max(config.min_weight, rule.weight * max(lift, 1.0)))
            accepted.append(replace(rule, weight=float(weight), meta=meta))
    accepted.sort(key=lambda rule: (rule.meta.get("valid_auc", 0.0), rule.meta.get("valid_positive_hits", 0.0), missing_support_rule_id(rule)), reverse=True)
    return accepted[: config.max_rules], {
        "candidate_rules": len(rules),
        "eligible_rules": len(accepted),
        "selected_rules": min(len(accepted), config.max_rules),
        "positive_total": positive_total,
        "negative_total": negative_total,
        "selection_report": rows,
    }
