import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from atomic_conflict_selection import beta_binomial_direction_stats
from missing_support_mining import MissingSupportMiningConfig, TrainFactSupportMiner
from missing_support_rules import MissingSupportRule, missing_support_rule_id
from scripts.generate_anomalies import load_dataset


Fact = Tuple[int, int, int, int]


@dataclass(frozen=True)
class MissingContrastiveSupportConfig(MissingSupportMiningConfig):
    seed: int = 42
    missing_ratio: float = 0.3
    min_auc: float = 0.505
    min_direction_probability: float = 0.90
    min_rate_difference_lower: float = 0.0
    credibility: float = 0.95
    max_report_rows: int = 2000

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 < self.missing_ratio <= 1.0:
            raise ValueError("missing_ratio must be within (0, 1]")
        if not 0.0 < self.credibility < 1.0:
            raise ValueError("credibility must be within (0, 1)")
        if self.max_report_rows <= 0:
            raise ValueError("max_report_rows must be positive")


def _known(data: Mapping) -> set:
    facts = set()
    for split in ("train_by_time", "valid_by_time", "test_by_time"):
        for time, triples in data[split].items():
            for s, r, o in triples:
                facts.add((int(s), int(r), int(o), int(time)))
                facts.add((int(s), int(r), int(o)))
    return facts


def generate_missing_contrastive_samples(dataset_dir, config: MissingContrastiveSupportConfig, show_progress: bool = False):
    data = load_dataset(Path(dataset_dir))
    known = _known(data)
    rng = random.Random(config.seed)
    seen_entities = sorted(int(item) for item in data["seen_e"])
    samples = []
    positives_total = 0
    negatives_total = 0
    iterator = sorted(data["train_by_time"])
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="train-missing-contrastive-samples")
    for time in iterator:
        positives = sorted((int(s), int(r), int(o), int(time)) for s, r, o in data["train_by_time"][time])
        if not positives:
            continue
        positives_total += len(positives)
        target = int(len(positives) * config.missing_ratio)
        negative_rows = []
        for edge in positives:
            s, r, o, t = edge
            hard_candidates = []
            for new_o in seen_entities:
                if new_o == o:
                    continue
                candidate = (s, r, new_o, t)
                if candidate not in known and candidate[:3] not in known:
                    hard_candidates.append((candidate, "same_relation_hard_negative"))
                    break
            for new_s in seen_entities:
                if new_s == s:
                    continue
                candidate = (new_s, r, o, t)
                if candidate not in known and candidate[:3] not in known:
                    hard_candidates.append((candidate, "same_atomic_rule_hard_negative"))
                    break
            shifted = (s, r, o, max(0, t - config.max_context_gap - 1))
            if shifted not in known:
                hard_candidates.append((shifted, "support_broken_hard_negative"))
            local = (s, r, o, t + 1)
            if local not in known:
                hard_candidates.append((local, "temporal_local_hard_negative"))
            rng.shuffle(hard_candidates)
            negative_rows.extend(hard_candidates[:2])
        rng.shuffle(negative_rows)
        negative_rows = negative_rows[:target]
        if negative_rows:
            samples.append({"time": int(time), "positive": positives, "negative": negative_rows})
            negatives_total += len(negative_rows)
    return samples, {
        "seed": config.seed,
        "missing_ratio": config.missing_ratio,
        "positive_samples": positives_total,
        "hard_negative_samples": negatives_total,
        "hard_negative_types": [
            "same_relation_hard_negative",
            "same_atomic_rule_hard_negative",
            "support_broken_hard_negative",
            "temporal_local_hard_negative",
        ],
        "protocol": "train missing support positives versus train hard negatives",
    }


def mine_missing_contrastive_support_rules(
    temporal_model,
    batches: Sequence[Mapping],
    config: MissingContrastiveSupportConfig,
    show_progress: bool = True,
):
    miner = TrainFactSupportMiner(temporal_model, config)
    positive_counts: Counter = Counter()
    negative_counts: Counter = Counter()
    negative_type_counts: Dict[Tuple, Counter] = defaultdict(Counter)
    totals = {0: 0, 1: 0}
    positive_pattern_updates = 0
    negative_pattern_updates = 0
    iterator = batches
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(batches, desc="train-missing-contrastive-patterns")
    for batch in iterator:
        for edge in batch["positive"]:
            event = (int(edge[0]), int(edge[1]), int(edge[2]), int(edge[3]), "out")
            target_rules = miner._target_rules(event)
            contexts = miner._context_patterns(event)
            totals[1] += 1
            sample_patterns = set()
            for role, context_rule, lower, upper in contexts:
                for target_rule in target_rules:
                    sample_patterns.add((role, context_rule, target_rule, lower, upper))
            positive_counts.update(sample_patterns)
            positive_pattern_updates += len(sample_patterns)
        for edge, negative_type in batch["negative"]:
            event = (int(edge[0]), int(edge[1]), int(edge[2]), int(edge[3]), "out")
            target_rules = miner._target_rules(event)
            contexts = miner._context_patterns(event)
            totals[0] += 1
            sample_patterns = set()
            for role, context_rule, lower, upper in contexts:
                for target_rule in target_rules:
                    key = (role, context_rule, target_rule, lower, upper)
                    sample_patterns.add(key)
                    negative_type_counts[key][negative_type] += 1
            negative_counts.update(sample_patterns)
            negative_pattern_updates += len(sample_patterns)

    base_rate = totals[1] / float(max(totals[0] + totals[1], 1))
    report_rows = []
    rejection_counts = Counter()
    selected = []
    patterns = sorted(set(positive_counts) | set(negative_counts))
    pattern_iterator = patterns
    if show_progress:
        from tqdm import tqdm

        pattern_iterator = tqdm(patterns, desc="train-missing-contrastive-select")
    for pattern in pattern_iterator:
        role, context_rule, target_rule, lower, upper = pattern
        positive_hits = int(positive_counts.get(pattern, 0))
        negative_hits = int(negative_counts.get(pattern, 0))
        positive_rate = positive_hits / float(max(totals[1], 1))
        negative_rate = negative_hits / float(max(totals[0], 1))
        hit_total = positive_hits + negative_hits
        hit_positive_rate = positive_hits / float(max(hit_total, 1))
        lift = hit_positive_rate / max(base_rate, 1e-12) if hit_total else 0.0
        auc = 0.5 * (positive_rate + 1.0 - negative_rate)
        reasons = []
        if positive_hits < config.min_support:
            reasons.append("insufficient_positive_hits")
        if hit_total < config.min_context_count:
            reasons.append("insufficient_total_hits")
        if positive_rate <= negative_rate:
            reasons.append("reverse_direction")
        if lift < config.min_lift:
            reasons.append("insufficient_lift")
        if auc < config.min_auc:
            reasons.append("insufficient_auc")
        posterior = {
            "positive_rate_posterior_mean": 0.0,
            "negative_rate_posterior_mean": 0.0,
            "posterior_direction_probability": 0.0,
            "rate_difference_lower": -1.0,
            "rate_difference_upper": 1.0,
        }
        if not reasons:
            posterior = beta_binomial_direction_stats(
                positive_hits,
                totals[1],
                negative_hits,
                totals[0],
                config.credibility,
            )
            if posterior["posterior_direction_probability"] < config.min_direction_probability:
                reasons.append("insufficient_direction_probability")
            if posterior["rate_difference_lower"] <= config.min_rate_difference_lower:
                reasons.append("nonpositive_credible_difference")
        score = math.log2(max(lift, 1.0)) * math.sqrt(max(positive_hits, 1))
        meta = {
            "train_positive_hits": float(positive_hits),
            "train_negative_hits": float(negative_hits),
            "train_positive_hit_rate": float(positive_rate),
            "train_negative_hit_rate": float(negative_rate),
            "train_rate_difference": float(positive_rate - negative_rate),
            "train_lift": float(lift),
            "train_auc": float(auc),
            "train_score": float(score),
            **posterior,
        }
        row = {
            "rule_id": f"missing_contrastive|{role}|{context_rule}|{target_rule}|{lower}:{upper}",
            "role": role,
            "context_rule": list(context_rule),
            "target_rule": list(target_rule),
            "gap_lower": lower,
            "gap_upper": upper,
            "negative_type_counts": dict(negative_type_counts.get(pattern, {})),
            "rejection_reasons": reasons,
            **meta,
        }
        for reason in reasons:
            rejection_counts[reason] += 1
        if len(report_rows) < config.max_report_rows:
            report_rows.append(row)
        else:
            weakest_index = min(
                range(len(report_rows)),
                key=lambda index: (
                    report_rows[index]["train_score"],
                    report_rows[index]["train_auc"],
                    report_rows[index]["train_positive_hits"],
                ),
            )
            weakest = report_rows[weakest_index]
            if (
                row["train_score"],
                row["train_auc"],
                row["train_positive_hits"],
            ) > (
                weakest["train_score"],
                weakest["train_auc"],
                weakest["train_positive_hits"],
            ):
                report_rows[weakest_index] = row
        if not reasons:
            selected.append(
                MissingSupportRule(
                    context_rule=context_rule,
                    target_rule=target_rule,
                    role=role,
                    gap_lower=lower,
                    gap_upper=upper,
                    weight=float(min(config.max_weight, max(config.min_weight, score))),
                    source="missing_contrastive_support",
                    scope="missing_contrastive_support",
                    meta=meta,
                )
            )
    selected.sort(key=lambda rule: (rule.meta["train_score"], rule.meta["train_auc"], missing_support_rule_id(rule)), reverse=True)
    report_rows.sort(key=lambda row: (not row["rejection_reasons"], row["train_score"], row["train_auc"], row["train_positive_hits"]), reverse=True)
    return selected[: config.max_rules], {
        "config": asdict(config),
        "totals": totals,
        "observed_patterns": len(patterns),
        "positive_pattern_updates": positive_pattern_updates,
        "negative_pattern_updates": negative_pattern_updates,
        "rejection_counts": dict(rejection_counts),
        "candidate_rows": report_rows,
        "candidate_rows_truncated": len(patterns) > len(report_rows),
        "max_report_rows": config.max_report_rows,
        "selected_rules": min(len(selected), config.max_rules),
        "protocol": {
            "rule_source": "train_missing_contrastive_support",
            "polarity": "support",
            "uses_valid_labels": False,
            "uses_test_labels": False,
            "leave_one_out_required_at_evidence_extraction": True,
        },
    }


def write_missing_contrastive_report(path, report: Mapping) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
