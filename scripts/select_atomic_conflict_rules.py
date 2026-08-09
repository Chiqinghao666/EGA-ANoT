import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atomic_conflict_graph import (
    atomic_rule_key,
    load_atomic_conflict_rules,
    write_atomic_conflict_rules_json,
)
from atomic_conflict_selection import (
    AtomicRuleSelectionConfig,
    select_atomic_conflict_rules,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_hits(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_report_csv(path, report):
    fields = [
        "rule_id",
        "predecessor_rule",
        "target_rule",
        "selected",
        "selected_weight",
        "rejection_reasons",
        "positive_hits",
        "negative_hits",
        "positive_total",
        "negative_total",
        "positive_hit_rate",
        "negative_hit_rate",
        "rate_difference",
        "rate_ratio",
        "hit_anomaly_rate",
        "base_anomaly_rate",
        "anomaly_lift",
        "auc",
        "positive_rate_posterior_mean",
        "negative_rate_posterior_mean",
        "posterior_direction_probability",
        "rate_difference_lower",
        "rate_difference_upper",
        "mdl_gain",
    ]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in report["rules"]:
            row = {key: item.get(key, "") for key in fields}
            row["predecessor_rule"] = json.dumps(item["predecessor_rule"])
            row["target_rule"] = json.dumps(item["target_rule"])
            row["rejection_reasons"] = ";".join(item["rejection_reasons"])
            writer.writerow(row)


def write_selected_csv(path, selected):
    meta_fields = [
        "gain", "support", "violations", "after_rate",
        "base_support", "base_violations", "base_rate", "suppression",
        "validation_positive_hits", "validation_negative_hits",
        "validation_positive_hit_rate", "validation_negative_hit_rate",
        "validation_rate_difference", "validation_rate_ratio",
        "validation_anomaly_lift", "validation_auc",
        "validation_posterior_direction_probability",
        "validation_rate_difference_lower", "validation_rate_difference_upper",
        "normalized_mdl_gain", "raw_validation_weight",
    ]
    fields = [
        "predecessor_rule", "target_rule", "weight", "window", "source",
        *meta_fields,
    ]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rule in selected:
            row = {
                "predecessor_rule": atomic_rule_key(rule.predecessor_rule),
                "target_rule": atomic_rule_key(rule.target_rule),
                "weight": rule.weight,
                "window": rule.window,
                "source": rule.source,
            }
            row.update({field: rule.meta.get(field, "") for field in meta_fields})
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Select Bayesian anomaly-enriched atomic conflict rules using valid only."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candidate-rules-path")
    parser.add_argument("--hits-path")
    parser.add_argument("--metadata-path")
    parser.add_argument("--output-dir", default="atomic_conflict_rules")
    parser.add_argument("--min-positive-hits", type=int, default=10)
    parser.add_argument("--min-positive-hit-rate", type=float, default=0.0)
    parser.add_argument("--min-rate-ratio", type=float, default=1.0)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.505)
    parser.add_argument("--min-direction-probability", type=float, default=0.90)
    parser.add_argument("--min-rate-difference-lower", type=float, default=0.0)
    parser.add_argument("--credibility", type=float, default=0.95)
    parser.add_argument("--min-mdl-gain", type=float, default=0.0)
    parser.add_argument("--max-rules", type=int, default=500)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--max-weight", type=float, default=1.0)
    args = parser.parse_args()

    output_dir = ROOT / args.output_dir
    candidate_path = Path(args.candidate_rules_path) if args.candidate_rules_path else output_dir / f"{args.dataset}_atomic_mdl_candidates.json"
    hits_path = Path(args.hits_path) if args.hits_path else output_dir / f"{args.dataset}_valid_atomic_conflict_hits.csv"
    metadata_path = Path(args.metadata_path) if args.metadata_path else output_dir / f"{args.dataset}_valid_atomic_conflict_hits.meta.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("dataset") != args.dataset:
        raise ValueError("Metadata dataset does not match requested dataset")
    if metadata.get("split") != "valid" or metadata.get("kind") != "time":
        raise ValueError("Atomic rule selection requires valid time-anomaly hits")
    if metadata.get("candidate_rules_sha256") != sha256_file(candidate_path):
        raise ValueError("Atomic candidate file differs from hit metadata")
    if metadata.get("hits_sha256") != sha256_file(hits_path):
        raise ValueError("Atomic validation hit file differs from metadata")

    rules = load_atomic_conflict_rules(candidate_path)
    hits = read_hits(hits_path)
    selected, report = select_atomic_conflict_rules(
        rules,
        hits,
        int(metadata["positive_total"]),
        int(metadata["negative_total"]),
        AtomicRuleSelectionConfig(
            min_positive_hits=args.min_positive_hits,
            min_positive_hit_rate=args.min_positive_hit_rate,
            min_rate_ratio=args.min_rate_ratio,
            min_lift=args.min_lift,
            min_auc=args.min_auc,
            min_direction_probability=args.min_direction_probability,
            min_rate_difference_lower=args.min_rate_difference_lower,
            credibility=args.credibility,
            min_mdl_gain=args.min_mdl_gain,
            max_rules=args.max_rules,
            min_weight=args.min_weight,
            max_weight=args.max_weight,
        ),
    )
    report.update({
        "dataset": args.dataset,
        "split": "valid",
        "kind": "time",
        "candidate_rules_path": str(candidate_path),
        "hits_path": str(hits_path),
        "metadata_path": str(metadata_path),
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / f"{args.dataset}_atomic_mdl_filtered.json"
    selected_csv_path = output_dir / f"{args.dataset}_atomic_mdl_filtered.csv"
    report_path = output_dir / f"{args.dataset}_atomic_mdl_selection.json"
    report_csv_path = output_dir / f"{args.dataset}_atomic_mdl_selection.csv"
    write_atomic_conflict_rules_json(selected_path, selected)
    write_selected_csv(selected_csv_path, selected)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    write_report_csv(report_csv_path, report)

    rejection_counts = Counter(
        reason for item in report["rules"] for reason in item["rejection_reasons"]
    )
    summary = {
        "dataset": args.dataset,
        "candidate_rules": report["candidate_rules"],
        "eligible_rules": report["eligible_rules"],
        "selected_rules": report["selected_rules"],
        "selected_union": report["selected_union"],
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "selected_rules_path": str(selected_path),
        "selected_rules_csv_path": str(selected_csv_path),
        "selection_report_path": str(report_path),
        "selection_report_csv_path": str(report_csv_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("\nTop selected atomic conflict rules:")
    selected_rows = [item for item in report["rules"] if item["selected"]]
    selected_rows.sort(
        key=lambda item: (
            item["posterior_direction_probability"],
            item["rate_difference_lower"],
            item["auc"],
        ),
        reverse=True,
    )
    for item in selected_rows[:20]:
        print(
            f"{atomic_rule_key(tuple(item['predecessor_rule']))} -> "
            f"{atomic_rule_key(tuple(item['target_rule']))}: "
            f"pos={item['positive_hits']}, neg={item['negative_hits']}, "
            f"lift={item['anomaly_lift']:.3f}, auc={item['auc']:.3f}, "
            f"Pdir={item['posterior_direction_probability']:.3f}, "
            f"lower={item['rate_difference_lower']:.6f}, "
            f"weight={item['selected_weight']:.3f}"
        )


if __name__ == "__main__":
    main()
