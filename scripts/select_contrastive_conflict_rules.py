import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contrastive_conflict_rules import (
    load_contrastive_rules,
    write_contrastive_rules_csv,
    write_contrastive_rules_json,
)
from contrastive_conflict_selection import ContrastiveSelectionConfig, select_contrastive_rules
from protocol_guard import guard_valid_selection


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Select contrastive conflict rules using valid only.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="contrastive_conflict_rules")
    parser.add_argument("--candidate-rules-path")
    parser.add_argument("--hits-path")
    parser.add_argument("--metadata-path")
    parser.add_argument("--min-anomaly-hits", type=int, default=10)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.505)
    parser.add_argument("--min-direction-probability", type=float, default=0.90)
    parser.add_argument("--min-rate-difference-lower", type=float, default=0.0)
    parser.add_argument("--credibility", type=float, default=0.95)
    parser.add_argument("--max-rules", type=int, default=500)
    args = parser.parse_args()
    guard_valid_selection(
        {
            "split": "valid",
            "candidate_rules_path": args.candidate_rules_path,
            "hits_path": args.hits_path,
            "metadata_path": args.metadata_path,
            "output_path": args.output_dir,
        }
    )

    output_dir = ROOT / args.output_dir
    candidate_path = Path(args.candidate_rules_path) if args.candidate_rules_path else output_dir / f"{args.dataset}_train_contrastive_candidates.json"
    hits_path = Path(args.hits_path) if args.hits_path else output_dir / f"{args.dataset}_valid_contrastive_hits.csv"
    meta_path = Path(args.metadata_path) if args.metadata_path else output_dir / f"{args.dataset}_valid_contrastive_hits.meta.json"
    metadata = json.loads(meta_path.read_text())
    if metadata.get("dataset") != args.dataset or metadata.get("split") != "valid":
        raise ValueError("Selection requires matching valid metadata")
    if metadata.get("candidate_rules_sha256") != sha256_file(candidate_path):
        raise ValueError("Candidate rules differ from hit metadata")
    if metadata.get("hits_sha256") != sha256_file(hits_path):
        raise ValueError("Valid hits differ from metadata")
    with hits_path.open() as handle:
        hits = list(csv.DictReader(handle))
    selected, report = select_contrastive_rules(
        load_contrastive_rules(candidate_path),
        hits,
        int(metadata["normal_total"]),
        int(metadata["anomaly_total"]),
        ContrastiveSelectionConfig(
            min_anomaly_hits=args.min_anomaly_hits,
            min_lift=args.min_lift,
            min_auc=args.min_auc,
            min_direction_probability=args.min_direction_probability,
            min_rate_difference_lower=args.min_rate_difference_lower,
            credibility=args.credibility,
            max_rules=args.max_rules,
        ),
    )
    report.update({
        "dataset": args.dataset,
        "candidate_rules_path": str(candidate_path),
        "hits_path": str(hits_path),
        "metadata_path": str(meta_path),
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / f"{args.dataset}_contrastive_filtered.json"
    selected_csv = output_dir / f"{args.dataset}_contrastive_filtered.csv"
    report_path = output_dir / f"{args.dataset}_contrastive_selection.json"
    report_csv = output_dir / f"{args.dataset}_contrastive_selection.csv"
    write_contrastive_rules_json(selected_path, selected)
    write_contrastive_rules_csv(selected_csv, selected)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    fields = sorted({key for row in report["rules"] for key in row})
    with report_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["rules"]:
            item = dict(row)
            item["rejection_reasons"] = ";".join(item["rejection_reasons"])
            writer.writerow(item)
    rejection_counts = Counter(
        reason for row in report["rules"] for reason in row["rejection_reasons"]
    )
    print(json.dumps({
        "dataset": args.dataset,
        "candidate_rules": report["candidate_rules"],
        "eligible_rules": report["eligible_rules"],
        "selected_rules": report["selected_rules"],
        "selected_union": report["selected_union"],
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "selected_rules_path": str(selected_path),
        "selection_report_path": str(report_path),
        "top_selected_rules": [
            {
                "predecessor_rule": list(rule.predecessor_rule),
                "target_rule": list(rule.target_rule),
                "gap_lower": rule.gap_lower,
                "gap_upper": rule.gap_upper,
                "weight": rule.weight,
                "valid_anomaly_hits": rule.meta.get("valid_anomaly_hits"),
                "valid_normal_hits": rule.meta.get("valid_normal_hits"),
                "valid_anomaly_lift": rule.meta.get("valid_anomaly_lift"),
                "valid_auc": rule.meta.get("valid_auc"),
                "valid_posterior_direction_probability": rule.meta.get(
                    "valid_posterior_direction_probability"
                ),
                "valid_rate_difference_lower": rule.meta.get(
                    "valid_rate_difference_lower"
                ),
            }
            for rule in selected[:20]
        ],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
