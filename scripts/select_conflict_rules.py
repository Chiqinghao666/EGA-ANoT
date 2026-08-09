import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conflict_rule_selection import (
    RuleSelectionConfig,
    load_mdl_rules,
    select_conflict_rules,
)
from mdl_conflict_miner import write_rules_json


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
        "conflict_relation",
        "target_relation",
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
        "mdl_gain",
    ]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in report["rules"]:
            row = {key: item.get(key, "") for key in fields}
            row["rejection_reasons"] = ";".join(item["rejection_reasons"])
            writer.writerow(row)


def write_selected_csv(path, selected):
    fields = [
        "conflict_relation",
        "target_relation",
        "weight",
        "conflict_type",
        "scope",
        "window",
        "source",
        "gain",
        "support",
        "violations",
        "after_rate",
        "base_rate",
        "suppression",
        "validation_positive_hits",
        "validation_negative_hits",
        "validation_positive_hit_rate",
        "validation_negative_hit_rate",
        "validation_rate_difference",
        "validation_rate_ratio",
        "validation_hit_anomaly_rate",
        "validation_base_anomaly_rate",
        "validation_anomaly_lift",
        "validation_auc",
        "normalized_mdl_gain",
        "raw_validation_weight",
    ]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rule in selected:
            row = {
                "conflict_relation": rule.conflict_relation,
                "target_relation": rule.target_relation,
                "weight": rule.weight,
                "conflict_type": rule.conflict_type,
                "scope": rule.scope,
                "window": rule.window,
                "source": rule.source,
            }
            for field in fields:
                if field not in row:
                    row[field] = rule.meta.get(field, "")
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Select anomaly-enriched MDL conflict rules using validation hits only."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candidate-rules-path")
    parser.add_argument("--hits-path")
    parser.add_argument("--metadata-path")
    parser.add_argument("--output-dir", default="mdl_conflict_rules")
    parser.add_argument("--min-positive-hits", type=int, default=20)
    parser.add_argument("--min-positive-hit-rate", type=float, default=0.0)
    parser.add_argument("--min-rate-ratio", type=float, default=1.0)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.52)
    parser.add_argument("--min-mdl-gain", type=float, default=0.0)
    parser.add_argument("--max-rules", type=int, default=200)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--max-weight", type=float, default=1.0)
    args = parser.parse_args()

    output_dir = ROOT / args.output_dir
    candidate_path = Path(args.candidate_rules_path) if args.candidate_rules_path else (
        output_dir / f"{args.dataset}_pair_mdl_conflicts.json"
    )
    hits_path = Path(args.hits_path) if args.hits_path else (
        output_dir / f"{args.dataset}_valid_conflict_rule_hits.csv"
    )
    metadata_path = Path(args.metadata_path) if args.metadata_path else (
        output_dir / f"{args.dataset}_valid_conflict_rule_hits.meta.json"
    )

    metadata = json.loads(metadata_path.read_text())
    if metadata.get("dataset") != args.dataset:
        raise ValueError(
            f"Metadata dataset {metadata.get('dataset')!r} does not match {args.dataset!r}"
        )
    if metadata.get("split") != "valid":
        raise ValueError(
            f"Rule selection requires split='valid', got {metadata.get('split')!r}"
        )
    if metadata.get("kind") != "time":
        raise ValueError(
            f"Rule selection requires kind='time', got {metadata.get('kind')!r}"
        )
    expected_hash = metadata.get("candidate_rules_sha256")
    actual_hash = sha256_file(candidate_path)
    if not expected_hash:
        raise ValueError("Metadata is missing candidate_rules_sha256")
    if expected_hash != actual_hash:
        raise ValueError(
            "Candidate rule file differs from the file used to collect validation hits"
        )
    expected_hits_hash = metadata.get("hits_sha256")
    actual_hits_hash = sha256_file(hits_path)
    if not expected_hits_hash:
        raise ValueError("Metadata is missing hits_sha256")
    if expected_hits_hash != actual_hits_hash:
        raise ValueError(
            "Validation hit file differs from the file recorded in metadata"
        )

    rules = load_mdl_rules(candidate_path)
    hits = read_hits(hits_path)
    config = RuleSelectionConfig(
        min_positive_hits=args.min_positive_hits,
        min_positive_hit_rate=args.min_positive_hit_rate,
        min_rate_ratio=args.min_rate_ratio,
        min_lift=args.min_lift,
        min_auc=args.min_auc,
        min_mdl_gain=args.min_mdl_gain,
        max_rules=args.max_rules,
        min_weight=args.min_weight,
        max_weight=args.max_weight,
    )
    selected, report = select_conflict_rules(
        rules,
        hits,
        positive_total=int(metadata["positive_total"]),
        negative_total=int(metadata["negative_total"]),
        config=config,
    )
    report["dataset"] = args.dataset
    report["split"] = metadata["split"]
    report["kind"] = metadata["kind"]
    report["candidate_rules_path"] = str(candidate_path)
    report["hits_path"] = str(hits_path)
    report["metadata_path"] = str(metadata_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / f"{args.dataset}_pair_mdl_conflicts_filtered.json"
    selected_csv_path = output_dir / f"{args.dataset}_pair_mdl_conflicts_filtered.csv"
    report_path = output_dir / f"{args.dataset}_pair_mdl_conflicts_selection.json"
    report_csv_path = output_dir / f"{args.dataset}_pair_mdl_conflicts_selection.csv"
    write_rules_json(selected_path, selected)
    write_selected_csv(selected_csv_path, selected)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    write_report_csv(report_csv_path, report)

    rejection_counts = Counter(
        reason
        for item in report["rules"]
        for reason in item["rejection_reasons"]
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
    print("\nTop selected rules:")
    selected_rows = [item for item in report["rules"] if item["selected"]]
    selected_rows.sort(
        key=lambda item: (item["auc"], item["anomaly_lift"], item["positive_hits"]),
        reverse=True,
    )
    for item in selected_rows[:20]:
        print(
            f"{item['conflict_relation']} -> {item['target_relation']}: "
            f"pos={item['positive_hits']}, neg={item['negative_hits']}, "
            f"lift={item['anomaly_lift']:.3f}, auc={item['auc']:.3f}, "
            f"weight={item['selected_weight']:.3f}"
        )


if __name__ == "__main__":
    main()
