import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contrastive_conflict_mining import (
    TrainContrastiveConfig,
    generate_anot_train_time_samples,
    mine_train_contrastive_rules,
    write_train_report,
    write_train_report_csv,
)
from contrastive_conflict_rules import (
    write_contrastive_rules_csv,
    write_contrastive_rules_json,
)
from protocol_guard import guard_train_mining
from scripts.evaluate_anot import parse_bool


def parse_int_tuple(value):
    return tuple(int(item) for item in str(value).split(",") if item.strip())


def main():
    parser = argparse.ArgumentParser(
        description="Mine contrastive temporal conflict patterns using the original ANoT time-error protocol."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="contrastive_conflict_rules")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anomaly-ratio", type=float, default=0.3)
    parser.add_argument("--time-span", type=int, default=200)
    parser.add_argument("--early-timestamps", type=int, default=10)
    parser.add_argument("--gap-bounds", default="0,30,90,180,365")
    parser.add_argument("--min-anomaly-hits", type=int, default=10)
    parser.add_argument("--min-total-hits", type=int, default=20)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.505)
    parser.add_argument("--min-direction-probability", type=float, default=0.90)
    parser.add_argument("--min-rate-difference-lower", type=float, default=0.0)
    parser.add_argument("--credibility", type=float, default=0.95)
    parser.add_argument("--min-mdl-gain", type=float, default=0.0)
    parser.add_argument("--max-rules", type=int, default=2000)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    parser.add_argument("--report-rule-mode", choices=("none", "selected", "all"), default="selected")
    parser.add_argument("--max-report-rules", type=int, default=5000)
    parser.add_argument("--compute-rejected-posterior", type=parse_bool, default=False)
    parser.add_argument("--write-audit-csv", type=parse_bool, default=False)
    parser.add_argument("--pretty-report", type=parse_bool, default=False)
    args = parser.parse_args()
    guard_train_mining(vars(args))

    config = TrainContrastiveConfig(
        seed=args.seed,
        anomaly_ratio=args.anomaly_ratio,
        time_span=args.time_span,
        early_timestamps=args.early_timestamps,
        gap_bounds=parse_int_tuple(args.gap_bounds),
        min_anomaly_hits=args.min_anomaly_hits,
        min_total_hits=args.min_total_hits,
        min_lift=args.min_lift,
        min_auc=args.min_auc,
        min_direction_probability=args.min_direction_probability,
        min_rate_difference_lower=args.min_rate_difference_lower,
        credibility=args.credibility,
        min_mdl_gain=args.min_mdl_gain,
        max_rules=args.max_rules,
        min_weight=args.min_weight,
    )
    dataset_dir = ROOT / args.data_root / args.dataset
    print(f"[1/5] Loading temporal model: {dataset_dir / 'temporal_model.pickle'}", flush=True)
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    print("[2/5] Generating train time-perturbation samples", flush=True)
    batches, generation = generate_anot_train_time_samples(
        dataset_dir,
        config,
        show_progress=args.show_progress,
    )
    print(
        "[3/5] Mining contrastive temporal patterns "
        f"from {generation['normal_samples']} normal samples and "
        f"{generation['synthetic_time_anomalies']} synthetic time anomalies",
        flush=True,
    )
    rules, report = mine_train_contrastive_rules(
        temporal_model,
        batches,
        config,
        show_progress=args.show_progress,
        report_rule_mode=args.report_rule_mode,
        max_report_rules=args.max_report_rules,
        compute_rejected_posterior=args.compute_rejected_posterior,
    )
    report["dataset"] = args.dataset
    report["generation"] = generation

    output_dir = ROOT / args.output_dir
    json_path = output_dir / f"{args.dataset}_train_contrastive_candidates.json"
    csv_path = output_dir / f"{args.dataset}_train_contrastive_candidates.csv"
    report_path = output_dir / f"{args.dataset}_train_contrastive_summary.json"
    report_csv_path = output_dir / f"{args.dataset}_train_contrastive_audit.csv"
    print(f"[4/5] Writing candidate rules: {json_path}", flush=True)
    write_contrastive_rules_json(json_path, rules)
    write_contrastive_rules_csv(csv_path, rules)
    print(f"[5/5] Writing mining reports: {report_path}", flush=True)
    write_train_report(report_path, report, pretty=args.pretty_report)
    if args.write_audit_csv:
        write_train_report_csv(report_csv_path, report)
        report_csv_output = str(report_csv_path)
    else:
        report_csv_output = None
    print("[done] Contrastive rule mining finished", flush=True)
    print(json.dumps({
        "dataset": args.dataset,
        "generation": generation,
        "patterns_observed": report["patterns_observed"],
        "eligible_patterns": report["eligible_patterns"],
        "candidate_rules": len(rules),
        "posterior_evaluated": report.get("posterior_evaluated"),
        "posterior_skipped_by_prefilter": report.get("posterior_skipped_by_prefilter"),
        "report_rule_mode": report.get("report_rule_mode"),
        "reported_rules": report.get("reported_rules"),
        "report_rules_truncated": report.get("report_rules_truncated"),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "report_path": str(report_path),
        "report_csv_path": report_csv_output,
        "top_rules": [
            {
                "predecessor_rule": list(rule.predecessor_rule),
                "target_rule": list(rule.target_rule),
                "gap_lower": rule.gap_lower,
                "gap_upper": rule.gap_upper,
                "weight": rule.weight,
                "train_anomaly_hits": rule.meta.get("train_anomaly_hits"),
                "train_normal_hits": rule.meta.get("train_normal_hits"),
                "train_anomaly_lift": rule.meta.get("train_anomaly_lift"),
                "train_auc": rule.meta.get("train_auc"),
                "train_mdl_gain": rule.meta.get("train_mdl_gain"),
            }
            for rule in rules[:20]
        ],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
