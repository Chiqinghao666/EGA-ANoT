import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from missing_support_mining import (
    MissingSupportMiningConfig,
    mine_missing_support_rules,
    write_missing_support_report,
)
from missing_support_rules import (
    parse_gap_bounds,
    write_missing_support_rules_csv,
    write_missing_support_rules_json,
)
from protocol_guard import guard_train_mining
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(
        description="Mine ANoT-fair Missing Support Graph rules from train facts only."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="missing_support_rules")
    parser.add_argument("--gap-bounds", default="0,30,90,150,365")
    parser.add_argument("--max-context-gap", type=int, default=365)
    parser.add_argument("--max-context-events-per-role", type=int, default=25)
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--min-context-count", type=int, default=20)
    parser.add_argument("--min-lift", type=float, default=1.10)
    parser.add_argument("--max-rules", type=int, default=3000)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--max-weight", type=float, default=1.0)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    guard_train_mining(vars(args))

    config = MissingSupportMiningConfig(
        gap_bounds=parse_gap_bounds(args.gap_bounds),
        max_context_gap=args.max_context_gap,
        max_context_events_per_role=args.max_context_events_per_role,
        min_support=args.min_support,
        min_context_count=args.min_context_count,
        min_lift=args.min_lift,
        max_rules=args.max_rules,
        min_weight=args.min_weight,
        max_weight=args.max_weight,
    )
    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    rules, report = mine_missing_support_rules(
        temporal_model,
        config,
        show_progress=args.show_progress,
    )
    report["dataset"] = args.dataset
    report["data_root"] = str(dataset_dir)

    output_dir = ROOT / args.output_dir
    json_path = output_dir / f"{args.dataset}_train_missing_support_rules.json"
    csv_path = output_dir / f"{args.dataset}_train_missing_support_rules.csv"
    report_path = output_dir / f"{args.dataset}_train_missing_support_summary.json"
    write_missing_support_rules_json(json_path, rules)
    write_missing_support_rules_csv(csv_path, rules)
    write_missing_support_report(report_path, report)

    print(json.dumps({
        "dataset": args.dataset,
        "candidate_rules": len(rules),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "report_path": str(report_path),
        "protocol": report["protocol"],
        "top_rules": report["top_rules"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
