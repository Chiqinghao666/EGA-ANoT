import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from missing_contrastive_support_mining import (
    MissingContrastiveSupportConfig,
    generate_missing_contrastive_samples,
    mine_missing_contrastive_support_rules,
    write_missing_contrastive_report,
)
from missing_support_rules import parse_gap_bounds, write_missing_support_rules_csv, write_missing_support_rules_json
from protocol_guard import guard_train_mining
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(description="Mine missing contrastive support rules.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="missing_support_rules")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-ratio", type=float, default=0.3)
    parser.add_argument("--time-span", type=int, default=200)
    parser.add_argument("--gap-bounds", default="0,30,90,150,365")
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--min-lift", type=float, default=1.10)
    parser.add_argument("--max-rules", type=int, default=3000)
    parser.add_argument("--max-report-rows", type=int, default=2000)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    guard_train_mining(vars(args))

    config = MissingContrastiveSupportConfig(
        seed=args.seed,
        missing_ratio=args.missing_ratio,
        max_context_gap=args.time_span,
        gap_bounds=parse_gap_bounds(args.gap_bounds),
        min_support=args.min_support,
        min_lift=args.min_lift,
        max_rules=args.max_rules,
        max_report_rows=args.max_report_rows,
    )
    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    batches, generation = generate_missing_contrastive_samples(dataset_dir, config, show_progress=args.show_progress)
    rules, report = mine_missing_contrastive_support_rules(temporal_model, batches, config, show_progress=args.show_progress)
    report["dataset"] = args.dataset
    report["generation"] = generation

    output_dir = ROOT / args.output_dir
    json_path = output_dir / f"{args.dataset}_train_missing_contrastive_support_candidates.json"
    csv_path = output_dir / f"{args.dataset}_train_missing_contrastive_support_candidates.csv"
    report_path = output_dir / f"{args.dataset}_train_missing_contrastive_support_summary.json"
    write_missing_support_rules_json(json_path, rules)
    write_missing_support_rules_csv(csv_path, rules)
    write_missing_contrastive_report(report_path, report)
    print(json.dumps({
        "dataset": args.dataset,
        "candidate_rules": len(rules),
        "candidate_rules_path": str(json_path),
        "candidate_rules_csv_path": str(csv_path),
        "report_path": str(report_path),
        "generation": generation,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
