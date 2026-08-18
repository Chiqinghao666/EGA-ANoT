import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conceptual_error_mining import (
    ConceptualMiningConfig,
    generate_train_conceptual_samples,
    mine_conceptual_error_rules,
    write_conceptual_report,
)
from conceptual_error_rules import write_conceptual_rules_csv, write_conceptual_rules_json
from protocol_guard import guard_train_mining
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(description="Mine train-only conceptual error-aware rules.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="conceptual_error_rules")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conceptual-ratio", type=float, default=0.3)
    parser.add_argument("--max-rules", type=int, default=2000)
    parser.add_argument("--min-anomaly-hits", type=int, default=10)
    parser.add_argument("--min-total-hits", type=int, default=20)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.505)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    guard_train_mining(vars(args))

    config = ConceptualMiningConfig(
        seed=args.seed,
        conceptual_ratio=args.conceptual_ratio,
        max_rules=args.max_rules,
        min_anomaly_hits=args.min_anomaly_hits,
        min_total_hits=args.min_total_hits,
        min_lift=args.min_lift,
        min_auc=args.min_auc,
    )
    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    batches, generation = generate_train_conceptual_samples(dataset_dir, config, show_progress=args.show_progress)
    rules, report = mine_conceptual_error_rules(temporal_model, batches, config, show_progress=args.show_progress)
    report["dataset"] = args.dataset
    report["generation"] = generation

    output_dir = ROOT / args.output_dir
    json_path = output_dir / f"{args.dataset}_train_conceptual_candidates.json"
    csv_path = output_dir / f"{args.dataset}_train_conceptual_candidates.csv"
    report_path = output_dir / f"{args.dataset}_train_conceptual_summary.json"
    write_conceptual_rules_json(json_path, rules)
    write_conceptual_rules_csv(csv_path, rules)
    write_conceptual_report(report_path, report)
    if not rules:
        print(
            "[warning] No conceptual candidates were produced. "
            "Check that the temporal model contains typed atomic rules and that data/<dataset>/types*.txt matches the model.",
            flush=True,
        )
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
