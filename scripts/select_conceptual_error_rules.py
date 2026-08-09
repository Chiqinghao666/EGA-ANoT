import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atomic_conflict_selection import AtomicRuleSelectionConfig
from conceptual_error_rules import load_conceptual_rules, write_conceptual_rules_csv, write_conceptual_rules_json
from conceptual_error_selection import select_conceptual_error_rules
from protocol_guard import guard_valid_selection
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(description="Select conceptual error-aware rules from valid hits.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candidate-rules-path")
    parser.add_argument("--hits-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--min-anomaly-hits", type=int, default=10)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.505)
    parser.add_argument("--min-direction-probability", type=float, default=0.90)
    parser.add_argument("--min-rate-difference-lower", type=float, default=0.0)
    parser.add_argument("--credibility", type=float, default=0.95)
    parser.add_argument("--max-rules", type=int, default=500)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    guard_valid_selection({"split": "valid", "hits_path": args.hits_path, "output_path": args.output_path})

    candidate_path = args.candidate_rules_path or f"conceptual_error_rules/{args.dataset}_train_conceptual_candidates.json"
    rules = load_conceptual_rules(ROOT / candidate_path)
    hits_payload = json.loads((ROOT / args.hits_path).read_text())
    config = AtomicRuleSelectionConfig(
        min_positive_hits=args.min_anomaly_hits,
        min_lift=args.min_lift,
        min_auc=args.min_auc,
        min_direction_probability=args.min_direction_probability,
        min_rate_difference_lower=args.min_rate_difference_lower,
        credibility=args.credibility,
        max_rules=args.max_rules,
    )
    selected, report = select_conceptual_error_rules(
        rules,
        hits_payload["hit_rows"],
        int(hits_payload["positive_total"]),
        int(hits_payload["negative_total"]),
        config,
        show_progress=args.show_progress,
    )
    out = ROOT / args.output_path
    write_conceptual_rules_json(out, selected)
    write_conceptual_rules_csv(out.with_suffix(".csv"), selected)
    report_path = out.with_name(out.stem + "_selection.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "dataset": args.dataset,
        "candidate_rules": len(rules),
        "selected_rules": len(selected),
        "selected_rules_path": str(out),
        "selection_report_path": str(report_path),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
