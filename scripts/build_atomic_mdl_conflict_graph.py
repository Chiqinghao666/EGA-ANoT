import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atomic_conflict_graph import (
    AtomicConflictMiner,
    AtomicConflictMinerConfig,
    atomic_conflict_rule_id,
    atomic_rule_key,
    write_atomic_conflict_rules_csv,
    write_atomic_conflict_rules_json,
)
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(
        description="Build context-conditioned atomic-rule MDL conflict candidates."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="atomic_conflict_rules")
    parser.add_argument("--window", type=int, default=180)
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--min-suppression", type=float, default=0.05)
    parser.add_argument("--max-after-rate", type=float, default=0.35)
    parser.add_argument("--max-rules", type=int, default=1000)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    miner = AtomicConflictMiner(
        temporal_model,
        AtomicConflictMinerConfig(
            window=args.window,
            min_support=args.min_support,
            min_suppression=args.min_suppression,
            max_after_rate=args.max_after_rate,
            max_rules=args.max_rules,
            min_weight=args.min_weight,
        ),
    )
    rules = miner.mine(show_progress=args.show_progress)

    output_dir = ROOT / args.output_dir
    json_path = output_dir / f"{args.dataset}_atomic_mdl_candidates.json"
    csv_path = output_dir / f"{args.dataset}_atomic_mdl_candidates.csv"
    write_atomic_conflict_rules_json(json_path, rules)
    write_atomic_conflict_rules_csv(csv_path, rules)

    summary = {
        "dataset": args.dataset,
        "config": vars(args),
        "atomic_rules": len(miner.rules),
        "atomic_contexts": len(miner.rules_by_context),
        "candidate_rules": len(rules),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "top_rules": [
            {
                "rule_id": atomic_conflict_rule_id(rule),
                "predecessor_rule": atomic_rule_key(rule.predecessor_rule),
                "target_rule": atomic_rule_key(rule.target_rule),
                "weight": rule.weight,
                **rule.meta,
            }
            for rule in rules[:20]
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
