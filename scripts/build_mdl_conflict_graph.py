import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdl_conflict_miner import MDLConflictMiner, MDLConflictMinerConfig, write_rules_csv, write_rules_json


def main():
    parser = argparse.ArgumentParser(description="Build MDL-mined pair-level conflict rules.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="mdl_conflict_rules")
    parser.add_argument("--window", type=int, default=180)
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--min-suppression", type=float, default=0.05)
    parser.add_argument("--max-after-rate", type=float, default=0.35)
    parser.add_argument("--max-rules", type=int, default=200)
    parser.add_argument("--min-weight", type=float, default=0.1)
    args = parser.parse_args()

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    config = MDLConflictMinerConfig(
        window=args.window,
        min_support=args.min_support,
        min_suppression=args.min_suppression,
        max_after_rate=args.max_after_rate,
        max_rules=args.max_rules,
        min_weight=args.min_weight,
    )
    miner = MDLConflictMiner(temporal_model, config)
    rules = miner.mine_pair_rules()

    output_dir = ROOT / args.output_dir
    json_path = output_dir / f"{args.dataset}_pair_mdl_conflicts.json"
    csv_path = output_dir / f"{args.dataset}_pair_mdl_conflicts.csv"
    write_rules_json(json_path, rules)
    write_rules_csv(csv_path, rules)

    summary = {
        "dataset": args.dataset,
        "config": vars(args),
        "rules": len(rules),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "top_rules": [
            {
                "conflict_relation": rule.conflict_relation,
                "target_relation": rule.target_relation,
                "weight": rule.weight,
                "gain": rule.meta.get("gain"),
                "support": rule.meta.get("support"),
                "violations": rule.meta.get("violations"),
                "after_rate": rule.meta.get("after_rate"),
                "base_rate": rule.meta.get("base_rate"),
                "suppression": rule.meta.get("suppression"),
            }
            for rule in rules[:20]
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
