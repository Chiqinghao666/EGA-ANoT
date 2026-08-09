import argparse
import json
import pickle
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomaly_detector import AnomalyDetector
from conceptual_error_evidence import ConceptualErrorEvidenceExtractor
from conceptual_error_rules import conceptual_rule_id
from protocol_guard import guard_valid_selection
from scripts.evaluate_anot import parse_bool
from scripts.evaluate_anot_valid_protocol import group_by_time, load_split_anomalies, read_facts


def main():
    parser = argparse.ArgumentParser(description="Collect valid/test hits for conceptual error-aware rules.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--conceptual-rules-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    if args.split == "valid":
        guard_valid_selection({"split": args.split, "rules_path": args.conceptual_rules_path, "output_path": args.output_path})

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    detector = AnomalyDetector(temporal_model)
    extractor = ConceptualErrorEvidenceExtractor(detector, args.conceptual_rules_path)
    positives_by_time = group_by_time(read_facts(dataset_dir / f"{args.split}.txt"))
    split_c, _, _ = load_split_anomalies(dataset_dir, args.split)
    rows = []
    positive_total = 0
    negative_total = 0
    iterator = sorted(set(positives_by_time) | set(split_c))
    if args.show_progress:
        iterator = tqdm(iterator, desc=f"{args.dataset}-{args.split}-conceptual-hits")
    for time in iterator:
        for fact in positives_by_time.get(time, []):
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(time))
            negative_total += 1
            for rule in extractor.matched_rules(edge):
                rows.append({"rule_id": conceptual_rule_id(rule), "label": 0, "sample_id": f"{args.split}|0|{edge[0]}|{edge[1]}|{edge[2]}|{edge[3]}", "s": edge[0], "r": edge[1], "o": edge[2], "t": edge[3], "negative_type": "observed_normal"})
        for fact in split_c.get(time, []):
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(time))
            positive_total += 1
            for rule in extractor.matched_rules(edge):
                rows.append({"rule_id": conceptual_rule_id(rule), "label": 1, "sample_id": f"{args.split}|1|{edge[0]}|{edge[1]}|{edge[2]}|{edge[3]}", "s": edge[0], "r": edge[1], "o": edge[2], "t": edge[3], "negative_type": ""})

    payload = {
        "dataset": args.dataset,
        "split": args.split,
        "positive_total": positive_total,
        "negative_total": negative_total,
        "hit_rows": rows,
    }
    path = ROOT / args.output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "hit_rows"} | {"hits_path": str(path), "hit_rows": len(rows)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
