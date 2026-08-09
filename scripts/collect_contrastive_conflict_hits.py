import argparse
import csv
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomaly_detector import AnomalyDetector
from contrastive_conflict_evidence import ContrastiveConflictEvidenceExtractor
from protocol_guard import guard_valid_selection
from scripts.evaluate_anot import DATASET_PARAMS, parse_bool
from scripts.evaluate_anot_valid_protocol import group_by_time, load_split_anomalies, read_facts


FIELDS = (
    "sample_id", "split", "label", "s", "r", "o", "t", "rule_id",
    "predecessor_rule", "target_rule", "gap_lower", "gap_upper",
    "observed_gap", "rule_weight",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_id(split, label, edge):
    return "|".join((split, str(label), *(str(int(value)) for value in edge)))


def main():
    parser = argparse.ArgumentParser(description="Collect valid-only contrastive temporal pattern hits.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["valid"], default="valid")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="contrastive_conflict_rules")
    parser.add_argument("--contrastive-rules-path", required=True)
    parser.add_argument("--no-valid-update", action="store_true")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    guard_valid_selection(
        {
            "split": args.split,
            "rules_path": args.contrastive_rules_path,
            "output_path": args.output_dir,
        }
    )

    dataset_dir = ROOT / args.data_root / args.dataset
    candidate_path = Path(args.contrastive_rules_path).resolve()
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    detector = AnomalyDetector(temporal_model)
    extractor = ContrastiveConflictEvidenceExtractor(detector, candidate_path)
    normal_by_time = group_by_time(read_facts(dataset_dir / "valid.txt"))
    _, anomalies_by_time, _ = load_split_anomalies(dataset_dir, "valid")
    times = sorted(set(normal_by_time) | set(anomalies_by_time))
    iterator = tqdm(times, desc=f"{args.dataset}-valid-contrastive-hits") if args.show_progress else times
    rows = []
    totals = Counter()
    matched = {0: set(), 1: set()}
    params = DATASET_PARAMS[args.dataset]
    for time in iterator:
        normal_edges = [
            (int(f[0]), int(f[1]), int(f[2]), int(time))
            for f in normal_by_time.get(time, [])
        ]
        anomaly_edges = [
            (int(f[0]), int(f[1]), int(f[2]), int(time))
            for f in anomalies_by_time.get(time, [])
        ]
        for label, edges in ((0, normal_edges), (1, anomaly_edges)):
            for edge in edges:
                totals[label] += 1
                sid = sample_id("valid", label, edge)
                for evidence in extractor.match_rule_evidence(edge):
                    rule = evidence.rule
                    rows.append({
                        "sample_id": sid,
                        "split": "valid",
                        "label": label,
                        "s": edge[0], "r": edge[1], "o": edge[2], "t": edge[3],
                        "rule_id": evidence.rule_id,
                        "predecessor_rule": json.dumps(rule.predecessor_rule),
                        "target_rule": json.dumps(rule.target_rule),
                        "gap_lower": rule.gap_lower,
                        "gap_upper": "" if rule.gap_upper is None else rule.gap_upper,
                        "observed_gap": evidence.gap,
                        "rule_weight": rule.weight,
                    })
                    matched[label].add(sid)
        if not args.no_valid_update:
            for edge in normal_edges:
                detector.update(edge, {}, params["update_sample_size"], params["update_span"])

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    hits_path = output_dir / f"{args.dataset}_valid_contrastive_hits.csv"
    meta_path = output_dir / f"{args.dataset}_valid_contrastive_hits.meta.json"
    with hits_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "dataset": args.dataset,
        "split": "valid",
        "kind": "time",
        "candidate_rules_path": str(candidate_path),
        "candidate_rules_sha256": sha256_file(candidate_path),
        "candidate_rules": len(extractor.rules),
        "normal_total": int(totals[0]),
        "anomaly_total": int(totals[1]),
        "normal_matched_samples": len(matched[0]),
        "anomaly_matched_samples": len(matched[1]),
        "hit_rows": len(rows),
        "valid_update": not args.no_valid_update,
        "hits_path": str(hits_path),
        "hits_sha256": sha256_file(hits_path),
    }
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    print(json.dumps(metadata, indent=2, sort_keys=True))
    print("hits_path:", hits_path)
    print("metadata_path:", meta_path)


if __name__ == "__main__":
    main()
