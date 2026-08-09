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
from conflict_evidence import ConflictEvidenceConfig, ConflictEvidenceExtractor
from scripts.evaluate_anot import DATASET_PARAMS, parse_bool
from scripts.evaluate_anot_valid_protocol import group_by_time, load_split_anomalies, read_facts


HIT_FIELDS = (
    "sample_id",
    "split",
    "label",
    "s",
    "r",
    "o",
    "t",
    "rule_id",
    "conflict_relation",
    "target_relation",
    "scope",
    "conflict_type",
    "source",
    "window",
    "rule_weight",
    "evidence_count",
    "evidence_weight_sum",
    "max_evidence_weight",
    "min_delta",
    "max_delta",
    "deltas",
    "weights",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_id(split, label, edge):
    return "|".join((str(split), str(int(label)), *(str(int(value)) for value in edge)))


def iter_time_batches(dataset_dir, split):
    positives_by_time = group_by_time(read_facts(dataset_dir / f"{split}.txt"))
    _, time_anomalies, _ = load_split_anomalies(dataset_dir, split)
    times = sorted(set(positives_by_time) | set(time_anomalies))
    for time in times:
        normal_edges = [
            (int(fact[0]), int(fact[1]), int(fact[2]), int(time))
            for fact in positives_by_time.get(time, [])
        ]
        anomaly_edges = [
            (int(fact[0]), int(fact[1]), int(fact[2]), int(time))
            for fact in time_anomalies.get(time, [])
        ]
        yield int(time), normal_edges, anomaly_edges


def evidence_row(split, label, edge, evidence):
    rule = evidence.rule
    return {
        "sample_id": sample_id(split, label, edge),
        "split": split,
        "label": int(label),
        "s": int(edge[0]),
        "r": int(edge[1]),
        "o": int(edge[2]),
        "t": int(edge[3]),
        "rule_id": evidence.rule_id,
        "conflict_relation": int(rule.conflict_relation),
        "target_relation": int(rule.target_relation),
        "scope": rule.scope,
        "conflict_type": rule.conflict_type,
        "source": rule.source,
        "window": "" if rule.window is None else int(rule.window),
        "rule_weight": float(rule.weight),
        "evidence_count": int(evidence.evidence_count),
        "evidence_weight_sum": float(evidence.weight_sum),
        "max_evidence_weight": float(evidence.max_weight),
        "min_delta": min(evidence.deltas),
        "max_delta": max(evidence.deltas),
        "deltas": json.dumps(evidence.deltas),
        "weights": json.dumps(evidence.weights),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Collect per-rule MDL conflict hits on validation time-anomaly samples."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["valid"], default="valid")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="mdl_conflict_rules")
    parser.add_argument("--conflict-rules-path", required=True)
    parser.add_argument("--pair-window", type=int, default=180)
    parser.add_argument("--state-window", type=int)
    parser.add_argument("--time-decay-lambda", type=float, default=0.01)
    parser.add_argument("--max-evidence-per-rule", type=int, default=25)
    parser.add_argument("--no-valid-update", action="store_true")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    detector = AnomalyDetector(temporal_model)
    candidate_path = Path(args.conflict_rules_path).resolve()
    extractor = ConflictEvidenceExtractor(
        detector,
        dataset=args.dataset,
        rules_path=candidate_path,
        include_manual=False,
    )
    config = ConflictEvidenceConfig(
        pair_window=args.pair_window,
        state_window=args.state_window,
        time_decay_lambda=args.time_decay_lambda,
        max_evidence_per_rule=args.max_evidence_per_rule,
    )

    batches = list(iter_time_batches(dataset_dir, args.split))
    iterator = tqdm(batches, desc=f"{args.dataset}-{args.split}-conflict-hits") if args.show_progress else batches
    rows = []
    label_totals = Counter()
    matched_samples = {0: set(), 1: set()}
    update_params = DATASET_PARAMS[args.dataset]
    for _, normal_edges, anomaly_edges in iterator:
        for label, edges in ((0, normal_edges), (1, anomaly_edges)):
            for edge in edges:
                label_totals[int(label)] += 1
                for evidence in extractor.match_rule_evidence(edge, config):
                    row = evidence_row(args.split, label, edge, evidence)
                    rows.append(row)
                    matched_samples[int(label)].add(row["sample_id"])
        if not args.no_valid_update:
            for edge in normal_edges:
                detector.update(
                    edge,
                    {},
                    update_params["update_sample_size"],
                    update_params["update_span"],
                )

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    hits_path = output_dir / f"{args.dataset}_{args.split}_conflict_rule_hits.csv"
    metadata_path = output_dir / f"{args.dataset}_{args.split}_conflict_rule_hits.meta.json"
    with hits_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "kind": "time",
        "candidate_rules_path": str(candidate_path),
        "candidate_rules_sha256": sha256_file(candidate_path),
        "candidate_rules": len(extractor.rules),
        "positive_total": int(label_totals[1]),
        "negative_total": int(label_totals[0]),
        "positive_matched_samples": len(matched_samples[1]),
        "negative_matched_samples": len(matched_samples[0]),
        "hit_rows": len(rows),
        "valid_update": not args.no_valid_update,
        "config": {
            "pair_window": args.pair_window,
            "state_window": args.state_window,
            "time_decay_lambda": args.time_decay_lambda,
            "max_evidence_per_rule": args.max_evidence_per_rule,
        },
        "hits_path": str(hits_path),
        "hits_sha256": sha256_file(hits_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    print(json.dumps(metadata, indent=2, sort_keys=True))
    print("hits_path:", hits_path)
    print("metadata_path:", metadata_path)


if __name__ == "__main__":
    main()
