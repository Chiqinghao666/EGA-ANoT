import argparse
import csv
import json
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.metrics import accuracy_score, precision_recall_curve
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomaly_detector import AnomalyDetector
from rule_graph_features import EvidenceConfig, RuleGraphEvidenceExtractor
from scripts.evaluate_anot import DATASET_PARAMS, parse_bool, sigmoid
from scripts.evaluate_anot_valid_protocol import f05, f1, group_by_time, load_split_anomalies, read_facts


FUSION_FEATURES = (
    "missing_precursor_feature",
    "temporal_gap_feature",
    "conflict_feature",
    "support_feature",
)


def choose_threshold(pred, y):
    precision, recall, threshold = precision_recall_curve(y, pred)
    f05s = np.array([f05(precision[i], recall[i]) for i in range(len(precision))])
    best = int(np.argmax(f05s))
    cutoff = threshold[best] if best < len(threshold) else threshold[-1]
    return float(cutoff), metric_summary(pred, y, float(cutoff))


def metric_summary(pred, y, threshold):
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=int)
    pred_label = pred >= threshold
    tp = int(np.sum((pred_label == 1) & (y == 1)))
    fp = int(np.sum((pred_label == 1) & (y == 0)))
    fn = int(np.sum((pred_label == 0) & (y == 1)))
    precision = 0.0 if tp + fp == 0 else tp / float(tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / float(tp + fn)
    if len(set(y.tolist())) == 2:
        fpr, tpr, _ = metrics.roc_curve(y, pred, pos_label=1)
        auc = float(metrics.auc(fpr, tpr))
    else:
        auc = float("nan")
    return {
        "samples": int(len(y)),
        "anomalies": int(np.sum(y)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1(precision, recall)),
        "f05": float(f05(precision, recall)),
        "auc": auc,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred_label)) if len(y) else 0.0,
    }


def apply_fusion(rows, weights):
    alpha = weights["alpha"]
    scores = []
    for row in rows:
        score = alpha * row["anot_score"]
        score += weights["missing_precursor_feature"] * row["missing_precursor_feature"]
        score += weights["temporal_gap_feature"] * row["temporal_gap_feature"]
        score += weights["conflict_feature"] * row["conflict_feature"]
        score -= weights["support_feature"] * row["support_feature"]
        scores.append(score)
    return np.array(scores, dtype=float)


def search_weights(rows):
    y = np.array([row["label"] for row in rows], dtype=int)
    alpha_values = [0.5, 0.75, 1.0, 1.25, 1.5]
    feature_values = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    best = None

    for alpha, missing_w, gap_w, conflict_w, support_w in product(
        alpha_values,
        feature_values,
        feature_values,
        feature_values,
        feature_values,
    ):
        weights = {
            "alpha": alpha,
            "missing_precursor_feature": missing_w,
            "temporal_gap_feature": gap_w,
            "conflict_feature": conflict_w,
            "support_feature": support_w,
        }
        pred = apply_fusion(rows, weights)
        threshold, summary = choose_threshold(pred, y)
        weight_norm = missing_w + gap_w + conflict_w + support_w
        candidate = (
            summary["f05"],
            summary["precision"],
            -weight_norm,
            summary["auc"] if not np.isnan(summary["auc"]) else -1.0,
            threshold,
            weights,
            summary,
        )
        if best is None or candidate > best:
            best = candidate

    return {
        "threshold": float(best[4]),
        "weights": best[5],
        "valid_summary": best[6],
    }


def baseline_scores(rows):
    return np.array([row["anot_score"] for row in rows], dtype=float)


def labels(rows):
    return np.array([row["label"] for row in rows], dtype=int)


def summarize_rows(rows, score_getter):
    pred = score_getter(rows)
    y = labels(rows)
    threshold, summary = choose_threshold(pred, y)
    return threshold, summary


def collect_rows(detector, dataset_dir, split, params, args, update_with_positives):
    positives_by_time = group_by_time(read_facts(dataset_dir / f"{split}.txt"))
    split_c, split_t, split_m = load_split_anomalies(dataset_dir, split)
    extractor = RuleGraphEvidenceExtractor(detector)

    rows = {"conceptual": [], "time": [], "missing": []}
    iterator = sorted(split_c.keys())
    if args.limit_times:
        iterator = iterator[: args.limit_times]
    if args.show_progress:
        iterator = tqdm(iterator, desc=f"{split}")

    for t in iterator:
        positives = positives_by_time.get(t, [])
        if not positives:
            continue
        missing_positive = split_m[1].get(t, [])
        projected_rules = []

        for fact in positives:
            if reached_sample_limit(rows, args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["conceptual"].append(make_row(detector, extractor, edge, 0, "conceptual", params, args))
            time_row, rules = make_time_row(detector, extractor, edge, 0, params, args, split)
            rows["time"].append(time_row)
            projected_rules.append((edge, rules))

        for fact in missing_positive:
            if reached_kind_limit(rows, "missing", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["missing"].append(make_row(detector, extractor, edge, 1, "missing", params, args))

        for fact in split_c.get(t, []):
            if reached_kind_limit(rows, "conceptual", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["conceptual"].append(make_row(detector, extractor, edge, 1, "conceptual", params, args))

        for fact in split_t.get(t, []):
            if reached_kind_limit(rows, "time", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            time_row, _ = make_time_row(detector, extractor, edge, 1, params, args, split)
            rows["time"].append(time_row)

        for fact in split_m[0].get(t, []):
            if reached_kind_limit(rows, "missing", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["missing"].append(make_row(detector, extractor, edge, 0, "missing", params, args))

        if update_with_positives:
            for edge, rules in projected_rules:
                detector.update(edge, rules, params["update_sample_size"], params["update_span"])

    return rows


def reached_kind_limit(rows, kind, args):
    return bool(args.limit_samples_per_kind and len(rows[kind]) >= args.limit_samples_per_kind)


def reached_sample_limit(rows, args):
    if not args.limit_samples_per_kind:
        return False
    return all(len(kind_rows) >= args.limit_samples_per_kind for kind_rows in rows.values())


def evidence_config(params, args, kind):
    temporal_span = params["span_t"] if kind == "time" else params["span_m"]
    return EvidenceConfig(
        hop=params["hop"],
        span=params["span"],
        temporal_span=temporal_span,
        and_or=params["and_or"],
        max_rule=args.max_rule,
        max_evidence_rules=args.max_evidence_rules,
        max_common_entities=args.max_common_entities,
    )


def make_row(detector, extractor, edge, label, kind, params, args):
    if kind == "conceptual":
        raw = detector.score_edge(edge, hop=params["hop"], max_span=params["span"], and_or=params["and_or"])
        anot_score = float(sigmoid(raw))
    elif kind == "missing":
        raw = detector.score_edge_missing(
            edge,
            hop_c=params["hop"],
            max_span_c=params["span"],
            max_span_t=params["span_m"],
            and_or=params["and_or"],
            max_step=params["step"],
            aux_score=params["aux_score_m"],
            dsa=params["distribution_aware"],
            max_rule=args.max_rule,
        )
        anot_score = float(sigmoid(-raw))
    else:
        raise ValueError(f"Unsupported row kind: {kind}")

    features = extractor.extract(edge, evidence_config(params, args, kind))
    return row_from_parts(edge, label, kind, anot_score, features)


def make_time_row(detector, extractor, edge, label, params, args, split):
    raw, rules = detector.score_edge_temporal(
        edge,
        hop=params["hop"],
        max_span=params["span_t"],
        and_or=params["and_or"],
        max_step=params["step"],
        aux_score=params["aux_score"],
        dsa=params["distribution_aware"],
        max_rule=args.max_rule,
        file_type=split,
    )
    features = extractor.extract(edge, evidence_config(params, args, "time"))
    return row_from_parts(edge, label, "time", float(sigmoid(raw)), features), rules


def row_from_parts(edge, label, kind, anot_score, features):
    row = {
        "kind": kind,
        "s": int(edge[0]),
        "r": int(edge[1]),
        "o": int(edge[2]),
        "t": int(edge[3]),
        "label": int(label),
        "anot_score": float(anot_score),
    }
    row.update(features)
    return row


def fixed_summary(rows, weights, threshold):
    pred = apply_fusion(rows, weights)
    return metric_summary(pred, labels(rows), threshold)


def flatten_rows(rows_by_kind, split):
    flat = []
    for kind, rows in rows_by_kind.items():
        for row in rows:
            item = dict(row)
            item["split"] = split
            flat.append(item)
    return flat


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate deterministic Rule-Graph-RAG scoring on top of ANoT.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="rule_graph_scoring_outputs")
    parser.add_argument("--max-rule", type=int, default=10000)
    parser.add_argument("--max-evidence-rules", type=int, default=50)
    parser.add_argument("--max-common-entities", type=int, default=50)
    parser.add_argument("--limit-times", type=int, help="Limit number of time buckets for smoke tests.")
    parser.add_argument("--limit-samples-per-kind", type=int, help="Limit samples per anomaly kind for smoke tests.")
    parser.add_argument("--no-valid-update", action="store_true")
    parser.add_argument("--test-update", action="store_true")
    parser.add_argument("--write-rows", action="store_true")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    parser.add_argument("--hop", type=int)
    parser.add_argument("--span", type=int)
    parser.add_argument("--span-t", type=int)
    parser.add_argument("--span-m", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--and-or", choices=["and", "or"])
    parser.add_argument("--aux-score", type=parse_bool)
    parser.add_argument("--aux-score-m", type=parse_bool)
    parser.add_argument("--distribution-aware", type=parse_bool)
    args = parser.parse_args()

    params = DATASET_PARAMS.get(args.dataset)
    if params is None:
        raise ValueError(f"No default params for dataset {args.dataset}.")
    params = dict(params)
    for key, value in {
        "hop": args.hop,
        "span": args.span,
        "span_t": args.span_t,
        "span_m": args.span_m,
        "step": args.step,
        "and_or": args.and_or,
        "aux_score": args.aux_score,
        "aux_score_m": args.aux_score_m,
        "distribution_aware": args.distribution_aware,
    }.items():
        if value is not None:
            params[key] = value

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    detector = AnomalyDetector(temporal_model)

    valid_rows = collect_rows(
        detector,
        dataset_dir,
        "valid",
        params,
        args,
        update_with_positives=not args.no_valid_update,
    )
    test_rows = collect_rows(
        detector,
        dataset_dir,
        "test",
        params,
        args,
        update_with_positives=args.test_update,
    )

    summary = {
        "dataset": args.dataset,
        "params": params,
        "limit_times": args.limit_times,
        "valid_update": not args.no_valid_update,
        "test_update": args.test_update,
        "baseline": {},
        "rule_graph_scoring": {},
    }

    for kind in ("conceptual", "time", "missing"):
        baseline_threshold, baseline_valid = summarize_rows(valid_rows[kind], baseline_scores)
        baseline_test = metric_summary(baseline_scores(test_rows[kind]), labels(test_rows[kind]), baseline_threshold)
        search_result = search_weights(valid_rows[kind])
        scoring_test = fixed_summary(test_rows[kind], search_result["weights"], search_result["threshold"])
        summary["baseline"][kind] = {
            "valid": baseline_valid,
            "test": baseline_test,
            "threshold": baseline_threshold,
        }
        summary["rule_graph_scoring"][kind] = {
            "valid": search_result["valid_summary"],
            "test": scoring_test,
            "threshold": search_result["threshold"],
            "weights": search_result["weights"],
        }

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "smoke" if args.limit_times else "full"
    summary_path = output_dir / f"{args.dataset}_rule_graph_scoring_{suffix}.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    if args.write_rows:
        write_csv(output_dir / f"{args.dataset}_valid_rows_{suffix}.csv", flatten_rows(valid_rows, "valid"))
        write_csv(output_dir / f"{args.dataset}_test_rows_{suffix}.csv", flatten_rows(test_rows, "test"))

    print(json.dumps(summary, indent=2, sort_keys=True))
    print("summary_path:", summary_path)


if __name__ == "__main__":
    main()
