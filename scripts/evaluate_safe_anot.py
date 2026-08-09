import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.metrics import accuracy_score, precision_recall_curve
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomaly_detector import AnomalyDetector
from quarantine_buffer import QuarantineBuffer
from rule_drift import RuleDriftMonitor, RuleStatsTracker
from rule_validity import RuleValidityScorer
from safe_update import SafeUpdateRouter
from scripts.evaluate_anot import DATASET_PARAMS, parse_bool, sigmoid
from scripts.evaluate_anot_valid_protocol import f05, f1, group_by_time, load_split_anomalies, read_facts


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


class SafeAnoTRuntime:
    def __init__(self, temporal_model, args):
        self.detector = AnomalyDetector(temporal_model)
        self.stats_tracker = RuleStatsTracker(temporal_model, recent_window_size=args.recent_window_size)
        self.drift_monitor = RuleDriftMonitor(
            self.stats_tracker,
            alpha=args.drift_alpha,
            beta=args.drift_beta,
            gamma=args.drift_gamma,
            hist_bins=args.hist_bins,
        )
        self.validity_scorer = RuleValidityScorer(
            self.stats_tracker,
            self.drift_monitor,
            decay_lambda=args.decay_lambda,
            min_validity=args.min_validity,
        )
        self.router = SafeUpdateRouter(
            tau_low=args.tau_low,
            tau_high=args.tau_high,
            static_weight=args.static_weight,
            temporal_weight=args.temporal_weight,
            drift_weight=args.drift_weight,
        )
        self.quarantine = QuarantineBuffer(ttl=args.quarantine_ttl)

    def update_if_safe(self, edge, rules, decision, params):
        if decision.decision != "update":
            return []
        self.detector.update(edge, rules, params["update_sample_size"], params["update_span"])
        touched = self.stats_tracker.update_recent_from_proj(rules, int(edge[3]))
        self.drift_monitor.invalidate(touched)
        self.validity_scorer.invalidate(touched)
        return touched


def temporal_scores(runtime, edge, params, args, split):
    adjusted, detail = runtime.detector.score_edge_temporal_drift_aware(
        edge,
        runtime.validity_scorer,
        hop=params["hop"],
        max_span=params["span_t"],
        and_or=params["and_or"],
        max_step=params["step"],
        aux_score=params["aux_score"],
        dsa=params["distribution_aware"],
        max_rule=args.max_rule,
        file_type=split,
        drift_mu=args.drift_mu,
    )
    return float(detail["norm_score"]), adjusted, detail, detail["proj_rules"]


def static_score(runtime, edge, params):
    raw = runtime.detector.score_edge(
        edge,
        hop=params["hop"],
        max_span=params["span"],
        and_or=params["and_or"],
    )
    return float(sigmoid(raw))


def collect_time_rows(runtime, dataset_dir, split, params, args, update_with_router):
    positives_by_time = group_by_time(read_facts(dataset_dir / f"{split}.txt"))
    _, split_t, _ = load_split_anomalies(dataset_dir, split)

    rows = []
    safe_events = []
    iterator = sorted(split_t.keys())
    if args.limit_times:
        iterator = iterator[: args.limit_times]
    if args.show_progress:
        iterator = tqdm(iterator, desc=f"safe-{split}")

    for t in iterator:
        positives = positives_by_time.get(t, [])
        for fact in positives:
            if args.limit_samples and len(rows) >= args.limit_samples:
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            s_score = static_score(runtime, edge, params)
            base_t, safe_t, detail, rules = temporal_scores(runtime, edge, params, args, split)
            decision = runtime.router.route(s_score, safe_t, detail["drift_context"])
            rows.append(row(edge, 0, s_score, base_t, safe_t, detail, decision))
            safe_events.append((edge, 0, decision))
            if decision.decision == "quarantine":
                runtime.quarantine.add(
                    edge,
                    s_score,
                    safe_t,
                    detail["drift_context"],
                    decision.risk,
                    decision.reason,
                    label=0,
                )
            if update_with_router:
                runtime.update_if_safe(edge, rules, decision, params)

        for fact in split_t.get(t, []):
            if args.limit_samples and len(rows) >= args.limit_samples:
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            s_score = static_score(runtime, edge, params)
            base_t, safe_t, detail, _ = temporal_scores(runtime, edge, params, args, split)
            decision = runtime.router.route(s_score, safe_t, detail["drift_context"])
            rows.append(row(edge, 1, s_score, base_t, safe_t, detail, decision))
            safe_events.append((edge, 1, decision))
            if decision.decision == "quarantine":
                runtime.quarantine.add(
                    edge,
                    s_score,
                    safe_t,
                    detail["drift_context"],
                    decision.risk,
                    decision.reason,
                    label=1,
                )

    return rows, safe_events


def row(edge, label, static_prob, base_temporal, safe_temporal, detail, decision):
    return {
        "s": int(edge[0]),
        "r": int(edge[1]),
        "o": int(edge[2]),
        "t": int(edge[3]),
        "label": int(label),
        "static_score": float(static_prob),
        "baseline_temporal_score": float(base_temporal),
        "safe_temporal_score": float(safe_temporal),
        "drift_context": float(detail["drift_context"]),
        "mean_validity": float(detail["mean_validity"]),
        "min_validity": float(detail["min_validity"]),
        "max_drift": float(detail["max_drift"]),
        "matched_rule_edge_count": float(detail["matched_rule_edge_count"]),
        "risk": float(decision.risk),
        "safe_decision": decision.decision,
        "safe_reason": decision.reason,
    }


def safe_update_summary(events):
    total = len(events)
    if total == 0:
        return {
            "events": 0,
            "update_count": 0,
            "reject_count": 0,
            "quarantine_count": 0,
            "quarantine_ratio": 0.0,
            "safe_update_precision": 0.0,
            "contamination_rate": 0.0,
            "reject_precision": 0.0,
        }
    update = [(label, decision) for _, label, decision in events if decision.decision == "update"]
    reject = [(label, decision) for _, label, decision in events if decision.decision == "reject"]
    quarantine = [(label, decision) for _, label, decision in events if decision.decision == "quarantine"]
    update_normal = sum(1 for label, _ in update if label == 0)
    update_anomaly = sum(1 for label, _ in update if label == 1)
    reject_anomaly = sum(1 for label, _ in reject if label == 1)
    return {
        "events": int(total),
        "update_count": int(len(update)),
        "reject_count": int(len(reject)),
        "quarantine_count": int(len(quarantine)),
        "quarantine_ratio": float(len(quarantine) / float(total)),
        "safe_update_precision": 0.0 if not update else float(update_normal / float(len(update))),
        "contamination_rate": 0.0 if not update else float(update_anomaly / float(len(update))),
        "reject_precision": 0.0 if not reject else float(reject_anomaly / float(len(reject))),
    }


def summarize_rows(rows):
    labels = np.array([item["label"] for item in rows], dtype=int)
    baseline = np.array([item["baseline_temporal_score"] for item in rows], dtype=float)
    drift = np.array([item["drift_context"] for item in rows], dtype=float)
    risk = np.array([item["risk"] for item in rows], dtype=float)
    return labels, baseline, drift, risk


def apply_drift_mu(baseline, drift_context, drift_mu):
    return np.clip(baseline * (1.0 + float(drift_mu) * drift_context), 0.0, 1.0)


def search_drift_mu(baseline, drift_context, y, candidates):
    best = None
    for drift_mu in candidates:
        pred = apply_drift_mu(baseline, drift_context, drift_mu)
        threshold, summary = choose_threshold(pred, y)
        candidate = (
            summary["f05"],
            summary["precision"],
            summary["auc"] if not np.isnan(summary["auc"]) else -1.0,
            -abs(float(drift_mu)),
            float(drift_mu),
            threshold,
            summary,
        )
        if best is None or candidate > best:
            best = candidate
    return {
        "drift_mu": best[4],
        "threshold": best[5],
        "valid_summary": best[6],
    }


def write_rows(path, rows):
    if not rows:
        return
    import csv

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Safe-AnoT drift-aware temporal scoring and safe update routing.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="safe_anot_outputs")
    parser.add_argument("--max-rule", type=int, default=10000)
    parser.add_argument("--limit-times", type=int)
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--no-valid-update", action="store_true")
    parser.add_argument("--test-update", action="store_true")
    parser.add_argument("--write-rows", action="store_true")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    parser.add_argument("--recent-window-size", type=int, default=200)
    parser.add_argument("--hist-bins", type=int, default=10)
    parser.add_argument("--drift-alpha", type=float, default=0.4)
    parser.add_argument("--drift-beta", type=float, default=0.4)
    parser.add_argument("--drift-gamma", type=float, default=0.2)
    parser.add_argument("--decay-lambda", type=float, default=0.001)
    parser.add_argument("--min-validity", type=float, default=0.05)
    parser.add_argument("--drift-mu", type=float, default=0.5)
    parser.add_argument("--tune-drift-mu", type=parse_bool, default=True)
    parser.add_argument("--tau-low", type=float, default=0.60)
    parser.add_argument("--tau-high", type=float, default=0.80)
    parser.add_argument("--static-weight", type=float, default=0.35)
    parser.add_argument("--temporal-weight", type=float, default=0.45)
    parser.add_argument("--drift-weight", type=float, default=0.20)
    parser.add_argument("--quarantine-ttl", type=int, default=200)
    parser.add_argument("--hop", type=int)
    parser.add_argument("--span", type=int)
    parser.add_argument("--span-t", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--and-or", choices=["and", "or"])
    parser.add_argument("--aux-score", type=parse_bool)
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
        "step": args.step,
        "and_or": args.and_or,
        "aux_score": args.aux_score,
        "distribution_aware": args.distribution_aware,
    }.items():
        if value is not None:
            params[key] = value

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    runtime = SafeAnoTRuntime(temporal_model, args)

    valid_rows, valid_events = collect_time_rows(
        runtime,
        dataset_dir,
        "valid",
        params,
        args,
        update_with_router=not args.no_valid_update,
    )
    y_valid, baseline_valid, drift_valid, risk_valid = summarize_rows(valid_rows)
    baseline_threshold, baseline_valid_summary = choose_threshold(baseline_valid, y_valid)
    if args.tune_drift_mu:
        drift_mu_result = search_drift_mu(
            baseline_valid,
            drift_valid,
            y_valid,
            candidates=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0],
        )
        selected_drift_mu = drift_mu_result["drift_mu"]
        safe_threshold = drift_mu_result["threshold"]
        safe_valid_summary = drift_mu_result["valid_summary"]
    else:
        selected_drift_mu = args.drift_mu
        safe_valid = apply_drift_mu(baseline_valid, drift_valid, selected_drift_mu)
        safe_threshold, safe_valid_summary = choose_threshold(safe_valid, y_valid)
    risk_threshold, risk_valid_summary = choose_threshold(risk_valid, y_valid)

    test_rows, test_events = collect_time_rows(
        runtime,
        dataset_dir,
        "test",
        params,
        args,
        update_with_router=args.test_update,
    )
    y_test, baseline_test, drift_test, risk_test = summarize_rows(test_rows)
    safe_test = apply_drift_mu(baseline_test, drift_test, selected_drift_mu)
    drift_scores = runtime.drift_monitor.all_drift_scores()
    summary = {
        "dataset": args.dataset,
        "params": params,
        "limit_times": args.limit_times,
        "limit_samples": args.limit_samples,
        "valid_update": not args.no_valid_update,
        "test_update": args.test_update,
        "safe_params": {
            "recent_window_size": args.recent_window_size,
            "hist_bins": args.hist_bins,
            "drift_alpha": args.drift_alpha,
            "drift_beta": args.drift_beta,
            "drift_gamma": args.drift_gamma,
            "decay_lambda": args.decay_lambda,
            "min_validity": args.min_validity,
            "drift_mu": args.drift_mu,
            "selected_drift_mu": selected_drift_mu,
            "tune_drift_mu": args.tune_drift_mu,
            **runtime.router.as_dict(),
        },
        "baseline_temporal": {
            "valid": baseline_valid_summary,
            "test": metric_summary(baseline_test, y_test, baseline_threshold),
            "threshold": baseline_threshold,
        },
        "safe_temporal": {
            "valid": safe_valid_summary,
            "test": metric_summary(safe_test, y_test, safe_threshold),
            "threshold": safe_threshold,
        },
        "risk_score": {
            "valid": risk_valid_summary,
            "test": metric_summary(risk_test, y_test, risk_threshold),
            "threshold": risk_threshold,
        },
        "safe_update": {
            "valid": safe_update_summary(valid_events),
            "test": safe_update_summary(test_events),
            "quarantine": runtime.quarantine.summary(),
        },
        "drift": {
            "average_rule_drift": float(np.mean(drift_scores)) if drift_scores else 0.0,
            "drifting_rule_ratio_05": float(np.mean([score > 0.5 for score in drift_scores]))
            if drift_scores
            else 0.0,
        },
    }

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "smoke" if args.limit_times or args.limit_samples else "full"
    summary_path = output_dir / f"{args.dataset}_safe_anot_{suffix}.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    if args.write_rows:
        write_rows(output_dir / f"{args.dataset}_safe_valid_rows_{suffix}.csv", valid_rows)
        write_rows(output_dir / f"{args.dataset}_safe_test_rows_{suffix}.csv", test_rows)

    print(json.dumps(summary, indent=2, sort_keys=True))
    print("summary_path:", summary_path)


if __name__ == "__main__":
    main()
