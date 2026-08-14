import argparse
import csv
import json
import multiprocessing as mp
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomaly_detector import AnomalyDetector
from atomic_conflict_evidence import AtomicConflictEvidenceExtractor
from conceptual_error_evidence import ConceptualErrorEvidenceExtractor
from conflict_evidence import ConflictEvidenceExtractor
from contrastive_conflict_evidence import ContrastiveConflictEvidenceExtractor
from missing_contrastive_support_evidence import MissingContrastiveSupportEvidenceExtractor
from missing_support_evidence import MissingSupportEvidenceExtractor
from protocol_guard import guard_test_evaluation
from result_registry import (
    build_result_registry,
    sha256_file,
    source_snapshot,
    validate_reusable_baseline_registry,
    write_result_registry,
)
from rule_graph_features import EvidenceConfig, RuleGraphEvidenceExtractor
from hdtb_evidence import HDTBEvidenceExtractor, HDTBEvidenceModel, _zero_features, sha256_file
from scripts.evaluate_anot import DATASET_PARAMS, parse_bool, sigmoid
from scripts.evaluate_anot_valid_protocol import f05, f1, group_by_time, load_split_anomalies, read_facts


_STATIC_COLLECT_CONTEXT = None
_WEIGHT_SEARCH_CONTEXT = None


def _init_static_collect(context):
    global _STATIC_COLLECT_CONTEXT
    _STATIC_COLLECT_CONTEXT = context


def _collect_static_time(t):
    """Score one test timestamp from a frozen detector snapshot."""
    detector, extractor, hdtb, positives_by_time, split_c, split_t, split_m, params, args, split = _STATIC_COLLECT_CONTEXT
    partial = {"conceptual": [], "time": [], "missing": []}
    positives = positives_by_time.get(t, [])
    if not positives:
        return partial
    for fact in positives:
        edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
        partial["conceptual"].append(make_row(detector, extractor, hdtb, edge, 0, "conceptual", params, args, split))
        time_row, _ = make_time_row(detector, extractor, hdtb, edge, 0, params, args, split)
        partial["time"].append(time_row)
    for fact in split_m[1].get(t, []):
        edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
        partial["missing"].append(make_row(detector, extractor, hdtb, edge, 1, "missing", params, args, split))
    for fact in split_c.get(t, []):
        edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
        partial["conceptual"].append(make_row(detector, extractor, hdtb, edge, 1, "conceptual", params, args, split))
    for fact in split_t.get(t, []):
        edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
        time_row, _ = make_time_row(detector, extractor, hdtb, edge, 1, params, args, split)
        partial["time"].append(time_row)
    for fact in split_m[0].get(t, []):
        edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
        partial["missing"].append(make_row(detector, extractor, hdtb, edge, 0, "missing", params, args, split))
    return partial


def _init_weight_search(context):
    global _WEIGHT_SEARCH_CONTEXT
    _WEIGHT_SEARCH_CONTEXT = context


def _search_weight_chunk(payload):
    start_index, combos = payload
    y, anot_scores, feature_matrix, feature_names, min_recall = _WEIGHT_SEARCH_CONTEXT
    best = None
    best_index = None
    for offset, combo in enumerate(combos):
        weights = {"alpha": combo[0]}
        weights.update(dict(zip(feature_names, combo[1:])))
        pred = weights["alpha"] * anot_scores + feature_matrix.dot(np.asarray(combo[1:], dtype=float))
        candidate = _score_weight_candidate(pred, y, weights, feature_names, min_recall=min_recall)
        if best is None or candidate > best:
            best = candidate
            best_index = start_index + offset
    return best, best_index


def _candidate_rank(candidate, index):
    return (*candidate[:5], -int(index))


CA_RGS_FEATURES = (
    "missing_precursor_feature",
    "temporal_gap_feature",
    "rule_successor_conflict_feature",
    "pair_relation_conflict_feature",
    "subject_state_conflict_feature",
    "atomic_rule_conflict_feature",
    "contrastive_conflict_feature",
    "support_feature",
    "hdtb_temporal_evidence",
)

HDTB_CONCEPTUAL_CALIBRATION_FEATURES = (
    "hdtb_conceptual_max_evidence",
    "hdtb_conceptual_family_coverage",
    "hdtb_strict_conceptual_evidence",
    "hdtb_weak_conceptual_evidence",
    "hdtb_single_x_conceptual_evidence",
    "hdtb_single_y_conceptual_evidence",
)

HDTB_TIME_RESIDUAL_FEATURES = (
    "hdtb_temporal_evidence",
    "hdtb_temporal_max_evidence",
    "hdtb_temporal_family_coverage",
    "hdtb_strict_temporal_evidence",
    "hdtb_weak_temporal_evidence",
    "hdtb_single_x_temporal_evidence",
    "hdtb_single_y_temporal_evidence",
)

MISSING_SUPPORT_FEATURES = (
    "support_feature",
    "missing_precursor_feature",
    "temporal_gap_feature",
    "rule_coverage_feature",
    "missing_support_feature",
    "missing_context_coverage",
    "missing_entity_history_feature",
    "missing_relation_prior_feature",
    "missing_temporal_support_feature",
    "missing_broad_support_feature",
    "missing_pair_history_feature",
    "missing_entity_relation_support_feature",
    "missing_recent_context_feature",
    "missing_contrastive_support_feature",
    "missing_contrastive_context_coverage",
    "missing_contrastive_hard_negative_margin",
    "hdtb_missing_evidence",
)

CONCEPTUAL_ERROR_FEATURES = (
    "missing_precursor_feature",
    "temporal_gap_feature",
    "rule_successor_conflict_feature",
    "pair_relation_conflict_feature",
    "subject_state_conflict_feature",
    "conceptual_error_feature",
    "conceptual_counterpart_margin_feature",
    "conceptual_bad_rule_support_feature",
    "conceptual_coverage_deficit_feature",
    "conceptual_type_incompatibility_feature",
    "conceptual_type_rarity_feature",
    "conceptual_relation_support_feature",
    "conceptual_pair_unseen_feature",
    "conceptual_pair_relation_unseen_feature",
    "conceptual_generation_novelty_feature",
    "conceptual_subject_relation_unseen_feature",
    "conceptual_object_relation_unseen_feature",
    "conceptual_entity_relation_unseen_feature",
    "conceptual_relation_role_support_feature",
    "conceptual_low_neighbor_overlap_feature",
    "support_feature",
    "hdtb_conceptual_evidence",
)

BASE_RGS_FEATURES = (
    "missing_precursor_feature",
    "temporal_gap_feature",
    "conflict_feature",
    "support_feature",
)

PAPER_ANOMALY_NAMES = {
    "conceptual": "Conceptual errors",
    "time": "Time errors",
    "missing": "Missing errors",
}

PAPER_MODEL_NAMES = {
    "baseline": "AnoT",
    "rule_graph_scoring": "RGS",
    "ca_rgs": "CA-RGS",
}


def choose_threshold(pred, y, min_recall=0.0):
    precision, recall, threshold = precision_recall_curve(y, pred)
    f05s = np.array([f05(precision[i], recall[i]) for i in range(len(precision))])
    eligible = np.where(recall >= float(min_recall))[0]
    if eligible.size:
        best = int(eligible[np.argmax(f05s[eligible])])
    else:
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
    auc = float("nan")
    ap = float("nan")
    if len(set(y.tolist())) == 2:
        fpr, tpr, _ = metrics.roc_curve(y, pred, pos_label=1)
        auc = float(metrics.auc(fpr, tpr))
        ap = float(metrics.average_precision_score(y, pred))
    return {
        "samples": int(len(y)),
        "anomalies": int(np.sum(y)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1(precision, recall)),
        "f05": float(f05(precision, recall)),
        "auc": auc,
        "pr_auc": ap,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred_label)) if len(y) else 0.0,
    }


def format_metric(value):
    if value is None or np.isnan(value):
        return "nan"
    return f"{float(value):.3f}"


def paper_metric_rows(summary):
    rows = []
    for model_key in ("baseline", "rule_graph_scoring", "ca_rgs"):
        for kind in ("conceptual", "time", "missing"):
            metrics_for_kind = summary[model_key][kind].get("test", {})
            rows.append(
                {
                    "model": PAPER_MODEL_NAMES[model_key],
                    "anomaly": PAPER_ANOMALY_NAMES[kind],
                    "precision": format_metric(metrics_for_kind.get("precision", float("nan"))),
                    "f_beta": format_metric(metrics_for_kind.get("f05", float("nan"))),
                    "auc": format_metric(metrics_for_kind.get("auc", float("nan"))),
                }
            )
    return rows


def format_paper_metric_table(summary):
    headers = ["Model", "Anomaly", "Precision", "F_beta score", "AUC"]
    rows = paper_metric_rows(summary)
    table_rows = [
        [row["model"], row["anomaly"], row["precision"], row["f_beta"], row["auc"]]
        for row in rows
    ]
    widths = [
        max(len(str(item)) for item in [header] + [row[index] for row in table_rows])
        for index, header in enumerate(headers)
    ]
    lines = []
    lines.append(" | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    lines.append("-+-".join("-" * width for width in widths))
    for row in table_rows:
        lines.append(" | ".join(str(item).ljust(widths[index]) for index, item in enumerate(row)))
    return "\n".join(lines)


def feature_sign(feature_name, kind):
    if kind == "missing":
        if feature_name in {
            "support_feature",
            "rule_coverage_feature",
            "missing_support_feature",
            "missing_context_coverage",
            "missing_entity_history_feature",
            "missing_relation_prior_feature",
            "missing_temporal_support_feature",
            "missing_broad_support_feature",
            "missing_pair_history_feature",
            "missing_entity_relation_support_feature",
            "missing_recent_context_feature",
            "missing_contrastive_support_feature",
            "missing_contrastive_context_coverage",
            "missing_contrastive_hard_negative_margin",
            "hdtb_missing_evidence",
        }:
            return 1.0
        if feature_name in {"missing_precursor_feature", "temporal_gap_feature"}:
            return -1.0
        if "conflict" in feature_name:
            return -1.0
    if kind == "conceptual" and feature_name in {
        "conceptual_relation_support_feature",
        "conceptual_relation_role_support_feature",
    }:
        return -1.0
    if kind == "conceptual" and feature_name.startswith("conceptual_"):
        return 1.0
    return -1.0 if feature_name == "support_feature" else 1.0


def apply_fusion(rows, weights, feature_names, kind):
    scores = []
    for row in rows:
        score = weights["alpha"] * row["anot_score"]
        for feature_name in feature_names:
            sign = feature_sign(feature_name, kind)
            score += sign * weights[feature_name] * row[feature_name]
        scores.append(score)
    return np.array(scores, dtype=float)


def parse_float_grid(value):
    return [float(item) for item in str(value).split(",") if item.strip()]


def progress_log(message, enabled=True):
    if enabled:
        print(f"[phase] {message}", flush=True)


def _score_weight_candidate(pred, y, weights, feature_names, min_recall=0.0):
    threshold, summary = choose_threshold(pred, y, min_recall=min_recall)
    weight_norm = sum(float(weights[name]) for name in feature_names)
    return (
        summary["f05"],
        summary["precision"],
        summary["pr_auc"] if not np.isnan(summary["pr_auc"]) else -1.0,
        -weight_norm,
        threshold,
        dict(weights),
        summary,
    )


def _best_alpha_only(anot_scores, y, alpha_values, feature_names, min_recall=0.0):
    best = None
    for alpha in alpha_values:
        weights = {"alpha": alpha}
        weights.update({name: 0.0 for name in feature_names})
        candidate = _score_weight_candidate(alpha * anot_scores, y, weights, feature_names, min_recall=min_recall)
        if best is None or candidate > best:
            best = candidate
    return best


def exhaustive_search_weights(
    y,
    anot_scores,
    feature_matrix,
    feature_names,
    alpha_values,
    feature_values,
    show_progress=False,
    desc=None,
    min_recall=0.0,
    num_workers=1,
):
    total = len(alpha_values) * (len(feature_values) ** len(feature_names))
    if num_workers > 1:
        combos = list(product(alpha_values, *([feature_values] * len(feature_names))))
        chunk_size = max(1, (len(combos) + num_workers - 1) // num_workers)
        chunks = [
            (start, combos[start : start + chunk_size])
            for start in range(0, len(combos), chunk_size)
        ]
        context = (y, anot_scores, feature_matrix, feature_names, min_recall)
        with mp.get_context("fork").Pool(
            processes=min(int(num_workers), len(chunks)),
            initializer=_init_weight_search,
            initargs=(context,),
        ) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(_search_weight_chunk, chunks),
                    total=len(chunks),
                    desc=desc,
                    unit="chunk",
                    mininterval=1.0,
                    disable=not show_progress,
                )
            )
        return max(results, key=lambda item: _candidate_rank(item[0], item[1]))[0]

    best = None
    iterator = tqdm(
        product(alpha_values, *([feature_values] * len(feature_names))),
        total=total,
        desc=desc,
        unit="combo",
        mininterval=1.0,
        disable=not show_progress,
    )
    for combo in iterator:
        alpha = combo[0]
        feature_weights = combo[1:]
        weights = {"alpha": alpha}
        weights.update(dict(zip(feature_names, feature_weights)))
        pred = alpha * anot_scores + feature_matrix.dot(np.array(feature_weights, dtype=float))
        candidate = _score_weight_candidate(pred, y, weights, feature_names, min_recall=min_recall)
        if best is None or candidate > best:
            best = candidate
    return best


def coordinate_search_weights(
    y,
    anot_scores,
    feature_matrix,
    feature_names,
    alpha_values,
    feature_values,
    passes=3,
    show_progress=False,
    desc=None,
    min_recall=0.0,
):
    best = _best_alpha_only(anot_scores, y, alpha_values, feature_names, min_recall=min_recall)
    weights = dict(best[5])
    total = len(alpha_values) + max(1, passes) * len(feature_names) * len(feature_values)
    iterator = tqdm(
        total=total,
        desc=desc,
        unit="trial",
        mininterval=1.0,
        disable=not show_progress,
    )
    try:
        iterator.update(len(alpha_values))
        for pass_index in range(max(1, passes)):
            changed = False
            for feature_index, feature_name in enumerate(feature_names):
                current_best = best
                current_value = weights[feature_name]
                for value in feature_values:
                    candidate_weights = dict(weights)
                    candidate_weights[feature_name] = float(value)
                    feature_vector = np.array(
                        [candidate_weights[name] for name in feature_names],
                        dtype=float,
                    )
                    pred = candidate_weights["alpha"] * anot_scores + feature_matrix.dot(feature_vector)
                    candidate = _score_weight_candidate(pred, y, candidate_weights, feature_names, min_recall=min_recall)
                    if candidate > current_best:
                        current_best = candidate
                    iterator.update(1)
                if current_best > best:
                    best = current_best
                    weights = dict(best[5])
                    changed = changed or weights[feature_name] != current_value
            if not changed:
                remaining = total - iterator.n
                if remaining > 0:
                    iterator.update(remaining)
                break
    finally:
        iterator.close()
    return best


def search_weights(
    rows,
    feature_names,
    kind,
    alpha_values=None,
    feature_values=None,
    show_progress=False,
    desc=None,
    mode="auto",
    max_exhaustive_combos=250000,
    coordinate_passes=3,
    min_recall=0.0,
    num_workers=1,
):
    y = np.array([row["label"] for row in rows], dtype=int)
    anot_scores = np.array([row["anot_score"] for row in rows], dtype=float)
    feature_matrix = np.array(
        [
            [feature_sign(name, kind) * row[name] for name in feature_names]
            for row in rows
        ],
        dtype=float,
    )
    alpha_values = alpha_values or [0.5, 1.0, 1.5]
    feature_values = feature_values or [0.0, 0.25, 0.5, 1.0]
    total = len(alpha_values) * (len(feature_values) ** len(feature_names))
    if mode not in {"auto", "exhaustive", "coordinate"}:
        raise ValueError("weight search mode must be auto, exhaustive, or coordinate")
    resolved_mode = mode
    if resolved_mode == "auto":
        resolved_mode = "exhaustive" if total <= max_exhaustive_combos else "coordinate"
    progress_log(
        (
            f"{desc or kind + '-weight-search'}: mode={resolved_mode}, "
            f"features={len(feature_names)}, exhaustive_combos={total}"
        ),
        show_progress,
    )
    if resolved_mode == "exhaustive":
        best = exhaustive_search_weights(
            y,
            anot_scores,
            feature_matrix,
            feature_names,
            alpha_values,
            feature_values,
            show_progress=show_progress,
            desc=desc or f"{kind}-weight-search",
            min_recall=min_recall,
            num_workers=num_workers,
        )
    else:
        best = coordinate_search_weights(
            y,
            anot_scores,
            feature_matrix,
            feature_names,
            alpha_values,
            feature_values,
            passes=coordinate_passes,
            show_progress=show_progress,
            desc=desc or f"{kind}-weight-search",
            min_recall=min_recall,
        )
    return {"threshold": float(best[4]), "weights": best[5], "valid_summary": best[6]}


def _calibration_matrix(rows, feature_names):
    return np.array(
        [
            [float(row["anot_score"])] + [float(row[name]) for name in feature_names]
            for row in rows
        ],
        dtype=float,
    )


def calibrate_logistic(valid_rows, test_rows, feature_names, kind, c_values, min_recall=0.0):
    y_valid = labels(valid_rows)
    y_test = labels(test_rows)
    x_valid = _calibration_matrix(valid_rows, feature_names)
    x_test = _calibration_matrix(test_rows, feature_names)
    best = None
    for c_value in c_values:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=float(c_value),
                class_weight="balanced",
                max_iter=1000,
                solver="liblinear",
            ),
        )
        model.fit(x_valid, y_valid)
        valid_scores = model.predict_proba(x_valid)[:, 1]
        threshold, valid_summary = choose_threshold(valid_scores, y_valid, min_recall=min_recall)
        candidate = (
            valid_summary["f05"],
            valid_summary["precision"],
            valid_summary["pr_auc"] if not np.isnan(valid_summary["pr_auc"]) else -1.0,
            -abs(float(c_value)),
            float(c_value),
            threshold,
            model,
            valid_summary,
        )
        if best is None or candidate > best:
            best = candidate

    _, _, _, _, c_value, threshold, model, valid_summary = best
    valid_scores = model.predict_proba(x_valid)[:, 1]
    test_scores = model.predict_proba(x_test)[:, 1]
    test_summary = metric_summary(test_scores, y_test, threshold)
    logistic = model.named_steps["logisticregression"]
    return {
        "threshold": float(threshold),
        "weights": {
            "calibrator": "logistic",
            "C": float(c_value),
            "intercept": [float(item) for item in logistic.intercept_],
            "coefficients": [float(item) for item in logistic.coef_[0]],
            "feature_names": ["anot_score", *feature_names],
        },
        "valid_summary": valid_summary,
        "test_summary": test_summary,
        "valid_scores": valid_scores,
        "test_scores": test_scores,
    }


def missing_fusion_feature_sets(feature_names):
    available = set(feature_names)
    candidates = {
        "anot_only": (),
        "base_rule": (
            "support_feature",
            "missing_precursor_feature",
            "temporal_gap_feature",
            "rule_coverage_feature",
        ),
        "rule_support": (
            "support_feature",
            "missing_support_feature",
            "missing_context_coverage",
            "missing_entity_history_feature",
            "missing_relation_prior_feature",
            "missing_temporal_support_feature",
        ),
        "history_support": (
            "missing_broad_support_feature",
            "missing_pair_history_feature",
            "missing_entity_relation_support_feature",
            "missing_recent_context_feature",
        ),
        "rule_history": (
            "support_feature",
            "missing_support_feature",
            "missing_context_coverage",
            "missing_entity_history_feature",
            "missing_relation_prior_feature",
            "missing_temporal_support_feature",
            "missing_broad_support_feature",
            "missing_pair_history_feature",
            "missing_entity_relation_support_feature",
            "missing_recent_context_feature",
        ),
        "all_support": tuple(feature_names),
        "contrastive_support": (
            "missing_contrastive_support_feature",
            "missing_contrastive_context_coverage",
            "missing_contrastive_hard_negative_margin",
        ),
    }
    result = {}
    for name, features in candidates.items():
        selected = tuple(feature for feature in features if feature in available)
        if name == "anot_only" or selected:
            result[name] = selected
    return result


def temporal_oof_splits(rows, folds):
    times = np.array(sorted({int(row["t"]) for row in rows}), dtype=int)
    if len(times) < 3:
        raise ValueError("Missing temporal OOF calibration requires at least three timestamps")
    fold_count = max(2, min(int(folds), len(times) - 1))
    blocks = [block for block in np.array_split(times, fold_count) if len(block)]
    splits = []
    row_times = np.array([int(row["t"]) for row in rows], dtype=int)
    for block_index in range(1, len(blocks)):
        train_times = np.concatenate(blocks[:block_index])
        holdout_times = blocks[block_index]
        train_index = np.flatnonzero(np.isin(row_times, train_times))
        holdout_index = np.flatnonzero(np.isin(row_times, holdout_times))
        if train_index.size and holdout_index.size:
            splits.append((train_index, holdout_index, holdout_times.tolist()))
    if not splits:
        raise ValueError("Missing temporal OOF calibration could not construct chronological folds")
    return splits


def _missing_model_candidate_specs(feature_names, c_values):
    candidates = []
    for feature_set_name, selected_features in missing_fusion_feature_sets(feature_names).items():
        for c_value in c_values:
            candidates.append(
                {
                    "name": f"logistic:{feature_set_name}:C={c_value}",
                    "family": "logistic",
                    "feature_set": feature_set_name,
                    "selected_features": selected_features,
                    "model": make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=float(c_value),
                            class_weight="balanced",
                            max_iter=1000,
                            solver="liblinear",
                        ),
                    ),
                    "complexity": 1.0 + len(selected_features) * 0.01 + float(c_value) * 0.001,
                }
            )
        if selected_features:
            for depth in (1, 2):
                for learning_rate in (0.02, 0.05):
                    candidates.append(
                        {
                            "name": f"gb:{feature_set_name}:depth={depth}:lr={learning_rate}",
                            "family": "gradient_boosting",
                            "feature_set": feature_set_name,
                            "selected_features": selected_features,
                            "model": GradientBoostingClassifier(
                                max_depth=depth,
                                learning_rate=learning_rate,
                                n_estimators=80,
                                random_state=42,
                            ),
                            "complexity": 2.0 + depth + learning_rate + len(selected_features) * 0.01,
                        }
                    )
    return candidates


def _fit_missing_candidate(model, family, x_train, y_train):
    if family == "gradient_boosting":
        class_counts = np.bincount(y_train, minlength=2).astype(float)
        sample_weight = np.array(
            [len(y_train) / max(2.0 * class_counts[int(label)], 1.0) for label in y_train],
            dtype=float,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(x_train, y_train)
    return model


def threshold_at_positive_rate(scores, positive_rate):
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        raise ValueError("Cannot derive a threshold from empty scores")
    positive_rate = float(np.clip(positive_rate, 0.0, 1.0))
    if positive_rate <= 0.0:
        return float(np.nextafter(np.max(scores), np.inf))
    if positive_rate >= 1.0:
        return float(np.min(scores))
    candidates = np.unique(scores)
    rates = np.array([np.mean(scores >= threshold) for threshold in candidates], dtype=float)
    differences = np.abs(rates - positive_rate)
    best_difference = float(np.min(differences))
    tied = candidates[np.isclose(differences, best_difference)]
    return float(np.max(tied))


def calibrate_missing_temporal_oof(
    valid_rows,
    test_rows,
    feature_names,
    c_values,
    folds=4,
    min_recall=0.0,
    show_progress=False,
    hdtb_min_valid_gain=0.002,
):
    y_valid = labels(valid_rows)
    y_test = labels(test_rows)
    splits = temporal_oof_splits(valid_rows, folds)
    candidates = _missing_model_candidate_specs(feature_names, c_values)
    iterator = tqdm(
        candidates,
        desc="missing-temporal-oof-select",
        unit="candidate",
        mininterval=1.0,
        disable=not show_progress,
    )
    best = None
    best_without_hdtb = None
    for candidate_spec in iterator:
        selected_features = candidate_spec["selected_features"]
        x_valid = _calibration_matrix(valid_rows, selected_features)
        oof_scores = []
        oof_labels = []
        fold_summaries = []
        for train_index, holdout_index, holdout_times in splits:
            model = clone(candidate_spec["model"])
            _fit_missing_candidate(
                model,
                candidate_spec["family"],
                x_valid[train_index],
                y_valid[train_index],
            )
            holdout_scores = model.predict_proba(x_valid[holdout_index])[:, 1]
            oof_scores.extend(holdout_scores.tolist())
            oof_labels.extend(y_valid[holdout_index].tolist())
            threshold, fold_summary = choose_threshold(
                holdout_scores,
                y_valid[holdout_index],
                min_recall=min_recall,
            )
            fold_summaries.append({"times": holdout_times, "threshold": threshold, **fold_summary})
        oof_scores = np.asarray(oof_scores, dtype=float)
        oof_labels = np.asarray(oof_labels, dtype=int)
        oof_threshold, oof_summary = choose_threshold(oof_scores, oof_labels, min_recall=min_recall)
        oof_positive_rate = float(np.mean(oof_scores >= oof_threshold))
        min_fold_f05 = min(summary["f05"] for summary in fold_summaries)
        candidate = (
            oof_summary["f05"],
            oof_summary["precision"],
            min_fold_f05,
            oof_summary["pr_auc"] if not np.isnan(oof_summary["pr_auc"]) else -1.0,
            -candidate_spec["complexity"],
            candidate_spec,
            float(oof_threshold),
            oof_positive_rate,
            oof_summary,
            fold_summaries,
        )
        if best is None or candidate[:5] > best[:5]:
            best = candidate

        uses_hdtb = "hdtb_missing_evidence" in selected_features
        if not uses_hdtb and (best_without_hdtb is None or candidate[:5] > best_without_hdtb[:5]):
            best_without_hdtb = candidate

    selected = best
    if (
        best_without_hdtb is not None
        and "hdtb_missing_evidence" in best[5]["selected_features"]
        and not hdtb_candidate_passes_guard(best[8], best_without_hdtb[8], hdtb_min_valid_gain)
    ):
        selected = best_without_hdtb
    _, _, _, _, _, selected_spec, oof_threshold, oof_positive_rate, oof_summary, fold_summaries = selected
    selected_features = selected_spec["selected_features"]
    x_valid = _calibration_matrix(valid_rows, selected_features)
    x_test = _calibration_matrix(test_rows, selected_features)
    final_model = clone(selected_spec["model"])
    _fit_missing_candidate(final_model, selected_spec["family"], x_valid, y_valid)
    valid_scores = final_model.predict_proba(x_valid)[:, 1]
    test_scores = final_model.predict_proba(x_test)[:, 1]
    threshold = threshold_at_positive_rate(valid_scores, oof_positive_rate)
    valid_summary = metric_summary(valid_scores, y_valid, threshold)
    test_summary = metric_summary(test_scores, y_test, threshold)
    metadata = {
        "calibrator": "missing_temporal_oof",
        "selected_candidate": selected_spec["name"],
        "model_family": selected_spec["family"],
        "feature_set": selected_spec["feature_set"],
        "feature_names": ["anot_score", *selected_features],
        "selection_metric": "chronological_oof_valid_f05_then_precision_then_worst_fold_f05_then_pr_auc",
        "folds": len(splits),
        "candidate_count": len(candidates),
        "oof_summary": oof_summary,
        "oof_threshold": float(oof_threshold),
        "oof_positive_rate": oof_positive_rate,
        "threshold_source": "full_valid_score_quantile_matched_to_oof_positive_rate",
        "oof_fold_summaries": fold_summaries,
        "hdtb_min_valid_gain": float(hdtb_min_valid_gain),
        "hdtb_selected": "hdtb_missing_evidence" in selected_features,
    }
    if selected_spec["family"] == "logistic":
        logistic = final_model.named_steps["logisticregression"]
        metadata.update(
            {
                "C": float(logistic.C),
                "intercept": [float(item) for item in logistic.intercept_],
                "coefficients": [float(item) for item in logistic.coef_[0]],
            }
        )
    else:
        model = final_model
        metadata.update(
            {
                "max_depth": int(model.max_depth),
                "learning_rate": float(model.learning_rate),
                "n_estimators": int(model.n_estimators),
                "random_state": int(model.random_state),
            }
        )
    return {
        "threshold": float(threshold),
        "weights": metadata,
        "valid_summary": valid_summary,
        "test_summary": test_summary,
        "valid_scores": valid_scores,
        "test_scores": test_scores,
    }


def conceptual_boosted_feature_names(feature_names):
    preferred = (
        "conceptual_type_rarity_feature",
        "conceptual_relation_support_feature",
        "conceptual_type_incompatibility_feature",
        "conceptual_error_feature",
        "conceptual_pair_unseen_feature",
        "conceptual_pair_relation_unseen_feature",
        "conceptual_generation_novelty_feature",
        "conceptual_subject_relation_unseen_feature",
        "conceptual_object_relation_unseen_feature",
        "conceptual_entity_relation_unseen_feature",
        "conceptual_relation_role_support_feature",
        "conceptual_low_neighbor_overlap_feature",
    )
    available = set(feature_names)
    return tuple(feature for feature in preferred if feature in available)


def calibrate_conceptual_boosted_type(valid_rows, test_rows, feature_names, show_progress=False):
    selected_features = conceptual_boosted_feature_names(feature_names)
    y_valid = labels(valid_rows)
    y_test = labels(test_rows)
    progress_log(
        f"conceptual boosted calibration: features={['anot_score', *selected_features]}",
        show_progress,
    )
    x_valid = _calibration_matrix(valid_rows, selected_features)
    x_test = _calibration_matrix(test_rows, selected_features)
    model = GradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.02,
        n_estimators=80,
        random_state=42,
    )
    progress_log("conceptual boosted calibration: fitting GradientBoostingClassifier", show_progress)
    model.fit(x_valid, y_valid)
    progress_log("conceptual boosted calibration: scoring valid/test", show_progress)
    valid_scores = model.predict_proba(x_valid)[:, 1]
    threshold, valid_summary = choose_threshold(valid_scores, y_valid)
    test_scores = model.predict_proba(x_test)[:, 1]
    test_summary = metric_summary(test_scores, y_test, threshold)
    return {
        "threshold": float(threshold),
        "weights": {
            "calibrator": "conceptual_boosted_type",
            "model": "GradientBoostingClassifier",
            "max_depth": 3,
            "learning_rate": 0.02,
            "n_estimators": 80,
            "random_state": 42,
            "feature_names": ["anot_score", *selected_features],
        },
        "valid_summary": valid_summary,
        "test_summary": test_summary,
        "valid_scores": valid_scores,
        "test_scores": test_scores,
    }


def conceptual_fair_feature_sets(feature_names):
    available = set(feature_names)
    candidates = {
        "novelty": (
            "conceptual_pair_unseen_feature",
            "conceptual_pair_relation_unseen_feature",
            "conceptual_generation_novelty_feature",
        ),
        "role": (
            "conceptual_subject_relation_unseen_feature",
            "conceptual_object_relation_unseen_feature",
            "conceptual_entity_relation_unseen_feature",
            "conceptual_relation_role_support_feature",
            "conceptual_low_neighbor_overlap_feature",
        ),
        "object_role": (
            "conceptual_object_relation_unseen_feature",
            "conceptual_relation_role_support_feature",
            "conceptual_low_neighbor_overlap_feature",
        ),
        "type": (
            "conceptual_type_rarity_feature",
            "conceptual_relation_support_feature",
            "conceptual_type_incompatibility_feature",
            "conceptual_error_feature",
        ),
        "novelty_type": (
            "conceptual_pair_unseen_feature",
            "conceptual_pair_relation_unseen_feature",
            "conceptual_generation_novelty_feature",
            "conceptual_type_rarity_feature",
            "conceptual_relation_support_feature",
            "conceptual_type_incompatibility_feature",
            "conceptual_error_feature",
        ),
        "novelty_role": (
            "conceptual_pair_unseen_feature",
            "conceptual_pair_relation_unseen_feature",
            "conceptual_generation_novelty_feature",
            "conceptual_subject_relation_unseen_feature",
            "conceptual_object_relation_unseen_feature",
            "conceptual_entity_relation_unseen_feature",
            "conceptual_relation_role_support_feature",
            "conceptual_low_neighbor_overlap_feature",
        ),
        "novelty_type_role": (
            "conceptual_pair_unseen_feature",
            "conceptual_pair_relation_unseen_feature",
            "conceptual_generation_novelty_feature",
            "conceptual_subject_relation_unseen_feature",
            "conceptual_object_relation_unseen_feature",
            "conceptual_entity_relation_unseen_feature",
            "conceptual_relation_role_support_feature",
            "conceptual_low_neighbor_overlap_feature",
            "conceptual_type_rarity_feature",
            "conceptual_relation_support_feature",
            "conceptual_type_incompatibility_feature",
            "conceptual_error_feature",
        ),
        "rule_context": (
            "support_feature",
            "missing_precursor_feature",
            "temporal_gap_feature",
            "rule_successor_conflict_feature",
            "conceptual_pair_unseen_feature",
            "conceptual_pair_relation_unseen_feature",
            "conceptual_generation_novelty_feature",
            "conceptual_subject_relation_unseen_feature",
            "conceptual_object_relation_unseen_feature",
            "conceptual_entity_relation_unseen_feature",
            "conceptual_relation_role_support_feature",
            "conceptual_low_neighbor_overlap_feature",
        ),
    }
    result = {}
    for name, features in candidates.items():
        selected = tuple(feature for feature in features if feature in available)
        if selected:
            result[name] = selected
            if "hdtb_conceptual_evidence" in available:
                result[f"{name}_hdtb"] = (*selected, "hdtb_conceptual_evidence")
    hdtb_context = (
        "hdtb_conceptual_evidence",
        "hdtb_conceptual_max_evidence",
        "hdtb_conceptual_family_coverage",
        "hdtb_strict_conceptual_evidence",
        "hdtb_weak_conceptual_evidence",
        "hdtb_single_x_conceptual_evidence",
        "hdtb_single_y_conceptual_evidence",
    )
    selected_hdtb_context = tuple(feature for feature in hdtb_context if feature in available)
    if selected_hdtb_context:
        result["hdtb_multiscale"] = selected_hdtb_context
        for name in ("novelty", "role", "novelty_role"):
            if name in result:
                result[f"{name}_hdtb_multiscale"] = (*result[name], *selected_hdtb_context)
    return result


def _candidate_score_tuple(valid_summary, model_complexity):
    return (
        valid_summary["f05"],
        valid_summary["precision"],
        valid_summary["auc"] if not np.isnan(valid_summary["auc"]) else -1.0,
        -float(model_complexity),
    )


def hdtb_candidate_passes_guard(candidate_summary, baseline_summary, min_f05_gain):
    """Require a real validation Pareto improvement before replacing CA-RGS."""
    return (
        candidate_summary["f05"] >= baseline_summary["f05"] + float(min_f05_gain)
        and candidate_summary["precision"] >= baseline_summary["precision"]
        and candidate_summary["auc"] >= baseline_summary["auc"]
    )


def calibrate_time_hdtb_residual(
    valid_rows,
    test_rows,
    base_result,
    base_feature_names,
    hdtb_feature_names,
    min_valid_gain=0.002,
    show_progress=False,
):
    """Try compact HDTB residuals without expanding Time's exhaustive grid.

    The established CA-RGS Time score remains the base.  Each HDTB summary is
    tested independently on valid, so multi-scale HDTB does not turn an
    8-feature search into an impractical full Cartesian product.
    """
    y_valid = labels(valid_rows)
    y_test = labels(test_rows)
    base_valid_scores = apply_fusion(valid_rows, base_result["weights"], base_feature_names, "time")
    base_test_scores = apply_fusion(test_rows, base_result["weights"], base_feature_names, "time")
    base_threshold, base_valid_summary = choose_threshold(base_valid_scores, y_valid)
    base_test_summary = metric_summary(base_test_scores, y_test, base_threshold)
    candidates = [("none", 0.0, base_valid_scores, base_test_scores, base_threshold, base_valid_summary)]
    weights = (0.05, 0.1, 0.25, 0.5, 1.0)
    iterator = tqdm(
        [(feature, weight) for feature in hdtb_feature_names for weight in weights],
        desc="time-hdtb-residual-select",
        unit="candidate",
        mininterval=1.0,
        disable=not show_progress,
    )
    for feature, weight in iterator:
        if not all(feature in row for row in valid_rows):
            continue
        valid_scores = base_valid_scores + float(weight) * np.asarray(
            [float(row[feature]) for row in valid_rows], dtype=float
        )
        threshold, valid_summary = choose_threshold(valid_scores, y_valid)
        if not hdtb_candidate_passes_guard(valid_summary, base_valid_summary, min_valid_gain):
            continue
        test_scores = base_test_scores + float(weight) * np.asarray(
            [float(row[feature]) for row in test_rows], dtype=float
        )
        candidates.append((feature, float(weight), valid_scores, test_scores, threshold, valid_summary))

    selected = max(candidates, key=lambda item: _candidate_score_tuple(item[5], abs(item[1])))
    feature, weight, valid_scores, test_scores, threshold, valid_summary = selected
    return {
        "threshold": float(threshold),
        "weights": {
            "calibrator": "time_hdtb_residual",
            "base_weights": dict(base_result["weights"]),
            "base_feature_names": list(base_feature_names),
            "selected_hdtb_feature": None if feature == "none" else feature,
            "hdtb_weight": float(weight),
            "hdtb_selected": feature != "none",
            "hdtb_min_valid_gain": float(min_valid_gain),
            "candidate_count": 1 + len(hdtb_feature_names) * len(weights),
            "selection_metric": "valid_f_beta_gain_then_precision_then_auc",
        },
        "valid_summary": valid_summary,
        "test_summary": metric_summary(test_scores, y_test, threshold),
        "valid_scores": valid_scores,
        "test_scores": test_scores,
        "base_test_summary": base_test_summary,
    }


def _linear_conceptual_scores(rows, weights):
    scores = np.zeros(len(rows), dtype=float)
    for feature_name, weight in weights.items():
        if feature_name == "gate_pair":
            values = np.array(
                [
                    float(row.get("conceptual_pair_unseen_feature", 0.0)) * float(row["anot_score"])
                    for row in rows
                ],
                dtype=float,
            )
        elif feature_name == "gate_pair_relation":
            values = np.array(
                [
                    float(row.get("conceptual_pair_relation_unseen_feature", 0.0)) * float(row["anot_score"])
                    for row in rows
                ],
                dtype=float,
            )
        else:
            values = np.array([float(row.get(feature_name, 0.0)) for row in rows], dtype=float)
        scores += float(weight) * values
    return scores


def _temporal_holdout_indices(rows, holdout_fraction=0.5):
    times = np.array([int(row["t"]) for row in rows], dtype=int)
    order = np.argsort(times)
    cut = int(len(order) * (1.0 - holdout_fraction))
    train_index = order[:cut]
    holdout_index = order[cut:]
    if train_index.size == 0 or holdout_index.size == 0:
        midpoint = len(order) // 2
        train_index = order[:midpoint]
        holdout_index = order[midpoint:]
    return train_index, holdout_index


def calibrate_conceptual_fair_select(valid_rows, test_rows, feature_names, show_progress=False, hdtb_min_valid_gain=0.002):
    y_valid = labels(valid_rows)
    y_test = labels(test_rows)
    feature_sets = conceptual_fair_feature_sets(feature_names)
    candidates = []

    linear_weight_values = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
    for pair_weight in linear_weight_values:
        for pair_relation_weight in linear_weight_values:
            for missing_precursor_weight in (0.0, 0.25, 0.5):
                weights = {
                    "anot_score": 1.0,
                    "conceptual_pair_unseen_feature": pair_weight,
                    "conceptual_pair_relation_unseen_feature": pair_relation_weight,
                    "missing_precursor_feature": missing_precursor_weight,
                }
                candidates.append(
                    {
                        "name": (
                            "linear_novel:"
                            f"pair={pair_weight}:pair_relation={pair_relation_weight}:"
                            f"missing_precursor={missing_precursor_weight}"
                        ),
                        "kind": "linear",
                        "feature_set_name": "linear_novel",
                        "selected_features": tuple(weights.keys()),
                        "weights": weights,
                        "complexity": 0.5 + sum(abs(value) for value in weights.values()) * 0.01,
                    }
                )

    role_weight_values = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
    for pair_weight in (0.0, 0.25, 0.5):
        for entity_relation_weight in role_weight_values:
            for low_overlap_weight in role_weight_values:
                for role_support_weight in (-1.0, -0.75, -0.5, -0.25, 0.0):
                    weights = {
                        "anot_score": 1.0,
                        "conceptual_pair_unseen_feature": pair_weight,
                        "conceptual_entity_relation_unseen_feature": entity_relation_weight,
                        "conceptual_low_neighbor_overlap_feature": low_overlap_weight,
                        "conceptual_relation_role_support_feature": role_support_weight,
                    }
                    candidates.append(
                        {
                            "name": (
                                "linear_role:"
                                f"pair={pair_weight}:entity_relation={entity_relation_weight}:"
                                f"low_overlap={low_overlap_weight}:role_support={role_support_weight}"
                            ),
                            "kind": "linear",
                            "feature_set_name": "linear_role",
                            "selected_features": tuple(weights.keys()),
                            "weights": weights,
                            "complexity": 0.6 + sum(abs(value) for value in weights.values()) * 0.01,
                        }
                    )

    for object_relation_weight in role_weight_values:
        for pair_weight in (0.0, 0.25, 0.5):
            for role_support_weight in (-0.5, -0.25, 0.0):
                weights = {
                    "anot_score": 1.0,
                    "conceptual_object_relation_unseen_feature": object_relation_weight,
                    "conceptual_pair_unseen_feature": pair_weight,
                    "conceptual_relation_role_support_feature": role_support_weight,
                }
                candidates.append(
                    {
                        "name": (
                            "linear_object_role:"
                            f"object_relation={object_relation_weight}:"
                            f"pair={pair_weight}:role_support={role_support_weight}"
                        ),
                        "kind": "linear",
                        "feature_set_name": "linear_object_role",
                        "selected_features": tuple(weights.keys()),
                        "weights": weights,
                        "complexity": 0.55 + sum(abs(value) for value in weights.values()) * 0.01,
                    }
                )

    for pair_weight in linear_weight_values:
        for pair_relation_weight in linear_weight_values:
            weights = {
                "anot_score": 1.0,
                "gate_pair": pair_weight,
                "gate_pair_relation": pair_relation_weight,
            }
            candidates.append(
                {
                    "name": f"linear_gated:pair={pair_weight}:pair_relation={pair_relation_weight}",
                    "kind": "linear",
                    "feature_set_name": "linear_gated",
                    "selected_features": tuple(weights.keys()),
                    "weights": weights,
                    "complexity": 0.5 + sum(abs(value) for value in weights.values()) * 0.01,
                }
            )

    for feature_set_name, selected_features in feature_sets.items():
        for c_value in (0.01, 0.03, 0.1, 0.3, 1.0):
            candidates.append(
                {
                    "name": f"logistic:{feature_set_name}:C={c_value}",
                    "kind": "model",
                    "feature_set_name": feature_set_name,
                    "selected_features": selected_features,
                    "model": make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=float(c_value),
                            class_weight="balanced",
                            max_iter=1000,
                            solver="liblinear",
                        ),
                    ),
                    "complexity": 1.0 + len(selected_features) * 0.01 + float(c_value) * 0.001,
                }
            )
        for depth in (1, 2, 3):
            for learning_rate in (0.02, 0.05, 0.1):
                candidates.append(
                    {
                        "name": f"gb:{feature_set_name}:depth={depth}:lr={learning_rate}",
                        "kind": "model",
                        "feature_set_name": feature_set_name,
                        "selected_features": selected_features,
                        "model": GradientBoostingClassifier(
                            max_depth=depth,
                            learning_rate=learning_rate,
                            n_estimators=80,
                            random_state=42,
                        ),
                        "complexity": 2.0 + depth + learning_rate + len(selected_features) * 0.01,
                    }
                )

    train_index, holdout_index = _temporal_holdout_indices(valid_rows)
    iterator = tqdm(
        candidates,
        desc="conceptual-fair-select",
        unit="candidate",
        mininterval=1.0,
        disable=not show_progress,
    )
    best = None
    best_without_hdtb = None
    for candidate_spec in iterator:
        selected_features = candidate_spec["selected_features"]
        if candidate_spec["kind"] == "linear":
            holdout_scores = _linear_conceptual_scores(valid_rows, candidate_spec["weights"])[holdout_index]
        else:
            x_valid = _calibration_matrix(valid_rows, selected_features)
            model = clone(candidate_spec["model"])
            model.fit(x_valid[train_index], y_valid[train_index])
            holdout_scores = model.predict_proba(x_valid[holdout_index])[:, 1]
        _, holdout_summary = choose_threshold(holdout_scores, y_valid[holdout_index])
        candidate = (
            _candidate_score_tuple(holdout_summary, candidate_spec["complexity"]),
            candidate_spec,
            holdout_summary,
        )
        if best is None or candidate[0] > best[0]:
            best = candidate

        uses_hdtb = "hdtb_conceptual_evidence" in selected_features
        if not uses_hdtb and (best_without_hdtb is None or candidate[0] > best_without_hdtb[0]):
            best_without_hdtb = candidate

    selected = best
    if (
        best_without_hdtb is not None
        and "hdtb_conceptual_evidence" in best[1]["selected_features"]
        and not hdtb_candidate_passes_guard(best[2], best_without_hdtb[2], hdtb_min_valid_gain)
    ):
        selected = best_without_hdtb
    _, selected_spec, holdout_summary = selected
    selected_features = selected_spec["selected_features"]
    progress_log(f"conceptual fair select: selected {selected_spec['name']}", show_progress)

    if selected_spec["kind"] == "linear":
        valid_scores = _linear_conceptual_scores(valid_rows, selected_spec["weights"])
        test_scores = _linear_conceptual_scores(test_rows, selected_spec["weights"])
    else:
        x_valid = _calibration_matrix(valid_rows, selected_features)
        x_test = _calibration_matrix(test_rows, selected_features)
        model = clone(selected_spec["model"])
        model.fit(x_valid, y_valid)
        valid_scores = model.predict_proba(x_valid)[:, 1]
        test_scores = model.predict_proba(x_test)[:, 1]

    threshold, valid_summary = choose_threshold(valid_scores, y_valid)
    test_summary = metric_summary(test_scores, y_test, threshold)
    weights_payload = {
        "calibrator": "conceptual_fair_select",
        "selected_candidate": selected_spec["name"],
        "feature_set": selected_spec["feature_set_name"],
        "feature_names": ["anot_score", *selected_features],
        "selection_metric": "temporal_holdout_valid_f05_then_precision_then_auc",
        "holdout_valid_summary": holdout_summary,
        "candidate_count": len(candidates),
        "hdtb_min_valid_gain": float(hdtb_min_valid_gain),
        "hdtb_selected": "hdtb_conceptual_evidence" in selected_spec["selected_features"],
    }
    if selected_spec["kind"] == "linear":
        weights_payload["linear_weights"] = {
            key: float(value) for key, value in selected_spec["weights"].items()
        }

    return {
        "threshold": float(threshold),
        "weights": weights_payload,
        "valid_summary": valid_summary,
        "test_summary": test_summary,
        "valid_scores": valid_scores,
        "test_scores": test_scores,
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
        pair_conflict_window=args.pair_conflict_window,
        state_conflict_window=args.state_conflict_window,
        time_decay_lambda=args.time_decay_lambda,
        max_conflict_evidence_per_rule=args.max_conflict_evidence_per_rule,
        max_atomic_conflict_evidence_per_rule=args.max_atomic_conflict_evidence_per_rule,
        enable_atomic_conflict=kind == "time",
        enable_contrastive_conflict=kind == "time" and args.ablation != "no_contrastive",
        enable_missing_support=kind == "missing" and not args.no_missing_support,
        enable_conceptual_error=kind == "conceptual" and not args.no_conceptual_error_rules,
        enable_missing_contrastive_support=kind == "missing" and not args.no_missing_contrastive_support,
    )


def make_row(detector, extractor, hdtb, edge, label, kind, params, args, split):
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
    if hdtb is not None:
        row.update(hdtb.extract(edge, kind))
    else:
        row.update(_zero_features())
    return row


def make_time_row(detector, extractor, hdtb, edge, label, params, args, split):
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
    row = {
        "kind": "time",
        "s": int(edge[0]),
        "r": int(edge[1]),
        "o": int(edge[2]),
        "t": int(edge[3]),
        "label": int(label),
        "anot_score": float(sigmoid(raw)),
    }
    row.update(features)
    if hdtb is not None:
        row.update(hdtb.extract(edge, "time"))
    else:
        row.update(_zero_features())
    return row, rules


def collect_rows(detector, dataset_dir, split, params, args, update_with_positives, hdtb_model=None):
    positives_by_time = group_by_time(read_facts(dataset_dir / f"{split}.txt"))
    split_c, split_t, split_m = load_split_anomalies(dataset_dir, split)
    conflict_extractor = ConflictEvidenceExtractor(
        detector,
        dataset=args.dataset,
        rules_path=args.conflict_rules_path,
        include_manual=not args.no_manual_conflict_rules,
    )
    atomic_conflict_extractor = None
    if args.atomic_conflict_rules_path:
        atomic_conflict_extractor = AtomicConflictEvidenceExtractor(
            detector,
            args.atomic_conflict_rules_path,
        )
    contrastive_conflict_extractor = None
    if args.contrastive_conflict_rules_path:
        contrastive_conflict_extractor = ContrastiveConflictEvidenceExtractor(
            detector,
            args.contrastive_conflict_rules_path,
        )
    missing_support_extractor = None
    if args.missing_support_rules_path and not args.no_missing_support:
        missing_support_extractor = MissingSupportEvidenceExtractor(
            detector,
            args.missing_support_rules_path,
        )
    conceptual_error_extractor = None
    if args.conceptual_error_rules_path and not args.no_conceptual_error_rules:
        conceptual_error_extractor = ConceptualErrorEvidenceExtractor(
            detector,
            args.conceptual_error_rules_path,
        )
    missing_contrastive_support_extractor = None
    if args.missing_contrastive_support_rules_path and not args.no_missing_contrastive_support:
        missing_contrastive_support_extractor = MissingContrastiveSupportEvidenceExtractor(
            detector,
            args.missing_contrastive_support_rules_path,
        )
    extractor = RuleGraphEvidenceExtractor(
        detector,
        conflict_extractor=conflict_extractor,
        atomic_conflict_extractor=atomic_conflict_extractor,
        contrastive_conflict_extractor=contrastive_conflict_extractor,
        missing_support_extractor=missing_support_extractor,
        conceptual_error_extractor=conceptual_error_extractor,
        missing_contrastive_support_extractor=missing_contrastive_support_extractor,
    )
    hdtb = HDTBEvidenceExtractor(hdtb_model) if hdtb_model is not None else None

    rows = {"conceptual": [], "time": [], "missing": []}
    iterator = sorted(split_c.keys())
    if args.limit_times:
        iterator = iterator[: args.limit_times]
    if args.num_workers > 1 and not update_with_positives and not args.limit_samples_per_kind:
        if "fork" not in mp.get_all_start_methods():
            raise RuntimeError("parallel static scoring requires a fork-capable POSIX runtime")
        progress_log(f"{split}: parallel frozen scoring with {args.num_workers} workers", args.show_progress)
        context = (detector, extractor, hdtb, positives_by_time, split_c, split_t, split_m, params, args, split)
        with mp.get_context("fork").Pool(
            processes=args.num_workers,
            initializer=_init_static_collect,
            initargs=(context,),
        ) as pool:
            parts = pool.imap(_collect_static_time, iterator)
            for partial in tqdm(
                parts,
                total=len(iterator),
                desc=f"{split}-parallel",
                unit="time",
                mininterval=1.0,
                disable=not args.show_progress,
            ):
                for kind in rows:
                    rows[kind].extend(partial[kind])
        return rows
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
            rows["conceptual"].append(make_row(detector, extractor, hdtb, edge, 0, "conceptual", params, args, split))
            time_row, rules = make_time_row(detector, extractor, hdtb, edge, 0, params, args, split)
            rows["time"].append(time_row)
            projected_rules.append((edge, rules))

        for fact in missing_positive:
            if reached_kind_limit(rows, "missing", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["missing"].append(make_row(detector, extractor, hdtb, edge, 1, "missing", params, args, split))

        for fact in split_c.get(t, []):
            if reached_kind_limit(rows, "conceptual", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["conceptual"].append(make_row(detector, extractor, hdtb, edge, 1, "conceptual", params, args, split))

        for fact in split_t.get(t, []):
            if reached_kind_limit(rows, "time", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            time_row, _ = make_time_row(detector, extractor, hdtb, edge, 1, params, args, split)
            rows["time"].append(time_row)

        for fact in split_m[0].get(t, []):
            if reached_kind_limit(rows, "missing", args):
                break
            edge = (int(fact[0]), int(fact[1]), int(fact[2]), int(t))
            rows["missing"].append(make_row(detector, extractor, hdtb, edge, 0, "missing", params, args, split))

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


def fixed_summary(rows, weights, threshold, feature_names, kind):
    pred = apply_fusion(rows, weights, feature_names, kind)
    return metric_summary(pred, labels(rows), threshold)


def flatten_rows(rows_by_kind, split, score_by_kind=None, threshold_by_kind=None):
    flat = []
    for kind, rows in rows_by_kind.items():
        scores = None if score_by_kind is None else score_by_kind.get(kind)
        threshold = None if threshold_by_kind is None else threshold_by_kind.get(kind)
        if scores is not None and len(scores) != len(rows):
            raise ValueError(f"prediction score count does not match {split}/{kind} rows")
        for index, row in enumerate(rows):
            item = dict(row)
            item["split"] = split
            if scores is not None:
                item["sample_id"] = "|".join(
                    (split, item["kind"], str(item["s"]), str(item["r"]), str(item["o"]), str(item["t"]))
                )
                item["final_score"] = float(scores[index])
                item["prediction_threshold"] = float(threshold)
                item["prediction_label"] = int(float(scores[index]) >= float(threshold))
            flat.append(item)
    return flat


def write_prediction_csv(path, rows_by_kind, split, score_by_kind, threshold_by_kind, show_progress=False):
    rows = flatten_rows(rows_by_kind, split, score_by_kind, threshold_by_kind)
    prediction_fields = (
        "sample_id",
        "split",
        "kind",
        "s",
        "r",
        "o",
        "t",
        "final_score",
        "prediction_threshold",
        "prediction_label",
    )
    prediction_rows = [{field: row[field] for field in prediction_fields} for row in rows]
    write_csv(path, prediction_rows, show_progress=show_progress)


def write_csv(path, rows, show_progress=False):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        iterator = tqdm(
            rows,
            desc=f"write-{path.name}",
            unit="row",
            mininterval=1.0,
            disable=not show_progress,
        )
        for row in iterator:
            writer.writerow(row)


def active_ca_features(args, kind):
    if kind == "conceptual":
        features = list(CONCEPTUAL_ERROR_FEATURES)
        if args.no_conceptual_error_rules or not getattr(args, "conceptual_error_rules_path", None):
            features = [
                feature
                for feature in features
                if not feature.startswith("conceptual_")
            ]
        if args.ablation == "no_conceptual_error":
            features = [feature for feature in features if not feature.startswith("conceptual_")]
        if not args.enable_hdtb_evidence:
            features = [feature for feature in features if not feature.startswith("hdtb_")]
        elif "hdtb_conceptual_evidence" in features:
            features.extend(HDTB_CONCEPTUAL_CALIBRATION_FEATURES)
        return tuple(features)

    if kind == "missing":
        features = list(MISSING_SUPPORT_FEATURES)
        if args.no_missing_support or not getattr(args, "missing_support_rules_path", None):
            features = [
                feature
                for feature in features
                if not feature.startswith("missing_support")
                and feature
                not in {
                    "missing_context_coverage",
                    "missing_entity_history_feature",
                    "missing_relation_prior_feature",
                    "missing_temporal_support_feature",
                }
            ]
        if args.no_missing_contrastive_support or not getattr(args, "missing_contrastive_support_rules_path", None):
            features = [feature for feature in features if not feature.startswith("missing_contrastive")]
        if args.ablation == "no_missing_contrastive_support":
            features = [feature for feature in features if not feature.startswith("missing_contrastive")]
        if not args.enable_hdtb_evidence:
            features = [feature for feature in features if not feature.startswith("hdtb_")]
        return tuple(features)

    features = list(CA_RGS_FEATURES)
    if not getattr(args, "atomic_conflict_rules_path", None):
        features.remove("atomic_rule_conflict_feature")
    if not getattr(args, "contrastive_conflict_rules_path", None):
        features.remove("contrastive_conflict_feature")
    if args.ablation == "no_rule_successor":
        features.remove("rule_successor_conflict_feature")
    elif args.ablation == "no_pair":
        features.remove("pair_relation_conflict_feature")
    elif args.ablation == "no_state":
        features.remove("subject_state_conflict_feature")
    elif args.ablation == "no_atomic":
        if "atomic_rule_conflict_feature" in features:
            features.remove("atomic_rule_conflict_feature")
    elif args.ablation == "no_contrastive":
        if "contrastive_conflict_feature" in features:
            features.remove("contrastive_conflict_feature")
    elif args.ablation == "manual_conflict_only":
        features = [
            "rule_successor_conflict_feature",
            "pair_relation_conflict_feature",
            "subject_state_conflict_feature",
        ]
    if not args.enable_hdtb_evidence:
        features = [feature for feature in features if not feature.startswith("hdtb_")]
    return tuple(features)


def main():
    parser = argparse.ArgumentParser(description="Evaluate CA-RGS conflict-aware rule graph scoring.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="ca_rgs_outputs")
    parser.add_argument("--num-workers", type=int, default=1, help="Parallel workers for frozen test scoring and exhaustive weight search.")
    parser.add_argument("--max-rule", type=int, default=10000)
    parser.add_argument("--max-evidence-rules", type=int, default=50)
    parser.add_argument("--max-common-entities", type=int, default=50)
    parser.add_argument("--pair-conflict-window", type=int, default=90)
    parser.add_argument("--state-conflict-window", type=int)
    parser.add_argument("--time-decay-lambda", type=float, default=0.01)
    parser.add_argument("--enable-hdtb-evidence", action="store_true", help="Enable a pre-built frozen HDTB artifact.")
    parser.add_argument("--hdtb-evidence-path", help="Path created by build_hdtb_evidence.py; it is never rebuilt during evaluation.")
    parser.add_argument(
        "--hdtb-min-valid-gain",
        type=float,
        default=0.002,
        help="Minimum chronological-valid F_beta gain required before an HDTB candidate may replace a non-HDTB CA-RGS candidate.",
    )
    parser.add_argument("--max-conflict-evidence-per-rule", type=int, default=25)
    parser.add_argument("--max-atomic-conflict-evidence-per-rule", type=int, default=25)
    parser.add_argument("--conflict-rules-path")
    parser.add_argument("--atomic-conflict-rules-path")
    parser.add_argument("--contrastive-conflict-rules-path")
    parser.add_argument("--cargo-rules-path", help="Metadata pointer to accepted CARGO rules; use evaluate_cargo_agentic.py to adapt them into CA-RGS rule files.")
    parser.add_argument("--cargo-feature-mode", choices=["aggregate", "per_source", "per_scope"], default="aggregate")
    parser.add_argument("--missing-support-rules-path")
    parser.add_argument("--no-missing-support", action="store_true")
    parser.add_argument("--conceptual-error-rules-path")
    parser.add_argument("--missing-contrastive-support-rules-path")
    parser.add_argument("--no-conceptual-error-rules", action="store_true")
    parser.add_argument("--no-missing-contrastive-support", action="store_true")
    parser.add_argument("--no-manual-conflict-rules", action="store_true")
    parser.add_argument("--alpha-grid", default="0.5,1.0,1.5")
    parser.add_argument("--feature-grid", default="0.0,0.25,0.5,1.0")
    parser.add_argument("--weight-search-mode", choices=["auto", "exhaustive", "coordinate"], default="auto")
    parser.add_argument("--max-exhaustive-weight-combos", type=int, default=250000)
    parser.add_argument("--coordinate-search-passes", type=int, default=3)
    parser.add_argument("--missing-min-valid-recall", type=float, default=0.0)
    parser.add_argument("--fusion-model", choices=["grid", "logistic"], default="grid")
    parser.add_argument("--conceptual-fusion-model", choices=["auto", "grid", "logistic", "boosted_type", "fair_select"], default="auto")
    parser.add_argument(
        "--missing-fusion-model",
        choices=["auto", "logistic", "temporal_oof"],
        default="auto",
        help="Missing-only calibration. temporal_oof selects a model and threshold with chronological valid folds.",
    )
    parser.add_argument("--missing-oof-folds", type=int, default=4)
    parser.add_argument(
        "--calibrator-c-grid",
        default="0.01,0.03,0.1,0.3,1.0",
        help="Regularization candidates for validation-only logistic/temporal-OOF calibration.",
    )
    parser.add_argument(
        "--ablation",
        choices=[
            "none",
            "no_rule_successor",
            "no_pair",
            "no_state",
            "no_atomic",
            "no_contrastive",
            "no_conceptual_error",
            "no_missing_contrastive_support",
            "no_mdl_filtering",
            "no_verifier",
            "manual_conflict_only",
        ],
        default="none",
    )
    parser.add_argument("--limit-times", type=int)
    parser.add_argument("--limit-samples-per-kind", type=int)
    parser.add_argument("--no-valid-update", action="store_true")
    parser.add_argument("--test-update", action="store_true")
    parser.add_argument("--write-rows", action="store_true")
    parser.add_argument("--write-predictions", action="store_true")
    parser.add_argument("--publication-ready", action="store_true")
    parser.add_argument("--run-name", help="Optional artifact suffix, for example direct or cargo.")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    parser.add_argument("--skip-rgs-search", action="store_true")
    parser.add_argument("--reuse-baseline-rgs-from")
    parser.add_argument("--baseline-rgs-registry-path")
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
    if args.num_workers < 1:
        parser.error("--num-workers must be at least 1")
    if args.enable_hdtb_evidence and not args.hdtb_evidence_path:
        parser.error("--enable-hdtb-evidence requires --hdtb-evidence-path")
    protocol_flags = {}
    protocol_flags.update(guard_test_evaluation(vars(args)))

    params = dict(DATASET_PARAMS[args.dataset])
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
    anomaly_manifest_path = dataset_dir / "anomaly_generation_manifest.json"
    if anomaly_manifest_path.exists():
        try:
            anomaly_manifest = json.loads(anomaly_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid anomaly generation manifest: {anomaly_manifest_path}") from error
        protocol_flags["anomaly_generation_manifest_present"] = True
        protocol_flags["anomaly_generation_manifest_path"] = str(anomaly_manifest_path)
        protocol_flags["anomaly_generation_manifest_sha256"] = sha256_file(anomaly_manifest_path)
        protocol_flags["anomaly_generation_time_candidate_mode"] = anomaly_manifest.get("protocol", {}).get(
            "time_candidate_mode"
        )
    else:
        protocol_flags["anomaly_generation_manifest_present"] = False
    progress_log(f"loading temporal model from {dataset_dir / 'temporal_model.pickle'}", args.show_progress)
    temporal_model = pickle.load(open(dataset_dir / "temporal_model.pickle", "rb"))
    detector = AnomalyDetector(temporal_model)
    hdtb_model = None
    hdtb_artifact_hash = None
    if args.enable_hdtb_evidence:
        hdtb_path = Path(args.hdtb_evidence_path)
        if not hdtb_path.is_absolute():
            hdtb_path = ROOT / hdtb_path
        progress_log(f"loading frozen HDTB evidence artifact from {hdtb_path}", args.show_progress)
        hdtb_model = HDTBEvidenceModel.load(hdtb_path)
        hdtb_artifact_hash = sha256_file(hdtb_path)

    progress_log("collecting valid rows", args.show_progress)
    valid_rows = collect_rows(detector, dataset_dir, "valid", params, args, update_with_positives=not args.no_valid_update, hdtb_model=hdtb_model)
    progress_log(
        "valid rows collected: "
        + ", ".join(f"{kind}={len(rows)}" for kind, rows in valid_rows.items()),
        args.show_progress,
    )
    progress_log("collecting test rows", args.show_progress)
    test_rows = collect_rows(detector, dataset_dir, "test", params, args, update_with_positives=args.test_update, hdtb_model=hdtb_model)
    progress_log(
        "test rows collected: "
        + ", ".join(f"{kind}={len(rows)}" for kind, rows in test_rows.items()),
        args.show_progress,
    )

    alpha_values = parse_float_grid(args.alpha_grid)
    feature_values = parse_float_grid(args.feature_grid)
    summary = {
        "dataset": args.dataset,
        "params": params,
        "ablation": args.ablation,
        "ca_rgs_features": {},
        "alpha_grid": alpha_values,
        "feature_grid": feature_values,
        "weight_search_mode": args.weight_search_mode,
        "max_exhaustive_weight_combos": args.max_exhaustive_weight_combos,
        "coordinate_search_passes": args.coordinate_search_passes,
        "missing_min_valid_recall": args.missing_min_valid_recall,
        "fusion_model": args.fusion_model,
        "conceptual_fusion_model": args.conceptual_fusion_model,
        "missing_fusion_model": args.missing_fusion_model,
        "missing_oof_folds": args.missing_oof_folds,
        "calibrator_c_grid": parse_float_grid(args.calibrator_c_grid),
        "limit_times": args.limit_times,
        "valid_update": not args.no_valid_update,
        "test_update": args.test_update,
        "skip_rgs_search": args.skip_rgs_search,
        "reuse_baseline_rgs_from": args.reuse_baseline_rgs_from,
        "publication_ready": args.publication_ready,
        "conflict_rules_path": args.conflict_rules_path,
        "atomic_conflict_rules_path": args.atomic_conflict_rules_path,
        "contrastive_conflict_rules_path": args.contrastive_conflict_rules_path,
        "cargo_rules_path": args.cargo_rules_path,
        "cargo_feature_mode": args.cargo_feature_mode,
        "missing_support_rules_path": args.missing_support_rules_path,
        "enable_missing_support": bool(args.missing_support_rules_path and not args.no_missing_support),
        "conceptual_error_rules_path": args.conceptual_error_rules_path,
        "missing_contrastive_support_rules_path": args.missing_contrastive_support_rules_path,
        "enable_conceptual_error": bool(args.conceptual_error_rules_path and not args.no_conceptual_error_rules),
        "enable_missing_contrastive_support": bool(args.missing_contrastive_support_rules_path and not args.no_missing_contrastive_support),
        "include_manual_conflict_rules": not args.no_manual_conflict_rules,
        "hdtb_evidence_path": args.hdtb_evidence_path,
        "hdtb_artifact_sha256": hdtb_artifact_hash,
        "hdtb_metadata": None if hdtb_model is None else hdtb_model.metadata,
        "hdtb_min_valid_gain": args.hdtb_min_valid_gain,
        "baseline": {},
        "rule_graph_scoring": {},
        "ca_rgs": {},
    }
    reused_summary = None
    ca_runtime_scores = {}
    if args.reuse_baseline_rgs_from:
        reused_path = Path(args.reuse_baseline_rgs_from)
        if not reused_path.is_absolute():
            reused_path = ROOT / reused_path
        if args.publication_ready:
            registry_path = Path(args.baseline_rgs_registry_path)
            if not registry_path.is_absolute():
                registry_path = ROOT / registry_path
            validated_registry = validate_reusable_baseline_registry(
                registry_path,
                dataset=args.dataset,
                params=params,
                current_source_snapshot=source_snapshot(ROOT),
                summary_path=reused_path,
            )
            protocol_flags["verified_baseline_rgs_reuse"] = True
            protocol_flags["baseline_rgs_registry_hash"] = validated_registry["registry_hash"]
        progress_log(f"loading reusable AnoT/RGS metrics from {reused_path}", args.show_progress)
        with reused_path.open() as f:
            reused_summary = json.load(f)

    for kind in ("conceptual", "time", "missing"):
        progress_log(f"{kind}: selecting active CA-RGS features", args.show_progress)
        ca_features = active_ca_features(args, kind)
        summary["ca_rgs_features"][kind] = ca_features
        if reused_summary is not None:
            progress_log(f"{kind}: reusing AnoT baseline metrics", args.show_progress)
            summary["baseline"][kind] = reused_summary["baseline"][kind]
        else:
            progress_log(f"{kind}: summarizing AnoT baseline on valid/test", args.show_progress)
            baseline_threshold, baseline_valid = summarize_rows(valid_rows[kind], baseline_scores)
            baseline_test = metric_summary(baseline_scores(test_rows[kind]), labels(test_rows[kind]), baseline_threshold)
            summary["baseline"][kind] = {"valid": baseline_valid, "test": baseline_test, "threshold": baseline_threshold}
        min_valid_recall = args.missing_min_valid_recall if kind == "missing" else 0.0
        if reused_summary is not None:
            progress_log(f"{kind}: reusing RGS metrics", args.show_progress)
            summary["rule_graph_scoring"][kind] = reused_summary["rule_graph_scoring"][kind]
        elif args.skip_rgs_search:
            progress_log(f"{kind}: skipping RGS weight search", args.show_progress)
            base_result = {"valid_summary": {}, "threshold": None, "weights": {}, "skipped": True}
            base_test = {}
        else:
            progress_log(f"{kind}: searching RGS weights ({len(BASE_RGS_FEATURES)} features)", args.show_progress)
            base_result = search_weights(
                valid_rows[kind],
                BASE_RGS_FEATURES,
                kind,
                alpha_values,
                feature_values,
                show_progress=args.show_progress,
                desc=f"{kind}-rgs-weight-search",
                mode=args.weight_search_mode,
                max_exhaustive_combos=args.max_exhaustive_weight_combos,
                coordinate_passes=args.coordinate_search_passes,
                min_recall=min_valid_recall,
                num_workers=args.num_workers,
            )
            progress_log(f"{kind}: applying RGS weights to test", args.show_progress)
            base_test = fixed_summary(test_rows[kind], base_result["weights"], base_result["threshold"], BASE_RGS_FEATURES, kind)
            summary["rule_graph_scoring"][kind] = {
                "valid": base_result["valid_summary"],
                "test": base_test,
                "threshold": base_result["threshold"],
                "weights": base_result["weights"],
            }
        conceptual_fusion_model = args.conceptual_fusion_model
        if conceptual_fusion_model == "auto":
            conceptual_fusion_model = (
                "fair_select"
                if args.enable_hdtb_evidence
                else ("boosted_type" if args.fusion_model == "logistic" else "grid")
            )
        missing_fusion_model = args.missing_fusion_model
        if missing_fusion_model == "auto":
            missing_fusion_model = (
                "temporal_oof"
                if args.enable_hdtb_evidence
                else ("logistic" if args.fusion_model == "logistic" else "grid")
            )

        if kind == "conceptual" and conceptual_fusion_model == "boosted_type":
            progress_log(f"{kind}: calibrating boosted type CA-RGS fusion", args.show_progress)
            ca_result = calibrate_conceptual_boosted_type(
                valid_rows[kind],
                test_rows[kind],
                ca_features,
                show_progress=args.show_progress,
                hdtb_min_valid_gain=args.hdtb_min_valid_gain,
            )
            ca_test = ca_result["test_summary"]
        elif kind == "conceptual" and conceptual_fusion_model == "fair_select":
            progress_log(f"{kind}: fair-selecting Conceptual CA-RGS fusion on valid only", args.show_progress)
            ca_result = calibrate_conceptual_fair_select(
                valid_rows[kind],
                test_rows[kind],
                ca_features,
                show_progress=args.show_progress,
            )
            ca_test = ca_result["test_summary"]
        elif kind == "missing" and missing_fusion_model == "temporal_oof":
            progress_log(
                f"{kind}: selecting temporal OOF CA-RGS calibration ({args.missing_oof_folds} chronological folds)",
                args.show_progress,
            )
            ca_result = calibrate_missing_temporal_oof(
                valid_rows[kind],
                test_rows[kind],
                ca_features,
                parse_float_grid(args.calibrator_c_grid),
                folds=args.missing_oof_folds,
                min_recall=min_valid_recall,
                show_progress=args.show_progress,
                hdtb_min_valid_gain=args.hdtb_min_valid_gain,
            )
            ca_test = ca_result["test_summary"]
        elif (
            (kind == "conceptual" and conceptual_fusion_model == "logistic")
            or (kind == "missing" and missing_fusion_model == "logistic")
        ):
            progress_log(f"{kind}: calibrating logistic CA-RGS fusion ({len(ca_features)} features)", args.show_progress)
            ca_result = calibrate_logistic(
                valid_rows[kind],
                test_rows[kind],
                ca_features,
                kind,
                parse_float_grid(args.calibrator_c_grid),
                min_recall=min_valid_recall,
            )
            ca_test = ca_result["test_summary"]
        else:
            progress_log(f"{kind}: searching CA-RGS weights ({len(ca_features)} features)", args.show_progress)
            search_features = ca_features
            if kind == "time" and args.enable_hdtb_evidence:
                # Keep the established Time grid intact.  HDTB residuals are
                # selected afterward from a compact valid-only candidate set.
                search_features = tuple(feature for feature in ca_features if not feature.startswith("hdtb_"))
            ca_result = search_weights(
                valid_rows[kind],
                search_features,
                kind,
                alpha_values,
                feature_values,
                show_progress=args.show_progress,
                desc=f"{kind}-ca-rgs-weight-search",
                mode=args.weight_search_mode,
                max_exhaustive_combos=args.max_exhaustive_weight_combos,
                coordinate_passes=args.coordinate_search_passes,
                min_recall=min_valid_recall,
                num_workers=args.num_workers,
            )
            if kind == "time" and args.enable_hdtb_evidence:
                progress_log(f"{kind}: selecting compact HDTB residual evidence", args.show_progress)
                ca_result = calibrate_time_hdtb_residual(
                    valid_rows[kind],
                    test_rows[kind],
                    ca_result,
                    search_features,
                    HDTB_TIME_RESIDUAL_FEATURES,
                    min_valid_gain=args.hdtb_min_valid_gain,
                    show_progress=args.show_progress,
                )
                ca_test = ca_result["test_summary"]
            else:
                progress_log(f"{kind}: applying CA-RGS weights to test", args.show_progress)
                ca_test = fixed_summary(test_rows[kind], ca_result["weights"], ca_result["threshold"], search_features, kind)
                ca_result["valid_scores"] = apply_fusion(valid_rows[kind], ca_result["weights"], search_features, kind)
                ca_result["test_scores"] = apply_fusion(test_rows[kind], ca_result["weights"], search_features, kind)
        if reused_summary is None and args.skip_rgs_search:
            summary["rule_graph_scoring"][kind] = {
                "valid": base_result["valid_summary"],
                "test": base_test,
                "threshold": base_result["threshold"],
                "weights": base_result["weights"],
                "skipped": True,
            }
        ca_runtime_scores[kind] = {
            "valid": np.asarray(ca_result.pop("valid_scores"), dtype=float),
            "test": np.asarray(ca_result.pop("test_scores"), dtype=float),
        }
        summary["ca_rgs"][kind] = {
            "valid": ca_result["valid_summary"],
            "test": ca_test,
            "threshold": ca_result["threshold"],
            "weights": ca_result["weights"],
        }

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "smoke" if args.limit_times else "full"
    if args.run_name:
        if not all(char.isalnum() or char in {"_", "-", "."} for char in args.run_name):
            raise ValueError("run-name may contain only letters, digits, underscores, hyphens, and dots")
        suffix = f"{suffix}_{args.run_name}"
    if args.ablation != "none":
        suffix = f"{suffix}_{args.ablation}"
    summary_path = output_dir / f"{args.dataset}_ca_rgs_{suffix}.json"
    progress_log(f"writing summary JSON to {summary_path}", args.show_progress)
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    if args.write_rows:
        progress_log("flattening and writing valid rows CSV", args.show_progress)
        write_csv(output_dir / f"{args.dataset}_valid_rows_{suffix}.csv", flatten_rows(valid_rows, "valid"), show_progress=args.show_progress)
        progress_log("flattening and writing test rows CSV", args.show_progress)
        write_csv(output_dir / f"{args.dataset}_test_rows_{suffix}.csv", flatten_rows(test_rows, "test"), show_progress=args.show_progress)

    if args.write_predictions:
        progress_log("writing model prediction CSV artifacts", args.show_progress)
        # Runtime score arrays are kept outside summary JSON so result files remain serializable.
        write_prediction_csv(
            output_dir / f"{args.dataset}_valid_predictions_{suffix}.csv",
            valid_rows,
            "valid",
            {kind: ca_runtime_scores[kind]["valid"] for kind in ca_runtime_scores},
            {kind: summary["ca_rgs"][kind]["threshold"] for kind in ca_runtime_scores},
            show_progress=args.show_progress,
        )
        write_prediction_csv(
            output_dir / f"{args.dataset}_test_predictions_{suffix}.csv",
            test_rows,
            "test",
            {kind: ca_runtime_scores[kind]["test"] for kind in ca_runtime_scores},
            {kind: summary["ca_rgs"][kind]["threshold"] for kind in ca_runtime_scores},
            show_progress=args.show_progress,
        )

    registry_path = output_dir / f"{args.dataset}_result_registry_{suffix}.json"
    progress_log(f"building and writing result registry to {registry_path}", args.show_progress)
    registry = build_result_registry(
        repo_root=ROOT,
        dataset=args.dataset,
        command=" ".join(sys.argv),
        config={**vars(args), "params": params, "ca_rgs_features": summary["ca_rgs_features"]},
        rule_paths={
            "conflict_rules": args.conflict_rules_path,
            "atomic_conflict_rules": args.atomic_conflict_rules_path,
            "contrastive_conflict_rules": args.contrastive_conflict_rules_path,
            "conceptual_error_rules": args.conceptual_error_rules_path,
            "missing_support_rules": args.missing_support_rules_path,
            "missing_contrastive_support_rules": args.missing_contrastive_support_rules_path,
            "cargo_rules": args.cargo_rules_path,
            "hdtb_evidence": args.hdtb_evidence_path,
        },
        metrics=summary,
        protocol_flags=protocol_flags,
        output_artifacts={"summary_path": str(summary_path)},
    )
    write_result_registry(registry_path, registry)

    print(json.dumps(summary, indent=2, sort_keys=True))
    print("summary_path:", summary_path)
    print("result_registry_path:", registry_path)
    print("\nFinal paper-style test metrics:")
    print(format_paper_metric_table(summary))


if __name__ == "__main__":
    main()
