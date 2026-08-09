import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


FEATURES = (
    "anot_score",
    "support_feature",
    "missing_precursor_feature",
    "temporal_gap_feature",
    "rule_coverage_feature",
    "missing_support_feature",
    "missing_support_rule_count",
    "missing_support_weight_sum",
    "missing_support_max_weight",
    "missing_context_coverage",
    "missing_entity_history_feature",
    "missing_relation_prior_feature",
    "missing_temporal_support_feature",
)


def load_rows(path):
    rows = []
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            if row.get("kind") == "missing":
                rows.append(row)
    return rows


def summarize_feature(rows, feature):
    y = np.array([int(row["label"]) for row in rows], dtype=int)
    x = np.array([float(row.get(feature, 0.0) or 0.0) for row in rows], dtype=float)
    pos = x[y == 1]
    neg = x[y == 0]
    if len(set(y.tolist())) == 2:
        auc = float(roc_auc_score(y, x))
        ap = float(average_precision_score(y, x))
    else:
        auc = float("nan")
        ap = float("nan")
    return {
        "feature": feature,
        "auc": auc,
        "average_precision": ap,
        "positive_hit_rate": float(np.mean(pos > 0.0)) if len(pos) else 0.0,
        "negative_hit_rate": float(np.mean(neg > 0.0)) if len(neg) else 0.0,
        "positive_mean": float(np.mean(pos)) if len(pos) else 0.0,
        "negative_mean": float(np.mean(neg)) if len(neg) else 0.0,
        "positive_median": float(np.median(pos)) if len(pos) else 0.0,
        "negative_median": float(np.median(neg)) if len(neg) else 0.0,
    }


def top_rows(rows, score_feature, label, reverse=True, limit=20):
    selected = [row for row in rows if int(row["label"]) == label]
    selected.sort(key=lambda row: float(row.get(score_feature, 0.0) or 0.0), reverse=reverse)
    return [
        {
            "s": int(row["s"]),
            "r": int(row["r"]),
            "o": int(row["o"]),
            "t": int(row["t"]),
            "anot_score": float(row.get("anot_score", 0.0) or 0.0),
            "missing_support_feature": float(row.get("missing_support_feature", 0.0) or 0.0),
            "missing_support_rule_count": float(row.get("missing_support_rule_count", 0.0) or 0.0),
            "support_feature": float(row.get("support_feature", 0.0) or 0.0),
            "missing_precursor_feature": float(row.get("missing_precursor_feature", 0.0) or 0.0),
        }
        for row in selected[:limit]
    ]


def main():
    parser = argparse.ArgumentParser(description="Analyze Missing Support Graph feature signal from CA-RGS row CSV.")
    parser.add_argument("--rows-path", required=True)
    parser.add_argument("--output-path")
    parser.add_argument("--top-limit", type=int, default=20)
    args = parser.parse_args()

    rows = load_rows(args.rows_path)
    if not rows:
        raise ValueError("No missing rows found in rows CSV")
    y = [int(row["label"]) for row in rows]
    summary = {
        "rows_path": str(args.rows_path),
        "missing_rows": len(rows),
        "positive_total": int(sum(y)),
        "negative_total": int(len(y) - sum(y)),
        "features": [
            summarize_feature(rows, feature)
            for feature in FEATURES
            if feature in rows[0]
        ],
        "top_supported_positives": top_rows(rows, "missing_support_feature", 1, True, args.top_limit),
        "top_supported_negatives": top_rows(rows, "missing_support_feature", 0, True, args.top_limit),
        "least_supported_positives": top_rows(rows, "missing_support_feature", 1, False, args.top_limit),
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.output_path:
        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text)


if __name__ == "__main__":
    main()
