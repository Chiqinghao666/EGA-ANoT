import argparse
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_relation_names(dataset_dir):
    path = dataset_dir / "relation2id.txt"
    id_to_name = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            name, rel_id = parts[0], int(parts[1])
            id_to_name[rel_id] = name
    return id_to_name


def ca_score(row, weights, features):
    score = float(weights["alpha"]) * float(row["anot_score"])
    for feature in features:
        value = float(row.get(feature, 0.0))
        sign = -1.0 if feature == "support_feature" else 1.0
        score += sign * float(weights.get(feature, 0.0)) * value
    return score


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pair_prior_relations(graph, sub, obj, time, window):
    items = []
    for rel, prior_time, direction in graph.e_pair_to_rtd.get((sub, obj), []):
        prior_time = int(prior_time)
        if prior_time >= time:
            continue
        delta = time - prior_time
        if delta <= window:
            items.append((int(rel), prior_time, delta, direction))
    return items


def subject_prior_relations(graph, sub, time, window, max_relations):
    items = []
    for rel in list(graph.e2r.get(sub, set()))[:max_relations]:
        entity_map = graph.er_2_e_t.get((sub, rel), {})
        for other, times in entity_map.items():
            for prior_time in times:
                prior_time = int(prior_time)
                if prior_time >= time:
                    continue
                delta = time - prior_time
                if delta <= window:
                    items.append((int(rel), int(other), prior_time, delta))
    return items


def add_pair_counts(counter, examples, graph, row, window, max_examples):
    sub, target_rel, obj, time = int(row["s"]), int(row["r"]), int(row["o"]), int(row["t"])
    seen = set()
    for prior_rel, prior_time, delta, direction in pair_prior_relations(graph, sub, obj, time, window):
        key = ("pair", prior_rel, target_rel)
        evidence_id = (key, prior_time, direction)
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        counter[key] += 1
        if len(examples[key]) < max_examples:
            examples[key].append(
                {
                    "s": sub,
                    "o": obj,
                    "t": time,
                    "target_relation": target_rel,
                    "prior_relation": prior_rel,
                    "prior_time": prior_time,
                    "delta": delta,
                    "direction": direction,
                    "score": row["ca_rgs_score"],
                }
            )


def add_subject_counts(counter, examples, graph, row, window, max_examples, max_subject_relations):
    sub, target_rel, obj, time = int(row["s"]), int(row["r"]), int(row["o"]), int(row["t"])
    seen = set()
    for prior_rel, other, prior_time, delta in subject_prior_relations(graph, sub, time, window, max_subject_relations):
        key = ("subject", prior_rel, target_rel)
        evidence_id = (key, other, prior_time)
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        counter[key] += 1
        if len(examples[key]) < max_examples:
            examples[key].append(
                {
                    "s": sub,
                    "o": obj,
                    "other": other,
                    "t": time,
                    "target_relation": target_rel,
                    "prior_relation": prior_rel,
                    "prior_time": prior_time,
                    "delta": delta,
                    "direction": "entity",
                    "score": row["ca_rgs_score"],
                }
            )


def serialize_examples(items, id_to_name):
    parts = []
    for item in items:
        prior_name = id_to_name.get(item["prior_relation"], str(item["prior_relation"]))
        target_name = id_to_name.get(item["target_relation"], str(item["target_relation"]))
        parts.append(
            "s={s};o={o};t={t};prior={prior_name};target={target_name};prior_t={prior_time};delta={delta};score={score}".format(
                prior_name=prior_name,
                target_name=target_name,
                **item,
            )
        )
    return " || ".join(parts)


def build_candidate_rows(missed_counter, normal_counter, examples, id_to_name, missed_total, normal_total, min_missed_count):
    rows = []
    keys = set(missed_counter) | set(normal_counter)
    for scope, prior_rel, target_rel in sorted(keys):
        missed_count = missed_counter[(scope, prior_rel, target_rel)]
        normal_count = normal_counter[(scope, prior_rel, target_rel)]
        if missed_count < min_missed_count:
            continue
        missed_rate = missed_count / float(max(missed_total, 1))
        normal_rate = normal_count / float(max(normal_total, 1))
        enrichment = missed_rate / normal_rate if normal_rate > 0 else float("inf")
        rows.append(
            {
                "scope": scope,
                "prior_relation": prior_rel,
                "prior_relation_name": id_to_name.get(prior_rel, str(prior_rel)),
                "target_relation": target_rel,
                "target_relation_name": id_to_name.get(target_rel, str(target_rel)),
                "missed_count": missed_count,
                "normal_count": normal_count,
                "missed_rate": f"{missed_rate:.6f}",
                "normal_rate": f"{normal_rate:.6f}",
                "enrichment": "inf" if enrichment == float("inf") else f"{enrichment:.6f}",
                "examples": serialize_examples(examples[(scope, prior_rel, target_rel)], id_to_name),
            }
        )
    return sorted(rows, key=lambda r: (float("inf") if r["enrichment"] == "inf" else float(r["enrichment"]), int(r["missed_count"])), reverse=True)


def main():
    parser = argparse.ArgumentParser(description="Mine conflict-rule candidates from CA-RGS false negatives.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--kind", default="time")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="ca_rgs_outputs")
    parser.add_argument("--summary-path")
    parser.add_argument("--rows-path")
    parser.add_argument("--window", type=int, default=180)
    parser.add_argument("--min-missed-count", type=int, default=3)
    parser.add_argument("--max-examples", type=int, default=5)
    parser.add_argument("--max-subject-relations", type=int, default=500)
    args = parser.parse_args()

    dataset_dir = ROOT / args.data_root / args.dataset
    output_dir = ROOT / args.output_dir
    summary_path = Path(args.summary_path) if args.summary_path else output_dir / f"{args.dataset}_ca_rgs_full.json"
    rows_path = Path(args.rows_path) if args.rows_path else output_dir / f"{args.dataset}_test_rows_full.csv"

    summary = json.loads(summary_path.read_text())
    features = summary["ca_rgs_features"]
    weights = summary["ca_rgs"][args.kind]["weights"]
    threshold = float(summary["ca_rgs"][args.kind]["threshold"])
    id_to_name = read_relation_names(dataset_dir)
    graph = pickle.load(open(dataset_dir / "graph.pickle", "rb"))

    rows = [row for row in read_rows(rows_path) if row["kind"] == args.kind]
    for row in rows:
        row["ca_rgs_score"] = f"{ca_score(row, weights, features):.12f}"
        row["ca_rgs_pred"] = int(float(row["ca_rgs_score"]) >= threshold)

    missed = [row for row in rows if int(row["label"]) == 1 and int(row["ca_rgs_pred"]) == 0]
    normal_reference = [row for row in rows if int(row["label"]) == 0]

    missed_pair_counter = Counter()
    normal_pair_counter = Counter()
    missed_subject_counter = Counter()
    normal_subject_counter = Counter()
    examples = defaultdict(list)

    for row in missed:
        add_pair_counts(missed_pair_counter, examples, graph, row, args.window, args.max_examples)
        add_subject_counts(missed_subject_counter, examples, graph, row, args.window, args.max_examples, args.max_subject_relations)

    empty_examples = defaultdict(list)
    for row in normal_reference:
        add_pair_counts(normal_pair_counter, empty_examples, graph, row, args.window, 0)
        add_subject_counts(normal_subject_counter, empty_examples, graph, row, args.window, 0, args.max_subject_relations)

    missed_out = output_dir / f"{args.dataset}_missed_{args.kind}_anomalies.csv"
    candidate_out = output_dir / f"{args.dataset}_candidate_conflict_pairs.csv"

    missed_fields = list(rows[0].keys()) if rows else []
    write_csv(missed_out, missed, missed_fields)

    merged_missed = missed_pair_counter + missed_subject_counter
    merged_normal = normal_pair_counter + normal_subject_counter
    candidate_rows = build_candidate_rows(
        merged_missed,
        merged_normal,
        examples,
        id_to_name,
        len(missed),
        len(normal_reference),
        args.min_missed_count,
    )
    write_csv(
        candidate_out,
        candidate_rows,
        [
            "scope",
            "prior_relation",
            "prior_relation_name",
            "target_relation",
            "target_relation_name",
            "missed_count",
            "normal_count",
            "missed_rate",
            "normal_rate",
            "enrichment",
            "examples",
        ],
    )

    print("rows:", len(rows))
    print("missed_anomalies:", len(missed))
    print("normal_reference:", len(normal_reference))
    print("missed_output:", missed_out)
    print("candidate_output:", candidate_out)
    print("top_candidates:")
    for row in candidate_rows[:20]:
        print(
            "{scope}: {prior_relation_name} -> {target_relation_name}, missed={missed_count}, normal={normal_count}, enrichment={enrichment}".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
