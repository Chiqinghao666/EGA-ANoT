import argparse
import multiprocessing as mp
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
from scripts.evaluate_anot import DATASET_PARAMS, parse_bool, sigmoid


_STATIC_SCORE_CONTEXT = None


def _init_static_score(context):
    global _STATIC_SCORE_CONTEXT
    _STATIC_SCORE_CONTEXT = context


def _collect_static_time(time):
    detector, positives_by_time, split_c, split_t, split_m, params, max_rule, split = _STATIC_SCORE_CONTEXT
    result = {"conceptual": ([], []), "time": ([], []), "missing": ([], [])}
    for edge in positives_by_time.get(time, []):
        edge = tuple(map(int, edge))
        result["conceptual"][0].append(sigmoid(detector.score_edge(edge, hop=params['hop'], max_span=params['span'], and_or=params['and_or']))); result["conceptual"][1].append(0)
        raw, _ = detector.score_edge_temporal(edge, hop=params['hop'], max_span=params['span_t'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
        result["time"][0].append(sigmoid(raw)); result["time"][1].append(0)
    for edge in split_m[1].get(time, []):
        raw = detector.score_edge_missing(tuple(map(int, edge)), hop_c=params['hop'], max_span_c=params['span'], max_span_t=params['span_m'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score_m'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
        result["missing"][0].append(sigmoid(-raw)); result["missing"][1].append(1)
    for edge in split_c.get(time, []):
        result["conceptual"][0].append(sigmoid(detector.score_edge(tuple(map(int, edge)), hop=params['hop'], max_span=params['span'], and_or=params['and_or']))); result["conceptual"][1].append(1)
    for edge in split_t.get(time, []):
        raw, _ = detector.score_edge_temporal(tuple(map(int, edge)), hop=params['hop'], max_span=params['span_t'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
        result["time"][0].append(sigmoid(raw)); result["time"][1].append(1)
    for edge in split_m[0].get(time, []):
        raw = detector.score_edge_missing(tuple(map(int, edge)), hop_c=params['hop'], max_span_c=params['span'], max_span_t=params['span_m'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score_m'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
        result["missing"][0].append(sigmoid(-raw)); result["missing"][1].append(0)
    return result


def f1(p, r):
    return 0 if p + r == 0 else 2 * p * r / (p + r)


def f05(p, r):
    return 0 if p + r == 0 else 1.25 * p * r / (0.25 * p + r)


def read_facts(path):
    facts = []
    with path.open() as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 4:
                continue
            facts.append(tuple(map(int, parts[:4])))
    return facts


def group_by_time(facts):
    grouped = {}
    for s, r, o, t in facts:
        grouped.setdefault(t, []).append((s, r, o, t))
    return grouped


def load_split_anomalies(dataset_dir, split):
    split_index = 0 if split == 'valid' else 1
    conceptual = pickle.load(open(dataset_dir / 'conceptual_errors.pickle', 'rb'))[split_index]
    time_errors = pickle.load(open(dataset_dir / 'time_errors.pickle', 'rb'))[split_index]
    missing = pickle.load(open(dataset_dir / 'missing_errors.pickle', 'rb'))[split_index]
    return conceptual, time_errors, missing


def choose_threshold(pred, y):
    precision, recall, threshold = precision_recall_curve(y, pred)
    f05s = [f05(precision[i], recall[i]) for i in range(len(precision))]
    optimal_index = int(np.argmax(f05s))
    cutoff = threshold[optimal_index] if optimal_index < len(threshold) else threshold[-1]
    return float(cutoff), {
        'precision': float(precision[optimal_index]),
        'recall': float(recall[optimal_index]),
        'f1': float(f1(precision[optimal_index], recall[optimal_index])),
        'f05': float(f05s[optimal_index]),
        'threshold': float(cutoff),
    }


def summarize_fixed(pred, y, threshold, name):
    pred_label = pred >= threshold
    tp = int(np.sum((pred_label == 1) & (y == 1)))
    fp = int(np.sum((pred_label == 1) & (y == 0)))
    fn = int(np.sum((pred_label == 0) & (y == 1)))
    precision = 0.0 if tp + fp == 0 else tp / float(tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / float(tp + fn)
    fpr, tpr, _ = metrics.roc_curve(y, pred, pos_label=1)
    result = {
        'samples': int(len(y)),
        'anomalies': int(np.sum(y)),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1(precision, recall)),
        'f05': float(f05(precision, recall)),
        'auc': float(metrics.auc(fpr, tpr)),
        'threshold': float(threshold),
        'accuracy': float(accuracy_score(y, pred_label)),
    }
    print(name, result)
    return result


def collect_scores(detector, dataset_dir, split, params, max_rule, update_with_positives, show_progress, num_workers=1):
    positives_by_time = group_by_time(read_facts(dataset_dir / f'{split}.txt'))
    split_c, split_t, split_m = load_split_anomalies(dataset_dir, split)

    pred_c, label_c = [], []
    pred_t, label_t = [], []
    pred_m, label_m = [], []

    iterator = sorted(split_c.keys())
    if num_workers > 1 and not update_with_positives:
        if 'fork' not in mp.get_all_start_methods():
            raise RuntimeError('parallel frozen scoring requires a fork-capable POSIX runtime')
        context = (detector, positives_by_time, split_c, split_t, split_m, params, max_rule, split)
        with mp.get_context('fork').Pool(processes=num_workers, initializer=_init_static_score, initargs=(context,)) as pool:
            parts = pool.imap(_collect_static_time, iterator)
            for partial in tqdm(parts, total=len(iterator), desc=f'{split}-parallel', unit='time', disable=not show_progress):
                for name, (scores, labels) in partial.items():
                    {'conceptual': (pred_c, label_c), 'time': (pred_t, label_t), 'missing': (pred_m, label_m)}[name][0].extend(scores)
                    {'conceptual': (pred_c, label_c), 'time': (pred_t, label_t), 'missing': (pred_m, label_m)}[name][1].extend(labels)
        return {'conceptual': (np.array(pred_c), np.array(label_c)), 'time': (np.array(pred_t), np.array(label_t)), 'missing': (np.array(pred_m), np.array(label_m))}
    if show_progress:
        iterator = tqdm(iterator)

    for t in iterator:
        positives = positives_by_time.get(t, [])
        if not positives:
            continue
        missing_positive = split_m[1].get(t, [])
        projected_rules = []

        for m in positives:
            edge = (int(m[0]), int(m[1]), int(m[2]), int(t))
            raw = detector.score_edge(edge, hop=params['hop'], max_span=params['span'], and_or=params['and_or'])
            pred_c.append(sigmoid(raw))
            label_c.append(0)

            raw_t, rules = detector.score_edge_temporal(
                edge,
                hop=params['hop'],
                max_span=params['span_t'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score'],
                dsa=params['distribution_aware'],
                max_rule=max_rule,
                file_type=split,
            )
            pred_t.append(sigmoid(raw_t))
            label_t.append(0)
            projected_rules.append((edge, rules))

        for m in missing_positive:
            raw = detector.score_edge_missing(
                (int(m[0]), int(m[1]), int(m[2]), int(t)),
                hop_c=params['hop'],
                max_span_c=params['span'],
                max_span_t=params['span_m'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score_m'],
                dsa=params['distribution_aware'],
                max_rule=max_rule,
                file_type=split,
            )
            pred_m.append(sigmoid(-raw))
            label_m.append(1)

        for m in split_c.get(t, []):
            raw = detector.score_edge(
                (int(m[0]), int(m[1]), int(m[2]), int(t)),
                hop=params['hop'],
                max_span=params['span'],
                and_or=params['and_or'],
            )
            pred_c.append(sigmoid(raw))
            label_c.append(1)

        for m in split_t.get(t, []):
            raw_t, _ = detector.score_edge_temporal(
                (int(m[0]), int(m[1]), int(m[2]), int(t)),
                hop=params['hop'],
                max_span=params['span_t'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score'],
                dsa=params['distribution_aware'],
                max_rule=max_rule,
                file_type=split,
            )
            pred_t.append(sigmoid(raw_t))
            label_t.append(1)

        for m in split_m[0].get(t, []):
            raw = detector.score_edge_missing(
                (int(m[0]), int(m[1]), int(m[2]), int(t)),
                hop_c=params['hop'],
                max_span_c=params['span'],
                max_span_t=params['span_m'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score_m'],
                dsa=params['distribution_aware'],
                max_rule=max_rule,
                file_type=split,
            )
            pred_m.append(sigmoid(-raw))
            label_m.append(0)

        if update_with_positives:
            for edge, rules in projected_rules:
                detector.update(edge, rules, params['update_sample_size'], params['update_span'])

    return {
        'conceptual': (np.array(pred_c), np.array(label_c)),
        'time': (np.array(pred_t), np.array(label_t)),
        'missing': (np.array(pred_m), np.array(label_m)),
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate ANoT with validation-tuned thresholds and validation rule updates.')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--max-rule', type=int, default=10000)
    parser.add_argument('--num-workers', type=int, default=1)
    parser.add_argument('--no-valid-update', action='store_true', help='Do not update rules with validation positive facts.')
    parser.add_argument('--test-update', action='store_true', help='Also update rules while scanning test positive facts.')
    parser.add_argument('--hop', type=int)
    parser.add_argument('--span', type=int)
    parser.add_argument('--span-t', type=int)
    parser.add_argument('--span-m', type=int)
    parser.add_argument('--step', type=int)
    parser.add_argument('--and-or', choices=['and', 'or'])
    parser.add_argument('--aux-score', type=parse_bool)
    parser.add_argument('--aux-score-m', type=parse_bool)
    parser.add_argument('--distribution-aware', type=parse_bool)
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error('--num-workers must be at least 1')
    if args.num_workers > 1 and (not args.no_valid_update or args.test_update):
        parser.error('--num-workers requires --no-valid-update and no --test-update')

    params = DATASET_PARAMS.get(args.dataset)
    if params is None:
        raise ValueError(f'No default params for dataset {args.dataset}.')
    params = dict(params)
    overrides = {
        'hop': args.hop,
        'span': args.span,
        'span_t': args.span_t,
        'span_m': args.span_m,
        'step': args.step,
        'and_or': args.and_or,
        'aux_score': args.aux_score,
        'aux_score_m': args.aux_score_m,
        'distribution_aware': args.distribution_aware,
    }
    for key, value in overrides.items():
        if value is not None:
            params[key] = value

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / 'temporal_model.pickle', 'rb'))
    detector = AnomalyDetector(temporal_model)

    print('dataset:', args.dataset)
    print('params:', params)
    print('valid_update:', not args.no_valid_update)
    print('test_update:', args.test_update)

    print('valid_scoring_begin')
    valid_scores = collect_scores(
        detector,
        dataset_dir,
        'valid',
        params,
        args.max_rule,
        update_with_positives=not args.no_valid_update,
        show_progress=True,
        num_workers=args.num_workers,
    )
    thresholds = {}
    valid_summary = {}
    for name, (pred, y) in valid_scores.items():
        thresholds[name], valid_summary[name] = choose_threshold(pred, y)
        print('valid_threshold', name, valid_summary[name])
    print('valid_scoring_end')

    print('test_scoring_begin')
    test_scores = collect_scores(
        detector,
        dataset_dir,
        'test',
        params,
        args.max_rule,
        update_with_positives=args.test_update,
        show_progress=True,
        num_workers=args.num_workers,
    )
    test_summary = {}
    for name, (pred, y) in test_scores.items():
        test_summary[name] = summarize_fixed(pred, y, thresholds[name], name)
    print('test_scoring_end')

    print('thresholds:', thresholds)


if __name__ == '__main__':
    main()
