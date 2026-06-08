import argparse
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


DATASET_PARAMS = {
    'ICEWS14': dict(hop=2, span=1000, span_t=200, span_m=150, step=2, aux_score=True, aux_score_m=False, distribution_aware=True, and_or='or', update_sample_size=10, update_span=200),
    'ICEWS14s': dict(hop=2, span=1000, span_t=200, span_m=150, step=2, aux_score=True, aux_score_m=False, distribution_aware=True, and_or='or', update_sample_size=10, update_span=200),
    'ICEWS05': dict(hop=2, span=2000, span_t=2000, span_m=2000, step=2, aux_score=True, aux_score_m=False, distribution_aware=False, and_or='and', update_sample_size=10, update_span=3000),
    'ICEWS05-15': dict(hop=2, span=2000, span_t=2000, span_m=2000, step=2, aux_score=True, aux_score_m=False, distribution_aware=False, and_or='and', update_sample_size=10, update_span=3000),
    'YAGO': dict(hop=10, span=50, span_t=50, span_m=50, step=1, aux_score=False, aux_score_m=False, distribution_aware=False, and_or='or', update_sample_size=20, update_span=20),
    'YAGO11k': dict(hop=10, span=50, span_t=50, span_m=50, step=1, aux_score=False, aux_score_m=False, distribution_aware=False, and_or='or', update_sample_size=20, update_span=20),
    'GDELT': dict(hop=2, span=12000, span_t=12000, span_m=12000, step=2, aux_score=False, aux_score_m=False, distribution_aware=False, and_or='and', update_sample_size=5, update_span=12000),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def f1(p, r):
    return 0 if p + r == 0 else 2 * p * r / (p + r)


def f05(p, r):
    return 0 if p + r == 0 else 1.25 * p * r / (0.25 * p + r)


def summarize(pred, y, name):
    precision, recall, threshold = precision_recall_curve(y, pred)
    f1s = [f1(precision[i], recall[i]) for i in range(len(precision))]
    f05s = [f05(precision[i], recall[i]) for i in range(len(precision))]
    optimal_index = int(np.argmax(f05s))
    fpr, tpr, _ = metrics.roc_curve(y, pred, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    cutoff = threshold[optimal_index] if optimal_index < len(threshold) else threshold[-1]
    result = {
        'samples': int(len(y)),
        'anomalies': int(np.sum(y)),
        'precision': float(precision[optimal_index]),
        'recall': float(recall[optimal_index]),
        'f1': float(f1s[optimal_index]),
        'f05': float(f05s[optimal_index]),
        'auc': float(auc),
        'threshold': float(cutoff),
        'accuracy': float(accuracy_score(y, pred > cutoff)),
    }
    print(name, result)
    return result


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


def parse_bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {'true', '1', 'yes', 'y'}:
        return True
    if value in {'false', '0', 'no', 'n'}:
        return False
    raise argparse.ArgumentTypeError(f'Expected boolean value, got {value}')


def load_split_anomalies(dataset_dir, split):
    split_index = 0 if split == 'valid' else 1
    conceptual = pickle.load(open(dataset_dir / 'conceptual_errors.pickle', 'rb'))[split_index]
    time_errors = pickle.load(open(dataset_dir / 'time_errors.pickle', 'rb'))[split_index]
    missing = pickle.load(open(dataset_dir / 'missing_errors.pickle', 'rb'))[split_index]
    return conceptual, time_errors, missing


def evaluate_dataset(dataset, data_root='data', split='test', params=None, max_rule=10000, update=False, show_progress=True):
    params = dict(params or DATASET_PARAMS[dataset])
    dataset_dir = ROOT / data_root / dataset
    temporal_model = pickle.load(open(dataset_dir / 'temporal_model.pickle', 'rb'))
    detector = AnomalyDetector(temporal_model)

    positives_by_time = group_by_time(read_facts(dataset_dir / f'{split}.txt'))
    split_c, split_t, split_m = load_split_anomalies(dataset_dir, split)

    pred_c, label_c = [], []
    pred_t, label_t = [], []
    pred_m, label_m = [], []

    iterator = sorted(split_c.keys())
    if show_progress:
        iterator = tqdm(iterator)

    for t in iterator:
        positives = positives_by_time.get(t, [])
        if not positives:
            continue
        missing_positive = split_m[1].get(t, [])
        projected_rules = []

        for m in positives:
            raw = detector.score_edge((int(m[0]), int(m[1]), int(m[2]), int(t)), hop=params['hop'], max_span=params['span'], and_or=params['and_or'])
            pred_c.append(sigmoid(raw)); label_c.append(0)
            raw_t, rules = detector.score_edge_temporal((int(m[0]), int(m[1]), int(m[2]), int(t)), hop=params['hop'], max_span=params['span_t'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
            pred_t.append(sigmoid(raw_t)); label_t.append(0)
            projected_rules.append((m, rules))

        for m in missing_positive:
            raw = detector.score_edge_missing((int(m[0]), int(m[1]), int(m[2]), int(t)), hop_c=params['hop'], max_span_c=params['span'], max_span_t=params['span_m'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score_m'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
            pred_m.append(sigmoid(-raw)); label_m.append(1)

        for m in split_c.get(t, []):
            raw = detector.score_edge((int(m[0]), int(m[1]), int(m[2]), int(t)), hop=params['hop'], max_span=params['span'], and_or=params['and_or'])
            pred_c.append(sigmoid(raw)); label_c.append(1)

        for m in split_t.get(t, []):
            raw_t, _ = detector.score_edge_temporal((int(m[0]), int(m[1]), int(m[2]), int(t)), hop=params['hop'], max_span=params['span_t'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
            pred_t.append(sigmoid(raw_t)); label_t.append(1)

        for m in split_m[0].get(t, []):
            raw = detector.score_edge_missing((int(m[0]), int(m[1]), int(m[2]), int(t)), hop_c=params['hop'], max_span_c=params['span'], max_span_t=params['span_m'], and_or=params['and_or'], max_step=params['step'], aux_score=params['aux_score_m'], dsa=params['distribution_aware'], max_rule=max_rule, file_type=split)
            pred_m.append(sigmoid(-raw)); label_m.append(0)

        if update:
            for m, rules in projected_rules:
                detector.update(m, rules, params['update_sample_size'], params['update_span'])

    return {
        'conceptual': summarize(np.array(pred_c), np.array(label_c), 'conceptual'),
        'time': summarize(np.array(pred_t), np.array(label_t), 'time'),
        'missing': summarize(np.array(pred_m), np.array(label_m), 'missing'),
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate ANoT with generated anomaly pickle files.')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--max-rule', type=int, default=10000)
    parser.add_argument('--update', action='store_true', help='Update model while scanning test facts.')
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

    params = DATASET_PARAMS.get(args.dataset)
    if params is None:
        raise ValueError(f'No default params for dataset {args.dataset}. Add them to DATASET_PARAMS.')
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

    evaluate_dataset(
        args.dataset,
        data_root=args.data_root,
        split=args.split,
        params=params,
        max_rule=args.max_rule,
        update=args.update,
    )


if __name__ == '__main__':
    main()
