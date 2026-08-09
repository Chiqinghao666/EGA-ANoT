import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomaly_detector import AnomalyDetector
from scripts.evaluate_anot import DATASET_PARAMS, group_by_time, read_facts, sigmoid


def summarize(name, values):
    if not values:
        print(name, 'n=0')
        return
    arr = np.array(values, dtype=float)
    print(
        name,
        'n=', len(arr),
        'min=', float(arr.min()),
        'p25=', float(np.quantile(arr, 0.25)),
        'median=', float(np.median(arr)),
        'p75=', float(np.quantile(arr, 0.75)),
        'max=', float(arr.max()),
    )


def main():
    parser = argparse.ArgumentParser(description='Sample ANoT scores for normal and anomalous facts.')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--limit-per-time', type=int, default=200)
    parser.add_argument('--max-rule', type=int, default=10000)
    args = parser.parse_args()

    params = DATASET_PARAMS.get(args.dataset)
    if params is None:
        raise ValueError(f'No default params for dataset {args.dataset}.')

    dataset_dir = ROOT / args.data_root / args.dataset
    temporal_model = pickle.load(open(dataset_dir / 'temporal_model.pickle', 'rb'))
    detector = AnomalyDetector(temporal_model)

    test_pos = group_by_time(read_facts(dataset_dir / 'test.txt'))
    _, test_c = pickle.load(open(dataset_dir / 'conceptual_errors.pickle', 'rb'))
    _, test_t = pickle.load(open(dataset_dir / 'time_errors.pickle', 'rb'))
    _, test_m = pickle.load(open(dataset_dir / 'missing_errors.pickle', 'rb'))

    conceptual_normal = []
    conceptual_anomaly = []
    time_normal = []
    time_anomaly = []
    missing_positive = []
    missing_negative = []

    for t in sorted(test_c.keys()):
        positives = test_pos.get(t, [])
        for s, r, o, _ in positives[:args.limit_per_time]:
            conceptual_normal.append(
                sigmoid(detector.score_edge((s, r, o, t), hop=params['hop'], max_span=params['span'], and_or=params['and_or']))
            )
            raw_t, _ = detector.score_edge_temporal(
                (s, r, o, t),
                hop=params['hop'],
                max_span=params['span_t'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score'],
                dsa=params['distribution_aware'],
                max_rule=args.max_rule,
                file_type='test',
            )
            time_normal.append(sigmoid(raw_t))

        for s, r, o in test_c.get(t, [])[:args.limit_per_time]:
            conceptual_anomaly.append(
                sigmoid(detector.score_edge((s, r, o, t), hop=params['hop'], max_span=params['span'], and_or=params['and_or']))
            )

        for s, r, o in test_t.get(t, [])[:args.limit_per_time]:
            raw_t, _ = detector.score_edge_temporal(
                (s, r, o, t),
                hop=params['hop'],
                max_span=params['span_t'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score'],
                dsa=params['distribution_aware'],
                max_rule=args.max_rule,
                file_type='test',
            )
            time_anomaly.append(sigmoid(raw_t))

        for s, r, o in test_m[1].get(t, [])[:args.limit_per_time]:
            raw = detector.score_edge_missing(
                (s, r, o, t),
                hop_c=params['hop'],
                max_span_c=params['span'],
                max_span_t=params['span_m'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score_m'],
                dsa=params['distribution_aware'],
                max_rule=args.max_rule,
            )
            missing_positive.append(sigmoid(-raw))

        for s, r, o in test_m[0].get(t, [])[:args.limit_per_time]:
            raw = detector.score_edge_missing(
                (s, r, o, t),
                hop_c=params['hop'],
                max_span_c=params['span'],
                max_span_t=params['span_m'],
                and_or=params['and_or'],
                max_step=params['step'],
                aux_score=params['aux_score_m'],
                dsa=params['distribution_aware'],
                max_rule=args.max_rule,
            )
            missing_negative.append(sigmoid(-raw))

    print('dataset:', args.dataset)
    print('limit_per_time:', args.limit_per_time)
    summarize('conceptual_normal_label0', conceptual_normal)
    summarize('conceptual_anomaly_label1', conceptual_anomaly)
    summarize('time_normal_label0', time_normal)
    summarize('time_anomaly_label1', time_anomaly)
    summarize('missing_positive_label1', missing_positive)
    summarize('missing_negative_label0', missing_negative)


if __name__ == '__main__':
    main()
