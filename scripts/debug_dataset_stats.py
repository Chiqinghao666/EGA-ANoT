import argparse
import pickle
from pathlib import Path


PAPER_EXPECTED = {
    'YAGO': {
        'paper_train_facts': 161540,
        'paper_test_anomaly_each': 6004,
    },
    'YAGO11k': {
        'paper_train_facts': 161540,
        'paper_test_anomaly_each': 6004,
    },
    'ICEWS14': {
        'paper_total_facts': 90730,
        'paper_test_anomaly_each': 2198,
    },
    'ICEWS14s': {
        'paper_total_facts': 90730,
        'paper_test_anomaly_each': 2198,
    },
}


def read_rows(path):
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                rows.append(tuple(map(int, parts[:4])))
    return rows


def line_count(path):
    if not path.exists():
        return 'missing'
    with path.open() as f:
        return sum(1 for _ in f)


def count_pickle_map(mapping):
    keys = sorted(mapping.keys())
    return {
        'items': sum(len(v) for v in mapping.values()),
        'timestamps': len(keys),
        'first_times': keys[:3],
        'last_times': keys[-3:],
    }


def load_pickle(path):
    if not path.exists():
        return None
    with path.open('rb') as f:
        return pickle.load(f)


def print_dataset_stats(data_root, dataset):
    ds = data_root / dataset
    print(f'=== {dataset} ===')
    print('dataset_dir:', ds)
    print('paper_expected:', PAPER_EXPECTED.get(dataset, 'unknown'))

    entities = set()
    relations = set()
    times = set()
    total = 0
    for split in ['train', 'valid', 'test']:
        rows = read_rows(ds / f'{split}.txt')
        total += len(rows)
        for s, r, o, t in rows:
            entities.update([s, o])
            relations.add(r)
            times.add(t)
        split_times = sorted({row[3] for row in rows})
        print(
            f'{split}:',
            'facts=', len(rows),
            'timestamps=', len(split_times),
            'first_times=', split_times[:3],
            'last_times=', split_times[-3:],
        )

    print('all_facts:', total)
    print('unique_entities_in_splits:', len(entities))
    print('unique_relations_in_splits:', len(relations))
    print('unique_timestamps_in_splits:', len(times))
    for name in ['entity2id.txt', 'relation2id.txt', 'types.txt', 'types_bad.txt', 'e2types.txt', 'e2types_bad.txt']:
        print(f'{name}:', line_count(ds / name))

    conceptual = load_pickle(ds / 'conceptual_errors.pickle')
    time_errors = load_pickle(ds / 'time_errors.pickle')
    missing = load_pickle(ds / 'missing_errors.pickle')
    if conceptual is None or time_errors is None or missing is None:
        print('anomaly_pickles: missing')
        return

    valid_c, test_c = conceptual
    valid_t, test_t = time_errors
    (valid_m_neg, valid_m_pos), (test_m_neg, test_m_pos) = missing
    print('valid_conceptual:', count_pickle_map(valid_c))
    print('test_conceptual:', count_pickle_map(test_c))
    print('valid_time:', count_pickle_map(valid_t))
    print('test_time:', count_pickle_map(test_t))
    print('valid_missing_negative:', count_pickle_map(valid_m_neg))
    print('test_missing_negative:', count_pickle_map(test_m_neg))
    print('valid_missing_positive:', count_pickle_map(valid_m_pos))
    print('test_missing_positive:', count_pickle_map(test_m_pos))


def main():
    parser = argparse.ArgumentParser(description='Print reproducibility stats for ANoT datasets and anomaly pickles.')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--dataset', action='append', help='Dataset name. Can be repeated. Defaults to YAGO and ICEWS14s.')
    args = parser.parse_args()

    datasets = args.dataset or ['YAGO', 'ICEWS14s']
    data_root = Path(args.data_root)
    for dataset in datasets:
        print_dataset_stats(data_root, dataset)


if __name__ == '__main__':
    main()
