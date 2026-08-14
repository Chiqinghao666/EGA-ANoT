import argparse
import hashlib
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm


TIME_SPAN_BY_DATASET = {
    'ICEWS14': 200,
    'ICEWS14s': 200,
    'ICEWS05': 3000,
    'ICEWS05-15': 3000,
    'YAGO': 50,
    'YAGO11k': 50,
    'GDELT': 2000,
    'WIKI': 200,
}


def resolve_time_candidate_mode(dataset, requested_mode):
    """Return the ANoT-compatible default unless the CLI explicitly overrides it."""
    del dataset
    return requested_mode if requested_mode is not None else 'early'


def build_arg_parser():
    parser = argparse.ArgumentParser(description='Generate ANoT anomaly evaluation pickle files.')
    parser.add_argument('--dataset', required=True, help='Dataset directory name, e.g. YAGO or ICEWS14s.')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--conceptual-ratio', type=float, default=0.6)
    parser.add_argument('--time-ratio', type=float, default=0.3)
    parser.add_argument('--missing-ratio', type=float, default=0.6)
    parser.add_argument('--time-span', type=int, default=None)
    parser.add_argument(
        '--time-candidate-mode',
        choices=['early', 'before_span', 'all_before'],
        default=None,
        help='Time-error source timestamps. Defaults to the original ANoT early pool for every dataset.',
    )
    parser.add_argument('--debug-time-candidates', action='store_true', help='Print per-timestamp time-error candidate statistics.')
    return parser


def parse_args(argv=None):
    args = build_arg_parser().parse_args(argv)
    args.time_candidate_mode = resolve_time_candidate_mode(args.dataset, args.time_candidate_mode)
    return args


def read_split(path):
    by_time = defaultdict(set)
    triples = set()
    with path.open() as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 4:
                continue
            s, r, o, t = map(int, parts[:4])
            triples.add((s, r, o))
            by_time[t].add((s, r, o))
    return dict(by_time), triples


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def count_items(mapping):
    return sum(len(items) for items in mapping.values())


def build_generation_manifest(dataset_dir, args, time_span, data, valid_c, valid_t, valid_m, test_c, test_t, test_m):
    input_names = ('train.txt', 'valid.txt', 'test.txt')
    output_names = (
        'test_and_valid_triples.pickle',
        'conceptual_errors.pickle',
        'conceptual_errors_new.pickle',
        'time_errors.pickle',
        'missing_errors.pickle',
    )
    return {
        'schema_version': 1,
        'dataset': args.dataset,
        'protocol': {
            'seed': args.seed,
            'conceptual_ratio': args.conceptual_ratio,
            'time_ratio': args.time_ratio,
            'missing_ratio': args.missing_ratio,
            'time_span': time_span,
            'time_candidate_mode': args.time_candidate_mode,
        },
        'inputs': {name: {'sha256': sha256_file(dataset_dir / name)} for name in input_names},
        'outputs': {name: {'sha256': sha256_file(dataset_dir / name)} for name in output_names},
        'counts': {
            'valid': {
                'positive_facts': count_items(data['valid_by_time']),
                'conceptual_errors': count_items(valid_c),
                'time_errors': count_items(valid_t),
                'missing_positive_errors': count_items(valid_m[1]),
                'missing_negative_errors': count_items(valid_m[0]),
            },
            'test': {
                'positive_facts': count_items(data['test_by_time']),
                'conceptual_errors': count_items(test_c),
                'time_errors': count_items(test_t),
                'missing_positive_errors': count_items(test_m[1]),
                'missing_negative_errors': count_items(test_m[0]),
            },
        },
    }


def load_dataset(dataset_dir):
    train_by_time, train_set = read_split(dataset_dir / 'train.txt')
    valid_by_time, valid_set = read_split(dataset_dir / 'valid.txt')
    test_by_time, test_set = read_split(dataset_dir / 'test.txt')

    e2e = defaultdict(set)
    e2r = defaultdict(set)
    ee2r = defaultdict(set)
    seen_e = set()
    seen_r = set()
    for triples in train_by_time.values():
        for s, r, o in triples:
            seen_e.update([s, o])
            seen_r.add(r)
            e2e[s].add(o)
            e2e[o].add(s)
            e2r[s].add(r)
            ee2r[(s, o)].add(r)

    return {
        'train_by_time': train_by_time,
        'valid_by_time': valid_by_time,
        'test_by_time': test_by_time,
        'valid_set': valid_set,
        'test_set': test_set,
        'e2e': e2e,
        'e2r': e2r,
        'ee2r': ee2r,
        'seen_e': seen_e,
        'seen_r': seen_r,
        'time_array': np.array(sorted(train_by_time.keys())),
    }


def generate_conceptual_errors(pos_samples, data, mode, ratio):
    target = int(len(pos_samples) * ratio)
    neg_samples = []
    for sub, rel, obj in pos_samples:
        if sub not in data['seen_e'] or obj not in data['seen_e'] or rel not in data['seen_r']:
            continue
        if mode == 'easy':
            candidate_e = list(data['seen_e'] - data['e2e'][sub])
            candidate_r = list(data['seen_r'] - data['ee2r'].get((sub, obj), set()))
        else:
            candidate_e = list(data['e2e'][obj] - data['e2e'][sub])
            candidate_r = list(data['e2r'][sub] - data['ee2r'].get((sub, obj), set()))
        neg_samples.extend((sub, rel, e) for e in candidate_e)
        neg_samples.extend((sub, r, obj) for r in candidate_r)
    return random.sample(neg_samples, min(target, len(neg_samples)))


def generate_time_errors(pos_samples, data, ratio, target_time, uncover_set, time_span, candidate_mode='early'):
    target = int(len(pos_samples) * ratio)
    time_array = data['time_array']
    if candidate_mode == 'early':
        candidate_times = time_array[:10]
    elif candidate_mode == 'before_span':
        candidate_times = time_array[np.where(time_array <= (target_time - time_span))]
    elif candidate_mode == 'all_before':
        candidate_times = time_array[np.where(time_array < target_time)]
    else:
        raise ValueError(f'Unsupported time candidate mode: {candidate_mode}')
    candidate_facts = set()
    for time in candidate_times:
        candidate_facts |= data['train_by_time'].get(int(time), set())

    delete_times = time_array[np.where(time_array >= (target_time - time_span))]
    delete_facts = set()
    for time in delete_times:
        delete_facts |= data['train_by_time'].get(int(time), set())

    candidates = list(candidate_facts - delete_facts - uncover_set)
    if not candidates:
        return []
    indices = np.random.choice(len(candidates), size=min(target, len(candidates)), replace=False)
    return [candidates[i] for i in indices]


def inspect_time_error_candidates(pos_samples, data, ratio, target_time, uncover_set, time_span, candidate_mode='early'):
    target = int(len(pos_samples) * ratio)
    time_array = data['time_array']
    if candidate_mode == 'early':
        candidate_times = time_array[:10]
    elif candidate_mode == 'before_span':
        candidate_times = time_array[np.where(time_array <= (target_time - time_span))]
    elif candidate_mode == 'all_before':
        candidate_times = time_array[np.where(time_array < target_time)]
    else:
        raise ValueError(f'Unsupported time candidate mode: {candidate_mode}')

    candidate_facts = set()
    for time in candidate_times:
        candidate_facts |= data['train_by_time'].get(int(time), set())

    delete_times = time_array[np.where(time_array >= (target_time - time_span))]
    delete_facts = set()
    for time in delete_times:
        delete_facts |= data['train_by_time'].get(int(time), set())

    available = candidate_facts - delete_facts - uncover_set
    return {
        'time': int(target_time),
        'positives': len(pos_samples),
        'target': target,
        'candidate_times': len(candidate_times),
        'candidate_facts': len(candidate_facts),
        'delete_times': len(delete_times),
        'delete_facts': len(delete_facts),
        'available': len(available),
        'generated': min(target, len(available)),
    }


def generate_missing_errors(pos_samples, ratio):
    pos = list(pos_samples)
    target = int(len(pos) * ratio)
    if target <= 0:
        return []
    indices = random.sample(range(len(pos)), min(target, len(pos)))
    return [pos[i] for i in indices]


def generate_for_split(by_time, data, conceptual_ratio, time_ratio, missing_ratio, time_span, skip_small=True, time_candidate_mode='early'):
    conceptual = {}
    time_errors = {}
    missing_error_pairs = [{}, {}]
    total_errors = 0
    total_pos = 0
    uncover_set = data['valid_set'] | data['test_set']
    for t, positives in tqdm(by_time.items()):
        if skip_small and len(positives) <= 5:
            continue
        total_pos += len(positives)
        conceptual[t] = generate_conceptual_errors(positives, data, 'easy', conceptual_ratio)
        time_errors[t] = generate_time_errors(positives, data, time_ratio, t, uncover_set, time_span, time_candidate_mode)
        mixed_errors = (
            generate_time_errors(positives, data, missing_ratio, t, uncover_set, time_span, time_candidate_mode)
            + generate_conceptual_errors(positives, data, 'easy', missing_ratio)
        )
        missing = generate_missing_errors(positives, missing_ratio)
        missing_error_pairs[0][t] = mixed_errors
        missing_error_pairs[1][t] = missing
        total_errors += len(conceptual[t]) + len(time_errors[t]) + len(mixed_errors) + len(missing)
    return conceptual, time_errors, missing_error_pairs, total_errors, total_pos


def count_by_time(mapping):
    return sum(len(v) for v in mapping.values()), len(mapping)


def print_split_summary(name, conceptual, time_errors, missing_error_pairs, total_pos):
    conceptual_total, conceptual_times = count_by_time(conceptual)
    time_total, time_times = count_by_time(time_errors)
    missing_neg_total, missing_neg_times = count_by_time(missing_error_pairs[0])
    missing_pos_total, missing_pos_times = count_by_time(missing_error_pairs[1])
    print(f'{name}_positive_triples:', total_pos)
    print(f'{name}_conceptual_errors:', conceptual_total, 'timestamps:', conceptual_times)
    print(f'{name}_time_errors:', time_total, 'timestamps:', time_times)
    print(f'{name}_missing_negative_errors:', missing_neg_total, 'timestamps:', missing_neg_times)
    print(f'{name}_missing_positive_errors:', missing_pos_total, 'timestamps:', missing_pos_times)


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset_dir = Path(args.data_root) / args.dataset
    if not dataset_dir.exists():
        raise FileNotFoundError(dataset_dir)
    time_span = args.time_span or TIME_SPAN_BY_DATASET.get(args.dataset, 200)
    data = load_dataset(dataset_dir)

    with (dataset_dir / 'test_and_valid_triples.pickle').open('wb') as handle:
        pickle.dump([data['valid_by_time'], data['test_by_time']], handle)

    valid_c, valid_t, valid_m, _, _ = generate_for_split(
        data['valid_by_time'], data, args.conceptual_ratio, args.time_ratio, args.missing_ratio, time_span,
        skip_small=False, time_candidate_mode=args.time_candidate_mode
    )
    test_c, test_t, test_m, total_errors, total_pos = generate_for_split(
        data['test_by_time'], data, args.conceptual_ratio, args.time_ratio, args.missing_ratio, time_span,
        time_candidate_mode=args.time_candidate_mode
    )

    with (dataset_dir / 'conceptual_errors.pickle').open('wb') as handle:
        pickle.dump([valid_c, test_c], handle)
    with (dataset_dir / 'conceptual_errors_new.pickle').open('wb') as handle:
        pickle.dump([valid_c, test_c], handle)
    with (dataset_dir / 'time_errors.pickle').open('wb') as handle:
        pickle.dump([valid_t, test_t], handle)
    with (dataset_dir / 'missing_errors.pickle').open('wb') as handle:
        pickle.dump([[valid_m[0], valid_m[1]], [test_m[0], test_m[1]]], handle)

    manifest_path = dataset_dir / 'anomaly_generation_manifest.json'
    manifest = build_generation_manifest(
        dataset_dir, args, time_span, data, valid_c, valid_t, valid_m, test_c, test_t, test_m
    )
    with manifest_path.open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    print('dataset:', args.dataset)
    print('seed:', args.seed)
    print('time_span:', time_span)
    print('time_candidate_mode:', args.time_candidate_mode)
    print('conceptual_ratio:', args.conceptual_ratio)
    print('time_ratio:', args.time_ratio)
    print('missing_ratio:', args.missing_ratio)
    print('manifest_path:', manifest_path)
    print('manifest_sha256:', sha256_file(manifest_path))
    print_split_summary('valid', valid_c, valid_t, valid_m, sum(len(v) for v in data['valid_by_time'].values()))
    print_split_summary('test', test_c, test_t, test_m, total_pos)
    print('test_positive_triples:', total_pos)
    print('generated_test_items:', total_errors)
    if args.debug_time_candidates:
        uncover_set = data['valid_set'] | data['test_set']
        print('time_candidate_debug_begin')
        for t in sorted(data['test_by_time'].keys()):
            stats = inspect_time_error_candidates(
                data['test_by_time'][t], data, args.time_ratio, t, uncover_set, time_span, args.time_candidate_mode
            )
            print(stats)
        print('time_candidate_debug_end')


if __name__ == '__main__':
    main()
