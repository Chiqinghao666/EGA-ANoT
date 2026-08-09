import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_anot import DATASET_PARAMS, evaluate_dataset


GRID_BY_DATASET = {
    'ICEWS14': {
        'span': [500, 1000, 2000],
        'span_t': [100, 150, 200, 300, 500],
        'span_m': [100, 150, 200, 300, 500],
        'step': [1, 2, 3],
        'and_or': ['or'],
        'aux_score': [True],
        'aux_score_m': [False, True],
        'distribution_aware': [True, False],
    },
    'ICEWS14s': {
        'span': [500, 1000, 2000],
        'span_t': [100, 150, 200, 300, 500],
        'span_m': [100, 150, 200, 300, 500],
        'step': [1, 2, 3],
        'and_or': ['or'],
        'aux_score': [True],
        'aux_score_m': [False, True],
        'distribution_aware': [True, False],
    },
    'YAGO': {
        'span': [20, 50, 100, 200],
        'span_t': [20, 50, 100, 200],
        'span_m': [20, 50, 100, 200],
        'step': [1, 2],
        'and_or': ['or'],
        'aux_score': [False, True],
        'aux_score_m': [False, True],
        'distribution_aware': [False],
    },
}


def candidate_params(dataset, quick):
    base = dict(DATASET_PARAMS[dataset])
    grid = GRID_BY_DATASET.get(dataset, {})
    if quick:
        grid = {
            'span': [base['span']],
            'span_t': sorted(set([base['span_t'], max(1, base['span_t'] // 2), base['span_t'] * 2])),
            'span_m': sorted(set([base['span_m'], max(1, base['span_m'] // 2), base['span_m'] * 2])),
            'step': sorted(set([base['step'], max(1, base['step'] - 1), base['step'] + 1])),
            'and_or': [base['and_or']],
            'aux_score': [base['aux_score']],
            'aux_score_m': sorted(set([base['aux_score_m'], not base['aux_score_m']])),
            'distribution_aware': sorted(set([base['distribution_aware'], not base['distribution_aware']])),
        }

    keys = list(grid.keys())
    for values in itertools.product(*(grid[key] for key in keys)):
        params = dict(base)
        params.update(dict(zip(keys, values)))
        yield params


def is_known_slow_combo(params):
    """Missing scoring can become extremely slow with this recursive setting."""
    return (
        params.get('aux_score_m') is True
        and params.get('distribution_aware') is True
        and params.get('step', 1) >= 2
    )


def score_tuple(results):
    return (
        results['conceptual']['f05'],
        results['time']['f05'],
        results['missing']['f05'],
        results['conceptual']['auc'],
        results['time']['auc'],
        results['missing']['auc'],
    )


def main():
    parser = argparse.ArgumentParser(description='Grid-search ANoT eval parameters on valid split and evaluate best params on test.')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--max-rule', type=int, default=10000)
    parser.add_argument('--quick', action='store_true', help='Use a smaller grid around dataset defaults.')
    parser.add_argument('--top-k', type=int, default=10, help='Print top-k validation configurations.')
    parser.add_argument('--output-json', default=None)
    parser.add_argument('--checkpoint-jsonl', default=None, help='Write one validation record per completed candidate.')
    parser.add_argument('--include-slow-combos', action='store_true', help='Also run known slow missing-score combinations.')
    args = parser.parse_args()

    if args.dataset not in DATASET_PARAMS:
        raise ValueError(f'No default params for dataset {args.dataset}.')

    records = []
    best = None
    candidates = list(candidate_params(args.dataset, args.quick))
    if not args.include_slow_combos:
        candidates = [params for params in candidates if not is_known_slow_combo(params)]
    print('dataset:', args.dataset, flush=True)
    print('quick:', args.quick, flush=True)
    print('include_slow_combos:', args.include_slow_combos, flush=True)
    print('num_candidates:', len(candidates), flush=True)

    checkpoint_file = None
    if args.checkpoint_jsonl:
        checkpoint_file = open(args.checkpoint_jsonl, 'w')

    for idx, params in enumerate(candidates, start=1):
        print('candidate:', idx, json.dumps(params, sort_keys=True), flush=True)
        valid_results = evaluate_dataset(
            args.dataset,
            data_root=args.data_root,
            split='valid',
            params=params,
            max_rule=args.max_rule,
            show_progress=False,
        )
        record = {
            'params': params,
            'valid': valid_results,
            'score': score_tuple(valid_results),
        }
        records.append(record)
        if checkpoint_file:
            checkpoint_file.write(json.dumps(record, sort_keys=True) + '\n')
            checkpoint_file.flush()
        if best is None or record['score'] > best['score']:
            best = record
            print('new_best:', json.dumps({'score': best['score'], 'params': best['params']}, sort_keys=True), flush=True)

    records.sort(key=lambda item: item['score'], reverse=True)
    print('top_valid_configs:', flush=True)
    for idx, record in enumerate(records[:args.top_k], start=1):
        print(idx, json.dumps({'score': record['score'], 'params': record['params'], 'valid': record['valid']}, sort_keys=True), flush=True)

    print('best_params:', json.dumps(best['params'], sort_keys=True), flush=True)
    print('test_with_best_params:', flush=True)
    test_results = evaluate_dataset(
        args.dataset,
        data_root=args.data_root,
        split='test',
        params=best['params'],
        max_rule=args.max_rule,
        show_progress=True,
    )
    print('best_test:', json.dumps(test_results, sort_keys=True), flush=True)

    if args.output_json:
        output = {
            'dataset': args.dataset,
            'quick': args.quick,
            'best': best,
            'test': test_results,
            'records': records,
        }
        with open(args.output_json, 'w') as f:
            json.dump(output, f, indent=2)
        print('wrote:', args.output_json, flush=True)
    if checkpoint_file:
        checkpoint_file.close()


if __name__ == '__main__':
    main()
