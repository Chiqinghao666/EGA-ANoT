import argparse
from collections import defaultdict
from pathlib import Path


def load_relation_count(dataset_dir: Path) -> int:
    relation_ids = []
    with (dataset_dir / 'relation2id.txt').open() as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                relation_ids.append(int(parts[1]))
    return max(relation_ids) + 1 if relation_ids else 0


def main():
    parser = argparse.ArgumentParser(description='Generate ANoT types.txt and e2types.txt from train.txt.')
    parser.add_argument('--dataset', required=True, help='Dataset directory name, e.g. YAGO or ICEWS14s.')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--max-types-per-entity', type=int, default=1)
    args = parser.parse_args()

    dataset_dir = Path(args.data_root) / args.dataset
    train_path = dataset_dir / 'train.txt'
    if not train_path.exists():
        raise FileNotFoundError(train_path)

    relation_count = load_relation_count(dataset_dir)
    entity_to_relation_combo = defaultdict(set)

    with train_path.open() as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 4:
                continue
            s, r, o = map(int, parts[:3])
            entity_to_relation_combo[s].add(r)
            entity_to_relation_combo[o].add(r + relation_count)

    combos = sorted({tuple(sorted(v)) for v in entity_to_relation_combo.values()})
    combo_to_id = {combo: idx for idx, combo in enumerate(combos)}

    with (dataset_dir / 'types.txt').open('w', encoding='utf-8') as f:
        for combo, idx in combo_to_id.items():
            f.write(f'{combo}\t{idx}\n')

    with (dataset_dir / 'e2types.txt').open('w', encoding='utf-8') as f:
        for entity in sorted(entity_to_relation_combo):
            combo = tuple(sorted(entity_to_relation_combo[entity]))
            labels = [combo_to_id[combo]][:args.max_types_per_entity]
            f.write(f'{entity}\t{labels}\n')

    print('dataset:', args.dataset)
    print('entities:', len(entity_to_relation_combo))
    print('types:', len(combo_to_id))
    print('wrote:', dataset_dir / 'types.txt')
    print('wrote:', dataset_dir / 'e2types.txt')


if __name__ == '__main__':
    main()
