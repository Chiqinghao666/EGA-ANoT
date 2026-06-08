import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Copy data/<dataset>/types.txt and e2types.txt to the filenames used by Graph.'
    )
    parser.add_argument('--dataset', required=True, help='Dataset directory name, e.g. YAGO or ICEWS14s.')
    parser.add_argument('--data-root', default='data', help='Root directory containing dataset folders.')
    args = parser.parse_args()

    dataset_dir = Path(args.data_root) / args.dataset
    mappings = [
        (dataset_dir / 'types.txt', dataset_dir / 'types_bad.txt'),
        (dataset_dir / 'e2types.txt', dataset_dir / 'e2types_bad.txt'),
    ]
    for src, dst in mappings:
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, dst)
        print(f'{src} -> {dst}')


if __name__ == '__main__':
    main()
