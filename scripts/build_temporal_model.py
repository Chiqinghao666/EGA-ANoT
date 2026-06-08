import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph import Graph
from searcher import Searcher


def main():
    parser = argparse.ArgumentParser(description='Build graph, static model, and temporal model pickles.')
    parser.add_argument('--dataset', required=True, help='Dataset directory name, e.g. YAGO or ICEWS14s.')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--verbosity', type=int, default=10000)
    parser.add_argument('--static-passes', type=int, default=2)
    parser.add_argument('--temporal-passes', type=int, default=1)
    args = parser.parse_args()

    dataset_dir = ROOT / args.data_root / args.dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)

    graph = Graph(args.dataset, idify=False, verbose=True)
    pickle.dump(graph, open(dataset_dir / 'graph.pickle', 'wb'))
    pickle.dump(graph, open(dataset_dir / 'graph_new.pickle', 'wb'))

    searcher = Searcher(graph)
    model = searcher.build_model(
        verbosity=args.verbosity,
        passes=args.static_passes,
        label_qualify=True,
        order=['mdl_err', 'coverage', 'lex'],
    )
    pickle.dump(model, open(dataset_dir / 'static_model.pickle', 'wb'))
    pickle.dump(model, open(dataset_dir / 'static_model_new.pickle', 'wb'))
    model.print_stats()

    temporal_model, candidate_p, candidate_t = searcher.build_temporal_model(
        model,
        passes=args.temporal_passes,
        verbosity=args.verbosity,
    )
    pickle.dump(temporal_model, open(dataset_dir / 'temporal_model.pickle', 'wb'))
    pickle.dump(temporal_model, open(dataset_dir / 'temporal_model_new.pickle', 'wb'))
    temporal_model.print_stats(temporal_model)
    print('done:', args.dataset)


if __name__ == '__main__':
    main()
