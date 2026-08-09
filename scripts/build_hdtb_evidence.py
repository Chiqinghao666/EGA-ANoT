"""Build and freeze train-only HDTB evidence for a CA-RGS experiment."""

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hdtb_evidence import HDTBConfig, HDTBEvidenceBuilder, sha256_file, write_metadata
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(description="Build a frozen train-only HDTB evidence artifact.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--window", type=int, default=180)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--min-confidence", type=float, default=0.05)
    parser.add_argument("--max-pair-events", type=int, default=16)
    parser.add_argument("--max-incident-events", type=int, default=64)
    parser.add_argument("--max-mediators", type=int, default=24)
    parser.add_argument("--max-wings-per-mediator", type=int, default=1)
    parser.add_argument("--gap-buckets", type=int, default=8)
    parser.add_argument("--max-patterns", type=int, default=250000, help="Hard cap on aggregate pattern statistics; grounding hits are never stored.")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    if args.window <= 0 or args.min_support <= 0 or args.max_patterns <= 0 or args.gap_buckets <= 1:
        raise ValueError("window/min-support/max-patterns must be positive and gap-buckets must exceed one")

    graph_path = ROOT / args.data_root / args.dataset / "graph.pickle"
    print(f"[phase] loading train-only graph from {graph_path}", flush=True)
    with graph_path.open("rb") as handle:
        graph = pickle.load(handle)
    config = HDTBConfig(
        window=args.window,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        max_pair_events=args.max_pair_events,
        max_incident_events=args.max_incident_events,
        max_mediators=args.max_mediators,
        max_wings_per_mediator=args.max_wings_per_mediator,
        gap_buckets=args.gap_buckets,
        max_patterns=args.max_patterns,
    )
    print("[phase] causal online mining of five HDTB families", flush=True)
    model = HDTBEvidenceBuilder(graph, config).build(show_progress=args.show_progress)
    dataset_dir = ROOT / args.data_root / args.dataset
    model.metadata.update(
        {
            "dataset": args.dataset,
            "graph_sha256": sha256_file(graph_path),
            "train_sha256": sha256_file(dataset_dir / "train.txt"),
            "protocol": {
                "uses_train_facts_only": True,
                "uses_valid_labels": False,
                "uses_test_labels": False,
            },
        }
    )
    output_path = Path(args.output_path)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    print("[phase] saving frozen artifact", flush=True)
    artifact_hash = model.save(output_path)
    metadata_path = write_metadata(output_path, model, artifact_hash)
    print({
        "artifact": str(output_path),
        "artifact_sha256": artifact_hash,
        "metadata": model.metadata,
        "metadata_path": str(metadata_path),
    })


if __name__ == "__main__":
    main()
