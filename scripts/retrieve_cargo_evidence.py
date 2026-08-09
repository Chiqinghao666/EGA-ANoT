import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.evidence_agent import EvidenceAgent, write_evidence_bundle
from scripts.evaluate_anot import parse_bool


def parse_csv(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Retrieve CARGO-AnoT evidence for candidate rules.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--candidates-path", required=True)
    parser.add_argument("--splits", default="valid")
    parser.add_argument("--anomaly-kind", choices=["auto", "time", "conceptual", "missing"], default="auto")
    parser.add_argument("--name", default="full")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()

    agent = EvidenceAgent(args.output_dir)
    bundle = agent.run(
        {
            "dataset": args.dataset,
            "data_root": args.data_root,
            "candidates_path": args.candidates_path,
            "splits": parse_csv(args.splits),
            "anomaly_kind": args.anomaly_kind,
            "show_progress": args.show_progress,
        }
    )
    paths = write_evidence_bundle(args.output_dir, args.dataset, bundle, args.name)
    print(json.dumps({"dataset": args.dataset, "evidence_rows": len(bundle["evidence"]), "paths": paths}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
