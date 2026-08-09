import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.validation_agent import ValidationAgent, write_validations
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(description="Validate CARGO-AnoT candidates with MDL and valid enrichment.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--candidates-path", required=True)
    parser.add_argument("--summaries-path", required=True)
    parser.add_argument("--validation-split", default="valid")
    parser.add_argument("--anomaly-kind", choices=["auto", "time", "conceptual", "missing"], default="auto")
    parser.add_argument("--name", default="full")
    parser.add_argument("--min-anomaly-hits", type=int, default=10)
    parser.add_argument("--min-lift", type=float, default=1.25)
    parser.add_argument("--min-auc", type=float, default=0.505)
    parser.add_argument("--min-direction-probability", type=float, default=0.90)
    parser.add_argument("--min-rate-difference-lower", type=float, default=0.0)
    parser.add_argument("--credibility", type=float, default=0.95)
    parser.add_argument("--min-mdl-gain", type=float, default=0.0)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()

    agent = ValidationAgent(args.output_dir)
    validations = agent.run(vars(args))
    paths = write_validations(args.output_dir, args.dataset, validations, args.name)
    print(json.dumps({
        "dataset": args.dataset,
        "candidate_rules": len(validations),
        "accepted_rules": sum(1 for item in validations if item.accepted),
        "paths": paths,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
