import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.explanation_agent import ExplanationAgent, write_explanations


def main():
    parser = argparse.ArgumentParser(description="Generate evidence-grounded CARGO explanations.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--evidence-path", required=True)
    parser.add_argument("--validation-path", required=True)
    parser.add_argument("--predictions-path")
    parser.add_argument("--name", default="test")
    args = parser.parse_args()

    agent = ExplanationAgent(args.output_dir)
    explanations = agent.run(vars(args))
    path = write_explanations(args.output_dir, args.dataset, explanations, args.name)
    print(json.dumps({"dataset": args.dataset, "explanations": len(explanations), "path": path}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
