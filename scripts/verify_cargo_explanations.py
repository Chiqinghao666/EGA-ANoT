import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.explanation_agent import ExplanationVerifierAgent, write_verification_report


def main():
    parser = argparse.ArgumentParser(description="Verify CARGO explanation faithfulness.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--explanations-path", required=True)
    parser.add_argument("--evidence-path", required=True)
    parser.add_argument("--validation-path", required=True)
    parser.add_argument("--name", default="test")
    args = parser.parse_args()

    agent = ExplanationVerifierAgent(args.output_dir)
    report = agent.run(vars(args))
    path = write_verification_report(args.output_dir, args.dataset, report, args.name)
    print(json.dumps({"dataset": args.dataset, "path": path, **{k: v for k, v in report.items() if k != "rows"}}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
