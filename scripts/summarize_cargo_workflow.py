import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.evaluation_agent import EvaluationAgent, write_workflow_summary
from cargo_agentic.reflection_agent import ReflectionAgent, write_reflection


def main():
    parser = argparse.ArgumentParser(description="Summarize CARGO-AnoT workflow artifacts.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--candidates-path", required=True)
    parser.add_argument("--validation-path", required=True)
    parser.add_argument("--evidence-path")
    parser.add_argument("--explanations-path")
    parser.add_argument("--explanation-verification-path")
    parser.add_argument("--ca-summary-path")
    parser.add_argument("--name", default="cargo_summary")
    args = parser.parse_args()

    evaluation = EvaluationAgent(args.output_dir)
    report = evaluation.run(vars(args))
    report_path = write_workflow_summary(args.output_dir, args.dataset, report, args.name)

    reflection = ReflectionAgent(args.output_dir)
    reflection_artifact = reflection.run({"validation_path": args.validation_path})
    reflection_path = write_reflection(args.output_dir, args.dataset, reflection_artifact, args.name)
    print(json.dumps({"dataset": args.dataset, "summary_path": report_path, "reflection_path": reflection_path}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
