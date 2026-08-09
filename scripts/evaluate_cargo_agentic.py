import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.scoring_agent import ScoringAgent
from scripts.evaluate_anot import parse_bool


def main():
    parser = argparse.ArgumentParser(description="Adapt accepted CARGO rules and run CA-RGS evaluation.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--candidates-path", required=True)
    parser.add_argument("--validation-path", required=True)
    parser.add_argument("--missing-support-rules-path")
    parser.add_argument("--baseline-rgs-summary-path")
    parser.add_argument("--baseline-rgs-registry-path")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--ca-output-dir", default="ca_rgs_outputs")
    parser.add_argument("--write-rows", action="store_true")
    parser.add_argument("--write-predictions", action="store_true")
    parser.add_argument("--publication-ready", action="store_true")
    parser.add_argument("--run-name", default="cargo")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()
    if args.publication_ready and bool(args.baseline_rgs_summary_path) != bool(args.baseline_rgs_registry_path):
        raise ValueError(
            "publication-ready CARGO evaluation requires both baseline/RGS summary and registry paths"
        )

    agent = ScoringAgent(args.output_dir)
    artifacts = agent.run(
        {
            "dataset": args.dataset,
            "candidates_path": args.candidates_path,
            "validation_path": args.validation_path,
            "show_progress": args.show_progress,
        }
    )
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_ca_rgs.py"),
        "--dataset",
        args.dataset,
        "--data-root",
        args.data_root,
        "--output-dir",
        args.ca_output_dir,
        "--conflict-rules-path",
        artifacts["conflict_rules_path"],
        "--atomic-conflict-rules-path",
        artifacts["atomic_conflict_rules_path"],
        "--contrastive-conflict-rules-path",
        artifacts["contrastive_conflict_rules_path"],
        "--conceptual-error-rules-path",
        artifacts["conceptual_error_rules_path"],
        "--missing-contrastive-support-rules-path",
        artifacts["missing_support_rules_path"],
        "--show-progress",
        str(args.show_progress).lower(),
        "--no-manual-conflict-rules",
        "--cargo-rules-path",
        args.validation_path,
        "--run-name",
        args.run_name,
    ]
    if args.missing_support_rules_path:
        cmd.extend(["--missing-support-rules-path", args.missing_support_rules_path])
    if args.baseline_rgs_summary_path:
        cmd.extend(["--reuse-baseline-rgs-from", args.baseline_rgs_summary_path])
    if args.baseline_rgs_registry_path:
        cmd.extend(["--baseline-rgs-registry-path", args.baseline_rgs_registry_path])
    if args.write_rows:
        cmd.append("--write-rows")
    if args.write_predictions:
        cmd.append("--write-predictions")
    if args.publication_ready:
        cmd.append("--publication-ready")
    print(json.dumps({"dataset": args.dataset, "artifacts": artifacts, "command": cmd}, indent=2, sort_keys=True))
    if not args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
