import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cargo_agentic.candidate_agent import CandidateAgent, write_candidates_by_source
from scripts.evaluate_anot import parse_bool


def parse_sources(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Build typed CARGO-AnoT candidate artifacts.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="cargo_outputs")
    parser.add_argument("--sources", default="symbolic,contrastive,llm")
    parser.add_argument("--contrastive-rules-path")
    parser.add_argument("--conceptual-error-rules-path")
    parser.add_argument("--missing-support-rules-path")
    parser.add_argument("--llm-candidates-path")
    parser.add_argument("--max-relation-pairs", type=int, default=500)
    parser.add_argument("--max-atomic-pairs", type=int, default=1000)
    parser.add_argument("--show-progress", type=parse_bool, default=True)
    args = parser.parse_args()

    agent = CandidateAgent(args.output_dir)
    candidates = agent.run(
        {
            "dataset": args.dataset,
            "dataset_dir": args.data_root,
            "sources": parse_sources(args.sources),
            "contrastive_rules_path": args.contrastive_rules_path,
            "conceptual_error_rules_path": args.conceptual_error_rules_path,
            "missing_support_rules_path": args.missing_support_rules_path,
            "llm_candidates_path": args.llm_candidates_path,
            "max_relation_pairs": args.max_relation_pairs,
            "max_atomic_pairs": args.max_atomic_pairs,
            "show_progress": args.show_progress,
        }
    )
    paths = write_candidates_by_source(args.output_dir, args.dataset, candidates)
    print(json.dumps({"dataset": args.dataset, "candidate_count": len(candidates), "paths": paths}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
