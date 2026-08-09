import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


def sha256_file(path) -> Optional[str]:
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_state(repo_root) -> Dict[str, Any]:
    root = Path(repo_root)
    result = {
        "commit": None,
        "branch": None,
        "dirty": None,
        "status_short": None,
    }
    try:
        result["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        result["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        result["status_short"] = status.splitlines()
        result["dirty"] = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        result["dirty"] = None
    return result


def source_snapshot(repo_root) -> Dict[str, Any]:
    """Hash executable source files so an evaluation remains reproducible when Git is dirty."""
    root = Path(repo_root)
    files = []
    for path in sorted(root.rglob("*.py")):
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        files.append((str(path.relative_to(root)), sha256_file(path)))
    return {
        "file_count": len(files),
        "files": {name: digest for name, digest in files},
        "tree_sha256": stable_hash(files),
    }


def validate_reusable_baseline_registry(
    registry_path,
    *,
    dataset: str,
    params: Mapping[str, Any],
    current_source_snapshot: Mapping[str, Any],
    summary_path,
) -> Dict[str, Any]:
    """Accept baseline/RGS reuse only when its frozen evaluation is provably compatible."""
    registry_path = Path(registry_path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("dataset") != dataset:
        raise ValueError("baseline/RGS registry dataset does not match current evaluation")
    flags = registry.get("protocol_flags", {})
    if not flags.get("frozen_test_evaluation") or not flags.get("test_update_disabled"):
        raise ValueError("baseline/RGS registry is not a frozen test evaluation")
    if stable_hash(registry.get("config", {}).get("params", {})) != stable_hash(params):
        raise ValueError("baseline/RGS registry parameters do not match current evaluation")
    if registry.get("source_snapshot", {}).get("tree_sha256") != current_source_snapshot.get("tree_sha256"):
        raise ValueError("baseline/RGS registry source snapshot does not match current evaluation")
    registered_summary = registry.get("output_artifacts", {}).get("summary_path")
    if not registered_summary:
        raise ValueError("baseline/RGS registry does not identify its summary artifact")
    if Path(registered_summary).resolve() != Path(summary_path).resolve():
        raise ValueError("baseline/RGS summary path does not match the registry")
    metrics = registry.get("metrics", {})
    if not metrics.get("baseline") or not metrics.get("rule_graph_scoring"):
        raise ValueError("baseline/RGS registry does not contain reusable metrics")
    return registry


def build_result_registry(
    *,
    repo_root,
    dataset: str,
    command: Optional[str],
    config: Mapping[str, Any],
    rule_paths: Mapping[str, Optional[str]],
    metrics: Mapping[str, Any],
    protocol_flags: Mapping[str, Any],
    output_artifacts: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    normalized_rule_paths = {
        name: None if path in (None, "") else str(path)
        for name, path in rule_paths.items()
    }
    rule_hashes = {
        name: sha256_file(path)
        for name, path in normalized_rule_paths.items()
        if path
    }
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "command": command or " ".join(sys.argv),
        "config": dict(config),
        "config_hash": stable_hash(config),
        "rule_paths": normalized_rule_paths,
        "rule_sha256": rule_hashes,
        "metrics": metrics,
        "protocol_flags": dict(protocol_flags),
        "output_artifacts": dict(output_artifacts or {}),
        "git": git_state(repo_root),
        "source_snapshot": source_snapshot(repo_root),
    }
    payload["registry_hash"] = stable_hash(payload)
    return payload


def write_result_registry(path, registry: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
