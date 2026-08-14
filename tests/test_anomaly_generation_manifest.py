import json
import sys
from pathlib import Path

from scripts.generate_anomalies import main, sha256_file


def _write_split(path: Path, rows: list[tuple[int, int, int, int]]) -> None:
    path.write_text(
        "".join(f"{s}\t{r}\t{o}\t{t}\n" for s, r, o, t in rows),
        encoding="utf-8",
    )


def test_generation_writes_auditable_protocol_manifest(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    dataset_dir = data_root / "YAGO"
    dataset_dir.mkdir(parents=True)

    train = [(index, 0, index + 100, index) for index in range(12)]
    valid = [(20 + index, 0, 120 + index, 20) for index in range(6)]
    test = [(30 + index, 0, 130 + index, 21) for index in range(6)]
    _write_split(dataset_dir / "train.txt", train)
    _write_split(dataset_dir / "valid.txt", valid)
    _write_split(dataset_dir / "test.txt", test)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_anomalies.py",
            "--dataset", "YAGO",
            "--data-root", str(data_root),
            "--seed", "42",
            "--conceptual-ratio", "0.6",
            "--time-ratio", "0.3",
            "--missing-ratio", "0.6",
            "--time-span", "50",
        ],
    )
    main()

    manifest_path = dataset_dir / "anomaly_generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["dataset"] == "YAGO"
    assert manifest["protocol"]["time_candidate_mode"] == "early"
    assert manifest["protocol"]["seed"] == 42
    assert manifest["inputs"]["train.txt"]["sha256"] == sha256_file(dataset_dir / "train.txt")
    assert manifest["outputs"]["time_errors.pickle"]["sha256"] == sha256_file(dataset_dir / "time_errors.pickle")
    assert manifest["counts"]["valid"]["positive_facts"] == 6
    assert manifest["counts"]["test"]["positive_facts"] == 6
