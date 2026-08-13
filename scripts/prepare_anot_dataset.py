"""Normalize a benchmark into the integer-ID layout required by ANoT.

Some public ICEWS/GDELT releases store facts as entity/relation names even
though they ship ``entity2id.txt`` and ``relation2id.txt``.  The original
ANoT graph implementation reads integer quadruples.  This tool performs that
conversion exactly once and preserves the source text in ``raw_named/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


SPLITS = ("train", "valid", "test")


def load_id_map(path: Path, label: str) -> dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(path)
    result: dict[str, int] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"Malformed {label} map at {path}:{line_number}")
        key, raw_id = parts[0], parts[1]
        try:
            result[key] = int(raw_id)
        except ValueError as exc:
            raise ValueError(f"Non-integer {label} ID at {path}:{line_number}: {raw_id!r}") from exc
    if not result:
        raise ValueError(f"Empty {label} map: {path}")
    return result


def _is_numeric_quadruple(parts: list[str]) -> bool:
    if len(parts) < 4:
        return False
    try:
        [int(value) for value in parts[:4]]
    except ValueError:
        return False
    return True


def detect_input_format(dataset_dir: Path) -> str:
    train_path = dataset_dir / "train.txt"
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    for line in train_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                raise ValueError(f"Malformed fact at {train_path}: {line!r}")
            return "numeric" if _is_numeric_quadruple(parts) else "named"
    raise ValueError(f"Empty train split: {train_path}")


def _convert_split(source: Path, destination: Path, entity_ids: dict[str, int], relation_ids: dict[str, int]) -> int:
    count = 0
    with source.open(encoding="utf-8") as reader, destination.open("w", encoding="utf-8") as writer:
        for line_number, line in enumerate(reader, start=1):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                raise ValueError(f"Malformed fact at {source}:{line_number}")
            subject, relation, obj, raw_time = parts[:4]
            try:
                subject_id = entity_ids[subject]
            except KeyError as exc:
                raise ValueError(f"Unknown entity {subject!r} at {source}:{line_number}") from exc
            try:
                relation_id = relation_ids[relation]
            except KeyError as exc:
                raise ValueError(f"Unknown relation {relation!r} at {source}:{line_number}") from exc
            try:
                object_id = entity_ids[obj]
                time = int(raw_time)
            except KeyError as exc:
                raise ValueError(f"Unknown entity {obj!r} at {source}:{line_number}") from exc
            except ValueError as exc:
                raise ValueError(f"Non-integer timestamp {raw_time!r} at {source}:{line_number}") from exc
            writer.write(f"{subject_id}\t{relation_id}\t{object_id}\t{time}\n")
            count += 1
    return count


def prepare_dataset(dataset_dir: Path, backup_dir_name: str = "raw_named", dry_run: bool = False) -> dict:
    dataset_dir = Path(dataset_dir)
    input_format = detect_input_format(dataset_dir)
    report = {
        "dataset_dir": str(dataset_dir),
        "input_format": input_format,
        "backup_dir": str(dataset_dir / backup_dir_name),
        "converted_rows": {split: 0 for split in SPLITS},
    }
    if input_format == "numeric" or dry_run:
        return report

    entity_ids = load_id_map(dataset_dir / "entity2id.txt", "entity")
    relation_ids = load_id_map(dataset_dir / "relation2id.txt", "relation")
    backup_dir = dataset_dir / backup_dir_name
    backup_dir.mkdir(parents=True, exist_ok=True)
    temporary_outputs: dict[str, Path] = {}
    try:
        for split in SPLITS:
            source = dataset_dir / f"{split}.txt"
            if not source.exists():
                raise FileNotFoundError(source)
            backup = backup_dir / source.name
            if not backup.exists():
                shutil.copyfile(source, backup)
            fd, temporary_name = tempfile.mkstemp(prefix=f".{split}.", suffix=".txt", dir=dataset_dir)
            os.close(fd)
            temporary = Path(temporary_name)
            temporary_outputs[split] = temporary
            report["converted_rows"][split] = _convert_split(source, temporary, entity_ids, relation_ids)
        for split, temporary in temporary_outputs.items():
            temporary.replace(dataset_dir / f"{split}.txt")
    except Exception:
        for temporary in temporary_outputs.values():
            temporary.unlink(missing_ok=True)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert named TKG facts to ANoT integer-ID quadruples.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--backup-dir", default="raw_named")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = prepare_dataset(Path(args.data_root) / args.dataset, args.backup_dir, args.dry_run)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
