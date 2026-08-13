from pathlib import Path

import pytest

from scripts.prepare_anot_dataset import prepare_dataset


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _named_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "ICEWS05-15"
    dataset.mkdir()
    _write(dataset / "entity2id.txt", "Alice\t0\nBob\t1\nCarol\t2\n")
    _write(dataset / "relation2id.txt", "Meet\t0\nHelp\t1\n")
    for split in ("train", "valid", "test"):
        _write(dataset / f"{split}.txt", "Alice\tMeet\tBob\t7\nBob\tHelp\tCarol\t8\n")
    return dataset


def test_prepare_converts_named_splits_and_preserves_original_files(tmp_path):
    dataset = _named_dataset(tmp_path)

    report = prepare_dataset(dataset)

    assert report["input_format"] == "named"
    assert report["converted_rows"] == {"train": 2, "valid": 2, "test": 2}
    assert (dataset / "train.txt").read_text() == "0\t0\t1\t7\n1\t1\t2\t8\n"
    assert (dataset / "raw_named" / "train.txt").read_text() == "Alice\tMeet\tBob\t7\nBob\tHelp\tCarol\t8\n"


def test_prepare_is_idempotent_for_already_numeric_dataset(tmp_path):
    dataset = _named_dataset(tmp_path)
    prepare_dataset(dataset)

    report = prepare_dataset(dataset)

    assert report["input_format"] == "numeric"
    assert report["converted_rows"] == {"train": 0, "valid": 0, "test": 0}


def test_prepare_rejects_unknown_named_identifier(tmp_path):
    dataset = _named_dataset(tmp_path)
    _write(dataset / "valid.txt", "Unknown\tMeet\tBob\t7\n")

    with pytest.raises(ValueError, match="Unknown entity"):
        prepare_dataset(dataset)

