import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Type, TypeVar


T = TypeVar("T")


def stable_json(data) -> str:
    return json.dumps(to_plain_data(data), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(data) -> str:
    return hashlib.sha256(stable_json(data).encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_hash(dataset_dir) -> str:
    dataset_dir = Path(dataset_dir)
    digest = hashlib.sha256()
    for name in ("train.txt", "valid.txt", "relation2id.txt", "entity2id.txt"):
        path = dataset_dir / name
        if not path.exists():
            continue
        digest.update(name.encode("utf-8"))
        digest.update(file_sha256(path).encode("utf-8"))
    return digest.hexdigest()


def to_plain_data(item):
    if is_dataclass(item):
        return asdict(item)
    if isinstance(item, list):
        return [to_plain_data(value) for value in item]
    if isinstance(item, tuple):
        return [to_plain_data(value) for value in item]
    if isinstance(item, dict):
        return {str(key): to_plain_data(value) for key, value in item.items()}
    return item


def to_plain_dict(item):
    plain = to_plain_data(item)
    if isinstance(plain, dict):
        return plain
    return dict(item)


def write_jsonl(path, rows: Iterable) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(to_plain_dict(row), ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def append_jsonl(path, rows: Iterable) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(to_plain_dict(row), ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def read_jsonl(path) -> Iterator[Mapping]:
    with Path(path).open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_dataclass_jsonl(path, cls: Type[T]) -> Iterator[T]:
    for item in read_jsonl(path):
        yield cls.from_dict(item)


def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


def read_json(path):
    return json.loads(Path(path).read_text())
