"""Data contracts and file integrity helpers for the local benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


BENCHMARK_VERSION = "1"
BUNDLE_SCHEMA_VERSION = "1"
RUN_SCHEMA_VERSION = "1"


class UserInputError(ValueError):
    """An actionable error in a user-provided file or argument."""


@dataclass(frozen=True)
class CorpusRecord:
    document_id: str
    split: str
    text: str
    created_at: str | None = None


@dataclass(frozen=True)
class PromptRecord:
    case_id: str
    prompt: str


@dataclass(frozen=True)
class PrivateCase:
    case_id: str
    document_id: str
    prompt: str
    reference: str


@dataclass(frozen=True)
class AnswerRecord:
    case_id: str
    output: str


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_id(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise UserInputError(f"{path}: file does not exist") from exc
    except json.JSONDecodeError as exc:
        raise UserInputError(f"{path}:{exc.lineno}: invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise UserInputError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise UserInputError(
                        f"{path}:{line_number}: invalid JSON: {exc.msg}"
                    ) from exc
                if not isinstance(value, dict):
                    raise UserInputError(f"{path}:{line_number}: expected a JSON object")
                records.append(value)
    except FileNotFoundError as exc:
        raise UserInputError(f"{path}: file does not exist") from exc
    return records


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_json(path: Path, value: Any) -> None:
    data = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n"
    write_bytes_atomic(path, data)


def write_jsonl(path: Path, records: Iterable[Any]) -> None:
    lines = []
    for record in records:
        value = asdict(record) if hasattr(record, "__dataclass_fields__") else record
        lines.append(canonical_json(value))
    write_bytes_atomic(path, b"\n".join(lines) + (b"\n" if lines else b""))
