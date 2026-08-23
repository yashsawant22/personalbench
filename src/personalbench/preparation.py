"""Corpus validation and frozen prompt-bundle preparation."""

from __future__ import annotations

import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


from personalbench import __version__
from personalbench.schemas import (
    BENCHMARK_VERSION,
    BUNDLE_SCHEMA_VERSION,
    CorpusRecord,
    PrivateCase,
    PromptRecord,
    UserInputError,
    normalized_id,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_bytes_atomic,
    write_json,
    write_jsonl,
)


PROMPT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
PROMPT_MODEL_REVISION = "main"
PROMPT_TEMPLATE_VERSION = "topic-summary-v2"
PROMPT_SOURCE_WORD_LIMIT = 2400
PROMPT_INSTRUCTION = """Describe the topic of the writing below in one or two sentences.

Do not mention the author, writer, text, article, post, or writing.
Do not include names identifying the writer.
Do not quote, continue, imitate, evaluate, or respond to the source.
Output only the topic sentence with no introduction.

Source:
{reference_text}"""


def _record_from_mapping(value: dict, location: str) -> CorpusRecord:
    for field in ("document_id", "split", "text"):
        if field not in value:
            raise UserInputError(f"{location}: missing required field '{field}'")
        if not isinstance(value[field], str):
            raise UserInputError(f"{location}: field '{field}' must be a string")
    document_id = normalized_id(value["document_id"].strip())
    text = value["text"].strip()
    if not document_id:
        raise UserInputError(f"{location}: field 'document_id' must not be empty")
    if value["split"] not in {"profile", "reference"}:
        raise UserInputError(f"{location}: field 'split' must be 'profile' or 'reference'")
    if not text:
        raise UserInputError(f"{location}: field 'text' must not be empty")
    created_at = value.get("created_at")
    if created_at is not None and not isinstance(created_at, str):
        raise UserInputError(f"{location}: field 'created_at' must be a string")
    return CorpusRecord(document_id, value["split"], text, created_at)


def load_corpus(path: Path) -> tuple[list[CorpusRecord], list[str]]:
    """Load and validate a flat profile/reference directory or canonical JSONL."""
    records: list[CorpusRecord] = []
    if path.is_file():
        for index, value in enumerate(read_jsonl(path), 1):
            records.append(_record_from_mapping(value, f"{path}:{index}"))
    elif path.is_dir():
        for split in ("profile", "reference"):
            split_dir = path / split
            if not split_dir.is_dir():
                raise UserInputError(f"{path}: missing required directory '{split}/'")
            nested = [item for item in split_dir.iterdir() if item.is_dir()]
            if nested:
                raise UserInputError(
                    f"{nested[0]}: nested directories are not supported; move files into {split_dir}"
                )
            for item in sorted(split_dir.iterdir()):
                if not item.is_file():
                    continue
                try:
                    text = item.read_text(encoding="utf-8").strip()
                except UnicodeDecodeError as exc:
                    raise UserInputError(f"{item}: writing must be UTF-8 text") from exc
                records.append(
                    _record_from_mapping(
                        {"document_id": item.stem, "split": split, "text": text}, str(item)
                    )
                )
    else:
        raise UserInputError(f"{path}: corpus must be a directory or JSONL file")

    seen: dict[str, str] = {}
    for record in records:
        normalized = normalized_id(record.document_id)
        if normalized in seen:
            raise UserInputError(
                f"{path}: duplicate document_id '{record.document_id}' after Unicode normalization "
                f"(also used by '{seen[normalized]}'); rename one document"
            )
        seen[normalized] = record.document_id
    counts = {split: sum(record.split == split for record in records) for split in ("profile", "reference")}
    for split, count in counts.items():
        if count < 5:
            raise UserInputError(
                f"{path}: split '{split}' has {count} documents; provide at least 5"
            )
    short = [record.document_id for record in records if len(record.text.split()) < 20]
    messages = [f"document '{document_id}' has fewer than 20 words" for document_id in short]
    return sorted(records, key=lambda record: record.document_id), messages


class TopicSummarizer:
    """Lazy, deterministic local topic summarizer."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.use_deterministic_algorithms(True, warn_only=True)
        self._torch = torch
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")
        model_dtype = torch.float32 if self._device.type == "cpu" else torch.float16
        self._tokenizer = AutoTokenizer.from_pretrained(
            PROMPT_MODEL_ID,
            revision=PROMPT_MODEL_REVISION,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            PROMPT_MODEL_ID,
            revision=PROMPT_MODEL_REVISION,
            torch_dtype=model_dtype,
        ).to(self._device)
        self._model.eval()
        print(f"Using prompt model device: {self._device}", file=sys.stderr)

    def __call__(self, reference_text: str) -> str:
        reference_text = " ".join(reference_text.split()[:PROMPT_SOURCE_WORD_LIMIT])
        messages = [
            {"role": "user", "content": PROMPT_INSTRUCTION.format(reference_text=reference_text)},
        ]

        maximum = getattr(self._tokenizer, "model_max_length", 512)
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            truncation=True,
            max_length=min(maximum, 4096),
        ).to(self._device)
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, do_sample=False, max_new_tokens=64)
        input_length = inputs["input_ids"].shape[-1]
        return self._tokenizer.decode(
            output[0, input_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _one_line(value: str, document_id: str) -> str:
    summary = " ".join(value.split())
    if not summary:
        raise RuntimeError(f"prompt model returned an empty summary for document '{document_id}'")
    return summary


def prepare_bundle(
    corpus: Path,
    output: Path,
    *,
    seed: int = 42,
    summarizer: Callable[[str], str] | None = None,
) -> list[str]:
    """Create a complete bundle in a sibling directory, then rename it atomically."""
    records, messages = load_corpus(corpus)
    if output.exists():
        raise UserInputError(f"{output}: output already exists; choose a new bundle path")
    profiles = [record for record in records if record.split == "profile"]
    references = [record for record in records if record.split == "reference"]
    selected_ids = random.Random(seed).sample(sorted(record.document_id for record in profiles), 5)
    summarize = summarizer or TopicSummarizer()

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent.resolve()))
    try:
        private_dir = temporary / "private"
        profile_path = private_dir / "profile.jsonl"
        reference_path = private_dir / "references.jsonl"
        prompts_path = temporary / "prompts.jsonl"
        write_jsonl(profile_path, profiles)

        cases: list[PrivateCase] = []
        prompts: list[PromptRecord] = []
        for index, record in enumerate(references, 1):
            case_id = f"case_{index:04d}"
            summary = _one_line(summarize(record.text), record.document_id)
            prompt = f"Write 2–3 paragraphs about the following topic: {summary}"
            cases.append(PrivateCase(case_id, record.document_id, prompt, record.text))
            prompts.append(PromptRecord(case_id, prompt))
        write_jsonl(reference_path, cases)
        write_jsonl(prompts_path, prompts)

        record_hashes = {record.document_id: sha256_value(asdict(record)) for record in records}
        manifest = {
            "benchmark_version": BENCHMARK_VERSION,
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "corpus_record_hashes": record_hashes,
            "selected_profile_ids": selected_ids,
            "prompt_model": {"id": PROMPT_MODEL_ID, "revision": PROMPT_MODEL_REVISION},
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "seed": seed,
            "counts": {
                "profile": len(profiles),
                "reference": len(references),
                "cases": len(cases),
            },
            "personalbench_version": __version__,
            "git_commit": _git_commit(),
            "files": {
                "prompts.jsonl": sha256_file(prompts_path),
                "private/profile.jsonl": sha256_file(profile_path),
                "private/references.jsonl": sha256_file(reference_path),
            },
        }
        write_json(temporary / "manifest.json", manifest)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return messages


def validate_bundle(bundle: Path, *, private: bool = True) -> dict:
    manifest_path = bundle / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise UserInputError(
            f"{manifest_path}: unsupported schema_version; recreate the bundle with this release"
        )
    expected = manifest.get("files")
    if not isinstance(expected, dict):
        raise UserInputError(f"{manifest_path}: missing field 'files'")
    names = list(expected) if private else ["prompts.jsonl"]
    for name in names:
        path = bundle / name
        actual = sha256_file(path) if path.is_file() else None
        if actual != expected.get(name):
            raise UserInputError(f"{path}: hash mismatch; recreate or restore the frozen bundle")
    return manifest


def export_prompts(bundle: Path, output: Path) -> None:
    """Export only public prompts, validating only their declared bundle hash."""
    validate_bundle(bundle, private=False)
    if output.resolve() == (bundle / "prompts.jsonl").resolve():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    data = (bundle / "prompts.jsonl").read_bytes()
    write_bytes_atomic(output, data)
