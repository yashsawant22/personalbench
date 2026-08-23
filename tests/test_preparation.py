from __future__ import annotations

import json
from pathlib import Path

import pytest

from personalbench.preparation import export_prompts, load_corpus, prepare_bundle, validate_bundle
from personalbench.schemas import UserInputError, read_json, read_jsonl

from conftest import make_corpus


def test_folder_ingestion_and_deterministic_case_order(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus", 6)
    bundle = tmp_path / "test.bundle"
    warnings = prepare_bundle(corpus, bundle, seed=7, summarizer=lambda text: "plain topic")
    manifest = read_json(bundle / "manifest.json")
    cases = read_jsonl(bundle / "private/references.jsonl")

    assert not warnings
    assert [case["case_id"] for case in cases] == [f"case_{i:04d}" for i in range(1, 7)]
    assert manifest["selected_profile_ids"] == [
        "profile-02",
        "profile-01",
        "profile-03",
        "profile-05",
        "profile-00",
    ]
    validate_bundle(bundle)


def test_jsonl_ingestion_and_short_warning(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    records = [
        {"document_id": f"p-{i}", "split": "profile", "text": "short"}
        for i in range(5)
    ] + [
        {"document_id": f"r-{i}", "split": "reference", "text": "also short"}
        for i in range(5)
    ]
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    loaded, warnings = load_corpus(path)
    assert len(loaded) == 10
    assert len(warnings) == 10


@pytest.mark.parametrize(
    "records, message",
    [
        (
            [
                {"document_id": "same", "split": "profile", "text": "x"},
                {"document_id": "same", "split": "reference", "text": "y"},
            ],
            "duplicate document_id",
        ),
        ([{"document_id": "x", "split": "bad", "text": "x"}], "field 'split'"),
        ([{"document_id": "x", "split": "profile", "text": "  "}], "field 'text'"),
    ],
)
def test_invalid_jsonl_records(tmp_path: Path, records: list[dict], message: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    with pytest.raises(UserInputError, match=message):
        load_corpus(path)


def test_insufficient_documents(tmp_path: Path) -> None:
    with pytest.raises(UserInputError, match="provide at least 5"):
        load_corpus(make_corpus(tmp_path / "corpus", 4))


def test_prompt_export_contains_no_private_text(bundle: Path, tmp_path: Path) -> None:
    output = tmp_path / "prompts.jsonl"
    profile_secret = read_jsonl(bundle / "private/profile.jsonl")[0]["text"]
    reference_secret = read_jsonl(bundle / "private/references.jsonl")[0]["reference"]
    export_prompts(bundle, output)
    exported = output.read_text(encoding="utf-8")
    assert profile_secret not in exported
    assert reference_secret not in exported
    assert set(read_jsonl(output)[0]) == {"case_id", "prompt"}


def test_tampered_bundle_is_rejected(bundle: Path) -> None:
    with (bundle / "prompts.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with pytest.raises(UserInputError, match="hash mismatch"):
        validate_bundle(bundle, private=False)
