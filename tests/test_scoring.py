from __future__ import annotations

from pathlib import Path

import pytest

from personalbench.reporting import regenerate_report
from personalbench.schemas import UserInputError, read_json, read_jsonl, write_jsonl
from personalbench.scoring import score_bundle, validate_answers

from conftest import HashEmbedder, make_corpus
from personalbench.preparation import prepare_bundle


class ConstantEmbedder:
    def embed(self, text_groups):
        import numpy as np

        return np.ones((len(text_groups), 512))


def _answers(bundle: Path, path: Path, prefix: str = "answer") -> Path:
    cases = read_jsonl(bundle / "prompts.jsonl")
    write_jsonl(
        path,
        [
            {"case_id": case["case_id"], "output": f"{prefix} for {case['case_id']} with words"}
            for case in cases
        ],
    )
    return path


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unknown", "empty"])
def test_answer_validation_errors(bundle: Path, tmp_path: Path, kind: str) -> None:
    case_ids = [row["case_id"] for row in read_jsonl(bundle / "prompts.jsonl")]
    values = [{"case_id": case_id, "output": "valid output"} for case_id in case_ids]
    if kind == "missing":
        values.pop()
    elif kind == "duplicate":
        values.append(values[0])
    elif kind == "unknown":
        values[0]["case_id"] = "case_9999"
    else:
        values[0]["output"] = " "
    path = tmp_path / "answers.jsonl"
    write_jsonl(path, values)
    with pytest.raises(UserInputError):
        validate_answers(path, case_ids)


def test_scoring_grouping_baseline_and_report_regeneration(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "corpus", 12)
    bundle = tmp_path / "test.bundle"
    prepare_bundle(corpus, bundle, summarizer=lambda text: "topic")
    answers = _answers(bundle, tmp_path / "answers.jsonl", "twin")
    baseline = _answers(bundle, tmp_path / "baseline.jsonl", "base")
    run = tmp_path / "run"
    scores = score_bundle(
        bundle,
        answers,
        run,
        baseline_path=baseline,
        embedder=HashEmbedder(),
        cache_dir=tmp_path / "cache",
    )
    assert scores["primary_luar"]["count"] == 2
    assert scores["primary_luar"]["excluded_incomplete_cases"] == 2
    assert scores["primary_luar"]["bootstrap_95_ci"] is not None
    assert scores["baseline"]["available"]
    assert len(read_jsonl(run / "case_scores.jsonl")) == 12

    (run / "scores.json").unlink()
    (run / "report.md").unlink()
    regenerate_report(run)
    assert (run / "scores.json").is_file()
    assert "Twin LUAR likeness" in (run / "report.md").read_text(encoding="utf-8")


def test_report_rejects_modified_artifact(bundle: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    score_bundle(
        bundle,
        _answers(bundle, tmp_path / "answers.jsonl"),
        run,
        embedder=HashEmbedder(),
        cache_dir=tmp_path / "cache",
    )
    with (run / "case_scores.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with pytest.raises(UserInputError, match="hash mismatch"):
        regenerate_report(run)


def test_single_group_has_no_confidence_interval(bundle: Path, tmp_path: Path) -> None:
    scores = score_bundle(
        bundle,
        _answers(bundle, tmp_path / "answers.jsonl"),
        tmp_path / "run",
        embedder=HashEmbedder(),
        cache_dir=tmp_path / "cache",
    )
    assert scores["primary_luar"]["bootstrap_95_ci"] is None
    assert read_json(tmp_path / "run/scores.json") == scores


def test_non_positive_baseline_denominator_is_unavailable(bundle: Path, tmp_path: Path) -> None:
    scores = score_bundle(
        bundle,
        _answers(bundle, tmp_path / "answers.jsonl"),
        tmp_path / "run",
        baseline_path=_answers(bundle, tmp_path / "baseline.jsonl"),
        embedder=ConstantEmbedder(),
        cache_dir=tmp_path / "cache",
    )
    assert scores["baseline"]["gap_closed"] is None
    assert scores["cross_author_calibration"]["author_count"] == 50
