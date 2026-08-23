"""Deterministic primary and diagnostic scoring for frozen bundles."""

from __future__ import annotations

import random
import statistics
from pathlib import Path
from typing import Sequence

import numpy as np

from personalbench.metrics.luar import (
    LuarEmbedder,
    TextEmbedder,
    cosine_similarity,
    embed_cached,
    reproducibility_metadata,
)
from personalbench.metrics.semantic import compute_rouge
from personalbench.metrics.style import style_similarity
from personalbench.preparation import validate_bundle
from personalbench.reporting import render_report
from personalbench.schemas import (
    RUN_SCHEMA_VERSION,
    UserInputError,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)


def validate_answers(path: Path, case_ids: Sequence[str]) -> dict[str, dict]:
    expected = set(case_ids)
    answers: dict[str, dict] = {}
    for line, value in enumerate(read_jsonl(path), 1):
        case_id = value.get("case_id")
        output = value.get("output")
        if not isinstance(case_id, str):
            raise UserInputError(f"{path}:{line}: field 'case_id' must be a string")
        if case_id in answers:
            raise UserInputError(f"{path}:{line}: duplicate answer for case '{case_id}'")
        if case_id not in expected:
            raise UserInputError(f"{path}:{line}: unknown case_id '{case_id}'")
        if not isinstance(output, str) or not output.strip():
            raise UserInputError(f"{path}:{line}: field 'output' must be a non-empty string")
        answers[case_id] = {**value, "output": output.strip()}
    missing = sorted(expected - answers.keys())
    if missing:
        raise UserInputError(
            f"{path}: missing {len(missing)} answer(s), beginning with '{missing[0]}'"
        )
    return answers


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None, "count": 0}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "count": len(values),
    }


def _bootstrap_ci(values: Sequence[float], seed: int, samples: int = 2000) -> list[float] | None:
    if len(values) < 2:
        return None
    generator = random.Random(seed)
    means = sorted(
        statistics.fmean(generator.choice(values) for _ in values) for _ in range(samples)
    )
    return [means[int(0.025 * samples)], means[int(0.975 * samples) - 1]]


def _aggregate_metrics(rows: Sequence[dict], prefix: str = "") -> dict[str, dict]:
    keys = [
        "luar_1v5",
        "function_word_cosine",
        "punctuation_cosine",
        "sentence_length_diff",
        "vocabulary_richness_diff",
        "rouge1",
        "rouge2",
        "rougeL",
    ]
    return {
        key: _stats([float(row[f"{prefix}{key}"]) for row in rows if f"{prefix}{key}" in row])
        for key in keys
    }


def _calibration(profile_embedding: np.ndarray, twin_mean: float) -> tuple[dict, list[str]]:
    path = Path(__file__).with_name("metrics") / "calibration-v1.npz"
    metadata_path = path.with_suffix(".json")
    if not path.is_file() or not metadata_path.is_file():
        return {"available": False, "version": "calibration-v1"}, [
            "Cross-author calibration is unavailable in this source checkout."
        ]
    from personalbench.schemas import read_json

    metadata = read_json(metadata_path)
    expected_archive_hash = metadata.pop("embeddings_sha256", None)
    if expected_archive_hash != sha256_file(path):
        raise RuntimeError(f"{path}: packaged calibration hash mismatch")
    archive = np.load(path, allow_pickle=False)
    if str(archive["metadata_hash"].item()) != sha256_value(metadata):
        raise RuntimeError(f"{metadata_path}: packaged calibration metadata hash mismatch")
    embeddings = archive["embeddings"]
    similarities = [cosine_similarity(profile_embedding, embedding) for embedding in embeddings]
    array = np.asarray(similarities)
    percentile = 100.0 * sum(value <= twin_mean for value in similarities) / len(similarities)
    return {
        "available": True,
        "version": "calibration-v1",
        "author_count": len(similarities),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "percentile_5": float(np.percentile(array, 5)),
        "percentile_95": float(np.percentile(array, 95)),
        "twin_percentile": percentile,
        "twin_exceeds_mean": twin_mean > float(array.mean()),
        "twin_exceeds_95th_percentile": twin_mean > float(np.percentile(array, 95)),
        "metadata_hash": str(archive["metadata_hash"].item()),
        "embeddings_hash": expected_archive_hash,
    }, []


def _paired_case_rows(
    cases: Sequence[dict],
    answers: dict[str, dict],
    profile_texts: Sequence[str],
    profile_embedding: np.ndarray,
    embedder: TextEmbedder,
    baseline: dict[str, dict] | None,
) -> list[dict]:
    twin_embeddings = embedder.embed([[answers[case["case_id"]]["output"]] for case in cases])
    baseline_embeddings = (
        embedder.embed([[baseline[case["case_id"]]["output"]] for case in cases])
        if baseline
        else None
    )
    rows = []
    for index, (case, twin_embedding) in enumerate(zip(cases, twin_embeddings)):
        answer = answers[case["case_id"]]["output"]
        row = {
            "case_id": case["case_id"],
            "luar_1v5": cosine_similarity(profile_embedding, twin_embedding),
            **style_similarity(list(profile_texts), answer),
            **compute_rouge([case["reference"]], [answer]),
        }
        if baseline and baseline_embeddings is not None:
            baseline_text = baseline[case["case_id"]]["output"]
            row.update(
                {
                    "baseline_luar_1v5": cosine_similarity(
                        profile_embedding, baseline_embeddings[index]
                    ),
                    **{
                        f"baseline_{key}": value
                        for key, value in style_similarity(
                            list(profile_texts), baseline_text
                        ).items()
                    },
                    **{
                        f"baseline_{key}": value
                        for key, value in compute_rouge(
                            [case["reference"]], [baseline_text]
                        ).items()
                    },
                }
            )
        rows.append(row)
    return rows


def score_bundle(
    bundle: Path,
    answers_path: Path,
    output: Path,
    *,
    baseline_path: Path | None = None,
    embedder: TextEmbedder | None = None,
    cache_dir: Path | None = None,
) -> dict:
    manifest = validate_bundle(bundle, private=True)
    profiles = read_jsonl(bundle / "private/profile.jsonl")
    cases = sorted(read_jsonl(bundle / "private/references.jsonl"), key=lambda row: row["case_id"])
    case_ids = [case["case_id"] for case in cases]
    answers = validate_answers(answers_path, case_ids)
    baseline = validate_answers(baseline_path, case_ids) if baseline_path else None
    profiles_by_id = {row["document_id"]: row["text"] for row in profiles}
    profile_texts = [
        profiles_by_id[document_id]
        for document_id in manifest["selected_profile_ids"]
        if document_id in profiles_by_id
    ]
    if len(profile_texts) != 5:
        raise UserInputError(
            f"{bundle / 'manifest.json'}: selected profile IDs do not resolve to five documents"
        )
    embedder = embedder or LuarEmbedder()
    cache_dir = cache_dir or bundle.parent / ".personalbench" / "embedding-cache"
    corpus_hash = sha256_value(manifest["corpus_record_hashes"])
    profile_embedding = embed_cached(embedder, [profile_texts], corpus_hash, cache_dir)[0]

    complete = len(cases) // 5
    groups = [cases[index * 5 : (index + 1) * 5] for index in range(complete)]
    human_groups = [[case["reference"] for case in group] for group in groups]
    twin_groups = [
        [answers[case["case_id"]]["output"] for case in group] for group in groups
    ]
    human_embeddings = embed_cached(
        embedder, human_groups, f"{corpus_hash}:human", cache_dir
    )
    twin_embeddings = embed_cached(
        embedder,
        twin_groups,
        f"{corpus_hash}:answers:{sha256_file(answers_path)}",
        cache_dir,
    )
    baseline_embeddings = (
        embed_cached(
            embedder,
            [[baseline[case["case_id"]]["output"] for case in group] for group in groups],
            f"{corpus_hash}:baseline:{sha256_file(baseline_path)}",
            cache_dir,
        )
        if baseline and baseline_path
        else None
    )
    twin_group_scores: list[float] = []
    human_group_scores: list[float] = []
    baseline_group_scores: list[float] = []
    for index in range(complete):
        human_group_scores.append(cosine_similarity(profile_embedding, human_embeddings[index]))
        twin_group_scores.append(cosine_similarity(profile_embedding, twin_embeddings[index]))
        if baseline_embeddings is not None:
            baseline_group_scores.append(
                cosine_similarity(profile_embedding, baseline_embeddings[index])
            )

    if not twin_group_scores:
        raise UserInputError(f"{bundle}: at least five evaluation cases are required for 5v5 scoring")
    rows = _paired_case_rows(
        cases, answers, profile_texts, profile_embedding, embedder, baseline
    )
    twin_stats = _stats(twin_group_scores)
    human_stats = _stats(human_group_scores)
    twin_stats["group_scores"] = twin_group_scores
    human_stats["group_scores"] = human_group_scores
    twin_stats["bootstrap_95_ci"] = _bootstrap_ci(twin_group_scores, manifest["seed"])
    human_stats["bootstrap_95_ci"] = _bootstrap_ci(human_group_scores, manifest["seed"])
    twin_stats["excluded_incomplete_cases"] = len(cases) % 5
    calibration, warnings = _calibration(profile_embedding, float(twin_stats["mean"]))

    baseline_section: dict = {"available": False}
    if baseline:
        baseline_stats = _stats(baseline_group_scores)
        baseline_stats["group_scores"] = baseline_group_scores
        human_mean = float(human_stats["mean"])
        twin_mean = float(twin_stats["mean"])
        baseline_mean = float(baseline_stats["mean"])
        denominator = human_mean - baseline_mean
        baseline_section = {
            "available": True,
            "likeness": baseline_stats,
            "improvement": twin_mean - baseline_mean,
            "remaining_human_gap": human_mean - twin_mean,
            "gap_closed": (twin_mean - baseline_mean) / denominator
            if denominator > 0
            else None,
        }

    scores = {
        "schema_version": RUN_SCHEMA_VERSION,
        "primary_luar": twin_stats,
        "human_ceiling": human_stats,
        "cross_author_calibration": calibration,
        "baseline": baseline_section,
        "secondary_metrics": _aggregate_metrics(rows),
        "baseline_secondary_metrics": _aggregate_metrics(rows, "baseline_") if baseline else {},
        "warnings": warnings,
        "failures": [],
        "expected_ordering": "human ceiling > twin likeness > cross-author floor/base model",
        "reproducibility": {
            "bundle_manifest_hash": sha256_file(bundle / "manifest.json"),
            "bundle_schema_version": manifest["schema_version"],
            "prompt_model": manifest["prompt_model"],
            "prompt_template_version": manifest["prompt_template_version"],
            "seed": manifest["seed"],
            "luar": reproducibility_metadata()
            if isinstance(embedder, LuarEmbedder)
            else {"implementation": type(embedder).__name__},
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    answer_output = output / "answers.jsonl"
    if answers_path.resolve() != answer_output.resolve():
        write_jsonl(answer_output, [answers[case_id] for case_id in case_ids])
    write_jsonl(output / "case_scores.jsonl", rows)
    run_manifest = {
        "schema_version": RUN_SCHEMA_VERSION,
        "bundle_path": str(bundle.resolve()),
        "bundle_manifest_hash": sha256_file(bundle / "manifest.json"),
        "answers_hash": sha256_file(answer_output),
        "case_scores_hash": sha256_file(output / "case_scores.jsonl"),
        "baseline_answers_hash": sha256_file(baseline_path) if baseline_path else None,
        "scores": scores,
    }
    write_json(output / "run_manifest.json", run_manifest)
    write_json(output / "scores.json", scores)
    render_report(scores, rows, output / "report.md")
    return scores
