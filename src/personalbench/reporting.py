"""Markdown report rendering and inference-free artifact regeneration."""

from __future__ import annotations

import json
from pathlib import Path

from personalbench.schemas import (
    UserInputError,
    read_json,
    read_jsonl,
    sha256_file,
    write_bytes_atomic,
    write_json,
)


def _number(value: object, digits: int = 4) -> str:
    return "unavailable" if value is None else f"{float(value):.{digits}f}"


def render_report(scores: dict, cases: list[dict], output: Path) -> None:
    primary = scores["primary_luar"]
    human = scores["human_ceiling"]
    calibration = scores["cross_author_calibration"]
    baseline = scores["baseline"]
    lines = [
        "# PersonalBench style report",
        "",
        "## Primary comparison",
        "",
        f"- Twin LUAR likeness (5v5): **{_number(primary['mean'])}**",
        f"- Human ceiling (5v5): **{_number(human['mean'])}**",
    ]
    if calibration.get("available"):
        lines.append(f"- Cross-author mean: **{_number(calibration['mean'])}**")
        lines.append(
            f"- Cross-author 5th–95th percentile: {_number(calibration['percentile_5'])}–"
            f"{_number(calibration['percentile_95'])}"
        )
        lines.append(f"- Twin percentile among unrelated authors: {calibration['twin_percentile']:.1f}%")
    else:
        lines.append("- Cross-author floor: unavailable (calibration artifact not installed)")
    if baseline.get("available"):
        lines.extend(
            [
                f"- Base-model likeness: **{_number(baseline['likeness']['mean'])}**",
                f"- Improvement over base model: {_number(baseline['improvement'])}",
                f"- Remaining human gap: {_number(baseline['remaining_human_gap'])}",
                f"- Human gap closed: {_number(baseline['gap_closed'] * 100, 1)}%"
                if baseline["gap_closed"] is not None
                else "- Human gap closed: unavailable (non-positive denominator)",
            ]
        )
    lines.extend(
        [
            "",
            "The expected ordering is descriptive, not a pass criterion: "
            f"`{scores['expected_ordering']}`.",
            "",
            "## 5v5 distribution",
            "",
            f"The score uses {primary['count']} complete group(s). Mean {_number(primary['mean'])}, "
            f"standard deviation {_number(primary['std'])}, minimum {_number(primary['min'])}, "
            f"and maximum {_number(primary['max'])}. "
            f"{primary['excluded_incomplete_cases']} case(s) were excluded from 5v5 only.",
            "",
            "Bootstrap 95% confidence interval: "
            + (
                f"{_number(primary['bootstrap_95_ci'][0])}–"
                f"{_number(primary['bootstrap_95_ci'][1])}"
                if primary["bootstrap_95_ci"]
                else "unavailable (fewer than two complete groups)"
            )
            + ".",
            "",
            "## Secondary diagnostics",
            "",
            "| Metric | Mean | Std. dev. |",
            "|---|---:|---:|",
        ]
    )
    for name, summary in scores["secondary_metrics"].items():
        lines.append(f"| {name} | {_number(summary['mean'])} | {_number(summary['std'])} |")
    lines.extend(
        [
            "",
            "## Per-case diagnostics",
            "",
            "| Case | LUAR 1v5 | Function words | Punctuation | Sentence Δ | Vocabulary Δ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for case in cases:
        lines.append(
            f"| {case['case_id']} | {_number(case['luar_1v5'])} | "
            f"{_number(case['function_word_cosine'])} | {_number(case['punctuation_cosine'])} | "
            f"{_number(case['sentence_length_diff'])} | "
            f"{_number(case['vocabulary_richness_diff'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "LUAR similarity is the primary writing-style measure. Function-word, punctuation, "
            "sentence-length, and vocabulary statistics are diagnostics. ROUGE measures content "
            "overlap only and is not treated as style likeness. Results do not establish consent, "
            "detect training-data leakage, or evaluate memory, factual knowledge, or preferences.",
            "",
            "## Reproducibility metadata",
            "",
            "```json",
            json.dumps(scores["reproducibility"], indent=2, sort_keys=True),
            "```",
        ]
    )
    if scores["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in scores["warnings"])
    write_bytes_atomic(output, ("\n".join(lines) + "\n").encode())


def regenerate_report(run_dir: Path) -> None:
    manifest_path = run_dir / "run_manifest.json"
    manifest = read_json(manifest_path)
    for name, field in (
        ("answers.jsonl", "answers_hash"),
        ("case_scores.jsonl", "case_scores_hash"),
    ):
        path = run_dir / name
        actual = sha256_file(path) if path.is_file() else None
        if actual != manifest.get(field):
            raise UserInputError(f"{path}: hash mismatch; restore the original run artifact")
    scores = manifest.get("scores")
    if not isinstance(scores, dict):
        raise UserInputError(f"{manifest_path}: missing structured field 'scores'")
    cases = read_jsonl(run_dir / "case_scores.jsonl")
    write_json(run_dir / "scores.json", scores)
    render_report(scores, cases, run_dir / "report.md")
