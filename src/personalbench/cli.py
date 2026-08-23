"""Command-line interface for local-first twin style evaluation."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from personalbench.inference import run_endpoint
from personalbench.preparation import export_prompts, prepare_bundle
from personalbench.reporting import regenerate_report
from personalbench.schemas import UserInputError
from personalbench.scoring import score_bundle


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personalbench",
        description="Evaluate a configured digital twin against private writing style.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="freeze a private evaluation bundle")
    prepare.add_argument("corpus", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)

    prompts = subparsers.add_parser("prompts", help="export prompt-only JSONL")
    prompts.add_argument("bundle", type=Path)
    prompts.add_argument("--output", type=Path, required=True)

    run = subparsers.add_parser("run", help="send frozen prompts to a twin endpoint")
    run.add_argument("bundle", type=Path)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)

    score = subparsers.add_parser("score", help="score a complete offline answer set")
    score.add_argument("bundle", type=Path)
    score.add_argument("--answers", type=Path, required=True)
    score.add_argument("--baseline-answers", type=Path)
    score.add_argument("--output", type=Path, required=True)

    report = subparsers.add_parser("report", help="regenerate report files without inference")
    report.add_argument("run_dir", type=Path)

    subparsers.add_parser(
        "verify-install", help="run the bundled synthetic offline workflow"
    )
    return parser


class _SyntheticEmbedder:
    def embed(self, text_groups: Sequence[Sequence[str]]) -> np.ndarray:
        rows = []
        for group in text_groups:
            vector = np.zeros(512, dtype=np.float64)
            for text in group:
                for word in text.lower().split():
                    digest = hashlib.sha256(word.encode()).digest()
                    vector[int.from_bytes(digest[:2], "big") % len(vector)] += 1
            rows.append(vector)
        return np.vstack(rows)


def _verify_install() -> None:
    fixture = Path(__file__).with_name("fixtures")
    temporary = Path(tempfile.mkdtemp(prefix="personalbench-verify-"))
    try:
        bundle = temporary / "synthetic.bundle"

        def summary(text: str) -> str:
            return "a synthetic everyday observation used to verify the evaluation pipeline"

        prepare_bundle(fixture / "corpus", bundle, summarizer=summary)
        run_dir = temporary / "run"
        score_bundle(
            bundle,
            fixture / "answers.jsonl",
            run_dir,
            baseline_path=fixture / "baseline-answers.jsonl",
            embedder=_SyntheticEmbedder(),
            cache_dir=temporary / "cache",
        )
        regenerate_report(run_dir)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            messages = prepare_bundle(args.corpus, args.output, seed=args.seed)
            for message in messages:
                print(f"warning: {message}", file=sys.stderr)
            print(args.output)
        elif args.command == "prompts":
            export_prompts(args.bundle, args.output)
            print(args.output)
        elif args.command == "run":
            run_endpoint(args.bundle, args.config, args.output)
            print(args.output / "answers.jsonl")
        elif args.command == "score":
            score_bundle(
                args.bundle,
                args.answers,
                args.output,
                baseline_path=args.baseline_answers,
            )
            print(args.output / "report.md")
        elif args.command == "report":
            regenerate_report(args.run_dir)
            print(args.run_dir / "report.md")
        elif args.command == "verify-install":
            _verify_install()
            print("PersonalBench installation verified.")
        return 0
    except UserInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, BrokenPipeError):
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
