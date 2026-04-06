"""Evaluation runner for PersonalBench.

Orchestrates the full evaluation pipeline: load data, run methods,
compute metrics, and aggregate results.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm


@dataclass
class EvalConfig:
    """Configuration for an evaluation run."""

    methods: list[str] = field(default_factory=lambda: [
        "zero_shot", "few_shot", "system_prompt", "rag"
    ])
    models: list[str] = field(default_factory=lambda: ["gpt-4o"])
    providers: list[str] = field(default_factory=lambda: ["openai"])
    num_authors: int = 50
    num_prompts_per_author: int = 10
    num_shots: int = 5
    output_dir: Path = Path("results")


@dataclass
class EvalResult:
    """Result of a single evaluation instance."""

    author_id: str
    method: str
    model: str
    prompt: str
    generated_text: str
    metrics: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


def run_evaluation(config: EvalConfig) -> list[EvalResult]:
    """Run the full PersonalBench evaluation pipeline.

    Args:
        config: Evaluation configuration.

    Returns:
        List of EvalResult objects.
    """
    results = []
    config.output_dir.mkdir(parents=True, exist_ok=True)

    # TODO: implement full pipeline
    # 1. Load author datasets
    # 2. For each author, generate test prompts
    # 3. For each method × model combination:
    #    a. Generate personalized response
    #    b. Compute style metrics
    #    c. Compute semantic metrics
    #    d. Run LLM-as-judge evaluation
    # 4. Aggregate and save results

    return results


def save_results(results: list[EvalResult], output_path: Path) -> None:
    """Save evaluation results to JSONL file."""
    with open(output_path, "w") as f:
        for result in results:
            f.write(json.dumps({
                "author_id": result.author_id,
                "method": result.method,
                "model": result.model,
                "prompt": result.prompt,
                "generated_text": result.generated_text,
                "metrics": result.metrics,
                "timestamp": result.timestamp,
            }) + "\n")


def load_results(path: Path) -> list[EvalResult]:
    """Load evaluation results from JSONL file."""
    results = []
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            results.append(EvalResult(**data))
    return results
