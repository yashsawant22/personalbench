# PersonalBench

A multi-dimensional benchmark for evaluating LLM personalization methods.

## Project Structure

```
personalbench/
├── data/           # Curated datasets (public author corpora)
├── scripts/        # Data collection, cleaning, preprocessing
├── evaluation/     # Metrics, evaluation pipelines
├── paper/          # NeurIPS 2026 paper (LaTeX)
├── results/        # Experiment outputs
└── docs/           # Design docs, notes
```

## Overview

PersonalBench evaluates how well different LLM personalization approaches adapt to individual users across multiple dimensions:
- **Style fidelity** — does the model match the user's writing style?
- **Knowledge retention** — does it remember user-specific facts and context?
- **Preference consistency** — are responses aligned with stated preferences?
- **Temporal stability** — does personalization hold over time?

## Methods Evaluated

Inference-time personalization methods (no fine-tuning):
- Zero-shot prompting
- Few-shot in-context learning
- Retrieval-augmented personalization
- System prompt conditioning
- Steering vectors

## Status

In development — targeting NeurIPS 2026 Evaluations & Datasets Track (deadline May 6, 2026).
