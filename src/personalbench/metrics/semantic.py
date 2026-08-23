"""ROUGE content-overlap diagnostics for PersonalBench."""

from __future__ import annotations

def compute_rouge(references: list[str], candidates: list[str]) -> dict[str, float]:
    """Compute ROUGE scores between reference and candidate texts.

    Args:
        references: Reference texts.
        candidates: Generated/candidate texts.

    Returns:
        Dict with ROUGE-1, ROUGE-2, ROUGE-L f-measure averages.
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for ref, cand in zip(references, candidates):
        result = scorer.score(ref, cand)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    return {k: sum(v) / len(v) if v else 0.0 for k, v in scores.items()}
