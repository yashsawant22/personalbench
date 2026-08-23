"""Semantic similarity metrics for PersonalBench.

Measures content-level similarity between reference and generated text
using BERTScore, ROUGE, and embedding-based methods.
"""

from __future__ import annotations

def compute_bertscore(
    references: list[str],
    candidates: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
) -> dict[str, float]:
    """Compute BERTScore between reference and candidate texts.

    Args:
        references: Reference texts.
        candidates: Generated/candidate texts.
        model_type: Model to use for BERTScore.

    Returns:
        Dict with precision, recall, f1 averages.
    """
    from bert_score import score as bert_score

    precision, recall, f1 = bert_score(
        candidates, references, model_type=model_type, verbose=False
    )
    return {
        "bertscore_precision": precision.mean().item(),
        "bertscore_recall": recall.mean().item(),
        "bertscore_f1": f1.mean().item(),
    }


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
