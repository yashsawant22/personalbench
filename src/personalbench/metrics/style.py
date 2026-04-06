"""Style fidelity metrics for PersonalBench.

Measures how well generated text matches an author's writing style
using surface-level and distributional features.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np


def avg_sentence_length(text: str) -> float:
    """Average number of words per sentence."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0.0
    return np.mean([len(s.split()) for s in sentences])


def vocabulary_richness(text: str) -> float:
    """Type-token ratio (unique words / total words)."""
    words = text.lower().split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def punctuation_distribution(text: str) -> dict[str, float]:
    """Normalized frequency of common punctuation marks."""
    total = len(text) or 1
    puncts = ".,;:!?-()\"'"
    return {p: text.count(p) / total for p in puncts}


def function_word_distribution(text: str) -> dict[str, float]:
    """Distribution of function words (style markers)."""
    function_words = [
        "the", "a", "an", "is", "was", "are", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "can", "shall", "must",
        "i", "you", "he", "she", "it", "we", "they", "me", "him",
        "her", "us", "them", "my", "your", "his", "its", "our", "their",
        "this", "that", "these", "those", "and", "but", "or", "nor",
        "not", "so", "yet", "if", "then", "than", "when", "while",
        "of", "in", "to", "for", "with", "on", "at", "from", "by",
        "about", "into", "through", "during", "before", "after",
        "above", "below", "between", "under", "again", "further",
    ]
    words = text.lower().split()
    total = len(words) or 1
    counts = Counter(words)
    return {w: counts.get(w, 0) / total for w in function_words}


def style_similarity(reference_texts: list[str], generated_text: str) -> dict[str, float]:
    """Compute style similarity between reference texts and generated text.

    Returns a dict of stylometric similarity scores.
    """
    # Compute reference profile
    ref_combined = " ".join(reference_texts)
    ref_sent_len = avg_sentence_length(ref_combined)
    ref_vocab = vocabulary_richness(ref_combined)
    ref_punct = punctuation_distribution(ref_combined)
    ref_func = function_word_distribution(ref_combined)

    # Compute generated profile
    gen_sent_len = avg_sentence_length(generated_text)
    gen_vocab = vocabulary_richness(generated_text)
    gen_punct = punctuation_distribution(generated_text)
    gen_func = function_word_distribution(generated_text)

    # Cosine similarity for distributions
    def cosine_sim(d1: dict[str, float], d2: dict[str, float]) -> float:
        keys = set(d1) | set(d2)
        v1 = np.array([d1.get(k, 0) for k in keys])
        v2 = np.array([d2.get(k, 0) for k in keys])
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom == 0:
            return 0.0
        return float(np.dot(v1, v2) / denom)

    return {
        "sentence_length_diff": abs(ref_sent_len - gen_sent_len),
        "vocabulary_richness_diff": abs(ref_vocab - gen_vocab),
        "punctuation_cosine": cosine_sim(ref_punct, gen_punct),
        "function_word_cosine": cosine_sim(ref_func, gen_func),
    }
