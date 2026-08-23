from __future__ import annotations

import numpy as np

from personalbench.metrics.luar import cosine_similarity, embedding_cache_key
from personalbench.scoring import _bootstrap_ci, _stats


def test_cosine_and_statistics() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert cosine_similarity(np.zeros(2), np.ones(2)) == 0.0
    assert _stats([1.0, 3.0]) == {
        "mean": 2.0,
        "std": 1.0,
        "min": 1.0,
        "max": 3.0,
        "count": 2,
    }
    assert _bootstrap_ci([1.0], 42) is None
    assert _bootstrap_ci([1.0, 3.0], 42) == _bootstrap_ci([1.0, 3.0], 42)


def test_embedding_cache_invalidates_on_corpus_hash() -> None:
    groups = [["one", "two"]]
    assert embedding_cache_key(groups, "first") != embedding_cache_key(groups, "second")
