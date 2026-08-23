from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from personalbench.preparation import prepare_bundle


class HashEmbedder:
    def embed(self, text_groups: Sequence[Sequence[str]]) -> np.ndarray:
        rows = []
        for group in text_groups:
            vector = np.zeros(512)
            for text in group:
                for word in text.lower().split():
                    digest = hashlib.sha256(word.encode()).digest()
                    vector[int.from_bytes(digest[:2], "big") % 512] += 1
            rows.append(vector)
        return np.vstack(rows)


def make_corpus(path: Path, count: int = 5) -> Path:
    for split in ("profile", "reference"):
        directory = path / split
        directory.mkdir(parents=True)
        for index in range(count):
            (directory / f"{split}-{index:02d}.txt").write_text(
                f"This is {split} document number {index}. It contains enough ordinary words "
                "to exercise deterministic validation and scoring without any private material.",
                encoding="utf-8",
            )
    return path


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    corpus = make_corpus(tmp_path / "corpus")
    output = tmp_path / "person.bundle"
    prepare_bundle(corpus, output, summarizer=lambda text: "a deterministic fixture topic")
    return output
