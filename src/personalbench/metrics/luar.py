"""Pinned LUAR loading, embedding, cosine scoring, and local caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


LUAR_MODEL_ID = "rrivera1849/LUAR-MUD"
LUAR_MODEL_REVISION = "f1db50251805ed69b43cf4f72ea2f0e231f36a1c"
BACKBONE_MODEL_ID = "sentence-transformers/paraphrase-distilroberta-base-v1"
BACKBONE_REVISION = "c570d47526afcfeade77225f0ce1f1f2e7090a06"
TOKENIZER_REVISION = BACKBONE_REVISION
MAX_TOKENS = 256
MAX_DOCUMENTS = 5


class TextEmbedder(Protocol):
    def embed(self, text_groups: Sequence[Sequence[str]]) -> np.ndarray: ...


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return 0.0
    return float(np.dot(first, second) / denominator)


class LuarEmbedder:
    """Load the exact research checkpoint and embed up to five documents per episode."""

    def __init__(self) -> None:
        import torch
        import torch.nn as nn
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, RobertaModel

        class Model(nn.Module):
            def __init__(self, backbone: nn.Module) -> None:
                super().__init__()
                self.transformer = backbone
                self.linear = nn.Linear(backbone.config.hidden_size, 512)

            def forward(self, input_ids, attention_mask):
                batch, documents, length = input_ids.shape
                ids = input_ids.reshape(batch * documents, length)
                mask = attention_mask.reshape(batch * documents, length)
                output = self.transformer(input_ids=ids, attention_mask=mask, return_dict=True)
                expanded = mask.unsqueeze(-1).expand_as(output.last_hidden_state).float()
                comments = (output.last_hidden_state * expanded).sum(1) / expanded.sum(1).clamp(
                    min=1e-9
                )
                comments = comments.reshape(batch, documents, -1)
                scores = torch.bmm(comments, comments.transpose(1, 2)) / comments.shape[-1] ** 0.5
                attended = torch.bmm(torch.softmax(scores, dim=-1), comments)
                return self.linear(attended.max(dim=1).values)

        backbone = RobertaModel.from_pretrained(
            BACKBONE_MODEL_ID, revision=BACKBONE_REVISION, use_safetensors=False
        )
        model = Model(backbone)
        checkpoint = hf_hub_download(
            LUAR_MODEL_ID, "model.safetensors", revision=LUAR_MODEL_REVISION
        )
        state = load_file(checkpoint)
        model.linear.weight.data = state["linear.weight"]
        model.linear.bias.data = state["linear.bias"]
        backbone_state = {
            key.removeprefix("transformer."): value
            for key, value in state.items()
            if key.startswith("transformer.")
        }
        model.transformer.load_state_dict(backbone_state, strict=False)
        model.eval()
        self._model = model
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            BACKBONE_MODEL_ID, revision=TOKENIZER_REVISION
        )

    def embed(self, text_groups: Sequence[Sequence[str]]) -> np.ndarray:
        embeddings = []
        for group in text_groups:
            if not group or len(group) > MAX_DOCUMENTS:
                raise ValueError(f"LUAR episodes require 1–{MAX_DOCUMENTS} documents")
            inputs = self._tokenizer(
                list(group),
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            with self._torch.no_grad():
                embedding = self._model(
                    inputs["input_ids"].unsqueeze(0), inputs["attention_mask"].unsqueeze(0)
                )
            embeddings.append(embedding.cpu().numpy()[0])
        return np.vstack(embeddings)


def embedding_cache_key(text_groups: Sequence[Sequence[str]], corpus_hash: str) -> str:
    payload = {
        "checkpoint_revision": LUAR_MODEL_REVISION,
        "backbone_revision": BACKBONE_REVISION,
        "corpus_hash": corpus_hash,
        "groups": text_groups,
        "max_tokens": MAX_TOKENS,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def embed_cached(
    embedder: TextEmbedder,
    text_groups: Sequence[Sequence[str]],
    corpus_hash: str,
    cache_dir: Path,
) -> np.ndarray:
    key = embedding_cache_key(text_groups, corpus_hash)
    path = cache_dir / f"{key}.npy"
    if path.is_file():
        return np.load(path, allow_pickle=False)
    result = embedder.embed(text_groups)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, result, allow_pickle=False)
    temporary.replace(path)
    return result


def reproducibility_metadata() -> dict[str, object]:
    import torch
    import transformers

    return {
        "checkpoint": {"id": LUAR_MODEL_ID, "revision": LUAR_MODEL_REVISION},
        "backbone": {"id": BACKBONE_MODEL_ID, "revision": BACKBONE_REVISION},
        "tokenizer_revision": TOKENIZER_REVISION,
        "max_tokens": MAX_TOKENS,
        "max_documents": MAX_DOCUMENTS,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
