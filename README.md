# PersonalBench

PersonalBench is a local-first benchmark for comparing an already configured digital twin with a
consenting person's writing style. It freezes neutral prompts from held-out writing, scores twin
answers with LUAR, and places the result beside a genuine-human ceiling, a 50-author cross-author
distribution, and an optional non-personalized model baseline.

Version 1 evaluates writing style only. It does not train a twin, enforce consent, detect data
leakage, or measure memory and preferences.

## Install and verify

Python 3.10–3.12 is supported.

```bash
git clone https://github.com/yashsawant22/personalbench.git
cd personalbench
python -m venv .venv
.venv/bin/pip install -e '.[eval]'
.venv/bin/personalbench verify-install
```

`verify-install` runs preparation, offline scoring, baseline comparison, and report regeneration
against bundled synthetic data. It does not use the network or load a model checkpoint. `uv.lock`
contains the exact development environment.

## Prepare private writing

Keep private writing outside the repository or under its ignored `data/` directory. Create a flat
corpus with at least five UTF-8 files in each split:

```text
maya-writing/
├── profile/
│   ├── email-001.txt
│   └── ...
└── reference/
    ├── journal-001.txt
    └── ...
```

Folder inputs use each filename stem as its document ID. Stems must be unique across both splits;
for example, do not place `writing-001.txt` in both `profile/` and `reference/`.

Then freeze it:

```bash
personalbench prepare maya-writing --output maya.bundle
personalbench prompts maya.bundle --output prompts.jsonl
```

Preparation downloads `meta-llama/Llama-3.2-3B-Instruct` on first use. Accept the model's access
terms on Hugging Face and authenticate locally with `hf auth login` before preparing a bundle. The
command reports whether generation uses CUDA, Apple MPS, or CPU; CPU preparation can take several
minutes. `maya.bundle/private/` contains the writing and should remain private. `prompts.jsonl`
contains only case IDs and neutral topic prompts, so the same bundle can evaluate multiple twin
versions.

Canonical JSONL input is also accepted:

```json
{"document_id":"email-001","split":"profile","text":"...","created_at":"2026-01-05"}
```

## Obtain twin answers

Answers can be collected elsewhere and saved as JSONL:

```json
{"case_id":"case_0001","output":"Twin response..."}
```

Include every exported case exactly once. Case IDs must match `prompts.jsonl`, outputs must be
non-empty strings, and each JSON object must occupy one line. Encode paragraph breaks as `\n`.

Or call an OpenAI-compatible endpoint with a YAML file:

```yaml
base_url: http://localhost:8000/v1
model: maya-twin-v3
api_key_env: TWIN_API_KEY
temperature: 0.7
top_p: 1.0
max_tokens: 512
timeout_seconds: 120
max_retries: 3
seed: 42
```

```bash
personalbench run maya.bundle --config model.yaml --output runs/maya-v3
```

Only frozen prompts are sent. Profile and held-out reference text are never added to endpoint
requests. Completed answers are checkpointed and matching interrupted runs resume by case ID.

## Score and report

```bash
personalbench score maya.bundle \
  --answers twin-answers.jsonl \
  --baseline-answers base-answers.jsonl \
  --output runs/maya-v3

personalbench report runs/maya-v3
```

The first real score downloads pinned LUAR files if they are not already in the Hugging Face cache.
After that, scoring works offline. The run directory contains canonical answers, per-case scores,
structured scores, a reproducibility manifest, and `report.md`. The `report` command validates
artifact hashes and rebuilds the two report files without inference or embedding computation.

LUAR 5v5 is primary. LUAR 1v5, function words, punctuation, sentence length, vocabulary richness,
and ROUGE are diagnostics; ROUGE is content overlap, not style likeness.

The headline comparisons use the same frozen five-document profile embedding:

- Twin likeness compares it with one embedding of five twin answers.
- Human ceiling compares it with one embedding of five held-out writings by the same person.
- Cross-author calibration compares it with 50 precomputed embeddings, each built from five
  documents by an unrelated Blog Authorship Corpus author. Raw calibration writing is not packaged.

## Paper and citation

PersonalBench accompanies [Theory-Grounded Evaluation Exposes the Authorship Gap in LLM
Personalization](https://arxiv.org/abs/2604.26460), accepted at the 1st Workshop on Combining
Theory and Benchmarks at ICML 2026.

```bibtex
@article{sawant2026theory,
  title={Theory-Grounded Evaluation Exposes the Authorship Gap in LLM Personalization},
  author={Sawant, Yash Ganpat},
  journal={arXiv preprint arXiv:2604.26460},
  year={2026}
}
```

## License

PersonalBench source code is available under the [MIT License](LICENSE). Models, checkpoints, and
datasets retain their respective upstream terms.
