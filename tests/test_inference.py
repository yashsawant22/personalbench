from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from personalbench.inference import run_endpoint
from personalbench.schemas import UserInputError, read_json, read_jsonl


class FakeCompletions:
    def __init__(self, calls: list[dict], failures: list[Exception] | None = None) -> None:
        self.calls = calls
        self.failures = failures or []

    def create(self, **request):
        self.calls.append(request)
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(
            id="response-1",
            choices=[SimpleNamespace(message=SimpleNamespace(content="A twin answer."))],
            usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 8}),
        )


class FakeClient:
    def __init__(self, completions: FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


class StatusError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _config(path: Path) -> Path:
    path.write_text(
        "base_url: http://localhost:8000/v1\n"
        "model: test-twin\n"
        "temperature: 0.7\n"
        "max_retries: 3\n"
        "seed: 42\n",
        encoding="utf-8",
    )
    return path


def test_endpoint_sends_only_public_prompt(bundle: Path, tmp_path: Path) -> None:
    calls: list[dict] = []
    client = FakeClient(FakeCompletions(calls))
    run_endpoint(
        bundle,
        _config(tmp_path / "model.yaml"),
        tmp_path / "run",
        client_factory=lambda **kwargs: client,
    )
    private = (bundle / "private/profile.jsonl").read_text(encoding="utf-8")
    reference = read_jsonl(bundle / "private/references.jsonl")[0]["reference"]
    payload = str(calls)
    assert reference not in payload
    assert private not in payload
    assert all(call["messages"][0]["role"] == "user" for call in calls)
    assert len(read_jsonl(tmp_path / "run/answers.jsonl")) == 5


def test_transient_retry_and_unsupported_seed(bundle: Path, tmp_path: Path) -> None:
    calls: list[dict] = []
    completions = FakeCompletions(
        calls,
        [StatusError("server error", 500), StatusError("seed is unsupported", 400)],
    )
    client = FakeClient(completions)
    sleeps: list[float] = []
    run_endpoint(
        bundle,
        _config(tmp_path / "model.yaml"),
        tmp_path / "run",
        client_factory=lambda **kwargs: client,
        sleep=sleeps.append,
    )
    assert sleeps == [1]
    assert "seed" in calls[0]
    assert "seed" in calls[1]
    assert "seed" not in calls[2]
    assert read_jsonl(tmp_path / "run/answers.jsonl")[0]["seed_supported"] is False


def test_non_retryable_failure_checkpoints_partial(bundle: Path, tmp_path: Path) -> None:
    calls: list[dict] = []
    client = FakeClient(FakeCompletions(calls, [StatusError("unauthorized", 401)]))
    with pytest.raises(RuntimeError, match="endpoint request failed"):
        run_endpoint(
            bundle,
            _config(tmp_path / "model.yaml"),
            tmp_path / "run",
            client_factory=lambda **kwargs: client,
        )
    assert read_json(tmp_path / "run/run_manifest.json")["status"] == "failed"
    assert not (tmp_path / "run/answers.jsonl").exists()


def test_resume_rejects_changed_config(bundle: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    config = _config(tmp_path / "model.yaml")
    client = FakeClient(FakeCompletions([], [StatusError("server error", 500)] * 4))
    with pytest.raises(RuntimeError):
        run_endpoint(
            bundle,
            config,
            run,
            client_factory=lambda **kwargs: client,
            sleep=lambda seconds: None,
        )
    (run / "answers.partial.jsonl").write_text(
        '{"case_id":"case_0001","output":"done"}\n', encoding="utf-8"
    )
    config.write_text(
        "base_url: http://localhost:8000/v1\nmodel: changed\n", encoding="utf-8"
    )
    with pytest.raises(UserInputError, match="configuration changed"):
        run_endpoint(bundle, config, run, client_factory=lambda **kwargs: client)
