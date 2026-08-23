"""Execute frozen prompts against an OpenAI-compatible chat endpoint."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from personalbench.preparation import validate_bundle
from personalbench.schemas import (
    UserInputError,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    model: str
    api_key_env: str | None = None
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 512
    timeout_seconds: float = 120
    max_retries: int = 3
    seed: int | None = 42


def load_model_config(path: Path) -> ModelConfig:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("run requires PyYAML; install personalbench[eval]") from exc
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise UserInputError(f"{path}: model configuration does not exist") from exc
    except yaml.YAMLError as exc:
        raise UserInputError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(value, dict):
        raise UserInputError(f"{path}: expected a YAML mapping")
    unknown = set(value) - set(ModelConfig.__dataclass_fields__)
    if unknown:
        raise UserInputError(f"{path}: unknown field '{sorted(unknown)[0]}'")
    for required in ("base_url", "model"):
        if not isinstance(value.get(required), str) or not value[required].strip():
            raise UserInputError(f"{path}: field '{required}' must be a non-empty string")
    if value.get("api_key_env") is not None and not isinstance(value["api_key_env"], str):
        raise UserInputError(f"{path}: field 'api_key_env' must be a string")
    for field in ("temperature", "top_p", "timeout_seconds"):
        if field in value and (
            isinstance(value[field], bool) or not isinstance(value[field], (int, float))
        ):
            raise UserInputError(f"{path}: field '{field}' must be a number")
    for field in ("max_tokens", "max_retries", "seed"):
        if field in value and value[field] is not None and (
            isinstance(value[field], bool) or not isinstance(value[field], int)
        ):
            raise UserInputError(f"{path}: field '{field}' must be an integer")
    try:
        config = ModelConfig(**value)
    except TypeError as exc:
        raise UserInputError(f"{path}: invalid configuration: {exc}") from exc
    if config.max_retries < 0:
        raise UserInputError(f"{path}: field 'max_retries' must be non-negative")
    if config.max_tokens < 1 or config.timeout_seconds <= 0:
        raise UserInputError(f"{path}: token and timeout limits must be positive")
    return config


def config_hash(config: ModelConfig) -> str:
    return sha256_value(asdict(config))


def _response_record(
    case_id: str,
    response,
    latency: float,
    seed_supported: bool,
    attempt_errors: list[dict],
) -> dict:
    try:
        output = response.choices[0].message.content
    except (AttributeError, IndexError) as exc:
        raise RuntimeError(f"case {case_id}: endpoint returned a malformed response") from exc
    if not isinstance(output, str) or not output.strip():
        raise RuntimeError(f"case {case_id}: endpoint returned an empty response")
    usage = getattr(response, "usage", None)
    usage_value = usage.model_dump() if hasattr(usage, "model_dump") else None
    return {
        "case_id": case_id,
        "output": output.strip(),
        "response_id": getattr(response, "id", None),
        "usage": usage_value,
        "latency_seconds": latency,
        "seed_supported": seed_supported,
        "retry_count": len(attempt_errors),
        "attempt_errors": attempt_errors,
    }


def run_endpoint(
    bundle: Path,
    config_path: Path,
    output: Path,
    *,
    client_factory: Callable[..., object] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    manifest = validate_bundle(bundle, private=False)
    prompts = read_jsonl(bundle / "prompts.jsonl")
    config = load_model_config(config_path)
    output.mkdir(parents=True, exist_ok=True)
    partial_path = output / "answers.partial.jsonl"
    final_path = output / "answers.jsonl"
    run_manifest_path = output / "run_manifest.json"
    identity = {
        "bundle_manifest_hash": sha256_file(bundle / "manifest.json"),
        "bundle_prompts_hash": manifest["files"]["prompts.jsonl"],
        "config_hash": config_hash(config),
    }

    completed: dict[str, dict] = {}
    if partial_path.exists():
        if not run_manifest_path.exists():
            raise UserInputError(f"{partial_path}: cannot resume without run_manifest.json")
        previous = read_json(run_manifest_path)
        if any(previous.get(key) != value for key, value in identity.items()):
            raise UserInputError(
                f"{partial_path}: bundle or model configuration changed; use a new run directory"
            )
        completed = {record["case_id"]: record for record in read_jsonl(partial_path)}
    elif final_path.exists():
        raise UserInputError(f"{final_path}: run is already complete; choose a new output directory")
    else:
        write_json(run_manifest_path, {**identity, "config": asdict(config), "status": "running"})

    api_key = os.environ.get(config.api_key_env) if config.api_key_env else None
    if config.api_key_env and not api_key:
        raise UserInputError(
            f"{config_path}: environment variable '{config.api_key_env}' is not set"
        )
    if client_factory is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("run requires openai; install personalbench[eval]") from exc
        client_factory = OpenAI
    client = client_factory(base_url=config.base_url, api_key=api_key or "not-required")

    try:
        from openai import APIConnectionError, APITimeoutError, RateLimitError

        transient = (APIConnectionError, APITimeoutError, RateLimitError)
    except ImportError:
        transient = ()

    server_seed_supported = config.seed is not None
    for prompt in prompts:
        case_id = prompt.get("case_id")
        if case_id in completed:
            continue
        seed_supported = server_seed_supported
        retries = 0
        attempt_errors: list[dict] = []
        while True:
            request = {
                "model": config.model,
                "messages": [{"role": "user", "content": prompt["prompt"]}],
                "temperature": config.temperature,
                "top_p": config.top_p,
                "max_tokens": config.max_tokens,
                "timeout": config.timeout_seconds,
            }
            if seed_supported:
                request["seed"] = config.seed
            started = time.monotonic()
            try:
                response = client.chat.completions.create(**request)
                record = _response_record(
                    case_id,
                    response,
                    time.monotonic() - started,
                    seed_supported,
                    attempt_errors,
                )
                completed[case_id] = record
                write_jsonl(partial_path, completed.values())
                break
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                message = str(exc).lower()
                if seed_supported and status == 400 and "seed" in message:
                    attempt_errors.append({"type": type(exc).__name__, "status_code": status})
                    seed_supported = False
                    server_seed_supported = False
                    continue
                retryable = isinstance(exc, transient) or status == 429 or (
                    isinstance(status, int) and status >= 500
                )
                if not retryable or retries >= config.max_retries:
                    write_json(
                        run_manifest_path,
                        {
                            **identity,
                            "config": asdict(config),
                            "status": "failed",
                            "error": {"case_id": case_id, "type": type(exc).__name__},
                        },
                    )
                    raise RuntimeError(f"case {case_id}: endpoint request failed: {exc}") from exc
                attempt_errors.append({"type": type(exc).__name__, "status_code": status})
                sleep(2**retries)
                retries += 1

    partial_path.replace(final_path)
    write_json(
        run_manifest_path,
        {
            **identity,
            "config": asdict(config),
            "status": "complete",
            "answers_hash": sha256_file(final_path),
            "case_count": len(completed),
        },
    )
