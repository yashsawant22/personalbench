from __future__ import annotations

from pathlib import Path

from personalbench.cli import main


def test_cli_returns_two_for_invalid_input(tmp_path: Path) -> None:
    assert main(["prompts", str(tmp_path / "missing.bundle"), "--output", "out.jsonl"]) == 2
