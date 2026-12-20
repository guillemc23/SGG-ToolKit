import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from typer.testing import CliRunner

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "check_commit_msg.py"


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_commit_msg", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


@pytest.mark.parametrize(
    "header",
    [
        "feat: add rotated box iou",
        "chore: move upstream toolkit code to legacy/",
        "dev: add mypy type checking",
        "fix: x",
        "Merge branch 'feat/x'",
        'Revert "feat: add thing"',
        "fixup! feat: add thing",
    ],
)
def test_valid_headers(header: str) -> None:
    assert checker.validate_header(header) is None


@pytest.mark.parametrize(
    "header",
    [
        "",
        "Added stuff.",
        "feat: Add stuff",
        "feat: add stuff.",
        "feature: add stuff",
        "feat:add stuff",
        "feat(scope): add stuff",
        "fix: " + "a" * 68,
    ],
)
def test_invalid_headers(header: str) -> None:
    assert checker.validate_header(header) is not None


def test_extract_header_skips_comments_and_blank_lines() -> None:
    message = "\n# Please enter the commit message\nfeat: add thing\n\nbody\n"
    assert checker.extract_header(message) == "feat: add thing"


def test_cli_exit_codes(tmp_path: Path) -> None:
    runner = CliRunner()
    good = tmp_path / "good"
    good.write_text("docs: add guide\n", encoding="utf-8")
    bad = tmp_path / "bad"
    bad.write_text("Added guide.\n", encoding="utf-8")
    assert runner.invoke(checker.app, [str(good)]).exit_code == 0
    result = runner.invoke(checker.app, [str(bad)])
    assert result.exit_code == 1
    assert "Invalid commit message" in result.output


def test_cli_rejects_missing_file(tmp_path: Path) -> None:
    result = CliRunner().invoke(checker.app, [str(tmp_path / "missing")])
    assert result.exit_code == 2
