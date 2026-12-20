"""Validate a git commit message against the project's commit convention.

Used as a ``commit-msg`` hook through pre-commit. A valid header looks like
``<type>: <description>``, where the description is imperative and lowercase, has
no trailing period, and the header is at most 72 characters. See CONTRIBUTING.md.
"""

import re
from pathlib import Path
from typing import Annotated

import typer

COMMIT_TYPES: tuple[str, ...] = (
    "feat",
    "fix",
    "tweak",
    "refactor",
    "perf",
    "docs",
    "test",
    "dev",
    "chore",
)
MAX_HEADER_LENGTH: int = 72
HEADER_PATTERN: re.Pattern[str] = re.compile(
    rf"^(?:{'|'.join(COMMIT_TYPES)}): [a-z0-9](?:.*[^.\s])?$"
)
GIT_GENERATED_PREFIXES: tuple[str, ...] = ("Merge ", "Revert ", "fixup! ", "squash! ", "amend! ")


def extract_header(message: str) -> str:
    """Return the first meaningful line of a commit message.

    Args:
        message: Full commit message, possibly containing git comment lines that
            start with ``#``.

    Returns:
        The first line that is neither empty nor a comment, with trailing
        whitespace stripped. Returns an empty string if there is no such line.
    """
    for line in message.splitlines():
        stripped = line.rstrip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def validate_header(header: str) -> str | None:
    """Check a commit header against the convention.

    Args:
        header: The commit subject line.

    Returns:
        ``None`` if the header is valid, otherwise a human-readable error message.
    """
    if header.startswith(GIT_GENERATED_PREFIXES):
        return None
    if not header:
        return "commit message is empty"
    if len(header) > MAX_HEADER_LENGTH:
        return f"header is {len(header)} characters long (max {MAX_HEADER_LENGTH})"
    if not HEADER_PATTERN.match(header):
        return (
            "header must look like '<type>: <description>' with type in "
            f"{{{', '.join(COMMIT_TYPES)}}}, a lowercase imperative description "
            "and no trailing period"
        )
    return None


app = typer.Typer(add_completion=False, rich_markup_mode=None)


@app.command(help="Validate the commit message stored in MESSAGE_FILE.")
def check(
    message_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to the commit message file, as passed by git to commit-msg hooks.",
        ),
    ],
) -> None:
    """Validate the commit message stored in MESSAGE_FILE.

    Args:
        message_file: Path to the commit message file written by git.

    Raises:
        typer.Exit: With code 1 if the message does not follow the convention.
    """
    header = extract_header(message_file.read_text(encoding="utf-8"))
    error = validate_header(header)
    if error is not None:
        typer.echo(f"Invalid commit message: {error}\n  > {header}", err=True)
        typer.echo("See CONTRIBUTING.md#commits for the format.", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
