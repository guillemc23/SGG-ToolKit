"""Validate a git commit message against the project's commit convention.

Used as a ``commit-msg`` hook through pre-commit. A valid header looks like
``<type>: <description>``, where the description is imperative and lowercase, has
no trailing period, and the header is at most 72 characters. See CONTRIBUTING.md.
"""

import re
import sys
from pathlib import Path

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


def main(argv: list[str]) -> int:
    """Run the check on the commit message file given by git.

    Args:
        argv: Command-line arguments without the program name. The first argument
            is the path to the commit message file.

    Returns:
        Process exit code: ``0`` if the message is valid, ``1`` otherwise.
    """
    if len(argv) != 1:
        print("usage: check_commit_msg.py <commit-msg-file>", file=sys.stderr)
        return 1
    header = extract_header(Path(argv[0]).read_text(encoding="utf-8"))
    error = validate_header(header)
    if error is not None:
        print(f"Invalid commit message: {error}\n  > {header}", file=sys.stderr)
        print("See CONTRIBUTING.md#commits for the format.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
