"""Enforces the no em dash rule from CLAUDE.md on every text file in the repo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "data", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache"}
SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".cpp", ".txt"}


def test_no_em_dashes() -> None:
    # Why chr(): writing the character literally would make this file fail its own test.
    em_dash = chr(0x2014)
    offenders = [
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.suffix in SUFFIXES
        and not SKIP_DIRS.intersection(path.relative_to(ROOT).parts)
        and em_dash in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_package_imports() -> None:
    import sonoseg

    assert sonoseg.__doc__ is not None
