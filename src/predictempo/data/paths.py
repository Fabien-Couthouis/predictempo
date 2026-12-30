"""Canonical filesystem paths for the PredicTempo repository."""

from pathlib import Path


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


PROJECT_ROOT: Path = _find_project_root()
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
REFERENCE_DIR: Path = DATA_DIR / "reference"
PROCESSED_DIR: Path = DATA_DIR / "processed"
