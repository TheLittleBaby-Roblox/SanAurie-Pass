"""Loading of the assistant's YAML configuration."""

from pathlib import Path
from typing import Any

import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = SRC_DIR / "config"
PUZZLES_DIR = CONFIG_DIR / "puzzles"


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file and require its root to be a mapping."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the YAML root must be a mapping")
    return data


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load config/settings.yaml (or the given path)."""
    return load_yaml(path or CONFIG_DIR / "settings.yaml")


def load_puzzle_configs(puzzles_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load every config/puzzles/*.yaml, keyed by file name."""
    puzzles_dir = puzzles_dir or PUZZLES_DIR
    return {
        path.stem: load_yaml(path)
        for path in sorted(puzzles_dir.glob("*.yaml"))
        if not path.name.startswith("_")
    }


def resolve_path(path: str | Path) -> Path:
    """Turn relative paths from the config into paths under src/."""
    path = Path(path)
    return path if path.is_absolute() else SRC_DIR / path
