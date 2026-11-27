from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rel(path: Path) -> str:
    """Path relative to the project root, with forward slashes (stable in the manifest)."""
    return Path(path).resolve().relative_to(ROOT).as_posix()
