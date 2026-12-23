from pathlib import Path

import yaml

# ml/ (this file is ml/src/falldetect/config.py). All data/config paths, and the paths stored
# in the manifest, are relative to it, so commands work from any working directory.
ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rel(path: Path) -> str:
    """Path relative to the project root, with forward slashes (stable in the manifest)."""
    return Path(path).resolve().relative_to(ROOT).as_posix()
