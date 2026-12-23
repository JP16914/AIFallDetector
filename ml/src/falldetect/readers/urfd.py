"""UR Fall Detection (CC BY-NC-SA 4.0). RGB camera 0 only.

Sequence = fall-XX-cam0-rgb.zip (or the extracted folder) of PNG frames. Frame times come from
{fall|adl}-XX-data.csv when a plausible time column is found, else nominal 30 fps by index
(a warning is printed, since the depth-label sync then assumes frame i of RGB == frame i of depth).
"""
import re
import warnings
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .base import ClipInfo

LICENSE = "CC BY-NC-SA 4.0"
SEQ_RE = re.compile(r"^(fall|adl)-(\d+)-cam0-rgb(\.zip)?$", re.I)


def discover(raw_root: Path, cfg: dict):
    root = Path(raw_root) / "urfd"
    seen, clips = set(), []
    for p in sorted(root.rglob("*")):
        m = SEQ_RE.match(p.name)
        if not m or not (p.is_dir() or p.suffix.lower() == ".zip"):
            continue
        kind, num = m.group(1).lower(), int(m.group(2))
        if (kind, num) in seen:
            continue
        seen.add((kind, num))
        clips.append(ClipInfo(
            clip_id=f"urfd_{kind}-{num:02d}",
            dataset="urfd",
            raw_path=p,
            activity="fall" if kind == "fall" else "adl",
            subject=f"{kind}{num:02d}",   # each sequence is its own recording session
            session=f"{kind}-{num:02d}",
            camera="cam0",
            fall_origin="stand" if kind == "fall" else "",
            label_source="frame",
            license=LICENSE,
        ))
    return clips


def seq_kind_num(raw_path: Path):
    m = SEQ_RE.match(Path(raw_path).name)
    return m.group(1).lower(), int(m.group(2))


def _frame_images(raw_path: Path):
    """Yield (name, BGR) sorted by name, from a zip or a folder."""
    raw_path = Path(raw_path)
    if raw_path.is_file():
        with zipfile.ZipFile(raw_path) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".png"))
            for n in names:
                yield n, cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    else:
        for f in sorted(raw_path.rglob("*.png")):
            yield f.name, cv2.imread(str(f))


def n_frames(raw_path: Path) -> int:
    raw_path = Path(raw_path)
    if raw_path.is_file():
        with zipfile.ZipFile(raw_path) as z:
            return sum(n.lower().endswith(".png") for n in z.namelist())
    return len(list(raw_path.rglob("*.png")))


def data_csv_path(raw_path: Path):
    kind, num = seq_kind_num(raw_path)
    for p in Path(raw_path).parent.rglob(f"{kind}-{num:02d}-data.csv"):
        return p
    return None


def frame_times(raw_path: Path, n: int, fps_fallback: float = 30.0) -> np.ndarray:
    """Seconds per frame, starting at 0 (see module docstring for the fallback)."""
    csv = data_csv_path(raw_path)
    if csv is not None:
        try:
            df = pd.read_csv(csv, header=None, sep=None, engine="python").apply(pd.to_numeric, errors="coerce")
            for col in df.columns:
                v = df[col].to_numpy(dtype=float)
                if len(v) >= n and not np.isnan(v[:n]).any() and np.all(np.diff(v[:n]) > 0):
                    step = float(np.median(np.diff(v[:n])))
                    scale = 1e-3 if 5 <= step <= 200 else 1.0 if 0.005 <= step <= 0.2 else None
                    if scale is not None:
                        return (v[:n] - v[0]) * scale
        except Exception as e:  # noqa: BLE001 - any parse problem -> fallback
            warnings.warn(f"URFD: cannot use {csv.name}: {e}")
    warnings.warn(f"URFD: no usable time column for {Path(raw_path).name}; assuming {fps_fallback} fps")
    return np.arange(n) / fps_fallback


def read_frames(raw_path: Path, fps_fallback: float = 30.0):
    t = frame_times(raw_path, n_frames(raw_path), fps_fallback)
    for ti, (_, img) in zip(t, _frame_images(raw_path)):
        if img is not None:
            yield float(ti), img
