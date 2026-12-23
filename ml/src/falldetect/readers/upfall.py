"""UP-Fall (HAR-UP). One folder of PNGs per trial: Subject{S}Activity{A}Trial{T}Camera{C}.

File name = timestamp (2018-07-04T12_04_17.738369.png); rate is ~20 fps and variable, so we
use the timestamps. Camera 2 only (whole body, elevated).
"""
import re
from datetime import datetime
from pathlib import Path

import cv2

LICENSE = "per dataset page (research use, cite Martinez-Villasenor et al. 2019)"
from .base import ClipInfo

TRIAL_RE = re.compile(r"^Subject(\d+)Activity(\d+)Trial(\d+)Camera(\d+)$")
# activities 1-5 are falls; 6-11 are ADL (11 = deliberately lying down: a useful hard negative)
FALL_ACTIVITIES = {1, 2, 3, 4, 5}
DIRECTION = {1: "forward", 2: "forward", 3: "backward", 4: "sideways", 5: ""}
ORIGIN = {1: "stand", 2: "stand", 3: "stand", 4: "stand", 5: "chair"}  # 5 = falling while sitting down


def parse_timestamp(name: str) -> float:
    stem = Path(name).stem
    for fmt in ("%Y-%m-%dT%H_%M_%S.%f", "%Y-%m-%dT%H_%M_%S"):
        try:
            return datetime.strptime(stem, fmt).timestamp()
        except ValueError:
            pass
    raise ValueError(f"unrecognised UP-Fall frame name: {name}")


def discover(raw_root: Path, cfg: dict):
    camera = cfg["upfall"]["camera"]
    clips = []
    for d in sorted(p for p in (Path(raw_root) / "upfall").rglob("*") if p.is_dir()):
        m = TRIAL_RE.match(d.name)
        if not m or int(m.group(4)) != camera:
            continue
        s, a, t, c = map(int, m.groups())
        is_fall = a in FALL_ACTIVITIES
        clips.append(ClipInfo(
            clip_id=f"upfall_s{s}_a{a}_t{t}_c{c}",
            dataset="upfall",
            raw_path=d,
            activity="fall" if is_fall else "adl",
            subject=str(s),
            session=f"A{a}T{t}",
            camera=str(c),
            fall_origin=ORIGIN[a] if is_fall else "",
            fall_direction=DIRECTION[a] if is_fall else "",
            label_source="pending" if is_fall else "clip",  # falls need onset/landing marks
            license=LICENSE,
        ))
    return clips


def read_frames(raw_path: Path):
    files = sorted(Path(raw_path).rglob("*.png"), key=lambda p: parse_timestamp(p.name))
    t0 = None
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        t = parse_timestamp(f.name)
        t0 = t if t0 is None else t0
        yield t - t0, img


def activity_of(raw_path: Path) -> int:
    return int(TRIAL_RE.match(Path(raw_path).name).group(2))
