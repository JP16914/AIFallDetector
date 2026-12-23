"""GMDCSA-24 (MIT). Layout: Subject {1-4}/{Fall,ADL}/*.mp4 + Subject N/{Fall,ADL}.csv.

Frame times come from the container (nominal fps is wrong). Annotation parsing lives in
src/labels.py (parse_gmdcsa_segments).
"""
import re
from pathlib import Path

from .base import ClipInfo, read_video

LICENSE = "MIT"
SUBJECT_RE = re.compile(r"subject\s*_?(\d+)", re.I)


def discover(raw_root: Path, cfg: dict):
    from ..labels import gmdcsa_clip_segments, first_fall_direction  # avoid import cycle

    clips = []
    for p in sorted((Path(raw_root) / "gmdcsa24").rglob("*.mp4")):
        m = next((SUBJECT_RE.fullmatch(x.name) for x in p.parents if SUBJECT_RE.fullmatch(x.name)), None)
        if m is None:
            continue
        subject = m.group(1)
        activity = "fall" if p.parent.name.lower() == "fall" else "adl"
        segs = gmdcsa_clip_segments(p)
        clips.append(ClipInfo(
            clip_id=f"gmdcsa24_s{subject}_{activity}_{p.stem}".replace(" ", "_"),
            dataset="gmdcsa24",
            raw_path=p,
            activity=activity,
            subject=subject,
            camera="webcam",
            fall_direction=first_fall_direction(segs) if activity == "fall" else "",
            label_source="segment" if segs else "pending",
            license=LICENSE,
        ))
    return clips


read_frames = read_video
