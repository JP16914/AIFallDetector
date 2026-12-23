"""Dataset readers.

Every reader module exposes:
    discover(raw_root: Path, cfg: dict) -> list[ClipInfo]
    read_frames(raw_path: Path) -> Iterator[(timestamp_sec, BGR image)]
Timestamps are seconds from the first frame of the clip.
"""
from . import fallvision, gmdcsa24, upfall, urfd

READERS = {
    "fallvision": fallvision,
    "upfall": upfall,
    "urfd": urfd,
    "gmdcsa24": gmdcsa24,
}
