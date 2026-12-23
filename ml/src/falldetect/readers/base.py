from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np


@dataclass
class ClipInfo:
    clip_id: str
    dataset: str
    raw_path: Path
    activity: str            # "fall" | "adl"
    subject: str = ""
    session: str = ""
    camera: str = ""
    fall_origin: str = ""    # bed | chair | stand | ""
    fall_direction: str = ""  # forward | backward | sideways | ""
    label_source: str = ""   # frame | segment | clip | manual | pending
    license: str = ""


def read_video(path: Path) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (t_sec, BGR frame), t measured from the first frame.

    Uses the container's own frame times, because the nominal fps is unreliable (GMDCSA
    says 60 but the real rate is ~30 or ~15). If the container gives a non-increasing time
    for a frame, we step forward by 1/nominal-fps instead.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    nominal = cap.get(cv2.CAP_PROP_FPS)
    step = 1.0 / nominal if nominal and nominal > 1 else 1.0 / 30.0
    t0, last = None, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if last is None:
                t0, t = t, 0.0
            else:
                t -= t0
                if t <= last:
                    t = last + step
            last = t
            yield float(t), frame
    finally:
        cap.release()
