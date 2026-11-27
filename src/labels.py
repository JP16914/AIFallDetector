"""Per-frame labels: 0 = other, 1 = fall, 2 = fallen, -1 = unknown (window builder skips these).

Each dataset has its own source of truth:
  GMDCSA-24  timestamped text segments  -> parse_gmdcsa_segments (tolerant)
  URFD       per-frame CSV on depth     -> urfd_frame_labels (mapped to RGB by nearest time)
  FallVision folder/file name, clip only -> fallvision_frame_labels (heuristic tail, see config)
  UP-Fall    trial name; falls stay -1 until onset/landing are marked in manual_events.csv
A row in data/annotations/manual_events.csv (clip_id,onset_s,landing_s) overrides any dataset.
"""
import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np

OTHER, FALL, FALLEN, UNKNOWN = 0, 1, 2, -1

# --------------------------------------------------------------------------- GMDCSA-24

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
SEG_RE = re.compile(
    rf"(?P<label>[^\[\];]*?)\s*[\[(]\s*(?P<t0>{_NUM})\s*s?\s*(?:to|-|–|—|~)\s*(?P<t1>{_NUM}|end)\s*s?\s*[\])]",
    re.I,
)
DIRECTION_CODES = {"fw": "forward", "bw": "backward", "sw": "sideways"}


@dataclass
class Segment:
    raw: str
    kind: str        # "other" | "falling" | "fallen"
    direction: str   # forward | backward | sideways | ""
    t0: float
    t1: float        # may be inf ("end")


def _direction(label: str) -> str:
    m = re.search(r"\b(fw|bw|sw)\b", label, re.I)
    if m:
        return DIRECTION_CODES[m.group(1).lower()]
    low = label.lower()
    for word, d in (("forward", "forward"), ("backward", "backward"), ("sideway", "sideways"), ("side", "sideways"), ("back", "backward")):
        if word in low:
            return d
    return ""


def _kind(label: str) -> str:
    low = label.lower()
    if re.search(r"\bfallen\b|\blying\b|\blay(?:ing)?\b|\bfloor\b|\bground\b", low):
        return "fallen"
    if re.search(r"\b(?:fal+|fell)", low):
        return "falling"
    return "other"


def parse_gmdcsa_segments(text: str) -> List[Segment]:
    """'Walking[0 to 1.8]; Falling (SW)[1.8 to 5]' -> [Segment(...), Segment(...)].

    Tolerant to: spacing, ';' ',' or newline separators, [] or () around the times,
    'to' / '-' / '~' between them, 's' suffixes, 'end' as the end time, case, typos like
    'Faling', and direction as FW/BW/SW or a word.
    """
    segs = []
    for m in SEG_RE.finditer(text or ""):
        label = m.group("label").strip(" \t\r\n;,:")
        t1 = m.group("t1").lower()
        segs.append(Segment(
            raw=label,
            kind=_kind(label),
            direction=_direction(label),
            t0=float(m.group("t0")),
            t1=float("inf") if t1 == "end" else float(t1),
        ))
    return segs


def gmdcsa_frame_labels(t: np.ndarray, segments: List[Segment], fall_s: float = 1.2) -> np.ndarray:
    """Falling segment: first fall_s seconds = fall, the rest = fallen. Lying = fallen."""
    t = np.asarray(t, dtype=float)
    labels = np.zeros(len(t), dtype=np.int8)
    if len(t) == 0:
        return labels
    t_end = t[-1]
    for s in segments:
        end = s.t1 if s.t1 < t_end - 1e-3 else np.inf  # a segment reaching the clip end includes its last frame
        inside = (t >= s.t0) & (t < end)
        if s.kind == "falling":
            labels[inside & (t < s.t0 + fall_s)] = np.maximum(labels[inside & (t < s.t0 + fall_s)], FALL)
            labels[inside & (t >= s.t0 + fall_s)] = FALLEN
        elif s.kind == "fallen":
            labels[inside] = FALLEN
    return labels


def first_fall_direction(segments: List[Segment]) -> str:
    return next((s.direction for s in segments if s.kind == "falling" and s.direction), "")


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", Path(name.strip().strip('"\'')).stem.lower())


@lru_cache(maxsize=None)
def load_gmdcsa_annotations(csv_path: str) -> dict:
    """Subject N/Fall.csv -> {normalised clip name: [Segment]}. Layout of the csv is not assumed:
    every cell of a row that has no segment text is treated as a possible clip name."""
    out = {}
    with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv.reader(f):
            seg_text = " ; ".join(c for c in row if SEG_RE.search(c))
            if not seg_text:
                continue
            segs = parse_gmdcsa_segments(seg_text)
            for c in row:
                if c.strip() and not SEG_RE.search(c):
                    out.setdefault(_norm(c), segs)
    return out


def gmdcsa_clip_segments(video_path: Path) -> List[Segment]:
    video_path = Path(video_path)
    kind = video_path.parent.name.lower()  # "fall" / "adl"
    for folder in (video_path.parent.parent, video_path.parent):
        for c in folder.glob("*.csv"):
            if c.stem.lower() == kind:
                ann = load_gmdcsa_annotations(str(c))
                if _norm(video_path.name) in ann:
                    return ann[_norm(video_path.name)]
    return []


# --------------------------------------------------------------------------- URFD

URFD_MAP = {-1: OTHER, 0: FALL, 1: FALLEN}


def urfd_load_labels(csv_path: Path) -> dict:
    """urfall-cam0-{falls,adls}.csv -> {(kind, num): (frame_numbers, labels)}.
    Rows look like: fall-01,<frame>,<label>,<features...>; header rows are skipped."""
    rows = {}
    with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            m = re.match(r"\s*(fall|adl)-(\d+)", row[0], re.I)
            if not m:
                continue
            try:
                frame, label = int(float(row[1])), int(float(row[2]))
            except ValueError:
                continue
            rows.setdefault((m.group(1).lower(), int(m.group(2))), []).append((frame, label))
    return {k: (np.array([r[0] for r in sorted(v)]), np.array([r[1] for r in sorted(v)])) for k, v in rows.items()}


def map_nearest(t_query: np.ndarray, t_ref: np.ndarray, values: np.ndarray) -> np.ndarray:
    """For each query time, the value at the nearest reference time."""
    t_query, t_ref = np.asarray(t_query, float), np.asarray(t_ref, float)
    idx = np.searchsorted(t_ref, t_query)
    idx = np.clip(idx, 1, len(t_ref) - 1) if len(t_ref) > 1 else np.zeros(len(t_query), int)
    if len(t_ref) > 1:
        left_closer = (t_query - t_ref[idx - 1]) <= (t_ref[idx] - t_query)
        idx = np.where(left_closer, idx - 1, idx)
    return np.asarray(values)[idx]


def urfd_frame_labels(raw_path: Path, t: np.ndarray, fps_fallback: float = 30.0) -> Optional[np.ndarray]:
    from .readers import urfd  # local import: readers import labels too

    kind, num = urfd.seq_kind_num(raw_path)
    label_csv = next(iter(Path(raw_path).parent.rglob(f"urfall-cam0-{'falls' if kind == 'fall' else 'adls'}.csv")), None)
    if label_csv is None:
        return None
    entry = urfd_load_labels(label_csv).get((kind, num))
    if entry is None:
        return None
    frames, raw = entry
    n_rgb = urfd.n_frames(raw_path)
    times = urfd.frame_times(raw_path, max(n_rgb, int(frames.max())), fps_fallback)
    depth_t = times[np.clip(frames - 1, 0, len(times) - 1)]  # frame numbers are 1-based
    mapped = map_nearest(t, depth_t, raw)
    return np.array([URFD_MAP.get(int(v), UNKNOWN) for v in mapped], dtype=np.int8)


# --------------------------------------------------------------------------- FallVision / UP-Fall / manual

def fallvision_frame_labels(t: np.ndarray, activity: str, tail_s: float = 1.0) -> np.ndarray:
    """Clip-level only. Fall clips end at landing, so the last tail_s seconds are the fall and
    everything before is 'other'. A heuristic: refine with manual_events.csv when it matters."""
    t = np.asarray(t, float)
    labels = np.zeros(len(t), dtype=np.int8)
    if activity == "fall" and len(t):
        labels[t > t[-1] - tail_s] = FALL
    return labels


def event_frame_labels(t: np.ndarray, onset: float, landing: float) -> np.ndarray:
    """Before onset = other, [onset, landing) = fall, from landing on = fallen."""
    t = np.asarray(t, float)
    labels = np.zeros(len(t), dtype=np.int8)
    labels[(t >= onset) & (t < landing)] = FALL
    labels[t >= landing] = FALLEN
    return labels


def load_manual_events(annotations_dir: Path) -> dict:
    p = Path(annotations_dir) / "manual_events.csv"
    if not p.exists():
        return {}
    import pandas as pd

    df = pd.read_csv(p)
    return {r.clip_id: (float(r.onset_s), float(r.landing_s)) for r in df.itertuples()}


def frame_labels(clip: dict, t: np.ndarray, cfg: dict, events: Optional[dict] = None):
    """clip: manifest row (dict-like). Returns (labels int8 (T,), label_source)."""
    t = np.asarray(t, float)
    events = events or {}
    ds, act = clip["dataset"], clip["activity"]
    if clip["clip_id"] in events:
        return event_frame_labels(t, *events[clip["clip_id"]]), "manual"
    if ds == "fallvision":
        return fallvision_frame_labels(t, act, cfg["labels"]["fallvision_fall_tail_s"]), "clip"
    if ds == "urfd":
        lab = urfd_frame_labels(Path(clip["raw_path"]), t, cfg["labels"]["urfd_fps_fallback"])
        return (lab, "frame") if lab is not None else (np.full(len(t), UNKNOWN, np.int8), "pending")
    if ds == "gmdcsa24":
        segs = gmdcsa_clip_segments(Path(clip["raw_path"]))
        if segs:
            return gmdcsa_frame_labels(t, segs, cfg["labels"]["gmdcsa_fall_s"]), "segment"
        if act == "adl":
            return np.zeros(len(t), np.int8), "clip"
        return np.full(len(t), UNKNOWN, np.int8), "pending"
    if ds == "upfall":
        if act == "adl":
            return np.zeros(len(t), np.int8), "clip"
        return np.full(len(t), UNKNOWN, np.int8), "pending"
    raise ValueError(f"unknown dataset {ds}")
