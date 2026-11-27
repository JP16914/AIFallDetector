"""Step 6b: per-frame model features from a RESAMPLED clip (see features.resample_clip).

Versions (config `features.version`), so you can compare them with the eval gate:
  A  8 features : 7 fall signals + quality
  B  34 features: 7 fall signals + 13 joints (hip-centred, torso-scaled, x/y) + quality   (default)
  C  76 features: 7 fall signals + 17 joints (34) + their velocities (34) + quality

Fall signals (always the first 7 columns):
  hip_height      hip-centre height above the image bottom / image height   (1 = top, 0 = floor)
  hip_vspeed      hip vertical speed in image-heights per second (up = +, falling = -)
  torso_sin/cos   torso tilt from vertical (cos 1 = upright, 0 = horizontal)
  bbox_aspect     width / height of the visible joints (clipped 0..5)
  bbox_height     height of the visible joints / image height
  sh_hip_offset   (hip_y - shoulder_y) / torso length (about 1 upright, about 0 lying)
Unseen joints and frames without a hip centre give zeros; `quality` tells the model how much to trust the frame.
"""
import warnings

import numpy as np

NOSE, L_SH, R_SH, L_HIP, R_HIP = 0, 5, 6, 11, 12
JOINTS_13 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
JOINTS_17 = list(range(17))
TORSO = [L_SH, R_SH, L_HIP, R_HIP]
SIGNALS = ["hip_height", "hip_vspeed", "torso_sin", "torso_cos", "bbox_aspect", "bbox_height", "sh_hip_offset"]
VERSIONS = ("A", "B", "C")


def _pose_names(joints):
    return [f"j{j}_{a}" for j in joints for a in "xy"]


def feature_names(version="B"):
    if version == "A":
        return SIGNALS + ["quality"]
    if version == "B":
        return SIGNALS + _pose_names(JOINTS_13) + ["quality"]
    if version == "C":
        return SIGNALS + _pose_names(JOINTS_17) + [f"v_{n}" for n in _pose_names(JOINTS_17)] + ["quality"]
    raise ValueError(f"unknown feature version {version!r}, use one of {VERSIONS}")


def _centre(kpts, seen, idx):
    """Mean of the seen joints in idx per frame -> (T,2), ok (T,) bool."""
    m = seen[:, idx]
    n = m.sum(axis=1)
    c = (kpts[:, idx] * m[..., None]).sum(axis=1) / np.maximum(n, 1)[:, None]
    return c, n > 0


def build_features(t, kpts, scores, img_hw, fps=15.0, min_conf=0.3, version="B"):
    """kpts (T,17,2) px, scores (T,17), img_hw (h,w). Returns float32 (T, len(feature_names(version)))."""
    names = feature_names(version)
    kpts = np.asarray(kpts, np.float64)
    scores = np.asarray(scores, np.float64)
    T = len(kpts)
    H, W = float(img_hw[0]), float(img_hw[1])
    seen = scores >= min_conf

    hip, hip_ok = _centre(kpts, seen, [L_HIP, R_HIP])
    sh, sh_ok = _centre(kpts, seen, [L_SH, R_SH])
    both = hip_ok & sh_ok

    sig = np.zeros((T, len(SIGNALS)))
    # hip height + vertical speed (speed only between two frames that both have a hip centre)
    sig[hip_ok, 0] = 1.0 - hip[hip_ok, 1] / H
    dy = np.zeros(T)
    pair = hip_ok[1:] & hip_ok[:-1]
    dy[1:][pair] = -(hip[1:, 1] - hip[:-1, 1])[pair] * fps / H
    sig[:, 1] = np.clip(dy, -5.0, 5.0)
    # torso tilt + shoulder/hip offset (need both centres)
    v = sh - hip                                   # hip -> shoulder (image y points down)
    length = np.hypot(v[:, 0], v[:, 1])
    torso = np.maximum(length, 0.05 * H)           # floor so a foreshortened torso cannot blow up the scale
    ok = both & (length > 1e-6)
    sig[ok, 2] = v[ok, 0] / length[ok]
    sig[ok, 3] = -v[ok, 1] / length[ok]
    sig[both, 6] = (hip[both, 1] - sh[both, 1]) / torso[both]
    # bounding box of seen joints
    n_seen = seen.sum(axis=1)
    big = np.where(seen[..., None], kpts, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x0, y0 = np.nanmin(big[..., 0], axis=1), np.nanmin(big[..., 1], axis=1)
        x1, y1 = np.nanmax(big[..., 0], axis=1), np.nanmax(big[..., 1], axis=1)
    has_box = n_seen >= 3
    bw, bh = np.where(has_box, x1 - x0, 0.0), np.where(has_box, y1 - y0, 0.0)
    sig[:, 4] = np.clip(np.where(bh > 1e-6, bw / np.maximum(bh, 1e-6), 0.0), 0.0, 5.0)
    sig[:, 5] = bh / H

    quality = scores[:, TORSO].mean(axis=1)

    def pose(joints):
        rel = (kpts[:, joints] - hip[:, None, :]) / torso[:, None, None]
        rel = np.where(seen[:, joints][..., None] & hip_ok[:, None, None], rel, 0.0)
        return np.clip(rel, -5.0, 5.0)

    cols = [sig]
    if version == "B":
        cols.append(pose(JOINTS_13).reshape(T, -1))
    elif version == "C":
        p = pose(JOINTS_17)
        ok_j = seen & hip_ok[:, None]
        vel = np.zeros_like(p)
        both_j = ok_j[1:] & ok_j[:-1]
        vel[1:] = np.where(both_j[..., None], (p[1:] - p[:-1]) * fps, 0.0)
        cols += [p.reshape(T, -1), np.clip(vel, -10, 10).reshape(T, -1)]
    cols.append(quality[:, None])
    out = np.concatenate(cols, axis=1).astype(np.float32)
    assert out.shape[1] == len(names)
    return out


def load_and_build(npz_path, cfg):
    """Load a .npz from src.pose, resample by timestamp, build features.

    Returns (features (T,F), labels (T,) 0/1/2/-1) on the 15 fps grid.
    """
    from .features import resample_clip

    d = np.load(npz_path)
    pre, fe = cfg["preprocess"], cfg["features"]
    t, k, s, y = resample_clip(d["t"], d["kpts"], d["scores"], d["labels"], fps=pre["target_fps"],
                               min_conf=cfg["pose"]["min_conf"], max_gap_s=pre["max_gap_s"])
    x = build_features(t, k, s, d["img_hw"], fps=pre["target_fps"], min_conf=cfg["pose"]["min_conf"],
                       version=fe["version"])
    return x, y
