"""Step 6 (partly): resample a keypoint clip to a fixed rate BY TIMESTAMP.

Feature building (hip-centred pose, velocities, hip height, torso angle) comes later.
"""
import numpy as np


def resample_clip(t, kpts, scores, labels=None, fps=15.0, min_conf=0.3):
    """Resample to `fps` on a uniform grid t0, t0+1/fps, ... (<= last timestamp).

    t (T,) seconds, increasing (spacing may be irregular); kpts (T,J,2); scores (T,J).
    Each output row copies the nearest input frame, so every position was really observed:
    nothing is interpolated. A joint with score < min_conf (or NaN) in that frame is unseen and
    stays masked (kpts = 0, score = 0) until a frame shows it again. A row more than 1/fps from
    every frame is masked too. Labels (if given) also take the nearest input frame's value.

    Returns (t_new, kpts_new, scores_new, labels_new or None).
    """
    t = np.asarray(t, dtype=np.float64)
    kpts = np.asarray(kpts, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(t) == 0:
        raise ValueError("empty clip")

    arrays = None
    if t.ndim == 1 and kpts.ndim == 3 and kpts.shape[::2] == (len(t), 2) and scores.shape == kpts.shape[:2]:
        try:
            packed = resample_buffers(
                t.astype("<f8", copy=False).tobytes(),
                kpts.astype("<f8", copy=False).tobytes(),
                scores.astype("<f8", copy=False).tobytes(),
                kpts.shape[1], fps, min_conf,
            )
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            joints = kpts.shape[1]
            values = np.frombuffer(packed, dtype="<f8").astype(np.float64)
            frames = len(values) // (1 + 3 * joints)
            t_new, points, confidence = np.split(values, [frames, frames * (1 + 2 * joints)])
            k_out = points.reshape(frames, joints, 2)
            s_out = confidence.reshape(frames, joints)
            arrays = t_new, k_out, s_out
    if arrays is None:
        arrays = _resample_arrays(t, kpts, scores, fps, min_conf)

    t_new, k_out, s_out = arrays
    lab_out = None
    if labels is not None:
        lab_out = np.asarray(labels)[_nearest_frame(t, t_new)]
    return t_new, k_out, s_out, lab_out


def resample_buffers(
    t: bytes, kpts: bytes, scores: bytes, joints: int,
    fps: float, min_conf: float,
) -> bytes:
    """Return the time grid, keypoints and scores in one little-endian float64 buffer."""
    error = "invalid resampling buffers or parameters"
    if (not t or len(t) % 8 or joints <= 0
            or len(kpts) != len(t) * joints * 2 or len(scores) != len(t) * joints
            or not 0 < fps < float("inf") or not np.isfinite(min_conf)):
        raise ValueError(error)

    times = np.frombuffer(t, dtype="<f8")
    if not np.isfinite(times).all() or not (times[1:] > times[:-1]).all():
        raise ValueError(error)
    extent = (float(times[-1]) - float(times[0])) * fps + 1e-9
    if not extent < 1_000_000 / joints:
        raise ValueError(error)

    points = np.frombuffer(kpts, dtype="<f8").reshape(-1, joints, 2)
    confidence = np.frombuffer(scores, dtype="<f8").reshape(-1, joints)
    return b"".join(arr.astype("<f8", copy=False).tobytes() for arr in (
        _resample_arrays(times, points, confidence, fps, min_conf)
    ))


def _nearest_frame(t, t_new):
    """Index of the input frame closest to each new time (the first one on ties)."""
    return np.abs(t_new[:, None] - t[None, :]).argmin(axis=1)


def _resample_arrays(t, kpts, scores, fps, min_conf):
    n_new = int(np.floor((t[-1] - t[0]) * fps + 1e-9)) + 1
    t_new = t[0] + np.arange(n_new) / fps
    source = _nearest_frame(t, t_new)
    # One step of tolerance keeps cameras slower than `fps` usable; a longer stall is missing data.
    recent = np.abs(t_new - t[source]) <= 1 / fps + 1e-9
    seen = (scores >= min_conf) & np.isfinite(kpts).all(axis=2)
    ok = seen[source] & recent[:, None]
    return t_new, np.where(ok[..., None], kpts[source], 0.0), np.where(ok, scores[source], 0.0)
