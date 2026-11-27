"""Step 6 (partly): resample a keypoint clip to a fixed rate BY TIMESTAMP.

Feature building (hip-centred pose, velocities, hip height, torso angle) comes later.
"""
import numpy as np


def resample_clip(t, kpts, scores, labels=None, fps=15.0, min_conf=0.3, max_gap_s=0.3):
    """Resample to `fps` on a uniform grid t0, t0+1/fps, ... (<= last timestamp).

    t (T,) seconds, increasing (spacing may be irregular); kpts (T,J,2); scores (T,J).
    A joint sample with score < min_conf (or NaN) is treated as unseen. Unseen stretches are
    linearly interpolated if the surrounding seen samples are at most max_gap_s apart;
    otherwise the output joint is masked (kpts = 0, score = 0). Seen samples keep their
    interpolated score. Labels (if given) take the nearest input frame's value.

    Returns (t_new, kpts_new, scores_new, labels_new or None).
    """
    t = np.asarray(t, dtype=np.float64)
    kpts = np.asarray(kpts, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(t) == 0:
        raise ValueError("empty clip")
    n_new = int(np.floor((t[-1] - t[0]) * fps + 1e-9)) + 1
    t_new = t[0] + np.arange(n_new) / fps
    edge_tol = 0.5 / fps

    J = kpts.shape[1]
    k_out = np.zeros((n_new, J, 2))
    s_out = np.zeros((n_new, J))
    for j in range(J):
        seen = (scores[:, j] >= min_conf) & np.isfinite(kpts[:, j]).all(axis=1)
        tv = t[seen]
        if len(tv) == 0:
            continue
        ok = np.ones(n_new, dtype=bool)
        right = np.searchsorted(tv, t_new)                    # first seen sample >= t_new
        left_t = tv[np.clip(right - 1, 0, len(tv) - 1)]
        right_t = tv[np.clip(right, 0, len(tv) - 1)]
        exact = np.isclose(t_new, right_t) | np.isclose(t_new, left_t)
        inside = (right > 0) & (right < len(tv))
        ok[inside] = ((right_t - left_t) <= max_gap_s + 1e-9)[inside]
        ok[~inside] = (t_new[~inside] >= tv[0] - edge_tol) & (t_new[~inside] <= tv[-1] + edge_tol)
        ok |= exact
        for c in range(2):
            k_out[:, j, c] = np.where(ok, np.interp(t_new, tv, kpts[seen, j, c]), 0.0)
        s_out[:, j] = np.where(ok, np.interp(t_new, tv, scores[seen, j]), 0.0)

    lab_out = None
    if labels is not None:
        idx = np.abs(t_new[:, None] - t[None, :]).argmin(axis=1)
        lab_out = np.asarray(labels)[idx]
    return t_new, k_out, s_out, lab_out
