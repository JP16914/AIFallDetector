"""Write the parity vectors that keep Rust `fall-core` equal to this package.

    python scripts/export_golden.py            # from ml/

Rerun after any change to `resample_clip` or `build_features`, then run `cargo test -p fall-core`.
The clips are synthetic, so no dataset content ends up in git.
"""
import json
import sys
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML / "src"))

from falldetect.features import resample_clip  # noqa: E402
from falldetect.pose_features import VERSIONS, build_features  # noqa: E402

OUT = ML.parent / "backend" / "crates" / "fall-core" / "tests" / "golden" / "parity.json"
IMG_HW = (480, 640)
BODY = np.array([  # COCO-17 offsets from the hip centre of an upright person, in pixels
    [0, -150], [-6, -156], [6, -156], [-14, -150], [14, -150], [-30, -105], [30, -105], [-42, -55], [42, -55],
    [-46, -8], [46, -8], [-18, 0], [18, 0], [-20, 78], [20, 78], [-20, 152], [20, 152]], float)


def clip(rng, seconds, fps, fall_at=None):
    """A person who sways and optionally falls, with irregular timestamps, noise and dropouts."""
    n = int(seconds * fps)
    t = np.cumsum(rng.uniform(0.6, 1.4, n)) / fps
    part = np.zeros(n) if fall_at is None else np.clip((t - fall_at) / 0.5, 0, 1)
    tilt = np.radians(85) * part + 0.05 * np.sin(t)
    cos, sin = np.cos(tilt)[:, None], np.sin(tilt)[:, None]
    x = 320 + BODY[:, 0] * cos - BODY[:, 1] * sin
    y = (250 + 170 * part)[:, None] + BODY[:, 0] * sin + BODY[:, 1] * cos
    kpts = np.stack([x, y], axis=-1) + rng.normal(0, 1.5, (n, 17, 2))
    scores = rng.uniform(0.35, 1.0, (n, 17))
    scores[rng.random((n, 17)) < 0.08] = 0.1                   # short dropouts: stay missing
    labels = np.where(part == 0, 0, np.where(part < 1, 1, 2))
    return t, kpts, scores, labels


def extremes(rng):
    """Reach every floor and clamp: a tiny torso, huge limbs, a flat body and a jumping person."""
    n = 12
    kpts = np.tile(320 + BODY * 0.1, (n, 1, 1))
    kpts[:, 15:] += [[-200, 160], [200, 160]]
    kpts[4:8, :, 1] = 300 + BODY[:, 1] * 0.02                  # flat: bounding box much wider than tall
    kpts[4:8, :, 0] += BODY[:, 1]
    kpts[::2, :, 1] -= 180
    kpts[1::2, 9] += [90, 90]
    return np.arange(n) / 15, kpts + rng.normal(0, 0.01, (n, 17, 2)), np.ones((n, 17)), np.zeros(n, int)


def cases():
    rng = np.random.default_rng(7)
    yield "standing_30fps", clip(rng, 1.5, 30)
    yield "fall_20fps", clip(rng, 2.5, 20, fall_at=1.0)
    t, kpts, scores, labels = clip(rng, 2.0, 25, fall_at=0.8)
    scores[10:18] = 0.0                                        # everyone lost, then seen again
    scores[30:, 11:13] = 0.0                                   # hips never come back
    kpts[4, 5] = np.nan
    yield "long_gap_and_lost_hips", (t, kpts, scores, labels)
    yield "extremes", extremes(rng)
    t, kpts, scores, labels = clip(rng, 2.0, 20)
    keep = (t < 0.6) | (t > 1.1)                               # the camera stalls for half a second
    yield "camera_stall", (t[keep], kpts[keep], scores[keep], labels[keep])
    yield "slow_camera_9fps", clip(rng, 2.0, 9, fall_at=0.8)
    yield "one_frame", tuple(a[:1] for a in clip(rng, 1.0, 15))


def plain(a):
    """Nested lists with NaN as null, which is valid JSON."""
    return np.where(np.isfinite(a), a, None).tolist()


def main():
    out = []
    for name, (t, kpts, scores, labels) in cases():
        t2, k2, s2, y2 = resample_clip(t, kpts, scores, labels)
        out.append({
            "name": name, "img_h": IMG_HW[0],
            "input": {"t": t.tolist(), "kpts": plain(kpts), "scores": scores.tolist(), "labels": labels.tolist()},
            "resampled": {"t": t2.tolist(), "kpts": k2.tolist(), "scores": s2.tolist(), "labels": y2.tolist()},
            "features": {v: build_features(t2, k2, s2, IMG_HW, version=v).tolist() for v in VERSIONS},
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(out, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    print(f"wrote {len(out)} cases to {OUT}")


if __name__ == "__main__":
    main()
