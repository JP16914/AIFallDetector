"""Step 4: video/frames -> data/keypoints/<clip_id>.npz (RTMPose via rtmlib, COCO-17).

Run from ml/ (after `pip install -r requirements.txt`):
    python -m falldetect.pose --dataset fallvision --limit 20          # balanced fall/adl sample
    python -m falldetect.pose --clip-id urfd_fall-01 --overlay          # one clip + skeleton video
.npz fields: t (T,), kpts (T,17,2) pixels, scores (T,17), labels (T,) 0/1/2 (-1 unknown),
             img_hw (2,), people "single"|"multi"
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import ROOT, load_config
from .labels import frame_labels, load_manual_events
from .readers import READERS

COCO_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
              (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


TORSO = [5, 6, 11, 12]  # shoulders and hips: enough to detect a fall without any other joint


# ----------------------------------------------------------------- main-subject selection

def person_bbox(kpts, scores, min_conf):
    seen = scores >= min_conf
    if seen.sum() < 3:
        return None
    p = kpts[seen]
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    return np.array([x0, y0, x1, y1])


def select_main(kpts, scores, prev_center, min_conf, min_joints):
    """Pick the main subject among detections.

    Valid person = at least `min_joints` confident joints, or the whole torso. First choice: largest bbox. Once we
    have a previous position, choose the person whose bbox centre is nearest to it (so a larger
    bystander cannot steal the track, and a falling person who gets smaller keeps it).
    Returns (index or None, n_valid_people, bbox centre or None).
    """
    cands = []
    for i in range(len(kpts)):
        seen = scores[i] >= min_conf
        if seen.sum() < min_joints and not seen[TORSO].all():
            continue
        b = person_bbox(kpts[i], scores[i], min_conf)
        if b is not None:
            cands.append((i, b, (b[2] - b[0]) * (b[3] - b[1]), np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])))
    if not cands:
        return None, 0, None
    if prev_center is None:
        best = max(cands, key=lambda c: c[2])
    else:
        best = min(cands, key=lambda c: np.linalg.norm(c[3] - prev_center))
    # duplicate detections of the same body overlap the main box: only distinct boxes count as people
    distinct = 1 + sum(1 for c in cands if c is not best and _overlap_frac(c[1], best[1]) < 0.5)
    return best[0], distinct, best[3]


def _overlap_frac(a, b):
    """Intersection area / area of the smaller box."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / smaller if smaller > 0 else 1.0


# ----------------------------------------------------------------- extraction

class PoseExtractor:
    def __init__(self, cfg):
        from rtmlib import Body  # heavy import; models auto-download on first use

        p = cfg["pose"]
        self.body = Body(mode=p["mode"], to_openpose=False, backend=p["backend"], device=p["device"])
        self.cfg = p

    def run(self, frames, writer_factory=None):
        """frames: iterator of (t, BGR). Returns dict with t, kpts, scores, img_hw, people."""
        p = self.cfg
        ts, ks, ss = [], [], []
        multi_frames, prev_center, last_kept, hw, writer = 0, None, -1e9, None, None
        min_dt = 1.0 / p["max_fps"] - 1e-6
        for t, img in frames:
            if t - last_kept < min_dt:
                continue
            last_kept = t
            hw = hw or img.shape[:2]
            kp, sc = self.body(img)
            kp, sc = np.asarray(kp).reshape(-1, 17, 2), np.asarray(sc).reshape(-1, 17)
            idx, n_valid, prev_center_new = select_main(kp, sc, prev_center, p["min_conf"], p["min_person_joints"])
            if idx is None:
                ks.append(np.zeros((17, 2), np.float32))
                ss.append(np.zeros(17, np.float32))
            else:
                prev_center = prev_center_new
                ks.append(kp[idx].astype(np.float32))
                ss.append(sc[idx].astype(np.float32))
                multi_frames += n_valid >= 2
            ts.append(t)
            if writer_factory:
                writer = writer or writer_factory(img.shape[1], img.shape[0])
                writer.write(draw_skeleton(img, ks[-1], ss[-1], p["min_conf"]))
        if writer is not None:
            writer.release()
        if not ts:
            raise RuntimeError("no frames read")
        people = "multi" if multi_frames / len(ts) >= p["multi_frac"] else "single"
        return dict(t=np.array(ts, np.float64), kpts=np.stack(ks), scores=np.stack(ss),
                    img_hw=np.array(hw, np.int32), people=np.array(people))


def draw_skeleton(img, kpts, scores, min_conf):
    out = img.copy()
    for a, b in COCO_EDGES:
        if scores[a] >= min_conf and scores[b] >= min_conf:
            cv2.line(out, tuple(map(int, kpts[a])), tuple(map(int, kpts[b])), (0, 255, 0), 3)
    for j in range(17):
        if scores[j] >= min_conf:
            cv2.circle(out, tuple(map(int, kpts[j])), 5, (0, 0, 255), -1)
    return out


def extract_clip(extractor, clip, cfg, events, overlay_dir=None):
    """Extract one manifest row and write its .npz. Returns the people flag."""
    reader = READERS[clip["dataset"]]
    writer_factory = None
    if overlay_dir:
        Path(overlay_dir).mkdir(parents=True, exist_ok=True)
        out_mp4 = str(Path(overlay_dir) / f"{clip['clip_id']}.mp4")
        writer_factory = lambda w, h: cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    res = extractor.run(reader.read_frames(ROOT / clip["raw_path"]), writer_factory)
    labels, _ = frame_labels({**clip, "raw_path": ROOT / clip["raw_path"]}, res["t"], cfg, events)
    out = ROOT / clip["keypoints_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, labels=labels.astype(np.int8), **res)
    return str(res["people"])


def pick_clips(df, args):
    if args.clip_id:
        return df[df.clip_id.isin(args.clip_id)]
    if args.dataset:
        df = df[df.dataset.isin(args.dataset)]
    if not args.overwrite:
        df = df[~df.keypoints_path.map(lambda p: (ROOT / p).exists())]
    if args.limit:  # balanced over (dataset, activity), reproducible
        rng = random.Random(args.seed)
        groups = [g.index.tolist() for _, g in df.groupby(["dataset", "activity"])]
        picked = []
        for g in groups:
            rng.shuffle(g)
            picked += g[: max(1, args.limit // max(1, len(groups)))]
        df = df.loc[sorted(picked)]
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", nargs="*", help="fallvision upfall urfd gmdcsa24")
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--limit", type=int, help="total clips, spread evenly over dataset x activity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--overlay", action="store_true", help="also write skeleton videos to data/debug/overlays")
    args = ap.parse_args()

    cfg = load_config(args.config)
    manifest_path = ROOT / cfg["paths"]["manifest"]
    df = pd.read_csv(manifest_path, keep_default_na=False)
    todo = pick_clips(df, args)
    print(f"{len(todo)} clip(s) to extract")
    if todo.empty:
        return
    events = load_manual_events(ROOT / cfg["paths"]["annotations"])
    extractor = PoseExtractor(cfg)
    overlay_dir = ROOT / "data" / "debug" / "overlays" if args.overlay else None
    for _, clip in tqdm(todo.iterrows(), total=len(todo)):
        try:
            people = extract_clip(extractor, clip.to_dict(), cfg, events, overlay_dir)
            df.loc[df.clip_id == clip.clip_id, "people"] = people
        except Exception as e:  # noqa: BLE001 - keep going, report at the end
            print(f"FAILED {clip.clip_id}: {e}")
    df.to_csv(manifest_path, index=False)


if __name__ == "__main__":
    main()
