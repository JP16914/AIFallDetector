"""Step 3: walk data/raw -> data/manifest.csv

    python -m falldetect.manifest
Safe to re-run: `people` (filled in by pose extraction) is preserved for clips already in the file.
"""
import argparse

import pandas as pd

from .config import ROOT, load_config, rel
from .readers import READERS

COLUMNS = ["clip_id", "dataset", "subject", "session", "camera", "raw_path", "keypoints_path",
           "activity", "fall_origin", "fall_direction", "label_source", "people", "split", "license"]


def split_for(dataset: str, subject: str, cfg: dict) -> str:
    s = cfg["splits"]
    if dataset == "gmdcsa24":
        subj = int(subject) if str(subject).isdigit() else None
        if subj in s["gmdcsa24"]["val_subjects"]:
            return "val"
        if subj in s["gmdcsa24"]["test_subjects"]:
            return "test"
    return s["default"]


def build(cfg: dict) -> pd.DataFrame:
    raw = ROOT / cfg["paths"]["raw"]
    rows = []
    for name, reader in READERS.items():
        clips = reader.discover(raw, cfg)
        print(f"{name:11s} {len(clips):5d} clips")
        for c in clips:
            rows.append({
                "clip_id": c.clip_id, "dataset": c.dataset, "subject": c.subject,
                "session": c.session, "camera": c.camera, "raw_path": rel(c.raw_path),
                "keypoints_path": f"{cfg['paths']['keypoints']}/{c.clip_id}.npz",
                "activity": c.activity, "fall_origin": c.fall_origin, "fall_direction": c.fall_direction,
                "label_source": c.label_source, "people": "", "split": split_for(c.dataset, c.subject, cfg),
                "license": c.license,
            })
    df = pd.DataFrame(rows, columns=COLUMNS)
    dup = df.clip_id.duplicated()
    if dup.any():
        raise ValueError(f"duplicate clip_ids: {df.clip_id[dup].tolist()[:5]}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = ROOT / cfg["paths"]["manifest"]
    df = build(cfg)
    if out.exists():
        old = pd.read_csv(out, keep_default_na=False).set_index("clip_id")["people"]
        df["people"] = df.clip_id.map(old).fillna("")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")
    print(df.groupby(["dataset", "activity", "split"]).size().to_string())


if __name__ == "__main__":
    main()
