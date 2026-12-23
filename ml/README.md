# AI Fall Detector: ML (`falldetect` package)

Camera video -> pose keypoints (RTMPose, COCO-17) -> temporal classifier (other / fall / fallen).
This folder currently covers: dataset readers, manifest, pose extraction, labels, features.
This is the offline side (Python + PyTorch). The Rust backend does not import it: it consumes the ONNX models,
`feature_config.json` and golden test vectors exported from here, and its parity tests keep the Rust feature math equal to this reference.

Set up once, from `ml/`, with a venv:

```powershell
cd ml
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # installs falldetect (editable) + pytest
```

All paths below are relative to `ml/` (that is `falldetect.config.ROOT`), so the commands work from any folder.
Raw datasets go in `ml/data/raw/` (gitignored).

## 1. Tests

```powershell
python -m pytest -q
```
Covers the GMDCSA annotation parser and timestamp resampling.

## 2. Manifest (walks `data/raw`, writes `data/manifest.csv`)

```powershell
python -m falldetect.manifest
```
Prints clips per dataset/activity/split. Safe to re-run as you download more data (keeps the
`people` column). Datasets not downloaded yet simply show 0.

Expected raw layout (what each reader looks for):

| dataset | under `data/raw/...` |
|---|---|
| fallvision | `fallvision/**/f_raw_<b/c/s>_N/*.mp4` (folder = label) |
| upfall | folders `Subject{S}Activity{A}Trial{T}Camera{C}/` of PNGs (only Camera 2 is used) |
| urfd | `fall-XX-cam0-rgb.zip` / `adl-XX-cam0-rgb.zip` (or extracted folders), `*-data.csv`, `urfall-cam0-falls.csv`, `urfall-cam0-adls.csv` |
| gmdcsa24 | `Subject N/{Fall,ADL}/*.mp4` and `Subject N/{Fall,ADL}.csv` |

## 3. Pose extraction (`data/keypoints/<clip_id>.npz`)

```powershell
python -m falldetect.pose --dataset fallvision --limit 20 --overlay   # balanced sample + skeleton videos
python -m falldetect.pose --clip-id urfd_fall-01 --overlay            # one specific clip
python -m falldetect.pose --dataset gmdcsa24                          # everything for a dataset
```
- `--overlay` writes `data/debug/overlays/<clip_id>.mp4`: **look at 5 of them** (skeleton on the person, not the bystander).
- Already-extracted clips are skipped unless `--overwrite`. First run downloads the ONNX models (~200 MB).
- The first frame picks the largest person, later frames the person nearest to the previous one. `people` = `multi`
  if two or more valid people show up in >=10% of frames (written back to the manifest).
- Frames above `pose.max_fps` (15, same as the training rate) are dropped while reading, so 60/120 fps clips are not processed in full.
- `.npz`: `t` (s), `kpts` (T,17,2 px), `scores`, `labels` (0 other, 1 fall, 2 fallen, **-1 unknown**), `img_hw`, `people`.

## 4. Labels (`src/falldetect/labels.py`)

| dataset | source | label_source |
|---|---|---|
| gmdcsa24 | text segments in `Fall.csv`/`ADL.csv`; "Falling" -> first 1.2 s fall, rest fallen | segment |
| urfd | per-frame depth labels (-1/0/1 -> 0/1/2), mapped to RGB frames by nearest timestamp | frame |
| fallvision | folder = fall/adl. **Clip-level only**: last 1 s of a fall clip = fall, before = other | clip |
| upfall | ADL trials = 0. Fall trials stay **-1 (unknown)** until onset/landing are marked | pending / manual |

Marking onsets: add rows `clip_id,onset_s,landing_s` (seconds from the first frame) to
`data/annotations/manual_events.csv`, then re-run `python -m falldetect.pose --clip-id ... --overwrite`.
A row there overrides any dataset's own labels (before onset = other, onset..landing = fall, after = fallen).
Windows labelled -1 must be skipped by the window builder.

## Things to know

- **FallVision file-name letters (D/N/M) are not fall/non-fall.** Frames from D, N and M clips all show falls from bed/sofa/chair.
  The archive folder (`f_raw_*`) is the label. The 954 clips downloaded so far are all falls, so you still need non-fall
  videos (other FallVision archives, UP-Fall ADLs, URFD ADLs, GMDCSA ADLs) before training anything.
- FallVision has 31 recordings stored twice (plain + `_anonymized`/`_resized`); only one is kept. ` - Copy` files are ignored.
- URFD: the layout of `*-data.csv` was not available when this was written. `urfd.frame_times` looks for a plausible
  time column and otherwise assumes 30 fps (and warns). Check the warnings the first time you run URFD.
- GMDCSA: the CSV layout is not assumed; every non-annotation cell of a row is treated as a possible clip name.
