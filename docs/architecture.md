# Architecture

Rust powers the server and dashboard. Python and PyTorch support offline model development in `ml/`.

## Local dashboard

`fall-server` links `fall-frontend` as a Rust library. Both crates use `fall-proto` for the
simulation state. Axum serves rendered HTML and embedded CSS over loopback. Each replay URL
identifies the scenario, elapsed second and playback mode. The simulator has no connection
to camera capture, incident storage or SOS delivery.

## Planned live data flow

```
USB camera ──frames──> fall-server worker thread (Rust)
                         ├─ ort: rtmpose.onnx -> 17 keypoints
                         ├─ fall-core: 15 fps resample -> features -> FallClassifier -> 60 s state machine
                         └─ events ──> PostgreSQL (+ local SQLite retry spool) ──> SOS adapter
browser <──/ws/live + /api/camera/stream (local only)── fall-server (axum)
```

Offline (Python): `ml/data/raw` -> `falldetect.manifest` -> `falldetect.pose` -> `falldetect.pose_features`
-> PyTorch training -> ONNX export (`rtmpose.onnx`, `temporal_classifier.onnx`, `feature_config.json`)
+ golden test vectors -> consumed by `backend/`.

## The Rust/Python boundary

Python never runs in production, and Rust never trains. They meet only through **files**:

| artifact (written by `ml/`) | read by `backend/` |
|---|---|
| `*.onnx` models | `ort` inference in `fall-server` / `fall-core` |
| `feature_config.json` (target_fps, min_conf, feature version, window length) | `fall-core` at startup |
| golden `.json`/`.npz` vectors (keypoints in -> resampled clip + features out) | `fall-core` parity tests |

`fall-core` re-implements `resample_clip` and `build_features` in Rust. The Python code in `ml/` is the
**reference**: any change to it must regenerate the golden vectors, and `cargo test` fails until the Rust side
matches. This is what prevents training/serving skew. Neither side fills in missing joints: see
[ADR 0001](adr/0001-no-keypoint-interpolation.md).

## Folder responsibilities

| folder | owns | must not |
|---|---|---|
| `ml/` | datasets, pose extraction, reference feature math, PyTorch training, ONNX + golden export | contain server, DB or web code |
| `backend/` | Rust workspace: `fall-proto` (wire types), `fall-core` (pure logic), `fall-server` (I/O) | change feature math without matching golden vectors |
| `frontend/` | Rust rendering and styles using shared `fall-proto` types | talk to DB/ML directly |
| `database/` | DB container init, seeds, backup/restore scripts | contain secrets |
| `deploy/` | compose files, reverse proxy, env templates | contain secrets |

## Rules

1. **Dependency direction:** `fall-server -> fall-frontend -> fall-proto`. The inference pipeline uses `fall-server -> fall-core`.
   `fall-core` does no I/O (no files, network, DB, clock reads it isn't given), so it is fully unit-testable.
2. **Camera capture and inference run on a dedicated OS thread**, never on a Tokio worker; the latest result is
   published through a `watch`/bounded `broadcast` channel so slow clients drop stale frames instead of lagging.
3. **Wire contracts are additive:** new fields are `Option<T>` with `#[serde(default)]`.
4. **Raw video never leaves the machine.** Only the escalation (after the 60 s window) goes out.
5. **No data, weights or secrets in git.** Only `ml/data/manifest.csv` and `ml/data/annotations/` are versioned.

## Decisions

Record significant choices in `docs/adr/NNNN-title.md` (context, decision, consequences).
