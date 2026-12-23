# Rust workspace

`fall-server` serves the [Rust dashboard](../frontend/README.md) on loopback. The simulator uses
scripted transitions. The camera, inference, database services and SOS adapter below are planned.
Offline training produces model files and golden test vectors in `../ml`.

```
backend/
├── Cargo.toml                  # [workspace]
├── crates/
│   ├── fall-proto/             # Rust types shared with the dashboard, including simulation frames
│   ├── fall-core/              # pure logic, no I/O:
│   │   ├── resample            #   15 fps resampler (port of falldetect.features.resample_clip)
│   │   ├── features            #   Feature Set A/B/C (port of falldetect.pose_features)
│   │   ├── classifier          #   FallClassifier trait: HeuristicFallDetector, OnnxFallDetector
│   │   ├── state_machine       #   NORMAL -> POTENTIAL_FALL -> FALL_CONFIRMED -> ESCALATED
│   │   └── tests/golden        #   parity tests against vectors exported by ml/
│   └── fall-server/            # Axum server for /, /simulator and /dashboard.css
│       ├── api/                #   axum routes: auth, contacts, incidents, /ws/live, /api/camera/stream
│       ├── camera/             #   capture + ort inference on a dedicated thread
│       ├── db/                 #   sqlx Postgres pool + rusqlite offline spool
│       └── sos/                #   SMS/voice adapter trait + mock
└── migrations/                 # sqlx migrations (the server owns the schema)
```
