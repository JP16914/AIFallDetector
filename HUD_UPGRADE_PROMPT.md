# Role & Goal
Act as a Principal Computer Vision Systems Engineer (Rust + ONNX Runtime) and Staff UI/UX Engineer. Build and upgrade this single-camera fall detection platform into a 60 FPS, aerospace-grade Edge-Vision HUD with zero-allocation Rust hot paths and zero breaking changes across the monorepo:
- `ml/` (existing Python package `falldetect`: offline datasets, pose/feature reference math, training, golden parity fixtures, and ONNX export)
- `backend/` (Rust Cargo workspace replacing the old planned FastAPI layout: `fall-proto`, `fall-core`, and `fall-server` using `axum`, `tokio`, `sqlx`, `ort`, `rusqlite`, and `ts-rs`)
- `frontend/` (React + Vite + TypeScript Edge-Vision HUD consuming auto-generated TS types from `backend/crates/fall-proto`)
- `database/` (PostgreSQL init SQL, seeds, backups)
- `deploy/` (Docker Compose, nginx, `.env.example`)
- `docs/architecture.md` (data flow, wire contracts, Rust/Python dependency rules)

# Hard Non-Breaking Invariants
1. Keep `ml/` (`falldetect`) completely intact: do NOT break existing 15 fps resampling (`features.py`), Feature Set A/B/C math (`pose_features.py`), dataset readers, or `ml/tests/` pytest suites. Achieve 60 FPS HUD smoothness purely by interpolating rendered Canvas skeleton joints in `frontend/` between 15 fps Rust inference ticks.
2. Strict Rust/Python boundary:
   - `ml/` stays offline Python (training, evaluation, exporting `rtmpose.onnx`, `temporal_classifier.onnx`, `feature_config.json`, and golden `.json`/`.npz` test vectors).
   - `backend/` is 100% Rust at runtime:
     - `backend/crates/fall-proto`: shared wire structs/enums + `ts-rs` (behind `ts-export` feature) exporting TypeScript bindings straight into `frontend/src/generated/`.
     - `backend/crates/fall-core`: zero-I/O 15 fps resampler, Feature Set A/B/C extractor matching `ml/src/falldetect/pose_features.py`, 30-frame rolling window, pluggable `FallClassifier` trait (`HeuristicFallDetector` working today + `OnnxFallDetector` slot ready for trained weights), and the 60s passive escalation state machine, verified via golden parity tests against `ml/` fixtures.
     - `backend/crates/fall-server`: `axum` REST + `/ws/live` + `/api/camera/stream` MJPEG server, `sqlx` Postgres pool, `rusqlite` local offline WAL spool, isolated USB camera capture + `ort` inference worker thread (never blocking Tokio worker threads), and mockable SMS/voice SOS adapter.
3. Additive wire contracts only: any new HUD telemetry fields (`postural_angle_deg`, `motion_vector_mps`, `floor_contact_nodes`, `stillness_elapsed_ms`, `inference_ms`) must use `#[serde(default)] Option<T>` so contracts remain forward/backward compatible.
4. Local-first privacy & scale-to-zero readiness: raw USB camera video stays 100% local (zero cloud video streaming). Outbound alerts fire only after the 60s unresponsive escalation window completes.
5. Regression gate: all existing `ml/` pytest suites must pass unchanged alongside `cargo test --workspace` in `backend/` and `npm run typecheck && npm run build` in `frontend/`.

# Design System & Layout (`frontend/`, 100dvh, No Page Scroll)
- Theme: Obsidian dark glass (#090E1A shell, rgba(15,23,42,0.78) backdrop-blur panels, 1px subtle borders), crimson-coral alert glow (#FF4D4F), luminous coral-orange RTMPose-17 skeleton vectors (#FF7A45) with glowing nodes (#FFA940), Inter/Space Grotesk UI labels, and JetBrains Mono tabular numerals for all metrics/timers.
- Top Header (52px): Left = pulsing live dot + "FALLDETECTOR.AI // LIVE EDGE-ACCELERATED MONITORING" + 1-line FPS/latency/cam subtitle. Center = lock pill "100% LOCAL EDGE PROCESSING • NO CLOUD VIDEO • ZERO NETWORK DEPENDENCY". Right = compact user avatar, name, ID, Logged In status, inline Sign In / Sign Up & Sign Out links.
- Main Stage (~70% width): Single live local USB camera feed (`/api/camera/stream`) with zero text overlapping the person's body. Pixel-synced HTML5 Canvas drawing:
  1. 17-joint RTMPose skeleton overlay with confidence-weighted opacity.
  2. Coral-red targeting reticle with L-shaped corner brackets on POTENTIAL_FALL / FALL_CONFIRMED + bottom-left status pill "TARGET_01 // FALL CONFIRMED // ANALYZING STILLNESS".
  3. Three dark-glass leader-line callouts anchored outside the body: POSTURAL PLANE (deg + HORIZONTAL), MOTION VECTOR (m/s + STILLNESS VERIFIED), FLOOR CONTACT (n/4 NODES CONFIRMED).
  4. Bottom-right translucent sparkline widget: "STILLNESS TIMELINE (0s - 15s FLATLINE)".
- Right Sidebar (~30% width, 3 stacked cards):
  1. USER PROFILE: avatar, name, ID, role, Account Settings, Sign In / Sign Up, Sign Out (wired to Rust `axum` auth + Postgres `users`).
  2. EMERGENCY CONTACT: name, relationship, phone, "Primary Auto-SOS Target" badge, "SMS & Automated Voice SOS Active" (wired to Postgres `emergency_contacts`).
  3. AUTOMATED FALL NOTIFICATION (STRICT ZERO BUTTONS): passive alert card with NO Cancel / I'm OK / Call Now buttons. Resets automatically only if posture recovers to NORMAL. Support `showCountdownRing` setting: false = silent background 60s timer (no ticking digits shown); true = glowing radial countdown ring (00:42), STAGE 2/2 STILLNESS VERIFICATION, and auto-escalation notice.
- Bottom Telemetry Bar (36px): Left = camera/FPS/model/execution-provider/ms; Center = Stillness Elapsed Xs / 60s Safety Verification Window; Right = Emergency Target & Automated SOS status.

# 5-Stage Synchronized Flow
1. FALL DETECTED (RTMPose 17 joints + causal classifier threshold crossed)
2. STILLNESS ANALYSIS (horizontal posture angle ~88 deg, ~0.01 m/s motion vector, floor contact nodes)
3. 1-MIN COUNTDOWN (passive side notification + 60s window, silent or radial ring)
4. NO REACTION WINDOW (recovers to NORMAL if person gets up; escalates at 60s if unresponsive)
5. AUTO-ESCALATION (idempotent Postgres `incidents` upsert by `event_id` + `rusqlite` local retry spool -> automated SMS & voice SOS adapter)

# 100x Performance Mandates
- Frontend (`frontend/`): Never store per-frame keypoints or sparkline samples in React state. Write incoming `/ws/live` packets into pre-allocated `Float32Array` ring buffers inside a transient Zustand store / `useRef` and draw skeleton, reticle, leader callouts, and 15s sparkline in one 60 FPS `requestAnimationFrame` Canvas loop with linear joint interpolation between 15 fps Rust backend ticks. Re-render React ONLY on discrete state transitions (`NORMAL`/`POTENTIAL_FALL`/`FALL_CONFIRMED`/`ESCALATED`), auth updates, or 1 Hz elapsed-second ticks.
- Backend (`backend/`): Pre-allocate `ndarray` tensors and reuse frame buffers in the Rust camera worker; wire `ort` Execution Provider fallback chain (`TensorRT` -> `CUDA`/`DirectML`/`CoreML` -> `CPU`) behind Cargo features; use bounded `tokio::sync::broadcast` / `watch` channels on `/ws/live` to drop stale frames rather than queuing lag.
- Include a built-in Local Simulator Mode toggle in `frontend/` to test the full 5-stage fall -> stillness -> 60s countdown -> auto-escalation cycle without physically falling in front of the camera.

# Execution Sequence
1. Inspect existing repo files (`README.md`, `docs/architecture.md`, `ml/`, `backend/README.md`, `frontend/README.md`, `database/README.md`, `deploy/README.md`) and list exact files to create/modify before editing.
2. Implement `database/init/001_init.sql` (`users`, `emergency_contacts`, `incidents`), `deploy/docker-compose.yml`, and `deploy/.env.example`.
3. Scaffold and implement the Rust workspace in `backend/` (`fall-proto`, `fall-core`, `fall-server`), export TypeScript types to `frontend/src/generated/` via `ts-rs`, and update `backend/README.md` to reflect Rust instead of FastAPI.
4. Implement `frontend/` (Vite + React + TS + Tailwind): Vite `/api` and `/ws` proxy, `stores/telemetryBuffer.ts`, `components/hud/` (`TopHeader`, `VisionStage`, `SidebarProfile`, `SidebarEmergencyContact`, `PassiveFallAlert`, `BottomTelemetryBar`), `components/auth/AuthModal.tsx`, and Local Simulator Mode.
5. Update `docs/architecture.md` with the locked Rust/Python split and `/ws/live` telemetry contract, then run the full regression gate: `pytest` in `ml/`, `cargo test --workspace` in `backend/`, and `npm run typecheck && npm run build` in `frontend/`.
