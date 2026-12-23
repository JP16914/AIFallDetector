# AI Fall Detector

The local dashboard replays fall and recovery scenarios. Live camera inference and alert delivery are planned.

Rust powers the server and renders the web dashboard. Python and PyTorch handle offline model development in `ml/`.

## Repository layout

| folder | what lives there | status |
|---|---|---|
| [`ml/`](ml/README.md) | `falldetect` Python package (offline): dataset readers, pose extraction, labels, reference features, PyTorch training, ONNX export | active |
| [`backend/`](backend/README.md) | Rust workspace with the Axum server, replay scenarios, and feature extraction | active |
| [`frontend/`](frontend/README.md) | Rust-rendered web dashboard and simulator | active |
| [`database/`](database/README.md) | PostgreSQL init scripts, seeds, backup/restore | planned |
| [`deploy/`](deploy/README.md) | Docker Compose, nginx, per-environment config | planned |
| [`docs/`](docs/architecture.md) | Architecture, decisions (ADRs) | active |

How the parts depend on each other, and the rules that keep them separate: [docs/architecture.md](docs/architecture.md).

## Run the dashboard

From the repository root in PowerShell, use the local Rust toolchain described in [AGENTS.md](AGENTS.md).

```powershell
$rustLocal = Join-Path (Get-Location).Path '.rust-local'
$env:CARGO_HOME = Join-Path $rustLocal 'cargo'
$env:RUSTUP_HOME = Join-Path $rustLocal 'rustup'
$env:Path = "$(Join-Path $env:CARGO_HOME 'bin');$env:Path"
cargo run --locked --release --manifest-path backend/Cargo.toml -p fall-server
```

Open [the dashboard](http://127.0.0.1:8080/) or [the simulator](http://127.0.0.1:8080/simulator).
Append `-- --port 8081` to the Cargo command to use a different port. Press Ctrl+C to stop.

## Quick start (ML)

```powershell
cd ml
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```
