# Rust dashboard

`fall-frontend` renders the dashboard as HTML in Rust. The Axum server embeds
`src/dashboard.css` in the binary and serves it at `/dashboard.css`. The browser
uses links and HTTP refresh to advance playback. All state lives in the URL.

Follow the [dashboard quick start](../README.md#run-the-dashboard). The camera view
starts offline. Choose **Open simulator**, select **Fall** or **Recovery**, then
press **Play** or jump to a stage. The scripted replay never sends alerts.

Both scenarios confirm a fall at 5 seconds. Recovery returns to standing at 25 seconds.
The fall scenario reaches simulated escalation at 65 seconds, after a full 60-second
verification window. Each step corresponds to one simulated second.

Run the HTTP integration tests from the repository root with the Rust toolchain loaded.

```powershell
cargo test --locked --manifest-path backend/Cargo.toml -p fall-server --test dashboard
```
