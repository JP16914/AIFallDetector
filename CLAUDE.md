# AI Fall Detector

## Rust on Windows

This checkout uses a project-local stable Rust MSVC toolchain in `.rust-local/`, with Cargo, rustfmt, and Clippy. From the repository root, set these PowerShell variables before running Rust commands:

```powershell
$rustLocal = Join-Path (Get-Location).Path '.rust-local'
$env:CARGO_HOME = Join-Path $rustLocal 'cargo'
$env:RUSTUP_HOME = Join-Path $rustLocal 'rustup'
$env:Path = "$(Join-Path $env:CARGO_HOME 'bin');$env:Path"
```

Rust Anything is registered with Claude Code. Start a new Claude Code session to load the MCP server and workflow skill.
