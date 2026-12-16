#!/usr/bin/env bash
# Build and install the native safety engine into the active virtualenv:  bash rust/build.sh [venv-path]
set -euo pipefail
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"   # a CI runner may already have cargo on PATH without this file
command -v cargo >/dev/null || { echo "cargo not found: install Rust (https://rustup.rs)" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VIRTUAL_ENV="${1:-${VIRTUAL_ENV:-$HOME/wmo}}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/cargo-target}"   # build outside a Windows-mounted tree: much faster
cd "$HERE/worldsafety"
maturin develop --release
python -c "import worldsafety; print('worldsafety native engine OK')"
