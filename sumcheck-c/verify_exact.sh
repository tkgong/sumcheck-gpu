#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_ROOT="/home/tkgong/sumcheck/sumcheck-rs"
NV="${1:-10}"
OUT_FILE="$ROOT/rust_gkr_instance_nv${NV}.txt"

if [ -f "$HOME/.cargo/env" ]; then
  . "$HOME/.cargo/env"
fi

cmake -S "$ROOT" -B "$ROOT/build" >/dev/null
cmake --build "$ROOT/build" >/dev/null

(
  cd "$RUST_ROOT/sumcheck-benches"
  cargo +nightly run --quiet --bin dump_gkr_instance -- "$NV" > "$OUT_FILE"
)

"$ROOT/build/gkr_round_equiv" "$OUT_FILE"
