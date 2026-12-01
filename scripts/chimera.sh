#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=9ce7771455630d616f29a4aa5cf1e152643ddb75
mkdir -p .chimera public/engine
if [[ ! -d .chimera/source/.git ]]; then
  git init -q .chimera/source
fi
if ! git -C .chimera/source cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C .chimera/source fetch --quiet --depth 1 https://github.com/jamesondh/chimera-vocal-synth.git "$revision"
fi
git -C .chimera/source archive "$revision" LICENSE Cargo.toml crates/chimera crates/chimera-wasm public/data/cmudict.txt.gz public/data/CMUDICT-LICENSE.txt | tar -x -C .chimera
# Build only the engine and browser ABI. The upstream CLI and DAW plugin are separate targets.
sed -i 's/^members = .*/members = ["crates\/chimera", "crates\/chimera-wasm"]/' .chimera/Cargo.toml
cp scripts/chimera.Cargo.lock .chimera/Cargo.lock
if [[ "${1:-}" == "--test" ]]; then
  cargo test --locked --manifest-path .chimera/Cargo.toml -p chimera-wasm --test realtime
  cargo test --locked --manifest-path .chimera/Cargo.toml -p chimera --test airway --test analysis
fi
cargo build --locked --manifest-path .chimera/Cargo.toml -p chimera-wasm --release --target wasm32-unknown-unknown
cp .chimera/target/wasm32-unknown-unknown/release/chimera_wasm.wasm public/engine/
cp .chimera/LICENSE public/engine/CHIMERA-LICENSE.txt
cp .chimera/public/data/{cmudict.txt.gz,CMUDICT-LICENSE.txt} public/engine/
