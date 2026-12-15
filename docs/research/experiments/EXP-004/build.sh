#!/usr/bin/env bash
set -euo pipefail
root="$HOME/.cache/canopy-lite-research"
export PATH="$root/toolchain/bin:$PATH" CARGO_HOME="$root/cargo-home" CARGO_NET_OFFLINE=true RUSTFLAGS=""
exp="$(realpath "$(dirname "$0")/..")"
out="$root/exp004"
deps="$root/target-cpu/release/deps"
cd "$out/base"
cargo build --offline --locked --release -j2 -p kinetic-server --target-dir "$root/target-cpu" \
    --message-format=json > "$out/$1.jsonl"
for client in inference-probe weight-locality; do
    args=()
    for lib in kinetic_cpu kinetic_quant kinetic_server kinetic_gguf kinetic_models rayon serde_json; do
        artifact=$(python3 - "$lib" "$out/$1.jsonl" <<'PY'
import json, sys
with open(sys.argv[2]) as records:
    paths = {f for r in map(json.loads, records) if r['reason'] == 'compiler-artifact'
             and r['target']['name'] == sys.argv[1] for f in r['filenames'] if f.endswith('.rlib')}
assert len(paths) == 1, paths
print(paths.pop())
PY
)
        args+=(--extern "$lib=$artifact")
    done
    src="$exp/EXP-002/inference-probe.rs"
    if [[ $client == weight-locality ]]; then src="$exp/EXP-003/weight-locality.rs"; fi
    rustc --edition=2021 -C opt-level=3 -C lto=thin -C codegen-units=1 -L "dependency=$deps" \
        "${args[@]}" "$src" -o "$out/$client-$1"
    sha256sum "$out/$client-$1"
done
