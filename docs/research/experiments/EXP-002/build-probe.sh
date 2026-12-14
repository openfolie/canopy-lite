#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ( "$1" != cpu && "$1" != vulkan ) ]]; then
  echo "usage: build-probe.sh cpu|vulkan CARGO_TARGET_DIR OUTPUT" >&2
  exit 2
fi

target_dir="$2/release/deps"
args=(-L "dependency=$target_dir")
features=(--no-default-features)
if [[ "$1" == vulkan ]]; then
  args+=(--cfg vulkan)
  features+=(--features vulkan)
fi
cargo build --locked --release -j 2 -p kinetic-cli --target-dir "$2" \
  "${features[@]}" --message-format=json > "$2/probe-artifacts.jsonl"
for library in kinetic_gguf kinetic_models kinetic_server rayon serde_json; do
  artifact="$(python3 - "$library" "$2/probe-artifacts.jsonl" <<'PY'
import json
import sys
name, path = sys.argv[1:]
with open(path) as records:
    artifacts = {file for row in map(json.loads, records)
                 if row["reason"] == "compiler-artifact" and row["target"]["name"] == name
                 for file in row["filenames"] if file.endswith(".rlib")}
if len(artifacts) != 1:
    raise SystemExit(f"expected one active artifact for {name}, got {artifacts}")
print(artifacts.pop())
PY
)"
  args+=(--extern "$library=$artifact")
done

rustc --edition=2021 -C opt-level=3 -C lto=thin -C codegen-units=1 "${args[@]}" \
  "$(dirname "$0")/inference-probe.rs" -o "$3"
