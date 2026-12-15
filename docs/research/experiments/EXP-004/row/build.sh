set -eu
research="$HOME/.cache/canopy-lite-research"
scratch="$(dirname "$0")"
deps="$research/target-cpu-tests/release/deps"
"$research/toolchain/bin/rustc" --edition=2021 -C opt-level=3 -C codegen-units=1 --emit=link,asm -L dependency="$deps" \
 --extern half="$(find "$deps" -name 'libhalf-*.rlib' -print -quit)" \
 --extern kinetic_quant="$(find "$deps" -name 'libkinetic_quant-*.rlib' -print -quit)" \
 --extern kinetic_gguf="$(find "$deps" -name 'libkinetic_gguf-*.rlib' -print -quit)" \
 "$scratch/row.rs" --out-dir "$scratch"
