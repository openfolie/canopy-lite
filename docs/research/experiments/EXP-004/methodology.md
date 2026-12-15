# EXP-004 · One-token Q5_0 on Alder Lake

2026-12-15 IST · experiment/exp-004-q5-vnni · base `e2ebfa0d9c2dbf73a14ead9847b9c5138babeae8`. The engine tree matches published main at `29086d1`. Only [avx2_legacy.rs](../../../../crates/kinetic-cpu/src/kdot/avx2_legacy.rs) and [tests.rs](../../../../crates/kinetic-cpu/src/kdot/tests.rs) differ in the candidate engine.

## Hypothesis and decision

[EXP-003](../EXP-003/results.md) found 56% of two-P-core samples and 40% of mixed samples in Q5_0. Rotating gate/up weights retained about 95% of hot throughput. The sampled implementation reconstructs five-bit weights, multiplies them by signed activation bytes, combines adjacent pairs and subtracts a zero-point adjustment. We tested whether combining the integer multiply, reduction and offset into AVX-VNNI improves 128-step resident decode. The sampling percentages give no wall-time bound on the removable portion. No numerical speedup target was assumed.

Each 22-byte block encodes 32 weights. For stored unsigned bytes w and signed activations x, the integer sum is Σ(w·x) − 16Σx. Seed the low i32 lane with −16Σx before the dot. Even the old saturating pair sum is bounded by 2 × 31 × 128 = 7,936, within i16. The eight lanes, block scales, floating-point order, row bounds and tail handling stay the same. The candidate requires the existing AVX2, FMA and F16C guard plus runtime AVX-VNNI. A separate ISA path costs code space and maintenance. No repacked weights, extra buffers or changed precision. The [Rust intrinsic](https://doc.rust-lang.org/core/arch/x86_64/fn._mm256_dpbusd_avx_epi32.html) is stable since 1.89.

The alternatives of repacking weights and changing worker scheduling introduce independent variables. Only consider the candidate for integration if bit parity holds and paired whole-model throughput improves reproducibly. Keep the control as the rollback point. Reverting the two source edits restores the previous implementation independently of the research records.

## Protocol

Intel i7-1255U, Debian 13, AC balanced, Rust 1.96.1, offline release CPU server, empty RUSTFLAGS, thin LTO, one codegen unit. Same [EXP-002 model and settings](../EXP-002/methodology.md), verified SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. Both variants use the same archived source directory, compiler, crate selection and current experiment clients. Use a fresh cache subdirectory for each reproduction. Run from the candidate checkout.

```bash
exp=docs/research/experiments/EXP-004
cache="$HOME/.cache/canopy-lite-research/exp004"
mkdir -p "$cache/base"
git archive e2ebfa0 | tar -x -C "$cache/base"
timeout 300 taskset -c 0,2 bash "$exp/build.sh" control
cp crates/kinetic-cpu/src/kdot/{avx2_legacy,tests}.rs "$cache/base/crates/kinetic-cpu/src/kdot/"
timeout 300 taskset -c 0,2 bash "$exp/build.sh" vnni
timeout --kill-after=5s 6m python3 "$exp/run.py" > "$exp/trials.jsonl"
python3 "$exp/summarize.py" > "$exp/summary.json"
```

[Runner](run.py) reuses the earlier AC, residency, memory, swap, pressure, throttle and timeout checks. Each process is fresh with the model warm. Compare CPUs 0,2 separately from 0,2,4–11. Alternate variant order and mask order on successive repetitions. First compare every logit as a little-endian f32 digest for prompt ID 0. Run four paired [gate/up trials](../EXP-003/weight-locality.rs) per mask, with five samples per pattern per process. Compare process medians. Run six pairs per mask with greedy seed 42 and 128 decode advances, checking all 129 IDs against EXP-002. Subtract the first-callback counter probe as in EXP-002. Finish with a single pp512 correctness pair per mask. Each percent change is 100 × (candidate/control − 1) within a pair. Report the median of those ratios separately from the two sample medians. One prefill pair only checks for gross anomalies.

## Isolated row and CPU tests

Astra 6.3 tested the first 616 bytes of blk.0.ffn_gate.weight with a fixed 896-element input. The [standalone harness](row/row.rs) invokes two function pointers from the same binary, using the one-vector AVX2 batch entry as reference. Each timed sample repeats 300,000 hot calls. Exclude warmup pair zero, alternate order, report 12 paired ratios of AVX2 time over VNNI time. Each core runs one process. This measures a hot row and includes entry point and code generation differences. It excludes packing activations and thread scheduling. The journal copy of the build script derives the scratch directory from its location. Paths in logs are abbreviated.

```bash
research="$HOME/.cache/canopy-lite-research"
scratch=$(mktemp -d "$research/exp004-kernel.XXXXXX")
cp "$exp"/row/{build.sh,guard.py,run.py,row.rs} "$scratch/"
ln -s "$PWD"/crates/kinetic-cpu/src/{kdot,kdot.rs,q8.rs,q8k.rs} "$scratch/"
PATH="$research/toolchain/bin:$PATH" CARGO_HOME="$research/cargo-home" \
  CARGO_TARGET_DIR="$research/target-cpu-tests" RAYON_NUM_THREADS=2 \
  python3 "$scratch/guard.py" 150 taskset -c 0,2 cargo test --offline --locked \
  --release -p kinetic-cpu -j 2 -- --test-threads=1
bash "$scratch/build.sh"
timeout 60s python3 "$scratch/run.py"
```

## Release binary checks

```bash
nm -nSC "$cache/inference-probe-control" | rg 'avx2_legacy::q5_0'
nm -nSC "$cache/inference-probe-vnni" | rg 'avx2_legacy::q5_0'
objdump -dC --start-address=0x193660 --stop-address=0x193a6d "$cache/inference-probe-control"
objdump -dC "$cache/inference-probe-vnni" | rg 'vpdpbusd'
```

The control's single-vector body contains vpmaddubsw at 0x19399a, vpmaddwd at 0x1939a0 and vpsubd at 0x1939ba. The candidate retains a 0x40d-byte fallback and adds a 0x6f4-byte q5_0_vnni body at 0x19a7c0. Eight static VEX vpdpbusd sites from 0x19a8f3 through 0x19ae1d use activation offsets 0 through 224 in steps of 32 bytes. This matches the standalone finding that LLVM also unrolled the inner loop. The comparison measures the entire compiled implementation. An instruction-specific attribution would require an equally unrolled AVX2 control.

| Probe | SHA-256 |
| --- | --- |
| Inference control | `8c17f373e470986c0bf1d4165c537daa561e4504349efebb65b8d8d3345cf64b` |
| Inference candidate | `ce1aa5ad191baf85269512a1f0cc9677dd258e5da24c919fbdb484954b122132` |
| Gate/up control | `38fd0eb7883f0d4ffadf102669ae8b35557335f896db145f5ceb3c57c8e33e24` |
| Gate/up candidate | `0a14dbc11a96a71c859db74b0c0dec4898303dfdbe8b4cecf2af46d0a041435b` |

## Independent decode repeat

On 2026-12-15 IST, a second Astra 6.3 session verified the model and both inference probe hashes and ran 24 fresh processes on the same machine. The repeat uses the original binaries, reversing the initial variant order. The candidate engine is recorded in commit `84485ae` on top of `29086d1`. The command below reproduces the repeat in a fresh output directory within the experiment checkout. Preserve the recorded JSON files before rerunning.

```bash
exp=docs/research/experiments/EXP-004
timeout --kill-after=5s 5m python3 - "$exp/run.py" > "$exp/repeat.jsonl" <<'PY'
import runpy
import sys

suite = runpy.run_path(sys.argv[1])
masks = suite["masks"]
for trial in range(1, 7):
    for mask in masks if trial % 2 else reversed(masks):
        order = ("vnni", "control") if trial % 2 else ("control", "vnni")
        first, second = [suite["run"](v, mask, trial, "decode") for v in order]
        assert first == second
PY
python3 "$exp/summarize.py" --repeat > "$exp/repeat-summary.json"
```
