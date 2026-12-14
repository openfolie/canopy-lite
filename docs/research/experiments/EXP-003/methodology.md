# EXP-003 · Resident CPU inference profile

Run on 2026-12-15 IST on the reference laptop at `2c3ec36a6e5f7a5377c71ba0fcf4ba61634de4cd`. The question was whether the ordinary dense CPU path spends its time in packed matrix kernels, waiting for workers, or waiting for weights. The experiment reused the Qwen2.5-0.5B-Instruct `Q4_K_M` model (SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`) and exact CPU client (SHA-256 `6409e2f731f6ecc81b9634c1496d59df7118d69f4fb081774c852fa0d56e0f7c`). The model was already downloaded and the binary already built. The Rust changes are experiment clients only. [Resident baseline method](../EXP-002/methodology.md)

## CPU samples

- Reuse the EXP-002 synthetic `pp512` and `tg128` requests. Validate the 512-ID prefill's chosen ID and all 129 decode outputs against EXP-002. The decode comparison times 128 subsequent model advances after the first chosen ID. Greedy decoding, warm file, fresh process and prompt state, no speculation or shortlist. Keep the two P-cores `0,2` and ten physical cores `0,2,4–11` as separate configurations. Sample and control run orders reverse on even repetitions. The controller runs on E-core 11 for the P-only case and on logical CPU 1, a sibling of P-core 0, for the full physical-core case. The controller placement is the same in paired sample and control runs.
- Run on AC with balanced power. Verify at least 99% model page residency before the child starts, and keep the EXP-002 stops for AC, 2 GiB available memory, swap, thermal-throttle counter and sustained full memory pressure. Stop any individual trial at 60 seconds. The trials were serial and the complete suite had a six-minute outer timeout.
- The matched controls collect task inventory and `/proc/<pid>/task/<tid>/schedstat` around every 200 ms, with no register stops. Sample mode adds lightly jittered polls at 9–17 ms target intervals. Alternate the caller with a uniformly selected Kinetic worker, independent of its `/proc` state. Capture a native instruction pointer only when the selected task reports `R`, which includes runnable tasks. Use a short `PTRACE_SEIZE` / `PTRACE_INTERRUPT` / `PTRACE_GETREGS` / `PTRACE_DETACH` on the experiment's own child thread, typically one stop in flight. Bound attempts to 50 ms. Keep thread states, pointer, stop-and-resume elapsed time and process mappings. This is wall-clock sampling of selected threads with profiler perturbation. `schedstat` measures scheduling time, which includes spins. [Linux ptrace](https://man7.org/linux/man-pages/man2/ptrace.2.html), [scheduler statistics](https://docs.kernel.org/scheduler/sched-stats.html)
- Use the probe's monotonic callback times and the parent's launch and exit observation to restrict the analysis to an interior window. For decode the first callback is the lower phase boundary. Its absolute timestamp is at most the observed exit time minus the first-to-last callback elapsed time. For prefill use request start and its elapsed time to the final callback. The final callback's absolute timestamp is at least the observed launch time plus the last callback's offset. Inset each bound by 50 ms. This drops setup, boundaries and final logging/teardown. The per-phase disk and page fault counters are the probe's existing phase snapshots. Address attribution uses PIE relocation and GNU `addr2line`. The caller completion poll is identified by disassembly addresses in the exact binary. The release binary leaves many inlined frames unresolved, especially inside the worker wrapper. [Sampler](profile-cpu.py), [summarizer](summarize.py)
- Counter availability was tested through `perf_event_open` directly. The call returned `EACCES` for userspace thread clock, cycles, instructions and one read-side integrated memory-controller event. The installed kernel exposes the PMU, `perf_event_paranoid` is 3 and the `perf` executable was unavailable. IPC, cache misses, controller traffic and energy per token therefore remain unmeasured. [Counter attempt](counter-access.json), [Linux perf API](https://man7.org/linux/man-pages/man2/perf_event_open.2.html)

## Reproduction

The trial export records paths relative to the current home directory. The summarizer expands them when opening the binaries.

```bash
trial_root="$HOME/.cache/canopy-lite-research"
exp=docs/research/experiments/EXP-003
model="$trial_root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
probe="$trial_root/bin/inference-probe-cpu"
powerprofilesctl get
sha256sum "$probe"
python3 "$exp/profile-cpu.py" --check-counters
timeout --kill-after=5s 6m python3 "$exp/profile-cpu.py" --probe "$probe" --model "$model" \
  --workload decode --workload prefill --affinity p --affinity physical \
  --mode control --mode sample --trials 3 > "$exp/trials.jsonl"
python3 "$exp/summarize.py" "$exp/trials.jsonl" > "$exp/summary.json"
python3 "$exp/weight-inventory.py" "$model" > "$exp/weight-inventory.json"
readelf -Wl "$probe"
nm -nSC "$probe"
objdump -dC --start-address=0x1de340 --stop-address=0x1de4e2 "$probe"
objdump -dC --start-address=0x192d30 --stop-address=0x19313d "$probe"
objdump -dC --start-address=0x1b39e0 --stop-address=0x1b3f3a "$probe"
```

The first pilot's control ran at about 14.9 tok/s. Its sampling successor hung at process exit with a permanently attached worker and caller awaiting collection. The operator killed the experiment's tracer and retained the pilot control. The implementation was corrected to attach and detach one thread per sample and limit the wait. The corrected pilot returned about 23.9 tok/s and reproduced the reference ID trajectory. Both pilots are excluded from the main sample/control comparison. The reason for the slower pilot control is unresolved. [Initial pilot](pilot.jsonl), [corrected pilot](pilot-retry.jsonl)

## Locality diagnostic

Build a separate client against the same cached release crate artifacts using Rust 1.96.1, thin LTO, opt-level 3 and one codegen unit. The resulting binary SHA-256 was `8f9bf11d168e49f79670d96207538cec64a39669c20d3871ae6dd6a9e6f72aa6`. The client maps the same GGUF and calls the existing single-token `matmul_many` and `matmul` entry points.

- The Q5_0 condition uses the 24 actual FFN gate/up pairs, 5,992,448 packed bytes per pair. The Q8_0 condition uses 24 6,144-row slices of the untied output head, 5,849,088 packed bytes per slice. The output-head slices retain its weight format, row width and row task shape. The full inference head runs as one larger job. [Matrix path](../../../../crates/kinetic-cpu/src/matmul.rs#L46), [probe](weight-locality.rs)
- Within each format, keep projection shapes, input vector, worker count, call count and packed bytes processed fixed. Hot repeatedly applies group 0, which is smaller than the reported 12 MiB last-level cache. Rotating visits all 24 groups in order on every pass, a 140–144 MB footprint. The weight contents differ between groups, and actual cache residency and DRAM bytes are unmeasured. The comparison changes the working set while retaining the same kernel family, shape and dispatch granularity.
- Before every timed sample apply the corresponding access pattern once. Then time eight traversals of 24 groups. Collect five hot/rotating pairs per process, reversing measurement order each pair, and three independent fresh processes per format and core mask. Report medians and ranges, preserve all samples, and check finite stable output checksums per format and pattern and zero measured storage reads. No output checksum comparison is required between distinct weight selections.

```bash
deps="$trial_root/target-cpu/release/deps"
args=()
for lib in kinetic_cpu kinetic_gguf kinetic_quant rayon serde_json; do
  matches=("$deps/lib$lib-"*.rlib)
  test "${#matches[@]}" -eq 1 && test -f "${matches[0]}" || exit 2
  args+=(--extern "$lib=${matches[0]}")
done
taskset -c 0,2 "$trial_root/toolchain/bin/rustc" --edition=2021 -C opt-level=3 \
  -C lto=thin -C codegen-units=1 -L "dependency=$deps" "${args[@]}" \
  "$exp/weight-locality.rs" -o "$trial_root/bin/weight-locality"
sha256sum "$trial_root/bin/weight-locality"
timeout --kill-after=5s 4m python3 - "$trial_root/bin/weight-locality" "$model" \
  > "$exp/weight-locality.jsonl" <<'PY'
from pathlib import Path
import runpy
import sys

binary, model = sys.argv[1:]
base = Path('docs/research/experiments')
trial_runner = runpy.run_path(str(base / 'EXP-001/run-probes.py'))['cpu_trial']
baseline = runpy.run_path(str(base / 'EXP-002/run-baseline.py'))
masks = ((0, 2), (0, 2, *range(4, 12)))
formats = ('q5_0', 'q8_0')
for trial in range(1, 4):
    for mask in (masks if trial % 2 else reversed(masks)):
        for kind in (formats if trial % 2 else reversed(formats)):
            baseline['require_ac']()
            assert baseline['residency'](model, 'warm')['fraction'] >= 0.99
            order = 'hot' if trial % 2 else 'rotating'
            trial_runner('timeout', mask, ['--kill-after=3s', '45s', binary, model, kind,
                                           len(mask), order], trial)
PY
```

## Independent source review

Astra 6.3 inspected the same SHA with `git rev-parse HEAD`, targeted `rg`, `sed` and `head` reads, and Python GGUF header and tensor arithmetic. Its first requested `arch/qwen2.rs` and `kdot/*x86*` paths were absent. It recovered via `arch/transformer.rs` and the AVX2 files. The independent weight calculation matched the local inventory tool, including the untied output head, its packed bytes and the full file payload. The review checked one-token row groups, pool transitions, attention and KV sizes, and separately identified matrix compute, DRAM and pool job tails as hypotheses. It did no builds, benchmark runs or file edits. [Model output loading](../../../../crates/kinetic-models/src/lib.rs#L141), [CPU projection jobs](../../../../crates/kinetic-cpu/src/matmul.rs#L97), [CPU pool](../../../../crates/kinetic-cpu/src/pool.rs#L183)
