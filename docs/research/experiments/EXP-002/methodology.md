# EXP-002 · Resident dense-model baseline method

**Question.** At the same prompt depth and sampling settings, how do CPU placement, Vulkan and llama.cpp affect prefill, decode and serving latency for a dense model that fits comfortably in the reference laptop memory? This is a reference run before any inference engine changes.

## Build and model identity

- Canopy-Lite and upstream source revision `2c3ec36a6e5f7a5377c71ba0fcf4ba61634de4cd`. Build from the same verified tree with `Cargo.lock` SHA-256 `81c515363009773a9f83c1e9a25e388d7971fb1a9de4453a66e4e441631146ca`. Release profile uses thin LTO and one codegen unit. `RUSTFLAGS` was empty. Cargo and Rust both report 1.96.1. The official `rustc`, `rust-std` and `cargo` archives were checked against the 2026-06-30 Rust release manifest and unpacked under the user’s benchmark cache. [Workspace release profile](../../../../Cargo.toml#L16), [Rust release manifest](https://static.rust-lang.org/dist/channel-rust-1.96.1.toml)
- CPU CLI SHA-256 `537368894705033d06a6ae3987e613b79527a63e9e4c1de737c95c3cc6cce69c`. Vulkan CLI SHA-256 `cff20e21801e81e1061c1d8ed3a6f35c30bf9f2e28d2150cf2df7fe489172a33`. Timing clients link the same release crate artifacts. CPU client SHA-256 `6409e2f731f6ecc81b9634c1496d59df7118d69f4fb081774c852fa0d56e0f7c`. Vulkan client SHA-256 `81c2178821a0c282927130413b923b9586d6a3ee01c55dc69c2fab19504f7df6`. [Probe source](inference-probe.rs), [build helper](build-probe.sh)
- Qwen2.5-0.5B-Instruct `Q4_K_M`, official repository revision `9217f5db79a29953eb74d5343926648285ec7e67`, 491,400,032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. The project owner authorised this file. It remained under `~/.cache/canopy-lite-research/models`. Header reports `qwen2`, 0.63B parameters, 24 layers, width 896, vocab 151,936, trained context 32,768. The tensor mix includes 254.4 MiB Q5_0 and 139.3 MiB Q8_0. The distribution is important for Vulkan, whose dense Q5_0 weights expand to F32 at upload. [Official GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf), [Model metadata](model-info.txt), [Vulkan weight forms](../../../../crates/kinetic-models/src/vulkan/forms.rs#L17)
- llama.cpp source `e1d0e16f7e9c7cc7917258709e21989f0ecfd093`, built CPU-only with GCC/G++ 14.2, CMake Release, Ninja, `GGML_NATIVE=ON` and OpenMP. The standalone client sets both thread counts, F32 K/V, no Flash Attention and mmap. Libllama SHA-256 `5e237dd07d4d22d4e502b4ce176a842d7e6489af8dbc79a5dace799879be0cac`, CPU backend SHA-256 `35b98e2d9c06eeb6655a8296a2019a9d9f4e90febdb9d2feecee2e1b1462d7e3`, and client SHA-256 `d22a122ecc7ba45777f8148145a11bb05be6cbb2106d05eb09613e35f0a0f9b8`. [Comparator implementation](llama-probe.cpp), [Pinned llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/e1d0e16f7e9c7cc7917258709e21989f0ecfd093)

## Trial equivalence

The host was on AC and the system profile was reported as balanced. No timed trials overlapped our builds, hardware trials or other timed trials. Affinities came from the verified hybrid PMU and topology mapping. P-only was `0,2`, E-only `4,8`, mixed physical cores `0,2,4–11`, and all hardware threads `0–11`. `taskset` constrains the complete process and worker pool. Thread count matches logical IDs allowed. Vulkan used the Intel ICD and two P-cores for its host-side work. Vulkan context cap and llama.cpp context are 2,048. The lower-level Kinetic CPU client has a grow-on-use sequence with a fixed effective workload ending by position 512. The real-text engine uses a 2,048 cap on both devices.

- **pp512.** The prompt is 512 fixed IDs generated as `i × 2654435761 mod vocabulary_size`. The CPU comparison uses 256 + 224 + 32 rows, matching Kinetic’s sharp boundary before the final 32-token grid tail. Vulkan retains its native request chunking and dispatch paths. Each client chooses the first ID with the final prefill scores. [Kinetic CPU batching](../../../../crates/kinetic-server/src/cpu.rs#L123), [Vulkan batching](../../../../crates/kinetic-server/src/vulkan.rs#L172)
- **tg128.** The shared prompt is `[0]`. Generate 129 IDs with one token per callback and measure 128 advances after the first chosen ID. Compare IDs across engines. Differences after the first divergence can change later inputs. The harness captures per-token callback intervals and removes its first-callback `/proc` sampling time from Decode and the first decode gap. No draft, prefix reuse, shortlist, grammar or sampler penalties enter the fixed-token clients. [Kinetic decode boundaries](../../../../crates/kinetic-server/src/sequence.rs#L142), [Timing client](inference-probe.rs)
- **File temperature.** Use one fresh process per timed prefill, decode or text request. Warm runs pre-read the approved file. Cold runs advise discard for this file only, with `mincore` verification of at most 1% resident pages before launching. Warm trials require at least 99% file residency. Canopy-Lite CPU/Vulkan prefix cache count is zero. The cold label applies to the file at experiment entry, since model or backend setup can read pages before the first measured request. [Cache test and guards](run-baseline.py)
- **Timing and counters.** Report model open/parse, backend construction/readiness, time to first chosen callback for a fixed token list, and time to first visible text for a fixed chat request. Model-readiness intervals start inside the client and exclude process exec. Capture `/proc/self/io`, minor/major faults and CPU ticks around the work, and sample PSS at completion. The Vulkan diagnostic samples DRM render counters and PSS in a separate trial. Summaries use medians and ranges across trial data, with per-run P50/P95 inter-token gaps. [Trial summary](summarize.py)

## Reproduction commands

```bash
trial_root="$HOME/.cache/canopy-lite-research"
export PATH="$trial_root/toolchain/bin:$PATH" CARGO_HOME="$trial_root/cargo-home"
probe_dir=docs/research/experiments/EXP-002
model="$trial_root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
taskset -c 0,2 bash "$probe_dir/build-probe.sh" cpu "$trial_root/target-cpu" "$trial_root/bin/inference-probe-cpu"
taskset -c 0,2 bash "$probe_dir/build-probe.sh" vulkan "$trial_root/target-vulkan" "$trial_root/bin/inference-probe-vulkan"
llama_source="$trial_root/llama.cpp-e1d0e16f7e9c7cc7917258709e21989f0ecfd093"
llama_build="$trial_root/llama-cpu-build"
cmake -S "$llama_source" -B "$llama_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_VULKAN=OFF -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
taskset -c 4,8 cmake --build "$llama_build" --target llama --parallel 2
g++ -std=c++17 -O3 -Wall -Wextra -Werror -I"$llama_source/include" -I"$llama_source/ggml/include" \
  -L"$llama_build/bin" -Wl,-rpath,"$llama_build/bin" "$probe_dir/llama-probe.cpp" \
  -l:libllama.so -lggml -lggml-base -o "$trial_root/bin/llama-probe"
timeout 12m bash "$probe_dir/run-series.sh" cpu "$trial_root/bin" "$model"
timeout 12m bash "$probe_dir/run-series.sh" vulkan "$trial_root/bin" "$model"
python3 "$probe_dir/summarize.py"
```

Use empty output files or a fresh experiment directory for new repetitions. The suite appends its fixed-token cases so that interrupted or skipped records stay available. [Series definition](run-series.sh)

Astra 6.3 reviewed the runner independently and identified the CPU’s 256 + 224 + 32 prompt split. The comparator was corrected before collecting rates. Preparing the timed clients also exposed two build-only issues. The Vulkan target directory contained two `kinetic-gguf` release artifacts after building the bandwidth example, so the build script selects exact linked artifacts from Cargo’s compiler records. The pinned llama.cpp uses `load_mode` and the extended batch API. The initial link flag also required the exact `libllama.so` name. These setup failures are excluded from performance trials.

## Replay, logit diagnostic and validation commands

The initial timed binaries were preserved. For the diagnostic run, repeat the client builds with output names `inference-diagnostic-cpu`, `inference-diagnostic-vulkan` and `llama-diagnostic`. Their hashes were `17b9bdb25fe061c9f799e90c4c87a62a51d0513441f9da43e123d4ad251c26cb`, `97084ef8566a53becaf491295d15105ba07269794699e9d38f64e23de35ba736` and `ec69b918b8da6726e7aa0410cb2d581298e90b040ec696a281a5cf448830b1fd`, respectively. The diagnostics accept explicit token IDs and the llama.cpp replay accepts a recorded input trajectory. The benchmark’s Rust timed clients remain the CPU reference in paired decode.

```bash
for trial in 1 2 3; do
  python3 "$probe_dir/run-baseline.py" "$trial_root/bin/inference-probe-cpu" "$model" \
    cpu warm 0,2 --first-trial "$trial" --workload decode >> "$probe_dir/cpu-p-fixed-reference.jsonl"
  CANOPY_BENCH_FORCE_IDS="$(realpath "$probe_dir/fixed-decode-inputs.txt")" \
    python3 "$probe_dir/run-baseline.py" "$trial_root/bin/llama-diagnostic" "$model" \
    cpu warm 0,2 --first-trial "$trial" --workload decode >> "$probe_dir/llama-fixed-warm.jsonl"
done

export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
export CANOPY_BENCH_LOGIT_IDS=0
python3 "$probe_dir/run-baseline.py" "$trial_root/bin/inference-diagnostic-cpu" "$model" \
  cpu warm 0,2 --workload logits > "$trial_root/first-cpu-logits.jsonl"
python3 "$probe_dir/run-baseline.py" "$trial_root/bin/inference-diagnostic-vulkan" "$model" \
  vulkan warm 0,2 --workload logits > "$trial_root/first-vulkan-logits.jsonl"
python3 "$probe_dir/run-baseline.py" "$trial_root/bin/llama-diagnostic" "$model" \
  cpu warm 0,2 --workload logits > "$trial_root/first-llama-logits.jsonl"
python3 "$probe_dir/compare-logits.py" "$trial_root/first-cpu-logits.jsonl" \
  "$trial_root/first-vulkan-logits.jsonl" "$trial_root/first-llama-logits.jsonl"
```

The same logit commands ran with `CANOPY_BENCH_LOGIT_IDS=0,1851,8688` and with the variable unset for the default 32-token sequence. The published JSON retains the input IDs, row hashes, errors and margins. The raw rows are in the benchmark cache. [Comparison script](compare-logits.py), [one-token result](logit-parity-first.json)

CPU tests were built with `cargo test --release --locked -j 2 -p kinetic-models --test headers --test architectures --no-run` and run on logical IDs `0,2` with `RAYON_NUM_THREADS=2`. The `architectures` invocation used `KINETIC_TEST_GGUF` and `--ignored --test-threads=1`. The Vulkan tests were built with the same release flags using `-p kinetic-vulkan --test gemv --no-run`. The Intel ICD executed `q4_k_matches_reference`, `q8_0_matches_reference` and `f32_matches_reference`, each with `--exact --test-threads=1`. CLI smoke tests used explicit devices, `-t 2 -c 2048 -n 16 --temp 0 --top-k 1 --repeat-penalty 1 --seed 42 --off rad1,warm-start,zero-wait,shortlist,convoy,coopmat`. [Correctness log](correctness-tests.txt)
