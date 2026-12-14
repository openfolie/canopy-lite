# EXP-002 · Resident Qwen2.5-0.5B results

Run on the reference laptop with the checksum-verified 491,400,032-byte `qwen2` GGUF and reference revision `2c3ec36a6e5f7a5377c71ba0fcf4ba61634de4cd`. See the [method and build identities](methodology.md) for exact affinity, context, compiler and cache controls. The experiment tested existing execution paths and introduced no inference engine change.

## Warm file, fresh inference process

Each row has five independent trials per phase. Rates are medians with minimum–maximum across trials. P95 is the median of each run’s P95 inter-token latency over 128 advances.

| Backend and affinity | pp512 tok/s | tg128 tok/s | Decode P95, ms |
| --- | ---: | ---: | ---: |
| Kinetic CPU · 2 P, IDs `0,2` | 85.67 (82.99–87.77) | 21.75 (19.69–22.65) | 54.32 |
| Kinetic CPU · 2 E, IDs `4,8` | 34.54 (34.08–34.80) | 8.59 (8.45–8.76) | 126.91 |
| Kinetic CPU · 10 physical cores | 152.49 (146.32–190.86) | 31.71 (27.66–35.36) | 41.37 |
| Kinetic CPU · 12 logical CPUs | 160.94 (149.20–177.46) | 28.54 (26.72–35.60) | 46.27 |
| Kinetic Intel Vulkan · 2 P host threads | 111.81 (108.13–120.15) | 14.93 (14.12–15.81) | 78.54 |
| llama.cpp CPU · 2 P, IDs `0,2` | 65.10 (64.02–66.51) | 23.19 (22.54–25.38) | 52.02 |

Kinetic’s P-core and E-core runs produced the same IDs, with higher throughput and lower tails on the P-core pair. The 10-physical-core set had the highest CPU decode median and the 12-logical-CPU set had the highest prefill median. Their ranges overlap for both stages. CPU-side `read_bytes` and major faults were zero for the timed warm requests. The mixed and logical CPU results leave scheduling and thread scaling as profiling questions. [Two P cores](cpu-p-warm.jsonl), [two E cores](cpu-e-warm.jsonl), [physical cores](cpu-mixed-warm.jsonl), [logical CPUs](cpu-all-warm.jsonl)

On the matched P-core mask, both engines used the same IDs, prefill cuts and last-row score policy. Kinetic’s pp512 rates were higher in all five trials. Both engines selected token ID `130395` after pp512. In the ordinary greedy decode comparison, they selected the same first two IDs and diverged at the third. That makes later contexts different in this row. The comparison covers this model and workload on the two verified P-cores. [llama.cpp raw warm trials](llama-p-warm.jsonl)

Three additional paired warm trials replayed **the same 128 decode input IDs** on this mask. Kinetic reproduced its recorded input trajectory and llama.cpp took the IDs from that recording while retaining its output-head and argmax work. Kinetic’s median was **22.89 tok/s** (22.78–22.92) and llama.cpp’s was **26.45 tok/s** (25.02–26.79). The ranges were separate for this case. The comparison has one model, one short-context trajectory and three pairs. [Fixed decode inputs](fixed-decode-inputs.txt), [Kinetic paired reference](cpu-p-fixed-reference.jsonl), [llama.cpp paired replay](llama-fixed-warm.jsonl)

Intel Vulkan prefills faster than the two-P-core CPU run for this model. The mixed CPU mask has the higher prefill median. Vulkan’s warm decode range falls below the two-P-core CPU range, and its P95 is higher. The warm pp512 first ID is the same on Vulkan and CPU. Greedy decode from the one-token `[0]` prompt diverges at the first choice, and each backend is internally repeatable across the measured trials. Vulkan’s F16 attention cache and expanded F32 paths are distinct execution conditions from the CPU backend. [Vulkan warm trials](vulkan-warm.jsonl)

## Cold file and real-text request on two P-cores

The three verified cold CPU pp512 trials read about 425 MB during prefill and had 394–403 major faults there. Warm prefill transferred zero storage bytes and incurred zero major faults. Cold pp512 was 88.73 tok/s median (85.56–89.75). Its range overlaps warm pp512. Cold tg128 after one context token was 22.04 tok/s median (21.46–22.19), with 36 major faults and 32,384 storage bytes per advance at the median during decode. A single context token touches almost all dense weights before the decode timer, so report this condition as first-request inference from a cold file. [Cold CPU trials](cpu-p-cold.jsonl)

Warm CPU readiness was 52.45 ms median for pp512 and the first chosen ID arrived about 5.98 s after the synthetic request began. The shorter autumn chat prompt reached first visible text after 796.58 ms median (782.25–931.76), timed before template rendering and after engine construction. Warm CPU tg128 process peak RSS was 416.39 MiB median and completion-time PSS was 414.31 MiB. The text request checks that templating and streaming work. The generated wording contains a factual error about autumn daylight, so the numerical checks and token comparisons are the evidence for the engine’s behaviour on this benchmark. [CPU text requests](cpu-text.jsonl)

Vulkan warm pp512 backend readiness took 2.85 s median (2.75–3.36), followed by 4.58 s to the first chosen ID. The 42-token text prompt reached visible output in 415.96 ms median (404.95–459.83) **after** the engine was ready. In cold runs, backend construction had already read 398,016,512 bytes before the measured request. Cold pp512 then read 44,826,624 bytes with 342 major faults, and cold decode read 6,144 bytes per advance with six major faults. The three cold speed ranges overlap the warm ranges. Warm Vulkan peak process RSS was 570.91 MiB median for decode and final PSS was 426.94 MiB. GPU model buffers were reported separately by the backend and can occupy shared system memory. A diagnostic run sampled 564.05 MiB maximum process PSS and an increase of 8.66 s in the Intel render counter over an 11.06 s observation window that included setup. [Cold Vulkan trials](vulkan-cold.jsonl), [Vulkan text requests](vulkan-text.jsonl), [DRM/PSS diagnostic](vulkan-diagnostic.jsonl)

## Initial Vulkan stop

The first Vulkan prefill was interrupted when the memory PSI `avg10` reading briefly reached 0.18%, above the trial guard’s 0.10% threshold. The host still had roughly 5.8 GiB available, and the sample recorded two additional swap-out pages. The timed process was terminated and the row is excluded from throughput. Vulkan startup reported that 165 MiB of Q5_0 matrices expanded to 961 MiB of F32, out of 1,203 MiB of reported GPU model memory. The file’s standalone Q5_0 total also includes tensors outside that converted set. [Interrupted trial](vulkan-initial-attempt.jsonl), [Vulkan format and uploader](../../../../crates/kinetic-models/src/vulkan/mod.rs#L80)

The retry completed its prefill and stopped in decode after a second short pressure excursion. The host’s full PSI counter grew by about 51 ms during the 13-second decode process interval. This represented a brief stall episode under the existing `avg10` trigger. Swap activity did not increase and available memory remained above the approved floor. The baseline runner was updated to evaluate the approved sustained-stalls condition using actual full PSI time over a three-second window. It stops at 2% in that window, while retaining the AC, memory floor, swap and temperature guards. The strict retry stays in the raw record as a separate condition. [Strict retry](vulkan-strict-retry.jsonl), [Sustained-pressure check](run-baseline.py)

## Correctness checks

The header fixture test, all four ignored real-model CPU architecture tests and the three selected Vulkan GEMV reference tests passed. The CPU tests covered batch equivalence, taps, tree rollback and greedy speculation. The Vulkan tests exercised packed Q4_K, packed Q8_0 and F32 on the Intel ICD. The ordinary `kinetic run` CLI also completed a 16-token text generation on both backends. [Test log](correctness-tests.txt), [CPU CLI smoke](cpu-cli-smoke.txt), [Vulkan CLI smoke](vulkan-cli-smoke.txt)

The separate diagnostic clients compared every value in the 151,936-wide logit row after identical prefix IDs. These runs measure numerical agreement and exercise no new precision or sampling policy. The top IDs from full logits reproduce the differences seen at the corresponding greedy boundary. The Vulkan result after `[0]` differs from CPU before either backend begins autoregressive decoding.

| Prefix | Kinetic CPU top ID | Vulkan top ID | llama.cpp top ID | Vulkan RMSE vs CPU | llama.cpp RMSE vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `[0]` | 1851 | 1294 | 1851 | 0.168 | 0.096 |
| `[0, 1851, 8688]` | 25 | 1786 | 25802 | 0.157 | 0.180 |
| Fixed 32-token prefix | 5859 | 5859 | 5859 | 0.073 | 0.080 |

The CPU margin between its top two scores after `[0]` was 0.309, and the Vulkan row’s largest absolute difference from CPU was 0.801. These measurements establish real score differences and leave their operator-level source open. Across the fixed-token workload, each backend is internally repeatable. The single-token case is a useful candidate for a layer-by-layer parity trace before evaluating numerical changes. [One-token parity](logit-parity-first.json), [matched third-token parity](logit-parity-third.json), [32-token parity](logit-parity-wide.json)

## Disposition

The 92 recorded inference and replay trials, including the strict attempts and the single sampled diagnostic, total about 11 minutes 40 seconds of elapsed trial time. Their boundary snapshots show AC power, at least 5.81 GiB available and no package thermal-throttle events. Model acquisition, builds and correctness checks were separate from those timing records.

Keep the ten-physical-core configuration as the initial profiling workload for resident CPU decode. At 31.71 tok/s, the size of the GGUF corresponds to a rough demand of 15.6 GB/s if each step streamed the whole file’s worth of bytes. That estimate is close to the mixed-core probe’s 16.23 GB/s sustained median. A profile needs to count the weights actually read and distinguish DRAM traffic from cache reuse and worker waits. Warm decode had no major faults or storage reads in the tested runs. [CPU decode data](cpu-mixed-warm.jsonl), [host bandwidth experiment](../EXP-001/results.md)

For Vulkan, follow the measured Q5_0 expansion into F32 and compare layer time and traffic before choosing any kernel work. Check the `[0]` score difference alongside performance because it changes every later token input. Keep larger models and genuine over-capacity runs for the later MoE stage. Upstream and the preceding documentation-only commit provide the same inference implementation, so a separate fork-versus-upstream speed difference was outside the observed comparison. There were no inference changes to accept or reject. [Placement and quantisation](../../../../crates/kinetic-models/src/vulkan/mod.rs#L80), [baseline plan](../../baseline.md)
