# EXP-003 · Resident CPU inference profile results

The resident Qwen2.5-0.5B workload showed two different weight-access behaviours. Reusing a smaller piece of the Q8_0 output head raised matrix throughput substantially on both CPU masks. Reusing the Q5_0 gate/up weights raised median matrix throughput by about 5%, with overlapping hot and rotating results on the mixed mask. Q5_0 also accounted for the largest share of decode instruction-pointer samples. The results put Q5_0 kernel cost first on the CPU investigation list and identify output-head locality as a separate scaling limit. [Method](methodology.md), [ranked bottlenecks](../../bottlenecks.md)

## Model work per ordinary decode advance

The GGUF contains an untied Q8_0 output head. Each plain decode advance reads one embedding row and applies every dense projection and the full output head. The 491,400,032-byte file includes a 93,592,576-byte token embedding table that is only indexed for one row per token. This changes the earlier rough estimate based on file size. [Loader](../../../../crates/kinetic-models/src/lib.rs#L141), [embedding and head](../../../../crates/kinetic-models/src/model.rs#L820), [inventory](weight-inventory.json)

| Work per advance | Packed bytes | Equivalent dense MACs |
| --- | ---: | ---: |
| Transformer projection matrices | 246,930,432 | 357,826,560 |
| Q8_0 output head | 144,643,072 | 136,134,656 |
| All dense matrices | **391,573,504** | **493,961,216** |
| Norms, biases and one embedding row | 286,824 | — |

Logical bytes exclude activation, attention/KV, task and page-walker traffic. A dense MAC means one multiply-accumulate in the corresponding unquantised algebra. The packed kernels execute reductions, loads, shuffles and scale operations in addition to the instructions that do the arithmetic. At visible position count L, this model adds 24,576 bytes of f32 K/V per position across 24 layers and has 43,008 × L equivalent MACs for the attention scores and weighted values. [CPU attention cache and operations](../../../../crates/kinetic-models/src/blocks/attention.rs#L359)

## Timings and instruction-pointer samples

Three fresh-process runs per cell. Rates are median (min–max). Control mode collected low-rate task inventory. Sample mode also interrupted selected threads to capture native instruction pointers.

| Workload and CPU mask | Control, tok/s | Sampled, tok/s |
| --- | ---: | ---: |
| Decode · 2 P-cores | 23.88 (23.40–23.89) | 23.18 (22.93–23.45) |
| Decode · 10 physical cores | 39.63 (38.26–40.42) | 39.07 (26.25–39.53) |
| Prefill · 2 P-cores | 94.20 (88.47–95.68) | 91.87 (85.55–93.52) |
| Prefill · 10 physical cores | 190.33 (168.03–191.47) | 187.77 (166.48–189.43) |

The 24 trials took 108 seconds of child-process time, about 111 seconds between the first and last host snapshots. All returned the baseline token IDs. No measured prefill or decode phase read storage or incurred major faults. Available host memory stayed at least 8.82 GiB at trial boundaries. Package readings were 47–67 °C, with zero added swap pages or throttle events. The ten-core control median exceeded the prior EXP-002 median of 31.71 tok/s at the same affinity and revision. Treat the datasets as separate sessions with different observed host conditions. [Raw CPU trials](trials.jsonl), [aggregate and per-run counts](summary.json), [earlier baseline](../EXP-002/results.md)

| Workload and mask | Caller kernel sites | Worker kernel sites | Caller completion poll |
| --- | ---: | ---: | ---: |
| Decode · 2 P-cores | 473/558 (84.8%) | 479/556 (86.2%) | 5/558 (0.9%) |
| Decode · 10 physical cores | 264/357 (73.9%) | 228/356 (64.0%) | 33/357 (9.2%) |
| Prefill · 2 P-cores | 442/565 (78.2%) | 429/562 (76.3%) | 0/565 |
| Prefill · 10 physical cores | 183/259 (70.7%) | 175/258 (67.8%) | 8/259 (3.1%) |

The kernel column includes quantised dot sites in decode and unpack/tile sites in prefill. One worker is sampled per worker poll. For two-P decode, Q5_0 alone accounts for 620 of 1,114 caller and worker samples, about 56%. On ten physical cores its share is 286 out of 713, about 40%. The packed AVX2 Q5_0 assembly uses masks and shuffles to reconstruct weights, followed by `vpmaddubsw` and `vpmaddwd`. Q8_0 has the sign adjustment and the two multiply-add stages. The sampled bodies use these AVX2 sequences on an AVX-VNNI-capable host. This establishes the executed kernel family and motivates measuring instructions and cycles per packed row. [Decode kernel dispatch](../../../../crates/kinetic-cpu/src/kdot.rs#L82), [Q5_0 unpack and dot](../../../../crates/kinetic-cpu/src/kdot/avx2_legacy.rs#L128), [Q8_0 signed dot](../../../../crates/kinetic-cpu/src/kdot/avx2.rs#L446)

Sampling has a cost. The slowest ten-core decode sample was 26.25 tok/s, with a 2.21 ms P95 and 40.62 ms maximum between issuing a trace stop and resuming a thread. It contributed 20 of the 33 caller completion-poll samples. The other two ten-core samples contributed 13/207 (6.3%), versus 5/558 for two P-cores. This supports timing job tails in a follow-up. The label reports where the caller's PC landed while awaiting completion. Workers may still be doing useful work, and some of the apparent delay may come from the sampler. [Completion loop](../../../../crates/kinetic-cpu/src/pool.rs#L205), [sample delays](summary.json)

At the control medians, each forward advance's matrix size implies a **logical** packed-weight rate of 9.35 GB/s on two P-cores and 15.52 GB/s on ten physical cores. At one DRAM fetch per packed matrix byte, the earlier 16.23 GB/s mixed-core streaming median would correspond to 41.45 tok/s. This back-of-envelope comparison depends on actual cache reuse, other data traffic and contemporaneous bandwidth. The stream ranged from 12.35 to 19.78 GB/s across its intervals. [Hardware stream results](../EXP-001/results.md)

## Weight-locality diagnostic

Per cell, 15 samples across three fresh processes. Rates are medians (min–max) in logical packed GB/s. Each pair processes the same number of identically sized Kinetic matrix calls, using the same input vector. Hot reuses one approximately 6 MB weight group. Rotating cycles through 24 groups taken from the resident model.

| Format and mask | Hot, GB/s | Rotating, GB/s | Rotating / hot |
| --- | ---: | ---: | ---: |
| Q5_0 gate/up · 2 P-cores | 7.10 (6.82–7.19) | 6.76 (6.39–6.90) | 95% |
| Q5_0 gate/up · 10 physical cores | 13.78 (11.16–15.34) | 13.14 (11.28–14.31) | 95% |
| Q8_0 head slices · 2 P-cores | 19.50 (18.55–19.78) | 14.61 (14.02–14.92) | 75% |
| Q8_0 head slices · 10 physical cores | 34.11 (28.82–35.38) | 20.26 (17.99–21.17) | 59% |

Q8_0's rotating range was below its hot range on both masks. Q5_0 moved much less under the same footprint intervention. This supports a larger locality cost in the Q8_0 kernel case and gives a reason to investigate compute and unpacking on Q5_0. The measured hot/rotating differences include any change in prefetch and cache behaviour. The 20.26 GB/s rotating Q8_0 rate even exceeds the older streaming proxy, illustrating why logical bytes divided by elapsed time cannot be used as a memory-controller reading. The Q8_0 exercise breaks the real output head into slices for an equal-job comparison and has no attention or decode loop. Its ratios apply to this diagnostic. [Probe source](weight-locality.rs), [120 raw locality measurements](weight-locality.jsonl)

All locality checksums were finite and identical for the same format and pattern across masks and repetitions. All 120 timed locality samples recorded zero storage reads. The suite took about 17 seconds under AC, with end temperatures at or below 54 °C. No inference source changed. The first permanent-attach pilot failed, the corrected per-sample detach method produced the results above, and direct PMU access remained denied. [Method and failed attempts](methodology.md)
