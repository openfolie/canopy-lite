# EXP-004 · Resident Q5_0 decode results

2026-12-15 · **Candidate retained for review, pending owner approval.** On an i7-1255U running Qwen2.5-0.5B-Instruct Q4_K_M, runtime AVX-VNNI improved throughput in all twelve paired warm CPU decode comparisons. The [method](methodology.md) documents the revision, software, source changes, hardware, commands, stopping rules and binary identities.

## Whole-model results

Each cell gives the median and range of six fresh processes. Each process advances the model 128 times after its first output. The last column takes the median percentage change within matched pairs, which can differ from the ratio of column medians.

| CPU mask and metric | Control | Candidate | Paired change |
| --- | ---: | ---: | ---: |
| 2 P · tokens/s | 23.89 (20.95–24.06) | 27.56 (27.16–27.82) | +15.29% |
| 2 P · median gap, ms | 41.72 (41.46–42.61) | 36.18 (35.79–36.60) | −13.27% |
| 2 P · P95 gap, ms | 42.68 (42.31–92.16) | 37.43 (36.84–38.74) | −12.22% |
| 10 physical · tokens/s | 35.20 (34.08–36.23) | 38.04 (37.86–39.24) | +9.63% |
| 10 physical · median gap, ms | 27.96 (27.26–28.86) | 25.98 (25.31–26.11) | −8.82% |
| 10 physical · P95 gap, ms | 32.69 (29.97–33.44) | 29.85 (27.87–29.99) | −9.17% |

Throughput gains ranged from 13.80% to 31.87% on two P-cores and 4.51% to 11.41% on ten cores. The first two-core control had a 92.16 ms P95. Retaining it gives the primary result above. Excluding that entire pair as a sensitivity check yields +14.87%. The desktop was active and the ten-core control ran below EXP-003's 39.63 tokens/s. Use contemporaneous pairs for the effect estimate. In one mixed pair P95 increased 0.07%. [All 48 processes](trials.jsonl) · [Per-pair changes](summary.json)

Median peak RSS was 416.33 vs 416.51 MiB on two cores and 416.75 vs 416.79 MiB on ten. The candidate inference probe grew by 2,160 bytes. Decode recorded zero major faults and zero storage bytes. Across the 174-second suite, process-boundary package readings ranged from 49 to 62 °C, with no recorded swap activity or package throttle events. Energy per token remains unknown.

## From one row to a token

| Hot 896-value row | AVX2 ns/row | VNNI ns/row | Paired throughput ratio, median (range) |
| --- | ---: | ---: | ---: |
| [P-core 0](row/row-0.csv) | 164.51 | 117.26 | 1.401× (1.280–1.623) |
| [E-core 4](row/row-4.csv) | 462.65 | 326.11 | 1.439× (1.193–1.589) |

The candidate won all 12 measured pairs on each core. At the gate/up projection level, median paired logical throughput rose 23.41% hot and 16.64% rotating on two P-cores, 27.92% hot and 21.23% rotating on ten cores. These four-pair diagnostics varied widely, including a two-core hot loss of 5.55% and gain of 86.87%. The rotating jobs read different weights across 24 layers.

The compiled loop combines integer reduction and offset correction, and LLVM unrolled it. A token also needs the Q8_0 output head, other matrix formats, attention and worker coordination. Those costs limit how much row throughput reaches the user. The smaller ten-core improvement is consistent with more time spent elsewhere. Attributing that gap to bandwidth or worker stalls needs additional measurements. [Row dispatch](../../../../crates/kinetic-cpu/src/matmul.rs#L310) · [Kernel](../../../../crates/kinetic-cpu/src/kdot/avx2_legacy.rs#L196)

## Correctness and limitations

All 38 release CPU tests passed. The added test compared 96 cases bit-for-bit across mixed and extreme values and every tail length. All four first-step logit vectors for ID 0 had the same SHA-256 over 151,936 little-endian f32 values. All 24 decode runs reproduced the 129 EXP-002 IDs. All four pp512 runs reproduced the reference output. Gate/up checksums matched within each pattern. [Test log](row/tests.log) · [Parity test](../../../../crates/kinetic-cpu/src/kdot/tests.rs#L228)

One prefill pair per mask measured 95.81 to 95.66 and 197.32 to 192.57 tokens/s respectively. These are smoke checks. This session covers one resident dense model and one hybrid CPU. The AVX2 reference executed directly, while automatic fallback on hardware lacking VNNI and builds on Rust 1.91 remain unverified. A repeat session and an equally unrolled AVX2 control would help distinguish portability and compiler effects before wider adoption.

## Independent repeat · 2026-12-15

Reversing the initial order reproduced the two-P-core improvement. Mixed-core performance remains inconclusive. Each row uses six pairs from the second session alone.

| Mask | Control median tok/s | Candidate median tok/s | Median paired change (range) | Wins |
| --- | ---: | ---: | ---: | ---: |
| Two P-cores | 18.43 | 21.05 | +14.20% (+9.96% to +28.23%) | 6/6 |
| Ten physical cores | 31.46 | 31.29 | +1.95% (−7.47% to +22.53%) | 3/6 |

The ten-core paired median is positive even though the median candidate rate is slightly lower. Each paired ratio compares adjacent trials, while the separate medians can select different trials. The ten-core P95 median moved from 42.58 to 42.75 ms. The repeat recorded no swap activity, throttling, major decode faults or decode storage reads. Every one of the 24 runs reproduced all 129 IDs. [Raw repeat](repeat.jsonl) · [Repeat summary](repeat-summary.json)

Keep the patch under review. A quieter mixed-core session with concurrent frequency and worker completion measurements could determine whether the variation follows system load or the kernel. The present data support the two-core benefit only.
