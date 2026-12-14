# EXP-001 · Reference laptop resource envelopes

Ran on 2026-12-14 at `2c3ec36a6e5f7a5377c71ba0fcf4ba61634de4cd`. This experiment establishes operating envelopes for Phase Two on the desktop installation, under AC power and ordinary background activity. The working hypothesis was that P/E placement, live context and placement of data across cache, DRAM and NVMe would each materially change the cost of a weight read. The probes measure those costs with a dependent pointer chase, a parallel stream and regular-file direct reads. Inference source files were untouched.

## Commands and method

Inventory used `hostname`, `uname -srmo`, `lscpu`, `lscpu -e`, `lscpu -C`, `lspci -nnk -s 00:02.0`, `lsblk`, `findmnt -T .`, `vmstat -w 1 2`, `powerprofilesctl get`, Debian package metadata, and `/proc` and `/sys` for effective cgroup/affinity, hybrid PMU masks, cache IDs, EDAC DIMM records, device driver, power supply, thermal throttling and swap. Initial power was battery. The user connected AC before the probes. [Host inventory and limits](../../hardware-profile.md)

```bash
probe_dir=docs/research/experiments/EXP-001
probe_bin="$HOME/.cache/canopy-lite-research/bin"
gcc -std=c11 -O3 -march=x86-64-v3 -fopenmp -Wall -Wextra -Werror \
    "$probe_dir/cpu-probe.c" -o "$probe_bin/cpu-probe"
gcc -std=c11 -O2 -Wall -Wextra -Werror \
    "$probe_dir/vulkan-probe.c" -lvulkan -o "$probe_bin/vulkan-probe"
"$probe_bin/vulkan-probe" > "$probe_dir/vulkan.txt"
python3 "$probe_dir/run-probes.py" cpu "$probe_bin/cpu-probe" > "$probe_dir/cpu.jsonl"
python3 "$probe_dir/run-probes.py" storage "$EXISTING_REGULAR_FILE" > "$probe_dir/storage.jsonl"
python3 "$probe_dir/run-probes.py" sustained "$probe_bin/cpu-probe" > "$probe_dir/sustained.jsonl"
```

GCC was Debian 14.2.0-19. `$EXISTING_REGULAR_FILE` was the existing 7,381,381,760-byte `storage-test-file.gguf` on the measured ext4 volume. The storage probe opened that file read-only with direct I/O, used QD1 `preadv` into page-aligned buffers, and separated trials by non-overlapping 1 GiB windows. CPU bandwidth used 128 MiB per array and pinned OpenMP workers. Copy counts one read and one write, and integer triad counts two reads and one write. Measured application bytes exclude write-allocate traffic and incidental shared-system accesses. The read checksum was checked against the arithmetic sum on each run. The latency probe follows one shuffled cycle, one link per 64-byte line, with no other loads on the dependency chain. The guard sampled AC, available memory, PSI and swap, and stopped on an increase in package thermal-throttle events.

## Measurements

All rates use decimal GB/s. Values are medians with full ranges across three trials unless otherwise specified.

| Pinned logical IDs | Read GB/s | Copy GB/s | Triad GB/s |
| --- | ---: | ---: | ---: |
| 0 | 14.79 (14.14–15.18) | 19.84 (16.31–20.02) | 13.62 (11.73–13.65) |
| 4 | 8.26 (8.06–8.55) | 5.67 (5.32–6.06) | 8.87 (8.00–9.30) |
| 0,2 | 19.27 (14.47–22.04) | 19.99 (14.74–21.11) | 14.33 (10.96–16.22) |
| 4,8 | 13.34 (10.25–14.04) | 11.46 (10.81–11.63) | 13.94 (10.48–13.99) |
| 4–11 | 19.17 (15.51–20.04) | 17.78 (15.38–20.29) | 14.62 (13.51–15.29) |
| 0,2,4–11 | 18.33 (17.00–20.56) | 17.10 (14.83–20.45) | 15.31 (11.71–16.39) |
| 0–11 | 12.54 (11.26–15.81) | 16.07 (13.85–16.14) | 15.17 (12.39–16.70) |

The sustained read used the `0,2,4–11` set in twelve 9.5-second intervals with fresh allocations between intervals. It took 116 seconds wall clock, with a 16.23 GB/s median, 12.35–19.78 range, and 48–54 °C package readings. Throughput also varied while temperature declined. Hardware thermal-throttle events stayed at zero. Short trials establish an affinity-sensitive difference for this workload. They leave clock, power and scheduling attribution open. [CPU raw JSONL](cpu.jsonl), [sustained raw JSONL](sustained.jsonl)

| Working set | CPU 0 ns/load | CPU 4 ns/load |
| --- | ---: | ---: |
| 8 KiB | 3.58 (3.55–3.62) | 4.20 (4.19–4.21) |
| 64 KiB | 9.47 (9.45–9.52) | 18.14 (17.89–18.84) |
| 1 MiB | 21.04 (16.84–21.08) | 31.66 (26.08–36.50) |
| 16 MiB | 108.73 (89.31–123.96) | 115.97 (114.51–116.24) |
| 64 MiB | 115.76 (115.55–125.80) | 165.70 (165.34–176.85) |

Larger working sets take longer to fetch when cache hit rates decline. These are wall-clock access times and can include TLB misses, scheduling and frequency variation. Sizes near cache capacity were variable. The full sweep is in the [raw CPU trials](cpu.jsonl).

| QD1 direct operation | GB/s | Median latency, µs | Trial P95 range, µs |
| --- | ---: | ---: | ---: |
| Sequential 1 MiB | 1.08 (1.08–1.20) | 868.9 (862.6–874.7) | 1180.8–1865.5 |
| Random 4 KiB | 0.041 (0.037–0.042) | 87.6 (86.6–89.1) | 102.4–137.5 |
| Random 128 KiB | 0.551 (0.514–0.556) | 217.2 (216.8–217.9) | 283.2–309.1 |

Every completed `preadv` returned the requested block length. Storage latency includes filesystem/direct-I/O and syscall costs as seen by the inference host. Estimates from these reads depend on access size and queue depth. A future mmap workload can benefit from readahead and already-resident pages. [Storage raw JSONL](storage.jsonl)

## Shared-memory experiment

The paired experiment reused the CPU read stream on the ten physical cores and the existing Vulkan `read_sum` kernel on Intel ADL GT2. Each stream scanned a 128 MiB buffer and checked its checksum. The CPU timed 4.5 seconds of work. The GPU timed batches of dispatches using Vulkan timestamps over about three seconds. In the overlap case, the GPU began about 350 ms after CPU launch and finished before the CPU timed interval ended. Each condition ran three times, alternating GPU-alone and simultaneous trials. AC stayed connected and the maximum sampled package temperature was 53 °C. [Raw overlapping trials](uma-streams.jsonl), [Vulkan read probe](vulkan-read.rs), [timing driver](run-uma.py), [Kinetic read helper](../../../../crates/kinetic-vulkan/src/kernels.rs#L235)

| Stream | Alone, median GB/s (range) | Overlapping, median GB/s (range) |
| --- | ---: | ---: |
| CPU | 17.20 (14.70–18.52) | 11.81 (9.75–13.60) |
| Intel Vulkan | 20.76 (10.02–21.83) | 10.64 (8.58–12.22) |

Both streams slowed in all three paired trials. GPU-alone throughput varied widely, so the medians characterise this workload and desktop state. For a hybrid inference path, budget CPU and GPU memory traffic together and measure any benefit of overlapping them on the actual operators.

```bash
trial_root="$HOME/.cache/canopy-lite-research"
deps="$trial_root/target-vulkan/release/deps"
taskset -c 4,8 "$trial_root/toolchain/bin/rustc" --edition=2021 -C opt-level=3 -C lto=thin \
  -L "dependency=$deps" --extern "kinetic_vulkan=$deps/libkinetic_vulkan-85593037c76bce55.rlib" \
  "$probe_dir/vulkan-read.rs" -o "$probe_bin/vulkan-read"
timeout 85s python3 "$probe_dir/run-uma.py" "$probe_bin/vulkan-read" "$probe_bin/cpu-probe" \
  > "$probe_dir/uma-streams.jsonl"
```

The `.rlib` comes from the active Vulkan-feature Kinetic CLI build. Its exact filename for a new target directory is in that build’s Cargo artifact records. [Pinned Vulkan build](../EXP-002/methodology.md)

## Limits and disposition

The 153 hardware trial records sum to about 232 seconds from their recorded start and end snapshots. They show AC power, at least 6.51 GiB available at the sampled boundaries and a package thermal-throttle count of zero.

The installed `stream` executable was an ImageMagick command. `fio`, `hwloc`, `perf`, `turbostat`, `iostat`, `pidstat`, `vulkaninfo` and `intel_gpu_top` were unavailable in the initial environment. C/OpenMP, Linux sysfs/procfs, direct read calls and a Vulkan capability query supplied the measurements above. RAPL was root-readable, the DMI raw table was restricted and the cpufreq policy directory was empty. DRAM transfer rate and package/graphics energy remain open. There were no resource-stop events in the completed host trials. Preserve these observations as reference data for this power and desktop state. [CPU probe](cpu-probe.c), [Vulkan probe](vulkan-probe.c), [trial driver](run-probes.py)
