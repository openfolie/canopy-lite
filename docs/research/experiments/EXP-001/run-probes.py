"""Run the bounded the reference laptop host probes and preserve one JSON record per trial."""

import argparse
import json
import mmap
import os
from pathlib import Path
import random
import stat
import subprocess
import sys
import time


AC = Path("/sys/class/power_supply/AC/online")
CORETEMP = tuple(
    label.with_name(label.name.replace("_label", "_input"))
    for label in Path("/sys/class/hwmon").glob("hwmon*/temp*_label")
    if label.read_text().startswith("Package id")
)
CPU0_THROTTLE = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")
MASKS = ((0,), (4,), (0, 2), (4, 8), (4, 5, 6, 7, 8, 9, 10, 11),
         (0, 2, 4, 5, 6, 7, 8, 9, 10, 11), tuple(range(12)))


def fields(path):
    return dict(line.replace(":", "", 1).split()[:2]
                for line in Path(path).read_text().splitlines())


def get_int(path):
    try:
        return int(path.read_text())
    except OSError:
        return None


def snapshot():
    memory = fields("/proc/meminfo")
    vm = fields("/proc/vmstat")
    cpu_mhz = [float(line.split(":", 1)[1]) for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("cpu MHz")]
    return {
        "time_unix_s": time.time(),
        "ac": get_int(AC),
        "mem_available_kib": int(memory["MemAvailable"]),
        "swap_used_kib": int(memory["SwapTotal"]) - int(memory["SwapFree"]),
        "swap_in_pages": int(vm["pswpin"]),
        "swap_out_pages": int(vm["pswpout"]),
        "memory_psi": Path("/proc/pressure/memory").read_text().splitlines(),
        "package_millicelsius": [get_int(path) for path in CORETEMP],
        "package_throttle_count": get_int(CPU0_THROTTLE),
        "snapshot_cpu_mhz": cpu_mhz,
    }


def stop_reason(initial, sample, check_pressure=True):
    if sample["ac"] != 1:
        return "AC unavailable"
    if sample["mem_available_kib"] < 2 * 1024 * 1024:
        return "MemAvailable below 2 GiB"
    if (sample["swap_out_pages"] - initial["swap_out_pages"] >= 256 or
            sample["swap_in_pages"] - initial["swap_in_pages"] >= 256):
        return "swap activity reached 256 pages"
    if check_pressure and any(float(row.split()[1].split("=")[1]) > 0.1 for row in sample["memory_psi"]):
        return "memory pressure avg10 exceeded 0.10%"
    before, after = initial["package_throttle_count"], sample["package_throttle_count"]
    if before is not None and after is not None and after > before:
        return "package thermal throttle counter increased"
    return None


def require_ac(check_pressure=True):
    start = snapshot()
    reason = stop_reason(start, start, check_pressure)
    if reason:
        raise SystemExit(reason)
    return start


def cpu_trial(binary, mask, arguments, trial, detailed=False):
    start = require_ac()
    cpus = ",".join(str(x) for x in mask)
    env = dict(os.environ, OMP_NUM_THREADS=str(len(mask)), OMP_PROC_BIND="true",
               OMP_PLACES=",".join("{%s}" % x for x in mask), OMP_DYNAMIC="false")
    command = ["taskset", "-c", cpus, binary, *map(str, arguments)]
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True)
    samples, reason = [], None
    while process.poll() is None:
        sample = snapshot()
        if detailed:
            samples.append(sample)
        reason = stop_reason(start, sample)
        if reason:
            process.terminate()
            break
        time.sleep(0.25)
    out, err = process.communicate()
    end = snapshot()
    reason = reason or stop_reason(start, end)
    row = {"trial": trial, "command": command, "mask": mask, "start": start, "end": end,
           "returncode": process.returncode}
    if samples:
        row["samples"] = samples
    if err:
        row["stderr"] = err
    if out:
        row["measurement"] = json.loads(out)
    if reason:
        row["stop"] = reason
    print(json.dumps(row), flush=True)
    if reason or process.returncode:
        raise SystemExit(reason or process.returncode)


def storage_trial(path, block, random_reads, trial):
    start = require_ac()
    size = 1 << 30
    rounds = 3
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    offsets = random.Random(52331 + trial)
    times, read = [], 0
    reason = None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size < rounds * size:
            raise ValueError("need an existing regular file of at least 3 GiB")
        base = trial * size
        max_reads = min(size // block, 8000)
        with mmap.mmap(-1, block) as buffer:
            t0 = time.perf_counter()
            for i in range(max_reads):
                if i % 256 == 0:
                    reason = stop_reason(start, snapshot())
                    if reason or time.perf_counter() - t0 >= 3:
                        break
                index = offsets.randrange(size // block) if random_reads else i
                offset = base + index * block
                begin = time.perf_counter_ns()
                n = os.preadv(fd, [buffer], offset)
                times.append(time.perf_counter_ns() - begin)
                if n != block:
                    raise OSError(f"short read ({n} of {block} bytes)")
                read += n
            elapsed = time.perf_counter() - t0
    finally:
        os.close(fd)

    def percentile(percent):
        return sorted(times)[((len(times) - 1) * percent + 50) // 100] / 1e3 if times else None

    end = snapshot()
    reason = reason or stop_reason(start, end)
    print(json.dumps({"trial": trial + 1, "test": "random" if random_reads else "sequential",
                      "block_bytes": block, "filename": Path(path).name, "file_size": info.st_size,
                      "direct": True, "window_start": base, "window_bytes": size,
                      "reports": {"read_bytes": read, "requests": len(times), "seconds": elapsed,
                                  "gb_s": read / elapsed / 1e9, "median_us": percentile(50),
                                  "p95_us": percentile(95)},
                      "start": start, "end": end, "stop": reason}), flush=True)
    if reason:
        raise SystemExit(reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("cpu", "sustained", "storage"))
    parser.add_argument("path", help="compiled cpu-probe or existing regular file")
    args = parser.parse_args()
    if args.suite == "cpu":
        for trial in range(1, 4):
            for kib in (8, 32, 64, 256, 1024, 2048, 4096, 8192, 16384, 65536):
                for mask in (MASKS[:2] if trial % 2 else reversed(MASKS[:2])):
                    cpu_trial(args.path, mask, ["latency", kib], trial)
            for mask in (MASKS if trial % 2 else reversed(MASKS)):
                for mode in ("read", "copy", "triad"):
                    cpu_trial(args.path, mask, [mode, 128 * 1024, 0.6], trial)
    elif args.suite == "sustained":
        for trial in range(1, 13):
            cpu_trial(args.path, MASKS[-2], ["read", 128 * 1024, 9.5], trial, detailed=True)
    else:
        for trial in range(3):
            for block, random_reads in ((1 << 20, False), (4096, True), (128 << 10, True)):
                storage_trial(args.path, block, random_reads, trial)
