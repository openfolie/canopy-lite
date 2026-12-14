"""Run fixed-token Kinetic trials and verify file residency before each one."""

import argparse
from collections import deque
import ctypes
import json
import mmap
import os
from pathlib import Path
import runpy
import subprocess
import time


system = runpy.run_path(str(Path(__file__).resolve().parents[1] / "EXP-001/run-probes.py"))
require_ac = system["require_ac"]
snapshot = system["snapshot"]
stop_reason = system["stop_reason"]
libc = ctypes.CDLL(None, use_errno=True)
libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
libc.mincore.restype = ctypes.c_int


def sustained_stop(initial, sample, window):
    reason = stop_reason(initial, sample, check_pressure=False)
    if reason:
        return reason
    window.append(sample)
    while len(window) > 1 and sample["time_unix_s"] - window[1]["time_unix_s"] >= 3:
        window.popleft()
    elapsed = sample["time_unix_s"] - window[0]["time_unix_s"]
    if elapsed >= 3:
        start, end = (int(point["memory_psi"][1].rsplit("=", 1)[1]) for point in (window[0], sample))
        if (end - start) / (elapsed * 1e6) >= 0.02:
            return "full memory pressure reached 2% over three seconds"
    return None


def residency(model, condition):
    with open(model, "rb", buffering=0) as f:
        size = os.fstat(f.fileno()).st_size
        pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        if condition == "cold":
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        else:
            while f.read(4 << 20):
                pass
        with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY) as view:
            first = ctypes.c_char.from_buffer(view)
            residency_vector = (ctypes.c_ubyte * pages)()
            if libc.mincore(ctypes.addressof(first), size, residency_vector) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            del first
            resident = sum(byte & 1 for byte in residency_vector)
    return {"pages": pages, "resident": resident, "fraction": resident / pages}


def process_telemetry(pid):
    rows = {"time_unix_s": time.time(), "gpu_clients": {}}
    base = Path("/proc") / str(pid)
    try:
        smaps = (base / "smaps_rollup").read_text()
        for line in smaps.splitlines():
            key, _, value = line.partition(":")
            if key in ("Pss", "Rss", "Pss_Anon", "Pss_File"):
                rows[key.lower() + "_kib"] = int(value.split()[0])
        for fd in (base / "fdinfo").iterdir():
            try:
                data = dict(line.split(":", 1) for line in fd.read_text().splitlines()
                            if line.startswith("drm-") and ":" in line)
                if "drm-client-id" in data:
                    rows["gpu_clients"][data["drm-client-id"].strip()] = {
                        key: int(value.split()[0]) for key, value in data.items()
                        if key.startswith("drm-engine-") and value.strip().endswith(" ns")
                    }
            except FileNotFoundError:
                continue
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return rows


def one_trial(binary, model, device, mask, condition, trial, workload, telemetry):
    start = require_ac(check_pressure=False)
    file_before = residency(model, condition)
    record = {
        "device": device, "mask": mask, "trial": trial, "cache": condition, "workload": workload,
        "file_residency_before": file_before, "host_start": start,
    }
    if ((condition == "cold" and file_before["fraction"] > 0.01) or
            (condition == "warm" and file_before["fraction"] < 0.99)):
        record["skipped"] = "model file page residency outside target band"
        print(json.dumps(record), flush=True)
        return
    command = ["taskset", "-c", ",".join(map(str, mask)), binary, model, str(len(mask)), device, workload]
    record["command"] = command
    with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        deadline = time.monotonic() + 60
        reason = None
        samples = []
        pressure_window = deque([start])
        while True:
            try:
                stdout, stderr = process.communicate(timeout=0.3)
                break
            except subprocess.TimeoutExpired:
                if telemetry:
                    samples.append(process_telemetry(process.pid))
                reason = sustained_stop(start, snapshot(), pressure_window)
                if not reason and time.monotonic() >= deadline:
                    reason = "trial exceeded 60 seconds"
                if reason:
                    process.terminate()
                    stdout, stderr = process.communicate(timeout=5)
                    break
        record["returncode"] = process.returncode
        if samples:
            record["telemetry"] = samples
        record["host_end"] = snapshot()
        reason = reason or sustained_stop(start, record["host_end"], pressure_window)
        if stderr:
            record["stderr"] = stderr
        if stdout:
            record["measurement"] = json.loads(stdout)
        if reason:
            record["stop"] = reason
        print(json.dumps(record), flush=True)
        if reason or process.returncode:
            raise SystemExit(reason or process.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe")
    parser.add_argument("model")
    parser.add_argument("device", choices=["cpu", "vulkan"])
    parser.add_argument("condition", choices=["warm", "cold"])
    parser.add_argument("mask", help="comma-separated logical CPU ids")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--first-trial", type=int, default=1)
    parser.add_argument("--telemetry", action="store_true",
                        help="collect PSS and DRM counters in a separate diagnostic trial")
    parser.add_argument("--workload", choices=("prefill", "decode", "text", "logits"),
                        action="append", required=True)
    args = parser.parse_args()
    for i in range(args.first_trial, args.first_trial + args.trials):
        for workload in args.workload:
            one_trial(args.probe, args.model, args.device, tuple(map(int, args.mask.split(","))),
                      args.condition, i, workload, args.telemetry)
