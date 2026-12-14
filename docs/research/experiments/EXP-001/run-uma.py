"""Compare CPU and GPU streams alone and with deliberately overlapping trials."""

import json
import os
from pathlib import Path
import runpy
import select
import subprocess
import sys
import time


helpers = runpy.run_path(str(Path(__file__).with_name("run-probes.py")))
require_ac = helpers["require_ac"]
snapshot = helpers["snapshot"]
stop_reason = helpers["stop_reason"]
cpu_trial = helpers["cpu_trial"]
CPU_MASK = (0, 2, 4, 5, 6, 7, 8, 9, 10, 11)


def run_pair(gpu_binary, cpu_binary, trial, simultaneous):
    start = require_ac()
    gpu = subprocess.Popen([gpu_binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True,
                           env=dict(os.environ, VK_DRIVER_FILES="/usr/share/vulkan/icd.d/intel_icd.json"))
    cpu = None
    try:
        available, _, _ = select.select([gpu.stdout], [], [], 12)
        if not available or gpu.stdout.readline().strip() != "ready":
            raise RuntimeError("GPU stream failed to initialise")
        command = [
            "taskset", "-c", ",".join(map(str, CPU_MASK)),
            cpu_binary, "read", str(128 * 1024), "4.5",
        ]
        if simultaneous:
            attributes = dict(os.environ, OMP_NUM_THREADS=str(len(CPU_MASK)), OMP_PROC_BIND="true",
                              OMP_PLACES=",".join("{%s}" % x for x in CPU_MASK), OMP_DYNAMIC="false")
            cpu_start = time.monotonic()
            cpu = subprocess.Popen(command, env=attributes, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
            time.sleep(0.35)
        gpu_start = time.monotonic()
        gpu.stdin.write("measure\n")
        gpu.stdin.close()
        gpu.stdin = None
        deadline = time.monotonic() + 15
        while gpu.poll() is None or (cpu is not None and cpu.poll() is None):
            reason = stop_reason(start, snapshot())
            if reason or time.monotonic() > deadline:
                raise RuntimeError(reason or "overlap trial deadline exceeded")
            time.sleep(0.2)
        stdout, stderr = gpu.communicate()
        if gpu.returncode:
            raise RuntimeError(stderr)
        record = {"trial": trial, "simultaneous": simultaneous, "start": start, "end": snapshot(),
                  "gpu": json.loads(stdout)}
        if cpu is not None:
            stdout, stderr = cpu.communicate()
            if cpu.returncode:
                raise RuntimeError(stderr)
            record["cpu"] = json.loads(stdout)
            record["gpu_trigger_after_cpu_s"] = gpu_start - cpu_start
        print(json.dumps(record), flush=True)
    finally:
        for process in (gpu, cpu):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


if __name__ == "__main__":
    for trial in range(1, 4):
        cpu_trial(sys.argv[2], CPU_MASK, ["read", 128 * 1024, 4.5], trial)
        for simultaneous in ((False, True) if trial % 2 else (True, False)):
            run_pair(sys.argv[1], sys.argv[2], trial, simultaneous)
