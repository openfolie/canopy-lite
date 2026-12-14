"""Profile the existing EXP-002 x86-64 CPU probe, without changing its binary."""

import argparse
from collections import deque
import ctypes
import errno
import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import time


baseline = runpy.run_path(str(Path(__file__).resolve().parents[1] / "EXP-002/run-baseline.py"))
libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.argtypes = (ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
libc.ptrace.restype = ctypes.c_long
libc.syscall.restype = ctypes.c_long
PTRACE_GETREGS, PTRACE_DETACH = 12, 17
PTRACE_SEIZE, PTRACE_INTERRUPT = 0x4206, 0x4207
PTRACE_O_EXITKILL, PTRACE_EVENT_STOP = 1 << 20, 128
WAIT_ALL_THREADS = 0x40000000
SYS_PERF_EVENT_OPEN = 298


class Registers(ctypes.Structure):
    # Linux x86-64 sys/user.h, struct user_regs_struct.
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "r15 r14 r13 r12 rbp rbx r11 r10 r9 r8 rax rcx rdx rsi rdi orig_rax "
        "rip cs eflags rsp ss fs_base gs_base ds es fs gs"
    ).split()]


class PerfAttrV0(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32), ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64), ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64), ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64), ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32), ("config1", ctypes.c_uint64),
    ]


def check_counters():
    pmu = Path("/sys/bus/event_source/devices/uncore_imc_free_running_0")
    checks = [("user_thread_clock", 1, 1, 0, -1), ("user_cycles", 0, 0, 0, -1),
              ("user_instructions", 0, 1, 0, -1)]
    if pmu.exists():
        alias = dict(field.split("=") for field in (pmu / "events/data_read").read_text().strip().split(","))
        config = int(alias["event"], 0) | int(alias["umask"], 0) << 8
        checks.append(("imc0_data_read", int((pmu / "type").read_text()), config, -1, 0))
    outcome = {}
    for label, pmu_type, config, pid, cpu in checks:
        # Leave the event disabled. Exclude kernel and hypervisor for thread tests only.
        flags = 1 | ((1 << 5 | 1 << 6) if pid == 0 else 0)
        attr = PerfAttrV0(pmu_type, ctypes.sizeof(PerfAttrV0), config, 0, 0, 0, flags, 0, 0, 0)
        fd = libc.syscall(SYS_PERF_EVENT_OPEN, ctypes.byref(attr), pid, cpu, -1, 0)
        outcome[label] = "opened" if fd >= 0 else errno.errorcode.get(ctypes.get_errno(), "unknown")
        if fd >= 0:
            os.close(fd)
    print(json.dumps({"perf_event_paranoid": int(Path("/proc/sys/kernel/perf_event_paranoid").read_text()),
                      "events": outcome}), flush=True)


def ptrace(request, tid, data=None):
    if libc.ptrace(request, tid, None, data) == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def sample_ip(tid, process):
    start = time.monotonic_ns()
    ptrace(PTRACE_SEIZE, tid, PTRACE_O_EXITKILL)
    ptrace(PTRACE_INTERRUPT, tid)
    while True:
        waited, status = os.waitpid(tid, WAIT_ALL_THREADS | os.WNOHANG)
        if waited:
            break
        if time.monotonic_ns() - start > 50_000_000:
            raise TimeoutError("ptrace stop exceeded 50 ms")
        time.sleep(0.0001)
    if not os.WIFSTOPPED(status):
        if tid == process.pid:
            process.returncode = os.waitstatus_to_exitcode(status)
        return {"exited": True}
    if status >> 16 != PTRACE_EVENT_STOP:
        ptrace(PTRACE_DETACH, tid, os.WSTOPSIG(status))
        return {"other_stop": status}
    registers = Registers()
    try:
        ptrace(PTRACE_GETREGS, tid, ctypes.byref(registers))
    finally:
        ptrace(PTRACE_DETACH, tid)
    return {"ip": hex(registers.rip), "interrupt_resume_ns": time.monotonic_ns() - start}


def tasks(pid, detail):
    result = {}
    for path in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            name, fields = (path / "stat").read_text().split(" (", 1)[1].rsplit(") ", 1)
            fields = fields.split()
            role = "caller" if int(path.name) == pid else "worker" if name.startswith("kinetic-") else "other"
            task = {"role": role, "name": name, "state": fields[0], "last_cpu": int(fields[36])}
            if detail:
                task["schedstat"] = list(map(int, (path / "schedstat").read_text().split()))
                for line in (path / "status").read_text().splitlines():
                    if line.startswith(("voluntary_ctxt_switches:", "nonvoluntary_ctxt_switches:")):
                        key, value = line.split(":")
                        task[key] = int(value)
            result[int(path.name)] = task
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result


def one_trial(args, mask, workload, mode, trial):
    helper = 11 if mask == (0, 2) else 1
    os.sched_setaffinity(0, {helper})
    initial = baseline["require_ac"](check_pressure=False)
    residency = baseline["residency"](args.model, "warm")
    if residency["fraction"] < 0.99:
        raise SystemExit("model file page residency outside target band")
    command = ["taskset", "-c", ",".join(map(str, mask)), args.probe, args.model,
               str(len(mask)), "cpu", workload]
    record = {"mode": mode, "workload": workload, "trial": trial, "mask": mask,
              "helper": helper, "command": command, "host_start": initial,
              "file_residency_before": residency, "samples": [], "task_snapshots": []}
    pressure_window = deque([initial])
    rng = random.Random(71020 + trial)
    launched = time.monotonic_ns()
    deadline = time.monotonic() + 60
    next_guard = time.monotonic()
    next_inventory = next_ip = time.monotonic() + 0.30
    next_role = "caller"
    memory_map = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            while process.poll() is None:
                now = time.monotonic()
                if now >= next_guard:
                    reason = baseline["sustained_stop"](initial, baseline["snapshot"](), pressure_window)
                    if reason or now >= deadline:
                        record["stop"] = reason or "trial exceeded 60 seconds"
                        process.kill()
                        break
                    next_guard = now + 0.3
                if now >= next_inventory or mode == "sample" and now >= next_ip:
                    detailed = now >= next_inventory
                    try:
                        stamp = time.monotonic_ns()
                        current = tasks(process.pid, detail=detailed)
                        if detailed:
                            record["task_snapshots"].append({"ns": stamp, "tasks": current})
                            if not memory_map:
                                memory_map = Path(f"/proc/{process.pid}/maps").read_text().splitlines()
                            next_inventory = now + 0.2
                        if mode == "sample" and now >= next_ip:
                            choices = [tid for tid, task in current.items() if task["role"] == next_role]
                            if choices:
                                tid = rng.choice(choices)
                                datum = {"ns": stamp, "tid": tid, **current[tid]}
                                if datum["state"] == "R":
                                    try:
                                        datum.update(sample_ip(tid, process))
                                    except TimeoutError as error:
                                        datum["sample_error"] = str(error)
                                        record["samples"].append(datum)
                                        record["stop"] = str(error)
                                        process.kill()
                                        if tid != process.pid:
                                            os.waitpid(tid, WAIT_ALL_THREADS)
                                        break
                                    except (OSError, ChildProcessError) as error:
                                        datum["sample_error"] = str(error)
                                record["samples"].append(datum)
                            next_role = "worker" if next_role == "caller" else "caller"
                            next_ip = now + rng.uniform(0.009, 0.017)
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                time.sleep(0.002 if mode == "sample" else 0.012)
        finally:
            if process.poll() is None:
                process.kill()
        stdout, stderr = process.communicate()
        finished = time.monotonic_ns()
    record["returncode"] = process.returncode
    record["host_end"] = baseline["snapshot"]()
    reason = baseline["sustained_stop"](initial, record["host_end"], pressure_window)
    if reason:
        record.setdefault("stop", reason)
    if stderr:
        record["stderr"] = stderr
    if stdout:
        record["measurement"] = json.loads(stdout)
        result = record["measurement"]["result"]
        # Callback offsets share the Linux monotonic clock with this parent.
        # Process removal upper-bounds the absolute time of the final callback.
        last = result["callback_ms"][-1]
        first = result["callback_ms"][0] if workload == "decode" else 0
        margin_ns = 50_000_000
        record["interior_ns"] = [
            finished - round((last - first) * 1e6) + margin_ns,
            launched + round(last * 1e6) - margin_ns,
        ]
    record["launch_ns"], record["finish_ns"] = launched, finished
    if mode == "sample":
        record["maps"] = [line for line in memory_map if "/" in line and
                          (line.split()[1].endswith("p") or "x" in line.split()[1])]
    print(json.dumps(record), flush=True)
    if process.returncode or "stop" in record:
        raise SystemExit(record.get("stop") or process.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-counters", action="store_true")
    parser.add_argument("--probe")
    parser.add_argument("--model")
    parser.add_argument("--workload", choices=("prefill", "decode"), action="append")
    parser.add_argument("--affinity", choices=("p", "physical"), action="append")
    parser.add_argument("--mode", choices=("control", "sample"), action="append")
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    if args.check_counters:
        check_counters()
    else:
        if not all((args.probe, args.model, args.workload, args.affinity, args.mode)) or args.trials < 1:
            parser.error("probe, model, workload, affinity, mode and positive trials are required")
        masks = {"p": (0, 2), "physical": (0, 2, *range(4, 12))}
        for trial in range(1, args.trials + 1):
            for workload in args.workload:
                for affinity in args.affinity if trial % 2 else reversed(args.affinity):
                    for mode in args.mode if trial % 2 else reversed(args.mode):
                        one_trial(args, masks[affinity], workload, mode, trial)
