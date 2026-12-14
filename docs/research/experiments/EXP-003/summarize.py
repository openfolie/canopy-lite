"""Summarize matched CPU trials and symbolize native sampled addresses."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


# Address range of the caller's completion poll in the exact EXP-002 binary,
# from objdump's conditional branch, sched_yield and pause loop.
BASELINE_PROBE_SHA256 = "6409e2f731f6ecc81b9634c1496d59df7118d69f4fb081774c852fa0d56e0f7c"
CALLER_WAIT = range(0x1DE452, 0x1DE492)


def ranges(rows):
    addresses = defaultdict(set)
    for row in rows:
        bases, maps = {}, []
        for line in row.get("maps", []):
            span, permissions, offset, _, _, path = line.split(maxsplit=5)
            start, end = (int(value, 16) for value in span.split("-"))
            if int(offset, 16) == 0:
                bases.setdefault(path, start)
            if "x" in permissions:
                maps.append((start, end, path))
        low, high = row["interior_ns"]
        row["interior_samples"] = [sample for sample in row["samples"] if low <= sample["ns"] <= high]
        for sample in row["interior_samples"]:
            if "ip" not in sample:
                continue
            ip = int(sample["ip"], 16)
            for start, end, path in maps:
                if start <= ip < end and path in bases:
                    address = ip - bases[path]  # These executable and library ELF images are PIE.
                    sample["symbol_key"] = path, address
                    addresses[path].add(address)
                    break
    return addresses


def symbols(addresses):
    result = {}
    for path, values in addresses.items():
        data = "".join(f"{address:#x}\n" for address in sorted(values))
        lines = subprocess.check_output(
            ["addr2line", "-a", "-f", "-i", "-C", "-e", str(Path(path).expanduser())], input=data, text=True,
        ).splitlines()
        for line in lines:
            if line.startswith("0x"):
                address = int(line, 16)
                result[path, address] = []
            else:
                result[path, address].append(line)
    return result


def classify(sample, known, reference_binaries):
    if "ip" not in sample:
        return "non-R" if sample["state"] != "R" else "missing_IP", "", ""
    frames = known.get(sample.get("symbol_key"), [])
    functions = frames[::2]
    if not functions or functions[0] == "??":
        return "unresolved", "", ""
    function = functions[0]
    module, address = sample["symbol_key"]
    if module in reference_binaries and address in CALLER_WAIT and function == "kinetic_cpu::pool::Pool::run":
        return "caller_completion_poll", "", function
    for frame in functions:
        dot = re.search(r"kdot::(?:\w+::)*(q[4568]_[0k](?:\b|_impl))", frame)
        if dot:
            return "quant_dot", dot[1].removesuffix("_impl").upper(), function
    stack = "\n".join(frames)
    if "kdot::" in stack:
        return "quant_dot", "other", function
    if "sched_yield" in stack:
        return "yield", "", function
    if any("kinetic_cpu::matmul::" in frame for frame in functions):
        return "matrix_other", "", function
    if "kinetic_cpu::pool::" in stack:
        return "pool", "", function
    if "kinetic_models::blocks::attention" in stack:
        return "attention", "", function
    return "other", "", function


def task_runtime(row):
    first, last = row["interior_ns"]
    inventory = [entry for entry in row["task_snapshots"] if first <= entry["ns"] <= last]
    before, after = inventory[0], inventory[-1]
    elapsed = after["ns"] - before["ns"]
    roles = defaultdict(float)
    for tid, task in after["tasks"].items():
        if tid in before["tasks"]:
            roles[task["role"]] += (
                task["schedstat"][0] - before["tasks"][tid]["schedstat"][0]
            ) / elapsed
    return {role: round(cores, 3) for role, cores in roles.items()}


def summarize(rows, baseline_root):
    baseline = {}
    for line in (baseline_root / "cpu-p-warm.jsonl").open():
        row = json.loads(line)
        baseline[row["workload"]] = row["measurement"]["result"]["output_ids"]
    assert baseline["decode"][:-1] == [
        int(value) for value in (baseline_root / "fixed-decode-inputs.txt").read_text().split()
    ]
    known = symbols(ranges(rows))
    reference_binaries = {
        path for path in {row["command"][3] for row in rows}
        if hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest() == BASELINE_PROBE_SHA256
    }
    cells = defaultdict(list)
    groups = defaultdict(Counter)
    names = defaultdict(Counter)
    formats = defaultdict(Counter)
    for row in rows:
        result = row["measurement"]["result"]
        workload, cores = row["workload"], len(row["mask"])
        is_decode = workload == "decode"
        begin = result["after_first"] if is_decode else result["before"]
        elapsed = result["decode_ms"] - result["boundary_probe_ms"] if is_decode else result["prefill_ms"]
        units = result["decode_advances"] if is_decode else result["prompt_tokens"]
        trial = {
            "trial": row["trial"], "tokens_s": round(units * 1000 / elapsed, 3),
            "same_ids": result["output_ids"] == baseline[workload],
            "within_phase_storage_bytes": result["after"]["storage_read_bytes"] - begin["storage_read_bytes"],
            "within_phase_major_faults": result["after"]["major_faults"] - begin["major_faults"],
            "within_phase_minor_faults": result["after"]["minor_faults"] - begin["minor_faults"],
            "interior_s": round((row["interior_ns"][1] - row["interior_ns"][0]) / 1e9, 3),
            "interior_runtime_cores": task_runtime(row),
            "temperature_start_c": [value / 1000 for value in row["host_start"]["package_millicelsius"]],
            "temperature_end_c": [value / 1000 for value in row["host_end"]["package_millicelsius"]],
            "process_s": round((row["finish_ns"] - row["launch_ns"]) / 1e9, 3),
        }
        cells[workload, cores, row["mode"]].append(trial)
        trial_counts = defaultdict(Counter)
        interrupt_delays = []
        for sample in row["interior_samples"]:
            category, fmt, function = classify(sample, known, reference_binaries)
            group = workload, cores, sample["role"]
            groups[group][category] += 1
            trial_counts[sample["role"]][category] += 1
            if "interrupt_resume_ns" in sample:
                interrupt_delays.append(sample["interrupt_resume_ns"] / 1e6)
            if function:
                names[group][function] += 1
            if fmt:
                formats[group][fmt] += 1
        if trial_counts:
            trial["sample_counts"] = trial_counts
        if interrupt_delays:
            interrupt_delays.sort()
            trial["interrupt_resume_ms"] = {
                "median": round(median(interrupt_delays), 3),
                "p95": round(interrupt_delays[int(0.95 * len(interrupt_delays))], 3),
                "max": round(interrupt_delays[-1], 3),
            }
    return {
        "timing": [
            {"workload": workload, "cores": cores, "mode": mode,
             "median_tokens_s": median(trial["tokens_s"] for trial in trials), "trials": trials}
            for (workload, cores, mode), trials in sorted(cells.items())
        ],
        "samples": [
            {"workload": workload, "cores": cores, "role": role, "counts": dict(counts.most_common()),
             "quant_formats": dict(formats[key].most_common()), "symbols": dict(names[key].most_common())}
            for key, counts in sorted(groups.items())
            for workload, cores, role in [key]
        ],
    }


if __name__ == "__main__":
    raw = [json.loads(line) for line in Path(sys.argv[1]).open()]
    print(json.dumps(summarize(raw, Path(__file__).resolve().parents[1] / "EXP-002"), indent=2))
