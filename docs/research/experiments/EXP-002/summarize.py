"""Summarise the raw dense-model records using per-trial values."""

import json
import math
import os
from pathlib import Path
from statistics import median


def distribution(values):
    if values:
        return {"median": median(values), "min": min(values), "max": max(values)}
    return None


def diff(after, before, key):
    values = [(source or {}).get(key) for source in (after, before)]
    return None if None in values else values[0] - values[1]


def nearest_rank(values, proportion):
    return sorted(values)[math.ceil(len(values) * proportion) - 1] if values else None


def summarise(trials):
    complete = [trial["measurement"] for trial in trials
                if "measurement" in trial and trial.get("returncode") == 0
                and not trial.get("stop") and "telemetry" not in trial]
    chosen = [measurement["result"] for measurement in complete]
    rows = []
    for measurement, case in zip(complete, chosen):
        after, before = case.get("after"), case.get("before")
        row = {
            "pp_tok_s": 1e3 * case["prompt_tokens"] / case["prefill_ms"],
            "first_chosen_ms": case["callback_ms"][0],
            "backend_ready_ms": measurement["backend_ready_ms"],
            "model_parsed_ms": measurement["model_parsed_ms"],
            "process_rss_peak_mib": (after or {}).get("peak_rss_kib", 0) / 1024 or None,
            "process_pss_after_mib": (after or {}).get("pss_kib", 0) / 1024 or None,
            "request_bytes_read": diff(after, before, "storage_read_bytes"),
            "request_minor_faults": diff(after, before, "minor_faults"),
            "request_major_faults": diff(after, before, "major_faults"),
        }
        if n := case["decode_advances"]:
            overhead = case.get("boundary_probe_ms") or 0
            decode = case["decode_ms"] - overhead
            stamps = case["callback_ms"]
            gaps = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
            gaps[0] -= overhead
            first = case.get("after_first")
            bytes_read = diff(after, first, "storage_read_bytes")
            user_ticks = diff(after, first, "user_ticks")
            system_ticks = diff(after, first, "system_ticks")
            row.update({
                "decode_tok_s": 1e3 * n / decode,
                "decode_p50_ms": median(gaps),
                "decode_p95_ms": nearest_rank(gaps, 0.95),
                "decode_bytes_per_advance": None if bytes_read is None else bytes_read / n,
                "decode_minor_faults": diff(after, first, "minor_faults"),
                "decode_major_faults": diff(after, first, "major_faults"),
                "decode_cpu_cores": None if user_ticks is None or system_ticks is None else (
                    1e3 * (user_ticks + system_ticks) / (decode * os.sysconf("SC_CLK_TCK"))),
                "boundary_probe_ms": overhead,
            })
        rows.append(row)
    return {
        "trials": len(rows), "skipped": len(trials) - len(rows),
        "metrics": {key: distribution([row[key] for row in rows if row[key] is not None])
                    for key in rows[0]} if rows else {},
        "consistent_output": len({tuple(case["output_ids"]) for case in chosen}) == 1,
    }


if __name__ == "__main__":
    baseline = Path(__file__).resolve().parent
    complete = {}
    for file in sorted(baseline.glob("*.jsonl")):
        grouped = {}
        for line in file.read_text().splitlines():
            trial = json.loads(line)
            workload = trial["workload"]
            if workload in ("prefill", "decode"):
                grouped.setdefault(workload, []).append(trial)
        if grouped:
            complete[file.stem] = {key: summarise(group) for key, group in grouped.items()}
    print(json.dumps(complete, indent=2))
