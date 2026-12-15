"""Reduce each process to one observation before comparing matched runs."""
import json
from pathlib import Path
import runpy
import sys
from statistics import median

here = Path(__file__).resolve().parent
baseline = runpy.run_path(str(here.parent / "EXP-002/summarize.py"))
repeat = sys.argv[1:] == ["--repeat"]
with (here / ("repeat.jsonl" if repeat else "trials.jsonl")).open() as source:
    rows = list(map(json.loads, source))


def rates(row):
    workload = row["workload"]
    if workload == "gate":
        samples = row["measurement"]["measurements"]
        return {p: median(s["logical_gb_s"] for s in samples if s["pattern"] == p)
                for p in ("hot", "rotating")}
    metrics = baseline["summarise"]([row])["metrics"]
    keys = ("decode_tok_s", "decode_p50_ms", "decode_p95_ms", "process_rss_peak_mib",
            "decode_bytes_per_advance", "decode_major_faults") if workload == "decode" else ("pp_tok_s",)
    return {key: metrics[key]["median"] for key in keys}


report = {}
cases = [("decode", 6)]
if not repeat:
    cases.extend([("gate", 4), ("prefill", 1)])
for cores in (2, 10):
    for workload, count in cases:
        subset = [r for r in rows if len(r["mask"]) == cores and r["workload"] == workload]
        assert len(subset) == 2 * count
        data = {(r["trial"], r["variant"]): rates(r) for r in subset}
        for metric in data[1, "control"]:
            control = [data[i, "control"][metric] for i in range(1, count + 1)]
            candidate = [data[i, "vnni"][metric] for i in range(1, count + 1)]
            entry = {v: baseline["distribution"](items)
                     for v, items in [("control", control), ("vnni", candidate)]}
            if all(control):
                changes = [100 * (b / a - 1) for a, b in zip(control, candidate)]
                entry.update(paired_percent=changes, median_percent=median(changes))
            report[f"{cores}c_{metric}"] = entry
print(json.dumps(report, indent=2))
