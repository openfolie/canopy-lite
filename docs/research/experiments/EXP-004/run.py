"""Paired resident trials using the original EXP-001 and EXP-002 guards."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import struct

base = Path(__file__).resolve().parents[1]
runner = runpy.run_path(str(base / "EXP-002/run-baseline.py"))
cache = Path.home() / ".cache/canopy-lite-research"
model = str(cache / "models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
masks = ((0, 2), (0, 2, *range(4, 12)))
reference = {}
with (base / "EXP-002/cpu-p-warm.jsonl").open() as source:
    for record in map(json.loads, source):
        reference[record["workload"]] = record["measurement"]["result"]["output_ids"]


def run(variant, mask, trial, workload):
    output = io.StringIO()
    folder = cache / "exp004"
    with redirect_stdout(output):
        try:
            if workload == "gate":
                runner["require_ac"]()
                assert runner["residency"](model, "warm")["fraction"] >= 0.99
                order = "hot" if trial % 2 else "rotating"
                runner["system"]["cpu_trial"]("timeout", mask, [
                    "--kill-after=3s", "45s", str(folder / f"weight-locality-{variant}"),
                    model, "q5_0", str(len(mask)), order], trial)
            else:
                runner["one_trial"](str(folder / f"inference-probe-{variant}"), model,
                                    "cpu", mask, "warm", trial, workload, False)
        except BaseException:
            import sys
            print(output.getvalue(), file=sys.stderr)
            raise
    row = json.loads(output.getvalue().replace(str(cache), "$CACHE"))
    row.update(variant=variant, workload=workload)
    measurement = row["measurement"]
    if workload == "gate":
        check = set()
        for sample in measurement["measurements"]:
            check.add((sample["pattern"], sample["checksum"]))
            assert sample["storage_read_bytes"] == 0
        assert len(check) == 2
    elif workload == "logits":
        result = measurement["result"]
        values = result.pop("logits")
        assert len(values) == 151936
        check = hashlib.sha256(struct.pack("<151936f", *values)).hexdigest()
        result["f32_sha256"] = check
    else:
        check = measurement["result"]["output_ids"]
    print(json.dumps(row), flush=True)
    if workload in reference:
        assert check == reference[workload]
    return check


if __name__ == "__main__":
    os.environ["CANOPY_BENCH_LOGIT_IDS"] = "0"
    for workload, count in [("logits", 1), ("gate", 4), ("decode", 6), ("prefill", 1)]:
        for trial in range(1, count + 1):
            for mask in masks if trial % 2 else reversed(masks):
                order = ["control", "vnni"]
                if trial % 2 == 0:
                    order.reverse()
                first, second = [run(v, mask, trial, workload) for v in order]
                assert first == second, (workload, mask, trial)
