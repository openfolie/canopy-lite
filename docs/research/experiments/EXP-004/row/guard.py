"""Run a single benchmark or test with EXP-001 resource checks."""
import json
import os
import runpy
import signal
import subprocess
import sys

system = runpy.run_path("docs/research/experiments/EXP-001/run-probes.py")
start = system["require_ac"]()
print(json.dumps(start), file=sys.stderr, flush=True)
process = subprocess.Popen(sys.argv[2:], start_new_session=True)
try:
    while True:
        try:
            status = process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            status = None
        sample = system["snapshot"]()
        reason = system["stop_reason"](start, sample)
        if any(sample[key] != start[key] for key in ("swap_in_pages", "swap_out_pages")):
            reason = "swap activity"
        if sample["time_unix_s"] - start["time_unix_s"] > float(sys.argv[1]):
            reason = "timeout"
        if reason or status is not None:
            print(json.dumps(sample), file=sys.stderr, flush=True)
            sys.exit(reason or status)
finally:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait()
