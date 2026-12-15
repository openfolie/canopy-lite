from pathlib import Path
import statistics
import subprocess
import sys

base = Path(__file__).resolve().parent
model = Path.home() / ".cache/canopy-lite-research/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
for cpu in (0, 4):
    command = [sys.executable, base / "guard.py", "25", "taskset", "-c", str(cpu), base / "row", model]
    raw = base / f"row-{cpu}.csv"
    with raw.open("w") as output, (base / f"guard-{cpu}.log").open("w") as err:
        print("pair,kernel,repetitions,elapsed_ns,result_bits", file=output, flush=True)
        subprocess.run(command, stdout=output, stderr=err, check=True)
    times = {"avx2": [], "vnni": []}
    for line in raw.read_text().splitlines()[1:]:
        pair, kernel, count, elapsed, result = line.split(",")
        if int(pair) > 0:
            times[kernel].append(int(elapsed) / int(count))
    ratios = [a / v for a, v in zip(times["avx2"], times["vnni"])]
    for label, values in [*times.items(), ("speedup",ratios)]:
        print(cpu, label, "median/min/max", statistics.median(values), min(values), max(values))
    print(cpu,"wins",sum(v>1 for v in ratios))
