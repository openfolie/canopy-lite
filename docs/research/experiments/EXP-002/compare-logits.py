"""Compare the final logit row for identical, explicitly recorded token IDs."""

import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def load(file):
    record = json.loads(Path(file).read_text())
    result = record["measurement"]["result"]
    row = result["logits"]
    assert len(row) == 151936, (file, len(row))
    assert all(map(math.isfinite, row)), file
    a, b = sorted(range(len(row)), key=row.__getitem__, reverse=True)[:2]
    return row, {
        "backend": record["measurement"]["backend"], "logits": len(row), "top_id": a,
        "prompt_ids": result["prompt_ids"], "runner_up_id": b, "top_margin": row[a] - row[b],
        "f32_sha256": hashlib.sha256(struct.pack(f"<{len(row)}f", *row)).hexdigest(),
    }


reference, info = load(sys.argv[1])
summary = {"reference": info, "comparisons": []}
for file in sys.argv[2:]:
    row, comparison = load(file)
    assert comparison["prompt_ids"] == info["prompt_ids"], (file, comparison["prompt_ids"])
    errors = [abs(got - target) for got, target in zip(row, reference)]
    comparison.update({
        "same_top": comparison["top_id"] == info["top_id"],
        "mae": math.fsum(errors) / len(errors),
        "rmse": math.sqrt(math.fsum(error**2 for error in errors) / len(errors)),
        "max_abs_error": max(errors),
    })
    summary["comparisons"].append(comparison)
print(json.dumps(summary, indent=2))
