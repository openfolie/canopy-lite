"""Calculate logical matrix work for the exact resident Qwen2 GGUF."""

from collections import Counter
import json
from math import prod
import os
import struct
import sys


# Kinetic kinetic-quant/src/types.rs. (Name, elements per block, bytes per block.)
TYPES = {0: ("F32", 1, 4), 6: ("Q5_0", 32, 22), 8: ("Q8_0", 32, 34),
         12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210)}
GGUF_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def unpack(file, fmt):
    return struct.unpack("<" + fmt, file.read(struct.calcsize("<" + fmt)))[0]


def string(file):
    return file.read(unpack(file, "Q")).decode()


def skip_value(file, kind):
    if kind == 8:
        file.seek(unpack(file, "Q"), os.SEEK_CUR)
    elif kind == 9:
        element, count = unpack(file, "I"), unpack(file, "Q")
        if element in GGUF_VALUE_SIZES:
            file.seek(GGUF_VALUE_SIZES[element] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                skip_value(file, element)
    else:
        file.seek(GGUF_VALUE_SIZES[kind], os.SEEK_CUR)


def inventory(model):
    with open(model, "rb") as file:
        if file.read(4) != b"GGUF" or unpack(file, "I") != 3:
            raise ValueError("expected GGUF v3")
        tensors, fields = unpack(file, "Q"), unpack(file, "Q")
        for _ in range(fields):
            string(file)
            skip_value(file, unpack(file, "I"))
        shapes = Counter()
        totals = Counter()
        for _ in range(tensors):
            name, rank = string(file), unpack(file, "I")
            shape = tuple(unpack(file, "Q") for _ in range(rank))
            kind, block_len, block_bytes = TYPES[unpack(file, "I")]
            unpack(file, "Q")  # Tensor offset relative to the payload.
            n = prod(shape)
            if n % block_len:
                raise ValueError(f"partial block in {name}")
            packed_bytes = n // block_len * block_bytes
            totals["tensor_payload_bytes"] += packed_bytes
            role = name.split(".", 2)[-1] if name.startswith("blk.") else name
            if rank == 2 and name != "token_embd.weight":
                shapes[(role, kind, shape, packed_bytes)] += 1
                totals["matrix_bytes"] += packed_bytes
                totals["matrix_macs"] += n
            elif name == "token_embd.weight":
                totals["embedding_payload_bytes"] += packed_bytes
                totals["embedding_row_bytes"] += shape[0] // block_len * block_bytes
            elif rank == 1 and name.endswith(("norm.weight", "bias")):
                totals["norm_and_bias_bytes"] += packed_bytes
            else:
                raise ValueError(f"unclassified tensor {name}")
        if not any(shape[0] == "output.weight" for shape in shapes):
            raise ValueError("expected a separate, untied output head")
        totals["logical_weight_bytes"] = sum(totals[key] for key in (
            "matrix_bytes", "embedding_row_bytes", "norm_and_bias_bytes"))
        return {"header_bytes": file.tell(), "file_bytes": os.fstat(file.fileno()).st_size,
                "totals": dict(totals), "matrices": [
                    {"role": role, "format": kind, "shape_cols_rows": shape, "count": count,
                     "bytes": packed * count, "macs": prod(shape) * count}
                    for (role, kind, shape, packed), count in sorted(shapes.items())]}


if __name__ == "__main__":
    print(json.dumps(inventory(sys.argv[1]), indent=2))
