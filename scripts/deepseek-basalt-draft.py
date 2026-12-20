"""Prepare the AtomicChat 1214 DSpark draft for Basalt 0.10.0."""

import argparse
import hashlib
from pathlib import Path

import gguf
import numpy as np

SOURCE_SHA256 = "d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c"
Q = gguf.GGMLQuantizationType


def convert(source: Path, output: Path) -> None:
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Expected the AtomicChat 1214 DSpark GGUF")
    reader = gguf.GGUFReader(source)
    writer = gguf.GGUFWriter(output, "dflash")
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in ("general.architecture", "general.file_type"):
            continue
        writer.add_key_value(key, field.contents(), *field.types)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    converted = set()
    for tensor in reader.tensors:
        data, kind = tensor.data, tensor.tensor_type
        if kind == Q.BF16 and not tensor.name.startswith("markov_"):
            data = gguf.quantize(gguf.dequantize(data, kind), Q.Q8_0)
            kind = Q.Q8_0
            converted.add(tensor.name)
        writer.add_tensor(tensor.name, data, raw_dtype=kind)
    if len(converted) != 25:
        raise ValueError("Unexpected projection count")
    output.touch(exist_ok=False)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        copy = gguf.GGUFReader(output)
        for old, new in zip(reader.tensors, copy.tensors, strict=True):
            if old.name != new.name or not np.array_equal(old.shape, new.shape):
                raise ValueError(f"Tensor layout mismatch at {old.name}")
            if old.name in converted:
                if new.tensor_type != Q.Q8_0:
                    raise ValueError(f"Expected Q8_0 at {old.name}")
            elif old.tensor_type != new.tensor_type or not np.array_equal(old.data, new.data):
                raise ValueError(f"Unexpected change at {old.name}")
    except BaseException:
        output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
