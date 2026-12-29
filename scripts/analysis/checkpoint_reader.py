"""Read tensor metadata/bytes from local torch-save ZIPs without importing torch.

The pickle reader allows only inert storage/tensor records and OrderedDict.
Unknown globals are rejected. It never imports or executes checkpoint classes.
"""

from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import json
import pickle
from pathlib import Path
import zipfile
import numpy as np


@dataclass
class Storage:
    dtype: str
    key: str
    length: int


@dataclass
class Tensor:
    storage: Storage
    offset: int
    shape: tuple
    stride: tuple


def rebuild(storage, offset, shape, stride, *unused):
    return Tensor(storage, int(offset), tuple(shape), tuple(stride))


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name in {
            "FloatStorage",
            "DoubleStorage",
            "LongStorage",
            "IntStorage",
            "HalfStorage",
            "BFloat16Storage",
            "ByteStorage",
            "BoolStorage",
        }:
            return name
        if module == "torch._utils" and name in {"_rebuild_tensor_v2", "_rebuild_tensor"}:
            return rebuild
        raise pickle.UnpicklingError(f"Rejected checkpoint global: {module}.{name}")

    def persistent_load(self, record):
        if record[0] != "storage":
            raise pickle.UnpicklingError("Unsupported persistent record")
        return Storage(record[1], str(record[2]), int(record[4]))


DTYPES = {
    "FloatStorage": "<f4",
    "DoubleStorage": "<f8",
    "LongStorage": "<i8",
    "IntStorage": "<i4",
    "HalfStorage": "<f2",
    "BFloat16Storage": "<u2",
    "ByteStorage": "u1",
    "BoolStorage": "?",
}


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.archive = zipfile.ZipFile(path)
        metadata = next(n for n in self.archive.namelist() if n.endswith("/data.pkl"))
        self.prefix = metadata.rsplit("/", 1)[0]
        order = f"{self.prefix}/byteorder"
        if order in self.archive.namelist() and self.archive.read(order) != b"little":
            raise ValueError("Only little-endian checkpoints are supported")
        self.data = Reader(io.BytesIO(self.archive.read(metadata))).load()
        self.state = {
            ".".join(p for p in k.split(".") if p not in {"_orig_mod", "module"}): v
            for k, v in self.data["state_dict"].items()
        }

    def array(self, tensor):
        storage = tensor.storage
        dtype = np.dtype(DTYPES[storage.dtype])
        content = self.archive.read(f"{self.prefix}/data/{storage.key}")
        return np.ndarray(
            tensor.shape,
            dtype=dtype,
            buffer=content,
            offset=tensor.offset * dtype.itemsize,
            strides=tuple(s * dtype.itemsize for s in tensor.stride),
        )

    def fingerprint(self, tensor):
        digest = hashlib.sha256()
        digest.update(json.dumps([tensor.storage.dtype, tensor.shape]).encode())
        digest.update(self.array(tensor).tobytes(order="C"))
        return digest.hexdigest()

    def component(self, prefix):
        return {
            k[len(prefix) :]: self.fingerprint(v)
            for k, v in self.state.items()
            if k.startswith(prefix) and isinstance(v, Tensor)
        }

    def close(self):
        self.archive.close()
