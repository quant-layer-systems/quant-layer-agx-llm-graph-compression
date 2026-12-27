"""Streaming safetensors BF16 reader with SHA-256 baseline verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np


class SafetensorsBF16:
    """Memory-mapped reader for BF16 safetensors shards."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.meta: Dict[str, Tuple[Path, int, str, Tuple[int, ...]]] = {}
        for f in sorted(self.folder.glob("*.safetensors")):
            if f.name.startswith("._"):
                continue
            with open(f, "rb") as fh:
                hlen = int.from_bytes(fh.read(8), "little")
                header = json.loads(fh.read(hlen))
            for key, val in header.items():
                if key == "__metadata__":
                    continue
                off0 = val["data_offsets"][0]
                self.meta[key] = (f, 8 + hlen + off0, val["dtype"], tuple(val["shape"]))
        if not self.meta:
            raise RuntimeError(f"No .safetensors tensors found in {self.folder}")
        dtypes = {m[2] for m in self.meta.values()}
        if dtypes != {"BF16"}:
            raise RuntimeError(f"Expected BF16-only safetensors, got {sorted(dtypes)}")

    def names(self) -> List[str]:
        return list(self.meta.keys())

    def shape(self, key: str) -> Tuple[int, ...]:
        return self.meta[key][3]

    def raw_u16(self, key: str) -> np.ndarray:
        path, offset, _dtype, shape = self.meta[key]
        return np.memmap(path, dtype="<u2", mode="r", offset=offset, shape=shape)

    def read_u16(self, key: str) -> np.ndarray:
        return np.array(self.raw_u16(key), dtype="<u2", copy=True)

    def read_f32(self, key: str) -> np.ndarray:
        return bf16_u16_to_f32(self.read_u16(key))

    def total_bytes(self) -> int:
        return sum(2 * int(np.prod(m[3])) for m in self.meta.values())

    def tensor_sha256(self, key: str) -> str:
        arr = np.ascontiguousarray(self.raw_u16(key))
        return hashlib.sha256(arr.tobytes()).hexdigest()

    def iter_2d(self, min_elements: int = 65536) -> Iterator[Tuple[str, Tuple[int, ...]]]:
        for key in self.names():
            sh = self.shape(key)
            if len(sh) == 2 and int(np.prod(sh)) >= min_elements:
                yield key, sh


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    """Exact bit-widening from BF16 uint16 bit pattern to IEEE FP32."""
    return (np.asarray(u, dtype="<u4") << np.uint32(16)).view("<f4")


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even conversion from FP32 to BF16 uint16."""
    v = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    return ((v + np.uint64(0x7FFF) + ((v >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype("<u2")


def sha256_u16(u: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u, dtype="<u2").tobytes()).hexdigest()
