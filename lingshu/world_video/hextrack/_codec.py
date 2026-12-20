"""Decode HexTrack V6.2 packed FP32 graphs. No ONNX Python package or disk cache."""

import hashlib
import json
import lzma
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAGIC = b"HTU2"
SCALE = 4096
LANES = 1536
L = 1 << 16


def read_blob(filename, expected):
    b = (HERE / "assets" / filename).read_bytes()
    if len(b) != expected["size"] or hashlib.sha256(b).hexdigest() != expected["sha"]:
        raise ValueError("Packed asset checksum mismatch: " + filename)
    return b


def manifest():
    raw = (HERE / "assets/runtime.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "4662715c6405a544a332829c7d66b2e74281f2a4ff60fff78c0b72a385df3c06"
    ):
        raise ValueError("Unexpected HexTrack graph manifest")
    return json.loads(raw)


def controller():
    meta = manifest()
    p = lzma.decompress(read_blob("policy.xz", meta["controller_blob"]))
    (length,) = struct.unpack_from("<I", p)
    tree = json.loads(p[4 : 4 + length])
    raw = memoryview(p)[4 + length :]

    def restore(obj):
        if isinstance(obj, list):
            return [restore(x) for x in obj]
        if isinstance(obj, dict):
            if "_array" in obj:
                offset, dt, shape = obj["_array"]
                values = np.frombuffer(
                    raw, dt, count=int(np.prod(shape)), offset=offset
                )
                return values.astype(np.float32).reshape(shape)
            return {k: restore(v) for k, v in obj.items()}
        return obj

    return restore(tree)


def _unpack_ans(buffer, n, histogram):
    """Parallel rANS inverse. All calculations here are unsigned integer operations."""
    hist = np.asarray(histogram, dtype=np.uint32)
    if int(hist.sum()) != SCALE or len(hist) != 256 or n <= 0:
        raise ValueError("Invalid symbol histogram")
    words = np.frombuffer(buffer, "<u2")
    x = np.frombuffer(buffer, "<u4", count=LANES).copy()
    symbols = np.repeat(np.arange(256, dtype=np.uint8), hist)
    size = hist[symbols]
    bias = (
        np.arange(SCALE, dtype=np.uint32)
        - (np.cumsum(hist, dtype=np.uint32) - hist)[symbols]
    )
    pos = 2 * LANES
    result = np.empty(((n + LANES - 1) // LANES, LANES), np.uint8)
    for out in result:
        i = x & (SCALE - 1)
        out[:] = symbols[i]
        x = (x >> 12) * size[i] + bias[i]
        fill = x < L
        count = int(np.count_nonzero(fill))
        if count:
            x[fill] = (x[fill] << 16) | words[pos : pos + count]
            pos += count
    if pos != words.size or not (x == L).all():
        raise ValueError("Corrupt entropy stream")
    return result.reshape(-1)[:n].view(np.int8)


class Decoder:
    """Keep the quantized tensors in memory only while ORT creates its ten sessions."""

    def __init__(self, blob):
        if blob[:4] != MAGIC:
            raise ValueError("Bad compact graph package")
        hdr, sz = struct.unpack_from("<II", blob, 4)
        self.index = json.loads(lzma.decompress(blob[12 : 12 + hdr]))
        p = 12 + hdr
        self.raw = memoryview(lzma.decompress(blob[p : p + sz]))
        self.streams = {}
        p += sz
        for key, n, freq, length in self.index["streams"]:
            self.streams[key] = _unpack_ans(memoryview(blob)[p : p + length], n, freq)
            p += length
        if p != len(blob):
            raise ValueError("Unexpected packed graph data")

    def block(self, i):
        item = self.index["blocks"][i]
        kind = item[0]
        if kind == "raw":
            _, pos, length = item
            return self.raw[pos : pos + length]
        if kind == "half":
            _, pos, n = item
            return (
                np.frombuffer(self.raw, "<f2", count=n, offset=pos)
                .astype("<f4")
                .tobytes()
            )
        _, key, start, n, channels, offset = item
        q = self.streams[key][start : start + n].reshape(channels, -1).astype("<f4")
        p = (
            np.frombuffer(self.raw, "<f2", count=2 * channels, offset=offset)
            .astype("<f4")
            .reshape(2, channels, 1)
        )
        # Persisted scales and offsets are binary16. Round only after expanding to FP32.
        return (q * p[0] + p[1]).tobytes()

    def graph(self, name):
        return b"".join(self.block(i) for i in self.index["graphs"][name])
