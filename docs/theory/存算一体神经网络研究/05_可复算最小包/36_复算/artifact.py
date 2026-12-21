"""Deterministic result checks for chapters 36 onward. Verification never updates fixtures."""
import json
from pathlib import Path
from hashlib import sha256


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def digest(obj):
    return sha256(encode(obj).encode("utf8")).hexdigest()


def record(base, name, data, write=False):
    p = Path(base) / (name + ".json")
    raw = encode(data)
    if write:
        # Explicit authoring operation, never selected by verify.py or the suite.
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True,
                                allow_nan=False) + "\n", encoding="utf8")
    else:
        actual = encode(json.loads(p.read_text(encoding="utf8")))
        if actual != raw:
            raise AssertionError(f"{name} mismatch {digest(json.loads(actual))} != {digest(data)}")
        print(f"OK {name}  {sha256(raw.encode('utf8')).hexdigest()[:16]}", flush=True)
    return data
