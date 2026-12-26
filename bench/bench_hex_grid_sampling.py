"""Run with each checkout on PYTHONPATH. Compare output digests before timings."""

import hashlib
import json
import platform
import tracemalloc
from statistics import median
from time import perf_counter

import numpy as np

from lingshu.nn.hex_cnn import image_to_grid
from lingshu.nn.hex_hier import perceive_scene_hex
from lingshu.nn.hex_train import images_to_lattices


def measure(fn):
    elapsed = []
    for i in range(12):
        start = perf_counter()
        value = fn()
        if i >= 2:
            elapsed.append(1000 * (perf_counter() - start))
    data = value.tobytes() if isinstance(value, np.ndarray) else repr(value).encode()
    # One separate, untimed call. Includes output, excludes the source image.
    # This measures allocations visible to tracemalloc, not process RSS.
    tracemalloc.start()
    try:
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"median_ms": round(median(elapsed), 4), "peak_traced_bytes": peak,
            "sha256": hashlib.sha256(data).hexdigest()}


def main():
    rng = np.random.default_rng(144)
    results = {"python": platform.python_version(), "numpy": np.__version__}
    for h, w, cols, dtype in [
        (48, 48, 16, "uint8"), (48, 48, 16, "float32"), (48, 48, 32, "uint8"),
        (120, 160, 32, "float64"), (328, 200, 48, "uint8"),
        (720, 1280, 48, "uint8"), (720, 1280, 24, "float64"),
    ]:
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8).astype(dtype)
        results[f"grid_{h}x{w}_{cols}_{dtype}"] = measure(lambda: image_to_grid(image, cols)[0])
    batch = rng.integers(0, 256, (32, 48, 48, 3), dtype=np.uint8)
    results["batch_32x48x48_16"] = measure(lambda: images_to_lattices(batch, 16))
    image = np.full((96, 128, 3), 10, dtype=np.uint8)
    image[30:70, 33:89] = [200, 50, 55]
    results["perceive_96x128_24"] = measure(lambda: perceive_scene_hex(image, 24))
    image = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    results["grid_1080x1920_48_uint8"] = measure(lambda: image_to_grid(image, 48)[0])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
