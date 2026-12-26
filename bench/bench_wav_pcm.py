"""Time the same in-memory WAVs against either checkout.

Run python bench/bench_wav_pcm.py [--root /path/to/other/checkout].
Use the same Python version for both runs and compare result digests first.
"""

import argparse
import hashlib
import io
import json
import random
import statistics
import sys
import timeit
import tracemalloc
import wave
from pathlib import Path


def fixture(width):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(2)
        wav.setframerate(48_000)
        wav.setsampwidth(width)
        wav.writeframes(random.Random(6301).randbytes((3 * 48_000 + 17) * 2 * width))
    return data.getvalue()


def measure(analyze, width, peak=False):
    payload = fixture(width)
    result = json.dumps(analyze(payload), sort_keys=True).encode()
    seconds = timeit.repeat(lambda: analyze(payload), number=1, repeat=5)
    stats = {
        "bits": width * 8,
        "median_ms": round(1000 * statistics.median(seconds), 2),
        "result_sha256": hashlib.sha256(result).hexdigest(),
    }
    if peak:
        tracemalloc.start()
        try:
            analyze(payload, window_ms=1000)
            stats["peak_bytes_1000ms"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--peak", action="store_true", help="also trace Python allocations for 1 s windows")
    args = parser.parse_args()
    if not (args.root / "lingshu" / "vision" / "audio.py").is_file():
        parser.error("--root must name a Lingshu checkout")
    sys.path.insert(0, str(args.root.resolve()))
    from lingshu.vision.audio import analyze_wav

    for width in (1, 2, 3, 4):
        print(json.dumps(measure(analyze_wav, width, args.peak)))
