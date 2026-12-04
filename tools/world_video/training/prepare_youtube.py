"""Screen training footage against evaluation videos and cache masked trajectory pairs."""

import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.world_video.training.prepare_video_pairs import thumbnail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("eval_index", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--sequences", type=int, default=1700)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rng = np.random.default_rng(629)
    args.destination.mkdir(exist_ok=True)
    with np.load(args.eval_index) as index:
        original = index["signatures"]
        names = index["names"]
        reflected = original.reshape(-1, 15, 20, 3)[:, :, ::-1].reshape(-1, 900)
    vectors = np.vstack((original, reflected))
    names = np.tile(names, 2)
    accepted = []
    excluded = {}
    rows = []
    total = 0
    groups = defaultdict(list)
    with (
        zipfile.ZipFile(args.archive) as pack,
        (args.destination / "rgba.raw").open("wb") as raw,
    ):
        for name in pack.namelist():
            path = name.split("/")
            if len(path) == 3 and path[0] == "Annotations" and path[2].endswith(".png"):
                groups[path[1]].append(path[2][:-4])
        for n, seq in enumerate(rng.permutation(sorted(groups))[: args.sequences]):
            times = sorted(groups[seq])
            probes = np.unique(
                np.linspace(0, len(times) - 1, min(9, len(times))).astype(int)
            )
            thumbnails = []
            frames = {}

            def read(t, sequence=seq):
                data = pack.read(f"JPEGImages/{sequence}/{t}.jpg")
                return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

            for j in probes:
                frame = read(times[j])
                frames[times[j]] = frame
                thumbnails.append(thumbnail(frame))
            similarity = np.array(thumbnails) @ vectors.T
            indices = similarity.argmax(1)
            best = similarity.max(1)
            matches, counts = np.unique(names[indices[best > 0.82]], return_counts=True)
            overlap = [str(m) for m, c in zip(matches, counts) if c >= 2]
            if overlap or best.max() > 0.925 or seq in names:
                excluded[str(seq)] = overlap or [str(names[indices[best.argmax()]])]
                continue
            accepted.append(str(seq))
            chosen = np.unique(
                np.linspace(0, len(times) - 1, min(13, len(times))).round().astype(int)
            )
            for j in chosen:
                t = times[j]
                frame = frames.get(t)
                if frame is None:
                    frame = read(t)
                with Image.open(
                    io.BytesIO(pack.read(f"Annotations/{seq}/{t}.png"))
                ) as im:
                    mask = np.asarray(im)
                for k in np.unique(mask):
                    if k in (0, 255):
                        continue
                    binary = np.uint8(mask == k)
                    x, y, w, h = cv2.boundingRect(binary)
                    if (
                        min(w, h) < 12
                        or max(w / h, h / w) > 7
                        or cv2.countNonZero(binary) < 0.12 * w * h
                    ):
                        continue
                    sx, sy = w / 36, h / 36
                    matrix = np.float32(
                        [
                            [sx, 0, x + w / 2 - 0.5 - 71.5 * sx],
                            [0, sy, y + h / 2 - 0.5 - 71.5 * sy],
                        ]
                    )
                    patch = cv2.warpAffine(
                        frame,
                        matrix,
                        (144, 144),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    alpha = cv2.warpAffine(
                        binary * 255,
                        matrix,
                        (144, 144),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    )
                    raw.write(np.dstack((patch, alpha)).tobytes())
                    rows.append((len(accepted) - 1, int(k), int(t), w, h))
                    total += 1
            if (n + 1) % 125 == 0:
                print("sequences screened", n + 1, "crops", total, flush=True)
    np.save(args.destination / "ids.npy", np.asarray(rows, dtype=np.int32))
    audit = {
        "archive_sequences": len(groups),
        "sampled": min(args.sequences, len(groups)),
        "accepted": accepted,
        "excluded": excluded,
        "crops": total,
        "seed": 629,
    }
    (args.destination / "overlap.json").write_text(
        json.dumps(audit, indent=2), encoding="utf8"
    )
    print(
        "accepted", len(accepted), "excluded", len(excluded), "crops", total, flush=True
    )


if __name__ == "__main__":
    main()
