"""Exclude overlapping evaluation footage, then cache per-object DAVIS training crops."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def thumbnail(image):
    small = cv2.resize(image, (20, 15), interpolation=cv2.INTER_AREA).astype(np.float32)
    signature = (small - small.mean(axis=(0, 1))).ravel()
    return signature / max(1.0, np.linalg.norm(signature))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("eval_dirs", type=Path, nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.destination.mkdir(exist_ok=True)
    cache = args.destination / "eval.npz"
    signatures, names = [], []
    for directory in args.eval_dirs:
        videos = sorted(directory.glob("*.avi"))
        if not videos:
            raise ValueError(f"No evaluation AVI files in {directory}")
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            n = 0
            try:
                while cap.grab():
                    if n % 6 == 0:
                        ok, frame = cap.retrieve()
                        if not ok:
                            raise ValueError(f"Cannot decode {video} at frame {n}")
                        for cut in (0, 0.08):
                            h, w = frame.shape[:2]
                            crop = frame[
                                int(cut * h) : h - int(cut * h),
                                int(cut * w) : w - int(cut * w),
                            ]
                            signatures.append(thumbnail(crop))
                            names.append(video.stem)
                    n += 1
                if not n or n < int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                    raise ValueError(f"Incomplete evaluation video {video}")
            finally:
                cap.release()
    signatures = np.array(signatures)
    names = np.array(names)
    np.savez(cache, signatures=signatures, names=names)
    accepted = []
    excluded = {}
    samples = []
    labels = []
    with zipfile.ZipFile(args.archive) as pack:
        files = pack.namelist()
        listfile = next(s for s in files if s.endswith("/ImageSets/2017/train.txt"))
        prefix = listfile.split("ImageSets")[0]
        seqs = pack.read(listfile).decode().split()
        for seq in seqs:
            images = sorted(
                n
                for n in files
                if n.startswith(prefix + "JPEGImages/480p/" + seq + "/")
                and n.endswith(".jpg")
            )

            def image(n):
                return cv2.imdecode(
                    np.frombuffer(pack.read(n), np.uint8), cv2.IMREAD_COLOR
                )

            queries = np.array([thumbnail(image(n)) for n in images[::5]])
            similarity = queries @ signatures.T
            indices = similarity.argmax(1)
            best = similarity.max(1)
            matches, counts = np.unique(names[indices[best > 0.84]], return_counts=True)
            overlap = [str(m) for m, c in zip(matches, counts) if c >= 2]
            if overlap or (best > 0.94).any() or seq in names:
                excluded[seq] = overlap or [str(names[indices[best.argmax()]])]
                continue
            accepted.append(seq)
            for n, name in enumerate(images):
                raw = image(name)
                mask_name = name.replace("JPEGImages/", "Annotations/")[:-4] + ".png"
                with Image.open(io.BytesIO(pack.read(mask_name))) as im:
                    mask = np.array(im)
                for k in np.unique(mask):
                    if k in (0, 255):
                        continue
                    yy, xx = np.nonzero(mask == k)
                    x, y = xx.min(), yy.min()
                    w, h = xx.max() - x + 1, yy.max() - y + 1
                    if (
                        min(w, h) < 12
                        or len(xx) < 0.13 * w * h
                        or max(w / h, h / w) > 6
                    ):
                        continue
                    sx = w / 36
                    sy = h / 36
                    transform = np.float32(
                        [
                            [sx, 0, x + w / 2 - 0.5 - 71.5 * sx],
                            [0, sy, y + h / 2 - 0.5 - 71.5 * sy],
                        ]
                    )
                    crop = cv2.warpAffine(
                        raw,
                        transform,
                        (144, 144),
                        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    alpha = cv2.warpAffine(
                        np.uint8(mask == k) * 255,
                        transform,
                        (144, 144),
                        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    )
                    samples.append(np.dstack((crop, alpha)))
                    labels.append((len(accepted) - 1, int(k), n))
    np.save(args.destination / "rgba.npy", np.array(samples))
    np.save(args.destination / "ids.npy", np.array(labels))
    audit = {
        "official_train": len(seqs),
        "included": accepted,
        "excluded": excluded,
        "crops": len(samples),
        "eval_sequences": len(set(names.tolist())),
    }
    (args.destination / "overlap.json").write_text(
        json.dumps(audit, indent=2), encoding="utf8"
    )
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
