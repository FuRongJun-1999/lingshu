"""Prepare licensed-at-source evaluation footage. It is never copied into the release."""

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np

BASE = "https://data.votchallenge.net/vot2016/main/description.json"
INDEX_SHA256 = "f98c70453f93a93e1defd59458348771ac5dd1039d355e2ab8d444116eecb96b"


def fetch(url, path, checksum, *, algorithm="sha1"):
    if path.exists():
        binary = path.read_bytes()
        if hashlib.new(algorithm, binary).hexdigest() != checksum:
            raise ValueError(f"Cached checksum mismatch: {path.name}")
        return binary
    with urllib.request.urlopen(url, timeout=90) as res:
        binary = res.read()
    if hashlib.new(algorithm, binary).hexdigest() != checksum:
        raise ValueError(f"Download checksum mismatch: {path.name}")
    path.write_bytes(binary)
    return binary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    index = fetch(BASE, args.folder / "vot2016.json", INDEX_SHA256, algorithm="sha256")
    rows = {
        r["name"]: r for r in json.loads(index)["sequences"]
    }
    for name in args.names:
        seq = rows[name]
        video = args.folder / (name + "-vot.mkv")
        labels = args.folder / (name + "-vot.txt")
        for component, item in (
            ("rgb", seq["channels"]["color"]),
            ("gt", seq["annotations"]),
        ):
            dest = args.folder / (name + "-" + component + ".zip")
            fetch(urljoin(BASE, item["url"]), dest, item["checksum"])
        with zipfile.ZipFile(args.folder / (name + "-gt.zip")) as gt:
            key = next(k for k in gt.namelist() if k.endswith("groundtruth.txt"))
            polygons = np.loadtxt(io.BytesIO(gt.read(key)), delimiter=",")
            if polygons.shape[1] == 8:
                pts = polygons.reshape(-1, 4, 2)
                low = pts.min(axis=1)
                polygons = np.c_[low, pts.max(axis=1) - low]
            np.savetxt(labels, polygons, delimiter=",", fmt="%.5f")
        with zipfile.ZipFile(args.folder / (name + "-rgb.zip")) as images:
            names = sorted(
                n for n in images.namelist() if n.lower().endswith((".jpg", ".png"))
            )
            assert len(names) == len(polygons) == seq["length"]
            if not video.exists():
                first = cv2.imdecode(
                    np.frombuffer(images.read(names[0]), np.uint8), cv2.IMREAD_COLOR
                )
                h, w = first.shape[:2]
                writer = cv2.VideoWriter(
                    str(video), cv2.VideoWriter_fourcc(*"FFV1"), seq["fps"], (w, h)
                )
                if not writer.isOpened():
                    raise RuntimeError("Cannot create lossless evaluation video")
                try:
                    for n in names:
                        writer.write(
                            cv2.imdecode(
                                np.frombuffer(images.read(n), np.uint8),
                                cv2.IMREAD_COLOR,
                            )
                        )
                finally:
                    writer.release()
        print(name, len(polygons), flush=True)


if __name__ == "__main__":
    main()
