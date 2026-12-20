"""Offline, paired PanoraMIS comparison. Reads verified local archives in place.

python -m bench.bench_mount_mask DIR --projection head.json --details
See docs/photometric_turn.md for calibration, splits and limitations.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from bridges.recon_ext import native_view as native


_ARCHIVES = {
    3: (663512681, "a9818d527dda38af2c182b26174aedd55ecf63288eac05998521500d13d10ef7"),
    4: (93654573, "05f096d4248d485d0750d061258424dceb7bdc2cc2085c3b67875494ac234d2c"),
}
# The first trial below informed the choice of validation scale. Keep its
# indices separate from the final test, including for translation controls.
_PILOT = (
    (91, 92), (111, 112), (34, 35), (41, 42),
    (78, 82), (3, 7), (28, 32), (4, 8),
    (46, 54), (30, 38), (80, 88), (66, 74),
    (107, 119), (69, 81), (14, 26), (21, 33),
    (53, 71), (124, 142), (121, 139), (116, 134),
    (62, 98), (23, 59), (20, 56), (101, 137),
    (51, 123), (58, 130), (50, 122), (68, 140),
)
# Local indices at each of five positions. Four pairs per step, 2.5 deg/step.
_PAIRS = (
    (114, 115), (63, 64), (15, 16), (9, 10),
    (105, 109), (100, 104), (2, 6), (127, 131),
    (87, 95), (118, 126), (85, 93), (19, 27),
    (5, 17), (67, 79), (40, 52), (129, 141),
    (11, 29), (39, 57), (110, 128), (55, 73),
    (102, 138), (99, 135), (89, 125), (70, 106),
    (22, 94), (31, 103), (18, 90), (45, 117),
)


def _groups(sequence):
    if sequence == 4:
        yield "diag4", [(i, i + 39) for i in range(16, 55)]
        yield "back4", [(i + 39, i) for i in range(16, 55)]
        return
    centers = range(0, 720, 144)
    same = [(i + k, j + k) for k in centers for i, j in _PAIRS]
    yield "same", same
    yield "translated", [(i, q + k) for k in centers[1:] for i, j in _PAIRS for q in (j, i)]
    yield "reverse", [(j, i) for i, j in same]
    yield "extra", [(i + k, q + n) for k in centers[1:] for n in centers if n != k
                    for i, j in _PAIRS for q in (j, i)]
    yield "pilot", [(i + k, j + k) for k in centers for i, j in _PILOT]
    yield "pilot_shift", [(i, q + k) for k in centers[1:] for i, j in _PILOT for q in (j, i)]
    yield "diag3", [(k + n, k + n + d) for k in range(0, 720, 144)
                    for n in range(0, 72, 12) for d in (1, 12, 36, 72)]


def _grid(calibration):
    # The two unified camera models are expressed in camera 1 coordinates.
    fields = [line.split(":")[-1].strip() for line in calibration.decode("ascii").splitlines()]
    values = [list(map(float, f.split())) for f in fields if f]
    cameras = np.array([values[:3], values[4:7]])
    xi = np.array([values[3][0], values[7][0]])
    rotation = np.array(values[8:11])
    j, i = np.meshgrid(np.arange(512) + .5, np.arange(256) + .5)
    lon, lat = (j / 512 - .5) * 2 * np.pi, (.5 - i / 256) * np.pi
    first = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    second = first @ rotation.T
    # Prefer the lens with the smaller incidence angle. No seam blending.
    lens = (first[..., 2] < second[..., 2]).astype(int)
    ray = np.where(lens[..., None] == 0, first, second)
    k = cameras[lens]
    uv = ray[..., :2] / (ray[..., 2] + xi[lens])[..., None]
    pos = uv * np.stack((k[..., 0, 0], k[..., 1, 1]), axis=-1) + k[..., :2, 2]
    return pos.astype(np.float32)


def _infer(archive, seq, head):
    root = f"Sequence{seq}/"
    files = sorted(k for k in archive.namelist() if k.startswith(root + "images/") and k.endswith(".png"))
    grid = _grid(archive.read(root + "calibration/camera_calibration.txt"))

    @lru_cache(maxsize=64)
    def image(idx):
        buf = np.frombuffer(archive.read(files[idx]), np.uint8)
        raw = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if raw is None or raw.shape != (720, 1280, 3):
            raise ValueError("invalid twin-fisheye image")
        return cv2.remap(raw, grid, None, cv2.INTER_LINEAR)[..., ::-1].copy()

    rows = []
    for group, pairs in _groups(seq):
        for a, b in pairs:
            for method in ("base", "refined", "masked"):
                mask = (180, 0, 30) if method == "masked" else None
                estimate = native.compare(image(a), image(b), head=head, refine=method != "base",
                                          mount_mask=mask)[2]
                rows.append(dict(group=group, first=a, second=b, method=method, estimate=estimate))
    return rows


def _angle(rotation):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1., 1.))))


def _score(rows, poses):
    def orientation(angles):
        x, y, z = [cv2.Rodrigues(axis * angle)[0] for axis, angle in zip(np.eye(3), angles)]
        return x @ y @ z

    rotations = [orientation(row[3:]) for row in poses]
    for row in rows:
        a, b = row["first"], row["second"]
        relative = rotations[a].T @ rotations[b]
        row["nominal_deg"] = _angle(relative)
        row["mm"] = round(1000 * float(np.linalg.norm(poses[a, :3] - poses[b, :3])), 6)
        est = row["estimate"]["rotation"]
        row["error_deg"] = None if est is None else _angle(relative.T @ est)


def evaluate(root, seq, head):
    path = root / f"Sequence{seq}.zip"
    size, digest = _ARCHIVES[seq]
    with path.open("rb") as stream:
        if stream.seek(0, 2) != size:
            raise ValueError(f"wrong size for {path.name}")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {path.name}")
        stream.seek(0)
        with ZipFile(stream) as archive:
            rows = _infer(archive, seq, head)
            # Only the evaluation stage has access to recorded poses.
            _score(rows, np.loadtxt(io.BytesIO(archive.read(f"Sequence{seq}/poses.txt"))))
    return rows


def summarize(rows):
    results = {}
    for row in rows:
        group = row["group"]
        if row["mm"]:
            prefix = "shift" if group == "translated" else group
            group = f"{prefix}_{row['mm']:g}mm"
        results.setdefault(group, {}).setdefault(row["method"], []).append(row)
    for group, methods in results.items():
        for name, data in methods.items():
            errors = [r["error_deg"] for r in data if r["error_deg"] is not None]
            stats = dict(pairs=len(data), candidates=len(errors),
                         deferred=Counter(r["estimate"]["reason"] for r in data if r["error_deg"] is None))
            # Every shifted pair violates the same-center assumption.
            if not data[0]["mm"]:
                stats.update(within_5=sum(e <= 5. for e in errors),
                             median_deg=float(np.median(errors)) if errors else None,
                             max_deg=max(errors, default=None))
            methods[name] = stats
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    head, _ = native.load(args.projection)
    rows = evaluate(args.root, 3, head) + evaluate(args.root, 4, head)
    report = dict(summary=summarize(rows))
    if args.details:
        report["details"] = rows
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
