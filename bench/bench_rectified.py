"""Offline sparse matches on the public Middlebury v3 training images.

Use MiddEval3-data-Q.zip and MiddEval3-GT0-Q.zip or the additional
2014 perfect pairs. See docs/rectified.md for the two scoring masks.
The official dense benchmark is a different task. This reports horizontal
disparity errors of returned points, omissions, and wrong-pair controls.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter

from lingshu.world.recon import _rectified, cross_view, features


_DEV = ("Adirondack", "Motorcycle", "MotorcycleE", "Playtable", "PlaytableP", "Teddy")
_HELD = ("ArtL", "Jadeplant", "Piano", "PianoL", "Pipes", "Playroom", "Recycle", "Shelves", "Vintage")
_EXTRA = ("Backpack", "Bicycle1", "Cable", "Classroom1", "Couch", "Flowers", "Mask",
          "Shopvac", "Sticks", "Storage", "Sword1", "Sword2", "Umbrella")
_STRESS = ("Backpack", "Couch", "Sticks", "Sword2")
_HASHES = {
    "data": "a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09",
    "GT0": "489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45",
}
_LIMIT = 192


def _archive(root, name):
    path = root / f"MiddEval3-{name}-Q.zip"
    with path.open("rb") as stream:
        raw = stream.read(32_000_001)
    if sha256(raw).hexdigest() != _HASHES[name]:
        raise ValueError(f"unexpected Middlebury archive digest: {path}")
    return ZipFile(BytesIO(raw))


def _read(archive, name, file):
    raw = archive.read(f"MiddEval3/trainingQ/{name}/{file}")
    if file.endswith(".png"):
        with Image.open(BytesIO(raw)) as image:
            return np.array(image)
    return _pfm(raw)


def _pfm(raw):
    # The sign encodes endianness. Values represent pixels at the given scale.
    kind, size, scale, data = raw.split(b"\n", 3)
    w, h = map(int, size.split())
    if kind != b"Pf" or float(scale) >= 0.:
        raise ValueError("expected little-endian grayscale PFM")
    return np.frombuffer(data, dtype="<f4").reshape(h, w)[::-1]


def _extra(root, split):
    # Only local, pinned data. Never construct input paths from CSV entries.
    with Path(__file__).with_name("rectified_scenes.csv").open(encoding="utf-8") as stream:
        manifest = {row["file"]: row["sha256"] for row in csv.DictReader(stream)}

    def read(name, file):
        key = f"{name}-perfect/{file}"
        with (root / key).open("rb") as stream:
            raw = stream.read(64_000_001)
        if sha256(raw).hexdigest() != manifest[key]:
            raise ValueError(f"unexpected Middlebury source digest: {key}")
        return raw

    def quarter(a):
        h, w = a.shape[:2]
        return a[2:h // 4 * 4:4, 2:w // 4 * 4:4].copy()

    def rgb(name, file):
        with Image.open(BytesIO(read(name, file))) as image:
            return quarter(np.asarray(image.filter(ImageFilter.GaussianBlur(1.1))))

    def truth(name):
        # These additional scenes have no benchmark non-occlusion mask.
        # Keep finite, in-view disparities, including possible occlusions.
        d = quarter(_pfm(read(name, "disp0.pfm"))) / 4.
        col = np.arange(d.shape[1])[None, :] - d
        d[(col < 0) | (col > d.shape[1] - 1)] = np.nan
        return d, None

    right = {"extra": "im1.png", "exposure": "im1E.png", "lighting": "im1L.png"}[split]
    names = _EXTRA if split == "extra" else _STRESS
    return {n: (rgb(n, "im0.png"), rgb(n, right)) for n in names}, truth


def score(pairs, disparity, mask):
    x, y, u, _ = np.asarray(pairs).reshape(-1, 4).T
    # All methods query integer pixel centers at this resolution.
    i, j = y.astype(int), x.astype(int)
    if not (np.array_equal(i, y) and np.array_equal(j, x)):
        raise ValueError("expected integer query coordinates")
    values = disparity[i, j]
    valid = np.isfinite(values)
    if mask is not None:
        valid &= mask[i, j] == 255
    errors = np.abs(x[valid] - u[valid] - values[valid])
    data = dict(total=len(x), scored=len(errors), unscored=int((~valid).sum()),
                within_1=int((errors <= 1).sum()), over_1=int((errors > 1).sum()),
                over_2=int((errors > 2).sum()), median_px=float(np.median(errors)) if len(errors) else None)
    if mask is not None:
        data["occluded"] = int((mask[i, j] == 128).sum())
    return data


def _horizontal(p, q):
    d = p[:, 0] - q[:, 0]
    keep = (d > 0) & (d < _LIMIT) & (np.abs(p[:, 1] - q[:, 1]) <= 1)
    return np.column_stack([p[keep], q[keep]])


def _baselines(a, b):
    direct = features.match_images(a, b, descriptor="hog", max_features=500)
    p, q = direct["pts1"], direct["pts2"]
    rows = dict(hog=np.column_stack([p, q]), row_hog=_horizontal(p, q))
    p, q = [_rectified._corners(features.to_gray(rgb)) for rgb in (a, b)]
    indices = features.match_descriptors(features.describe(a, p, kind="hog"),
                                         features.describe(b, q, kind="hog"))
    rows["texture_row_hog"] = _horizontal(p[indices["idx1"]], q[indices["idx2"]])
    return rows


def _site(name):
    return {"MotorcycleE": "Motorcycle", "PlaytableP": "Playtable", "PianoL": "Piano"}.get(name, name)


def _controls(images, name, all_others):
    a, b = images[name]
    yield "identical", a, a, name
    yield "swapped", b, a, name
    for shift in (-3, -1, 1, 3):
        j = (np.arange(len(b)) - shift).clip(0, len(b) - 1)
        yield f"vertical_{shift}", a, b[j], name
    for source, (_, other) in images.items():
        if _site(source) != _site(name):
            resized = Image.fromarray(other).resize((a.shape[1], len(a)), Image.Resampling.BICUBIC)
            yield "other", a, np.asarray(resized), source
            if not all_others:
                break


def _measure(images, truth, all_others):
    for name, (a, b) in images.items():
        rows = _baselines(a, b)
        start = perf_counter()
        result = cross_view.match_rectified(a, b, max_disparity=_LIMIT)
        elapsed = (perf_counter() - start) * 1000.
        rows["rectified"] = result["pairs"]
        controls = []
        for kind, x, y, source in _controls(images, name, all_others):
            bad = cross_view.match_rectified(x, y, max_disparity=_LIMIT)
            controls.append(dict(case=kind, other=source, status=bad["status"], reason=bad["reason"]))
        # Load labels only after this scene's predictions and controls.
        d, valid = truth(name)
        if d.shape != a.shape[:2]:
            raise ValueError("disparity map dimensions differ")
        yield dict(asset=name, site=_site(name), status=result["status"], reason=result["reason"],
                   metrics=result["metrics"], ms=elapsed, controls=controls,
                   scores={k: score(pairs, d, valid) for k, pairs in rows.items()})


def evaluate(root, split, all_others):
    if split not in ("dev", "held"):
        images, truth = _extra(root, split)
        yield from _measure(images, truth, all_others)
        return
    names = _DEV if split == "dev" else _HELD
    with _archive(root, "data") as archive:
        images = {n: tuple(_read(archive, n, k) for k in ("im0.png", "im1.png")) for n in names}
    with _archive(root, "GT0") as gt:
        def truth(name):
            return _read(gt, name, "disp0GT.pfm"), _read(gt, name, "mask0nocc.png")

        yield from _measure(images, truth, all_others)


def summarize(records):
    methods = {}
    for key in records[0]["scores"]:
        data = [row["scores"][key] for row in records]
        methods[key] = {k: sum(x[k] for x in data) for k in data[0] if k != "median_px"}
    cases = {}
    for row in records:
        for item in row["controls"]:
            totals = cases.setdefault(item["case"], dict(pairs=0, candidates=0))
            totals["pairs"] += 1
            totals["candidates"] += int(item["status"] == "candidate")
    return dict(pairs=len(records), sites=len({r["site"] for r in records}),
                candidates=sum(r["status"] == "candidate" for r in records),
                controls=cases, methods=methods,
                median_ms=float(np.median([row["ms"] for row in records])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "held", "extra", "exposure", "lighting"), default="dev")
    parser.add_argument("--all-others", action="store_true")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    rows = list(evaluate(args.root, args.split, args.all_others))
    report = dict(split=args.split, summary=summarize(rows))
    if args.details:
        report["details"] = rows
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
