"""Offline ranking comparison on identical accepted rectified matches.

Run python -m bench.bench_rectified_order DIR --split eth --details
See docs/rectified.md for splits, masks, limits and archive provenance.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter

from bench.bench_rectified import _pfm
from lingshu.world.recon import cross_view, features


_NAMES = {
    "eth": ("delivery_area_1l delivery_area_1s delivery_area_2l delivery_area_2s delivery_area_3l "
            "delivery_area_3s electro_1l electro_1s electro_2l electro_2s electro_3l electro_3s "
            "facade_1s forest_1s forest_2s playground_1l playground_1s playground_2l playground_2s "
            "playground_3l playground_3s terrace_1s terrace_2s terrains_1l terrains_1s terrains_2l "
            "terrains_2s").split(),
    "mobile": ("artroom1 artroom2 bandsaw1 bandsaw2 chess1 chess2 chess3 curule1 curule2 curule3 "
               "ladder1 ladder2 octogons1 octogons2 pendulum1 pendulum2 podium1 skates1 skates2 "
               "skiboots1 skiboots2 skiboots3 traproom1 traproom2").split(),
    "lamps": ("Aloe Baby1 Baby2 Baby3 Bowling1 Bowling2 Cloth1 Cloth2 Cloth3 Cloth4 Flowerpots "
              "Lampshade1 Lampshade2 Midd1 Midd2 Monopoly Plastic Rocks1 Rocks2 Wood1 Wood2").split(),
}
_CONDITIONS = dict(same=(1, 2), exp1=(1, 1), exp0=(1, 0), lamp2=(2, 2), lamp3=(3, 2))


def _site(name, split):
    return name.rsplit("_", 1)[0] if split == "eth" else name.rstrip("0123456789")


def _sources(root, split):
    with Path(__file__).with_name("rectified_order_files.csv").open(encoding="utf-8") as stream:
        pinned = {r["file"]: r["sha256"] for r in csv.DictReader(stream) if r["split"] == split}

    def read(file):
        # Paths are built from fixed names, never from the manifest or archive.
        with (root / file).open("rb") as stream:
            data = stream.read(16_000_001)
        if sha256(data).hexdigest() != pinned[file]:
            raise ValueError(f"unexpected benchmark file digest: {file}")
        return data

    def png(data):
        with Image.open(BytesIO(data)) as image:
            if split == "mobile":
                return np.array(image.filter(ImageFilter.GaussianBlur(.65)))[1::2, 1::2].copy()
            return np.array(image)

    def lamps(name):
        return ZipFile(BytesIO(read(name + "-2views-3illum-3exp.zip")))

    def images(name):
        if split == "lamps":
            with lamps(name) as z:
                a = png(z.read(f"{name}/Illum1/Exp2/view1.png"))
                return a, {tag: png(z.read(f"{name}/Illum{i}/Exp{e}/view5.png"))
                           for tag, (i, e) in _CONDITIONS.items()}
        return png(read(name + "/im0.png")), {"same": png(read(name + "/im1.png"))}

    def labels(name):
        if split == "eth":
            d = _pfm(read(name + "/disp0GT.pfm"))
            return np.where(png(read(name + "/mask0nocc.png")) == 255, d, np.nan)
        if split == "mobile":
            d = _pfm(read(name + "/disp0.pfm"))[1::2, 1::2] / 2.
        else:
            with lamps(name) as z:
                d = png(z.read(name + "/disp1.png")).astype(float) / 2.
                d[d == 0] = np.nan
        x = np.arange(d.shape[1]) - d
        return np.where((x >= 0) & (x <= d.shape[1] - 1), d, np.nan)

    return images, labels


def _compare(a, b, limit):
    original = cross_view.match_rectified(a, b, max_disparity=limit)
    result = cross_view.match_rectified(a, b, max_disparity=limit, ranked=True)
    raw, ordered = original.pop("pairs"), result.pop("pairs")
    if original != result or sorted(raw) != sorted(ordered):
        raise AssertionError("ranking changed the matching result")
    if not raw:
        return result, {}
    p = np.asarray(raw)
    # All three datasets fit within the working resolution.
    x, y, u, _ = p.T
    dy, dx = np.mgrid[-4:5, -4:5]
    row = y.astype(int)[:, None, None] + dy
    col = u.astype(int)[:, None, None] + dx
    alpha = (u % 1.)[:, None, None]
    left = features.to_gray(a)[row, x.astype(int)[:, None, None] + dx]
    gray = features.to_gray(b)
    right = (1. - alpha) * gray[row, col] + alpha * gray[row, col + 1]

    def norm(values):
        sd = np.maximum(1e-5, values.std(axis=(1, 2), keepdims=True))
        return (values - values.mean(axis=(1, 2), keepdims=True)) / sd

    correlation = (norm(left) * norm(right)).mean(axis=(1, 2))
    gap = np.abs(left - right)[:, 2:7, 2:7].mean(axis=(1, 2))
    return result, dict(original=p, correlation=p[np.argsort(-correlation, kind="stable")],
                        absolute=p[np.argsort(gap, kind="stable")], ranked=np.asarray(ordered))


def _score(points, disparity):
    x, y, u, _ = points.T
    i, j = y.astype(int), x.astype(int)
    if not (np.array_equal(x, j) and np.array_equal(y, i)):
        raise ValueError("expected integer left query locations")
    errors = np.abs(x - u - disparity[i, j])
    report = {}
    for percent in (50, 75, 90, 100):
        # Apply the query budget BEFORE learning which labels are missing.
        n = (len(points) * percent + 99) // 100
        e = errors[:n][np.isfinite(errors[:n])]
        report[str(percent)] = dict(total=n, scored=len(e), unscored=n-len(e),
                                    over_half=int((e > .5).sum()), over_1=int((e > 1).sum()),
                                    over_2=int((e > 2).sum()))
    valid = errors[np.isfinite(errors)]
    report["curve"] = None
    if len(valid):
        fractions = np.cumsum(valid > 1) / np.arange(1, len(valid) + 1)
        report["curve"] = float(fractions.mean())
    return report


def _controls(images, split, limit):
    """Compare unmodified frames, swapped views, vertical offsets and unrelated sites."""
    for name, (a, b) in images.items():
        def cases():
            yield "identical", name, a, a
            yield "swapped", name, b, a
            for offset in (-3, -1, 1, 3):
                rows = np.clip(np.arange(len(b)) - offset, 0, len(b) - 1)
                yield f"vertical_{offset}", name, a, b[rows]
            for other, (_, image) in images.items():
                if _site(name, split) != _site(other, split):
                    q = Image.fromarray(image).resize((a.shape[1], len(a)), Image.Resampling.BICUBIC)
                    yield "other", other, a, np.asarray(q)

        for kind, other, left, right in cases():
            row = cross_view.match_rectified(left, right, max_disparity=limit, ranked=True)
            yield dict(asset=name, other=other, case=kind, status=row["status"], reason=row["reason"])


def summarize(rows):
    good = [r for r in rows if r["scores"]]
    summary = dict(pairs=len(rows), candidates=len(good), methods={},
                   reasons=Counter(r["reason"] for r in rows if r["reason"]))
    for method in good[0]["scores"] if good else ():
        scores = [r["scores"][method] for r in good]
        site = defaultdict(list)
        for r, s in zip(good, scores):
            if s["curve"] is not None:
                site[r["site"]].append(s["curve"])
        result = dict(sites=len(site), mean_curve=None)
        if site:
            result["mean_curve"] = float(np.mean([np.mean(group) for group in site.values()]))
        for pct in ("50", "75", "90", "100"):
            result[pct] = {k: sum(s[pct][k] for s in scores) for k in scores[0][pct]}
        summary["methods"][method] = result
    return summary


def run(root, split, controls=False, details=False):
    load, labels = _sources(root, split)
    limit = 256 if split == "mobile" else 192
    rows, frames = [], {}
    for name in _NAMES[split]:
        a, targets = load(name)
        if controls:
            frames[name] = a, targets["same"]
        proposals = {case: _compare(a, b, limit) for case, b in targets.items()}
        truth = labels(name)
        for case, (row, pairs) in proposals.items():
            scores = {k: _score(p, truth) for k, p in pairs.items()}
            rows.append(dict(asset=name, site=_site(name, split), case=case, status=row["status"],
                             reason=row["reason"], scores=scores))
    result = dict(split=split, summary=summarize(rows))
    if split == "lamps":
        result["conditions"] = {k: summarize([r for r in rows if r["case"] == k]) for k in _CONDITIONS}
    if controls:
        negatives = list(_controls(frames, split, limit))
        result["controls"] = dict(count=len(negatives),
                                  candidates=[r for r in negatives if r["status"] == "candidate"])
    if details:
        result["details"] = rows
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=tuple(_NAMES), default="eth")
    parser.add_argument("--controls", action="store_true", help="additional controls on default frames")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.split, args.controls, args.details), allow_nan=False))
