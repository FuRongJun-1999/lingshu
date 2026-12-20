"""Offline local evidence check under clipping, including all same-group donors.

python -m bench.bench_highlights DIR --projection head.json --details
No download or fitting of the projection. Inputs are listed in cross_view_scenes.csv.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from bench.bench_hex_view import check_split
from bench.bench_photometric import _cases, _directions, _render, _turn
from bench.bench_spherical import _angular_error, scenes
from bridges.recon_ext import native_view as native


def _expose(rgb, gain, offset):
    return np.rint(np.clip(gain * rgb + offset, 0., 255.)).astype(np.uint8)


def _responses(rgb, noise):
    """Pointwise responses. A given pixel gets the same noise with every donor."""
    if noise is None:
        return dict(clean=rgb, clipped=_expose(rgb, 1.2, 4.), strong=_expose(rgb, 1.45, 8.))
    return dict(noisy=np.rint(np.clip(1.15 * rgb + 7. + noise, 0., 255.)).astype(np.uint8),
                channels=_expose(rgb, [1.22, 1.16, 1.10], 4.),
                curve=_expose((rgb / 255.) ** 1.10, 255. * 1.19, 0.),
                raw_grid=_expose(rgb, 1.2, 4.))


def _conditions(responses, other, cap, pixels):
    query = responses["clean"]
    yield "clean", query
    yield "exposure", _expose(query, .78, 15.)
    yield "dark", _expose(query, .52, 5.)
    yield "black_clip", _expose(query, .9, -35.)
    yield "clipped", responses["clipped"]
    yield "strong", responses["strong"]
    linear = (query / 255.) ** 2.2
    yield "nonlinear", np.rint(255. * (2 * linear / (1 + linear)) ** (1 / 2.2)).astype(np.uint8)
    yield "different", _expose(other, 1.2, 4.)
    for name, frame, _ in _cases(query, other, cap, pixels):
        if name in ("missing", "local_brightness"):
            yield name, _expose(frame, 1.2, 4.)


def _replacements(ref, query, donor, cap, pixels, estimates, responses, noise):
    geometry = native._cap_geometry(cap)
    for part, changed, _ in _cases(query, donor, cap, pixels):
        if part not in ("occluded", "center", "off_center"):
            continue
        for case, frame in _responses(changed, noise).items():
            # Only the excluded cap changes. Reuse the unchanged background
            # estimate, including for cases that yielded no alignment.
            different = np.any(frame != responses[case], axis=2)
            region = native._regional_check(ref, frame, estimates[case], *geometry)
            yield dict(case=case, part=part, changed_pixels=int(different.sum()),
                       status=region["status"], reason=region["reason"])


def evaluate(root, head, split, *, stress=False):
    groups = {}
    for row, image in scenes(root, split):
        groups.setdefault(row["group"], []).append((row["asset"], image))
    rays, pixels = _directions(512), _directions(256)
    seed = {"unseen": 4217, "confirm": 6217, "highlight": 71833}[split]
    rng = np.random.default_rng(294731 if stress else seed)
    noise_rng = np.random.default_rng(132152)
    normal, controls = [], []
    for label, group in groups.items():
        for index, (asset, rgb) in enumerate(group):
            ref = cv2.resize(rgb, (512, 256), interpolation=cv2.INTER_AREA)
            for k, cap in enumerate(((-179, 5, 23), (35, 68, 23))):
                rotation = _turn(rng)
                query = _render(rgb, rays, rotation)
                noise = noise_rng.normal(0., 2., query.shape) if stress else None
                responses = _responses(query, noise)
                if stress:
                    cases = responses.items()
                else:
                    other = _render(group[(index + 1) % len(group)][1], rays, rotation)
                    cases = _conditions(responses, other, cap, pixels)
                estimates = {}
                for case, frame in cases:
                    projection = None if case == "raw_grid" else head
                    _, _, estimate, local = native.compare(ref, frame, head=projection, cap=cap, refine=True)
                    estimates[case] = estimate
                    error = None if case == "different" else _angular_error(estimate, rotation)
                    normal.append(dict(group=label, asset=asset, turn=k, case=case, estimate=estimate,
                                       region=local, error_deg=error))
                for name, image in group:
                    if name != asset:
                        donor = _render(image, rays, rotation)
                        checks = _replacements(ref, query, donor, cap, pixels, estimates, responses, noise)
                        for check in checks:
                            controls.append(dict(group=label, asset=asset, donor=name, turn=k, **check))
    return normal, controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--split", choices=("unseen", "confirm", "highlight"), default="highlight")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--stress", action="store_true",
                        help="new turns with noise, channel gains, a curve or no projection")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    head, sources = native.load(args.projection)
    check_split(sources, args.split)
    rows, controls = evaluate(args.root, head, args.split, stress=args.stress)
    normal, swaps = {}, {}
    for case in sorted({r["case"] for r in rows}):
        group = [r for r in rows if r["case"] == case]
        normal[case] = dict(pairs=len(group), regions=Counter(r["region"]["status"] for r in group),
                            turns=Counter(r["estimate"]["status"] for r in group),
                            max_deg=max((r["error_deg"] for r in group if r["error_deg"] is not None),
                                        default=None))
    for case in sorted({r["case"] for r in controls}):
        group = [r for r in controls if r["case"] == case]
        swaps[case] = dict(pairs=len(group), identical=sum(r["changed_pixels"] == 0 for r in group),
                           regions=Counter(r["status"] for r in group))
    report = dict(split=args.split, normal=normal, swaps=swaps)
    if args.stress:
        report["stress"] = True
    if args.details:
        report.update(details=rows, controls=controls)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
