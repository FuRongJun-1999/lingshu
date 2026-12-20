"""Paired, offline spherical registration and local appearance checks.

python -m bench.bench_photometric DIR --projection head.json --split dev
No download or training. Use only the train split to produce head.json.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from bench.bench_hex_view import check_split
from bench.bench_spherical import POSES, _angular_error, scenes, views
from bridges.recon_ext import native_view as native


def _directions(h):
    i, j = np.indices((h, 2 * h))
    theta = np.pi * (i + .5) / h
    phi = np.pi * (j + .5 - h) / h
    return np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                     np.cos(theta)), axis=-1)


def _render(rgb, rays, rotation):
    # Independent renderer for the two additional splits. Keep the original
    # renderer for direct comparisons with the earlier test and dev results.
    x, y, z = (rays @ rotation.T).transpose(2, 0, 1)
    u = (np.arctan2(y, x) / np.pi + 1.) * 512 - .5
    v = np.arctan2(np.hypot(x, y), z) * (512 / np.pi) - .5
    grid = np.dstack((u, np.clip(v, 0, 511))).astype(np.float32)
    warped = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return cv2.resize(warped, (512, 256), interpolation=cv2.INTER_AREA)


def _turn(rng):
    q = rng.normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([[1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]])


def _cases(query, other, cap, rays):
    def exposure(rgb, gain=.78, bias=15.):
        return np.rint(np.clip(gain * rgb + bias, 0., 255.)).astype(np.uint8)

    lon, lat, radius = np.deg2rad(cap)
    center = np.array([np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    side = center * np.cos(.43 * radius) + east * np.sin(.43 * radius)
    dots = rays @ center
    zone = dots >= np.cos(radius)

    def replace(mask, source):
        return np.where(mask[..., None], source, query)

    yield "whole", query, None
    yield "different_scene", other, None
    yield "clean", query, cap
    yield "exposure", exposure(query), cap
    yield "dark", exposure(query, .52, 5.), cap
    yield "clipped", exposure(query, 1.20, 4.), cap
    yield "occluded", replace(zone, other), cap
    yield "occluded_exposure", exposure(replace(zone, other)), cap
    yield "center", replace(dots >= np.cos(.58 * radius), other), cap
    yield "off_center", replace(rays @ side >= np.cos(.54 * radius), other), cap
    yield "missing", replace(zone, 0), cap
    yield "local_brightness", replace(zone, exposure(query, 1., 30.)), cap


def _evaluate(ref, cur, cap, head, refined):
    start = perf_counter()
    _, _, estimate, region = native.compare(ref, cur, head=head, cap=cap, refine=refined)
    return estimate, region, (perf_counter() - start) * 1000


def _stress(group, name, ref, query, cap, rays, pixels, pose, k, estimate, extra):
    # Only pixels inside the withheld cap change. Reuse the background
    # estimate for this stress test, not for the paired end-to-end benchmark.
    geometry = native._cap_geometry(cap)
    for other, donor in group:
        if other == name:
            continue
        image = _render(donor, rays, pose)
        for case, altered, _ in _cases(query, image, cap, pixels):
            if case in ("center", "off_center", "occluded"):
                local = native._regional_check(ref, altered, estimate, *geometry)
                extra.append(dict(asset=name, turn=k, donor=other, case=case, region=local))


def evaluate(root, split, head, extra=None):
    groups = {}
    for row, rgb in scenes(root, split):
        groups.setdefault(row["group"], []).append((row["asset"], rgb))
    pixels, rays = _directions(256), _directions(512)
    rng = np.random.default_rng(4217 if split == "unseen" else 6217)
    for label, group in groups.items():
        for (name, rgb), (other, donor) in zip(group, group[1:] + group[:1]):
            if split in ("dev", "test"):
                rotations = POSES
                ref, *queries = views(rgb)
                distractors = views(donor)[1:]
            else:
                rotations = [_turn(rng), _turn(rng)]
                ref = cv2.resize(rgb, (512, 256), interpolation=cv2.INTER_AREA)
                queries = [_render(rgb, rays, r) for r in rotations]
                distractors = [_render(donor, rays, r) for r in rotations]
            for k, cap in enumerate([(-179, 5, 23), (35, 68, 23)]):
                for case, frame, region in _cases(queries[k], distractors[k], cap, pixels):
                    for refine in (False, True):
                        est, local, elapsed = _evaluate(ref, frame, region, head, refine)
                        if extra is not None and case == "clean" and refine:
                            _stress(group, name, ref, frame, cap, rays, pixels, rotations[k], k, est, extra)
                        # Truth enters only rendering and scoring, never the estimator.
                        error = None if case == "different_scene" else _angular_error(est, rotations[k])
                        yield dict(asset=name, group=label, other=other, turn=k, case=case,
                                   method="refined" if refine else "original", region=local,
                                   turn_error_deg=error, status=est["status"], reason=est["reason"],
                                   photometric=est.get("photometric"), ms=elapsed)


def summarize(rows):
    results = {}
    for row in rows:
        results.setdefault(row["case"], {}).setdefault(row["method"], []).append(row)
    for methods in results.values():
        for name, data in methods.items():
            errors = [r["turn_error_deg"] for r in data if r["turn_error_deg"] is not None]
            methods[name] = dict(
                pairs=len(data), candidates=sum(r["status"] == "candidate" for r in data),
                within_5=sum(e <= 5. for e in errors),
                median_deg=float(np.median(errors)) if errors else None,
                max_deg=max(errors, default=None),
                median_ms=float(np.median([r["ms"] for r in data])),
                regions=Counter(r["region"]["status"] for r in data if r["region"] is not None))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "test", "unseen", "confirm"), default="dev")
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--all-donors", action="store_true",
                        help="also test local replacements from all other sources in the same group")
    args = parser.parse_args()
    if args.all_donors and args.split not in ("unseen", "confirm"):
        parser.error("--all-donors requires the unseen or confirm split")
    cv2.setNumThreads(1)
    head = None
    if args.projection:
        head, sources = native.load(args.projection)
        check_split(sources, args.split)
    extra = [] if args.all_donors else None
    rows = list(evaluate(args.root, args.split, head, extra))
    report = dict(split=args.split, projected=head is not None, summary=summarize(rows))
    if extra is not None:
        report["all_donors"] = {case: Counter(r["region"]["status"] for r in extra if r["case"] == case)
                                for case in ("center", "off_center", "occluded")}
    if args.details:
        report["details"] = rows
        if extra is not None:
            report["donor_details"] = extra
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
