"""Check independent Blender camera/depth truth against its exported mesh.

This checks the truth assets only, before reconstruction. Open3D CPU raycasts
the exact Blender mesh with the declared K/extrinsics and pixel centers. Rays
have camera-forward z=1, so the returned hit parameter is camera-z in meters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"samples": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {"samples": int(values.size), "mean": float(values.mean()),
            "median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
            "max": float(values.max())}


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def camera_rays(camera):
    """Return world rays whose t parameter is camera-forward depth in meters."""
    height = _positive_int(camera.get("height"), "height")
    width = _positive_int(camera.get("width"), "width")
    pose = np.asarray(camera["cam_from_world"], dtype=np.float64)
    if pose.shape != (3, 4) or not np.isfinite(pose).all():
        raise ValueError("cam_from_world must be a finite 3x4 matrix")
    rotation = pose[:, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)):
        raise ValueError("cam_from_world rotation must be orthogonal with det == +1")
    k = np.asarray(camera["intrinsics"], dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("intrinsics must have positive focal lengths")
    determinant = np.linalg.det(k)
    if not np.isfinite(determinant) or abs(determinant) <= 1e-12:
        raise ValueError("intrinsics must be invertible")
    ys, xs = np.mgrid[:height, :width]
    pixels = np.column_stack((xs.ravel() + .5, ys.ravel() + .5, np.ones(height * width)))
    directions = pixels @ np.linalg.inv(k).T @ rotation
    center = -rotation.T @ pose[:, 3]
    origins = np.broadcast_to(center, directions.shape)
    return np.column_stack((origins, directions)).astype(np.float32).reshape(height, width, 6)


def validate_scene(scene, threads=2):
    _positive_int(threads, "threads")
    scene = Path(scene)
    record = json.loads((scene / "truth/cameras.json").read_text(encoding="utf-8"))
    if not record.get("cameras"):
        raise ValueError("truth/cameras.json contains no cameras")

    import open3d as o3d

    with np.load(scene / "truth/mesh.npz") as data:
        vertices, triangles = data["vertices"], data["triangles"]
    raycaster = o3d.t.geometry.RaycastingScene(nthreads=threads)
    raycaster.add_triangles(o3d.core.Tensor(np.asarray(vertices, dtype=np.float32)),
                           o3d.core.Tensor(np.asarray(triangles, dtype=np.uint32)))
    rows = []
    for camera in record["cameras"]:
        with np.load(scene / camera["depth"]) as data:
            rendered_depth, raw_mask = data["depth_z"], data["mask"]
        shape = (camera["height"], camera["width"])
        if rendered_depth.shape != shape or raw_mask.shape != shape:
            raise ValueError("depth_z and mask must match the camera height and width")
        if raw_mask.dtype != np.bool_ and (
                not np.issubdtype(raw_mask.dtype, np.number) or not np.isin(raw_mask, (0, 1)).all()):
            raise ValueError("mask must be binary with only 0 and 1 values")
        rendered_mask = raw_mask.astype(bool)
        hits = raycaster.cast_rays(o3d.core.Tensor(camera_rays(camera)), nthreads=threads)["t_hit"].numpy()
        hit_mask = np.isfinite(hits) & (hits > 0)
        rendered_mask &= np.isfinite(rendered_depth) & (rendered_depth > 0)
        domain = hit_mask & rendered_mask
        union = int(np.count_nonzero(hit_mask | rendered_mask))
        iou = float(np.count_nonzero(domain) / union) if union else 0.0
        error = _summary(np.abs(hits[domain] - rendered_depth[domain]))
        checks = {"foreground_iou_ge_0_995": iou >= .995,
                  "median_abs_z_error_le_1_mm": error["median"] is not None and error["median"] <= .001,
                  "p95_abs_z_error_le_1_cm": error["p95"] is not None and error["p95"] <= .01}
        rows.append({"image": camera["image"], "foreground_iou": iou,
                     "rendered_foreground_pixels": int(rendered_mask.sum()),
                     "mesh_hit_pixels": int(hit_mask.sum()), "abs_z_error_m": error,
                     "checks": checks, "passed": all(checks.values())})
    return {"status": "measured", "truth_source": record["truth_source"],
            "method": "Open3D CPU raycast of exact Blender-exported mesh using declared cameras; t is camera-z",
            "views": rows, "passed": bool(rows) and all(row["passed"] for row in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.cases is not None and not args.cases:
        parser.error("--cases requires at least one scene ID")
    root = args.suite.resolve()
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    cases = suite["scenes"]
    if not cases:
        parser.error("suite.json contains no scenes")
    scene_paths = {}
    for case in cases:
        cid = case.get("id")
        if (not isinstance(cid, str) or not cid or cid != cid.strip() or cid in {".", ".."}
                or any(char in cid for char in "/\\:\0") or Path(cid).is_absolute()):
            parser.error(f"invalid scene ID: {cid!r}")
        scene = (root / cid).resolve()
        if scene == root or not scene.is_relative_to(root):
            parser.error(f"scene ID resolves outside the suite: {cid!r}")
        scene_paths[cid] = scene
    if args.cases is not None and not set(args.cases) <= scene_paths.keys():
        parser.error("unknown --cases ID")
    result = {"schema": "lingshu.independent-truth-self-check/1", "fixed_denominator": len(cases),
              "source": str(root), "scenes": []}
    for case in cases:
        row = {"id": case["id"], "status": "pending_not_run", "passed": False}
        if args.cases is None or case["id"] in args.cases:
            try:
                row.update(validate_scene(scene_paths[case["id"]], args.threads))
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                row.update(status="failed", error=f"{type(error).__name__}: {error}")
            print(json.dumps({"id": case["id"], "status": row["status"], "passed": row["passed"]}), flush=True)
        result["scenes"].append(row)
    result["summary"] = {"measured": sum(row["status"] == "measured" for row in result["scenes"]),
                         "passed": sum(row["passed"] for row in result["scenes"]),
                         "fixed_denominator": len(cases)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.output)
    return 0 if result["summary"]["passed"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
