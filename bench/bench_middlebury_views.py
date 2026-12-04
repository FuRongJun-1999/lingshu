"""Replay three four-frame windows from the official Middlebury TempleRing archive."""

import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image


def evaluate(archive, calibration, start, K, recon, planner, interior=False):
    selected = calibration[start - 1:start + 3]
    if interior:
        selected = [selected[i] for i in (0, 2, 3, 1)]
    names, images, rotations, centers = [], [], [], []
    for path, values in selected:
        with Image.open(BytesIO(archive.read(path.as_posix()))) as image:
            images.append(np.array(image.convert("RGB")))
        if not np.array_equal(values[:9].reshape(3, 3), K):
            raise ValueError("the reconstruction entry point requires common camera intrinsics")
        rotation = values[9:18].reshape(3, 3)
        names.append(path.name)
        rotations.append(rotation)
        centers.append(-rotation.T @ values[18:21])

    # Middlebury uses down-positive image y; the reconstruction camera uses up-positive y.
    flip = np.diag([1., -1., 1.])
    baseline = np.linalg.norm(centers[1] - centers[0])
    relative = [flip @ rotations[0] @ (center - centers[0]) / baseline for center in centers]
    target_rotation = flip @ rotations[-1] @ rotations[0].T @ flip
    poses = [(target_rotation, -target_rotation @ relative[-1])]
    acquired = []

    def observe(index):
        acquired.append(index)
        return images[3]

    routed = recon.run_active_exploration(images[:3], poses, observe, K, start_world=relative[2], max_steps=1)
    if routed["ok"]:
        offline = routed["engine"].last_sfm
    else:
        engine = recon.WorldReconEngine()
        result = engine.ingest_sequence(images, K, build_mesh=False, compute_visibility=False)
        offline = engine.last_sfm if result["ok"] else result
    report = {"files": names, "held_out": names[-1], "route_ok": routed["ok"], "route_reason": routed.get("reason"),
              "requested_frame": bool(acquired), "registered": offline.get("registered_views", []),
              "sfm_reason": offline.get("reason"), "landmarks": offline.get("n_points")}
    if {0, 1, 3}.issubset(report["registered"]):
        rotation, translation = offline["poses"][3]
        difference = np.linalg.norm(-rotation.T @ translation - relative[-1])
        cosine = (np.trace(rotation @ target_rotation.T) - 1) / 2
        report.update(center_error_baselines=float(difference),
                      rotation_error_deg=float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    if routed.get("reason") == "no_reachable_view":
        initial = recon.WorldReconEngine()
        initial.ingest_sequence(images[:3], K, build_mesh=False, voxel_resolution=18, include_camera_centers=True)
        grid, bounds = initial.last_visibility["grid"], initial.last_voxels["bounds"]
        inflated = planner.inflate_obstacles(grid == 1, 1)
        report["path_detail"] = planner.plan_3d_path(grid, bounds, relative[2], relative[3]).get("reason")
        for label, center in zip(("start", "goal"), relative[2:]):
            inside = bool(np.all((bounds[0] <= center) & (center <= bounds[1])))
            report[label] = {"inside": inside}
            if inside:
                cell = planner.world_to_grid(center, bounds, grid.shape)
                report[label].update(cell=list(cell), state=int(grid[cell]), inflated_obstacle=bool(inflated[cell]))
        # Independently check whether the existing photos support the same motion in a wider box.
        margin = initial.last_voxels["voxel_size"]
        wider = np.array([np.minimum(bounds[0], relative[3] - margin),
                          np.maximum(bounds[1], relative[3] + margin)])
        initial.ingest_sequence(images[:3], K, voxel_resolution=18, build_mesh=False, voxel_bounds=wider)
        grid = initial.last_visibility["grid"]
        path = planner.plan_3d_path(grid, wider, relative[2], relative[3])
        goal_cell = planner.world_to_grid(relative[3], wider, grid.shape)
        report["wider_volume"] = {"route": path["ok"], "detail": path.get("reason"),
                                  "goal_state": int(grid[goal_cell])}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--interior", action="store_true", help="Hold out the second of the same four images")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    from lingshu.world.recon.reconstruct import active_mapping, world_planner

    with ZipFile(args.archive) as archive:
        par = "templeRing/templeR_par.txt"
        count, *lines = archive.read(par).decode("ascii").splitlines()
        records = []
        for line in lines:
            if line.strip():
                name, *fields = line.split()
                records.append((PurePosixPath(par).parent / name, np.array(fields, float)))
        if len(records) != int(count) or len(records) != 47:
            raise ValueError("expected the 47 calibrated views of the TempleRing dataset")
        for start in (1, 17, 33):
            K = records[start - 1][1][:9].reshape(3, 3)
            print(json.dumps(evaluate(archive, records, start, K, active_mapping, world_planner, args.interior),
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
