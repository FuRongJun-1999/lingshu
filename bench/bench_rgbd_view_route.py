"""Replay strict view planning and RGB localization on TUM Freiburg 1 XYZ (extracted)."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world.recon.reconstruct.visibility import OCCUPIED, UNKNOWN, integrate_registered_depth
from lingshu.world.recon.reconstruct.world_engine import WorldReconEngine
from lingshu.world.recon.reconstruct.world_planner import plan_3d_path


# Freiburg 1 RGB calibration. Depth is registered to RGB and stored in 1/5000 m.
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]])
DISTORTION = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
FLIP = np.diag([1., -1., 1.])  # same handedness change for both world and camera (image y up).


def read_index(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return [float(r[0]) for r in rows], [r[1:] for r in rows]


def nearest(times, stamp):
    pos = bisect_left(times, stamp)
    return min(range(max(0, pos - 1), min(pos + 1, len(times))), key=lambda i: abs(times[i] - stamp))


class Recording:
    def __init__(self, folder):
        self.folder = folder
        rgb_times, colors = read_index(folder / "rgb.txt")
        depth_times, depths = read_index(folder / "depth.txt")
        pose_times, poses = read_index(folder / "groundtruth.txt")
        self.frames = []
        for stamp, color in zip(rgb_times, colors):
            d, p = nearest(depth_times, stamp), nearest(pose_times, stamp)
            if max(abs(depth_times[d] - stamp), abs(pose_times[p] - stamp)) > 0.02:
                continue
            pos = np.array(poses[p], dtype=float)
            self.frames.append((stamp, color[0], depths[d][0], pos[:3], Rotation.from_quat(pos[3:]).as_matrix()))
        self.maps = cv2.initUndistortRectifyMap(K, DISTORTION, None, K, (640, 480), cv2.CV_32FC1)

    def image(self, index, *, depth=False):
        _, rgb, dep, _, _ = self.frames[index]
        fname = self.folder / (dep if depth else rgb)
        data = cv2.imread(str(fname), cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_GRAYSCALE)
        if data is None or data.shape != (480, 640) or data.dtype != (np.uint16 if depth else np.uint8):
            raise ValueError(f"invalid Freiburg 1 frame: {fname.name}")
        image = cv2.remap(data, *self.maps, cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR)
        return image.astype(np.float32) / 5000 if depth else image


def measured_grid(recording, history, step=0.05):
    """Only prior, valid depth returns mark free space; occupied evidence takes precedence."""
    start = FLIP @ recording.frames[history[-1]][3]
    half = 30
    shape = (2 * half + 1,) * 3
    bounds = np.array([start - half * step, start + half * step])
    grid = np.full(shape, UNKNOWN, dtype=np.int8)
    for index in history:
        *_, pos, rotation = recording.frames[index]
        world_to_camera = FLIP @ rotation.T @ FLIP
        pose = (world_to_camera, -world_to_camera @ FLIP @ pos)
        grid = integrate_registered_depth(grid, bounds, K, pose, recording.image(index, depth=True))
    occupied = bounds[0] + step * np.argwhere(grid == OCCUPIED)
    return grid, bounds, occupied


def localize(recording, source, target):
    """Use reference RGB-D and held-out RGB only. The target pose/depth is never an input to PnP."""
    sift = cv2.SIFT_create(nfeatures=1600)
    ka, da = sift.detectAndCompute(recording.image(source), None)
    kb, db = sift.detectAndCompute(recording.image(target), None)
    if da is None or db is None or len(db) < 2:
        return {"status": "insufficient_features"}
    depth = recording.image(source, depth=True)
    ref, observed = [], []
    for pair in cv2.BFMatcher().knnMatch(da, db, k=2):
        if len(pair) != 2 or pair[0].distance >= .75 * pair[1].distance:
            continue
        match = pair[0]
        u, v = ka[match.queryIdx].pt
        if not (0 <= round(v) < depth.shape[0] and 0 <= round(u) < depth.shape[1]):
            continue
        z = float(depth[round(v), round(u)])
        if z > 0:
            ref.append([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
            observed.append(kb[match.trainIdx].pt)
    if len(ref) < 12:
        return {"status": "insufficient_matches"}
    cv2.setRNGSeed(7)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(np.array(ref), np.array(observed), K, None,
                                                  iterationsCount=150, reprojectionError=3.0)
    if not ok or inliers is None or len(inliers) < 12:
        return {"status": "insufficient_inliers"}
    r = cv2.Rodrigues(rvec)[0]
    *_, pos, rotation = recording.frames[source]
    estimate = pos - rotation @ r.T @ tvec.ravel()
    *_, truth, target_rotation = recording.frames[target]
    translation_error = float(np.linalg.norm(estimate - truth))
    angle = float(np.rad2deg(Rotation.from_matrix((rotation @ r.T).T @ target_rotation).magnitude()))
    return {"status": "registered" if translation_error <= .08 and angle <= 5 else "pose_mismatch",
            "inliers": len(inliers), "center_error_m": translation_error, "angle_error_deg": angle}


def evaluate(recording, start, target):
    history = list(range(start - 24, start + 1, 3))
    grid, bounds, occupied = measured_grid(recording, history)
    *_, origin, _ = recording.frames[start]
    *_, goal, rot = recording.frames[target]
    origin, goal = FLIP @ origin, FLIP @ goal
    if not len(occupied):
        raise ValueError("no measured surface for the occupied control")
    # Choose the nearest measured surface, without using a future image.
    blocked = occupied[np.argmin(np.linalg.norm(occupied - origin, axis=1))]
    rotation = FLIP @ rot.T @ FLIP
    poses = [(rotation, -rotation @ c) for c in (blocked, goal)]
    negative = plan_3d_path(grid, bounds, origin, blocked)
    selected = WorldReconEngine.recommend_view_from_grid(
        grid, bounds, poses, K, (640, 480), start_world=origin, safety_radius_vox=1)
    if negative["ok"] or selected["best_index"] == 0:
        raise AssertionError("planner accepted a measured occupied cell")
    row = {"start": start, "target": target, "capture_time": recording.frames[target][0],
           "recorded_displacement_m": float(np.linalg.norm(goal - origin)),
           "occupied_rejected": not negative["ok"], "control_reason": negative.get("reason"),
           "route": selected.get("reason", "accepted"),
           "requested_rgb": selected["ok"], "gains": selected["scores"]}
    if selected["ok"]:
        row.update(localization=localize(recording, start, target), waypoints=selected["waypoints"])
    else:
        row["path_detail"] = plan_3d_path(grid, bounds, origin, goal).get("reason")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    recording = Recording(args.recording)
    if len(recording.frames) < 80:
        parser.error("insufficient synchronized Freiburg 1 data")
    # Fixed sampling by sequence position. Preserve rejections and near-stationary windows.
    starts = np.linspace(24, len(recording.frames) - 14, num=12, dtype=int)
    rows = [evaluate(recording, int(start), int(start) + 12) for start in starts]
    print(json.dumps({"source": "TUM Freiburg 1 XYZ", "synchronized_frames": len(recording.frames),
                      "windows": rows}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
