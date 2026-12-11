from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path

import numpy as np

from .alignment import depth_valid_mask


def _positive_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_number(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number")
    if positive and fval <= 0:
        raise ValueError(f"{name} must be positive")
    return fval


def _contains_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == np.bool_
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    return False


def _as_finite_matrix(value, shape: tuple[int, int], name: str) -> np.ndarray:
    if _contains_bool(value):
        raise ValueError(f"{name} must not contain booleans")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.shape != shape:
        raise ValueError(f"{name} must be a numeric array with shape {shape}")
    matrix = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _validate_cam_from_world(pose: Mapping, name: str) -> np.ndarray:
    if not isinstance(pose, Mapping) or "cam_from_world" not in pose:
        raise ValueError(f"{name} must define cam_from_world")
    extrinsic = _as_finite_matrix(pose["cam_from_world"], (3, 4), f"{name}.cam_from_world")
    rotation = extrinsic[:, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6, rtol=0.0):
        raise ValueError(f"{name}.cam_from_world rotation must be orthonormal")
    if abs(float(np.linalg.det(rotation)) - 1.0) > 1e-6:
        raise ValueError(f"{name}.cam_from_world rotation must have determinant +1")
    return extrinsic


def _validate_intrinsics(pose: Mapping, name: str) -> np.ndarray:
    if not isinstance(pose, Mapping) or "intrinsics" not in pose:
        raise ValueError(f"{name} must define intrinsics")
    intrinsic = _as_finite_matrix(pose["intrinsics"], (3, 3), f"{name}.intrinsics")
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError(f"{name}.intrinsics focal lengths must be positive")
    if abs(float(intrinsic[1, 0])) > 1e-10:
        raise ValueError(f"{name}.intrinsics K[1, 0] must be zero")
    if not np.allclose(intrinsic[2], (0.0, 0.0, 1.0), atol=1e-10, rtol=0.0):
        raise ValueError(f"{name}.intrinsics bottom row must be [0, 0, 1]")
    return intrinsic


def _validate_pose_dimensions(pose: Mapping, name: str) -> tuple[float, float]:
    if not isinstance(pose, Mapping):
        raise ValueError(f"{name} must be a mapping")
    width = _finite_number(pose.get("width"), f"{name}.width", positive=True)
    height = _finite_number(pose.get("height"), f"{name}.height", positive=True)
    return width, height


def reprojection_report(tracks: list[dict], poses: dict) -> dict:
    validated_poses = {
        name: (_validate_cam_from_world(pose, name), _validate_intrinsics(pose, name))
        for name, pose in poses.items()
    }
    by_view = {name: [] for name in validated_poses}
    for track in tracks:
        for observation in track["observations"]:
            if observation["image"] in by_view:
                by_view[observation["image"]].append((track["xyz"], observation["pixel_xy"]))
    errors = []
    for name, pairs in by_view.items():
        if not pairs:
            continue
        raw_xyz, raw_pixels = zip(*pairs)
        xyz = _as_finite_matrix(list(raw_xyz), (len(pairs), 3), f"{name}.xyz")
        pixels = _as_finite_matrix(list(raw_pixels), (len(pairs), 2), f"{name}.pixel_xy")
        extrinsic, intrinsic = validated_poses[name]
        camera_xyz = xyz @ extrinsic[:, :3].T + extrinsic[:, 3]
        uvw = camera_xyz @ intrinsic.T
        visible = (camera_xyz[:, 2] > 1e-9) & (uvw[:, 2] > 1e-9)
        if visible.any():
            batch_errors = np.linalg.norm(uvw[visible, :2] / uvw[visible, 2:3] - pixels[visible], axis=1)
            if not np.all(np.isfinite(batch_errors)):
                raise ValueError(f"{name}: reprojection error produced non-finite values")
            errors.append(batch_errors)
    if not errors:
        return {"observations": 0, "mean_px": None, "median_px": None, "p95_px": None, "rmse_px": None}
    values = np.concatenate(errors)
    report = {
        "observations": int(values.size),
        "mean_px": float(values.mean()),
        "median_px": float(np.median(values)),
        "p95_px": float(np.quantile(values, 0.95)),
        "rmse_px": float(np.sqrt(np.mean(values ** 2))),
    }
    for metric in ("mean_px", "median_px", "p95_px", "rmse_px"):
        _finite_number(report[metric], metric)
    return report


def dense_cross_view_report(poses: dict, depth_dir: Path, confidence_percentile: float = 25.0,
                            stride: int = 8, *, coordinate_scale: float = 1.0) -> dict:
    confidence_percentile = _finite_number(confidence_percentile, "confidence_percentile")
    if not 0.0 <= confidence_percentile <= 100.0:
        raise ValueError("confidence_percentile must be between 0 and 100")
    stride = _positive_int(stride, "stride")
    coordinate_scale = _finite_number(coordinate_scale, "coordinate_scale", positive=True)

    validated_poses = {}
    for name, pose in poses.items():
        width, height = _validate_pose_dimensions(pose, name)
        extrinsic = _validate_cam_from_world(pose, name)
        intrinsic = _validate_intrinsics(pose, name)
        validated_poses[name] = (width, height, extrinsic, intrinsic)

    ordered = sorted(
        ((name, pose, depth_dir / f"{Path(name).stem}.npz") for name, pose in poses.items()),
        key=lambda row: row[1]["source_index"],
    )
    ordered = [row for row in ordered if row[2].is_file()]
    pair_reports = []
    relative_error_batches = []
    def load(path):
        with np.load(path) as record:
            depth, confidence = record["depth"], record["confidence"]
            if depth.ndim != 2 or depth.size == 0 or confidence.shape != depth.shape:
                raise ValueError(f"{path.name}: depth and confidence must be matching non-empty 2D arrays")
            input_mask = depth_valid_mask(record, depth.shape)
        domain = np.isfinite(confidence)
        if input_mask is not None:
            domain &= input_mask
        finite = confidence[domain]
        cutoff = float(np.percentile(finite, confidence_percentile)) if finite.size else np.inf
        return depth, confidence, input_mask, cutoff

    previous = load(ordered[0][2]) if len(ordered) >= 2 else None
    for (source_name, _, _), (target_name, _, target_path) in zip(ordered, ordered[1:]):
        source_depth, source_conf, source_mask, source_cutoff = previous
        previous = load(target_path)
        target_depth, target_conf, target_mask, target_cutoff = previous
        if not np.isfinite(source_cutoff) or not np.isfinite(target_cutoff):
            continue
        source_w_px, source_h_px, source_extrinsic, source_intrinsic = validated_poses[source_name]
        target_w_px, target_h_px, target_extrinsic, target_intrinsic = validated_poses[target_name]
        source_h, source_w = source_depth.shape
        target_h, target_w = target_depth.shape
        source_image_scale = np.diag((source_w / source_w_px, source_h / source_h_px, 1.0))
        target_image_scale = np.diag((target_w / target_w_px, target_h / target_h_px, 1.0))
        source_k = source_image_scale @ source_intrinsic
        target_k = target_image_scale @ target_intrinsic

        ys, xs = np.mgrid[stride // 2:source_h:stride, stride // 2:source_w:stride]
        sampled_depth = source_depth[ys, xs]
        sampled_conf = source_conf[ys, xs]
        valid = (np.isfinite(sampled_depth) & (sampled_depth > 0) &
                 np.isfinite(sampled_conf) & (sampled_conf >= source_cutoff))
        if source_mask is not None:
            valid &= source_mask[ys, xs]
        ys, xs, z = ys[valid].astype(np.float64), xs[valid].astype(np.float64), sampled_depth[valid].astype(np.float64)
        if not len(z):
            continue

        camera_points = np.column_stack((
            (xs + 0.5 - source_k[0, 2]) * z / source_k[0, 0],
            (ys + 0.5 - source_k[1, 2]) * z / source_k[1, 1],
            z,
        ))
        world_points = (camera_points - coordinate_scale * source_extrinsic[:, 3]) @ source_extrinsic[:, :3]
        target_points = world_points @ target_extrinsic[:, :3].T + coordinate_scale * target_extrinsic[:, 3]
        positive = target_points[:, 2] > 1e-8
        projected_x = np.floor(target_k[0, 0] * target_points[:, 0] / np.maximum(target_points[:, 2], 1e-8) + target_k[0, 2]).astype(np.int64)
        projected_y = np.floor(target_k[1, 1] * target_points[:, 1] / np.maximum(target_points[:, 2], 1e-8) + target_k[1, 2]).astype(np.int64)
        in_frame = positive & (projected_x >= 0) & (projected_x < target_w) & (projected_y >= 0) & (projected_y < target_h)
        candidate = np.flatnonzero(in_frame)
        if not len(candidate):
            continue
        observed = target_depth[projected_y[candidate], projected_x[candidate]].astype(np.float64)
        confidence = target_conf[projected_y[candidate], projected_x[candidate]]
        projected_depth = target_points[candidate, 2]
        valid_target = np.isfinite(observed) & (observed > 0) & np.isfinite(confidence) & (confidence >= target_cutoff)
        if target_mask is not None:
            valid_target &= target_mask[projected_y[candidate], projected_x[candidate]]
        # Ignore source points hidden behind the nearer surface in the target view.
        visible = projected_depth <= observed + np.maximum(0.02 * observed, 1e-4 * coordinate_scale)
        keep = valid_target & visible
        if not keep.any():
            continue
        errors = np.abs(projected_depth[keep] - observed[keep]) / observed[keep]
        if not np.all(np.isfinite(errors)):
            raise ValueError(f"{source_name}->{target_name}: cross-view error produced non-finite values")
        relative_error_batches.append(errors.astype(np.float32, copy=False))
        pair_reports.append({
            "source": source_name,
            "target": target_name,
            "tested_correspondences": int(keep.sum()),
            "median_abs_rel": float(np.median(errors)),
            "p95_abs_rel": float(np.quantile(errors, 0.95)),
        })

    if not relative_error_batches:
        return {"status": "no_valid_overlap", "pairs": pair_reports, "tested_correspondences": 0}
    values = np.concatenate(relative_error_batches).astype(np.float64, copy=False)
    report = {
        "status": "measured",
        "sampling_stride_px": int(stride),
        "confidence_percentile": float(confidence_percentile),
        "tested_correspondences": int(values.size),
        "median_abs_rel": float(np.median(values)),
        "p95_abs_rel": float(np.quantile(values, 0.95)),
        "within_10_percent_ratio": float(np.mean(values <= 0.10)),
        "pairs": pair_reports,
    }
    for metric in ("median_abs_rel", "p95_abs_rel", "within_10_percent_ratio"):
        _finite_number(report[metric], metric)
    return report


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
