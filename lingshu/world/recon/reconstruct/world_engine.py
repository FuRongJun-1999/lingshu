# -*- coding: utf-8 -*-
"""world_engine · 统一端到端 4D 世界模型重建与推理引擎（v0.49）

将 v0.41–v0.48 的全部白箱内核串联为一体化有状态引擎：
  图像序列 + 内参 K
    → 特征轨迹 + 双向增量 SfM + Schur 补稀疏 BA (`sfm.py`)
    → 3D 物理实体聚类 + 外观/邻接关系 (`entity_lift.py`)
    → 多视角体素雕刻 (`dense_voxel.py`)
    → 水密表面网格 (`surface_mesh.py`)
    → 三态可见性占用图 (`visibility.py`)
    → 可选米制尺度恢复 (`metric_scale.py`)
    → 4D 时序融合与前向预测 (`temporal_world.py`)
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .dense_voxel import carve_voxel_grid
from .entity_lift import lift_entities_from_sfm, populate_worldstate_entities
from .metric_scale import apply_metric_scale, scale_from_baseline
from .sfm import reconstruct_sequence, sfm_to_worldstate
from .surface_mesh import extract_surface_mesh
from .temporal_world import TemporalWorldTracker
from .visibility import compute_visibility_grid, score_next_best_view
from .world_planner import plan_first_reachable_path

Array = np.ndarray


class WorldReconEngineError(ValueError):
    """引擎配置或输入非法。"""


class WorldReconEngine:
    """统一端到端 4D 世界模型重建与推理引擎。"""

    def __init__(self, *, tracker_alpha: float = 0.65, tracker_beta: float = 0.35) -> None:
        self.tracker = TemporalWorldTracker(alpha=tracker_alpha, beta=tracker_beta)
        self.last_sfm: Optional[Dict[str, Any]] = None
        self.last_voxels: Optional[Dict[str, Any]] = None
        self.last_mesh: Optional[Dict[str, Any]] = None
        self.last_visibility: Optional[Dict[str, Any]] = None
        self.last_worldstate: Optional[Any] = None

    def ingest_sequence(
        self,
        images: Sequence[Array],
        K: Optional[Array] = None,
        *,
        undistort_fn: Optional[Callable[[Array], Array]] = None,
        image_size: Optional[Sequence[float]] = None,
        baseline_prior: Optional[Tuple[str, str, float]] = None,
        voxel_resolution: int = 20,
        voxel_bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        include_camera_centers: bool = False,
        build_mesh: bool = True,
        compute_visibility: bool = True,
        tick: int = 0,
        t: float = 0.0,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """摄入一段多视角图像序列，完成端到端重建、米制对齐与 4D 时序融合。

        若 K 为 None，则从图像自动标定内参。
        体素、网格和可见性坐标与返回的 WorldState 同尺度。
        voxel_bounds 也使用该尺度。自动估计边界时可包含已注册相机，以便规划移动。
        last_sfm 保留求解器的原始坐标，供重投影诊断。
        """
        if len(images) < 3:
            raise WorldReconEngineError("ingest_sequence: 至少需要 3 帧图像")
        h, w = images[0].shape[:2]
        img_sz = (float(w), float(h)) if image_size is None else (float(image_size[0]), float(image_size[1]))

        if K is None:
            from .self_calib import self_calibrate_sequence
            sc_res = self_calibrate_sequence(images, seed=seed)
            if not sc_res.get("ok"):
                return {"ok": False, "stage": "self_calib", "reason": sc_res.get("reason")}
            K = np.asarray(sc_res["K"], dtype=np.float64)
            if undistort_fn is None:
                undistort_fn = sc_res["undistort_fn"]
        else:
            K = np.asarray(K, dtype=np.float64)

        sfm_res = reconstruct_sequence(
            images, K, undistort_fn=undistort_fn, image_size=img_sz, seed=seed
        )
        if not sfm_res.get("ok"):
            return {"ok": False, "stage": "sfm", "reason": sfm_res.get("reason")}

        # 构造当前帧 WorldState（相机 + 聚类 3D 实体）
        ws = sfm_to_worldstate(sfm_res, K, img_sz, tick=tick, images=images, lift_entities=False)
        ws.t = float(t)
        lifted = lift_entities_from_sfm(sfm_res, K, img_sz, images=images)
        if lifted.get("n_entities", 0) > 0:
            populate_worldstate_entities(ws, lifted, tick=tick)

        # 可选：米制尺度恢复
        scale_used = 1.0
        if baseline_prior is not None:
            cam_a, cam_b, dist_m = baseline_prior
            scale_used = scale_from_baseline(ws, cam_a, cam_b, dist_m)
            ws = apply_metric_scale(ws, scale_used)

        # 稠密体素雕刻 + 表面网格 + 三态可见性
        poses = sfm_res["poses"]
        bounds = None
        if voxel_bounds is not None:
            bounds = np.asarray(voxel_bounds, dtype=float) / scale_used
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[1] <= bounds[0]).any():
                raise WorldReconEngineError("voxel_bounds 需要两个三维有限坐标，每轴下界必须小于上界")
        voxels = carve_voxel_grid(
            images, K, poses,
            bounds=bounds,
            include_camera_centers=include_camera_centers,
            points_3d=sfm_res["points_3d"], resolution=int(voxel_resolution),
            min_views=min(3, len(sfm_res["registered_views"])), max_color_std=30.0,
        )
        if voxels.get("ok") and scale_used != 1.0:
            # Preserve the carved occupancy and convert only its coordinates.
            voxels = {
                **voxels,
                "bounds": tuple(bound * scale_used for bound in voxels["bounds"]),
                "voxel_size": voxels["voxel_size"] * scale_used,
                "centers": voxels["centers"] * scale_used,
            }
            poses = {
                view: (rotation, np.asarray(translation) * scale_used)
                for view, (rotation, translation) in poses.items()
            }

        mesh = None
        if build_mesh and voxels.get("ok") and voxels.get("n_occupied", 0) > 0:
            mesh = extract_surface_mesh(voxels["occupied"], voxels["bounds"], smooth_iters=1)

        vis = None
        if compute_visibility and voxels.get("ok"):
            vis = compute_visibility_grid(
                voxels["occupied"], voxels["bounds"], K, poses, img_sz
            )

        # 4D 时序融合
        ws_4d = self.tracker.update(ws)
        self.last_sfm = sfm_res
        self.last_voxels = voxels
        self.last_mesh = mesh
        self.last_visibility = vis
        self.last_worldstate = ws_4d

        return {
            "ok": True,
            "worldstate": ws_4d,
            "scale_used": scale_used,
            "sfm": {
                "registered_views": sfm_res["registered_views"],
                "n_points": sfm_res["n_points"],
                "median_err_px": sfm_res["median_err_px"],
                "rms_err_px": sfm_res["rms_err_px"],
            },
            "n_entities": ws_4d.stats()["n_entities"],
            "n_voxels_surface": int(voxels.get("n_surface", 0)),
            "n_mesh_faces": int(mesh["n_faces"]) if mesh and mesh.get("ok") else 0,
            "visibility": {
                "free_frac": vis["free_frac"],
                "unknown_frac": vis["unknown_frac"],
            } if vis else None,
        }

    def predict_future(self, dt_sec: float) -> Any:
        """基于 4D 追踪状态前向预测未来 dt_sec 秒的 WorldState。"""
        return self.tracker.predict(dt_sec)

    def recommend_next_view(
        self,
        candidate_poses: Sequence[Tuple[Array, Array]],
        K: Array,
        image_size: Sequence[float],
        *,
        start_world: Optional[Sequence[float]] = None,
        safety_radius_vox: int = 1,
    ) -> Dict[str, Any]:
        """基于最新三态可见性栅格推荐最优探索视角（NBV）。

        候选外参的平移使用最新 WorldState 的坐标尺度。
        """
        if self.last_visibility is None or self.last_voxels is None:
            raise WorldReconEngineError("尚未构建三态可见性栅格，请先调用 ingest_sequence")
        return self.recommend_view_from_grid(self.last_visibility["grid"], self.last_voxels["bounds"],
                                             candidate_poses, K, image_size, start_world=start_world,
                                             safety_radius_vox=safety_radius_vox)

    @staticmethod
    def recommend_view_from_grid(
        grid: Array, bounds: Array, candidate_poses: Sequence[Tuple[Array, Array]],
        K: Array, image_size: Sequence[float], *, start_world: Optional[Sequence[float]] = None,
        safety_radius_vox: int = 1,
    ) -> Dict[str, Any]:
        """Rank views on an externally measured three-state grid in its own coordinate system."""
        ranked = score_next_best_view(
            grid,
            bounds,
            K,
            candidate_poses,
            image_size,
        )
        if start_world is None:
            return ranked
        if (isinstance(safety_radius_vox, (bool, np.bool_))
                or not isinstance(safety_radius_vox, (int, np.integer)) or safety_radius_vox < 0):
            raise WorldReconEngineError("safety_radius_vox 必须是非负整数")
        scores = ranked["scores"]
        ranked_indices = sorted((i for i, gain in enumerate(scores) if gain > 0),
                                key=scores.__getitem__, reverse=True)
        if not ranked_indices:
            return {"ok": False, "scores": scores, "best_index": None, "best_gain": 0,
                    "reason": "no_information_gain"}
        goals = [-np.asarray(candidate_poses[i][0]).T @ np.asarray(candidate_poses[i][1])
                 for i in ranked_indices]
        path = plan_first_reachable_path(grid, bounds,
                                         start_world, goals, safety_radius_vox=safety_radius_vox)
        if not path["ok"]:
            return {"ok": False, "scores": scores, "best_index": None, "best_gain": 0,
                    "reason": "no_reachable_view"}
        index = ranked_indices[path["goal_index"]]
        centers = path["world_path"] if path["n_waypoints"] > 1 else []
        points = np.asarray([start_world, *centers, goals[path["goal_index"]]], dtype=float)
        # Include the exact camera centers, also for two points in one voxel.
        points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
        return {"ok": True, "scores": scores, "best_index": index, "best_gain": scores[index],
                "waypoints": points.tolist()}
