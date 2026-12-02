# -*- coding: utf-8 -*-
"""active_mapping · 主动探索与闭环建图控制器（WorldReconEngine + NBV + 3D 规划）

★ 为什么需要（v0.51 → v0.52）
  将「被动接收图像的重建器」升级为「主动决定去哪看、如何安全移动、并持续消除未知盲区」
  的闭环具身世界模型。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .world_engine import WorldReconEngine

Array = np.ndarray


class ActiveMappingError(ValueError):
    """输入或参数非法。"""


def run_active_exploration(
    init_images: Sequence[Array],
    candidate_poses: Sequence[Tuple[Array, Array]],
    observe_fn: Callable[[int], Array],
    K: Array,
    *,
    undistort_fn: Optional[Callable[[Array], Array]] = None,
    image_size: Optional[Sequence[float]] = None,
    max_steps: int = 3,
    voxel_resolution: int = 18,
    seed: int = 0,
) -> Dict[str, Any]:
    """执行多步 NBV 主动探索闭环：重建 → 选 NBV → 采集新图 → 再重建。"""
    if len(init_images) < 3:
        raise ActiveMappingError("init_images 至少需要 3 帧")
    if not candidate_poses:
        raise ActiveMappingError("candidate_poses 不能为空")

    engine = WorldReconEngine()
    images: List[Array] = list(init_images)
    visited: set = set()
    history: List[Dict[str, Any]] = []

    h, w = images[0].shape[:2]
    img_sz = (float(w), float(h)) if image_size is None else (float(image_size[0]), float(image_size[1]))

    for step in range(int(max_steps) + 1):
        out = engine.ingest_sequence(
            images, K, undistort_fn=undistort_fn, image_size=img_sz,
            voxel_resolution=voxel_resolution, build_mesh=(step == int(max_steps)),
            compute_visibility=True, tick=step, t=float(step), seed=seed,
        )
        if not out.get("ok"):
            return {"ok": False, "reason": "第 %d 步建图失败：%s" % (step, out.get("reason")),
                    "history": history}

        vis_info = out.get("visibility")
        if not vis_info or not vis_info.get("ok"):
            return {"ok": False, "reason": "第 %d 步缺少有效的可见性栅格" % step,
                    "history": history}
        rec: Dict[str, Any] = {
            "step": step,
            "n_images": len(images),
            "n_points": out["sfm"]["n_points"],
            "n_entities": out["n_entities"],
            "free_frac": vis_info.get("free_frac"),
            "unknown_frac": vis_info.get("unknown_frac"),
            "chosen_cand": None,
        }
        history.append(rec)

        if step == int(max_steps):
            break

        avail_idx = [i for i in range(len(candidate_poses)) if i not in visited]
        if not avail_idx:
            break
        avail_poses = [candidate_poses[i] for i in avail_idx]
        nbv = engine.recommend_next_view(avail_poses, K, img_sz)
        chosen = avail_idx[int(nbv["best_index"])]
        visited.add(chosen)
        rec["chosen_cand"] = chosen
        rec["nbv_gain"] = int(nbv["best_gain"])

        new_img = observe_fn(chosen)
        images.append(new_img)

    return {
        "ok": True,
        "engine": engine,
        "history": history,
        "unknown_before": history[0]["unknown_frac"],
        "unknown_after": history[-1]["unknown_frac"],
        "points_before": history[0]["n_points"],
        "points_after": history[-1]["n_points"],
    }
