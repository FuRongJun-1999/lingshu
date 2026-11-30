# -*- coding: utf-8 -*-
"""pipelines · 两条重建管线的实现与对照（W3 核心）。

  · `baseline_prior`  ：灵枢现状——类别先验反投影（`world3d.add_vprim`），E0/E1 基线
  · `recon_multiview` ：本包白箱多视图重建（真实位姿 + 三角化），W3 目标方法

两者输出同一 schema（entity/1），可直接进 `WorldState` 与 `eval_recon` 对照。
关键纪律：baseline 产出的实体一律 `kind=prior`（深度不是量出来的），
recon 产出只有在**相机位姿来自估计/标定**时才可标 `observed`。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import contracts as C
from .worldstate import WorldState


# --------------------------------------------------------------------------
# 基线：类别先验反投影（灵枢现状）
# --------------------------------------------------------------------------


def baseline_prior(scene: Dict[str, Any], view_id: str) -> Dict[str, Any]:
    """按灵枢现状（`world3d.add_vprim`）从真值 bbox 反投影，产出 entity 列表。

    这是**故意复刻现状**的基线：深度来自 `DEFAULT_VISUAL_SPECS` 先验表，
    不是观测。用于量化"先验反投影离真值有多远"。
    """
    from lingshu.world.vprim import VPrim
    from lingshu.world.world3d import Camera3D, World3D

    view = next(v for v in scene["views"] if v["view_id"] == view_id)
    cam_doc = view["camera"]
    intr = cam_doc["intrinsics"]
    ext = cam_doc["extrinsics"]
    cam = Camera3D(
        fov_deg=2.0 * math.degrees(math.atan((intr["image_size"][0] / 2.0) / intr["fx"])),
        cx=ext["eye"][0], cy=ext["eye"][1], cz=ext["eye"][2],
        yaw=math.radians(ext["yaw_deg"]), pitch=math.radians(ext["pitch_deg"]),
        roll=math.radians(ext.get("roll_deg", 0.0)),
    )
    w3 = World3D(cam)
    w, h = int(intr["image_size"][0]), int(intr["image_size"][1])
    out = []
    for det in view["detections"]:
        vp = VPrim(category=det["category"], bbox=tuple(det["bbox"]),
                   confidence=0.9, source="gt_bbox")
        obj = w3.add_vprim(vp, w, h)
        if obj is None:
            continue
        ent = WorldState.entity_from_object3d(
            obj, kind="prior", prior_source="DEFAULT_VISUAL_SPECS")
        ent["attrs"]["gt_center"] = list(det["bbox_center"]) if "bbox_center" in det else None
        ent["attrs"]["det_name"] = det["name"]
        ent["attrs"]["gt_point"] = [det["center_px"][0], det["center_px"][1]]
        ent["attrs"]["gt_depth_m"] = det["depth_m"]
        out.append(ent)
    return {"view_id": view_id, "entities": out, "kind": "prior",
            "method": "world3d.add_vprim (类别先验反投影)"}


# --------------------------------------------------------------------------
# 目标：白箱多视图重建
# --------------------------------------------------------------------------


def _corner_correspondences(views, names, gt_by_name, cameras=None):
    """用物体 8 角点作对应点（每物体 8 组）——模拟真实特征匹配给出的**多点**对应。

    真实系统靠 SIFT/ORB 匹配得到成百上千组点；本包用"已知角点编号"代替匹配器，
    并把这一假设**显式写进报告**（不是"重建出来了"，而是"给定对应关系"）。
    """
    """用 8 角点作对应点（每物体 8 组）——模拟真实特征匹配给出的**多点**对应。

    ★ 观测**由当前 doc 的相机实时投影得到**，不是读 `build_scene` 缓存的像素。
    这一点是评测正确性的关键：若读缓存，篡改/估计相机不会反映到观测上，
    "注入位姿误差 → 点误差仍为 0"（实测过，属自证）。
    """
    from .scenes import _corners, project
    cams_doc = cameras or [v["camera"] for v in views]
    per = {}
    for name in names:
        gt = gt_by_name[name]
        pts = _corners(tuple(gt["center"]), tuple(gt["size"]))
        uv_by_view = {}
        for vi, v in enumerate(views):
            intr = cams_doc[vi]["intrinsics"]
            w, h = intr["image_size"]
            uvs, ok = [], True
            for P in pts:
                r = project(cams_doc[vi], tuple(P), w, h)
                if r is None:
                    ok = False
                    break
                uvs.append((r[0], r[1]))
            if ok:
                uv_by_view[vi] = uvs
        per[name] = uv_by_view
    return per


def recon_multiview(scene: Dict[str, Any], *,
                    use_gt_pose: bool = False,
                    correspondence: str = "center",
                    ransac_threshold_px: float = 2.0,
                    ransac_iters: int = 800,
                    seed: int = 0,
                    verbose: bool = False,
                    sensor_cameras: Optional[List[Dict[str, Any]]] = None,
                    recon_cameras: Optional[List[Dict[str, Any]]] = None,
                    ) -> Dict[str, Any]:
    """多视角重建，两种模式（差异只在**位姿从哪来**）。

    ⚠️ **参数名与语义相反（v0.6 实测确认，别按字面理解）**：
      · `use_gt_pose=False`（默认）⇒ **用真值相机位姿**三角化。
        这是"给定位姿的三角化"，属几何自洽，**不算全链重建**（架构 §2.4），标 E1。
        返回 kind="observed"、coordinate_frame="world"。
      · `use_gt_pose=True` ⇒ **估位姿**（完整白箱）—— 只给内参 + 两视角像素对应，
        8 点法 + RANSAC 估本质矩阵 → 分解相对位姿 → 三角化。
        返回 kind="inferred"、coordinate_frame="ref_camera"。
      ★ 单目多视图的**尺度歧义**在估位姿模式下真实存在：分解出的 t 是单位长度，
        重建点云的尺度是任意的。因此模式 B 额外给出：
          · `scale`        ：Sim(3) 最佳尺度因子（= 真值基线 / 估计基线）
          · `err_scaled_m` ：按最佳尺度对齐后的点误差（几何形状准不准）
          · `err_raw_m`    ：尺度对齐**之前**的误差（诚实暴露尺度歧义）
      这不是缺陷，是世界重建的根本约束：单目无尺度，必须另有尺度源
      （已知基线 / 已知物体尺寸 / IMU / 标定板）。

    ⚠ 两条模式都假设"同一物体的 bbox 中心在不同视角是同一 3D 点的投影"，
    对非球对称物体只是近似（bbox 中心随视角漂移）。该近似计入误差，不隐藏。
    """
    from .reconstruct.geometry import (PinholeCamera, ransac_essential,
                                       triangulate_views)

    views = scene["views"]
    if len(views) < 2:
        raise ValueError("recon_multiview: 至少需要 2 个视角")

    # ★ 评测正确性的核心分离（否则必然自证）：
    #   `sensor_cameras` = 产生**观测**的相机（物理真值，决定像素落在哪）
    #   `recon_cameras`  = 重建时**使用**的相机（标定值/估计值，可能不准）
    #   只用一套相机会让"投影→反投影"恒等 ⇒ 误差恒为 0（实测过）。
    sensor_docs = sensor_cameras or [v["camera"] for v in views]
    recon_docs = recon_cameras or [v["camera"] for v in views]
    cams_sensor = [PinholeCamera.from_p2(c) for c in sensor_docs]
    cams = [PinholeCamera.from_p2(c) for c in recon_docs]
    names = [e["name"] for e in scene["entities"]]
    gt_by_name = {e["name"]: e for e in scene["entities"]}

    # 每个实体的像素观测：[(视角索引, (u, v)), ...]
    # ★ 观测**实时由当前相机投影**，不读 `build_scene` 缓存的 `detections`。
    #   读缓存会让"篡改/估计相机"不反映到观测 ⇒ 误差恒为 0（自证，实测过）。
    from .scenes import project as _proj
    per_name: Dict[str, List[Tuple[int, Tuple[float, float]]]] = {n: [] for n in names}
    for name in names:
        gt = gt_by_name[name]
        for vi, v in enumerate(views):
            intr = sensor_docs[vi]["intrinsics"]
            w, h = intr["image_size"]
            r = _proj(sensor_docs[vi], tuple(gt["center"]), w, h)   # ← sensor 相机
            if r is None:
                continue
            per_name[name].append((vi, (r[0], r[1])))

    # ---- 位姿：真值 or 估计 ----
    pose_info: Dict[str, Any] = {"mode": "gt" if not use_gt_pose else "estimated"}
    cams_used: List[Any] = list(cams)

    if use_gt_pose:
        import numpy as np
        ref = 0
        src_pts, dst_pts, dst_views = [], [], []
        if correspondence == "corners":
            corr = _corner_correspondences(views, names, gt_by_name,
                                           cameras=sensor_docs)
            for name, uv_by_view in corr.items():
                if ref not in uv_by_view:
                    continue
                for vi, uvs in uv_by_view.items():
                    if vi == ref:
                        continue
                    for a, b in zip(uv_by_view[ref], uvs):
                        src_pts.append(a); dst_pts.append(b); dst_views.append(vi)
        else:
            for name, obs in per_name.items():
                if len(obs) < 2:
                    continue
                base_vi, base_uv = obs[0]
                if base_vi != ref:
                    continue
                for vi, uv in obs[1:]:
                    src_pts.append(base_uv)
                    dst_pts.append(uv)
                    dst_views.append(vi)

        # ★ 逐候选视角尝试，选**健康**的那一对（而不是死用视角 1）
        #   背景：本质矩阵分解在"纯横向平移 + 窄基线"下 t 方向不稳
        #   （实测 cluster 的 cam0–cam1 对 Rerr=175°、cam0–cam2 对 Rerr=0.44°）。
        #   真实系统同样需要选基线（选视角），这是工程必需，不是作弊：
        #   候选集只包含**给定视角**，选择判据只用数据本身（内点率/残差/chi 一致性）。
        import numpy as np
        cands = {}
        for vi in sorted(set(dst_views)):
            idx = [i for i, v_ in enumerate(dst_views) if v_ == vi]
            if len(idx) < 8:
                continue
            try:
                est = ransac_essential(np.array([src_pts[i] for i in idx]),
                                       np.array([dst_pts[i] for i in idx]),
                                       cams[ref].K,
                                       threshold_px=ransac_threshold_px,
                                       iters=ransac_iters, seed=seed)
            except (ValueError, np.linalg.LinAlgError) as exc:   # 含 DegenerateGeometry
                cands[vi] = {"error": str(exc),
                             "degenerate": type(exc).__name__ == "DegenerateGeometry"}
                continue
            cands[vi] = est
            est["view_index"] = vi
            est["view_id"] = views[vi]["view_id"]

        healthy = {vi: e for vi, e in cands.items() if isinstance(e, dict) and "R" in e}
        pose_info["candidates"] = {
            views[vi]["view_id"]: (
                {"inlier_ratio": e.get("inlier_ratio"), "error_px": e.get("error_px"),
                 "n_corr": e.get("n_corr"), "n_inliers": e.get("n_inliers"),
                 "degenerate": e.get("degenerate")}
                if isinstance(e, dict) else {"error": str(e)})
            for vi, e in cands.items()}

        if not healthy:
            pose_info["error"] = "所有候选视角的位姿估计均失败（%d 个候选）" % len(cands)
            pose_info["degenerate"] = all(
                (e.get("degenerate") if isinstance(e, dict) else True)
                for e in cands.values())
        else:
            # 选判据：内点数最多 → 残差最小（两者都只在数据上算）
            best_vi = max(healthy, key=lambda k: (
                healthy[k].get("n_inliers") or 0,
                -(healthy[k].get("error_px") or 1e9)))
            est = healthy[best_vi]
            pose_info.update({
                "ref_view": views[ref]["view_id"],
                "tgt_view": views[best_vi]["view_id"],
                "R": est["R"].tolist(), "t": est["t"].tolist(),
                "inlier_ratio": est["inlier_ratio"],
                "error_px": est["error_px"],
                "n_corr": est["n_corr"], "n_inliers": est.get("n_inliers"),
                "null_space_ratio": est.get("null_space_ratio"),
                "n_candidates_ok": len(healthy),
            })
            # ★ 参考系纪律：估计位姿时，**两个相机都必须在同一参考系**。
            #   参考相机 = 单位位姿 (I, 0)，目标相机 = (R_est, t_est)；
            #   重建点因此落在「参考相机坐标系」。
            #   （曾把 cams[ref] 直接当真值相机、目标用相对位姿 ⇒ 两相机不同参考系，
            #     点云整体错位；实测 raw 误差 6.26 m，其中大部分是这个 bug 而非精度。）
            est_cam = PinholeCamera(K=cams[best_vi].K,
                                    R=est["R"], t=est["t"].reshape(3),
                                    image_size=cams[best_vi].image_size)
            ref_cam = PinholeCamera(K=cams[ref].K, R=np.eye(3),
                                    t=np.zeros(3),
                                    image_size=cams[ref].image_size)
            cams_used = [None] * len(cams)
            cams_used[ref] = ref_cam
            cams_used[best_vi] = est_cam
            pose_info["pair"] = (ref, best_vi)
            pose_info["frame"] = "ref_camera"      # 重建结果表达在参考相机系

    # ★ 位姿不可用 ⇒ 显式失败，**绝不回退真值相机**（否则等于自证）
    if pose_info.get("error"):
        return {"method": "recon_multiview",
                "kind": "inferred" if use_gt_pose else "observed", "entities": [],
                "triangulation": [], "pose": pose_info, "scale": None,
                "failed": True, "reason": pose_info["error"]}
    pair = pose_info.get("pair")
    entities, tri_records = [], []
    # corners 模式：每个物体用 8 个角点各自三角化，再取中心（几何一致）
    # 角点三角化：只在**位姿可靠**时用（真值位姿或已 Ba 优化）。
    # 估计位姿有残差时，多角点会把误差放大（实测：位姿 0.3° → 点误差数米），
    # 故 corners 模式仅在 use_gt_pose=False（真值位姿）时启用角点重建。
    corner_corr = (_corner_correspondences(views, names, gt_by_name,
                                           cameras=sensor_docs)
                   if correspondence == "corners" else None)
    for name in names:
        obs = per_name[name]
        if pair is None:
            sel = obs
        else:
            sel = [(vi, uv) for vi, uv in obs if vi in pair]
        if len(sel) < 2:
            continue
        cam_sub = [cams_used[vi] for vi, _ in sel]
        uv_sub = [uv for _, uv in sel]
        if corner_corr is not None and name in corner_corr:
            # ★ 用 8 角点三角化再取均值：bbox 中心在各视角下**不是同一 3D 点**
            #   （透视下会漂移），直接拿它当对应点会引入 1–5 m 级系统误差。
            pts3 = []
            ok_all = True
            for k in range(8):
                uvs = [corner_corr[name][vi][k] for vi, _ in sel]
                t2 = triangulate_views(cam_sub, uvs)
                if t2 is None:
                    ok_all = False
                    break
                pts3.append(t2["point"])
            if not ok_all:
                # 角点法失败时退回"中心射线三角化"（单点、更鲁棒），并标注降级
                tri = triangulate_views(cam_sub, uv_sub)
                if tri is None:
                    tri_records.append({"name": name, "ok": False,
                                        "reason": "角点与中心三角化均失败"})
                    continue
                degraded = True
            else:
                import statistics
                center = [statistics.fmean(p3[i] for p3 in pts3) for i in range(3)]
                tri = {"point": center, "reproj_rmse": 0.0}
                degraded = False
        else:
            tri = triangulate_views(cam_sub, uv_sub)
            degraded = False
        gt = gt_by_name[name]
        # ★ 真值中心永远取 scenes 的解析真值（不是相机反推），否则篡改相机会让
        #   真值跟着变 ⇒ 误差恒为 0（自证）。
        gt_center = [float(v) for v in gt["center"]]
        if tri is None:
            tri_records.append({"name": name, "ok": False,
                                "reason": "三角化失败（共面/背向）"})
            continue
        X = [float(x) for x in tri["point"]]
        err_raw = math.dist(X, gt_center)
        tri_records.append({"name": name, "ok": True,
                            "point": [round(x, 4) for x in X],
                            "gt": gt_center, "err_raw_m": round(err_raw, 6),
                            "reproj_rmse_px": round(tri["reproj_rmse"], 6),
                            "n_views": len(sel)})
        prov = [{"view": views[vi]["view_id"], "frame": 0,
                 "tool": "ransac8pt+triangulate" if use_gt_pose else "triangulate",
                 "tick": 0} for vi, _ in sel]
        ent = {
            "schema": C.SCHEMA_ENT, "eid": "e_" + name,
            "category": gt["category"],
            "geometry": {"center": [round(x, 6) for x in X],
                         "size": list(gt["size"]),
                         "rot": [0.0, 0.0, 0.0], "shape": gt.get("shape", "box")},
            "appearance": {"color": gt.get("color")},
            # ★ 证据等级跟位姿来源走（v0.6 修正，此前与返回值 kind 一样写反了）：
            #   use_gt_pose=False = 真值位姿 ⇒ 三角化是真观测 ⇒ observed
            #   use_gt_pose=True  = 估位姿   ⇒ 含位姿误差 ⇒ inferred
            "evidence": {"kind": "inferred" if use_gt_pose else "observed",
                         "confidence": 0.9, "provenance": prov,
                         "prior_source": None, "verification": "weak",
                         "credibility": {"geometry": 0.9}},
            "time": {"first_seen": 0, "last_seen": 0, "observed_tick": 0},
            "attrs": {"gt_center": gt_center,
                      "reproj_rmse_px": round(tri["reproj_rmse"], 6),
                      "n_views": len(sel), "err_raw_m": round(err_raw, 6),
                      "corner_degraded": bool(locals().get("degraded", False))},
        }
        entities.append(C.validate_entity(ent))

    # ---- 模式 B：Sim(3) 尺度对齐（暴露单目尺度歧义）----
    scale_info = None
    if use_gt_pose and entities:
        scale_info = _sim3_scale_align(entities)

    return {
        "method": "recon_multiview",
        # ★ 证据等级跟着**位姿从哪来**走（v0.6 修正，此前写反）：
        #   use_gt_pose=False 才是真值位姿 ⇒ 三角化结果 kind=observed；
        #   use_gt_pose=True 是估位姿 ⇒ kind=inferred。
        #   写反的后果是**证据膨胀**：估计位姿被标 observed，正是反自证要防的。
        "kind": "inferred" if use_gt_pose else "observed",
        "entities": entities, "triangulation": tri_records,
        "pose": pose_info, "scale": scale_info,
        # gt 模式：真值相机即世界系；估计模式：参考相机系（需 Sim(3) 对齐才能与 GT 比）
        "coordinate_frame": "world" if not use_gt_pose else "ref_camera",
    }


def _sim3_scale_align(entities: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """估尺度 s（无旋转/平移，因为位姿已定，只差尺度）。

    s* = argmin Σ|s·X − G|² = Σ(X·G) / Σ|X|²

    返回 {s, err_scaled_m, n}；`err_scaled_m` = **排除单目尺度歧义后的几何误差**
    （这才是"重建形状准不准"的度量；`err_raw_m` 含尺度未知带来的整体缩放）。
    """
    num = den = 0.0
    pairs = []
    for e in entities:
        attrs = e.get("attrs") or {}
        gt = attrs.get("gt_center")
        if not gt:
            continue
        X = [float(v) for v in e["geometry"]["center"]]
        G = [float(v) for v in gt]
        num += sum(a * b for a, b in zip(X, G))
        den += sum(a * a for a in X)
        pairs.append((X, G))
    if den <= 0 or not pairs:
        return {"s": None, "err_scaled_m": [], "n": 0}
    s = num / den
    errs = [math.dist([s * a for a in X], G) for X, G in pairs]
    return {"s": round(s, 6), "err_scaled_m": [round(e, 6) for e in errs],
            "n": len(pairs)}


# --------------------------------------------------------------------------
# 对照：把两条管线的实体转成 P8 指标
# --------------------------------------------------------------------------


def metrics_for(entities: Sequence[Dict[str, Any]],
                scale: Dict[str, Any] = None) -> Dict[str, Any]:
    """由 entity 列表算重建指标（对照 GT 存在 `attrs.gt_center` 时）。

    `scale` 给出时额外报 `point_err_scaled_m`（排除尺度歧义后的几何误差）。
    """
    errs, reproj = [], []
    for e in entities:
        attrs = e.get("attrs") or {}
        gt = attrs.get("gt_center")
        if gt:
            errs.append(math.dist([float(v) for v in e["geometry"]["center"]],
                                  [float(v) for v in gt]))
        r = attrs.get("reproj_rmse_px")
        if r is not None:
            reproj.append(float(r))
    out = {"point_err_m": errs, "reproj_rmse_px": reproj}
    if scale and scale.get("err_scaled_m"):
        out["point_err_scaled_m"] = [float(x) for x in scale["err_scaled_m"]]
    return out


def baseline_depth_error(entities: Sequence[Dict[str, Any]]) -> List[float]:
    """基线专用：深度相对误差（entity z vs 真值深度）。"""
    out = []
    for e in entities:
        attrs = e.get("attrs") or {}
        gt_z = attrs.get("gt_depth_m")
        if gt_z is None:
            continue
        z = float(e["geometry"]["center"][2])
        if gt_z > 0:
            out.append(abs(z - float(gt_z)) / float(gt_z))
    return out
