# -*- coding: utf-8 -*-
"""sfm · N 视图增量式 SfM 重建引擎（特征轨迹 + 三视图联合初始化 + 增量 PnP + Schur BA）

★ 管线（纯白箱 numpy，不改既有模块）
  1. `build_feature_tracks`：每帧只提一次 Harris + HOG 描述子，跨邻近窗口（window=2）
     双向匹配并由并查集组装为无冲突的跨帧特征轨迹；
  2. 前三帧由 `joint_init_three_view` 确立精确参考系与初始 3D 地标；
  3. 后续帧增量式用 `pnp_ransac_with_rotations`（含运动旋转外推 + 邻帧旋转先验）定位，
     随后增量三角化新共视轨迹；
  4. 全局 `sparse_bundle_adjust`（解析雅可比 + Schur 补）联合精化所有相机与 3D 点，
     剔除重投影离群观测后再精化一次；
  5. `sfm_to_worldstate` 将重建相机与 3D 点桥接到 `WorldState`（P5 契约）。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import features as F
from .bundle import triangulate_dlt
from .geometry import PinholeCamera
from .robust_pose import robust_pair
from .sparse_ba import sparse_bundle_adjust
from .three_view_init import joint_init_three_view, pnp_ransac_with_rotations

Array = np.ndarray


class SfMError(ValueError):
    """输入或参数非法。"""


def build_feature_tracks(
    images: Sequence[Array],
    *,
    undistort_fn: Optional[Callable[[Array], Array]] = None,
    max_features: int = 2500,
    ratio: float = 0.85,
    descriptor: str = "hog",
    radius: int = 8,
    blur_sigma: float = 0.0,
    window: int = 2,
    min_track_len: int = 2,
) -> Dict[str, Any]:
    """从 N 帧图像提取特征并构建跨帧无冲突特征轨迹。"""
    n_views = len(images)
    if n_views < 2:
        raise SfMError("build_feature_tracks: 至少需要 2 帧")

    kps: List[Array] = []
    descs: List[Array] = []
    for img in images:
        pts = F.detect_corners(img, max_n=max_features)
        d = F.describe(img, pts, kind=descriptor, radius=radius, blur_sigma=blur_sigma)
        if undistort_fn is not None and len(pts) > 0:
            pts = np.asarray(undistort_fn(pts), dtype=np.float64)
        kps.append(np.asarray(pts, dtype=np.float64))
        descs.append(np.asarray(d, dtype=np.float64))

    # 并查集节点编码为 (view_idx, pt_idx)
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def find(x: Tuple[int, int]) -> Tuple[int, int]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n_views):
        if len(descs[i]) == 0:
            continue
        for j in range(i + 1, min(n_views, i + 1 + int(window))):
            if len(descs[j]) == 0:
                continue
            matches = F.match_descriptors(descs[i], descs[j], ratio=ratio, max_matches=1500)
            for idx_a, idx_b in zip(matches["idx1"], matches["idx2"]):
                na = (i, int(idx_a))
                nb = (j, int(idx_b))
                parent.setdefault(na, na)
                parent.setdefault(nb, nb)
                union(na, nb)

    groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)

    tracks: List[Dict[int, Array]] = []
    n_conflicts = 0
    for nodes in groups.values():
        by_view: Dict[int, List[int]] = {}
        for v, p in nodes:
            by_view.setdefault(v, []).append(p)
        # 剔除同一视图含多个角点的冲突轨迹，保证几何一致
        clean: Dict[int, Array] = {}
        has_conflict = False
        for v, p_list in by_view.items():
            if len(p_list) > 1:
                has_conflict = True
                break
            clean[v] = kps[v][p_list[0]]
        if has_conflict:
            n_conflicts += 1
            continue
        if len(clean) >= int(min_track_len):
            tracks.append(clean)

    return {
        "n_views": n_views,
        "n_tracks": len(tracks),
        "n_conflicts_dropped": n_conflicts,
        "tracks": tracks,
        "keypoints": kps,
    }


def _triangulate_track(
    track: Dict[int, Array],
    cams: Dict[int, PinholeCamera],
    *,
    max_reproj_px: float = 3.5,
) -> Optional[Array]:
    views = [v for v in track if v in cams]
    if len(views) < 2:
        return None
    X = triangulate_dlt([cams[v] for v in views], [track[v] for v in views])
    if X is None or not np.isfinite(X).all():
        return None
    for v in views:
        proj = cams[v].project(X)
        if proj is None or proj[2] <= 0.05:
            return None
        err = float(np.hypot(proj[0] - track[v][0], proj[1] - track[v][1]))
        if err > max_reproj_px:
            return None
    return X


def reconstruct_sequence(
    images: Sequence[Array],
    K: Array,
    *,
    undistort_fn: Optional[Callable[[Array], Array]] = None,
    image_size: Optional[Sequence[float]] = None,
    max_features: int = 2500,
    ratio: float = 0.85,
    descriptor: str = "hog",
    radius: int = 8,
    blur_sigma: float = 0.0,
    ba_iters: int = 35,
    seed: int = 0,
) -> Dict[str, Any]:
    """对 N 帧图像序列执行完整增量式 SfM + Schur 补稀疏 BA（N >= 3）。"""
    n_views = len(images)
    if n_views < 3:
        raise SfMError("reconstruct_sequence: 至少需要 3 帧")
    h, w = images[0].shape[:2]
    img_sz = (float(w), float(h)) if image_size is None else (float(image_size[0]), float(image_size[1]))
    K = np.asarray(K, dtype=np.float64)

    ft = build_feature_tracks(
        images,
        undistort_fn=undistort_fn,
        max_features=max_features,
        ratio=ratio,
        descriptor=descriptor,
        radius=radius,
        blur_sigma=blur_sigma,
        window=2,
        min_track_len=2,
    )
    tracks: List[Dict[int, Array]] = ft["tracks"]

    # 1. 自适应选择最佳连续三元组 (v0, v0+1, v0+2) 做联合初始化
    win_cands: List[Tuple[int, int, List[int]]] = []
    for i in range(n_views - 2):
        tri_idx = [tid for tid, tr in enumerate(tracks)
                   if i in tr and (i + 1) in tr and (i + 2) in tr]
        if len(tri_idx) >= 8:
            win_cands.append((len(tri_idx), i, tri_idx))
    win_cands.sort(key=lambda item: item[0], reverse=True)
    if not win_cands:
        return {"ok": False, "reason": "任意连续三帧共同轨迹均不足 8", "tracks": ft}
    # 若起点 (0, 1, 2) 共同点已很充足（>= 80），优先从端头起步以减少向左外推累积误差
    for idx_w, (cnt_w, i_w, _tr_w) in enumerate(win_cands):
        if i_w == 0 and cnt_w >= 80:
            win_cands.insert(0, win_cands.pop(idx_w))
            break

    init3: Optional[Dict[str, Any]] = None
    init_start = 0
    last_init_reason = "三视图联合初始化失败"
    for _cnt, i, tri_idx in win_cands:
        p0 = np.asarray([tracks[tid][i] for tid in tri_idx], dtype=np.float64)
        p1 = np.asarray([tracks[tid][i + 1] for tid in tri_idx], dtype=np.float64)
        p2 = np.asarray([tracks[tid][i + 2] for tid in tri_idx], dtype=np.float64)
        cand = joint_init_three_view(p0, p1, p2, K, image_size=img_sz, seed=seed)
        if cand.get("ok"):
            init3 = cand
            init_start = i
            break
        last_init_reason = str(cand.get("reason", last_init_reason))

    if init3 is None:
        return {"ok": False, "reason": "三视图联合初始化失败：%s" % last_init_reason, "tracks": ft}

    poses: Dict[int, Tuple[Array, Array]] = {
        init_start: (np.eye(3), np.zeros(3)),
        init_start + 1: (np.asarray(init3["R2"], float), np.asarray(init3["t2"], float)),
        init_start + 2: (np.asarray(init3["R3"], float), np.asarray(init3["t3"], float)),
    }
    cams: Dict[int, PinholeCamera] = {
        v: PinholeCamera(K=K, R=R, t=t, image_size=img_sz)
        for v, (R, t) in poses.items()
    }

    # 2. 三角化初始三帧覆盖到的所有轨迹
    landmarks: Dict[int, Array] = {}
    for tid, tr in enumerate(tracks):
        X = _triangulate_track(tr, cams, max_reproj_px=4.0)
        if X is not None:
            landmarks[tid] = X

    # 3. 双向增量注册（向右 init_start+3..N-1，再向左 init_start-1..0）
    failed_views: Dict[int, str] = {}

    def _register_view(v: int, step_dir: int) -> None:
        obs_tids = [tid for tid, X in landmarks.items() if v in tracks[tid]]
        if len(obs_tids) < 6:
            failed_views[v] = "可用 3D-2D 对应点不足（%d < 6）" % len(obs_tids)
            return
        Xw = np.asarray([landmarks[tid] for tid in obs_tids], dtype=np.float64)
        uv = np.asarray([tracks[tid][v] for tid in obs_tids], dtype=np.float64)

        v1 = v - step_dir
        v2 = v - 2 * step_dir
        R_cands: List[Array] = []
        if v1 in poses:
            R_prev = poses[v1][0]
            R_cands.append(R_prev)
            if v2 in poses:
                dR = R_prev @ poses[v2][0].T
                R_cands.append(dR @ R_prev)
            if len(obs_tids) < 40:
                pair_tids = [tid for tid, tr in enumerate(tracks) if v1 in tr and v in tr]
                if len(pair_tids) >= 8:
                    pa = np.asarray([tracks[tid][v1] for tid in pair_tids], float)
                    pb = np.asarray([tracks[tid][v] for tid in pair_tids], float)
                    rp = robust_pair(pa, pb, K, image_size=img_sz, iters=1000, rounds=1, seed=seed + v)
                    if rp.get("ok"):
                        R_cands.append(np.asarray(rp["R"], float) @ R_prev)

        pnp = pnp_ransac_with_rotations(Xw, uv, K, R_cands, iters=300, seed=seed + v)
        if not pnp.get("ok") or int(pnp.get("n_inliers", 0)) < 12:
            failed_views[v] = str(pnp.get("reason", "PnP 内点不足（< 12）"))
            return

        Rv = np.asarray(pnp["R"], float)
        tv = np.asarray(pnp["t"], float)
        poses[v] = (Rv, tv)
        cams[v] = PinholeCamera(K=K, R=Rv, t=tv, image_size=img_sz)
        for tid, tr in enumerate(tracks):
            if tid in landmarks or v not in tr:
                continue
            X = _triangulate_track(tr, cams, max_reproj_px=3.5)
            if X is not None:
                landmarks[tid] = X

    for v in range(init_start + 3, n_views):
        _register_view(v, +1)
    for v in range(init_start - 1, -1, -1):
        _register_view(v, -1)

    reg_views = sorted(poses.keys())
    if len(reg_views) < 3 or len(landmarks) < 8:
        return {"ok": False, "reason": "已注册视角或 3D 点不足", "registered_views": reg_views}

    # 4. 全局 Schur 补稀疏 BA（先优化一次，剔除 >3.0px 离群观测后再优化）
    view_to_cam = {v: i for i, v in enumerate(reg_views)}
    lm_tids = sorted(landmarks.keys())
    tid_to_pt = {tid: j for j, tid in enumerate(lm_tids)}

    Rs_in = [poses[v][0] for v in reg_views]
    ts_in = [poses[v][1] for v in reg_views]
    Xs_in = np.asarray([landmarks[tid] for tid in lm_tids], dtype=np.float64)

    obs_cam, obs_pt, obs_uv = [], [], []
    for tid in lm_tids:
        pi = tid_to_pt[tid]
        for v, pt2d in tracks[tid].items():
            if v in view_to_cam:
                obs_cam.append(view_to_cam[v])
                obs_pt.append(pi)
                obs_uv.append(pt2d)
    obs_uv_arr = np.asarray(obs_uv, dtype=np.float64)

    ba1 = sparse_bundle_adjust(K, Rs_in, ts_in, Xs_in, obs_cam, obs_pt, obs_uv_arr,
                               huber_px=2.5, iters=ba_iters)
    if not ba1.get("ok"):
        return {"ok": False, "reason": "全局稀疏 BA 失败：%s" % ba1.get("reason")}

    # 剔除重投影 >3.0 px 的观测后二次精化
    Rs_mid, ts_mid, Xs_mid = ba1["Rs"], ba1["ts"], ba1["points_3d"]
    cams_mid = [PinholeCamera(K=K, R=R, t=t, image_size=img_sz) for R, t in zip(Rs_mid, ts_mid)]
    keep_obs = []
    pt_obs_count: Dict[int, int] = {}
    for k in range(len(obs_uv_arr)):
        ci, pi = obs_cam[k], obs_pt[k]
        proj = cams_mid[ci].project(Xs_mid[pi])
        if proj is not None and proj[2] > 0.05:
            if float(np.hypot(proj[0] - obs_uv_arr[k, 0], proj[1] - obs_uv_arr[k, 1])) <= 3.0:
                keep_obs.append(k)
                pt_obs_count[pi] = pt_obs_count.get(pi, 0) + 1

    # 仅保留至少有 2 个有效观测的 3D 点
    kept_pts = sorted(pi for pi, cnt in pt_obs_count.items() if cnt >= 2)
    old_to_new_pt = {old: new for new, old in enumerate(kept_pts)}
    f_cam, f_pt, f_uv = [], [], []
    for k in keep_obs:
        pi = obs_pt[k]
        if pi in old_to_new_pt:
            f_cam.append(obs_cam[k])
            f_pt.append(old_to_new_pt[pi])
            f_uv.append(obs_uv_arr[k])

    if len(kept_pts) >= 8 and len(f_uv) >= 16:
        Xs_sub = Xs_mid[kept_pts]
        ba2 = sparse_bundle_adjust(K, Rs_mid, ts_mid, Xs_sub, f_cam, f_pt,
                                   np.asarray(f_uv, float), huber_px=2.0, iters=ba_iters)
        if ba2.get("ok") and ba2.get("accepted", True):
            Rs_final, ts_final, Xs_final = ba2["Rs"], ba2["ts"], ba2["points_3d"]
            med_px, rms_px = ba2["median_err_px"], ba2["rms_err_px"]
        else:
            Rs_final, ts_final, Xs_final = Rs_mid, ts_mid, Xs_mid
            med_px, rms_px = ba1["median_err_px"], ba1["rms_err_px"]
    else:
        Rs_final, ts_final, Xs_final = Rs_mid, ts_mid, Xs_mid
        med_px, rms_px = ba1["median_err_px"], ba1["rms_err_px"]

    final_poses = {v: (Rs_final[i], ts_final[i]) for i, v in enumerate(reg_views)}
    centers = np.asarray([-R.T @ t for R, t in zip(Rs_final, ts_final)], dtype=np.float64)
    return {
        "ok": True,
        "n_views_total": n_views,
        "registered_views": reg_views,
        "failed_views": failed_views,
        "poses": final_poses,
        "camera_centers": centers,
        "points_3d": Xs_final,
        "n_points": int(len(Xs_final)),
        "median_err_px": med_px,
        "rms_err_px": rms_px,
        "init3": init3,
    }


def sfm_to_worldstate(
    sfm_res: Dict[str, Any],
    K: Array,
    image_size: Sequence[float],
    *,
    tick: int = 0,
    max_landmarks: int = 200,
    images: Optional[Sequence[Array]] = None,
    lift_entities: bool = False,
) -> Any:
    """将 SfM 重建结果写入 WorldState（P5 契约适配器）。"""
    from .. import contracts as C
    from ..worldstate import WorldState
    from .entity_lift import lift_entities_from_sfm, populate_worldstate_entities

    if not sfm_res.get("ok"):
        raise SfMError("sfm_to_worldstate: SfM 未成功（%s）" % sfm_res.get("reason"))
    ws = WorldState(tick=tick)
    K = np.asarray(K, float)
    intr = {
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "image_size": [float(image_size[0]), float(image_size[1])],
    }
    for v, (R, t) in sorted(sfm_res["poses"].items()):
        eye = (-np.asarray(R, float).T @ np.asarray(t, float)).tolist()
        ws.add_camera(
            "cam_%d" % v,
            {
                "schema": C.SCHEMA_CAM,
                "pose_source": "estimated",
                "residual_px": float(sfm_res.get("rms_err_px", 0.0)),
                "intrinsics": intr,
                "extrinsics": {"eye": eye},
                "basis": np.asarray(R, float).tolist(),
                "coordinate_frame": "ref_camera",
            },
        )
    if lift_entities:
        lifted = lift_entities_from_sfm(sfm_res, K, image_size, images=images)
        if lifted.get("n_entities", 0) > 0:
            populate_worldstate_entities(ws, lifted, tick=tick)
            return ws
    pts = np.asarray(sfm_res["points_3d"], float)
    step = max(1, len(pts) // max(1, int(max_landmarks)))
    for i, p in enumerate(pts[::step]):
        ws.add(
            "landmark",
            (float(p[0]), float(p[1]), float(p[2])),
            (0.05, 0.05, 0.05),
            eid="lm_%d" % i,
            kind="inferred",
            confidence=0.8,
            provenance=[{"view_id": "cam_%d" % v, "method": "sfm"}
                        for v in sorted(sfm_res["poses"].keys())[:2]],
            observed_tick=tick,
        )
    return ws
