# -*- coding: utf-8 -*-
"""associate · 多视图关联（W4-2）。

把各视角的 P3 `vprim/1` 关联成 3D 实体，并写出 P4 `entity/1`。

三条硬纪律（都是从 issue 教训里来的）：
  1. **没有相机位姿就显式失败**——不许按帧号编造 `yaw=i*30°` 的假相机
     （lingshu #211：旧实现这样"三角化"，把同一棵树造成两棵，一棵贴在相机光心上）
  2. **同源观测不得互相关联**——同一视角的两条射线，最短距离恒为 0，
     不是"同一物体的两视角"，必须拒绝（lingshu #711 的同类教训）
  3. **不跨外观类别关联**——颜色/形状差别大的，默认不是同一物体
     （宁可漏关联，不可错关联：错关联会造出不存在的实体）

诚实边界：
  · 关联只用**外观类别 + 射线几何**，没有特征描述子/光度一致性
  · 尺度仍然自由（单目），尺度由 `scale.py` 的外部源决定
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import contracts as C
from ..reconstruct.geometry import (PinholeCamera, rays_from_camera,
                                    triangulate_rays)


class AssociateError(ValueError):
    """关联无法进行（缺位姿 / 输入不自洽）。"""


def appearance_key(category: str) -> str:
    """四段词里取**前两段**（颜色-形状）作为跨视角稳定的外观键。

    位置-大小两段随视角变化（透视、远近），不能用于跨视图匹配。
    """
    parts = str(category).split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else str(category)


def _bbox_center(bbox: Sequence[float]) -> Tuple[float, float]:
    return ((float(bbox[0]) + float(bbox[2])) / 2.0,
            (float(bbox[1]) + float(bbox[3])) / 2.0)


def _ray_distance(o1, d1, o2, d2) -> float:
    """两条射线的最短距离。平行时退化为点到直线距离。"""
    n = np.cross(d1, d2)
    nn = float(np.linalg.norm(n))
    w = o2 - o1
    if nn < 1e-9:
        v = w - np.dot(w, d1) * d1
        return float(np.linalg.norm(v))
    return abs(float(np.dot(w, n))) / nn


def _reproj_in_bbox(cam: PinholeCamera, X, bbox, tol_frac: float = 0.20) -> bool:
    """三角化点重投影后是否落在该 VPrim 的 bbox 内（留 `tol_frac` 容差）。

    这是把"几何上自洽"与"观测上对得上"绑在一起的最便宜判据：
    射线聚类只保证**射线彼此接近**，不保证**投影落回观测到的那个像**。
    混桶（把两个相近物体的射线连成一簇）只有这一步能识别。
    """
    r = cam.project(X)
    if r is None:
        return False
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    tol = tol_frac * max(w, h)
    return (x1 - tol <= r[0] <= x2 + tol) and (y1 - tol <= r[1] <= y2 + tol)


def _pair_ok(a: Dict[str, Any], b: Dict[str, Any],
             cams: Dict[str, PinholeCamera],
             merge_dist: float, reproj_tol_frac: float) -> bool:
    """两条跨视角射线**是否可能**指向同一个物：射线够近 + 三角化点在两相机前方。

    ★ 必须写清的局限（实测踩过）：
      **成对三角化后的「重投影落回 bbox」是恒真判据，毫无信息量。**
      因为两条射线就是从那两个像素发出的 ⇒ 三角化点投回原相机必然回到原像素。
      实测：`mover_z@cam0 × mover_x@cam1`（两个不同物体，射线距仅 0.05 m）
      也轻松通过"重投影在 bbox 内"。

      真正有消歧能力的是**第三条观测**：三方三角化后，第 3 条射线的投影才可能
      偏离它的 bbox。所以这里只用"可能"级判据做粗筛，消歧交给
      `_cluster_by_pairwise` 的团结构与下游时间连续性。

      2 视角下、且外观键无法区分时，关联**本质不适定**（每条射线都有多个候选）。
      这种簇会被标 `ambiguous=True`，不假装已确定。
    """
    if a["view"] == b["view"]:
        return False
    if _ray_distance(a["origin"], a["dir"],
                     b["origin"], b["dir"]) > merge_dist:
        return False
    tri = triangulate_rays([a["origin"], b["origin"]], [a["dir"], b["dir"]])
    if tri is None:
        return False
    X = tri["point"]
    # 三角化点必须在两相机前方（这条**有**信息量：错误配对常把交点推到相机背后）
    return (cams[a["view"]].project(X) is not None
            and cams[b["view"]].project(X) is not None)


def _cluster_by_pairwise(items: List[Dict[str, Any]],
                         cams: Dict[str, PinholeCamera],
                         merge_dist: float,
                         reproj_tol_frac: float) -> List[List[Dict[str, Any]]]:
    """成对验证 + 贪心团聚类（complete-linkage on a verified compatibility graph）。

    为什么不用"射线距离单链聚类"：单链会链式合并（A~B, B~C 但 A!~C），
    实测 cluster 场景 3 个同类物体被连成 1 簇，最终只出 2 个实体、位置偏 2.4 m。
    这里先把"两两是否真同物"算出来（含重投影验证），再取极大团——
    簇内任意两条都被验证过，链式合并不可能发生。
    """
    n = len(items)
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if _pair_ok(items[i], items[j], cams, merge_dist, reproj_tol_frac):
                adj[i][j] = adj[j][i] = True

    clusters: List[List[Dict[str, Any]]] = []
    free = set(range(n))
    while free:
        # 贪心最大团：从连通度最高的点开始，逐个加入与**簇内每个成员**都相容的点
        start = max(free, key=lambda i: sum(1 for j in free if adj[i][j]))
        group = [start]
        free.discard(start)
        changed = True
        while changed:
            changed = False
            for j in sorted(free):
                if all(adj[j][m] for m in group):
                    group.append(j)
                    free.discard(j)
                    changed = True
                    break
        if len(group) == 1:
            # 落单的观测：不是"一个物"，而是"没找到同物" → 不组实体
            continue
        cl = [items[k] for k in sorted(group)]
        # ★ ≥3 视角时才有多方验证的信息量：全体成员三角化后，
        #   每个视角的重投影都要落回自己的 bbox。2 视角时这一步恒真，跳过。
        if len({m["view"] for m in cl}) >= 3:
            tri = triangulate_rays([m["origin"] for m in cl],
                                   [m["dir"] for m in cl])
            if tri is not None:
                X = tri["point"]
                if not all(_reproj_in_bbox(cams[m["view"]], X, m["vprim"]["bbox"],
                                           reproj_tol_frac) for m in cl):
                    continue          # 多方验证不通过 ⇒ 整簇丢弃（宁可漏，不可错）
        clusters.append(cl)
    return clusters


def associate(vprims_by_view: Dict[str, List[Dict[str, Any]]],
              cameras: Dict[str, Dict[str, Any]],
              *, merge_dist: float = 1.5,
              min_views: int = 2,
              same_view_tol: float = 1e-6,
              reproj_tol_frac: float = 0.20,
              max_ray_rms_m: Optional[float] = None,
              environment_frac: Optional[float] = 0.20,
              ) -> Dict[str, Any]:
    """多视图 VPrim → 3D 实体（P4）。

    `vprims_by_view[view_id] = [vprim, ...]`；`cameras[view_id] = camera/1`。
    返回 {entities, groups, rejected, reason?}。

    `environment_frac`（默认 0.20）：`min(各视角 bbox 面积占比)` ≥ 此值的簇判为**环境**并丢弃。
    ★ 这是本模块唯一可靠的"背景/环境"判据，且它是**场景拓扑**判据而非面积启发式：
      环境 = **从所有视角看都占满画面**的那部分；一个真实物体再近，换个角度也会变小。
      实测（3 场景 × 2 后端）背景区域在各视角占比 0.449–0.546，真实物体 0.005–0.043，
      相差 10 倍以上。用 min（而不是 max/mean）是关键：只要有一个视角它变小，就说明是物体。
      设 None 可关闭（保留"不丢任何区域"的行为）。

    `max_ray_rms_m`（可选）：射线三角化残差上限。给了就丢弃超限的簇。
    ★ 这是**几何**判据，不是面积/颜色启发式：背景区域在各视角的 bbox 中心
      往往不落在同一个 3D 点上，三角化残差会明显偏大（实测 basic 场景
      背景 rms=0.296 m，真实物体 0.002–0.014 m，差约 20 倍）。
      **但它不是万能的**：occlude 场景里天空/地面两个区域的 rms 只有 0.000–0.0001
      （因为它们是平面、中心点高度一致），用这个阈值拦不住。
      默认 None（不启用），因为它救不了所有情况，不能假装是通用解。
    """
    if not vprims_by_view:
        raise AssociateError("associate: 没有任何视角的 VPrim")

    # ---- 纪律 1：位姿缺失即失败 ----
    missing = [vid for vid in vprims_by_view if vid not in cameras]
    if missing:
        return {"entities": [], "groups": [], "rejected": [],
                "failed": True,
                "reason": "no_camera_pose: 视角 %r 没有相机位姿，不做三角化" % (missing,)}
    cams: Dict[str, PinholeCamera] = {}
    for vid, cam in cameras.items():
        try:
            cams[vid] = PinholeCamera.from_p2(cam)
        except NotImplementedError as exc:
            return {"entities": [], "groups": [], "rejected": [],
                    "failed": True, "reason": "camera_unsupported: %s" % exc}

    # ---- 构造观测（射线 + 外观键）----
    obs: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for vid, vps in vprims_by_view.items():
        cam = cams[vid]
        for vp in vps:
            cu, cv = _bbox_center(vp["bbox"])
            ray = rays_from_camera(cam, (cu, cv))
            if ray is None:
                rejected.append({"view": vid, "eid": vp.get("eid"),
                                 "reason": "射线退化"})
                continue
            obs.append({"view": vid, "vprim": vp, "origin": ray[0],
                        "dir": ray[1], "key": appearance_key(vp["category"]),
                        "uv": (cu, cv)})

    # ---- 按外观键分组，组内做"射线聚类" ----
    groups: List[Dict[str, Any]] = []
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for o in obs:
        by_key.setdefault(o["key"], []).append(o)

    for key, items in by_key.items():
        clusters = _cluster_by_pairwise(items, cams, merge_dist, reproj_tol_frac)

        for cl in clusters:
            if len(cl) < min_views:
                continue
            tri = triangulate_rays([m["origin"] for m in cl],
                                   [m["dir"] for m in cl])
            if tri is None:
                rejected.append({"key": key, "reason": "三角化退化（射线平行/共面）",
                                 "views": [m["view"] for m in cl]})
                continue
            X = [float(v) for v in tri["point"]]
            # 三角化点必须在**全部**参与相机前方
            depth_pos = True
            for m in cl:
                if cams[m["view"]].project(X) is None:
                    depth_pos = False
                    break
            if not depth_pos:
                rejected.append({"key": key, "reason": "三角化点落在某相机后方",
                                 "views": [m["view"] for m in cl]})
                continue
            # ★ 重投影一致性：三角化点投回每个视角，必须落在该 VPrim 的 bbox 内。
            #   射线聚类只保证"射线彼此近"，这一步保证"确实对应同一个像"。
            bad = [m["view"] for m in cl
                   if not _reproj_in_bbox(cams[m["view"]], X, m["vprim"]["bbox"],
                                          reproj_tol_frac)]
            if bad:
                rejected.append({"key": key,
                                 "reason": "重投影落在观测 bbox 外（混桶，%d 个视角不符）"
                                           % len(bad),
                                 "views": [m["view"] for m in cl], "bad_views": bad})
                continue
            # ★ 环境判据：所有视角都占满画面 ⇒ 是环境，不是物体
            if environment_frac is not None:
                fracs = []
                for mem in cl:
                    bx = mem["vprim"]["bbox"]
                    cam_doc = cameras[mem["view"]]
                    size = (cam_doc.get("intrinsics") or {}).get("image_size") or [800.0, 600.0]
                    area = max(1.0, float(size[0]) * float(size[1]))
                    fracs.append(((bx[2] - bx[0]) * (bx[3] - bx[1])) / area)
                if fracs and min(fracs) >= environment_frac:
                    rejected.append({"key": key,
                                     "reason": "各视角 bbox 占比均 ≥ %.2f（占满画面 ⇒ 环境，非物体）"
                                               % environment_frac,
                                     "views": [g["view"] for g in cl],
                                     "min_view_frac": round(min(fracs), 4)})
                    continue
            rms = float(tri["rms"])
            if max_ray_rms_m is not None and rms > max_ray_rms_m:
                rejected.append({"key": key,
                                 "reason": "三角化残差 %.3f m 超上限 %.3f m（几何不自洽）"
                                           % (rms, max_ray_rms_m),
                                 "views": [g["view"] for g in cl]})
                continue
            n_distinct_views = len(set(g["view"] for g in cl))
            groups.append({
                "key": key, "members": cl, "point": X,
                "rms_m": round(tri["rms"], 6),
                "views": [m["view"] for m in cl],
                "mean_conf": round(float(np.mean([m["vprim"]["confidence"]
                                                  for m in cl])), 4),
                # 2 视角 = 无法用第三方消歧，位置可能是"错误配对的交点"
                "ambiguous": n_distinct_views < 3,
            })

    # ---- 转成 P4 entity ----
    entities: List[Dict[str, Any]] = []
    for g in groups:
        n_views = len(g["views"])
        # 分级：2 视图 = weak；≥3 视图 = strong（不伪造 stable：stable 需要跨时间一致）
        level = "strong" if n_views >= 3 else "weak"
        prov = [{"view": m["view"],
                 "frame": m["vprim"].get("frame_id"),
                 "tool": m["vprim"].get("source"),
                 "tick": m["vprim"].get("tick")} for m in g["members"]]
        ent = {
            "schema": C.SCHEMA_ENT,
            "eid": "e_assoc_" + str(hash((g["key"], g["views"][0],
                                          round(g["point"][0], 2))) % 10 ** 10),
            "category": g["key"],
            "geometry": {"center": [round(v, 6) for v in g["point"]],
                         "size": [0.5, 0.5, 0.5],
                         "rot": [0.0, 0.0, 0.0], "shape": "box"},
            "appearance": {},
            "evidence": {
                "kind": "observed",          # 有真实观测（VPrim）+ 多视图几何
                "confidence": g["mean_conf"],
                "provenance": prov,
                "prior_source": None,
                "verification": level,
                "credibility": {"visual": g["mean_conf"],
                                "geometry": round(1.0 / (1.0 + g["rms_m"]), 4)},
            },
            "time": {"first_seen": 0, "last_seen": 0, "observed_tick": 0},
            "attrs": {"n_views": n_views, "ray_rms_m": g["rms_m"],
                      "assoc_key": g["key"]},
        }
        entities.append(C.validate_entity(ent))

    return {"entities": entities, "groups": groups, "rejected": rejected,
            "failed": False,
            "stats": {"n_vprim": len(obs), "n_groups": len(groups),
                      "n_entities": len(entities), "n_rejected": len(rejected)}}
