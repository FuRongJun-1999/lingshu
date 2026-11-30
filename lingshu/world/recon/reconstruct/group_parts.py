# -*- coding: utf-8 -*-
"""group_parts · 跨帧部件归组（解决「部件 vs 物体」粒度不一致）。

为什么必须跨帧、而不能单帧合并（v0.10 已试过单帧，失败）：
  · 同一物体的部件在**颜色上可以差很多**（黑轮胎 vs 银车身，差 100+）；
  · 在**几何上**，同帧 bbox 相邻的既可能是同一物体的部件，也可能是两个不同物体；
  · 单帧里没有足够信息区分这两者。

跨帧提供了新信息：**刚体运动一致性**。
  同一物体的两个部件，其 3D 位置之差随时间**近似恒定**；
  不同物体的相对位置一般会变（各自速度不同）。

判据：
  rel_std(A,B) = std over 共同 tick of ( pos_A(t) - pos_B(t) )
  若 rel_std <= tol 且共同 tick 数 >= min_common ⇒ 视为同一物体

诚实边界：
  · 只对**刚体**成立；柔性物体（人、旗子）会被拆错；
  · 两个物体若**完全同步同速**运动（并列行驶的车），会被误并 —— 这是不可分辨的；
  · 需要足够共同观测 tick（>=3），短轨迹无法判定。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


class GroupError(ValueError):
    """输入不自洽。"""


def _points_by_tick(track: Dict[str, Any]) -> Dict[int, Tuple[float, float, float]]:
    return {int(p["tick"]): tuple(float(v) for v in p["center"])
            for p in track.get("points") or []}


def relative_motion_std(a: Dict[str, Any], b: Dict[str, Any], *,
                        min_common: int = 3) -> Optional[Dict[str, Any]]:
    """两条轨迹的相对位移标准差。

    返回 {std_m, n_common, mean_offset} 或 None（共同观测不足）。

    `mean_offset` = pos(a) − pos(b) 的均值（**符号约定：前者减后者**）。
    """
    pa, pb = _points_by_tick(a), _points_by_tick(b)
    common = sorted(set(pa) & set(pb))
    if len(common) < min_common:
        return None
    ds = np.array([[pa[t][i] - pb[t][i] for i in range(3)] for t in common],
                  dtype=float)
    mean = ds.mean(axis=0)
    dev = ds - mean
    std = float(np.sqrt((dev ** 2).sum(axis=1).mean()))
    return {"std_m": round(std, 6), "n_common": len(common),
            "mean_offset": [round(float(v), 6) for v in mean]}


def group_by_motion(tracks: Sequence[Dict[str, Any]], *,
                    rel_std_tol_m: float = 0.08,
                    min_common: int = 3,
                    max_rounds: int = 200) -> Dict[str, Any]:
    """按运动一致性把部件轨迹归组为物体轨迹。

    返回 {groups: [{tid_group, member_tids, points:[{tick,center}], ...}],
          rejected_pairs: [...], stats: {...}}
    """
    if not tracks:
        raise GroupError("group_by_motion: 没有轨迹")
    n = len(tracks)
    for i, t in enumerate(tracks):
        if not t.get("points"):
            raise GroupError("group_by_motion: 第 %d 条轨迹没有点" % i)

    # 两两测相对运动
    pairs = {}
    for i in range(n):
        for j in range(i + 1, n):
            r = relative_motion_std(tracks[i], tracks[j], min_common=min_common)
            if r is None:
                continue
            pairs[(i, j)] = r

    # 贪心合并：按 rel_std 从小到大，合并到"团"（簇内两两都通过）
    order = sorted(pairs.items(), key=lambda kv: kv[1]["std_m"])
    cluster_of = list(range(n))
    members: Dict[int, List[int]] = {i: [i] for i in range(n)}
    rejected = []
    for (i, j), r in order:
        ci, cj = cluster_of[i], cluster_of[j]
        if ci == cj:
            continue
        if r["std_m"] > rel_std_tol_m:
            rejected.append({"a": i, "b": j, "std_m": r["std_m"],
                             "reason": "相对运动不一致（std %.3f > %.3f）"
                                       % (r["std_m"], rel_std_tol_m)})
            continue
        # 团结构：新簇内任意两条必须都通过
        ok = True
        for x in members[ci]:
            for y in members[cj]:
                key = (min(x, y), max(x, y))
                rr = pairs.get(key)
                if rr is None or rr["std_m"] > rel_std_tol_m:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            rejected.append({"a": i, "b": j, "std_m": r["std_m"],
                             "reason": "合并后团内其他部件相对运动不一致"})
            continue
        keep, drop = min(ci, cj), max(ci, cj)
        members[keep].extend(members.pop(drop))
        for m in members[keep]:
            cluster_of[m] = keep

    # 生成物体轨迹：每个 tick 取成员位置的**中位数**（抗单部件误差）
    groups = []
    for root, mem in sorted(members.items()):
        by_tick: Dict[int, List[Tuple[float, float, float]]] = {}
        for m in mem:
            for t, c in _points_by_tick(tracks[m]).items():
                by_tick.setdefault(t, []).append(c)
        pts = []
        for t in sorted(by_tick):
            arr = np.array(by_tick[t], dtype=float)
            med = np.median(arr, axis=0)
            pts.append({"tick": t, "center": [round(float(v), 6) for v in med]})
        groups.append({
            # `tid` 与 track.py 的输出契约保持一致，便于直接复用 match_tracks_to_gt
            "tid": root,
            "tid_group": root,
            "member_tids": [tracks[m].get("tid", m) for m in mem],
            "n_parts": len(mem),
            "points": pts,
            "lost_after": None if pts else None,
        })
    return {"groups": groups, "rejected_pairs": rejected[:50],
            "stats": {"n_tracks_in": n, "n_groups": len(groups),
                      "n_pairs_tested": len(pairs),
                      "n_pairs_rejected": len(rejected)}}


def group_report(groups: Dict[str, Any], gt_object_count: int) -> Dict[str, Any]:
    """归组效果：分组数 vs GT 物体数、平均部件数。"""
    gs = groups["groups"]
    return {"n_groups": len(gs), "n_gt": gt_object_count,
            "exact": len(gs) == gt_object_count,
            "mean_parts": round(float(np.mean([g["n_parts"] for g in gs])), 2) if gs else None,
            "max_parts": max([g["n_parts"] for g in gs], default=0)}
