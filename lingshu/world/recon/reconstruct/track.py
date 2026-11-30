# -*- coding: utf-8 -*-
"""track · 多帧轨迹重建（W7-1）。

把逐帧关联出的 3D 实体串成轨迹，并给出 ADE / FDE。

三条纪律：
  1. **跨帧不得只靠 eid**——每帧的实体是独立关联出来的，eid 由几何决定，
     同一物体在不同帧会得到不同 eid（`associate` 用位置哈希）。
     必须以**外观键 + 几何近邻**为主，eid 只在同帧内去重。
  2. **速度门而非固定门**——快速物体一 tick 走 0.18 m，用 0.5 m 固定门会断链；
     用"上一帧速度外推 + 容差"做门，并在丢失时逐帧放大门（而不无限放大）。
  3. **断链要显式记录**——`lost_after` 写清轨迹在哪一 tick 断掉、为什么。
     静默丢轨迹会让 ADE 看起来更好（因为只统计活下来的点）。

指标口径（对齐 `eval_recon.trajectory_errors`）：
  · ADE = 所有 (tick, 点) 对的平均距离
  · FDE = 每条轨迹**最后一点**的距离（先按轨迹平均，再报整体）
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..reconstruct.associate import appearance_key


class TrackError(ValueError):
    """轨迹输入不自洽。"""


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.dist([float(v) for v in a], [float(v) for v in b])


class _Track:
    __slots__ = ("tid", "key", "points", "vel", "lost_after", "lost_reason",
                 "_deltas")

    def __init__(self, tid: int, key: str, tick: int,
                 center: Sequence[float]) -> None:
        self.tid = tid
        self.key = key
        self.points: List[Tuple[int, Tuple[float, float, float]]] = [
            (int(tick), tuple(float(v) for v in center))]
        self.vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._deltas: List[Tuple[float, float, float]] = []
        self.lost_after: Optional[int] = None
        self.lost_reason: Optional[str] = None

    @property
    def last_tick(self) -> int:
        return self.points[-1][0]

    @property
    def last_point(self) -> Tuple[float, float, float]:
        return self.points[-1][1]

    def predict(self, tick: int) -> Tuple[float, float, float]:
        dt = tick - self.last_tick
        p = self.last_point
        return (p[0] + self.vel[0] * dt,
                p[1] + self.vel[1] * dt,
                p[2] + self.vel[2] * dt)

    def extend(self, tick: int, center: Sequence[float]) -> None:
        c = tuple(float(v) for v in center)
        dt = tick - self.last_tick
        if dt > 0:
            p = self.last_point
            raw = tuple((c[i] - p[i]) / dt for i in range(3))
            # ★ 稳健速度：取最近若干段差分的**中位数**。
            #   单帧差分被三角化噪声主导（实测 z 抖动 0.25 m/tick，而真实运动只有 0.05 m/tick）。
            #   用单帧差分算"速度"，会把噪声当运动，进而被下面的上限判据误判为超速。
            self._deltas.append(raw)
            if len(self._deltas) > 3:
                self._deltas.pop(0)
            self.vel = tuple(
                float(np.median([d[i] for d in self._deltas])) for i in range(3))
        self.points.append((int(tick), c))
        self.lost_after = None
        self.lost_reason = None


def build_tracks(frames: Sequence[Tuple[int, Sequence[Dict[str, Any]]]], *,
                  gate_m: float = 1.2,
                  vel_gate_m: float = 0.6,
                  max_lost_ticks: int = 3,
                  max_step_ratio: Optional[float] = None,
                  tick_hz: float = 30.0,
                  ) -> Dict[str, Any]:
    """逐帧实体 → 轨迹。

    `frames[i] = (tick, [entity, ...])`，实体需含 `geometry.center` 与 `category`。

    返回 {tracks:[{tid,key,points:[{tick,center}],lost_after,lost_reason}],
          stats:{n_tracks, n_points, n_lost, n_new}}
    """
    if not frames:
        raise TrackError("build_tracks: 没有任何帧")
    ticks = [int(t) for t, _ in frames]
    if ticks != sorted(ticks):
        raise TrackError("build_tracks: 帧必须按 tick 升序，得到 %r" % (ticks,))

    tracks: List[_Track] = []
    active: List[_Track] = []
    next_id = 0
    n_new = 0

    for tick, ents in frames:
        # 1) 清理超期丢失的轨迹（不再参与关联，但保留在 tracks 里）
        still = []
        for tr in active:
            if tr.lost_after is not None and tick - tr.lost_after > max_lost_ticks:
                continue
            still.append(tr)
        active = still

        # 2) 对每个实体找最佳轨迹（外观键相同 + 门内最近）
        used = set()
        pending: List[Tuple[float, int, _Track]] = []
        for ei, ent in enumerate(ents):
            key = appearance_key(ent.get("category", ""))
            center = (ent.get("geometry") or {}).get("center")
            if center is None:
                continue
            for tr in active:
                if tr.tid in used:
                    continue
                if tr.key != key:
                    continue
                pred = tr.predict(tick)
                d = _dist(pred, center)
                gap = tick - tr.last_tick
                # ★ 速度门：`gate_m + vel_gate_m × max(1, gap)`
                #   gap=1 时门仍是 gate+vel_gate——因为**物体第一次移动时速度还未知**
                #   （`tr.vel` 初始为 0，预测等于上一帧位置）。若写成 gap-1，
                #   首帧跳变必被拒 ⇒ 每个移动物体都会在第二个 tick 断链（实测 0.5 m/tick 时 n_tracks=2）。
                allowed = gate_m + vel_gate_m * max(1, gap)
                allowed = min(allowed, gate_m + vel_gate_m * max_lost_ticks)
                if d <= allowed:
                    pending.append((d, ei, tr))
        pending.sort(key=lambda x: x[0])
        matched_ent: Dict[int, _Track] = {}
        for d, ei, tr in pending:
            if ei in matched_ent or tr.tid in used:
                continue
            matched_ent[ei] = tr
            used.add(tr.tid)

        # 3) 更新/新建
        for ei, ent in enumerate(ents):
            center = (ent.get("geometry") or {}).get("center")
            if center is None:
                continue
            if ei in matched_ent:
                tr = matched_ent[ei]
                # ★ 速度合理性（v0.13 从"米制速度上限"改为**无量纲单步位移上限**）：
                #   ① 单目尺度自由时，"m/s" 没有意义 —— 同一个物理运动在任意缩放的
                #      重建里速度值可以任意大。旧实现用 speed_cap_mps=5.0，
                #      实测把 z 抖动 0.25 m/tick（≈7.5 m/s）当成超速，
                #      导致红物体的轨迹被切成 [0,1] / [2..6] / [7] 三段。
                #   ② 改用"单步位移 / 门限"这个无量纲比值：与尺度无关。
                #   ③ **但默认关闭（None）**——因为它其实是冗余的：
                #      门限本身已经把单步位移限到 gate+vel_gate；
                #      只有当 max_step_ratio < 1 + vel_gate/gate 时本判据才可能先触发，
                #      默认 gate=1.2 / vel_gate=0.6 时该阈值是 1.5，
                #      取 2.0 则永远轮不到它（实测确实从未触发）。
                #      保留参数是为了让调用方在"门限放得很宽、想额外卡跳变"时显式启用。
                step = math.dist(tr.vel, (0.0, 0.0, 0.0))
                if (max_step_ratio is not None
                        and step > max_step_ratio * gate_m):
                    if tr.lost_after is None:
                        tr.lost_after = tick
                        tr.lost_reason = ("单步位移 %.3f 超上限 %.3f（= %.1f×门限，关联不可信，断链）"
                                          % (step, max_step_ratio * gate_m,
                                             step / max(gate_m, 1e-9)))
                    tr = _Track(next_id, appearance_key(ent.get("category", "")),
                                tick, center)
                    next_id += 1
                    n_new += 1
                    tracks.append(tr)
                    active.append(tr)
                    used.add(tr.tid)
                else:
                    tr.extend(tick, center)
            else:
                tr = _Track(next_id, appearance_key(ent.get("category", "")),
                            tick, center)
                next_id += 1
                n_new += 1
                tracks.append(tr)
                active.append(tr)
                used.add(tr.tid)

        # 4) 本轮未匹配的轨迹标记丢失
        for tr in active:
            if tr.tid not in used and tr.last_tick < tick:
                if tr.lost_after is None:
                    tr.lost_after = tick
                    tr.lost_reason = tr.lost_reason or "本帧无同类观测落在门内"

    out = []
    n_points = 0
    n_lost = 0
    for tr in tracks:
        if tr.lost_after is not None:
            n_lost += 1
        n_points += len(tr.points)
        out.append({
            "tid": tr.tid, "key": tr.key,
            "points": [{"tick": t, "center": [round(c, 6) for c in p]}
                       for t, p in tr.points],
            "lost_after": tr.lost_after,
            "lost_reason": tr.lost_reason,
        })
    return {"tracks": out,
            "stats": {"n_tracks": len(out), "n_points": n_points,
                      "n_lost": n_lost, "n_new": n_new}}


# --------------------------------------------------------------------------
# 与 GT 轨迹比对（ADE / FDE）
# --------------------------------------------------------------------------


def _gt_by_name_tick(gt_tracks: Sequence[Dict[str, Any]]
                     ) -> Dict[Tuple[str, int], Tuple[float, float, float]]:
    out = {}
    for r in gt_tracks:
        out[(r["name"], int(r["tick"]))] = tuple(float(v) for v in r["center"])
    return out


def match_tracks_to_gt(tracks: Sequence[Dict[str, Any]],
                       gt_tracks: Sequence[Dict[str, Any]],
                       *, max_match_dist_m: float = 0.60,
                       scale: float = 1.0) -> Dict[str, Any]:
    """把重建轨迹配到 GT 轨迹（按"同名点数最多 + 首点距离最近"）。

    `scale` 用于把重建结果缩放到 GT 尺度（单目尺度自由，必须先给尺度）。

    返回 {pairs:[{tid, name, n, ade_m, fde_m}], unmatched:[...], summary:{...}}
    """
    gt = _gt_by_name_tick(gt_tracks)
    names = sorted({k[0] for k in gt})
    pairs = []
    used_names = set()
    for tr in tracks:
        best = None
        for nm in names:
            if nm in used_names:
                continue
            hits = []
            for p in tr["points"]:
                g = gt.get((nm, int(p["tick"])))
                if g is None:
                    continue
                c = [float(v) * scale for v in p["center"]]
                hits.append((int(p["tick"]), c, g))
            if len(hits) < 2:
                continue
            d0 = _dist(hits[0][1], hits[0][2])
            if d0 > max_match_dist_m:
                continue
            ds = [_dist(c, g) for _, c, g in hits]
            cand = {"tid": tr["tid"], "name": nm, "n": len(hits),
                    "ade_m": float(np.mean(ds)), "fde_m": float(ds[-1]),
                    "first_dist_m": d0, "_score": (-len(hits), d0)}
            if best is None or cand["_score"] < best["_score"]:
                best = cand
        if best is not None:
            used_names.add(best["name"])
            pairs.append({k: v for k, v in best.items() if k != "_score"})

    unmatched = [tr["tid"] for tr in tracks
                 if all(p["tid"] != tr["tid"] for p in pairs)]
    ades = [p["ade_m"] for p in pairs]
    fdes = [p["fde_m"] for p in pairs]
    return {
        "pairs": pairs, "unmatched": unmatched,
        "summary": {
            "n_tracks": len(tracks), "n_matched": len(pairs),
            "n_gt": len(names),
            "recall": round(len(pairs) / len(names), 4) if names else None,
            "ade_m": round(float(np.mean(ades)), 6) if ades else None,
            "fde_m": round(float(np.mean(fdes)), 6) if fdes else None,
            "ade_max_m": round(float(np.max(ades)), 6) if ades else None,
            "fde_max_m": round(float(np.max(fdes)), 6) if fdes else None,
        },
    }


def track_length_stats(tracks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """轨迹长度分布（判断"是不是真的在跟踪"而非每帧新建）。"""
    lens = [len(t["points"]) for t in tracks]
    if not lens:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {"n": len(lens), "mean": round(float(np.mean(lens)), 3),
            "min": int(min(lens)), "max": int(max(lens))}
