# -*- coding: utf-8 -*-
"""temporal_world · 4D 时序 WorldState 融合、速度估计与前向预测（纯 NumPy）

★ 为什么需要（v0.46 → v0.47）
  单次重建产出的 `WorldState` 只是某一时刻的静态快照。
  本模块通过跨时间步实体关联 + α-β 运动滤波 + 置信度演化 + 前向预测，
  把静态 3D 重建升级为可追踪运动物体、可外推未来状态的 **4D 世界模型**。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...time_core import cred_blend
from ..worldstate import WorldState

Array = np.ndarray


class TemporalWorldError(ValueError):
    """输入或参数非法。"""


def _finite(value: Any, name: str) -> float:
    if (isinstance(value, (bool, np.bool_, np.timedelta64))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise TemporalWorldError(f"{name} 必须是有限实数")
    try:
        number = float(value)
    except OverflowError as exc:
        raise TemporalWorldError(f"{name} 超出浮点范围") from exc
    if not math.isfinite(number):
        raise TemporalWorldError(f"{name} 必须是有限实数")
    return number


def _fraction(value: Any, name: str) -> float:
    number = _finite(value, name)
    if not 0.0 <= number <= 1.0:
        raise TemporalWorldError(f"{name} 必须在 [0, 1] 内")
    return number


def _color_dist(c1: Optional[Sequence[int]], c2: Optional[Sequence[int]]) -> float:
    if c1 is None or c2 is None:
        return 0.0
    a = np.asarray(c1, dtype=np.float64)
    b = np.asarray(c2, dtype=np.float64)
    return float(np.linalg.norm(a - b)) / 441.67295593


class TemporalWorldTracker:
    """跨时间步演化 4D WorldState：运动补偿关联 + α-β 速度滤波 + 前向预测。"""

    def __init__(
        self,
        *,
        alpha: float = 0.65,
        beta: float = 0.35,
        max_match_dist: float = 1.2,
        decay: float = 0.85,
        min_confidence: float = 0.15,
    ) -> None:
        self.alpha = _fraction(alpha, "alpha")
        self.beta = _fraction(beta, "beta")
        self.max_match_dist = _finite(max_match_dist, "max_match_dist")
        if self.max_match_dist <= 0.0:
            raise TemporalWorldError("max_match_dist 必须 > 0")
        self.decay = _fraction(decay, "decay")
        self.min_confidence = _fraction(min_confidence, "min_confidence")
        self.state: Optional[WorldState] = None
        self.velocities: Dict[str, Array] = {}
        self.hit_counts: Dict[str, int] = {}
        self._next_id = 0

    def _alloc_eid(self) -> str:
        eid = "wobj_%d" % self._next_id
        self._next_id += 1
        return eid

    def update(self, ws_obs: WorldState) -> WorldState:
        """融合新一帧观测 WorldState，返回更新后的全局 4D WorldState。"""
        t = _finite(ws_obs.t, "t")
        tick_hz = _finite(ws_obs.tick_hz, "tick_hz")
        if tick_hz <= 0.0:
            raise TemporalWorldError("tick_hz 必须 > 0")
        if (isinstance(ws_obs.tick, (bool, np.bool_, np.timedelta64))
                or not isinstance(ws_obs.tick, (int, np.integer)) or ws_obs.tick < 0):
            raise TemporalWorldError("tick 必须是非负整数")
        tick = int(ws_obs.tick)
        dt = 0.0
        if self.state is not None:
            if t < self.state.t or tick < self.state.tick:
                raise TemporalWorldError("t 和 tick 均不得倒退")
            dt_tick = _finite(tick - self.state.tick, "tick 差值") / tick_hz
            dt = _finite(max(t - self.state.t, dt_tick), "dt")

        # 首帧也通过下方的新实体分支，统一保留证据来源。
        prev_ents = self.state.entities if self.state is not None else []
        obs_ents = ws_obs.entities

        # 运动补偿预测上一帧实体到当前时刻位置
        pred_centers = []
        for pe in prev_ents:
            eid = pe["eid"]
            c0 = np.asarray(pe["geometry"]["center"], dtype=np.float64)
            v0 = self.velocities.get(eid, np.zeros(3, dtype=np.float64))
            pred_centers.append(c0 + v0 * dt)

        # 贪心最近邻匹配
        pairs: List[Tuple[float, int, int]] = []
        for i, pc in enumerate(pred_centers):
            c_prev = (prev_ents[i].get("appearance") or {}).get("color")
            for j, oe in enumerate(obs_ents):
                oc = np.asarray(oe["geometry"]["center"], dtype=np.float64)
                dist = float(np.linalg.norm(oc - pc))
                if dist <= self.max_match_dist:
                    c_obs = (oe.get("appearance") or {}).get("color")
                    score = dist + 0.3 * _color_dist(c_prev, c_obs)
                    pairs.append((score, i, j))
        pairs.sort(key=lambda x: x[0])

        matched_prev: Dict[int, int] = {}
        matched_obs: set = set()
        for _score, i, j in pairs:
            if i not in matched_prev and j not in matched_obs:
                matched_prev[i] = j
                matched_obs.add(j)

        out = WorldState(tick=tick, tick_hz=tick_hz, t=t)
        for vid, cam in ws_obs.cameras.items():
            out.add_camera(vid, cam)

        new_vels: Dict[str, Array] = {}
        new_hits: Dict[str, int] = {}

        # 更新已匹配和未匹配的既有实体
        for i, pe in enumerate(prev_ents):
            eid = pe["eid"]
            g_prev = pe["geometry"]
            ev_prev = pe["evidence"]
            app_prev = pe.get("appearance") or {}
            pc = pred_centers[i]
            v_prev = self.velocities.get(eid, np.zeros(3, dtype=np.float64))

            if i in matched_prev:
                oe = obs_ents[matched_prev[i]]
                oc = np.asarray(oe["geometry"]["center"], dtype=np.float64)
                osize = np.asarray(oe["geometry"]["size"], dtype=np.float64)
                res = oc - pc
                c_upd = pc + self.alpha * res
                # 同一时刻可融合位置，但没有时间差就无法更新速度。
                with np.errstate(over="ignore"):
                    v_upd = v_prev + self.beta * res / dt if dt > 0.0 else v_prev
                if not np.isfinite(v_upd).all():
                    raise TemporalWorldError("速度更新超出浮点范围")
                hits = self.hit_counts.get(eid, 1) + 1
                ev_obs = oe["evidence"]
                obs_kind = ev_obs["kind"]
                conf = min(0.98, 0.5 * float(ev_prev.get("confidence", 0.5))
                           + 0.5 * float(ev_obs.get("confidence", 0.6)) + 0.05)
                app_obs = oe.get("appearance") or {}
                col = app_obs.get("color") or app_prev.get("color")
                prov = list(ev_obs.get("provenance") or [])
                if obs_kind == "observed" and not prov:
                    prov = [{"view": "temporal_tracker", "tool": "alpha_beta", "tick": tick}]
                out.add(
                    oe["category"],
                    (float(c_upd[0]), float(c_upd[1]), float(c_upd[2])),
                    (float(osize[0]), float(osize[1]), float(osize[2])),
                    eid=eid,
                    kind=obs_kind,
                    prior_source=ev_obs.get("prior_source"),
                    confidence=round(conf, 4),
                    color=tuple(col) if col else None,
                    verification="strong" if hits >= 3 else "weak",
                    provenance=prov,
                    observed_tick=tick,
                    attrs={"velocity": v_upd.tolist(), "hits": hits},
                )
                new_vels[eid] = v_upd
                new_hits[eid] = hits
            else:
                conf = cred_blend(float(ev_prev.get("confidence", 0.5)), 0.0, retain=self.decay)
                if conf < self.min_confidence:
                    continue
                out.add(
                    pe["category"],
                    (float(pc[0]), float(pc[1]), float(pc[2])),
                    tuple(g_prev["size"]),
                    eid=eid,
                    kind="inferred",
                    confidence=round(conf, 4),
                    color=tuple(app_prev["color"]) if app_prev.get("color") else None,
                    verification=ev_prev.get("verification"),
                    provenance=ev_prev.get("provenance"),
                    prior_source=ev_prev.get("prior_source"),
                    observed_tick=(pe.get("time") or {}).get("observed_tick"),
                    attrs={"velocity": v_prev.tolist(), "hits": self.hit_counts.get(eid, 1)},
                )
                new_vels[eid] = v_prev
                new_hits[eid] = self.hit_counts.get(eid, 1)

        # 新出现的实体
        for j, oe in enumerate(obs_ents):
            if j in matched_obs:
                continue
            eid = self._alloc_eid()
            g = oe["geometry"]
            ev = oe["evidence"]
            app = oe.get("appearance") or {}
            out.add(
                oe["category"],
                tuple(g["center"]),
                tuple(g["size"]),
                eid=eid,
                kind=ev["kind"],
                confidence=float(ev.get("confidence", 0.5)),
                color=tuple(app["color"]) if app.get("color") else None,
                verification=ev.get("verification"),
                provenance=ev.get("provenance"),
                prior_source=ev.get("prior_source"),
                observed_tick=tick,
                attrs={**(oe.get("attrs") or {}), "velocity": [0.0, 0.0, 0.0], "hits": 1},
            )
            new_vels[eid] = np.zeros(3, dtype=np.float64)
            new_hits[eid] = 1

        self.state = out
        self.velocities = new_vels
        self.hit_counts = new_hits
        return out

    def predict(self, dt_sec: float) -> WorldState:
        """基于当前状态与估计速度前向预测 dt_sec 秒后的 WorldState。"""
        if self.state is None:
            raise TemporalWorldError("尚未有观测状态，无法预测")
        dt = _finite(dt_sec, "dt_sec")
        if dt < 0.0:
            raise TemporalWorldError("dt_sec 必须 >= 0")
        fut_tick = self.state.tick + round(_finite(dt * self.state.tick_hz, "预测 tick 差值"))
        fut = WorldState(tick=fut_tick, tick_hz=self.state.tick_hz, t=_finite(self.state.t + dt, "预测 t"))
        for vid, cam in self.state.cameras.items():
            fut.add_camera(vid, cam)
        for ent in self.state.entities:
            eid = ent["eid"]
            g = ent["geometry"]
            ev = ent["evidence"]
            app = ent.get("appearance") or {}
            v = self.velocities.get(eid, np.zeros(3, dtype=np.float64))
            c_fut = np.asarray(g["center"], dtype=np.float64) + v * dt
            conf = max(0.05, float(ev.get("confidence", 0.5)) * (0.95 ** dt))
            fut.add(
                ent["category"],
                (float(c_fut[0]), float(c_fut[1]), float(c_fut[2])),
                tuple(g["size"]),
                eid=eid,
                kind="inferred",
                confidence=round(conf, 4),
                color=tuple(app["color"]) if app.get("color") else None,
                verification=ev.get("verification"),
                provenance=ev.get("provenance"),
                prior_source=ev.get("prior_source"),
                observed_tick=(ent.get("time") or {}).get("observed_tick"),
                attrs={"velocity": v.tolist(), "predicted_dt": dt},
            )
        return fut
