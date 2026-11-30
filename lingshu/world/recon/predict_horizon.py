# -*- coding: utf-8 -*-
"""predict_horizon · 预测视界 T_h 估计器（W7-2）。

依据：v3.4 设计者裁决（《世界模型_待验证问题_设计者裁决 v1.0》§五）——

> T_h 不是技术参数，而是**认知的根本局限**。变化永远快于认知 ⇒ T_h 永远有限、永远为正。
> 检测到漂移 ⇒ T_h 设太长（认知跟不上）⇒ 缩短；
> 长时间无漂移 ⇒ 认知暂时跟上 ⇒ 可谨慎延长（但不能消除）。

工程实现的三条纪律：
  1. **用 `point_hit_rate`，不用 `bound_coverage`**——后者会因"把可达域放宽"而虚高
     （仓内 `world_model_metrics_migration.md` 已明确：两类指标不可混比）。
  2. **无有效读数 → 返回 None，不返回 0 或上次值**——把"没有观测"伪装成"有读数"
     是最容易发生的自证。
  3. **T_h 永不置零**——下限是 1 tick（正的 T_h 是信息差定理的结论，不是调参选项）。

算法（可解释、无魔数隐藏）：
  · 对 `point_hit_rate` 做**指数滑动平均**（α 固定，非自适应——避免"自适应到好看"）。
  · 漂移事件：T_h 乘 `drift_shrink`（默认 0.7）。
  · N 个连续无漂移 tick 且平滑命中率 ≥ `extend_hit_rate`：T_h 乘 `extend_grow`（默认 1.1）。
  · 钳到 [`min_ticks`, `max_ticks`]。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..time_core import cred_blend


class HorizonError(ValueError):
    """参数非法。"""


@dataclass
class HorizonEstimator:
    """T_h（以 tick 为单位）的自适应估计器。"""

    init_ticks: float = 16.0
    min_ticks: float = 1.0
    max_ticks: float = 120.0
    alpha: float = 0.3
    drift_shrink: float = 0.7
    extend_grow: float = 1.1
    extend_after: int = 5
    extend_hit_rate: float = 0.75

    # ---- 内部状态（只读暴露）----
    t_h: float = field(init=False)
    ema_hit: Optional[float] = field(default=None, init=False)
    quiet_streak: int = field(default=0, init=False)
    n_updates: int = field(default=0, init=False)
    n_drifts: int = field(default=0, init=False)
    history: List[Dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if not (0 < self.min_ticks <= self.init_ticks <= self.max_ticks
                and math.isfinite(self.max_ticks)):
            raise HorizonError(
                "HorizonEstimator: 需满足 0 < min_ticks <= init_ticks <= max_ticks，"
                "得到 (%r, %r, %r)" % (self.min_ticks, self.init_ticks, self.max_ticks))
        if not (0.0 < self.alpha <= 1.0):
            raise HorizonError("HorizonEstimator: alpha 必须在 (0,1]")
        if not (0.0 < self.drift_shrink < 1.0):
            raise HorizonError("HorizonEstimator: drift_shrink 必须在 (0,1)")
        if not (1.0 < self.extend_grow <= 1.5):
            raise HorizonError(
                "HorizonEstimator: extend_grow 必须在 (1,1.5]——"
                "延长必须**谨慎**，一步翻倍等于放弃限界")
        self.t_h = float(self.init_ticks)

    # ------------------------------------------------------------------

    def update(self, point_hit_rate: Optional[float], *,
               drift_detected: bool = False, tick: Optional[int] = None) -> Dict[str, Any]:
        """喂一个 tick 的观测，返回本次决策。

        `point_hit_rate=None`（无有效读数）时：**状态不变**，返回 `verdict="unverified"`。
        """
        if point_hit_rate is None:
            rec = {"tick": tick, "t_h": round(self.t_h, 4), "verdict": "unverified",
                   "reason": "无有效读数（point_hit_rate=None）⇒ 不更新 T_h",
                   "ema_hit": self.ema_hit}
            self.history.append(rec)
            return rec

        r = float(point_hit_rate)
        if not math.isfinite(r) or not (0.0 <= r <= 1.0):
            raise HorizonError("update: point_hit_rate 必须在 [0,1]，得到 %r" % (r,))

        prev = self.t_h
        self.ema_hit = r if self.ema_hit is None else cred_blend(
            self.ema_hit, self.alpha * r, retain=1.0 - self.alpha)

        reasons: List[str] = []
        if drift_detected:
            self.t_h = cred_blend(self.t_h, 0.0, retain=self.drift_shrink)
            self.n_drifts += 1
            self.quiet_streak = 0
            reasons.append("漂移事件 ⇒ 缩短 ×%.2f" % self.drift_shrink)
            verdict = "shrunk"
        else:
            self.quiet_streak += 1
            if (self.quiet_streak >= self.extend_after
                    and self.ema_hit is not None
                    and self.ema_hit >= self.extend_hit_rate):
                self.t_h = cred_blend(self.t_h, 0.0, retain=self.extend_grow)
                reasons.append("连续 %d tick 无漂移且平滑命中 %.3f ≥ %.2f ⇒ 谨慎延长 ×%.2f"
                               % (self.quiet_streak, self.ema_hit,
                                  self.extend_hit_rate, self.extend_grow))
                verdict = "grown"
                self.quiet_streak = 0          # 延长后重新计
            else:
                reasons.append("维持（连续无漂移 %d tick，平滑命中 %s）"
                               % (self.quiet_streak,
                                  "n/a" if self.ema_hit is None else "%.3f" % self.ema_hit))
                verdict = "held"

        # 钳制（T_h 永远为正）
        self.t_h = max(self.min_ticks, min(self.max_ticks, self.t_h))
        self.n_updates += 1
        rec = {"tick": tick, "t_h_before": round(prev, 4),
               "t_h": round(self.t_h, 4), "verdict": verdict,
               "reasons": reasons, "ema_hit": (None if self.ema_hit is None
                                               else round(self.ema_hit, 4)),
               "quiet_streak": self.quiet_streak,
               "drift": bool(drift_detected)}
        self.history.append(rec)
        return rec

    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        return {"t_h": round(self.t_h, 4), "ema_hit": (None if self.ema_hit is None
                                                      else round(self.ema_hit, 4)),
                "quiet_streak": self.quiet_streak,
                "n_updates": self.n_updates, "n_drifts": self.n_drifts,
                "bounds": [self.min_ticks, self.max_ticks]}

    def run_series(self, series: List[Dict[str, Any]], *,
                   tick_key: str = "tick",
                   hit_key: str = "point_hit_rate",
                   drift_key: str = "drift") -> Dict[str, Any]:
        """按顺序喂一串观测，返回最终状态 + 全程轨迹。"""
        for row in series:
            self.update(row.get(hit_key), drift_detected=bool(row.get(drift_key, False)),
                        tick=row.get(tick_key))
        return {"status": self.status(), "history": list(self.history)}


def drift_from_hit_rate(prev_hit: Optional[float], hit: Optional[float],
                        *, drop: float = 0.20) -> bool:
    """把"命中率骤降"当作漂移事件的工程检测器。

    这是 v3.4 所说"漂移事件 = 实际演化突破模型预测视界"的一个可操作代理：
    预测不再命中，说明认知没跟上变化。
    """
    if prev_hit is None or hit is None:
        return False
    return (prev_hit - hit) >= drop
