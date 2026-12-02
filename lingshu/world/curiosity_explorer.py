# -*- coding: utf-8 -*-
"""curiosity_explorer · 好奇驱动探索（世界模型阶段3 · 里程碑3.3）
============================================================================
核心（荣）：好奇 = 主动降低预测不确定性的策略——选择信息增益最大的观测，
用最少的传感器带宽把认知缺口收紧到最小（第六章 6.4 设计原则 2）。

CuriosityExplorer（基于 WorldLearner）：
  - 有限传感器带宽：每 tick 只能观测 budget 个实体（其余位置 stale）
  - 信息增益估计（好奇心）：
      IG(e) = 预测不确定 × 新奇度 × 信息瓶颈 × 陈旧度 × 异常加成
        · 预测不确定：当前可达域/边界（宽 = 不确定）
        · 新奇度：1/(1+已观测次数)（没见过 = 好奇）
        · 信息瓶颈：1 + 依赖该实体的实体数（D1 不确定传播反向用——
          观测被依赖者，同时收紧所有依赖它的预测）
        · 陈旧度：距上次观测的 tick 数（越久越值得看）
        · 异常加成：近期预测-观测不一致（surprise = 值得深究）
  - 好奇策略：观测 IG 最高的 budget 个实体
  - 基线对比：随机 / 轮询（同一世界轨迹公平对比——世界演化与观测无关）
  - 不确定度轨迹：mean bound 随探索下降（认知缺口收紧）
  - 探索日志（可审计）：每 tick 决策 + IG 分解 + 理由
  - 全带宽探针：评估学得模型 held-out 命中率

涌现行为（预期）：学习者会盯住「信息瓶颈」——被追逐的随机实体
（决定他人可预测性的实体），而不是平均撒网。

设计参考：
  - 智能论 3.4 第六章：D1 可达域传播（不确定沿交互边扩散）——
    信息增益沿同一张依赖图反向分布
  - 好奇驱动探索（3d-world/world-model/V-JEPA 路线）：信息增益最大行动

纯标准库 · 零外部依赖（D-005）
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

from .identity import validate_measurements

ObservationSource = Callable[[int], Dict[str, dict]]


class InvalidObservationFrame(ValueError):
    """An external exposure did not provide valid measurements."""

try:
    from .world_learner import WorldLearner, LNNode
except ImportError:
    from .world_learner import WorldLearner, LNNode


class CuriosityExplorer(WorldLearner):
    """好奇驱动探索器：有限带宽主动观测（信息增益最大化）。

    继承 WorldLearner 的学得模型/预测/模式推断机制，新增：
      - observe(entities)：子集观测（有限带宽传感器）
      - explore_tick/explore：好奇探索循环（选择→预测→世界演化→观测→学习）
      - _info_gain/_prediction_bound：好奇心的计算
      - uncertainty()/uncertainty_curve：不确定度轨迹
      - probe()：全带宽探针评估
      - compare_policies()：同世界轨迹下 好奇 vs 随机 vs 轮询
      - exploration_log_view()：探索决策日志（可审计）
    """

    # issue #233（B）：合法策略名白名单（`_select` 的唯一分派依据）
    POLICY_NAMES = ("curiosity", "random", "round_robin")

    def __init__(self, size: int = 24, ground_level: int = 1, seed: int = 42,
                 window: int = 6, world=None, *, observation_source: Optional[ObservationSource] = None):
        if world is not None:
            # #1096：注入路径回填 seed/ground_level（与 size 的 #345 反推同口径
            # ——真实值在注入世界身上，形参缺省值与此刻实例无关）。否则
            # `_build_world` 重建的是「形参缺省」的另一个世界，compare_policies
            # 的「同世界配置（seed 固定 → 轨迹完全一致）」承诺在注入路径下失效
            # （仓内 test_pursuit_prediction / test_world_qualified_feedback 都
            # 是 world= 用法）。
            seed = getattr(world, "seed", seed)
            ground_level = getattr(world.world, "ground_level", ground_level)
        super().__init__(size=size, ground_level=ground_level, seed=seed,
                         window=window, world=world)
        # 保留构造配置（#345）：compare_policies 需按本实例的 size/seed 重建
        # 同配置的对比世界，否则非缺省实例的比较结果与该实例无关。
        self.seed = seed
        self.ground_level = ground_level
        self.last_observed: Dict[str, int] = {}
        self.obs_counts: Dict[str, int] = {}
        self._anomaly_counts: Dict[str, int] = {}
        # #1095：同一 tick 已计过异常的 (eid, tick) 集——`_count_anomalies` 的
        # 语义是「本轮观测 vs 上一预测」每轮一次，主链每 tick 调用一次；任何
        # 外部诊断/审计再调一次不得重复累计（IG 的 anom_rate 会把它变成奖励）。
        self._anomaly_counted_ticks: set = set()
        self._last_prediction: Dict = {}   # 生成先验（predict 填充，异常检测用）
        self.exploration_log: List[Dict] = []
        self.uncertainty_curve: List[float] = []
        self._rr_index = 0
        self.observation_source = observation_source
        self._frame_tick = None
        self._frame = {}

    # ================= 有限带宽传感器 =================

    def _sensor_frame(self) -> Dict:
        """Read one timestamped external frame once. Missing IDs have no measurement."""
        tick = self.world.tick_count
        if tick != self._frame_tick:
            try:
                frame = self.observation_source(tick)
                if not isinstance(frame, dict) or any(not isinstance(k, str) or not k for k in frame):
                    raise ValueError("sensor frame must map nonempty entity IDs to measurements")
                validate_measurements(list(frame.values()))
            except ValueError as exc:
                raise InvalidObservationFrame(str(exc)) from exc
            self._frame = {eid: {"category": o["category"], "pos": tuple(o["pos"])}
                           for eid, o in frame.items()}
            self._frame_tick = tick
        return self._frame

    def record_missing_frame(self) -> None:
        """Advance observation time after physics, leaving the exposure readable on retry."""
        self.tick = self.world.tick_count + 1
        if not self.history or self.history[-1]["tick"] != self.tick:
            self.history.append({"tick": self.tick, "entities": {}})
        self._patterns = {}

    def available_entities(self):
        """Return candidate IDs for this exposure; only the default sensor knows the scene registry."""
        return self.world.entities.keys() if self.observation_source is None else self._sensor_frame().keys()

    def _sensor_read(self, eids) -> Dict:
        """传感器读指定实体（只暴露位置/类别——缸中之脑）。"""
        return {eid: {"category": e.category, "pos": tuple(e.pos)}
                for eid, e in self.world.entities.items() if eid in eids}

    def observe(self, entities: Optional[List[str]] = None) -> Dict:
        """观测实体子集（有限带宽）；entities=None 时观测全部（兼容基类/探针）。

        #148：全带宽路径同样登记 `last_observed`/`obs_counts`。旧码直接
        `return super().observe()`，基类只更新 nodes/history，两份好奇簿记不变，
        而下游把「无记录」当「刚看过」：`_prediction_bound` 的陈旧度放大恒为 0
        （`k = ... if last else 0`）、`_info_gain` 的新奇度恒为 1.0
        （`1/(1+obs_counts.get(eid,0))`）。全带宽 observe 是正常路径——
        `probe()`、`compare_policies` 预热、`seven_layer_loop.run` 自举都走它。
        """
        if self.observation_source is None:
            if entities is None:
                entities = list(self.world.entities)
            self.tick += 1
            obs = self._sensor_read(entities)
        else:
            frame = self._sensor_frame()
            obs = frame if entities is None else {e: frame[e] for e in entities if e in frame}
            self.tick = self._frame_tick + 1  # The initial exposure at world tick 0 seeds tick 1.
        if self.history and self.history[-1]["tick"] == self.tick:
            # Two requests for the same exposure can expand the subset, never its weight.
            recorded = self.history[-1]["entities"]
            obs = {e: o for e, o in obs.items() if e not in recorded}
        else:
            self.history.append({"tick": self.tick, "entities": {}})
        for eid, o in obs.items():
            if eid not in self.nodes:
                self.nodes[eid] = LNNode(eid=eid, category=o["category"],
                                         pos=o["pos"], first_seen=self.tick)
            else:
                self.nodes[eid].pos = o["pos"]
            self.nodes[eid].last_seen = self.tick
            self.last_observed[eid] = self.tick
            self.obs_counts[eid] = self.obs_counts.get(eid, 0) + 1
        self.history[-1]["entities"].update(obs)
        self._patterns = {}
        return {"status": "ok", "tick": self.tick, "observed": len(obs)}

    # ================= 好奇心：信息增益估计 =================

    def _is_stationary(self, eid: str) -> bool:
        """静止检测：最近观测位置未变 → 高度可预测（bound=threshold）。"""
        recent = []
        for rec in reversed(self.history):
            cur = rec["entities"].get(eid)
            if cur is None:
                continue
            recent.append(cur["pos"])
            if len(recent) >= 2:
                break
        if len(recent) < 2:
            return False
        return all(math.dist(recent[0], p) < 1e-6 for p in recent[1:])

    def _prediction_bound(self, eid: str) -> float:
        """当前预测不确定度（可达域/边界）——IG 的"不确定"分量。"""
        if not self.model:
            self.learn()
        m = self.model
        speed = m.get("per_entity", {}).get(eid, {}).get("speed_est", 0.3)
        if self._is_stationary(eid):
            # #726：静止读数（最近两帧位置未变）只把边界**收窄到「学得速度的
            # 可达域」**，不再直接返回 `hit_threshold`——旧码不读 `speed_est`，
            # 把「最近两帧未动」当成「学得速度可忽略」，于是「高动量但恰在观测
            # 间隙停住」的实体被系统性低估（实测 speed_est=3.49 时 0.5，而本模型
            # `predict()` 对同实体给 1.896；它一旦恢复运动，真误差 3.49 > 0.5
            # ⇒ 边界不再是上界，IG 低估数倍 ⇒ L7 好奇资源错配）。
            # `_reach` 自带 `hit_threshold` 下限，故学得速度 ≈ 0 的**真静止**
            # 实体读数与旧码逐位相同（「静止时收窄」的初衷保留）。
            age = max(0, self.tick - self.last_observed.get(eid, self.tick))
            return round(self._reach(speed) * (1 + age / float(self.window)), 4)
        pers = m.get("per_entity", {}).get(eid, {}).get("persistence", 0.0)
        rel = next((r for r in m.get("relations", []) if r["source"] == eid), None)
        if rel:
            t_speed = m.get("per_entity", {}).get(rel["target"], {}).get("speed_est", 0.3)
            t_pers = m.get("per_entity", {}).get(rel["target"], {}).get("persistence", 0.0)
            if rel["relation"] == "seek" and t_speed > 1e-6 and t_pers < self.entropy_threshold:
                bound = max(self._reach(speed), self._reach(t_speed)) + self.hit_threshold
            elif rel["relation"] == "seek" and rel.get("confidence", 0.0) < pers:
                bound = self._reach(speed)
            elif rel["relation"] == "seek":
                bound = self.hit_threshold + 0.05
            else:
                bound = self.hit_threshold + speed * 0.3
        elif pers >= self.entropy_threshold:
            bound = self.hit_threshold + speed * 0.4
        else:
            bound = self._reach(speed)
        # 陈旧度放大：越久未观测，真实预测误差越大（k tick 未观测 → 可能已移动 k·speed）
        last = self.last_observed.get(eid, 0)
        k = max(0, self.tick - last) if last else 0
        return round(bound * (1.0 + k / float(max(2, self.window))), 4)

    def _info_gain(self, eid: str) -> float:
        """信息增益：预测不确定 × 新奇度 × 信息瓶颈 × 陈旧度 × 异常加成。"""
        if not self.model:
            self.learn()
        bound = self._prediction_bound(eid)
        bottleneck = 1.0 + sum(1 for r in self.model.get("relations", [])
                               if r["target"] == eid)
        novelty = 1.0 / (1.0 + self.obs_counts.get(eid, 0))
        last = self.last_observed.get(eid, 0)
        staleness = (min(1.5, max(0.5, (self.tick - last) / float(self.window)))
                     if last else 1.0)
        anom_rate = (self._anomaly_counts.get(eid, 0)
                     / float(max(1, self.obs_counts.get(eid, 0))))
        # 信息瓶颈平方：被依赖者显著更值得观测（D1 不确定传播反向用）
        ig = bound * (bottleneck ** 2) * (0.2 + novelty) * staleness * (1.0 + anom_rate)
        return round(ig, 4)

    def _select(self, budget: int, policy: str) -> Tuple[List[str], Dict]:
        """选择本轮观测的实体（好奇/随机/轮询）。

        空世界（无实体，issue #55）：无候选可观测，直接返回空选择——
        旧码 `b = max(1, min(budget, 0)) = 1` 后 random 的 sample 与
        round_robin 的 `% n`（n=0）分别崩 ValueError / ZeroDivisionError。

        issue #233（B）：策略名**白名单 fail-closed**。旧码只识别
        `"curiosity"`/`"random"`，其余（含 `"curious"` 这类拼错）一律落进
        轮询兜底且返回空 scores——审计面把**请求的**字符串照抄成「实际执行的
        策略」，而 `ig_scores={}` 恰是「没走好奇分支」的痕迹却无任何字段标注
        降级。现 `"round_robin"` 升为显式分支（此前只能靠兜底触达），未知策略
        抛 ValueError，不再静默退化（判据＝《PR 审核细则 v0.1》§三.3 边界诚实：
        不静默降级、不静默失败）。
        """
        if policy not in self.POLICY_NAMES:
            raise ValueError(
                "未知 policy %r（可用：%s）——拒绝静默退化为轮询（issue #233）"
                % (policy, "/".join(self.POLICY_NAMES)))
        eids = list(self.available_entities())
        n = len(eids)
        if not n:
            return [], {}
        # #732：`budget <= 0` ⇒ **零带宽**（本轮一个都不观测），不再静默升为 1。
        # 旧码 `max(1, min(int(budget), n))` 把 0/负数夹成 1（历史为规避
        # `random.sample([], 0)` 与 `% 0` 的下限），而返回面又用 `int(budget)`
        # 回填**原始输入** ⇒ 「声明零带宽、实际每 tick 观测 1 个」（改前实测：
        # `explore(ticks=3, budget=0)` 返回 budget=0 而每 tick chosen 各 1 个）。
        # 该下限对 n>0 的三个分支都**不必要**：curiosity 的 `[:0]`、random 的
        # `sample(eids, 0)`、round_robin 的 `range(0)` + `(idx+0) % n`（n>0 已由
        # 上一行挡住）都是安全的空选择——与 #55 修出的空世界路径（无候选 ⇒ `[]`）
        # 同一语义。负数与 `explore(ticks)` 的既有口径一致，**钳 0 不抛**。
        b = min(max(0, int(budget)), n)
        if policy == "curiosity":
            scores = {e: self._info_gain(e) for e in eids}
            chosen = sorted(eids, key=lambda e: scores[e], reverse=True)[:b]
            return chosen, scores
        if policy == "random":
            chosen = self._rng.sample(eids, b)
            return chosen, {e: 0.0 for e in chosen}
        # policy == "round_robin"（显式分支）
        chosen = [eids[(self._rr_index + i) % n] for i in range(b)]
        self._rr_index = (self._rr_index + b) % n
        return chosen, {}

    # ================= 好奇探索循环 =================

    def _count_anomalies(self, chosen: List[str]) -> int:
        """生成先验注入理解：本轮观测 vs 上一预测 → 预测-观测不一致计数。

        #1095：同一 tick 内重复调用**不重复累计**——语义是「本轮」观测 vs 上一
        预测、每轮一次；计数按 (eid, tick) 去重（主链每 tick 调一次，外部诊断
        /审计再调一次不得把同一不一致重复计入 IG 的 anom_rate）。
        """
        n_anom = 0
        for eid in chosen:
            exp = self._last_prediction.get(eid)
            n = self.nodes.get(eid)
            if (exp is None or n is None or n.last_seen != self.tick
                    or exp.get("target_tick", self.tick) != self.tick):
                continue
            if math.dist(exp["predicted"], tuple(n.pos)) >= exp["bound"]:
                if (eid, self.tick) in self._anomaly_counted_ticks:
                    continue
                self._anomaly_counted_ticks.add((eid, self.tick))
                self._anomaly_counts[eid] = self._anomaly_counts.get(eid, 0) + 1
                n_anom += 1
        return n_anom

    def explore_tick(self, budget: int = 2, policy: str = "curiosity") -> Dict:
        """探索一步：选择→预测→世界演化→真实观测→对比→学习。

        #2420：budget 浮点静默截断与 explore 同款（第三处姊妹面）——非 int
        fail-loud；负数走 `_select` 既有钳 0 口径。
        """
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise TypeError("explore_tick 的 budget 必须是 int，收到 %r"
                            % (budget,))
        chosen, scores = self._select(budget, policy)
        self.predict(horizon=1)
        self.world.step(n=1)
        self.observe(entities=chosen)
        self._count_anomalies(chosen)
        self.learn()
        mean_bound = self.uncertainty()
        entry = {"tick": self.tick, "policy": policy, "chosen": list(chosen),
                 "ig_scores": scores, "mean_bound": mean_bound}
        self.exploration_log.append(entry)
        self.uncertainty_curve.append(mean_bound)
        return entry

    def explore(self, ticks: int = 40, budget: int = 2,
                policy: str = "curiosity") -> Dict:
        """探索阶段：ticks 个好奇探索 tick。

        返回诚实（#497）：ticks=0 ⇒ 一步不推进、返回 ticks=0；负数钳 0 同理。
        旧形态 `range(max(1, int(ticks)))` 把 0 偷跑成 1 tick 却仍报
        「ticks: 0」——返回值与实际行为矛盾（改前实测：tick 0→1、curve 长 1、
        返回 ticks=0）。final_uncertainty 在零 tick（curve 仍空）时回落到
        现场 `uncertainty()`，不再借偷跑的那一步撑出读数。

        #2420：`ticks`/`budget` 的**浮点**此前 `int()` 静默截断（2.7→2）——
        tick/预算计数非 int fail-loud 的裁决已在 #2409（SceneSimulator.step）
        与 #2412（SimulationLoop.step/run）两处落地，本处是第三处姊妹面。
        负数钳 0 的既有文档口径保持不变（bool 同拒）。
        """
        if isinstance(ticks, bool) or not isinstance(ticks, int):
            raise TypeError("explore 的 ticks 必须是 int tick 数，收到 %r"
                            % (ticks,))
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise TypeError("explore 的 budget 必须是 int，收到 %r" % (budget,))
        n = max(0, int(ticks))
        # #732：报数面与观测面同源——`budget` 仍如实回填输入，另加
        # `effective_budget`＝本轮每 tick **真正允许**的观测上限（`budget<=0`
        # 钳 0、并受实体数封顶，与 `_select` 的 `b` 同一算式）。旧码只有
        # `int(budget)`，而 `_select` 内部把 0/负数静默升为 1 ⇒ 两者对不上时
        # 从返回值无从判读（改前实测：声明 0、实际每 tick 观测 1 个）。
        effective_budget = min(max(0, int(budget)), len(self.available_entities()))
        for _ in range(n):
            self.explore_tick(budget=budget, policy=policy)
        return {"status": "ok", "ticks": n, "tick": self.tick,
                "policy": policy, "budget": int(budget),
                "effective_budget": effective_budget,
                "final_uncertainty": (self.uncertainty_curve[-1]
                                      if self.uncertainty_curve
                                      else self.uncertainty()),
                "obs_distribution": dict(self.obs_counts)}

    # ================= 不确定度与评估 =================

    def uncertainty(self) -> float:
        """平均预测不确定度（mean bound）——认知缺口代理。"""
        bounds = [self._prediction_bound(eid) for eid in self.nodes]
        return round(sum(bounds) / len(bounds), 4) if bounds else 1.0

    def probe(self, ticks: int = 15) -> Dict:
        """全带宽冻结参数评估，沿用统一点误差与范围覆盖口径。

        返回诚实（#1095，与 explore/#497 同口径）：ticks<=0 ⇒ 一步不推进、
        `probe_ticks` 如实回传钳 0 后的值；零步时各 rate 无样本 ⇒ None。

        #2421：浮点此前 `int()` 静默截断（2.7→2）——#2420 闸了同文件的
        explore/explore_tick，本入口是同族第四处漏网；负数钳 0 口径不变。
        """
        if isinstance(ticks, bool) or not isinstance(ticks, int):
            raise TypeError("probe 的 ticks 必须是 int tick 数，收到 %r"
                            % (ticks,))
        n = max(0, int(ticks))
        result = self.eval_phase(n, include_oracle=False)
        return {**result, "probe_ticks": n}

    def _build_world(self) -> "CuriosityExplorer":
        """标准测试世界：追逐链 player(wander)←wolf(seek)←rabbit(flee)。

        依赖链：player 是信息瓶颈（wolf 追它、rabbit 逃 wolf 间接依赖它）。

        配置**透传本实例**（缺陷单 #345）：size/ground_level/seed/window 取
        self 的构造值，使 compare_policies 在非缺省实例上比较的仍是「同世界
        配置」。旧码硬编码 `CuriosityExplorer(size=24)`（seed=42），实例的
        size/seed/window 被静默丢弃——引擎按 `size=48, seed=7` 建的探索器，
        compare 却在 24/42 世界上跑，比较结果与该实例无关。
        """
        ex = CuriosityExplorer(size=self.size, ground_level=self.ground_level,
                               seed=self.seed, window=self.window)
        ex.world.create_scene(trees=2, water=False)
        p = ex.world.add_entity("player", behavior="wander", pos=(2, 1.5, 2), speed=0.5)
        w = ex.world.add_entity("wolf", behavior="seek", pos=(15, 1.5, 15), speed=0.6, goal=p)
        r = ex.world.add_entity("rabbit", behavior="flee", pos=(10, 1.5, 10), speed=0.5, goal=w)
        return ex

    def compare_policies(self, budget: int = 2, explore_ticks: int = 40,
                         probe_ticks: int = 15) -> Dict:
        """同世界配置（seed 固定 → 世界轨迹完全一致）公平对比各策略。

        返回每策略：探针命中率 / 最终不确定度 / 观测分布 / 不确定度曲线。
        #1095：explore_ticks<=0 ⇒ 探索段零步（与 explore/#497 同口径），
        `explore_ticks` 如实回传钳 0 后的值。

        #2421：三参数浮点此前 `int()` 静默截断；且 `budget` 原样传给已被
        #2420 闸住的 `explore_tick` ⇒ `compare_policies(budget=1.5)` 从底层
        炸出不可读 TypeError（中层不自闸的半截状态）——本入口同款闸收口。
        """
        for _nm, _v in (("explore_ticks", explore_ticks),
                        ("probe_ticks", probe_ticks),
                        ("budget", budget)):
            if isinstance(_v, bool) or not isinstance(_v, int):
                raise TypeError("compare_policies 的 %s 必须是 int，收到 %r"
                                % (_nm, _v))
        n_explore = max(0, int(explore_ticks))
        results = {}
        for pol in ("curiosity", "random", "round_robin"):
            ex = self._build_world()
            ex.observe()
            # 预热：全带宽观测 window tick（让关系/速度先成形，探索决策才有依据）
            ex.run(n=self.window)
            for _ in range(n_explore):
                ex.explore_tick(budget=budget, policy=pol)
            pr = ex.probe(ticks=probe_ticks)
            results[pol] = {
                "metric_version": pr["metric_version"],
                "hit_threshold": pr["hit_threshold"],
                "probe_rate": pr["learned_rate"],
                "naive_rate": pr["naive_rate"],
                "bound_coverage": pr["bound_coverage"],
                "mean_distance": pr["mean_distance"],
                "mean_bound": pr["mean_bound"],
                "final_uncertainty": (ex.uncertainty_curve[-1]
                                      if ex.uncertainty_curve
                                      else ex.uncertainty()),
                "uncertainty_min": (min(ex.uncertainty_curve)
                                    if ex.uncertainty_curve
                                    else ex.uncertainty()),
                "obs_distribution": dict(ex.obs_counts),
                "curve": list(ex.uncertainty_curve),
            }
        return {"metric_version": 2, "budget": int(budget),
                "explore_ticks": n_explore,
                "results": results}

    # ================= 导出 =================

    def exploration_log_view(self, limit: int = 20) -> List[Dict]:
        """探索决策日志（可审计）：每 tick 选谁、为什么（IG 分解）。"""
        return self.exploration_log[-max(1, int(limit)):]

    def curiosity_summary(self) -> Dict:
        """好奇心行为摘要：观测分布 vs 预测不确定——学习者盯住了什么。"""
        dist = dict(self.obs_counts)
        return {
            "observations": dist,
            "total": sum(dist.values()),
            "uncertainty": self.uncertainty_curve[-1] if self.uncertainty_curve else None,
            "uncertainty_trend": (round(self.uncertainty_curve[0], 4),
                                  round(self.uncertainty_curve[-1], 4))
            if len(self.uncertainty_curve) >= 2 else None,
            "anomaly_counts": dict(self._anomaly_counts),
        }

    def state(self) -> Dict:
        st = super().state()
        st["exploration_steps"] = len(self.exploration_log)
        st["budget_observations"] = dict(self.obs_counts)
        return st
