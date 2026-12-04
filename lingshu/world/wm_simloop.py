# -*- coding: utf-8 -*-
"""wm_simloop · 世界模型推演循环（WM-SIMLOOP-REV1 · 世界模型阶段5 · 里程碑 M5.1）
============================================================================
核心（荣 2026-09-16 指令路线）：**世界状态 = 存算一体 IR 的推演执行**——
把「世界图 ↔ 认知图」之间的推演循环从隐式散布升为显式一等结构：

  装载环 load_priors()  认知图现在时节点 → 世界图实体先验（位置+类别）
  推演环 step()/run()   ①generate 生成先验 → ②settle 物理结算（SceneSimulator，
                        模型不可见内部）→ ③perceive 观察（可注入感知遮蔽）
                        → ④verify 命中率 → ⑤growth 拓扑生长/回退 → ⑥WAL 留痕
  回写环 flush_payloads()  WAL → 认知图 contextual 节点载荷（对齐 ARC AGI
                        游戏记忆先例格式；不旁路写真源，摄取走 mdcg 正规通道）

拓扑生长（Overmann 拓扑可塑性 · 最小可验证实例）：
  - 触发（死区门控，对齐 hex 反传语义）：实体 A 连续 K tick 内 anomaly ≥ deadzone
    （标定发现：D2 宽随机边界使直线/温和追逐不可辨识——线性外推已完美解释，
    无信息差不生长是机制的诚实行为；生长仅在窄边界预测持续失准时触发）
  - 生长（确定性外推，零 rng）：A 的位移射线收敛 → 假设实体 H（隐藏目标：
    感知遮蔽/盲区中的存在）+ seek(A→H) 关系边
  - 验证窗口 N tick：趋向占比（位移与 A→H 方向余弦 > 0.2 的占比）≥ 半窗
    → H 固化（置信升至 0.7 封顶）；A 持续背离 → REVERT（验证不成立不固化，
    anomaly 留痕不删）

WAL（append-only 单调）：{seq, ts, tick, kind ∈ episode|growth|confirm|revert|verify}。
`seq` 在**单个 WAL 文件内**严格单调——`__init__` 打开已存在文件时读**最后一条
可用记录**（可解析、是 dict、`seq` 是整数）的 seq 接着编号（见 #248 / #464；
崩溃残行与超长/非对象末行不再使续号回落 0）。回放一致性：顺序重放 episode
事件重建的世界图与当前 graph() 逐节点逐边一致（WAL = 世界图演化的可逆投影；
被 REVERT 的假设在快照消失但 revert 事件留痕）。

设计稿：docs/世界模型推演循环显式化_设计稿_v0.1.md（该文档不在本仓，属上游/私域件）
（含 Nature co-design 八特性 checklist 审计与 v0.1 诚实边界）

纯标准库 · 零外部依赖 · 零 LLM（D-005）· SimLoop 自身零 rng（确定性外推）
"""
from __future__ import annotations

from copy import copy
import json
import math
import os
import time
import uuid
from typing import Dict, List, Optional, Tuple
from .identity import validate_history

try:
    from .world_model import UnifiedWorldModel, WMNode, WMEdge, coord_frame_status
except ImportError:
    from .world_model import UnifiedWorldModel, WMNode, WMEdge, coord_frame_status
try:
    from .scene_simulator import SceneSimulator
except ImportError:
    from .scene_simulator import SceneSimulator


# WAL 续号反向扫描的块大小（#464）：只读尾部一块即可覆盖绝大多数文件；
# 找不到可用记录时**继续向前分块回溯**（不整文件读入 ⇒ 超大 WAL 不引入 O(size) 读）。
_WAL_SCAN_CHUNK = 65536


# ==================== 确定性几何（拓扑生长外推 · 零 rng）====================

def _ray_intersect_2d(q1, u1, q2, u2) -> Optional[Tuple[float, float]]:
    """射线 q1+s·u1 与 q2+t·u2 的 2D 交点（平行/近平行返回 None）。

    判据：交点须落在**两条**射线的正向前方（s≥0 且 t≥0）。只校验 s 会接受
    「在射线 1 前方、却在射线 2 身后」的交点——那是两直线相交，不是两射线
    相交：对发散轨迹（背离型）会给出假目标点。
    """
    denom = u1[0] * (-u2[1]) - (-u2[0]) * u1[1]
    if abs(denom) < 1e-9:
        return None
    w = (q2[0] - q1[0], q2[1] - q1[1])
    s = (w[0] * (-u2[1]) - (-u2[0]) * w[1]) / denom
    t = (w[1] * u1[0] - w[0] * u1[1]) / denom
    if s < -1e-6 or t < -1e-6:         # 交点在任一条射线身后（背离运动方向）→ 无效
        return None
    x = q1[0] + s * u1[0]
    z = q1[1] + s * u1[1]
    return (x, z)


def estimate_hidden_target(traj: List[Tuple[float, float, float]],
                           size: int,
                           min_turn_cos: float = 0.966,
                           extension: float = 6.0
                           ) -> Optional[Tuple[Tuple[float, float, float], float]]:
    """从轨迹推断隐藏目标位置（确定性）：位移射线两两交汇（转角>15°）取质心；
    射线平行（直线追逐，目标距离不可观）→ 沿平均航向外推固定距离。

    返回 (位置, 适应度)；适应度 = 各位移与「位移起点→候选点」方向的平均余弦，
    ≤0.5 视为轨迹不由该点解释（不生长）。
    """
    if len(traj) < 3:
        return None
    rays: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for i in range(1, len(traj)):
        dx, dz = traj[i][0] - traj[i - 1][0], traj[i][2] - traj[i - 1][2]
        n = math.hypot(dx, dz)
        if n > 1e-6:
            rays.append(((traj[i - 1][0], traj[i - 1][2]), (dx / n, dz / n)))
    if len(rays) < 2:
        return None
    inter: List[Tuple[float, float]] = []
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            c = rays[i][1][0] * rays[j][1][0] + rays[i][1][1] * rays[j][1][1]
            if c < min_turn_cos:       # 转角 > ~15° 的射线对才有交点信息
                p = _ray_intersect_2d(rays[i][0], rays[i][1],
                                      rays[j][0], rays[j][1])
                if p is not None and 0.5 <= p[0] <= size - 0.5 \
                        and 0.5 <= p[1] <= size - 0.5:
                    inter.append(p)
    if inter:
        px = sum(p[0] for p in inter) / len(inter)
        pz = sum(p[1] for p in inter) / len(inter)
    else:
        ux = sum(r[1][0] for r in rays) / len(rays)
        uz = sum(r[1][1] for r in rays) / len(rays)
        n = math.hypot(ux, uz)
        if n < 1e-6:
            return None
        px = traj[-1][0] + ux / n * extension
        pz = traj[-1][2] + uz / n * extension
    # 适应度：位移是否持续指向候选点
    cos_sum, cnt = 0.0, 0
    for i in range(1, len(traj)):
        dx, dz = traj[i][0] - traj[i - 1][0], traj[i][2] - traj[i - 1][2]
        dl = math.hypot(dx, dz)
        tx, tz = px - traj[i - 1][0], pz - traj[i - 1][2]
        tl = math.hypot(tx, tz)
        if dl > 1e-6 and tl > 1e-6:
            cos_sum += (dx * tx + dz * tz) / (dl * tl)
            cnt += 1
    quality = round(cos_sum / cnt, 3) if cnt else 0.0
    return (round(px, 2), traj[-1][1], round(pz, 2)), quality


# ==================== 推演循环 ====================

class SimulationLoop:
    """世界模型推演循环：UnifiedWorldModel（世界图三端口）× SceneSimulator
    （物理侧）× WAL（单调留痕）× 拓扑生长（Overmann 拓扑可塑性）。

    小脑（确定性结算）+ 新皮层（认知图沉淀）之间的显式推演主循环。
    """

    def __init__(self, size: int = 24, seed: int = 42,
                 world_model: Optional[UnifiedWorldModel] = None,
                 scene: Optional[SceneSimulator] = None,
                 wal_path: Optional[str] = None,
                 mask_eids: Optional[set] = None,
                 growth_window: int = 6,      # W：轨迹窗口
                 anomaly_window: int = 4,     # K：anomaly 计数窗口
                 deadzone: int = 2,           # 死区：K tick 内 anomaly 阈值
                 verify_window: int = 8,      # 假设验证窗口 N
                 confirm_ratio: float = 0.5,  # 窗口内趋向占比 ≥ 此比例 → 固化
                 persistence_window: int = 80,   # 方向持续性窗口（整窗；见 _persistence）
                 persistence_min: float = 0.45,  # 随机游走 null 之上 → 有未解释结构
                 clock=None):
        self.wm = world_model or UnifiedWorldModel(
            size=size, seed=seed, world=scene)
        self.scene = scene or self.wm.world
        self.wal_path = wal_path
        self._mask = set(mask_eids or set())
        self.W = int(growth_window)
        self.K = int(anomaly_window)
        self.deadzone = int(deadzone)
        self.verify_window = int(verify_window)
        self.confirm_ratio = float(confirm_ratio)
        self.persistence_window = int(persistence_window)
        self.persistence_min = float(persistence_min)
        self._clock = clock or time.time
        # WAL（内存 + 可选落盘，append-only）
        self.wal: List[Dict] = []
        # #248：`seq` 必须在**单个 WAL 文件内**严格单调。旧实现 `_seq` 每实例从 0
        # 开始、却对同一文件 `open(..., "a")` 追加写 ⇒ 每次 setup 新建实例后
        # 同文件 seq 重复（实测 [0,1,0,1]），文件头声明的「append-only 单调」不成立。
        # 修法：打开已存在文件时**只读一次末条** seq 接着编号（不每条读全文件）。
        # ★不引入 session 字段：本类刻意保住「同配置两次运行 WAL 逐字节一致」
        # （见下 `_alias` 注释）；用 `uuid4` 做 session 会当场作废该性质，而 issue
        # #248 的期望是「seq 严格单调 **或** 带 session」——只做前半即已满足判据。
        self._seq = self._resume_seq_from_wal(wal_path)
        self.ticks_stepped = 0             # 推演环推进的 tick 数（不含外部 perceive）
        self._step_count_complete = True
        self._alias: Dict[str, str] = {}   # WAL 稳定别名（SceneEntity 用 uuid4 随机
        #                                    id，别名保证同配置两次运行 WAL 逐字节
        #                                    一致——单调审计可比性的前提）
        self._hypotheses: Dict[str, Dict] = {}   # subject_eid → 假设状态
        self._growth_log: List[Dict] = []
        self._rolling_rates: List[float] = []
        self._flush_count = 0

    def _resume_seq_from_wal(self, wal_path: Optional[str]) -> int:
        """打开已存在 WAL 文件时读**最后一条可用记录**的 seq 并接着编号。

        #248：构造期只读一次（不每条读全文件，避免 O(n²)）。
        #464：取值来源从「尾部 64KB 块的**最后一行**」改为「**最后一条可用记录**」
        ——「可用」＝该行可 `json.loads`、解析结果是 `dict`、`seq` 是整数。
        三种现实形态据此各自处置：
          · **崩溃残行**（上次进程追加末条时中断 ⇒ 末行是半截 JSON）⇒ 该行不可
            解析，跳过它、回退到上一条可用记录接着编号（旧实现直接回 0，同一
            文件内 seq 重复）；
          · **超长末条**（单条 > 64KB ⇒ 反向首块只覆盖到该行的一半）⇒ 首块内找
            不到可用记录时**继续向前分块回溯**（块大小 `_WAL_SCAN_CHUNK`；不整
            文件读入 ⇒ 超大 WAL 不引入 O(size) 读）；
          · **非对象末行**（末行是合法 JSON 但不是对象，如 `[]`）⇒ `isinstance`
            类型校验直接跳过该行（旧实现在此处 `last.get(...)` 抛 `AttributeError`，
            而它不在捕获列表里 ⇒ 构造期崩溃）。
        `seq` 的类型校验同时消掉了该 `AttributeError`/`TypeError` 分支，故**不**
        加宽捕获（仍收窄为 `(OSError, ValueError, TypeError)`，不用宽
        `except Exception`，#170 口径）。

        返回 `0` 的语义是「**整个文件里没有任何一条可用记录**」（文件不存在 /
        空文件 / 所有行都不可用）——fail-safe：不因外部坏档拒绝构造。
        **确定性**：只依赖文件内容，故「同配置两次运行、各自独立新文件」时都从
        0 开始（WAL 逐字节一致性质不受影响）。
        """
        if not wal_path or not os.path.exists(wal_path):
            return 0
        try:
            with open(wal_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                pos = f.tell()
                buf = b""            # 跨块不完整行的尾部片段（与更早的块拼接）
                while pos > 0:
                    chunk = min(_WAL_SCAN_CHUNK, pos)
                    pos -= chunk
                    f.seek(pos)
                    buf = f.read(chunk) + buf
                    lines = buf.split(b"\n")
                    # pos > 0 时 lines[0] 是被块边界截断的不完整行（其前半段在
                    # 更早的块里）⇒ 本轮不参与判定，只留作下轮拼接。
                    scan = lines[1:] if pos > 0 else lines
                    for raw in reversed(scan):     # 从最新一行反向找可用记录
                        s = raw.strip()
                        if not s:
                            continue
                        try:
                            parsed = json.loads(s.decode("utf-8",
                                                         errors="ignore"))
                        except ValueError:
                            continue               # 残行/半截 JSON ⇒ 跳过
                        if not isinstance(parsed, dict):
                            continue               # 非对象末行 ⇒ 跳过（#464 C）
                        seq = parsed.get("seq")
                        if isinstance(seq, int) and not isinstance(seq, bool):
                            return seq + 1
                    buf = lines[0] if pos > 0 else b""
            return 0
        except (OSError, ValueError, TypeError):
            # 刻意静默（fail-safe）：读坏档不得拒绝构造，回 0（整个文件无可用记录）。
            # 收窄为 (OSError 文件 IO / ValueError=json 解析 / TypeError=类型异常)
            # —— 不用宽 `except Exception`（#170 口径）。
            return 0

    def _alias_of(self, eid: str) -> str:
        """eid → 稳定别名（首次出现顺序分配 e1,e2,…——确定性）。"""
        if eid not in self._alias:
            self._alias[eid] = f"e{len(self._alias) + 1}"
        return self._alias[eid]

    # ---------- WAL ----------

    def _wal_ends_with_newline(self) -> bool:
        """文件末尾是否以换行结尾（空文件/读不到视为 True，即不必补）。

        #464：`_wal` 用 `open(..., "a")` 追加，不检查末字节 ⇒ 上次进程留下的
        崩溃残行（不以 `\n` 结尾）会把新记录**粘在残行上**，该记录整行不可解析
        （审计轨迹丢一条）。追加前先探末字节即可。
        """
        try:
            if os.path.getsize(self.wal_path) == 0:
                return True
            with open(self.wal_path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                return f.read(1) == b"\n"
        except OSError:
            return True

    def _wal(self, kind: str, payload: Dict) -> None:
        rec = {"seq": self._seq, "ts": round(self._clock(), 3),
               "tick": self.wm.tick, "kind": kind, "payload": payload}
        self._seq += 1
        self.wal.append(rec)
        if self.wal_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.wal_path)),
                        exist_ok=True)
            # #2568（安全 P0）：`_confine_simloop_wal_path` 用 `realpath` 归一，
            # 而 **`realpath` 不解析硬链接**——攻击者在白名单根里放一个硬链接指向
            # 受保护认知图节点，别名看起来仍在根内 ⇒ 闸放行 ⇒ `open(..., "a")`
            # 就地追加作用在**共享 inode** 上（实测：受保护 .md 从 53 被追加到
            # 211 字节，frontmatter 完好 ⇒ 下游仍当合法节点解析，污染更隐蔽）。
            # 追加语义无法靠 `os.replace` 修，写前拒绝共享 inode。
            if os.path.exists(self.wal_path):
                _nlink = os.stat(self.wal_path).st_nlink
                if _nlink > 1:
                    raise ValueError(
                        "#2568 wal_path 是硬链接（nlink=%d）——追加会改写到共享 "
                        "inode 上的真源，fail-closed" % _nlink)
            with open(self.wal_path, "a", encoding="utf-8") as f:
                # #464：残行粘连面——末尾不以换行结尾（上次进程写了一半）时先补
                # 一个换行，使新记录独立成行。正常路径（末尾本就有换行）不写任何
                # 额外字节 ⇒ 逐字节不变；文本模式保持默认换行转换（与既有 WAL
                # 的 `\r\n` 一致），不改编码/换行口径。
                if not self._wal_ends_with_newline():
                    f.write("\n")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------- 感知（可注入遮蔽：模型看不到的实体=盲区）----------

    def _observe(self) -> List[Dict]:
        return [{"eid": eid, "category": e.category, "pos": tuple(e.pos)}
                for eid, e in self.scene.entities.items()
                if eid not in self._mask]

    # ---------- 推演环 ----------

    def step(self, n: int = 1, external=None) -> Dict:
        """推进 n tick：generate → settle → perceive → verify → growth → WAL。

        external(scene, tick)：物理世界的外部演化钩子（遮蔽实体的脚本化运动/
        外部事件），在物理结算前应用——世界怎么演化是世界的自由，模型只观察。

        #2412：`n` 此前 `range(max(0, int(n)))`——2.7 静默截断成 2 tick、负数被
        `max(0,…)` 静默吞成 no-op、字符串抛不可读 ValueError（#2409 在
        `SceneSimulator.step` 的姊妹面，另一模块另一函数，修复互不覆盖）。
        现 fail-loud：非 int（bool 同拒）TypeError、负数 ValueError（`step(0)`
        保持合法 no-op）。`run` 委托本方法 ⇒ 同闸覆盖。
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("step 的 n 必须是 int tick 数，收到 %r" % (n,))
        if n < 0:
            raise ValueError("step 的 n 须 >= 0，收到 %r" % (n,))
        for _ in range(n):
            self.ticks_stepped += 1
            self.wm.generate(horizon=1)               # ① 生成先验
            if external is not None:
                external(self.scene, self.wm.tick + 1)
            self.scene.step(n=1)                      # ② 物理结算（模型不可见内部）
            perceived = self.wm.perceive(observations=self._observe())  # ③ 观察（遮蔽注入点）
            v = self.wm.verify()                      # ④ 验证（外部观察者）
            if v["hit_rate"] is not None:
                self._rolling_rates.append(v["hit_rate"])
            self._growth_tick(v)                      # ⑤ 拓扑生长/回退
            self._wal("episode", {                    # ⑥ 留痕（全量快照）
                "nodes": self._snapshot_nodes(),
                "edges": self._snapshot_edges(),
                "hit_rate": v["hit_rate"], "hits": v["hits"],
                "total": v["total"], "pending": v["pending"],
                **({"identity": {"policy": self.wm.identity_policy,
                    **{key: perceived["identity"][key]
                       for key in ("accepted", "deferred", "rejected")}}}
                   if "identity" in perceived else {})})
        return self.state()

    def run(self, n: int = 10) -> Dict:
        """推演 n tick + 汇总（verify 事件落 WAL）。"""
        self.step(n=n)
        summary = {
            "ticks": int(n), "tick": self.wm.tick,
            "rolling_hit_rate": round(sum(self._rolling_rates)
                                      / len(self._rolling_rates), 4)
            if self._rolling_rates else None,
            "verified_ticks": len(self._rolling_rates),
            "unverified_ticks": max(0, self.ticks_stepped
                                    - len(self._rolling_rates)),
            "step_count_complete": self._step_count_complete,
            "growth_summary": {
                "born": sum(1 for g in self._growth_log
                            if g["event"] in ("growth", "re-grow")),
                "confirmed": sum(1 for g in self._growth_log
                                 if g["event"] == "confirm"),
                "reverted": sum(1 for g in self._growth_log
                                if g["event"] == "revert"),
                "active": len(self._hypotheses)}}
        self._wal("verify", summary)
        return {"status": "ok", **summary}

    # ---------- 拓扑生长（Overmann：结构生长非权重调整）----------

    def _anomaly_count(self, eid: str) -> int:
        """实体 eid 在最近 K tick 的 anomaly 次数（死区门控输入）。"""
        lo = self.wm.tick - self.K
        return sum(1 for a in self.wm._anomalies
                   if a["entity"] == eid and a["tick"] > lo)

    def _persistence(self, eid: str) -> Optional[float]:
        """方向持续性 = 净位移/路径长（定向运动 →1，随机游走 →0）。

        判据来源：经验标定（2026-10-10，本仓随机游走 null 采样；无理论章节）。
        net/path 的 null 分布强烈依赖样本数 n——n=10 时 p99≈0.76、max≈0.92，
        固定阈值 0.45 落在 null 尾部之内（21% 随机游走样本越过，60/60 seed
        触发通道②）；n=80 时 null p99≈0.25、max≈0.37（84400 样本），0.45 才
        落在 null 之上。故本估计器要求**整窗**样本（n == persistence_window）：
        样本不足（早期 tick / 遮蔽缺链）⇒ None，不给宽尾不可靠估计。窗口取
        80 是本判据成立的条件（`persistence_window` 调小会让 0.45 重回 null
        尾内、通道②对随机游走误报）。"""
        traj = [rec["entities"][eid]
                for rec in self.wm.history[-self.persistence_window:]
                if eid in rec["entities"]]
        if len(traj) < self.persistence_window:
            return None
        path = sum(math.dist(traj[i - 1], traj[i])
                   for i in range(1, len(traj)))
        if path < 1e-6:
            return None
        return math.dist(traj[0], traj[-1]) / path

    def _hit_for(self, verify_result: Dict, eid: str) -> Optional[bool]:
        for d in verify_result.get("details", []):
            if d["entity"] == eid:
                return d["hit"] if d["hit"] is not None else None
        return None

    def _traj(self, eid: str) -> List[Tuple[float, float, float]]:
        return [tuple(rec["entities"][eid])
                for rec in self.wm.history[-self.W:]
                if eid in rec["entities"]]

    def _growth_tick(self, verify_result: Dict) -> None:
        tick = self.wm.tick
        # 1) 已有假设：验证窗口推进（confirm / revert）
        for subject in list(self._hypotheses.keys()):
            h = self._hypotheses[subject]
            H = self.wm.nodes.get(h["node"])
            if H is None:                       # 被外部移除 → 清账
                self._hypotheses.pop(subject, None)
                continue
            if subject not in (self.wm._obs_snapshot or {}):
                # #1111：主体缺观测（被遮挡、真实观测快照没有它）时，验证窗口与
                # 假设置信均**等待新证据**——此时 verify() 正确返回 total=0，
                # 没有外部验证样本，推进窗口（candidate 假 revert / confirmed
                # 凭空加置信）都让假设验证失去「外部证据」锚。原门槛只覆盖
                # `conservative`，默认 `legacy` 未覆盖（issue 实测：candidate
                # 被 revert、confirmed 0.5→0.6）。
                continue
            hit = self._hit_for(verify_result, subject)
            node_A = self.wm.nodes.get(subject)
            away = False
            if node_A is not None:
                # 位移相对「假设目标方向」的余弦：>0.2 趋向 / <-0.2 背离
                dx = node_A.pos[0] - h["last_pos"][0]
                dz = node_A.pos[2] - h["last_pos"][2]
                tx, tz = H.pos[0] - h["last_pos"][0], H.pos[2] - h["last_pos"][2]
                dl, tl = math.hypot(dx, dz), math.hypot(tx, tz)
                if dl > 1e-6 and tl > 1e-6:
                    cos = (dx * tx + dz * tz) / (dl * tl)
                    if cos > 0.2:
                        h["toward"] += 1
                    if cos < -0.2:
                        h["away_streak"] += 1
                        away = True
                    else:
                        h["away_streak"] = 0
                else:
                    h["away_streak"] = 0
                h["last_pos"] = node_A.pos
            if h["phase"] == "candidate":
                h["ticks"] += 1
                if hit:
                    h["hits"] += 1
                need = self.verify_window * self.confirm_ratio
                if h["away_streak"] >= 3:
                    self._revert(h, "主体持续背离假设目标")
                elif h["ticks"] >= self.verify_window:
                    if h["toward"] >= need:
                        h["phase"] = "confirmed"
                        H.confidence = 0.5
                        ev = {"tick": tick, "event": "confirm",
                              "subject": self._alias_of(subject),
                              "hypothesis": self._alias_of(h["node"]),
                              "pos": list(H.pos),
                              "toward": h["toward"], "hits": h["hits"],
                              "window": h["ticks"],
                              "criterion": f"toward≥{need}（假设持续解释主体行为）"}
                        self._growth_log.append(ev)
                        self._wal("confirm", ev)
                    else:
                        self._revert(h, f"验证窗口趋向占比不足 "
                                        f"({h['toward']}/{h['ticks']}<{need})")
            else:  # confirmed：置信爬升至 0.7 封顶；位置持续跟踪；持续背离 → 回退
                H.confidence = min(0.7, H.confidence + 0.05)
                est = estimate_hidden_target(self._traj(subject), self.wm.size)
                if est is not None and est[1] > 0.5:
                    ex, ey, ez = est[0]
                    H.pos = (round(H.pos[0] + 0.5 * (ex - H.pos[0]), 2),
                             H.pos[1],
                             round(H.pos[2] + 0.5 * (ez - H.pos[2]), 2))
                    H.last_seen = tick
                if h["away_streak"] >= 4:
                    self._revert(h, "固化后主体持续背离（假设失效）")
        # 2) 新生长评估（无假设的已观测实体；双通道触发，确定性）
        for eid, n in list(self.wm.nodes.items()):
            if eid in self._hypotheses or n.attrs.get("hypothesis"):
                continue
            if n.last_seen != tick:
                continue
            # 通道①窄边界失准：anomaly 死区；通道②宽边界下的未解释结构：
            # 模型按随机行为预测（cons<阈值=承认无知）但方向持续性超随机游走
            trig = None
            if self._anomaly_count(eid) >= self.deadzone:
                trig = f"anomaly≥{self.deadzone}/last{self.K}ticks"
            else:
                cons, _ = self.wm._motion_stats(eid, 8)
                per = self._persistence(eid)
                if (cons < self.wm.entropy_threshold and per is not None
                        and per >= self.persistence_min):
                    trig = f"stochastic_mask+structure(cons={cons},per={per:.2f})"
                elif cons >= self.wm.entropy_threshold:
                    # #2584 后新形态：转向证据闸挡下高一致直线外推（mode 落
                    # stochastic）——模型自认直线模型失效，结构信号改由
                    # estimate_hidden_target 的质量闸把关（per 在该形态下
                    # 常为 None：直线段的 toward 记账无从谈起）。
                    # 专属信号 = cons 高 **且** 本 tick 预测确实落了 stochastic
                    # （健康 directed 实体 cons 同样高但 mode 是 noisy——无 mode
                    # 核验会对着健康实体乱生长，test_memory_world_scenarios 实测）。
                    last = (self.wm._last_prediction or {}).get(eid) or {}
                    if (last.get("mode") == "bounded_stochastic"
                            and last.get("observation_age") == 0):
                        trig = f"gate_blocked+structure(cons={cons:.2f})"
            if trig is None:
                continue
            est = estimate_hidden_target(self._traj(eid), self.wm.size)
            if est is None or est[1] <= 0.5:
                continue
            pos, quality = est
            self._grow(eid, pos, quality, trigger=trig)

    def _grow(self, subject: str, pos: Tuple[float, float, float],
              quality: float, trigger: str = "") -> None:
        """生长假设实体 H + seek(subject→H) 关系边（拓扑事件，WAL 留痕）。

        结构生长非权重调整：若主体已有出边（旧关系解释），新边生长时旧边
        被取代（superseded 留痕——纠正链语义，不做静默修改）；若主体已有
        假设（re-grow），旧假设先按同一纪律摘除。
        """
        tick = self.wm.tick
        hid = f"hyp_{subject}_{tick}"
        old = self._hypotheses.pop(subject, None)
        if old is not None:                     # re-grow：摘除旧假设
            self.wm.nodes.pop(old["node"], None)
            self.wm._conditions.pop(old["node"], None)
            # 摘除**所有与该假设关联**的边（入边 + 出边）。只删 target==hid
            # 会漏掉假设节点自身长出的出边（world_model.infer_patterns 在假设
            # 节点进历史时会为它推关系边），残留悬空边（源/目标已不在 nodes）。
            self.wm.edges = [e for e in self.wm.edges
                             if e.target != old["node"]
                             and e.source != old["node"]]
        superseded = [e.to_dict() for e in self.wm.edges if e.source == subject]
        self.wm.nodes[hid] = WMNode(
            eid=hid, category="hidden_target", pos=pos, confidence=0.3,
            first_seen=tick, last_seen=tick,
            attrs={"hypothesis": True, "subject": subject,
                   "born_tick": tick, "phase": "candidate"})
        self.wm._conditions[hid] = {
            "observation_tool": "simloop_growth",
            "inferred_from": "ray_convergence",
            "time_window": [tick, tick],
            "existence_constraint": "假设存在中（验证窗口内）",
            "fitness": quality}
        self.wm.edges = [e for e in self.wm.edges if e.source != subject]
        self.wm.edges.append(WMEdge(source=subject, relation="seek",
                                    target=hid, confidence=0.4,
                                    evidence="inferred"))
        node_A = self.wm.nodes[subject]
        self._hypotheses[subject] = {
            "_subject": subject, "node": hid, "phase": "candidate",
            "born_tick": tick, "ticks": 0, "hits": 0, "toward": 0,
            "away_streak": 0, "last_pos": tuple(node_A.pos)}
        ev = {"tick": tick, "event": "growth",
              "subject": self._alias_of(subject),
              "hypothesis": self._alias_of(hid),
              "pos": list(pos), "fitness": quality,
              "trigger": trigger,
              "superseded": superseded}
        self._growth_log.append(ev)
        self._wal("growth", ev)

    def _revert(self, h: Dict, reason: str) -> None:
        """回退假设（验证不成立不固化）；anomaly 留痕不删。

        摘除**所有与该假设关联**的边（入边 + 出边）：只删 target==hid 会漏掉
        假设节点自身的出边，残留悬空边（源/目标已不在 nodes，graph()/WAL
        快照仍会导出它）。
        """
        hid = h["node"]
        ev = {"tick": self.wm.tick, "event": "revert",
              "subject": self._alias_of(h.get("_subject", "")),
              "hypothesis": self._alias_of(hid),
              "pos": list(self.wm.nodes[hid].pos)
              if hid in self.wm.nodes else None,
              "reason": reason}
        self.wm.nodes.pop(hid, None)
        self.wm._conditions.pop(hid, None)
        self.wm.edges = [e for e in self.wm.edges
                         if e.target != hid and e.source != hid]
        self._hypotheses.pop(h.get("_subject", ""), None)
        self._growth_log.append(ev)
        self._wal("revert", ev)

    # ---------- 快照与回放 ----------

    def _snapshot_nodes(self) -> Dict:
        out = {}
        for eid, n in self.wm.nodes.items():
            key = self._alias_of(eid)
            out[key] = {"category": n.category, "pos": list(n.pos),
                        "confidence": round(n.confidence, 3),
                        "behavior_inferred": n.behavior_inferred,
                        "hypothesis": bool(n.attrs.get("hypothesis"))}
            if n.attrs.get("hypothesis"):
                out[key]["phase"] = self._hypotheses.get(
                    n.attrs.get("subject", ""), {}).get("phase", "unknown")
        return out

    def _snapshot_edges(self) -> List[Dict]:
        return [{"source": self._alias_of(e.source), "relation": e.relation,
                 "target": self._alias_of(e.target),
                 "confidence": round(e.confidence, 3),
                 "evidence": e.evidence} for e in self.wm.edges]

    def replay(self, records: Optional[List[Dict]] = None) -> Dict:
        """WAL 顺序重放：episode 全量快照覆盖式推进 → 重建终态。
        一致性判据：重建终态 == 当前 graph()（WAL 忠实记录世界图演化）。"""
        state = {"tick": 0, "nodes": {}, "edges": [], "episodes": 0}
        for r in (records if records is not None else self.wal):
            if r.get("kind") == "episode":
                state = {"tick": r["tick"], "nodes": r["payload"]["nodes"],
                         "edges": r["payload"]["edges"],
                         "episodes": state["episodes"] + 1}
        return state

    def replay_consistent(self) -> bool:
        """回放重建终态与当前世界图逐节点逐边一致。"""
        state = self.replay()
        live = self._snapshot_nodes()
        if set(state["nodes"]) != set(live):
            return False
        for eid, n in live.items():
            s = state["nodes"].get(eid, {})
            if (s.get("category") != n["category"]
                    or s.get("pos") != n["pos"]
                    or s.get("behavior_inferred") != n["behavior_inferred"]
                    or s.get("hypothesis") != n["hypothesis"]):
                return False
        live_edges = {(e["source"], e["relation"], e["target"])
                      for e in self._snapshot_edges()}
        wal_edges = {(e["source"], e["relation"], e["target"])
                     for e in state["edges"]}
        return live_edges == wal_edges

    # ---------- 装载环（认知图 → 世界图先验）----------

    @staticmethod
    def parse_seed_entity(line: str):
        """解析 flush 载荷实体行：`- entity: {category} id={eid} pos=(x, y, z) …`。

        flush 写出的类别是裸文本（无引号、无转义），类别可含空格。按分隔标记
        定位（` id=` / ` pos=(` / `)`）而非按空格裸切——裸切会把多词类别截成
        首词、错位字段（写读不对称 = 持久化往返损坏）。
        """
        if not line.strip().startswith("- entity:"):
            return None
        try:
            seg = line.strip()[len("- entity:"):].strip()
            if " id=" not in seg or " pos=(" not in seg:
                return None
            # #2541：写侧格式是 `- entity: {category} id={eid} pos=(...)`，类别是
            # **裸文本**（`add_entity` 只要求非空 str，可含 `" id="`）。`split(" id=", 1)`
            # 取第一个标记 ⇒ 类别 `a id=b` 被读成 `a`、eid 变成 `b id=scene_...`
            # （实测），即写→读往返损坏。从**最后一个** `" id="` 切：写侧固定把
            # `id=` 放在类别之后、`pos=` 之前，故最后一个标记才是真分隔符。
            category, rest = seg.rsplit(" id=", 1)
            eid, rest = rest.split(" pos=(", 1)
            pos_seg = rest.split(")", 1)[0]
            pos = tuple(float(v) for v in pos_seg.split(","))
            if len(pos) != 3:
                return None
            return {"category": category.strip(), "eid": eid.strip(),
                    "pos": (pos[0], pos[1], pos[2])}
        except (IndexError, ValueError):
            return None

    def load_priors(self, mdcg_root: str = "", limit: int = 20, brain=None,
                    memory_id: Optional[str] = None) -> Dict:
        """认知图 contextual 层（tags 含 wm_simloop 的节点）→ 世界图实体先验。

        诚实边界：v1 只重建位置+类别先验（行为不重建，落 wander 缺省）。
        世界尺寸必须与目标循环的模型及物理场景一致；此 API 不重建或缩放 SceneSimulator。

        #247（成立）：两处口径错误——
          · 根来源：`os.environ.get("MDCG_ROOT", mdcg_root or "")` 让**环境变量
            压过调用方显式传入的 `mdcg_root`**（显式参数被静默丢弃）；
            改为「显式参数优先，缺省回落 MDCG_ROOT」，与 CLI `--root` 缺省读
            `MDCG_ROOT`（tools/coggraph/export_coggraph.py:124）同口径。
          · 上限：`limit` 只在外层文件循环检查，内层逐行 `seeded.append` 无
            上限 ⇒ 单个文件可种入任意多条实体，`limit` 名存实亡。
            改为内层循环同样以 `limit` 封顶。
        判据来源：经验标定（本件 #247，仓内无「simloop 先验装载上限」的理论
        章节；docs/theory/世界模型与语义时空图_完整理论整理与实现路线.md
        未涉及）。削掉的判别力：无（两处均为「参数本应生效而未生效」）。
        """
        if brain is not None:
            store = getattr(brain, "store", brain)
            snapshots = []
            if memory_id is not None:
                block = store.read_content(memory_id).partition("\n```lingshu-world\n")[2]
                snapshots.append((memory_id, json.loads(block.partition("\n```")[0])))
            else:
                memories = store.get_nodes_by_tag("wm_simloop", limit=200,
                                                  seed_query="世界模型推演循环记忆", view="receipt")
                for memory in memories:
                    block = memory.content.partition("\n```lingshu-world\n")[2]
                    if block:
                        snapshots.append((memory.id, json.loads(block.partition("\n```")[0])))
            if not snapshots:
                return {"status": "ok", "seeded": 0, "entities": [], "memory_id": None}
            memory_id, state = max(snapshots, key=lambda item: item[1]["saved_at"])
            schema = state["schema"]
            if schema not in ("lingshu.world-prior.v1", "lingshu.world-prior.v2"):
                raise ValueError("不支持的世界模型经验格式")
            # 先验的预测边界必须与要继续推进的物理场景一致。恢复只替换模型
            # 表征，不重建/缩放 SceneSimulator；尺寸不一致就不能安全发布候选。
            prior_size = state.get("size")
            if (isinstance(prior_size, bool) or not isinstance(prior_size, int)
                    or prior_size <= 0):
                raise ValueError("世界模型经验 size 必须是正整数，收到 %r" % (prior_size,))
            model_size = self.wm.size
            model_world_size = self.wm.world.world.size
            scene_size = self.scene.world.size
            if not (prior_size == model_size == model_world_size == scene_size):
                raise ValueError(
                    "世界模型经验 size 与当前模型/物理世界不一致："
                    "prior=%r model=%r model_world=%r scene=%r"
                    % (prior_size, model_size, model_world_size, scene_size))
            selected = list(state["nodes"].items())[:max(0, limit)]
            # 先构建独立候选；后段字段或历史投影失败时，活动模型必须仍可继续使用。
            candidate = copy(self.wm)
            candidate.set_identity_policy(state["identity_policy"]
                                          if schema == "lingshu.world-prior.v2" else "legacy")
            # 坐标口径决定恢复经验的位置怎样参与后续预测，是逐模型的运行语义。
            # 旧 v1/v2 载荷没有此字段；保留候选模型按当前进程默认初始化得到的
            # 口径（通常 bounded，也可能来自显式环境声明），不把旧格式解释成一次
            # 显式 bounded 重置。新载荷在候选上走同一公开校验器，非法声明在发布前失败。
            coord_frame = state.get("coord_frame")
            if "coord_frame" in state:
                if not isinstance(coord_frame, dict) or "frame" not in coord_frame:
                    raise ValueError("世界经验坐标口径必须包含有效的 frame 对象")
                candidate.set_coord_frame(
                    coord_frame["frame"],
                    boundary=coord_frame.get("boundary"),
                    quantize=coord_frame.get("quantize"),
                )
            if schema == "lingshu.world-prior.v2":
                validate_history(state["history"], state["nodes"])
            candidate.nodes = {eid: WMNode(**{**node, "pos": tuple(node["pos"])})
                               for eid, node in selected}
            candidate.edges = [WMEdge(**edge) for edge in state["edges"]
                               if edge["source"] in candidate.nodes and edge["target"] in candidate.nodes]
            candidate._conditions = {eid: state["conditions"][eid] for eid in candidate.nodes
                                     if eid in state["conditions"]}
            candidate.history = [{**frame, "entities": {eid: pos for eid, pos in frame["entities"].items()
                                                        if eid in candidate.nodes}}
                                 for frame in state.get("history") or []]
            # 轨迹缓冲不随载荷持久化（它只是观测历史按 eid 的投影）。不重建时
            # 生成端的 static/smooth 判据读到空缓冲，"两侧预测一致"这条经验恢复
            # 契约就会被判据自身的记账差异打破（实测：smooth_blocked 由
            # speed_near_zero 变成 not_enough_samples）。载荷缺 "history" 时保持空。
            candidate.restore_trajectory_from_history()
            if schema == "lingshu.world-prior.v2":
                # 配对误差和旋转是派生缓存，不得沿用恢复前另一段身份关联的读数。
                candidate._err_ovr = {}
                candidate._rot_buf = {}
                candidate._rot_stats = {"perceive_calls": 0, "quats": 0}
            candidate.tick = state["tick"]
            candidate.size = state["size"]
            candidate._motion_estimates = {eid: tuple(value) for eid, value in state["motion_estimates"].items()
                                          if eid in candidate.nodes}
            candidate._motion_directions = {eid: tuple(value) for eid, value in state["motion_directions"].items()
                                           if eid in candidate.nodes}
            candidate.relation_history = state["relation_history"]
            candidate._patterns = {}
            # 记忆是先验，不是新观测或本轮生成；验证必须等外部下一帧。
            candidate._obs_snapshot = candidate._obs_tick = candidate._pred_tick = None
            candidate._last_prediction = {}
            candidate._forecasts_due = {}
            candidate._compare = {}
            candidate._anomalies = []
            restored_hypotheses = {eid: h for eid, h in state["hypotheses"].items()
                                   if eid in candidate.nodes and h["node"] in candidate.nodes}
            restored_rates = state["rolling_rates"]
            # 旧载荷只知道有验证读数的轮次。模型 tick 还计入了外部感知，不能补齐总轮次。
            verified = len(restored_rates)
            has_step_total = "ticks_stepped" in state
            restored_steps = state.get("ticks_stepped", verified)
            step_count_complete = state.get("step_count_complete", has_step_total)
            if type(restored_steps) is not int or restored_steps < verified:
                raise ValueError("世界模型经验 ticks_stepped 必须是至少等于已验证轮次的整数")
            if type(step_count_complete) is not bool or (step_count_complete and not has_step_total):
                raise ValueError("世界模型经验 step_count_complete 无效或缺少 ticks_stepped")
            # 保留外部持有的同一模型对象；全部可失败的恢复步骤已完成。
            self.wm.__dict__.update(candidate.__dict__)
            self._hypotheses = restored_hypotheses
            self._rolling_rates = restored_rates
            self.ticks_stepped = restored_steps
            self._step_count_complete = step_count_complete
            return {"status": "ok", "seeded": len(selected), "memory_id": memory_id,
                    "truncated": len(selected) < len(state["nodes"]),
                    "entities": [{"source": memory_id, "eid": eid, "seeded_id": eid,
                                   "category": node["category"], "pos": node["pos"]}
                                  for eid, node in selected],
                    "note": "脑侧经验已恢复为内部先验；等待外部观测验证"}
        root = mdcg_root or os.environ.get("MDCG_ROOT", "")
        seeded = []
        ctx = os.path.join(root, "contextual")
        if root and os.path.isdir(ctx):
            for fn in sorted(os.listdir(ctx)):
                if len(seeded) >= limit:
                    break
                path = os.path.join(ctx, fn)
                if not fn.endswith(".md") or not os.path.isfile(path):
                    continue
                try:
                    # #600（#412/#437 BOM 族的漏网读取点）：contextual/*.md 与
                    # coggraph 读的是同一语料——带 BOM 的笔记在 encoding="utf-8"
                    # 下首字符是 ﻿，startswith("---") 判否 ⇒ 整篇静默跳过
                    # （先验不载入、无任何信号）。utf-8-sig 对无 BOM 文件逐字节
                    # 等价、仅在 BOM 在场时剥掉它；#437 已按此口径修过 coggraph
                    # 四处读取点，本处为库内漏网的第五处。
                    text = open(path, encoding="utf-8-sig").read()
                except OSError:
                    continue
                fm = text.split("---")[1] if text.startswith("---") else ""
                if "wm_simloop" not in fm.split("tags:")[-1][:200]:
                    continue
                for line in text.splitlines():
                    if len(seeded) >= limit:      # #247：内层同样封顶
                        break
                    e = self.parse_seed_entity(line)
                    if e:
                        new_id = self.scene.add_entity(
                            e["category"], behavior="wander", pos=e["pos"])
                        seeded.append({"source": fn, **e, "seeded_id": new_id})
        return {"status": "ok", "mdcg_root": root, "seeded": len(seeded),
                "entities": seeded,
                "note": "v1 只重建位置+类别先验（行为不重建）"}

    # ---------- 回写环（WAL → 认知图 contextual 载荷）----------

    def flush_payloads(self, out_path: Optional[str] = None, brain=None,
                       overwrite: bool = True) -> Dict:
        """推演结果 → 认知图 contextual 节点载荷（frontmatter + 正文）。

        对齐 data/mdcg/contextual/arc_agi_ls20_*.md 先例格式；
        v1 不旁路写真源——真实摄取走 mdcg 正规通道（cg write/ingest）。

        issue #324：`out_path` 落盘改**原子写**（同目录临时文件 + `os.replace`）——
        旧实现 `open(out_path, "w")` 先截断再写，中途失败即留下截断坏档。
        路径**白名单**不在此层：本方法是调用方已持有对象时的库 API；模型驱动面
        经 `SpacetimeMemoryEngine.wm_simloop("flush")` 进入，越界闸在门面侧
        （`_confine_simloop_out_path`）。边界（如实标注）：`os.replace` 保证
        「目标文件要么是旧内容、要么是完整新内容」，**不**保证掉电后元数据已落盘
        （未做目录 fsync；Windows 上亦无法对目录取句柄）。

        issue #480（安全 P0）：`overwrite=False`（门面写文件时的默认语义）改用
        **`os.open(O_CREAT | O_EXCL | O_WRONLY)` 排他创建**（目标已存在即抛
        `FileExistsError`）——**不覆盖**既有 `.md`（尤其认知图真源的受保护节点）。
        `O_EXCL` 使「判定存在性」与「创建」是**同一次**内核调用 ⇒ 无先查后建的
        TOCTOU 窗口；写中途失败则清理半截新档。直调库 API 默认仍为
        `overwrite=True`（覆盖式语义保留，见 #324 守卫）。
        """
        self._flush_count += 1
        g = self.wm.graph()
        wid = f"simloop-{self._flush_count}"
        fm = {
            "id": f"wm_simloop_{wid}_t{self.wm.tick}",
            "layer": "contextual", "modality": "text",
            "tags": ["wm_simloop", f"world:{wid}", f"tick:{self.wm.tick}"],
            "condition_space": json.dumps({
                "time_window": [round(self._clock(), 3), round(self._clock(), 3)],
                "observation_tool": "wm_simloop",
                "wal_seq_range": [0, max(0, self._seq - 1)]}, ensure_ascii=False),
            "confidence": 0.6, "importance": 0.5,
            "created_at": round(self._clock(), 3),
            "edges": [], "evidence_count": 0, "positive_evidence": 0,
            "negative_evidence": 0, "protected": False,
            "sensitivity": "internal", "verification_basis": "wal_replay" if self.wal else "observation_history",
            "non_applicable_conditions": []}
        lines = [f"# 世界模型推演循环记忆 - {wid} (tick {self.wm.tick})", "",
                 f"## 世界快照 (tick={self.wm.tick})"]
        for eid, n in g["nodes"].items():
            tag = "hypothesis" if n.get("attrs", {}).get("hypothesis") else "entity"
            lines.append(f"- {tag}: {n['category']} id={eid} "
                         f"pos=({n['pos'][0]}, {n['pos'][1]}, {n['pos'][2]}) "
                         f"confidence={round(n['confidence'], 3)}")
        rate = round(self._rolling_rates[-1], 4) if self._rolling_rates else None
        # 双契约并存：无读数时数值槽位保持 main 的 `None` 写法（tests/
        # test_world_observation_contracts.py 断言 "命中率: None"），「暂无验证读数」
        # 只作括号说明（tests/test_world_feedback.py 断言该标记存在）。
        reading = f"{rate}（暂无验证读数）" if rate is None else rate
        step_count_note = "" if self._step_count_complete else "（总轮次为已知下限）"
        lines += ["", f"最近已验证轮次命中率: {reading} | "
                  f"已验证轮次 {len(self._rolling_rates)}/{self.ticks_stepped}{step_count_note} | "
                  f"节点 {g['node_count']} | "
                  f"边 {g['edge_count']} | WAL {self._seq} 条",
                  f"growth: born={sum(1 for x in self._growth_log if x['event'] in ('growth', 're-grow'))} "
                  f"confirmed={sum(1 for x in self._growth_log if x['event'] == 'confirm')} "
                  f"reverted={sum(1 for x in self._growth_log if x['event'] == 'revert')}"]
        if self._growth_log:
            lines.append("")
            for ev in self._growth_log[-5:]:
                lines.append(f"- {ev['event']}@{ev['tick']}: "
                             f"{ev.get('subject')}→{ev.get('hypothesis')} "
                             f"{ev.get('reason', ev.get('criterion', ''))}")
        confirmed = {subject: h for subject, h in self._hypotheses.items()
                     if h["phase"] == "confirmed"}
        confirmed_ids = {h["node"] for h in confirmed.values()}
        nodes = {eid: {k: v for k, v in node.items() if k != "conditions"}
                 for eid, node in g["nodes"].items()
                 if not node["attrs"].get("hypothesis") or eid in confirmed_ids}
        for eid in confirmed_ids:
            nodes[eid]["attrs"]["phase"] = "confirmed"
        qualified = (self.wm.identity_policy != "legacy"
                     or any("identity_readings" in frame for frame in self.wm.history))
        state = {"schema": "lingshu.world-prior.v2" if qualified else "lingshu.world-prior.v1",
                 "saved_at": fm["created_at"],
                 "tick": self.wm.tick, "size": self.wm.size, "nodes": nodes,
                 "edges": [e for e in g["edges"] if e["source"] in nodes and e["target"] in nodes],
                 "conditions": {eid: g["nodes"][eid]["conditions"] for eid in nodes},
                 "history": self.wm.history,
                 "motion_estimates": self.wm._motion_estimates,
                 "motion_directions": self.wm._motion_directions,
                 "relation_history": self.wm.relation_history,
                 "hypotheses": confirmed, "rolling_rates": self._rolling_rates,
                 "ticks_stepped": self.ticks_stepped,
                 "step_count_complete": self._step_count_complete,
                 "last_verification": self.wm._compare}
        # 只序列化显式逐模型覆盖。未覆盖时，接收端应使用自己的有效模块默认；
        # 这也使旧 v1/v2 归档缺该字段时继续按各自进程的默认策略工作。
        coord_override = getattr(self.wm, "_wm_coord", None)
        if isinstance(coord_override, dict):
            coord = coord_frame_status(self.wm)
            state["coord_frame"] = {key: coord[key]
                                    for key in ("frame", "boundary", "quantize")}
        if qualified:
            state["identity_policy"] = self.wm.identity_policy
        lines += ["", "## 可恢复的观测经验（内部先验）", "```lingshu-world",
                  json.dumps(state, ensure_ascii=False), "```"]
        body = "\n".join(lines)
        md = ("---\n" + "\n".join(
            f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else json.dumps(v, ensure_ascii=False)}"
            for k, v in fm.items()) + "\n---\n" + body + "\n")
        payload = {"id": fm["id"], "frontmatter": fm, "body_md": md}
        written = None
        if out_path:
            # issue #324（数据丢失面）：旧实现 `open(out_path, "w")` **先截断再写**
            # ⇒ 写中途失败即把目标文件毁成空/半截（先毁后写），且无原子性。
            # 修法：同目录临时文件写完再 `os.replace` 换入（原子、覆盖式语义保留）。
            # 越界/白名单闸在门面侧（`SpacetimeMemoryEngine._confine_simloop_out_path`）——
            # 本方法是被 Python 直接持有的库 API，不做路径白名单（调用方已持对象）。
            # 判据来源：经验标定（本件 #324）——口径取「临时文件 + os.replace」；
            # 追不到更早出处。
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            if overwrite:
                # #324 口径：临时文件 + os.replace（原子、覆盖式语义保留）
                # #498（#324 修复的副作用）：`os.replace` 把目标换成**新 inode**
                # ⇒ ①不继承旧档刻意收紧的权限位（如运维设的 `0600` 被静默放宽成
                #   `0644`）；②目标是符号链接时替换的是**链接本身**（链接被换成
                #   普通档，链接指向的真实产物不再更新）。旧实现
                #   `open(out_path, "w")` 截断写同一 inode，两者都保留。
                # 修法：目标先 `realpath` 穿透链接（临时档建在真实目标同目录 ⇒
                # 同卷原子性不丢），`os.replace` 前把旧档权限位拷到临时档
                # （目标不存在则跳过，用 umask 默认）。返回值仍回报调用方给的
                # `out_path`（对外契约不变）。边界：只搬权限位，不搬属主/属组。
                target_path = os.path.realpath(out_path)
                tmp_path = "%s.tmp-%s" % (target_path, uuid.uuid4().hex[:8])
                try:
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        f.write(md)
                    try:
                        os.chmod(tmp_path, os.stat(target_path).st_mode & 0o7777)
                    except FileNotFoundError:
                        pass
                    os.replace(tmp_path, target_path)
                except BaseException:
                    try:
                        if os.path.exists(tmp_path):
                            # #498 反向腿：临时件可能刚被 chmod 成旧档的**只读位**——
                            # Windows 上只读档删不掉（`os.remove` ⇒ PermissionError）
                            # ⇒ 失败路径留下 `.tmp-` 残件。清理前先尽力恢复可写
                            # （POSIX 上 unlink 只看目录权限，此步无害）。
                            try:
                                os.chmod(tmp_path, 0o600)
                            except OSError:
                                pass
                            os.remove(tmp_path)
                    except OSError:
                        pass
                    raise
            else:
                # #480（安全 P0）：**O_EXCL 排他创建**——目标已存在即
                # `FileExistsError`，**不覆盖**既有 `.md`（尤其认知图真源里
                # 受保护的节点文件）。`O_EXCL` 使「判定存在性」与「创建」原子，
                # 不存在先查后建的 TOCTOU 窗口。写中途失败则清理半截新档。
                fd = os.open(out_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(md)
                except BaseException:
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
                    raise
            written = out_path
        memory_id = None
        if brain is not None:
            memory_id = brain.engine.add_perception(
                md, importance=fm["importance"], tags=fm["tags"],
                condition_space=json.loads(fm["condition_space"]),
                role="tool-output", skip_dedup=True).id
        return {"status": "ok", "payload": payload, "written": written,
                "memory_id": memory_id,
                "note": "经验已经 MCP 摄取" if memory_id else "载荷已生成；可通过 brain 参数经 MCP 摄取"}

    # ---------- 报告 ----------

    def growth_events(self, limit: int = 20) -> List[Dict]:
        # #2544：`max(1, int(limit))` 是第三种 limit 语义（0 → 返回 1 条），
        # 与同仓 `_normalize_limit`（#1795/#658：None/负数=全量、0=空）相反，
        # 也与同门面 `wal` 的 Python 负切片不一致。此处统一：0=空、负数=全量。
        _lim = int(limit)
        if _lim == 0:
            return []
        return self._growth_log[-_lim:] if _lim > 0 else list(self._growth_log)

    def report(self) -> Dict:
        g = self.wm.graph()
        return {"status": "ok", "tick": self.wm.tick,
                "node_count": g["node_count"], "edge_count": g["edge_count"],
                "anomaly_count": g["anomaly_count"],
                "rolling_hit_rate": round(sum(self._rolling_rates)
                                          / len(self._rolling_rates), 4)
                if self._rolling_rates else None,
                "verified_ticks": len(self._rolling_rates),
                "unverified_ticks": max(0, self.ticks_stepped
                                        - len(self._rolling_rates)),
                "step_count_complete": self._step_count_complete,
                "hypotheses_active": len(self._hypotheses),
                "growth_events": len(self._growth_log),
                "wal_records": len(self.wal),
                "replay_consistent": self.replay_consistent()}

    def state(self) -> Dict:
        return {"status": "ok", "tick": self.wm.tick,
                "nodes": len(self.wm.nodes), "edges": len(self.wm.edges),
                "wal": len(self.wal),
                "hypotheses": {k: {"node": v["node"], "phase": v["phase"]}
                               for k, v in self._hypotheses.items()},
                "masked": sorted(self._mask)}


if __name__ == "__main__":
    # 自测：漂移正弦遮蔽目标（确定性外部世界，模型只见追逐者轨迹）
    # 通道②要求整窗（persistence_window=80）样本，故场景须让追逐者持续移动
    # 至少一个窗口——场地取 48、速度降到 0.5，避免 ~27 tick 就顶到边界静止
    # （静止后 path≈0、持续性无估计，通道②无从触发）。
    import math as _m
    sl = SimulationLoop(size=48, wal_path=None)
    sl.scene.create_scene(trees=0, water=False)
    t = sl.scene.add_entity("rabbit", behavior="wander", pos=(6, 1.5, 13), speed=0.0)
    a = sl.scene.add_entity("wolf", behavior="seek", goal=t,
                            pos=(2, 1.5, 13), speed=0.5)
    sl._mask = {t}
    sl.wm.perceive(observations=sl._observe())

    def drifting(scene, tick):
        scene.entities[t].pos = (3.0 + 0.3 * tick
                                 + 2.5 * _m.sin(tick * 0.45), 1.5, 13.0)

    sl.step(n=1)
    sl.step(n=140, external=drifting)
    rep = sl.report()
    H = [n for n in sl.wm.nodes.values() if n.attrs.get("hypothesis")]
    print("replay_consistent:", rep["replay_consistent"],
          "| hypotheses:", rep["hypotheses_active"],
          "| growth:", [(g["event"], g["tick"], g.get("trigger", ""))[:2]
                        for g in sl._growth_log])
    for h in H:
        print("H:", h.eid, h.pos, "conf:", h.confidence,
              "| dist(H,T):", round(_m.dist(h.pos, sl.scene.entities[t].pos), 2))
    print("T:", sl.scene.entities[t].pos, "| A:", sl.scene.entities[a].pos)
    print("SELF_TEST_DONE")
