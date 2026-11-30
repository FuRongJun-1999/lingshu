# -*- coding: utf-8 -*-
"""evidence · 证据汇总与确认分级（W4-3）。

对齐 `anchored_verification.VerificationLevel`（weak/strong/stable）与
v3.4 §2.9.1b 的语义：

    weak   ：单通道 / 少视角 / 有冲突 —— 只能"暂采信"
    strong ：多视角几何一致 + 通道间不矛盾 —— "可采信"
    stable ：强证据 **且跨时间稳定**（多个 tick 维持一致）—— "已确认"

★ 最后一条是本模块存在的理由：**一次多视角一致不等于 stable**。
  仓库里 `stable_lease` 已经用 TTL 表达这层意思；这里把它变成可测试的判据：
  没有 `time` 跨度（只有单 tick 观测）时，最高只能给 `strong`，不许给 `stable`。

零依赖。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

LEVELS = ("weak", "strong", "stable")


def grade(*, n_views: int, n_channels: int, geom_rms_m: Optional[float],
          n_ticks: int = 1, conflict: bool = False,
          rms_strong_m: float = 0.10) -> Dict[str, Any]:
    """按判据给确认分级，并返回**理由链**（可审计，不是拍脑袋）。

    返回 {level, rationale:[...], blocked_by:[...]}；`blocked_by` 明确写出
    "为什么没到更高一级"——这是反通胀的关键：不给升级留模糊空间。
    """
    rationale: List[str] = []
    blocked: List[str] = []

    if conflict:
        rationale.append("通道间存在冲突 ⇒ 直接判 weak")
        return {"level": "weak", "rationale": rationale,
                "blocked_by": ["通道冲突"]}

    if n_views < 2:
        rationale.append("视角数 %d < 2 ⇒ weak（单视角无法三角化）" % n_views)
        return {"level": "weak", "rationale": rationale,
                "blocked_by": ["视角不足（需 ≥2）"]}

    if geom_rms_m is None:
        rationale.append("无几何残差读数 ⇒ weak（无法判几何一致性）")
        return {"level": "weak", "rationale": rationale,
                "blocked_by": ["缺几何残差"]}

    geom_ok = geom_rms_m <= rms_strong_m
    rationale.append("几何残差 %.4f m %s 阈值 %.2f m"
                     % (geom_rms_m, "≤" if geom_ok else ">", rms_strong_m))
    if not geom_ok:
        blocked.append("几何残差超阈值（需 ≤%.2f m）" % rms_strong_m)

    multi_view_ok = n_views >= 2
    multi_channel_ok = n_channels >= 2
    rationale.append("视角数 %d（多视角 %s）；通道数 %d（多通道 %s）"
                     % (n_views, "✓" if multi_view_ok else "✗",
                        n_channels, "✓" if multi_channel_ok else "✗"))

    if geom_ok and multi_view_ok:
        level = "strong"
        rationale.append("多视角 + 几何一致 ⇒ strong")
    else:
        return {"level": "weak", "rationale": rationale, "blocked_by": blocked}

    # stable 需要跨时间
    if n_ticks >= 2:
        rationale.append("跨 %d 个 tick 维持一致 ⇒ stable" % n_ticks)
        return {"level": "stable", "rationale": rationale, "blocked_by": []}
    blocked.append("仅单 tick 观测（stable 需 ≥2 tick 维持一致）")
    rationale.append("单 tick ⇒ 最高 strong")
    return {"level": "strong", "rationale": rationale, "blocked_by": blocked}


def summarize(ent: Dict[str, Any], *,
              rms_strong_m: float = 0.10) -> Dict[str, Any]:
    """从 P4 entity 汇总证据（不改 entity，只读）。

    通道数由 `evidence.credibility` 的键数给出（visual/geometry/... 各算一通道）；
    视角数取 `provenance` 里不同 view 的个数；
    tick 数取 provenance 里不同 tick 的个数（缺 tick 记为 1 个）。
    """
    ev = ent.get("evidence") or {}
    prov = ev.get("provenance") or []
    views = {p.get("view") for p in prov if p.get("view") is not None}
    ticks = {p.get("tick") for p in prov if p.get("tick") is not None}
    cred = ev.get("credibility") or {}
    n_channels = len(cred)
    geom = cred.get("geometry")
    rms = None
    attrs = ent.get("attrs") or {}
    if attrs.get("ray_rms_m") is not None:
        rms = float(attrs["ray_rms_m"])
    elif geom is not None and geom > 0:
        # credibility.geometry = 1/(1+rms) ⇒ 反解
        rms = round(1.0 / float(geom) - 1.0, 6)

    g = grade(n_views=len(views), n_channels=n_channels, geom_rms_m=rms,
              n_ticks=max(1, len(ticks)), conflict=bool(ev.get("conflict")),
              rms_strong_m=rms_strong_m)
    return {"entity": ent.get("eid"), "n_views": len(views),
            "n_ticks": max(1, len(ticks)), "n_channels": n_channels,
            "geom_rms_m": rms, **g}


def summarize_all(entities: Sequence[Dict[str, Any]], **kw) -> Dict[str, Any]:
    """批量汇总，给出各级计数（验收时看这个）。"""
    rows = [summarize(e, **kw) for e in entities]
    counts = {lv: sum(1 for r in rows if r["level"] == lv) for lv in LEVELS}
    return {"n": len(rows), "counts": counts, "rows": rows}
