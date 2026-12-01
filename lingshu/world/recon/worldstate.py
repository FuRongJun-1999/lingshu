# -*- coding: utf-8 -*-
"""worldstate · 单一世界表征 + 5 种旧表示的适配器（W0-2）。

动机（架构 v2.1 §4.2）：仓内世界被 5 种互不转换的类型表示
（`Object3D / SemanticAnchor / VoxelEntity / WMNode / SceneEntity`），
重建无处落地。本模块提供 `WorldState` 作为唯一写入口，其余类型降为适配器视图。

硬规则（架构不变量 3）：
  · 来自 `DEFAULT_VISUAL_SPECS` 的深度一律 `kind=prior`，不得混入 `observed`；
  · `kind=observed` 必须有至少一条 provenance；
  · 适配器必须可往返（roundtrip），浮点按 1e-9 比较。

只读引用 repo/ 内的 lingshu（不改仓库）。
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import contracts as C

COORD = {"frame": "y-up-right-handed", "unit": "m", "origin": [0.0, 0.0, 0.0],
         "quant": 0.01}


def _eid_from(*parts: Any) -> str:
    """稳定身份 = 内容摘要（对齐 SemanticAnchor 的"身份=内容"做法，不用随机 uuid）。"""
    import hashlib
    raw = "|".join(str(p) for p in parts)
    return "e_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


class WorldState:
    """世界状态：唯一写入口（P5 `worldstate/1`）。

    用法::

        ws = WorldState(tick=0, tick_hz=30.0)
        ws.add_camera("cam0", cam_doc)
        ws.add_entity(WorldState.entity_from_object3d(obj, kind="prior", ...))
        doc = ws.to_doc()          # 已校验的快照
        ws.save("out/worldstate.json")
    """

    def __init__(self, tick: int = 0, tick_hz: float = 30.0, t: float = 0.0):
        self.tick = int(tick)
        self.tick_hz = float(tick_hz)
        self.t = float(t)
        self._cameras: Dict[str, Dict[str, Any]] = {}
        self._entities: Dict[str, Dict[str, Any]] = {}
        self._relations: List[Dict[str, Any]] = []
        self.voxels: Optional[Dict[str, Any]] = None

    # ---- 相机 ----

    def add_camera(self, view_id: str, cam: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(view_id, str) or not view_id:
            raise C.ContractError("view_id: 必须是非空字符串")
        doc = C.validate_camera(cam)
        self._cameras[view_id] = doc
        return doc

    def camera(self, view_id: str) -> Dict[str, Any]:
        if view_id not in self._cameras:
            raise KeyError("未知 view_id: %r" % (view_id,))
        return self._cameras[view_id]

    @property
    def cameras(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._cameras)

    # ---- 实体 ----

    def add_entity(self, ent: Dict[str, Any]) -> Dict[str, Any]:
        doc = C.validate_entity(ent)
        self._entities[doc["eid"]] = doc
        return doc

    def add(self, category: str, center: Tuple[float, float, float],
            size: Tuple[float, float, float], *, kind: str = "observed",
            provenance: Optional[Iterable[Dict[str, Any]]] = None,
            prior_source: Optional[str] = None, confidence: float = 0.5,
            shape: str = "box", color: Optional[Tuple[int, int, int]] = None,
            eid: Optional[str] = None, verification: Optional[str] = None,
            credibility: Optional[Dict[str, float]] = None,
            attrs: Optional[Dict[str, Any]] = None,
            observed_tick: Optional[int] = None) -> Dict[str, Any]:
        """便捷写入口：最少参数建一个 entity（自动补 kind/出处规则）。"""
        prov = list(provenance or [])
        doc = {
            "schema": C.SCHEMA_ENT,
            "eid": eid or _eid_from(category, *[round(float(v), 4) for v in center]),
            "category": category,
            "geometry": {"center": list(center), "size": list(size),
                         "rot": [0.0, 0.0, 0.0], "shape": shape},
            "appearance": {"color": list(color) if color else None},
            "evidence": {"kind": kind, "confidence": confidence,
                         "provenance": prov, "prior_source": prior_source,
                         "verification": verification,
                         "credibility": dict(credibility or {})},
            "time": ({"observed_tick": observed_tick}
                     if observed_tick is not None else {}),
            "attrs": dict(attrs or {}),
        }
        return self.add_entity(doc)

    def entity(self, eid: str) -> Dict[str, Any]:
        return self._entities[eid]

    @property
    def entities(self) -> List[Dict[str, Any]]:
        return list(self._entities.values())

    def remove(self, eid: str) -> None:
        self._entities.pop(eid, None)

    # ---- 关系 ----

    def relate(self, src: str, dst: str, kind: str = "adjacent",
               weight: float = 0.5, provenance: Optional[Iterable[Dict]] = None,
               ts: Optional[float] = None) -> Dict[str, Any]:
        if src not in self._entities or dst not in self._entities:
            raise KeyError("relate: 端点未登记（%r -> %r）" % (src, dst))
        rel = {"src": src, "dst": dst, "kind": kind, "weight": float(weight),
               "provenance": list(provenance or []),
               "ts": float(ts if ts is not None else time.time())}
        self._relations.append(rel)
        return rel

    @property
    def relations(self) -> List[Dict[str, Any]]:
        return list(self._relations)

    # ---- 快照 ----

    def to_doc(self) -> Dict[str, Any]:
        doc = {
            "schema": C.SCHEMA_WST,
            "tick": self.tick,
            "clock": {"t": self.t, "tick_hz": self.tick_hz},
            "coord": dict(COORD),
            "cameras": [dict(c) for c in self._cameras.values()],
            "entities": [dict(e) for e in self._entities.values()],
            "relations": [dict(r) for r in self._relations],
            "voxels": self.voxels,
        }
        return C.validate_worldstate(doc)

    def save(self, path: str) -> Dict[str, Any]:
        import json
        doc = self.to_doc()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1, sort_keys=True)
        return doc

    def stats(self) -> Dict[str, int]:
        return self.to_doc()["stats"]

    # ---- 适配器：旧表示 → entity ----

    @staticmethod
    def entity_from_object3d(obj: Any, *, kind: Optional[str] = None,
                             prior_source: Optional[str] = None,
                             provenance: Optional[Iterable[Dict]] = None,
                             view: Optional[str] = None, frame: Optional[int] = None,
                             tick: Optional[int] = None) -> Dict[str, Any]:
        """`world3d.Object3D` → entity/1。

        ★ `add_vprim` 产出的深度来自 `DEFAULT_VISUAL_SPECS` 先验表 ⇒ 默认 `kind=prior`，
        必须给 `prior_source`；只有调用方明确知道深度是量出来的（例如真值相机+已知真实尺寸）
        才可传 `kind="observed"` 并附 provenance。
        """
        try:
            from lingshu.world.world3d import DEFAULT_VISUAL_SPECS
            in_table = obj.category in DEFAULT_VISUAL_SPECS
        except (ImportError, AttributeError):                 # pragma: no cover
            # world3d 不可用（无 Pillow/裁剪安装）⇒ 视为不在先验表内，按 default_spec 标记 prior
            in_table = False
        src = prior_source or ("DEFAULT_VISUAL_SPECS" if in_table else "default_spec")
        if kind is None:
            kind = "prior"
        prov = list(provenance or [])
        if kind == "observed" and not prov and view is not None and frame is not None:
            prov = [{"view": view, "frame": frame, "tool": obj.source,
                     "tick": tick if tick is not None else obj.observed_tick}]
        doc = {
            "schema": C.SCHEMA_ENT,
            "eid": obj.eid or _eid_from(obj.category, *[round(float(v), 2) for v in obj.center]),
            "category": obj.category,
            "geometry": {"center": list(obj.center), "size": list(obj.size),
                         "rot": list(obj.rot or (0.0, 0.0, 0.0)),
                         "shape": obj.shape},
            "appearance": {"color": list(obj.color)},
            "evidence": {"kind": kind, "confidence": float(obj.confidence),
                         "provenance": prov,
                         "prior_source": src if kind == "prior" else None,
                         "verification": None, "credibility": {}},
            "time": ({"observed_tick": int(obj.observed_tick)}
                     if obj.observed_tick is not None else {}),
            "attrs": {"source": obj.source, "ts": obj.ts},
        }
        return C.validate_entity(doc)

    @staticmethod
    def entity_from_anchor(anchor: Any, *, kind: str = "observed",
                           view: Optional[str] = None,
                           frame: Optional[int] = None) -> Dict[str, Any]:
        """`semantic_anchor_graph.SemanticAnchor` → entity/1（保留 provenance 文本）。"""
        prov = []
        if anchor.provenance:
            prov = [{"tool": anchor.provenance, "view": view, "frame": frame}]
        doc = {
            "schema": C.SCHEMA_ENT, "eid": anchor.id or _eid_from(anchor.category, anchor.center),
            "category": anchor.category,
            "geometry": {"center": list(anchor.center), "size": list(anchor.size),
                         "rot": [0.0, 0.0, 0.0], "shape": "box"},
            "appearance": {},
            "evidence": {"kind": kind, "confidence": float(anchor.confidence),
                         "provenance": prov,
                         "prior_source": None if kind != "prior" else "SemanticAnchor",
                         "verification": None, "credibility": {}},
            "time": {"observed_tick": None},
            "attrs": dict(anchor.attrs or {}),
        }
        t = doc["time"]
        doc["time"] = {k: v for k, v in t.items() if v is not None}
        return C.validate_entity(doc)

    @staticmethod
    def entity_from_voxel(ent: Any, *, kind: str = "inferred") -> Dict[str, Any]:
        """`voxel_world.VoxelEntity` → entity/1。"""
        doc = {
            "schema": C.SCHEMA_ENT, "eid": ent.id, "category": ent.category,
            "geometry": {"center": list(ent.pos), "size": [0.1, 0.1, 0.1],
                         "rot": [0.0, 0.0, 0.0], "shape": "box"},
            "appearance": {},
            "evidence": {"kind": kind, "confidence": 0.5, "provenance": [],
                         "prior_source": None if kind != "prior" else "VoxelEntity",
                         "verification": None, "credibility": {}},
            "time": {},
            "attrs": {"velocity": list(ent.velocity), **(ent.attrs or {})},
        }
        return C.validate_entity(doc)

    @staticmethod
    def entity_from_wmnode(node: Any, tick: Optional[int] = None) -> Dict[str, Any]:
        """`world_model.WMNode` → entity/1。"""
        pos = getattr(node, "pos", (0.0, 0.0, 0.0))
        doc = {
            "schema": C.SCHEMA_ENT, "eid": node.eid, "category": node.category,
            "geometry": {"center": list(pos), "size": [0.5, 0.5, 0.5],
                         "rot": [0.0, 0.0, 0.0], "shape": "box"},
            "appearance": {},
            "evidence": {"kind": "observed" if getattr(node, "last_seen", 0) else "inferred",
                         "confidence": float(getattr(node, "confidence", 0.5)),
                         "provenance": ([{"view": None, "frame": None,
                                          "tool": "perceive", "tick": tick}]
                                        if getattr(node, "last_seen", 0) else []),
                         "prior_source": None, "verification": None, "credibility": {}},
            "time": ({"observed_tick": int(node.last_seen)}
                     if getattr(node, "last_seen", None) else {}),
            "attrs": {"behavior": getattr(node, "behavior_inferred", None)},
        }
        return C.validate_entity(doc)

    # ---- 适配器：entity → 旧表示 ----

    @staticmethod
    def to_object3d(ent: Dict[str, Any]):
        """entity/1 → `world3d.Object3D`（往返用）。"""
        from lingshu.world.world3d import Object3D
        g = ent["geometry"]
        ap = ent.get("appearance") or {}
        color = ap.get("color") or [200, 200, 200]
        return Object3D(
            category=ent["category"],
            center=tuple(g["center"]), size=tuple(g["size"]),
            color=tuple(int(c) for c in color), shape=g.get("shape", "box"),
            confidence=float(ent["evidence"]["confidence"]),
            ts=float((ent.get("attrs") or {}).get("ts", 0.0)) or time.time(),
            source=str((ent.get("attrs") or {}).get("source", "worldstate")),
            rot=tuple(g.get("rot") or (0.0, 0.0, 0.0)),
            eid=ent["eid"],
            observed_tick=(ent.get("time") or {}).get("observed_tick"),
        )

    @staticmethod
    def to_anchor(ent: Dict[str, Any]):
        """entity/1 → `semantic_anchor_graph.SemanticAnchor`。"""
        from lingshu.world.semantic_anchor_graph import SemanticAnchor
        g = ent["geometry"]
        prov = (ent["evidence"]["provenance"] or [{}])[0]
        return SemanticAnchor(
            category=ent["category"], center=tuple(g["center"]),
            size=tuple(g["size"]), confidence=float(ent["evidence"]["confidence"]),
            provenance=str(prov.get("tool") or "worldstate"),
            id=ent["eid"], attrs=dict(ent.get("attrs") or {}),
        )


def roundtrip_object3d(obj: Any) -> Tuple[Any, float]:
    """Object3D → entity → Object3D，返回 (恢复对象, 最大逐字段误差)。"""
    ent = WorldState.entity_from_object3d(obj)
    back = WorldState.to_object3d(ent)
    err = max(
        max(abs(a - b) for a, b in zip(obj.center, back.center)),
        max(abs(a - b) for a, b in zip(obj.size, back.size)),
        max(abs(a - b) for a, b in zip(obj.rot or (0, 0, 0), back.rot or (0, 0, 0))),
        abs(obj.confidence - back.confidence),
    )
    return back, err


def roundtrip_anchor(anchor: Any) -> Tuple[Any, float]:
    ent = WorldState.entity_from_anchor(anchor)
    back = WorldState.to_anchor(ent)
    err = max(
        max(abs(a - b) for a, b in zip(anchor.center, back.center)),
        max(abs(a - b) for a, b in zip(anchor.size, back.size)),
        abs(anchor.confidence - back.confidence),
    )
    return back, err
