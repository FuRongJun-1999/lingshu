# -*- coding: utf-8 -*-
"""observation · 观测帧加载 + 坏帧门（W1-1）。

职责：把「图像 + 相机 + 2D 原语」打成可校验的观测单元（P1 `observation/1`），
并提供一个**不会污染状态**的加载门。

坏帧纪律（对齐 lingshu issue #1005 的教训）：
  · 拒绝坏帧时**保留已加载部分与运行状态**——不因一帧格式错误就丢掉整批；
  · 坏帧必须给 `reason`（可诊断），并进入 `rejected` 列表；
  · 不推进 tick、不写入观测快照（本模块不持有运行状态，调用方负责）。

零第三方依赖（带 1）。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..._local_file import LocalFileError, open_regular_file
from . import contracts as C


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------


@dataclass
class Rejected:
    """被拒绝的帧。`reason` 必填（fail-closed 且可诊断）。"""
    index: int
    source: str
    reason: str
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "source": self.source,
                "reason": self.reason}


@dataclass
class Frame:
    """一帧已校验观测（P1）。"""
    view_id: str
    frame_id: int
    tick: int
    ts: float
    image: Dict[str, Any]
    camera: Dict[str, Any]
    detections: List[Dict[str, Any]] = field(default_factory=list)
    depth: Optional[Dict[str, Any]] = None
    quality: Optional[Dict[str, Any]] = None

    def to_doc(self) -> Dict[str, Any]:
        doc = {"schema": C.SCHEMA_OBS, "view_id": self.view_id,
               "frame_id": self.frame_id, "tick": self.tick, "ts": self.ts,
               "image": dict(self.image), "camera": dict(self.camera),
               "detections": [dict(d) for d in self.detections]}
        if self.depth is not None:
            doc["depth"] = dict(self.depth)
        if self.quality is not None:
            doc["quality"] = dict(self.quality)
        return doc

    def bbox_of(self, category: str) -> Optional[List[float]]:
        for d in self.detections:
            if d.get("category") == category:
                return list(d["bbox"])
        return None


class ObservationSet:
    """一批观测：已接受的帧 + 被拒的帧 + 每个视角的索引。

    ★ 关键纪律：`rejected` 与 `frames` **分开存**。任何下游只看 `frames`，
    被拒帧不会以「空值」形式混进去（那会让统计口径悄悄变大）。
    """

    def __init__(self) -> None:
        self._frames: List[Frame] = []
        self._rejected: List[Rejected] = []

    # ---- 加载 ----

    def add(self, doc: Dict[str, Any], *, source: str = "<memory>",
            verify_hash: bool = False, base_dir: Optional[str] = None) -> Optional[Frame]:
        """加入一帧。校验失败 → 记入 rejected 并返回 None（**不抛出**）。

        `verify_hash=True` 时按 `image.path`（相对 `base_dir`）实读文件算 sha256，
        不一致即拒。默认关闭（合成/离线场景无真文件）。
        """
        idx = len(self._frames) + len(self._rejected)
        try:
            v = C.validate_observation(doc)
        except C.ContractError as exc:
            self._rejected.append(Rejected(idx, source, str(exc)))
            return None
        if verify_hash:
            err = self._check_hash(v, base_dir)
            if err:
                self._rejected.append(Rejected(idx, source, err))
                return None
        fr = Frame(view_id=v["view_id"], frame_id=v["frame_id"], tick=v["tick"],
                   ts=v["ts"], image=v["image"], camera=v["camera"],
                   detections=v["detections"], depth=v.get("depth"),
                   quality=v.get("quality"))
        self._frames.append(fr)
        return fr

    @staticmethod
    def _check_hash(doc: Dict[str, Any], base_dir: Optional[str]) -> Optional[str]:
        """实读文件算 sha256，与声明比对。不一致返回原因字符串（非抛错）。"""
        path = doc["image"]["path"]
        base = os.path.abspath(base_dir or ".")
        full = os.path.abspath(os.path.join(base, path.replace("\\", "/")))
        if os.path.commonpath((base, full)) != base:
            return "image.path: 必须位于清单目录内"
        try:
            with open_regular_file(full) as stream:
                actual = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        except (LocalFileError, OSError):
            return "image.path: 无法读取清单目录内的普通文件"
        if actual != doc["image"]["sha256"]:
            return "image.sha256: 与声明不一致"
        return None

    # ---- 查询 ----

    @property
    def frames(self) -> List[Frame]:
        return list(self._frames)

    @property
    def rejected(self) -> List[Rejected]:
        return list(self._rejected)

    @property
    def view_ids(self) -> List[str]:
        out = []
        for f in self._frames:
            if f.view_id not in out:
                out.append(f.view_id)
        return out

    def by_view(self, view_id: str) -> List[Frame]:
        return [f for f in self._frames if f.view_id == view_id]

    def ticks(self) -> List[int]:
        return sorted({f.tick for f in self._frames})

    def summary(self) -> Dict[str, Any]:
        return {"accepted": len(self._frames), "rejected": len(self._rejected),
                "views": self.view_ids, "ticks": self.ticks(),
                "rejections": [r.to_dict() for r in self._rejected]}


# --------------------------------------------------------------------------
# 清单加载（JSONL / JSON 数组）
# --------------------------------------------------------------------------


def load_manifest(path: str, *, verify_hash: bool = False,
                  base_dir: Optional[str] = None) -> ObservationSet:
    """从清单文件加载观测。支持：
      · JSONL：每行一个 observation/1 对象
      · JSON：顶层是数组，或 {"frames": [...]}

    单行损坏不影响其余行（记入 rejected，继续加载）。
    """
    obs = ObservationSet()
    base = base_dir or os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        text = f.read()
    docs: List[Tuple[str, Any]] = []

    # 判定顺序（重要）：**先尝试整体 JSON 解析，失败才按 JSONL 逐行**。
    # 若先看首字符，JSONL 的第一行也是 "{"，会被误判成"单个 JSON 对象"，
    # 整份清单随之解析失败（实测：两行合法 JSONL ⇒ 0 帧被接受）。
    parsed = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None:
        if isinstance(parsed, list):
            docs = [("%s[%d]" % (path, i), d) for i, d in enumerate(parsed)]
        elif isinstance(parsed, dict) and isinstance(parsed.get("frames"), list):
            docs = [("%s.frames[%d]" % (path, i), d)
                    for i, d in enumerate(parsed["frames"])]
        else:
            docs = [(path, parsed)]
    else:
        # JSONL：逐行解析，单行坏不影响其余行
        lineno_seen = 0
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            lineno_seen += 1
            try:
                docs.append(("%s:%d" % (path, lineno), json.loads(line)))
            except json.JSONDecodeError as exc:
                obs._rejected.append(
                    Rejected(len(docs), "%s:%d" % (path, lineno),
                             "行不是合法 JSON：%s" % exc))
        if lineno_seen == 0:
            obs._rejected.append(Rejected(0, path, "清单为空"))

    for src, doc in docs:
        if not isinstance(doc, dict):
            obs._rejected.append(Rejected(len(docs), src, "观测必须是对象"))
            continue
        obs.add(doc, source=src, verify_hash=verify_hash, base_dir=base)
    return obs


# --------------------------------------------------------------------------
# 从合成场景产出观测（W6 → W1 的衔接；GT 不来自被测系统）
# --------------------------------------------------------------------------


def observations_from_scene(scene_doc: Dict[str, Any],
                            *, with_detections: bool = True) -> ObservationSet:
    """把 `scenes.build_scene` 的真值场景转成 P1 观测集。

    用途：给 W3/W4 一个**格式正确**的观测输入，验证"契约 → 管线"这段是通的。
    ⚠ 这不等于"真实观测"：像素来自解析投影，没有噪声、没有检测器误差（E1）。
    """
    obs = ObservationSet()
    for v in scene_doc["views"]:
        w = int(v["camera"]["intrinsics"]["image_size"][0])
        h = int(v["camera"]["intrinsics"]["image_size"][1])
        dets = []
        if with_detections:
            for d in v["detections"]:
                dets.append({
                    "schema": C.SCHEMA_VPR, "category": d["category"],
                    "bbox": d["bbox"], "confidence": 0.95,
                    "ts": 0.0, "source": "gt_projection",
                    "eid": "trk_" + d["name"],
                    "view_id": v["view_id"], "frame_id": 0, "tick": 0,
                })
        obs.add({
            "schema": C.SCHEMA_OBS, "view_id": v["view_id"], "frame_id": 0,
            "tick": 0, "ts": 0.0,
            "image": {"path": "scenes/%s/%s.png" % (scene_doc["name"], v["view_id"]),
                      "sha256": "sha256:" + hashlib.sha256(
                          ("%s/%s" % (scene_doc["name"], v["view_id"])).encode()).hexdigest(),
                      "width": w, "height": h},
            "camera": v["camera"], "detections": dets,
            "quality": {"blur": 0.0, "exposure_ok": True, "reason": None},
        }, source="scene:%s/%s" % (scene_doc["name"], v["view_id"]))
    return obs
