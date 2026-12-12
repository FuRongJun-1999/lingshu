# -*- coding: utf-8 -*-
"""contracts · P1–P5 契约的校验实现（世界模型工作包 v2.1 §5 / 接口契约 v1.0）。

设计约束（来自文档）：
  1. 字段只增不删；单位/坐标/来源必须显式；
  2. `kind: observed|prior|inferred` 必填——把"测出来的"和"猜出来的"分开；
  3. 数值必须有限（禁 NaN/±inf），拒绝时 fail-closed 并给字段名；
  4. 缺省语义：None = 无此读数，不是 0；
  5. 不写本机绝对路径（仓规 §六）。

零第三方依赖（带 1：纯标准库）。
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_OBS = "observation/1"
SCHEMA_CAM = "camera/1"
SCHEMA_VPR = "vprim/1"
SCHEMA_ENT = "entity/1"
SCHEMA_WST = "worldstate/1"

KINDS = ("observed", "prior", "inferred")
POSE_SOURCES = ("calibrated", "estimated", "given", "blender")
VERIFICATIONS = ("weak", "strong", "stable")

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


class ContractError(ValueError):
    """契约违规。消息必须带上出问题的字段名（fail-closed 且可诊断）。"""


# --------------------------------------------------------------------------
# 基础校验
# --------------------------------------------------------------------------


def _finite(value: Any, field: str) -> float:
    """有限实数；bool 明确拒绝（True 会被 float() 静默吃成 1.0）。"""
    if isinstance(value, bool):
        raise ContractError("%s: 布尔值不得当作数值" % field)
    try:
        v = float(value)
    except OverflowError as exc:
        raise ContractError(f"{field}: 超出浮点数范围") from exc
    except (TypeError, ValueError):
        raise ContractError("%s: 不是数值（%r）" % (field, value))
    if not math.isfinite(v):
        raise ContractError("%s: 必须是有限实数，得到 %r" % (field, value))
    return v


def _int(value: Any, field: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool):
        raise ContractError("%s: 布尔值不得当作整数" % field)
    if not isinstance(value, int):
        raise ContractError("%s: 必须是整数，得到 %r" % (field, value))
    if minimum is not None and value < minimum:
        raise ContractError("%s: 必须 >= %d，得到 %d" % (field, minimum, value))
    return value


def _vec(value: Any, n: int, field: str) -> Tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ContractError("%s: 必须是长度 %d 的数组，得到 %r" % (field, n, value))
    return tuple(_finite(x, "%s[%d]" % (field, i)) for i, x in enumerate(value))


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.match(value):
        raise ContractError("%s: 必须是 \"sha256:\" + 64 位小写 hex，得到 %r" % (field, value))
    return value


def _relpath(value: Any, field: str) -> str:
    """观测资源必须使用清单目录内的相对路径。"""
    if not isinstance(value, str) or not value.strip():
        raise ContractError("%s: 必须是非空相对路径字符串" % field)
    portable = value.replace("\\", "/")
    if (portable.startswith("/") or ":" in portable or "\x00" in portable
            or any(part.rstrip(" ") == ".." for part in portable.split("/"))):
        raise ContractError("%s: 必须位于清单目录内" % field)
    return value


def _enum(value: Any, allowed: Iterable[str], field: str) -> str:
    allowed = tuple(allowed)
    if value not in allowed:
        raise ContractError("%s: 必须是 %s 之一，得到 %r" % (field, "/".join(allowed), value))
    return value


def _require(doc: Dict[str, Any], key: str, where: str = "") -> Any:
    if not isinstance(doc, dict):
        raise ContractError("%s: 必须是对象" % (where or "doc"))
    if key not in doc:
        raise ContractError("%s%s: 缺少必填字段" % (where + "." if where else "", key))
    return doc[key]


# --------------------------------------------------------------------------
# P2 · camera/1
# --------------------------------------------------------------------------


def validate_camera(doc: Dict[str, Any]) -> Dict[str, Any]:
    """校验 camera/1；返回规范化副本（不改入参）。

    ⚠ 命名冲突（本仓已知坑）：`Camera3D.cx/cy/cz` 是**相机世界坐标**，
    而 `intrinsics.cx/cy` 是**像素主点**。两者同名不同义，必须由适配器显式转换。
    """
    if _require(doc, "schema") != SCHEMA_CAM:
        raise ContractError("camera.schema: 必须是 %r" % SCHEMA_CAM)

    intr = _require(doc, "intrinsics")
    fx = _finite(_require(intr, "fx", "intrinsics"), "intrinsics.fx")
    fy = _finite(_require(intr, "fy", "intrinsics"), "intrinsics.fy")
    cx = _finite(_require(intr, "cx", "intrinsics"), "intrinsics.cx")
    cy = _finite(_require(intr, "cy", "intrinsics"), "intrinsics.cy")
    if fx <= 0 or fy <= 0:
        raise ContractError("intrinsics.fx/fy: 必须 > 0（焦距是正数）")
    # ---- 畸变（可选；径向两项）----
    dist_norm = None
    dist = intr.get("distortion")
    if dist is not None:
        if not isinstance(dist, dict):
            raise ContractError("intrinsics.distortion: 必须是对象")
        model = dist.get("model", "none")
        if model not in ("none", "radial"):
            raise ContractError(
                "intrinsics.distortion.model: 只支持 none/radial，得到 %r" % (model,))
        ks = dist.get("k") or []
        if not isinstance(ks, (list, tuple)):
            raise ContractError("intrinsics.distortion.k: 必须是数组")
        checked_k = [_finite(v, "intrinsics.distortion.k[%d]" % i)
                     for i, v in enumerate(ks)]
        if model == "radial" and len(checked_k) != 2:
            raise ContractError(
                "intrinsics.distortion.k: radial 需恰好 2 个系数 (k1,k2)，得到 %d"
                % len(checked_k))
        if model == "none" and checked_k:
            raise ContractError("intrinsics.distortion.k: model=none 时不得给系数")
        dist_norm = {"model": model, "k": checked_k}

    size = intr.get("image_size")
    if size is not None:
        size = _vec(size, 2, "intrinsics.image_size")
        w, h = size
        if w <= 0 or h <= 0:
            raise ContractError("intrinsics.image_size: 宽高必须 > 0")
        if not (0 <= cx <= w and 0 <= cy <= h):
            raise ContractError("intrinsics.cx/cy: 主点必须落在图像范围内")

    # ★ 契约修正（w1）：`extrinsics.eye` **必填**（相机位置无论用什么旋转表示都需要）。
    #   旋转由 `extrinsics.yaw/pitch/roll` 或 `basis` 之一给出（二选一）。
    #   旧契约把 basis 与 extrinsics 当成"二选一整块"，导致 basis 相机**没有位置**，
    #   投影函数拿不到 eye（实测 KeyError）。位置与旋转是两个独立信息，不该绑在一起。
    ext = doc.get("extrinsics")
    if not isinstance(ext, dict):
        raise ContractError("extrinsics: 必填（至少要有 eye）")
    eye = _vec(_require(ext, "eye", "extrinsics"), 3, "extrinsics.eye")

    has_basis = "basis" in doc and doc["basis"] is not None
    has_angles = any(ext.get(k) is not None
                     for k in ("yaw_deg", "pitch_deg", "roll_deg"))

    out = {
        "schema": SCHEMA_CAM,
        "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
        "pose_source": _enum(_require(doc, "pose_source"), POSE_SOURCES, "pose_source"),
    }
    if size is not None:
        out["intrinsics"]["image_size"] = list(size)
    if dist_norm is not None:
        out["intrinsics"]["distortion"] = dist_norm

    if has_basis and has_angles:
        raise ContractError(
            "camera: basis 与 extrinsics.yaw/pitch/roll 不能同时给"
            "（旋转只能有一个来源，否则无法判断以谁为准）")

    if has_basis:
        basis = doc["basis"]
        if not isinstance(basis, (list, tuple)) or len(basis) != 3:
            raise ContractError("basis: 必须是 3x3 行主序数组")
        checked = [_vec(row, 3, "basis[%d]" % i) for i, row in enumerate(basis)]
        # 正交性检查（容差 1e-6；非正交基会让投影矩阵不再是旋转）
        import numpy as _np
        B = _np.asarray(checked, dtype=float)
        if not _np.allclose(B @ B.T, _np.eye(3), atol=1e-6):
            raise ContractError("basis: 不是正交矩阵（B·Bᵀ≠I），不得当相机基")
        det = float(_np.linalg.det(B))
        if not math.isfinite(det) or abs(det - 1.0) > 1e-5:
            raise ContractError(
                "basis: 不是真旋转矩阵（det(B)=%.6f≠+1），不得当相机基" % det
            )
        out["basis"] = [list(r) for r in checked]
        out["extrinsics"] = {"eye": list(eye)}
    else:
        out["basis"] = None
        out["extrinsics"] = {
            "eye": list(eye),
            "yaw_deg": _finite(ext.get("yaw_deg", 0.0), "extrinsics.yaw_deg"),
            "pitch_deg": _finite(ext.get("pitch_deg", 0.0), "extrinsics.pitch_deg"),
            "roll_deg": _finite(ext.get("roll_deg", 0.0), "extrinsics.roll_deg"),
        }

    residual = doc.get("residual_px")
    if residual is not None:
        r = _finite(residual, "residual_px")
        if r < 0:
            raise ContractError("residual_px: 不能为负")
        out["residual_px"] = r
    else:
        out["residual_px"] = None
        if out["pose_source"] in ("calibrated", "estimated"):
            raise ContractError("pose_source: %s 必须给出 residual_px" % out["pose_source"])
    return out


def camera_from_fov(image_size: Tuple[float, float], fov_deg: float,
                    eye: Tuple[float, float, float], yaw_deg: float = 0.0,
                    pitch_deg: float = 0.0, roll_deg: float = 0.0,
                    pose_source: str = "given",
                    residual_px: Optional[float] = None) -> Dict[str, Any]:
    """由 fov 构造 camera/1（与 `world3d.Camera3D.focal` 同口径：fov 贴在**宽**上）。"""
    w, h = float(image_size[0]), float(image_size[1])
    if not (math.isfinite(fov_deg) and 0.0 < fov_deg < 180.0):
        raise ContractError("fov_deg: 必须在 (0, 180)，得到 %r" % (fov_deg,))
    f = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    doc = {
        "schema": SCHEMA_CAM,
        "intrinsics": {"fx": f, "fy": f, "cx": w / 2.0, "cy": h / 2.0,
                       "image_size": [w, h]},
        "extrinsics": {"eye": list(eye), "yaw_deg": yaw_deg,
                       "pitch_deg": pitch_deg, "roll_deg": roll_deg},
        "pose_source": pose_source,
    }
    if residual_px is not None:
        doc["residual_px"] = residual_px
    return validate_camera(doc)


# --------------------------------------------------------------------------
# P1 · observation/1
# --------------------------------------------------------------------------


def validate_observation(doc: Dict[str, Any]) -> Dict[str, Any]:
    if _require(doc, "schema") != SCHEMA_OBS:
        raise ContractError("observation.schema: 必须是 %r" % SCHEMA_OBS)
    view_id = _require(doc, "view_id")
    if not isinstance(view_id, str) or not view_id.strip():
        raise ContractError("view_id: 必须是非空字符串")
    frame_id = _int(_require(doc, "frame_id"), "frame_id", 0)
    tick = _int(_require(doc, "tick"), "tick", 0)
    timestamp = _finite(_require(doc, "ts"), "ts")

    image = _require(doc, "image")
    _relpath(_require(image, "path", "image"), "image.path")
    _sha(_require(image, "sha256", "image"), "image.sha256")
    w = _int(_require(image, "width", "image"), "image.width", 1)
    h = _int(_require(image, "height", "image"), "image.height", 1)

    cam = validate_camera(_require(doc, "camera"))

    out = {
        "schema": SCHEMA_OBS, "view_id": view_id, "frame_id": frame_id,
        "tick": tick, "ts": timestamp,
        "image": {"path": image["path"], "sha256": image["sha256"],
                  "width": w, "height": h},
        "camera": cam,
    }

    depth = doc.get("depth")
    if depth is not None:
        if not isinstance(depth, dict):
            raise ContractError("depth: 必须是对象")
        d = dict(depth)
        d["kind"] = _enum(_require(d, "kind", "depth"), ("gt", "estimated", "none"), "depth.kind")
        if d["kind"] == "estimated":
            if not d.get("source"):
                raise ContractError("depth.source: estimated 深度必须给出 source")
        if d.get("path") is not None:
            _relpath(d["path"], "depth.path")
        if d.get("sha256") is not None:
            _sha(d["sha256"], "depth.sha256")
        out["depth"] = d

    dets = doc.get("detections")
    if dets is None:
        dets = []
    elif not isinstance(dets, list):
        raise ContractError("detections: 必须是数组")
    checked = []
    for i, det in enumerate(dets):
        v = validate_vprim(det)
        if v["view_id"] != view_id or v["frame_id"] != frame_id:
            raise ContractError(
                "detections[%d]: view_id/frame_id 必须与所属观测一致（%s/%d vs %s/%d）"
                % (i, v["view_id"], v["frame_id"], view_id, frame_id))
        checked.append(v)
    out["detections"] = checked

    quality = doc.get("quality")
    if quality is not None:
        if not isinstance(quality, dict):
            raise ContractError("quality: 必须是对象")
        q = dict(quality)
        if q.get("reason") is not None and not isinstance(q["reason"], str):
            raise ContractError("quality.reason: 必须是字符串或 null")
        out["quality"] = q
    return out


# --------------------------------------------------------------------------
# P3 · vprim/1
# --------------------------------------------------------------------------


def validate_vprim(doc: Dict[str, Any]) -> Dict[str, Any]:
    if _require(doc, "schema") != SCHEMA_VPR:
        raise ContractError("vprim.schema: 必须是 %r" % SCHEMA_VPR)
    cat = _require(doc, "category")
    if not isinstance(cat, str) or not cat.strip():
        raise ContractError("vprim.category: 必须是非空字符串")
    bbox = _vec(_require(doc, "bbox"), 4, "vprim.bbox")
    x1, y1, x2, y2 = bbox
    if x2 < x1 or y2 < y1:
        raise ContractError("vprim.bbox: 必须满足 x2>=x1 且 y2>=y1，得到 %r" % (bbox,))
    conf = _finite(doc.get("confidence", 0.5), "vprim.confidence")
    if not 0.0 <= conf <= 1.0:
        raise ContractError("vprim.confidence: 必须在 [0,1]，得到 %r" % (conf,))
    out = {
        "schema": SCHEMA_VPR, "category": cat, "bbox": list(bbox),
        "confidence": conf,
        "ts": _finite(doc.get("ts", 0.0), "vprim.ts"),
        "source": doc.get("source", "unknown"),
        "eid": doc.get("eid", ""),
        # P3 相对现有 VPrim 的新增三项（多视图关联的前提）
        "view_id": _require_in(doc, "view_id", "vprim"),
        "frame_id": _int(_require_in(doc, "frame_id", "vprim"), "vprim.frame_id", 0),
        "tick": _int(_require_in(doc, "tick", "vprim"), "vprim.tick", 0),
    }
    return out


def _require_in(doc: Dict[str, Any], key: str, where: str) -> Any:
    if key not in doc:
        raise ContractError("%s.%s: 缺少必填字段（P3 相对旧 VPrim 的新增项：多视图关联依赖它）"
                            % (where, key))
    return doc[key]


# --------------------------------------------------------------------------
# P4 · entity/1 与 P5 · worldstate/1
# --------------------------------------------------------------------------


def validate_entity(doc: Dict[str, Any]) -> Dict[str, Any]:
    if _require(doc, "schema") != SCHEMA_ENT:
        raise ContractError("entity.schema: 必须是 %r" % SCHEMA_ENT)
    eid = _require(doc, "eid")
    if not isinstance(eid, str) or not eid.strip():
        raise ContractError("entity.eid: 必须是非空字符串")
    cat = _require(doc, "category")
    if not isinstance(cat, str) or not cat.strip():
        raise ContractError("entity.category: 必须是非空字符串")

    geo = _require(doc, "geometry")
    center = _vec(_require(geo, "center", "geometry"), 3, "geometry.center")
    size = _vec(_require(geo, "size", "geometry"), 3, "geometry.size")
    if any(s <= 0 for s in size):
        raise ContractError("geometry.size: 三轴必须 > 0，得到 %r" % (size,))
    rot = _vec(geo.get("rot", (0.0, 0.0, 0.0)), 3, "geometry.rot")

    ev = _require(doc, "evidence")
    kind = _enum(_require(ev, "kind", "evidence"), KINDS, "evidence.kind")
    conf = _finite(_require(ev, "confidence", "evidence"), "evidence.confidence")
    if not 0.0 <= conf <= 1.0:
        raise ContractError("evidence.confidence: 必须在 [0,1]")
    prov = _require(ev, "provenance", "evidence")
    if not isinstance(prov, list):
        raise ContractError("evidence.provenance: 必须是数组")
    if kind == "observed" and not prov:
        raise ContractError("evidence.provenance: kind=observed 必须至少 1 条出处")
    if kind == "prior" and not ev.get("prior_source"):
        raise ContractError("evidence.prior_source: kind=prior 必须注明先验来源（如 DEFAULT_VISUAL_SPECS）")
    prov_n = []
    for i, p in enumerate(prov):
        if not isinstance(p, dict):
            raise ContractError("evidence.provenance[%d]: 必须是对象" % i)
        prov_n.append({
            "view": p.get("view"), "frame": p.get("frame"),
            "tool": p.get("tool"), "tick": p.get("tick"),
        })

    ver = ev.get("verification")
    if ver is not None:
        _enum(ver, VERIFICATIONS, "evidence.verification")

    cred = ev.get("credibility") or {}
    if not isinstance(cred, dict):
        raise ContractError("evidence.credibility: 必须是对象（通道→后验均值）")
    cred_n = {k: _finite(v, "evidence.credibility.%s" % k) for k, v in cred.items()}

    tm = doc.get("time") or {}
    time_n = {}
    for k in ("first_seen", "last_seen", "observed_tick"):
        if tm.get(k) is not None:
            time_n[k] = _int(tm[k], "time.%s" % k, 0)

    return {
        "schema": SCHEMA_ENT, "eid": eid, "category": cat,
        "geometry": {"center": list(center), "size": list(size),
                     "rot": list(rot), "shape": geo.get("shape", "box"),
                     "mesh_ref": geo.get("mesh_ref")},
        "appearance": dict(doc.get("appearance") or {}),
        "evidence": {
            "kind": kind, "confidence": conf, "provenance": prov_n,
            "prior_source": ev.get("prior_source"),
            "verification": ver, "credibility": cred_n,
        },
        "time": time_n,
        "attrs": dict(doc.get("attrs") or {}),
    }


def validate_worldstate(doc: Dict[str, Any]) -> Dict[str, Any]:
    if _require(doc, "schema") != SCHEMA_WST:
        raise ContractError("worldstate.schema: 必须是 %r" % SCHEMA_WST)
    tick = _int(_require(doc, "tick"), "tick", 0)
    clock = _require(doc, "clock")
    hz = _finite(_require(clock, "tick_hz", "clock"), "clock.tick_hz")
    if hz <= 0:
        raise ContractError("clock.tick_hz: 必须 > 0")
    coord = _require(doc, "coord")
    if coord.get("frame") != "y-up-right-handed":
        raise ContractError("coord.frame: 必须是 y-up-right-handed（与 world3d 一致）")
    if coord.get("unit") != "m":
        raise ContractError("coord.unit: 必须是 m")

    cams = [_require_camera_ref(c) for c in (doc.get("cameras") or [])]
    ents = [validate_entity(e) for e in (doc.get("entities") or [])]
    if len({e["eid"] for e in ents}) != len(ents):
        raise ContractError("entities: eid 必须唯一")

    rels = []
    for i, r in enumerate(doc.get("relations") or []):
        if not isinstance(r, dict):
            raise ContractError("relations[%d]: 必须是对象" % i)
        _enum(_require(r, "kind", "relations[%d]" % i),
              ("occludes", "behind", "supports", "on", "symmetric",
               "adjacent", "contains", "causes"), "relations[%d].kind" % i)
        rels.append(dict(r))

    stats = {
        "n_entities": len(ents),
        "n_observed": sum(1 for e in ents if e["evidence"]["kind"] == "observed"),
        "n_prior": sum(1 for e in ents if e["evidence"]["kind"] == "prior"),
        "n_relations": len(rels),
    }
    out = {
        "schema": SCHEMA_WST, "tick": tick,
        "clock": {"t": _finite(clock.get("t", 0.0), "clock.t"), "tick_hz": hz},
        "coord": dict(coord), "cameras": cams, "entities": ents,
        "relations": rels, "voxels": doc.get("voxels"), "stats": stats,
    }
    out["hash"] = worldstate_hash(out)
    return out


def _require_camera_ref(c: Any) -> Dict[str, Any]:
    if isinstance(c, dict) and c.get("schema") == SCHEMA_CAM:
        return validate_camera(c)
    if isinstance(c, dict) and isinstance(c.get("ref"), str):
        return {"ref": c["ref"]}
    raise ContractError("cameras: 必须是 camera/1 对象或 {\"ref\": ...}")


def worldstate_hash(doc: Dict[str, Any]) -> str:
    """确定性哈希：键排序 + 浮点 round(6)；不含 hash 自身。"""
    import json

    def canon(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: canon(v[k]) for k in sorted(v) if k != "hash"}
        if isinstance(v, (list, tuple)):
            return [canon(x) for x in v]
        if isinstance(v, float):
            return round(v, 6)
        return v

    blob = json.dumps(canon(doc), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()
