# -*- coding: utf-8 -*-
"""Read-only Atta kinematic sweep adapter producing multi-tick ``wm_bridge.oracle/1``.

This module is an external, pure-standard-library bridge adapter.  It does not
import ``atta``, ``bpy``, ``numpy``, or ``lingshu.world``, and it performs zero
runtime geometry solving.  Instead, it validates ``atta.assembly.motion/v1``
JSON payloads emitted out-of-process by Atta's ``sweep_motion()``, converts
millimetre Z-up SE(3) part poses through ``wm_bridge.geom``'s single ``det=+1``
rotation entry point (``to_lingshu`` / ``axis_rotate`` / ``mat3_to_quat``), and
self-checks the resulting multi-tick ``wm_bridge.oracle/1`` document before
writing anything to disk.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import atta_receipt as AR
from . import geom as G
from . import manifest as M
from . import oracle as O

SCHEMA_ATTA_MOTION = "atta.assembly.motion/v1"
SCHEMA_MOTION_REPORT = "wm_bridge.atta_motion/1"
MOTION_KIND = "kinematic_sweep"
MM_TO_M = 1e-3
ALLOWED_STATUSES = ("ok", "under_constrained", "conflict")
DRIVER_UNITS = ("deg", "mm")

EVIDENCE_BOUNDARY = {
    "tier": "E1",
    "kind": "synthetic_kinematic_ground_truth",
    "synthetic": True,
    "is_real_camera_evidence": False,
    "is_rigid_body_dynamics": False,
    "is_reconstruction_benchmark": False,
    "note": (
        "Deterministic SE(3) mate-constrained kinematic sweep from Atta "
        "assembly_advanced.sweep_motion (Z-up mm -> lingshu Y-up m via det=+1 "
        "axis rotation); not physical rigid-body dynamics or camera observations."
    ),
}

COORDINATES_NOTE = (
    "lingshu Y-up / +Z forward; converted from Atta Z-up (mm) via true "
    "rotation (x,y,z)->(x,z,-y) scaled by 1e-3 (det=+1); pos is part frame "
    "origin (m) and rot_quat is [w,x,y,z] (w>=0) world orientation"
)


class AttaMotionError(ValueError):
    """Atta motion payload or oracle export failed fail-closed validation."""


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AttaMotionError("%s 必须是非空字符串：%r" % (name, value))
    return value


def _int_nonbool(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AttaMotionError("%s 必须是整数（禁止 bool）：%r" % (name, value))
    return int(value)


def _finite_num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AttaMotionError("%s 必须是有限数值（禁止 bool）：%r" % (name, value))
    try:
        fval = float(value)
    except OverflowError as exc:
        raise AttaMotionError("%s 超出有限数值范围" % name) from exc
    if not math.isfinite(fval):
        raise AttaMotionError("%s 含非有限数值：%r" % (name, value))
    return fval


def _vec3_finite(raw: Any, name: str) -> Tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise AttaMotionError("%s 必须是 3 元序列：%r" % (name, raw))
    return (
        _finite_num(raw[0], "%s[0]" % name),
        _finite_num(raw[1], "%s[1]" % name),
        _finite_num(raw[2], "%s[2]" % name),
    )


def _is_within_dir(parent_real: str, child_real: str) -> bool:
    try:
        return os.path.commonpath([parent_real, child_real]) == parent_real
    except ValueError:
        return False


def load_motion_json(path: os.PathLike[str] | str) -> Dict[str, Any]:
    """Read one strict UTF-8 JSON file using repository regular-file discipline."""
    try:
        return AR.load_strict_json(path)
    except AR.AttaEvidenceError as exc:
        raise AttaMotionError(str(exc)) from exc


def pose_atta_to_lingshu(
    translate_mm: Any,
    rotate_deg: Any,
) -> Tuple[Tuple[float, float, float], List[float]]:
    """Convert Atta Z-up ``(translate_mm, rotate_deg)`` to lingshu Y-up ``(pos_m, rot_quat)``.

    ``rotate_deg`` follows ``Rz(z) @ Ry(y) @ Rx(x)`` in intrinsic XYZ / extrinsic ZYX
    convention (matching ``atta.assembly.euler_xyz_matrix`` and ``wm_bridge.geom.mat3_from_euler_xyz``),
    then undergoes similarity transform ``M @ R @ Mᵀ`` with ``AXIS_MAP`` (``det=+1``).
    """
    t_mm = _vec3_finite(translate_mm, "translate_mm")
    r_deg = _vec3_finite(rotate_deg, "rotate_deg")

    t_m = (t_mm[0] * MM_TO_M, t_mm[1] * MM_TO_M, t_mm[2] * MM_TO_M)
    if not all(math.isfinite(v) for v in t_m):
        raise AttaMotionError("translate_mm 缩放溢出：%r" % (t_mm,))

    try:
        pos = G.to_lingshu(t_m)
        r_rad = (
            math.radians(r_deg[0]),
            math.radians(r_deg[1]),
            math.radians(r_deg[2]),
        )
        r_zup = G.mat3_from_euler_xyz(r_rad)
        r_yup = G.axis_rotate(r_zup)
        quat = G.mat3_to_quat(r_yup)
    except G.GeomError as exc:
        raise AttaMotionError("姿态轴换算失败：%s" % exc) from exc

    return pos, quat


def _validate_envelope(raw: Any) -> Optional[Dict[str, Tuple[float, float, float]]]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise AttaMotionError("swept_envelope_mm 必须是对象：%r" % (raw,))
    return {
        "min_mm": _vec3_finite(raw.get("min_mm"), "swept_envelope_mm.min_mm"),
        "max_mm": _vec3_finite(raw.get("max_mm"), "swept_envelope_mm.max_mm"),
        "size_mm": _vec3_finite(raw.get("size_mm"), "swept_envelope_mm.size_mm"),
    }


def _validate_collision_frames(
    raw_cf: Any,
    frames: List[Dict[str, Any]],
    expected_parts: set[str],
) -> Dict[int, Dict[str, List[str]]]:
    """Validate optional ``collision_frames`` list and build per-step partner map."""
    per_step_sets: Dict[int, Dict[str, set[str]]] = {}
    if raw_cf is None:
        return {}
    if not isinstance(raw_cf, list):
        raise AttaMotionError("collision_frames 必须是列表")

    n_frames = len(frames)
    seen_steps: set[int] = set()
    for idx, entry in enumerate(raw_cf):
        if not isinstance(entry, dict):
            raise AttaMotionError("collision_frames[%d] 必须是对象" % idx)
        step = _int_nonbool(entry.get("step"), "collision_frames[%d].step" % idx)
        if not (0 <= step < n_frames):
            raise AttaMotionError(
                "collision_frames[%d].step=%d 越出帧范围 [0, %d)" % (idx, step, n_frames)
            )
        if step in seen_steps:
            raise AttaMotionError("collision_frames 存在重复 step=%d" % step)
        seen_steps.add(step)

        if frames[step]["has_collision"] is not True:
            raise AttaMotionError(
                "collision_frames[%d] 声称 step=%d 发生碰撞，但对应帧 has_collision!=True"
                % (idx, step)
            )
        if "value" in entry and entry["value"] is not None:
            _finite_num(entry["value"], "collision_frames[%d].value" % idx)

        cols = entry.get("collisions")
        if not isinstance(cols, list):
            raise AttaMotionError("collision_frames[%d].collisions 必须是列表" % idx)
        step_map = per_step_sets.setdefault(step, {})
        for cidx, col in enumerate(cols):
            if not isinstance(col, dict):
                raise AttaMotionError(
                    "collision_frames[%d].collisions[%d] 必须是对象" % (idx, cidx)
                )
            pa = _nonempty_str(col.get("a"), "collision_frames[%d].collisions[%d].a" % (idx, cidx))
            pb = _nonempty_str(col.get("b"), "collision_frames[%d].collisions[%d].b" % (idx, cidx))
            if pa not in expected_parts or pb not in expected_parts:
                raise AttaMotionError(
                    "collision_frames[%d].collisions[%d] 含未知部件：%r / %r" % (idx, cidx, pa, pb)
                )
            if pa == pb:
                raise AttaMotionError(
                    "collision_frames[%d].collisions[%d] 部件自碰撞标记无效：%r" % (idx, cidx, pa)
                )
            if "volume_mm3" in col and col["volume_mm3"] is not None:
                vol = _finite_num(
                    col["volume_mm3"],
                    "collision_frames[%d].collisions[%d].volume_mm3" % (idx, cidx),
                )
                if vol < 0.0:
                    raise AttaMotionError("collision volume_mm3 不得为负：%r" % (vol,))
            if "reliable" in col and col["reliable"] is not None and not isinstance(col["reliable"], bool):
                raise AttaMotionError(
                    "collision_frames[%d].collisions[%d].reliable 必须是 bool" % (idx, cidx)
                )
            step_map.setdefault(pa, set()).add(pb)
            step_map.setdefault(pb, set()).add(pa)

    return {
        st: {pid: sorted(partners) for pid, partners in pmap.items()}
        for st, pmap in per_step_sets.items()
    }


def validate_motion_doc(
    doc: Any,
    *,
    allow_incomplete: bool = False,
    allow_under_constrained: bool = False,
    allow_conflict: bool = False,
    reject_collision: bool = False,
    max_residual_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate an ``atta.assembly.motion/v1`` payload fail-closed.

    Returns a normalized summary including per-step collision partner maps and
    verified part IDs without mutating ``doc``.
    """
    if not isinstance(doc, dict):
        raise AttaMotionError("motion 文档必须是 JSON 对象")
    if doc.get("schema") != SCHEMA_ATTA_MOTION:
        raise AttaMotionError(
            "schema 不符：期望 %s，实为 %r" % (SCHEMA_ATTA_MOTION, doc.get("schema"))
        )

    res_limit: Optional[float] = None
    if max_residual_mm is not None:
        res_limit = _finite_num(max_residual_mm, "max_residual_mm")
        if res_limit < 0.0:
            raise AttaMotionError("max_residual_mm 不得为负：%r" % (res_limit,))

    if not isinstance(allow_incomplete, bool):
        raise AttaMotionError("allow_incomplete 必须是 bool")
    if "complete" in doc and not isinstance(doc["complete"], bool):
        raise AttaMotionError("complete 必须是 bool")
    if "ok" in doc and doc["ok"] is not None and not isinstance(doc["ok"], bool):
        raise AttaMotionError("ok 必须是 bool：%r" % (doc["ok"],))
    if (
        "has_dynamic_collision" in doc
        and doc["has_dynamic_collision"] is not None
        and not isinstance(doc["has_dynamic_collision"], bool)
    ):
        raise AttaMotionError("has_dynamic_collision 必须是 bool：%r" % (doc["has_dynamic_collision"],))
    if "max_residual_mm" in doc and doc["max_residual_mm"] is not None:
        doc_max_res = _finite_num(doc["max_residual_mm"], "max_residual_mm")
        if doc_max_res < 0.0:
            raise AttaMotionError("max_residual_mm 不得为负：%r" % (doc_max_res,))
    else:
        doc_max_res = None

    min_clr_global: Optional[float] = None
    if "min_swept_clearance_mm" in doc and doc["min_swept_clearance_mm"] is not None:
        min_clr_global = _finite_num(doc["min_swept_clearance_mm"], "min_swept_clearance_mm")

    envelope = _validate_envelope(doc.get("swept_envelope_mm"))

    frames = doc.get("frames")
    if not isinstance(frames, list) or not frames:
        raise AttaMotionError("frames 必须是非空列表")

    if "steps" in doc and doc["steps"] is not None:
        decl_steps = _int_nonbool(doc["steps"], "steps")
        if decl_steps != len(frames):
            raise AttaMotionError("steps=%d 与 frames 长度 %d 不符" % (decl_steps, len(frames)))

    expected_parts: Optional[set[str]] = None
    observed_max_res = 0.0
    observed_any_col = False
    collision_steps: List[int] = []
    incomplete_steps: List[int] = []
    unresolved_count = 0

    for i, fr in enumerate(frames):
        if not isinstance(fr, dict):
            raise AttaMotionError("frames[%d] 必须是对象" % i)
        step = _int_nonbool(fr.get("step"), "frames[%d].step" % i)
        if step != i:
            raise AttaMotionError("frames[%d].step=%d 必须从 0 连续递增（期望 %d）" % (i, step, i))
        _finite_num(fr.get("value"), "frames[%d].value" % i)

        if "complete" in fr and not isinstance(fr["complete"], bool):
            raise AttaMotionError("frames[%d].complete 必须是 bool" % i)
        unresolved = fr.get("unresolved", [])
        if not isinstance(unresolved, list):
            raise AttaMotionError("frames[%d].unresolved 必须是列表" % i)
        if "nfev" in fr and _int_nonbool(fr["nfev"], "frames[%d].nfev" % i) < 0:
            raise AttaMotionError("frames[%d].nfev 不得为负" % i)
        if fr.get("complete") is False or unresolved:
            incomplete_steps.append(step)
        unresolved_count += len(unresolved)

        status = fr.get("status")
        if not isinstance(status, str) or status not in ALLOWED_STATUSES:
            raise AttaMotionError("frames[%d].status 非法：%r" % (i, status))
        if status == "under_constrained" and not allow_under_constrained:
            raise AttaMotionError(
                "frames[%d] 求解欠约束（status=under_constrained；如需放行请显式传 allow_under_constrained=True）"
                % i
            )
        if status == "conflict" and not allow_conflict:
            raise AttaMotionError(
                "frames[%d] 装配约束冲突（status=conflict；如需放行请显式传 allow_conflict=True）" % i
            )

        worst_res = _finite_num(fr.get("worst_residual_mm"), "frames[%d].worst_residual_mm" % i)
        if worst_res < 0.0:
            raise AttaMotionError("frames[%d].worst_residual_mm 不得为负：%r" % (i, worst_res))
        if res_limit is not None and worst_res > res_limit:
            raise AttaMotionError(
                "frames[%d].worst_residual_mm=%.6f 超过上限 %.6f" % (i, worst_res, res_limit)
            )
        observed_max_res = max(observed_max_res, worst_res)

        has_col = fr.get("has_collision")
        if not isinstance(has_col, bool):
            raise AttaMotionError("frames[%d].has_collision 必须是 bool：%r" % (i, has_col))
        if has_col:
            observed_any_col = True
            collision_steps.append(step)
            if reject_collision:
                raise AttaMotionError(
                    "frames[%d] 发生动态碰撞（reject_collision=True 已拒收）" % i
                )

        if "min_clearance_mm" in fr and fr["min_clearance_mm"] is not None:
            _finite_num(fr["min_clearance_mm"], "frames[%d].min_clearance_mm" % i)

        poses = fr.get("poses")
        if not isinstance(poses, dict) or not poses:
            raise AttaMotionError("frames[%d].poses 必须是非空对象" % i)
        frame_parts: set[str] = set()
        for raw_pid, pdata in poses.items():
            pid = _nonempty_str(raw_pid, "frames[%d].poses key" % i)
            if not isinstance(pdata, dict):
                raise AttaMotionError("frames[%d].poses[%r] 必须是对象" % (i, pid))
            _vec3_finite(pdata.get("translate_mm"), "frames[%d].poses[%s].translate_mm" % (i, pid))
            _vec3_finite(pdata.get("rotate_deg"), "frames[%d].poses[%s].rotate_deg" % (i, pid))
            frame_parts.add(pid)

        if expected_parts is None:
            expected_parts = frame_parts
        elif frame_parts != expected_parts:
            missing = sorted(expected_parts - frame_parts)
            extra = sorted(frame_parts - expected_parts)
            raise AttaMotionError(
                "frames[%d].poses 部件集合不一致（missing=%r, extra=%r）" % (i, missing, extra)
            )

    assert expected_parts is not None
    col_map = _validate_collision_frames(doc.get("collision_frames"), frames, expected_parts)
    if (observed_any_col or col_map) and doc.get("has_dynamic_collision") is False:
        raise AttaMotionError("文档矛盾：帧内或 collision_frames 存在碰撞，但 has_dynamic_collision=False")

    # A frame can disprove the producer's aggregate. Legacy sweeps may have
    # no completeness evidence at all, in which case it remains unknown.
    complete = doc.get("complete")
    if incomplete_steps:
        complete = False
    elif complete is None and all(fr.get("complete") is True for fr in frames):
        complete = True
    if complete is False and not allow_incomplete:
        raise AttaMotionError(
            "motion 不完整（complete=False, incomplete_steps=%r, unresolved_count=%d），"
            "如需放行请显式传 allow_incomplete=True" % (incomplete_steps, unresolved_count)
        )

    return {
        "schema": SCHEMA_ATTA_MOTION,
        "frame_count": len(frames),
        "parts": sorted(expected_parts),
        "complete": complete,
        "declared_complete": doc.get("complete"),
        "incomplete_steps": incomplete_steps,
        "unresolved_count": unresolved_count,
        "has_dynamic_collision": bool(observed_any_col or bool(col_map) or doc.get("has_dynamic_collision")),
        "collision_steps": collision_steps,
        "collision_map": col_map,
        "max_residual_mm": doc_max_res if doc_max_res is not None else round(observed_max_res, 6),
        "min_swept_clearance_mm": min_clr_global,
        "swept_envelope_mm": envelope,
    }


def _derive_world_size(
    positions: List[Tuple[float, float, float]],
    envelope: Optional[Dict[str, Tuple[float, float, float]]],
) -> float:
    pts: List[Tuple[float, float, float]] = list(positions)
    if envelope is not None:
        mn = envelope["min_mm"]
        mx = envelope["max_mm"]
        pts.append(G.to_lingshu((mn[0] * MM_TO_M, mn[1] * MM_TO_M, mn[2] * MM_TO_M)))
        pts.append(G.to_lingshu((mx[0] * MM_TO_M, mx[1] * MM_TO_M, mx[2] * MM_TO_M)))
    max_abs = max((max(abs(p[0]), abs(p[1]), abs(p[2])) for p in pts), default=0.5)
    span = 0.0
    if envelope is not None:
        span = max(abs(v) * MM_TO_M for v in envelope["size_mm"])
    derived = max(2.0 * max_abs, span) * 1.2 + 0.5
    if not math.isfinite(derived):
        raise AttaMotionError("自动推导 world_size 非有限")
    return max(1.0, round(derived, 6))


def motion_to_oracle_doc(
    doc: Any,
    *,
    scene_name: str,
    tick_hz: float = 10.0,
    world_size: Optional[float] = None,
    export_frame: int = 0,
    seed: int = 0,
    category: str = "mechanical",
    driver_unit: Optional[str] = None,
    allow_incomplete: bool = False,
    allow_under_constrained: bool = False,
    allow_conflict: bool = False,
    reject_collision: bool = False,
    max_residual_mm: Optional[float] = None,
    delivery_provenance: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate an Atta motion payload and convert it into a self-checked ``wm_bridge.oracle/1`` doc."""
    summary = validate_motion_doc(
        doc,
        allow_incomplete=allow_incomplete,
        allow_under_constrained=allow_under_constrained,
        allow_conflict=allow_conflict,
        reject_collision=reject_collision,
        max_residual_mm=max_residual_mm,
    )
    sname = _nonempty_str(scene_name, "scene_name").strip()
    cat = _nonempty_str(category, "category").strip()
    hz = _finite_num(tick_hz, "tick_hz")
    if hz <= 0.0:
        raise AttaMotionError("tick_hz 必须大于 0：%r" % (hz,))
    seed_i = _int_nonbool(seed, "seed")
    ef = _int_nonbool(export_frame, "export_frame")
    if not (0 <= ef < summary["frame_count"]):
        raise AttaMotionError(
            "export_frame=%d 越出帧范围 [0, %d)" % (ef, summary["frame_count"])
        )

    du_norm: Optional[str] = None
    if driver_unit is not None:
        if not isinstance(driver_unit, str) or driver_unit not in DRIVER_UNITS:
            raise AttaMotionError("driver_unit 仅允许 %r 或 None：%r" % (DRIVER_UNITS, driver_unit))
        du_norm = driver_unit

    ws_explicit: Optional[float] = None
    if world_size is not None:
        ws_explicit = _finite_num(world_size, "world_size")
        if ws_explicit <= 0.0:
            raise AttaMotionError("world_size 必须大于 0：%r" % (ws_explicit,))

    if delivery_provenance is not None and not isinstance(delivery_provenance, dict):
        raise AttaMotionError("delivery_provenance 必须是对象")

    parts = summary["parts"]
    col_map = summary["collision_map"]
    frames = doc["frames"]

    converted_positions: List[Tuple[float, float, float]] = []
    tracks: List[Dict[str, Any]] = []

    for fr in frames:
        step = int(fr["step"])
        driver_val = float(fr["value"])
        frame_has_col = bool(fr["has_collision"])
        frame_clr = None if fr.get("min_clearance_mm") is None else round(float(fr["min_clearance_mm"]), 6)
        frame_status = str(fr["status"])
        frame_res = round(float(fr["worst_residual_mm"]), 6)
        step_cols = col_map.get(step, {})

        for pid in parts:
            pdata = fr["poses"][pid]
            pos, quat = pose_atta_to_lingshu(pdata["translate_mm"], pdata["rotate_deg"])
            converted_positions.append(pos)
            partners = list(step_cols.get(pid, []))
            extra: Dict[str, Any] = {
                "driver_value": round(driver_val, 6),
                "has_collision": frame_has_col,
                "part_in_collision": bool(partners),
                "colliding_with": partners,
                "min_clearance_mm": frame_clr,
                "solve_status": frame_status,
                "worst_residual_mm": frame_res,
            }
            if "complete" in fr or "unresolved" in fr:
                extra["unresolved_count"] = len(fr.get("unresolved", []))
                extra["frame_complete"] = False if extra["unresolved_count"] else fr.get("complete")
            if "nfev" in fr:
                extra["nfev"] = fr["nfev"]
            if du_norm == "deg":
                extra["joint_deg"] = round(driver_val, 6)
            try:
                rec = O.track_record(
                    pid,
                    step,
                    pos,
                    rot_quat=quat,
                    category=cat,
                    link=pid,
                    extra=extra,
                )
            except O.OracleContractError as exc:
                raise AttaMotionError("track 构造失败：%s" % exc) from exc
            tracks.append(rec)

    ws_val = ws_explicit if ws_explicit is not None else _derive_world_size(
        converted_positions, summary["swept_envelope_mm"]
    )
    scene_extra: Dict[str, Any] = {
        "coordinates": COORDINATES_NOTE,
        "motion": MOTION_KIND,
        "source": "atta-sweep-motion/wm_bridge",
        "source_schema": SCHEMA_ATTA_MOTION,
        "frame_count": summary["frame_count"],
        "complete": summary["complete"],
        "declared_complete": summary["declared_complete"],
        "incomplete_steps": summary["incomplete_steps"],
        "unresolved_count": summary["unresolved_count"],
        "has_dynamic_collision": summary["has_dynamic_collision"],
        "max_residual_mm": summary["max_residual_mm"],
        "min_swept_clearance_mm": summary["min_swept_clearance_mm"],
        "driver_unit": du_norm,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }
    if delivery_provenance is not None:
        scene_extra["delivery_provenance"] = dict(delivery_provenance)

    try:
        sc = O.scene_stub(
            sname,
            hz,
            ws_val,
            units="m",
            seed=seed_i,
            export_frame=ef,
            extra=scene_extra,
        )
        oracle_doc = O.build_doc(sc, tracks)
    except O.OracleContractError as exc:
        raise AttaMotionError("oracle 契约构造失败：%s" % exc) from exc

    cov = O.frame_coverage_problem(oracle_doc)
    if cov is not None:
        raise AttaMotionError("帧覆盖核对失败：%s" % cov)

    return oracle_doc, {
        **summary,
        "scene_name": sname,
        "tick_hz": hz,
        "world_size": ws_val,
        "export_frame": ef,
        "track_count": len(tracks),
        "driver_unit": du_norm,
    }


def export_motion_oracle(
    motion_path: os.PathLike[str] | str,
    out_dir: os.PathLike[str] | str,
    *,
    scene_name: Optional[str] = None,
    tick_hz: float = 10.0,
    world_size: Optional[float] = None,
    export_frame: int = 0,
    seed: int = 0,
    category: str = "mechanical",
    driver_unit: Optional[str] = None,
    allow_incomplete: bool = False,
    allow_under_constrained: bool = False,
    allow_conflict: bool = False,
    reject_collision: bool = False,
    max_residual_mm: Optional[float] = None,
    delivery_dir: Optional[os.PathLike[str] | str] = None,
    delivery_manifest: Optional[os.PathLike[str] | str] = None,
    allow_degraded: bool = False,
    allow_partial: bool = False,
    manifest_out: Optional[os.PathLike[str] | str] = None,
) -> Dict[str, Any]:
    """Validate an Atta motion JSON and write a self-checked World-Atta scene directory.

    Performs all validation, path containment, optional ``atta_receipt`` verification,
    and oracle contract self-checks in memory BEFORE creating ``out_dir`` or writing files.
    """
    motion_file = Path(motion_path)
    out_root = Path(out_dir)

    motion_real = os.path.realpath(os.fspath(motion_file))
    out_real = os.path.realpath(os.fspath(out_root))
    if motion_real == out_real or _is_within_dir(out_real, motion_real):
        raise AttaMotionError("motion_path 不能与 out_dir 重合或位于 out_dir 之内")

    if delivery_manifest is not None and delivery_dir is None:
        raise AttaMotionError("指定 delivery_manifest 时必须同时提供 delivery_dir")

    deliv_root: Optional[Path] = None
    if delivery_dir is not None:
        deliv_root = Path(delivery_dir)
        deliv_real = os.path.realpath(os.fspath(deliv_root))
        if (
            deliv_real == out_real
            or _is_within_dir(deliv_real, out_real)
            or _is_within_dir(out_real, deliv_real)
        ):
            raise AttaMotionError("delivery_dir 与 out_dir 不得重合或互为父子目录")

    oracle_name = "oracle.jsonl"
    report_name = "motion_report.json"
    oracle_path = out_root / oracle_name
    report_path = out_root / report_name

    man_out_path: Optional[Path] = None
    man_rel_posix: Optional[str] = None
    if manifest_out is not None:
        man_out_path = Path(manifest_out)
        man_real = os.path.realpath(os.fspath(man_out_path))
        if not _is_within_dir(out_real, man_real) or man_real == out_real:
            raise AttaMotionError("manifest_out 必须位于 out_dir 之内")
        oracle_real = os.path.realpath(os.fspath(oracle_path))
        report_real = os.path.realpath(os.fspath(report_path))
        if man_real in (oracle_real, report_real):
            raise AttaMotionError("manifest_out 不得覆盖 oracle.jsonl 或 motion_report.json")
        man_rel_posix = os.path.relpath(man_real, out_real).replace(os.sep, "/")

    motion_doc = load_motion_json(motion_file)

    delivery_provenance: Optional[Dict[str, Any]] = None
    if deliv_root is not None:
        try:
            deliv_report = AR.verify_atta_receipt(
                deliv_root,
                manifest_path=delivery_manifest,
                allow_degraded=allow_degraded,
                allow_partial=allow_partial,
            )
        except AR.AttaEvidenceError as exc:
            raise AttaMotionError("关联 Atta 交付核验失败：%s" % exc) from exc
        delivery_provenance = {
            "schema": deliv_report["schema"],
            "model_id": deliv_report["model_id"],
            "spec_hash": deliv_report["spec_hash"],
            "mesh_hash": deliv_report["mesh_hash"],
            "verdict": deliv_report["verdict"],
            "status": deliv_report["status"],
        }

    sname = scene_name if scene_name is not None else (
        (delivery_provenance or {}).get("model_id") or motion_file.stem
    )
    oracle_doc, conversion_summary = motion_to_oracle_doc(
        motion_doc,
        scene_name=sname,
        tick_hz=tick_hz,
        world_size=world_size,
        export_frame=export_frame,
        seed=seed,
        category=category,
        driver_unit=driver_unit,
        allow_incomplete=allow_incomplete,
        allow_under_constrained=allow_under_constrained,
        allow_conflict=allow_conflict,
        reject_collision=reject_collision,
        max_residual_mm=max_residual_mm,
        delivery_provenance=delivery_provenance,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    oracle_summary = O.write_oracle(str(oracle_path), oracle_doc)
    # Roundtrip self-check via oracle.read_oracle so unreadable/non-conforming writes fail immediately.
    O.read_oracle(str(oracle_path))

    report: Dict[str, Any] = {
        "schema": SCHEMA_MOTION_REPORT,
        "source_schema": conversion_summary["schema"],
        "motion": MOTION_KIND,
        "scene": sname,
        "oracle_file": oracle_name,
        "oracle_sha256": AR.sha256_file(oracle_path),
        "oracle_bytes": int(oracle_summary["bytes"]),
        "frame_count": conversion_summary["frame_count"],
        "track_count": conversion_summary["track_count"],
        "parts": conversion_summary["parts"],
        "tick_hz": conversion_summary["tick_hz"],
        "world_size": conversion_summary["world_size"],
        "export_frame": conversion_summary["export_frame"],
        "driver_unit": conversion_summary["driver_unit"],
        "complete": conversion_summary["complete"],
        "declared_complete": conversion_summary["declared_complete"],
        "incomplete_steps": conversion_summary["incomplete_steps"],
        "unresolved_count": conversion_summary["unresolved_count"],
        "has_dynamic_collision": conversion_summary["has_dynamic_collision"],
        "collision_steps": conversion_summary["collision_steps"],
        "max_residual_mm": conversion_summary["max_residual_mm"],
        "min_swept_clearance_mm": conversion_summary["min_swept_clearance_mm"],
        "coordinates": COORDINATES_NOTE,
        "delivery_provenance": delivery_provenance,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }

    report_text = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    with open(report_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(report_text)

    manifest_out_str: Optional[str] = None
    if man_out_path is not None:
        man_out_path.parent.mkdir(parents=True, exist_ok=True)
        man = M.write(str(out_root), [oracle_name, report_name], str(man_out_path), SCHEMA_MOTION_REPORT)
        man_loaded = M.load(str(man_out_path))
        ok, problems = M.verify(man_loaded, str(out_root), strict=False)
        if not ok:
            raise AttaMotionError("写出 manifest 自校失败：%r" % (problems,))
        # Ensure strict coverage apart from the manifest file itself.
        expected_rels = {oracle_name, report_name, man_rel_posix}
        extra_files = []
        for dirpath, dirnames, filenames in os.walk(str(out_root)):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                rel = os.path.relpath(os.path.join(dirpath, fn), str(out_root)).replace(os.sep, "/")
                if rel not in expected_rels:
                    extra_files.append(rel)
        if extra_files:
            raise AttaMotionError("out_dir 存在未登记文件：%r" % (sorted(extra_files),))
        manifest_out_str = str(man_out_path)
        _ = man

    return {
        "report": report,
        "out_dir": str(out_root),
        "oracle_path": str(oracle_path),
        "report_path": str(report_path),
        "manifest_out": manifest_out_str,
    }


def add_import_motion_parser(sub) -> None:
    """Register the same motion options on both bridge entry points."""
    im = sub.add_parser("import-motion", help="校验 atta.assembly.motion/v1 并产出 oracle.jsonl")
    im.add_argument("motion_json", help="Atta sweep_motion 导出的 JSON 文件")
    im.add_argument("--out", required=True, help="输出场景目录（不能含 motion_json 或与 delivery_dir 重合）")
    im.add_argument("--scene-name", default=None, help="覆盖 scene.name")
    im.add_argument("--tick-hz", type=float, default=10.0)
    im.add_argument("--world-size", type=float, default=None)
    im.add_argument("--export-frame", type=int, default=0)
    im.add_argument("--seed", type=int, default=0)
    im.add_argument("--category", default="mechanical")
    im.add_argument("--driver-unit", choices=DRIVER_UNITS, default=None)
    im.add_argument("--allow-incomplete", action="store_true",
                    help="显式接受未完成的碰撞或间隙检查，保留 complete=false 及未决计数")
    im.add_argument("--allow-under-constrained", action="store_true")
    im.add_argument("--allow-conflict", action="store_true")
    im.add_argument("--reject-collision", action="store_true")
    im.add_argument("--max-residual-mm", type=float, default=None)
    im.add_argument("--delivery-dir", default=None, help="可选：关联的 Atta deliver/v3 目录")
    im.add_argument("--delivery-manifest", default=None, help="可选：交付清单路径")
    im.add_argument("--allow-degraded", action="store_true")
    im.add_argument("--allow-partial", action="store_true")
    im.add_argument("--manifest-out", default=None, help="可选：在 out 内写出 wm_bridge.manifest/1 清单")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="wm_bridge.atta_motion",
        description="只读转换 Atta sweep_motion 输出为多 tick World-Atta oracle 场景包",
    )
    add_import_motion_parser(ap.add_subparsers(dest="cmd", required=True))
    return ap


def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True))


def run_import_motion(args: argparse.Namespace, emit: Callable[[Dict[str, Any]], None]) -> int:
    """Run a parsed import-motion command and emit one JSON result."""
    options = vars(args).copy()
    del options["cmd"]
    motion_path = options.pop("motion_json")
    out_dir = options.pop("out")
    try:
        res = export_motion_oracle(motion_path, out_dir, **options)
    except (G.GeomError, O.OracleContractError, OSError, ValueError) as exc:
        emit({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
        return 2
    emit({"ok": True, **res})
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    return run_import_motion(_build_parser().parse_args(argv), _emit)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
