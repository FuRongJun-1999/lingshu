# -*- coding: utf-8 -*-
"""Read-only World-Atta oracle replay provider.

World-Atta is a synthetic fixture rather than an online camera or a
prediction source.  This adapter keeps it on the external bridge boundary and
exposes the existing ``wm_bridge.oracle/1`` records as an ``actual`` provider
without modifying ``lingshu.world`` or any memory store.

Two motion modes are supported:
  * ``static_snapshot`` (or omitted): supports only ``export_frame=0`` and
    ``tick=0``.  Any non-zero tick fails closed with ``WorldAttaProviderError``.
  * ``kinematic_sweep``: supports contiguous multi-tick synthetic SE(3) sweep
    trajectories (``0..N-1``) with an explicit in-range ``export_frame`` and
    identical entity coverage across every tick.  Missing or out-of-range
    ticks fail closed rather than returning empty frames.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from . import oracle as O

SUPPORTED_MOTIONS = ("static_snapshot", "kinematic_sweep")


class WorldAttaProviderError(ValueError):
    """World-Atta fixture is absent, malformed, or requested out of contract."""


def _scene_path(root: os.PathLike[str] | str, scene_id: str | None = None) -> Path:
    base = Path(root).expanduser().resolve()
    if scene_id is not None:
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise WorldAttaProviderError("scene_id 必须是非空字符串")
        if Path(scene_id).name != scene_id or scene_id in {".", ".."}:
            raise WorldAttaProviderError("scene_id 禁止路径穿越：%r" % scene_id)
        base = (base / scene_id).resolve()
        try:
            base.relative_to(Path(root).expanduser().resolve())
        except ValueError as exc:
            raise WorldAttaProviderError("scene_id 越出 dataset root") from exc
    if not base.is_dir():
        raise WorldAttaProviderError("World-Atta scene 目录不存在：%s" % base)
    return base


def _motion_kind(scene_meta: Dict[str, Any]) -> str:
    raw = scene_meta.get("motion")
    return "static_snapshot" if raw is None else raw


def _read(scene_dir: Path) -> Dict[str, Any]:
    path = scene_dir / "oracle.jsonl"
    if not path.is_file():
        raise WorldAttaProviderError("缺 oracle.jsonl：%s" % path)
    try:
        doc = O.read_oracle(str(path))
    except (O.OracleContractError, OSError, ValueError) as exc:
        raise WorldAttaProviderError("oracle 契约不通过：%s" % exc) from exc
    scene = doc.get("scene") or {}
    motion = scene.get("motion")
    if motion not in (None, "static_snapshot", "kinematic_sweep"):
        raise WorldAttaProviderError(
            "只读 replay 仅接受 static_snapshot 或 kinematic_sweep，收到 %r" % motion)

    tracks = doc.get("tracks", [])
    if motion in (None, "static_snapshot"):
        if scene.get("export_frame") != 0:
            raise WorldAttaProviderError(
                "World-Atta 静态 provider 要求 export_frame=0，收到 %r"
                % scene.get("export_frame"))
        if any(record.get("tick") != 0 for record in tracks):
            raise WorldAttaProviderError("静态 World-Atta oracle 含非零 tick")
        return doc

    if not tracks:
        raise WorldAttaProviderError("kinematic_sweep oracle 缺少 tracks")
    tick_entities: Dict[int, set[str]] = {}
    for record in tracks:
        tick = record.get("tick")
        tick_entities.setdefault(int(tick), set()).add(str(record["entity"]))
    sorted_ticks = sorted(tick_entities)
    if sorted_ticks != list(range(len(sorted_ticks))):
        raise WorldAttaProviderError(
            "kinematic_sweep tick 必须从 0 连续递增，实为 %r" % (sorted_ticks,))
    ef = scene.get("export_frame")
    if isinstance(ef, bool) or not isinstance(ef, int) or ef not in tick_entities:
        raise WorldAttaProviderError(
            "kinematic_sweep export_frame=%r 不在有效 tick 范围 %r 内" % (ef, sorted_ticks))
    frame_count = scene.get("frame_count")
    if frame_count is not None:
        if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count != len(sorted_ticks):
            raise WorldAttaProviderError(
                "kinematic_sweep frame_count=%r 与实际帧数 %d 不符" % (frame_count, len(sorted_ticks)))
    baseline_entities = tick_entities[0]
    for tick in sorted_ticks[1:]:
        if tick_entities[tick] != baseline_entities:
            raise WorldAttaProviderError(
                "kinematic_sweep tick=%d 实体集合与 tick=0 不一致（expected=%r, got=%r）"
                % (tick, sorted(baseline_entities), sorted(tick_entities[tick])))
    return doc


def load_scene(scene_dir: os.PathLike[str] | str, scene_id: str | None = None) -> Dict[str, Any]:
    """Load and validate one scene, returning an immutable-by-convention copy."""
    path = _scene_path(scene_dir, scene_id)
    doc = _read(path)
    scene_meta = doc.get("scene") or {}
    motion = _motion_kind(scene_meta)
    tracks = doc["tracks"]
    entities = sorted({str(row["entity"]) for row in tracks})
    scene_ticks = sorted({int(row["tick"]) for row in tracks})
    ef = int(scene_meta["export_frame"])
    if motion == "static_snapshot":
        provenance = {
            "source": "world-atta",
            "kind": "synthetic_ground_truth",
            "synthetic": True,
            "motion": "static_snapshot",
            "export_frame": 0,
        }
    else:
        provenance = {
            "source": "world-atta",
            "kind": "synthetic_kinematic_ground_truth",
            "synthetic": True,
            "motion": "kinematic_sweep",
            "export_frame": ef,
            "frame_count": len(scene_ticks),
            "has_dynamic_collision": bool(scene_meta.get("has_dynamic_collision", False)),
        }
    return {
        "schema": doc["schema"],
        "scene": copy.deepcopy(scene_meta),
        "tracks": copy.deepcopy(tracks),
        "scene_dir": str(path),
        "oracle_path": str(path / "oracle.jsonl"),
        "entities": entities,
        "ticks": scene_ticks,
        "provenance": provenance,
    }


def ticks(scene: Dict[str, Any]) -> List[int]:
    """Return sorted available ticks for a loaded scene."""
    if not isinstance(scene, dict) or not isinstance(scene.get("tracks"), list):
        raise WorldAttaProviderError("scene 必须来自 load_scene()")
    if isinstance(scene.get("ticks"), list):
        return [int(t) for t in scene["ticks"]]
    return sorted({int(row["tick"]) for row in scene["tracks"]})


def metadata(scene: Dict[str, Any]) -> Dict[str, Any]:
    """Return provenance metadata without exposing the provider's mutable state."""
    if not isinstance(scene, dict) or "scene" not in scene:
        raise WorldAttaProviderError("scene 必须来自 load_scene()")
    scene_meta = scene.get("scene") or {}
    motion = _motion_kind(scene_meta)
    out = copy.deepcopy(scene.get("provenance") or {})
    if motion == "static_snapshot":
        out.update({
            "scene_id": scene_meta.get("name"),
            "oracle_path": scene.get("oracle_path"),
            "view_count": 0,
            "tick": 0,
        })
    else:
        scene_ticks = ticks(scene)
        out.update({
            "scene_id": scene_meta.get("name"),
            "oracle_path": scene.get("oracle_path"),
            "view_count": 0,
            "tick": int(scene_meta.get("export_frame", 0)),
            "ticks": scene_ticks,
            "frame_count": len(scene_ticks),
        })
    return out


def iter_actual(scene: Dict[str, Any], tick: int = 0) -> Iterator[Dict[str, Any]]:
    """Yield canonical oracle records for the requested tick."""
    if isinstance(tick, bool) or not isinstance(tick, int):
        raise WorldAttaProviderError("tick 必须是整数：%r" % tick)
    if not isinstance(scene, dict) or not isinstance(scene.get("tracks"), list) or "scene" not in scene:
        raise WorldAttaProviderError("scene 必须来自 load_scene()")
    motion = _motion_kind(scene.get("scene") or {})
    if motion == "static_snapshot":
        if tick != 0:
            raise WorldAttaProviderError(
                "static_snapshot 只提供 tick=0，不把缺帧伪装成空 actual")
        rows = [row for row in scene["tracks"] if row.get("tick") == 0]
    else:
        rows = [row for row in scene["tracks"] if row.get("tick") == tick]
        if not rows:
            avail = ticks(scene)
            raise WorldAttaProviderError(
                "kinematic_sweep 缺 tick=%d（可用范围：%r）" % (tick, avail))
    for row in sorted(rows, key=lambda item: str(item["entity"])):
        yield copy.deepcopy(row)


def actual_at_tick(scene: Dict[str, Any], tick: int = 0) -> List[Dict[str, Any]]:
    """Materialize one deterministic actual frame for a verify shim."""
    return list(iter_actual(scene, tick=tick))


def iter_ticks(scene: Dict[str, Any]) -> Iterator[Tuple[int, List[Dict[str, Any]]]]:
    """Iterate ``(tick, records)`` across all ticks in deterministic order."""
    for tick in ticks(scene):
        yield tick, actual_at_tick(scene, tick=tick)


def as_observations(scene: Dict[str, Any], tick: int = 0) -> List[Dict[str, Any]]:
    """Map actual records to an explicit external-observation namespace.

    The original oracle row is retained under ``oracle``.  This makes it hard
    for a caller to mistake synthetic actual data for a prediction or to lose
    the source entity/link distinction.
    """
    scene_meta = scene.get("scene") or {}
    motion = _motion_kind(scene_meta)
    prov = scene.get("provenance") or {}
    kind = str(prov.get("kind") or "synthetic_ground_truth")
    out = []
    for row in iter_actual(scene, tick=tick):
        obs_prov: Dict[str, Any] = {
            "scene": scene_meta.get("name"),
            "oracle_path": scene.get("oracle_path"),
            "synthetic": True,
        }
        if motion != "static_snapshot":
            obs_prov["motion"] = motion
        obs: Dict[str, Any] = {
            "eid": row["entity"],
            "category": row.get("category"),
            "pos": [row["pos"][axis] for axis in ("x", "y", "z")],
            "tick": row["tick"],
            "source": "world-atta",
            "kind": kind,
            "provenance": obs_prov,
            "oracle": row,
        }
        if "rot_quat" in row:
            obs["rot_quat"] = list(row["rot_quat"])
        if "has_collision" in row:
            obs["has_collision"] = bool(row["has_collision"])
        if "part_in_collision" in row:
            obs["part_in_collision"] = bool(row["part_in_collision"])
        out.append(obs)
    return out
