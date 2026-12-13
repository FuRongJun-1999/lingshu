# -*- coding: utf-8 -*-
"""Out-of-wheel pure-stdlib Atta MCP config and P4/P5 geometry prior bridge.

This module bridges Atta CAD/mesh metrology outputs (``atta.facts/v1`` or full
``inspect`` documents) into lingshu's P4 (``entity/1``) and P5
(``worldstate/1``) contracts without importing ``atta``, ``bpy``, ``numpy``,
``scipy``, ``trimesh``, or ``lingshu.world``.

Key invariants:
- Geometry derived from Atta specs/facts is **always** tagged as
  ``evidence.kind = "prior"`` and ``attrs.synthetic = True`` (never
  ``"observed"``).
- Coordinate conversion maps Atta Z-up (``mm`` or ``m``) to lingshu Y-up
  metric via ``det = +1`` transform ``(x, y, z) -> (x, z, -y)``.
- Entity IDs (``eid``) and worldstate hashes are deterministic content digests
  (zero random UUIDs).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_ENTITY = "entity/1"
SCHEMA_WORLDSTATE = "worldstate/1"
SCHEMA_ATTA_FACTS = "atta.facts/v1"
SCHEMA_PRIOR_BUNDLE = "bridges.atta.prior_bundle/1"
MM_TO_M = 1e-3

_ALLOWED_PROFILES = ("core", "full")
_INTENTS = ("manufacture", "asset", "scene", "concept")
_LAYOUT_TARGET = {"place_on": "surface", "next_to": "ref", "facing": "target"}
_COLOR_FIELDS = ("color", "hex", "rgb", "base_color", "emission_color")
_PBR_FACTORS = (
    "metallic", "roughness", "alpha", "transmission", "coat_weight", "coat_roughness",
    "sheen_weight", "sheen_roughness", "anisotropic", "subsurface_weight",
)
_MATERIAL_COLORS: Dict[str, List[int]] = {
    "steel": [168, 174, 182],
    "aluminum": [196, 202, 208],
    "ceramic": [230, 228, 220],
    "copper": [184, 115, 82],
    "brass": [198, 166, 98],
    "plastic": [180, 188, 196],
}
_DEFAULT_COLOR = [180, 180, 180]


class AttaPriorError(ValueError):
    """Raised when Atta inspect/facts input or bridge arguments fail validation."""


def _reject_constant(value: str) -> Any:
    raise AttaPriorError("JSON contains non-finite constant: %s" % (value,))


def _finite_float_token(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise AttaPriorError("JSON contains non-finite float: %s" % (value,))
    return parsed


def _reject_duplicate(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise AttaPriorError("JSON contains duplicate key: %r" % (key,))
        out[key] = value
    return out


def _open_regular_file(path: os.PathLike[str] | str):
    """Open a local regular file via ``lingshu._local_file`` when available, else stdlib fallback."""
    if isinstance(path, bool) or path is None:
        raise AttaPriorError("path must be a non-empty local file path")
    try:
        raw_path = os.fspath(path)
    except TypeError as exc:
        raise AttaPriorError("path must be path-like: %s" % (exc,)) from exc
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise AttaPriorError("path must be a non-empty local file path")

    try:
        local_file = importlib.import_module("lingshu._local_file")
    except ModuleNotFoundError as exc:
        if exc.name not in ("lingshu", "lingshu._local_file"):
            raise
        local_file = None

    if local_file is not None:
        try:
            return local_file.open_regular_file(raw_path)
        except (local_file.LocalFileError, OSError) as exc:
            raise AttaPriorError("failed to open file %r: %s" % (raw_path, exc)) from exc

    # Standalone fallback for `-I` isolated runs where `lingshu` is not on sys.path.
    if "://" in raw_path or raw_path.replace("/", "\\").startswith("\\\\"):
        raise AttaPriorError("network or URI paths are not allowed: %r" % (raw_path,))
    candidate = Path(raw_path)
    try:
        if candidate.is_symlink():
            raise AttaPriorError("symlinks are not allowed: %r" % (raw_path,))
        st = candidate.stat()
        if not stat.S_ISREG(st.st_mode):
            raise AttaPriorError("path is not a regular file: %r" % (raw_path,))
        return open(candidate, "rb")
    except AttaPriorError:
        raise
    except OSError as exc:
        raise AttaPriorError("failed to open file %r: %s" % (raw_path, exc)) from exc


def load_strict_json(path: os.PathLike[str] | str) -> Dict[str, Any]:
    """Load a UTF-8 JSON object rejecting duplicate keys and NaN/Inf/overflow floats."""
    try:
        with _open_regular_file(path) as stream:
            raw_bytes = stream.read()
    except AttaPriorError:
        raise
    except OSError as exc:
        raise AttaPriorError("failed to read file: %s" % (exc,)) from exc

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AttaPriorError("JSON file must be valid UTF-8") from exc

    try:
        doc = json.loads(
            text,
            object_pairs_hook=_reject_duplicate,
            parse_constant=_reject_constant,
            parse_float=_finite_float_token,
        )
    except AttaPriorError:
        raise
    except (TypeError, ValueError) as exc:
        raise AttaPriorError("invalid JSON: %s" % (exc,)) from exc

    if not isinstance(doc, dict):
        raise AttaPriorError("top-level JSON value must be an object")
    return doc


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AttaPriorError("%s must be a non-empty string, got %r" % (name, value))
    return value.strip()


def _require_optional_str(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AttaPriorError("%s must be None or a non-empty string, got %r" % (name, value))
    return value.strip()


def _require_int(value: Any, name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AttaPriorError("%s must be a non-bool integer, got %r" % (name, value))
    if min_value is not None and value < min_value:
        raise AttaPriorError("%s must be >= %d, got %d" % (name, min_value, value))
    return value


def _require_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AttaPriorError("%s must be a finite number, got %r" % (name, value))
    try:
        out = float(value)
    except OverflowError as exc:
        raise AttaPriorError("%s is outside the finite number range" % name) from exc
    if not math.isfinite(out):
        raise AttaPriorError("%s must be finite, got %r" % (name, value))
    if strictly_positive and out <= 0.0:
        raise AttaPriorError("%s must be > 0, got %r" % (name, value))
    if min_value is not None and out < min_value:
        raise AttaPriorError("%s must be >= %r, got %r" % (name, min_value, value))
    if max_value is not None and out > max_value:
        raise AttaPriorError("%s must be <= %r, got %r" % (name, max_value, value))
    return _clean_zero(out)


def _require_vec3(value: Any, name: str, *, strictly_positive: bool = False) -> Tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise AttaPriorError("%s must be a 3-element sequence, got %r" % (name, value))
    return (
        _require_float(value[0], "%s[0]" % (name,), strictly_positive=strictly_positive),
        _require_float(value[1], "%s[1]" % (name,), strictly_positive=strictly_positive),
        _require_float(value[2], "%s[2]" % (name,), strictly_positive=strictly_positive),
    )


def _validate_finite_nested(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AttaPriorError("%s contains non-finite float %r" % (where, value))
        return _clean_zero(value)
    if isinstance(value, (list, tuple)):
        return [_validate_finite_nested(item, "%s[%d]" % (where, idx)) for idx, item in enumerate(value)]
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise AttaPriorError("%s dict key must be str, got %r" % (where, key))
            out[key] = _validate_finite_nested(item, "%s.%s" % (where, key))
        return out
    raise AttaPriorError("%s contains unsupported value type %s" % (where, type(value).__name__))


def _normalize_for_hash(value: Any, *, round_digits: Optional[int] = 6) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AttaPriorError("non-finite float cannot be hashed: %r" % (value,))
        rounded = round(value, round_digits) if round_digits is not None else value
        return _clean_zero(rounded)
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(item, round_digits=round_digits) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _normalize_for_hash(item, round_digits=round_digits)
            for key, item in value.items()
        }
    raise AttaPriorError("unsupported value type for canonical JSON: %s" % (type(value).__name__,))


def _canonical_json(value: Any, *, round_digits: Optional[int] = 6) -> str:
    normalized = _normalize_for_hash(value, round_digits=round_digits)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _resolve_color(model_meta: Dict[str, Any], facts: Dict[str, Any], material: Optional[str]) -> List[int]:
    raw_color = model_meta.get("color") if "color" in model_meta else facts.get("color")
    if raw_color is not None:
        if not isinstance(raw_color, (list, tuple)) or len(raw_color) != 3:
            raise AttaPriorError("color must be a 3-element RGB sequence, got %r" % (raw_color,))
        rgb: List[int] = []
        for idx, ch in enumerate(raw_color):
            val = _require_int(ch, "color[%d]" % (idx,), min_value=0)
            if val > 255:
                raise AttaPriorError("color[%d] must be <= 255, got %d" % (idx, val))
            rgb.append(val)
        return rgb
    if material is not None:
        mapped = _MATERIAL_COLORS.get(material.lower())
        if mapped is not None:
            return list(mapped)
    return list(_DEFAULT_COLOR)


def _material_color(value: Any, where: str) -> Any:
    if isinstance(value, str) and re.fullmatch(r"#(?:[\da-fA-F]{3}|[\da-fA-F]{6}|[\da-fA-F]{8})", value):
        return value
    if isinstance(value, dict) and set(value) == {"r", "g", "b"}:
        value = [value[key] for key in ("r", "g", "b")]
    if not isinstance(value, (list, tuple)) or len(value) not in (3, 4):
        raise AttaPriorError("%s requires a hex or RGB(A) color" % where)
    limit = 255 if all(type(c) is int for c in value) else 1
    for channel in value:
        _require_float(channel, where, min_value=0, max_value=limit)
    return list(value)


def _material_label(value: Any, where: str) -> Any:
    """Keep the authored preset or color without copying a full shader description."""
    if isinstance(value, str) and not value.startswith("#"):
        return _validate_single_line(value, where)
    if not isinstance(value, dict) or set(value) == {"r", "g", "b"}:
        return _material_color(value, where)
    if not value:
        raise AttaPriorError("%s must not be empty" % where)
    for key, param in value.items():
        field = "%s.%s" % (where, key)
        if key in _COLOR_FIELDS:
            _material_color(param, field)
        elif key in ("preset", "name", "label", "category", "texture_set"):
            _validate_single_line(param, field)
        elif key in _PBR_FACTORS:
            _require_float(param, field, min_value=0, max_value=1)
        elif key in ("emission_strength", "ior", "normal_strength", "roughness_mul"):
            _require_float(param, field, min_value=0, strictly_positive=key == "ior")
        elif key == "tint" and "texture_set" in value:
            if isinstance(param, list):
                _material_color(param, field)
            else:
                _require_float(param, field, min_value=0, max_value=1)
        elif key == "uv" and "texture_set" in value and isinstance(param, (dict, str)) and param:
            _validate_finite_nested(param, field)
        else:
            raise AttaPriorError("invalid material_map parameter %r" % key)
    for key in ("preset", "name", *_COLOR_FIELDS):
        if key in value:
            return value[key]
    return "inline"


def _material_summary(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict) or not raw:
        raise AttaPriorError("material_map must be a non-empty object")
    mapping = _validate_finite_nested(raw, "material_map")
    assignments = {}
    for tag, value in sorted(mapping.items()):
        _validate_single_line(tag, "material_map tag")
        assignments[tag] = _material_label(value, "material_map.%s" % tag)
    return {
        "count": len(assignments), "tags": list(assignments), "assignments": assignments,
        "sha256": hashlib.sha256(_canonical_json(mapping, round_digits=None).encode("utf-8")).hexdigest(),
    }


def _layout_rules(raw: Any) -> List[Dict[str, Any]]:
    """Normalize authored rules and resolve_layout reports, retaining Atta's Z-up axes."""
    if isinstance(raw, dict):
        raw = raw.get("placements", raw.get("relations"))
    if not isinstance(raw, list):
        raise AttaPriorError("layout requires a list of placements or relations")
    rules = []
    for i, row in enumerate(raw):
        where = "layout[%d]" % i
        if not isinstance(row, dict):
            raise AttaPriorError("%s must be an object" % where)
        op = row.get("op", row.get("type", row.get("kind")))
        if not isinstance(op, str) or op not in (*_LAYOUT_TARGET, "ground"):
            raise AttaPriorError("%s.op is unknown: %r" % (where, op))
        item = _validate_single_line(row.get("item", row.get("part", row.get("src"))), where + ".item")
        rule = {"op": op, "item": item}
        if op != "ground":
            field = _LAYOUT_TARGET[op]
            target = row.get(field, row.get("dst", row.get("target")))
            if op == "place_on" and target is None:
                target = row.get("ref")
            if op == "facing" and ("target_point_m" in row or "target_point_mm" in row
                                   or isinstance(target, (list, tuple))):
                target = row.get("target_point_mm", row.get("target_point_m", target))
                scale = MM_TO_M if "target_point_mm" in row else 1.0
                rule["target_point_m"] = [v * scale for v in _require_vec3(target, where + ".target_point")]
            else:
                rule[field] = _validate_single_line(target, where + "." + field)
                if rule[field] == item:
                    raise AttaPriorError("%s cannot reference itself" % where)
        for key in ("gap", "z", "offset", "contact"):
            if key + "_mm" in row or key + "_m" in row:
                source = key + "_mm" if key + "_mm" in row else key + "_m"
                scale = MM_TO_M if source.endswith("_mm") else 1.0
                if key in ("gap", "z"):
                    rule[key + "_m"] = _require_float(row[source], where + "." + source) * scale
                else:
                    rule[key + "_m"] = [v * scale for v in _require_vec3(row[source], where + "." + source)]
        for key, choices in (("side", ("+x", "-x", "+y", "-y", "+z", "-z")),
                             ("forward_axis", ("+x", "-x", "+y", "-y")),
                             ("align_z", ("base", "center", "top")), ("support", ("surface", "bbox"))):
            if key in row:
                if row[key] not in choices:
                    raise AttaPriorError("invalid %s.%s" % (where, key))
                rule[key] = row[key]
        for key in ("ray_hit", "raycast", "slope_align"):
            if key in row:
                if not isinstance(row[key], bool):
                    raise AttaPriorError("%s.%s must be a bool" % (where, key))
                rule[key] = row[key]
        rules.append(rule)
    return rules


def _atta_metadata(*sources: Dict[str, Any]) -> Dict[str, Any]:
    """Validate every supplied copy so a valid override cannot hide bad evidence."""
    metadata = {}
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("intent", "material_map", "layout"):
            if key not in source:
                continue
            value = source[key]
            if key == "intent":
                if not isinstance(value, str) or value not in _INTENTS:
                    raise AttaPriorError("unknown Atta intent: %r" % (value,))
            elif key == "material_map":
                value = _material_summary(value)
            else:
                value = _layout_rules(value)
            if key in metadata and metadata[key] != value:
                raise AttaPriorError("conflicting Atta %s declarations" % key)
            metadata[key] = value
    return metadata


def facts_to_entity_prior(
    inspect_doc: Dict[str, Any],
    *,
    category: str = "mechanical",
    mesh_ref: Optional[str] = None,
    tick: int = 0,
    ts: float = 0.0,
    confidence: float = 0.5,
    center_override_m: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Convert an Atta ``inspect`` output or ``atta.facts/v1`` dict into a P4 ``entity/1`` prior."""
    if not isinstance(inspect_doc, dict):
        raise AttaPriorError("inspect_doc must be a dict")

    cat = _require_nonempty_str(category, "category")
    mesh_ref_clean = _require_optional_str(mesh_ref, "mesh_ref")
    tick_val = _require_int(tick, "tick", min_value=0)
    ts_val = _require_float(ts, "ts")
    conf_val = _require_float(confidence, "confidence", min_value=0.0, max_value=1.0)
    override_vec = (
        _require_vec3(center_override_m, "center_override_m")
        if center_override_m is not None
        else None
    )

    model_meta: Dict[str, Any] = {}
    raw_verify = inspect_doc.get("verify")
    if raw_verify is not None and not isinstance(raw_verify, dict):
        raise AttaPriorError("inspect_doc.verify must be a dict or None")
    verify_meta = raw_verify or {}
    raw_verdict = inspect_doc.get("verdict")
    verdict = _require_optional_str(
        verify_meta.get("verdict") if raw_verdict is None else raw_verdict, "verdict"
    )

    if "facts" in inspect_doc:
        facts = inspect_doc.get("facts")
        if not isinstance(facts, dict):
            raise AttaPriorError("inspect_doc.facts must be a dict")
        raw_model = inspect_doc.get("model")
        if raw_model is not None and not isinstance(raw_model, dict):
            raise AttaPriorError("inspect_doc.model must be a dict or None")
        model_meta = raw_model or {}
    elif inspect_doc.get("method") == SCHEMA_ATTA_FACTS:
        facts = inspect_doc
    else:
        raise AttaPriorError(
            "expected full Atta inspect dict with 'facts' or standalone method=%r" % (SCHEMA_ATTA_FACTS,)
        )

    if facts.get("method") != SCHEMA_ATTA_FACTS:
        raise AttaPriorError(
            "facts.method must be %r, got %r" % (SCHEMA_ATTA_FACTS, facts.get("method"))
        )

    units = facts.get("units")
    if units == "mm":
        scale = MM_TO_M
    elif units == "m":
        scale = 1.0
    else:
        raise AttaPriorError("facts.units must be 'mm' or 'm', got %r" % (units,))

    bbox = facts.get("bbox_mm")
    if not isinstance(bbox, dict):
        raise AttaPriorError("facts.bbox_mm must be a dict")
    cx, cy, cz = _require_vec3(bbox.get("center"), "facts.bbox_mm.center")
    sx, sy, sz = _require_vec3(bbox.get("size"), "facts.bbox_mm.size", strictly_positive=True)

    volume_raw = _require_float(facts.get("volume_mm3"), "facts.volume_mm3", min_value=0.0)
    area_raw = _require_float(facts.get("area_mm2"), "facts.area_mm2", min_value=0.0)
    n_vertices = _require_int(facts.get("n_vertices"), "facts.n_vertices", min_value=1)
    n_tris = _require_int(facts.get("n_tris"), "facts.n_tris", min_value=1)

    closed = facts.get("closed")
    if not isinstance(closed, bool):
        raise AttaPriorError("facts.closed must be a bool, got %r" % (closed,))

    genus = facts.get("genus")
    if closed or "genus" not in facts or genus is not None:
        genus = _require_int(genus, "facts.genus", min_value=0)
    components = _require_int(facts.get("components"), "facts.components", min_value=0)
    euler = _require_int(facts.get("euler"), "facts.euler")
    boundary_edges = _require_int(facts.get("boundary_edges"), "facts.boundary_edges", min_value=0)
    non_manifold_edges = _require_int(
        facts.get("non_manifold_edges"), "facts.non_manifold_edges", min_value=0
    )

    raw_exact = facts.get("exact", False)
    if raw_exact is not None and not isinstance(raw_exact, bool):
        raise AttaPriorError("facts.exact must be a bool, got %r" % (raw_exact,))
    exact_flag = bool(raw_exact)
    one_line = _require_optional_str(facts.get("one_line"), "facts.one_line")

    # Z-up -> Y-up via det=+1: (x, y, z) -> (x, z, -y)
    if override_vec is not None:
        center_m = [override_vec[0], override_vec[1], override_vec[2]]
    else:
        center_m = [
            _clean_zero(cx * scale),
            _clean_zero(cz * scale),
            _clean_zero(-cy * scale),
        ]
    size_m = [
        _clean_zero(sx * scale),
        _clean_zero(sz * scale),
        _clean_zero(sy * scale),
    ]

    volume_m3 = _clean_zero(volume_raw * (scale ** 3))
    area_m2 = _clean_zero(area_raw * (scale ** 2))

    model_id = _require_optional_str(
        model_meta.get("model_id") if model_meta.get("model_id") is not None else facts.get("model_id"),
        "model_id",
    )
    spec_hash = _require_optional_str(
        model_meta.get("spec_hash")
        if model_meta.get("spec_hash") is not None
        else verify_meta.get("spec_hash", facts.get("spec_hash")),
        "spec_hash",
    )
    mesh_hash = _require_optional_str(
        model_meta.get("mesh_hash")
        if model_meta.get("mesh_hash") is not None
        else verify_meta.get("mesh_hash", facts.get("mesh_hash")),
        "mesh_hash",
    )
    model_name = _require_optional_str(
        model_meta.get("name") if model_meta.get("name") is not None else facts.get("name"),
        "name",
    )
    material = _require_optional_str(
        model_meta.get("material") if model_meta.get("material") is not None else facts.get("material"),
        "material",
    )
    color = _resolve_color(model_meta, facts, material)
    metadata = _atta_metadata(
        verify_meta, facts, inspect_doc if inspect_doc is not facts else {},
        model_meta, inspect_doc.get("geometry"), inspect_doc.get("spec"), model_meta.get("spec"),
    )

    geometry: Dict[str, Any] = {
        "center": center_m,
        "size": size_m,
        "rot": [0.0, 0.0, 0.0],
        "shape": "mesh",
        "mesh_ref": mesh_ref_clean,
    }

    identity_payload = {
        "schema": SCHEMA_ENTITY,
        "category": cat,
        "geometry": geometry,
        "material": material,
        "model_id": model_id,
        "spec_hash": spec_hash,
        "mesh_hash": mesh_hash,
        "name": model_name,
    }
    eid = "e_" + hashlib.sha256(_canonical_json(identity_payload).encode("utf-8")).hexdigest()[:12]

    attrs: Dict[str, Any] = {
        "synthetic": True,
        "source_schema": SCHEMA_ATTA_FACTS,
        "name": model_name,
        "model_id": model_id,
        **metadata,
        "verdict": verdict,
        "metrology": {
            "volume_m3": volume_m3,
            "area_m2": area_m2,
            "closed": closed,
            "genus": genus,
            "components": components,
            "n_vertices": n_vertices,
            "n_tris": n_tris,
            "euler": euler,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
            "exact": exact_flag,
            "one_line": one_line,
        },
    }

    raw_mass = facts.get("mass_properties")
    if raw_mass is None and "mass_properties" in inspect_doc:
        raw_mass = inspect_doc.get("mass_properties")
    if raw_mass is not None:
        if not isinstance(raw_mass, dict):
            raise AttaPriorError("mass_properties must be a dict")
        attrs["mass_properties"] = _validate_finite_nested(raw_mass, "mass_properties")

    return {
        "schema": SCHEMA_ENTITY,
        "eid": eid,
        "category": cat,
        "geometry": geometry,
        "appearance": {
            "color": color,
            "material": material,
        },
        "evidence": {
            "kind": "prior",
            "prior_source": SCHEMA_ATTA_FACTS,
            "confidence": conf_val,
            "credibility": {
                "visual": 0.0,
                "geometry": round(conf_val, 6),
            },
            "verification": "weak",
            "provenance": [
                {
                    "view": None,
                    "frame": tick_val,
                    "tool": "atta_metrology",
                    "tick": tick_val,
                    "ts": ts_val,
                    "model_id": model_id,
                    "spec_hash": spec_hash,
                    "mesh_hash": mesh_hash,
                    **copy.deepcopy(metadata),
                }
            ],
        },
        "time": {
            "first_seen": tick_val,
            "last_seen": tick_val,
            "observed_tick": None,
        },
        "attrs": attrs,
    }


def _layout_relations(entities: List[Dict[str, Any]], ts: float) -> List[Dict[str, Any]]:
    """Resolve known entity aliases and scope assembly-local parts to their owning prior."""
    aliases: Dict[str, set[str]] = {}
    for ent in entities:
        attrs = ent["attrs"]
        for alias in (ent["eid"], attrs.get("model_id"), attrs.get("name")):
            if alias is not None:
                aliases.setdefault(_require_nonempty_str(alias, "entity alias"), set()).add(ent["eid"])

    def endpoint(ref: str, owner: str) -> str:
        matches = aliases.get(ref)
        if not matches:
            return owner
        if len(matches) != 1:
            raise AttaPriorError("ambiguous layout reference %r" % ref)
        return next(iter(matches))

    relations = []
    for ent in entities:
        owner = ent["eid"]
        for rule in _layout_rules(ent["attrs"].get("layout", [])):
            op = rule["op"]
            if op == "ground":  # Unary placement, retained in the entity's layout.
                continue
            item = rule["item"]
            target = rule.get(_LAYOUT_TARGET[op])
            # P5 has no orientation predicate. A zero-weight adjacent edge
            # carries facing without asserting proximity to the target.
            relation = {
                "src": endpoint(item, owner),
                "dst": endpoint(target, owner) if target is not None else owner,
                "kind": "on" if op == "place_on" else "adjacent",
                "op": op,
                "weight": 0.0 if op == "facing" else _require_float(
                    ent["evidence"].get("confidence"), "confidence", min_value=0, max_value=1
                ),
                "ts": ts,
                "provenance": [{"tool": "atta_layout", "kind": "prior", "synthetic": True,
                                "eid": owner, **rule}],
            }
            if item not in aliases:
                relation["src_part"] = item
            if target is None:
                x, y, z = rule["target_point_m"]
                relation["target_point_m"] = [x, z, _clean_zero(-y)]
            elif target not in aliases:
                relation["dst_part"] = target
            relations.append(relation)
    return relations


def build_prior_worldstate(
    entities: Iterable[Dict[str, Any]],
    *,
    tick: int = 0,
    t: float = 0.0,
    tick_hz: float = 10.0,
) -> Dict[str, Any]:
    """Assemble validated prior ``entity/1`` records into a hashed P5 ``worldstate/1``."""
    if isinstance(entities, (str, bytes, dict)):
        raise AttaPriorError("entities must be a non-empty sequence of entity/1 dicts")
    entity_list = list(entities)
    if not entity_list:
        raise AttaPriorError("entities must be non-empty")

    tick_val = _require_int(tick, "tick", min_value=0)
    t_val = _require_float(t, "t")
    tick_hz_val = _require_float(tick_hz, "tick_hz", strictly_positive=True)

    seen_eids = set()
    validated: List[Dict[str, Any]] = []
    for idx, ent in enumerate(entity_list):
        if not isinstance(ent, dict):
            raise AttaPriorError("entities[%d] must be a dict" % (idx,))
        if ent.get("schema") != SCHEMA_ENTITY:
            raise AttaPriorError(
                "entities[%d].schema must be %r, got %r" % (idx, SCHEMA_ENTITY, ent.get("schema"))
            )
        eid = _require_nonempty_str(ent.get("eid"), "entities[%d].eid" % (idx,))
        if eid in seen_eids:
            raise AttaPriorError("duplicate entity eid: %r" % (eid,))
        seen_eids.add(eid)

        evidence = ent.get("evidence")
        if not isinstance(evidence, dict):
            raise AttaPriorError("entities[%d].evidence must be a dict" % (idx,))
        kind = evidence.get("kind")
        if kind != "prior":
            raise AttaPriorError(
                "entities[%d].evidence.kind must be 'prior', got %r" % (idx, kind)
            )
        attrs = ent.get("attrs")
        if not isinstance(attrs, dict) or attrs.get("synthetic") is not True:
            raise AttaPriorError("entities[%d].attrs.synthetic must be true" % idx)
        time = ent.get("time", {})
        if not isinstance(time, dict) or time.get("observed_tick") is not None:
            raise AttaPriorError("entities[%d] cannot have an observed_tick" % idx)

        validated.append(copy.deepcopy(_validate_finite_nested(ent, "entities[%d]" % (idx,))))

    validated.sort(key=lambda item: item["eid"])
    n_entities = len(validated)
    relations = _layout_relations(validated, t_val)

    worldstate: Dict[str, Any] = {
        "schema": SCHEMA_WORLDSTATE,
        "tick": tick_val,
        "clock": {
            "t": t_val,
            "tick_hz": tick_hz_val,
        },
        "coord": {
            "frame": "y-up-right-handed",
            "unit": "m",
            "origin": [0.0, 0.0, 0.0],
            "quant": 0.01,
        },
        "cameras": [],
        "entities": validated,
        "relations": relations,
        "voxels": None,
        "stats": {
            "n_entities": n_entities,
            "n_observed": 0,
            "n_prior": n_entities,
            "n_relations": len(relations),
        },
    }
    digest = hashlib.sha256(_canonical_json(worldstate, round_digits=6).encode("utf-8")).hexdigest()
    worldstate["hash"] = "sha256:" + digest
    return worldstate


def _validate_single_line(value: Any, name: str) -> str:
    text = _require_nonempty_str(value, name)
    if any(ch in text for ch in ("\n", "\r", "\x00")):
        raise AttaPriorError("%s must not contain newline or NUL characters" % (name,))
    return text


def _yaml_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def dsh_mcp_patch_config(
    python_exe: str,
    *,
    profile: str = "core",
    server_name: str = "atta",
    atta_home: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a DSH ``cordis.patch.yml`` insert config dict for the out-of-wheel Atta MCP server."""
    exe = _validate_single_line(python_exe, "python_exe")
    srv = _validate_single_line(server_name, "server_name")
    if any(ch.isspace() for ch in srv):
        raise AttaPriorError("server_name must not contain whitespace: %r" % (server_name,))
    if profile not in _ALLOWED_PROFILES:
        raise AttaPriorError(
            "profile must be one of %r, got %r" % (_ALLOWED_PROFILES, profile)
        )
    home_val = _validate_single_line(atta_home, "atta_home") if atta_home is not None else None

    config: Dict[str, Any] = {
        "serverName": srv,
        "transport": "stdio",
        "command": exe,
        "args": ["-I", "-X", "utf8", "-m", "atta.agent.mcp", "--profile", profile],
    }
    if home_val is not None:
        config["env"] = {"ATTA_HOME": home_val}

    entry_id = "mcp-atta-geometry" if srv == "atta" else "mcp-%s" % (srv,)
    return {
        "insert": [
            {
                "id": entry_id,
                "name": "@deepseek-ai/dsh-mcp-client",
                "config": config,
            }
        ]
    }


def format_dsh_mcp_yaml(
    python_exe: str,
    *,
    profile: str = "core",
    server_name: str = "atta",
    atta_home: Optional[str] = None,
) -> str:
    """Render ``dsh_mcp_patch_config`` as YAML matching ``bridges/dsh/README.md``."""
    patch = dsh_mcp_patch_config(
        python_exe,
        profile=profile,
        server_name=server_name,
        atta_home=atta_home,
    )
    entry = patch["insert"][0]
    cfg = entry["config"]
    args_rendered = ", ".join(_yaml_quote(arg) for arg in cfg["args"])
    lines = [
        "- insert:",
        "    - id: %s" % (entry["id"],),
        "      name: %s" % (_yaml_quote(entry["name"]),),
        "      config:",
        "        serverName: %s" % (cfg["serverName"],),
        "        transport: %s" % (cfg["transport"],),
        "        command: %s" % (_yaml_quote(cfg["command"]),),
        "        args: [%s]" % (args_rendered,),
    ]
    if "env" in cfg:
        lines.append("        env:")
        for key, val in cfg["env"].items():
            lines.append("          %s: %s" % (key, _yaml_quote(val)))
    return "\n".join(lines) + "\n"


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise AttaPriorError(message)


def _emit_json(payload: Dict[str, Any]) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")


def _build_cli_parser() -> _JsonArgumentParser:
    parser = _JsonArgumentParser(
        prog="bridges.atta.priors",
        description="Out-of-wheel Atta geometry prior & DSH MCP config bridge",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser(
        "inspect-to-prior",
        help="Convert Atta inspect/facts JSON files to P4 entity/1 or P5 worldstate/1",
    )
    p_ins.add_argument("inputs", nargs="+", help="Path(s) to Atta inspect or atta.facts/v1 JSON files")
    p_ins.add_argument("--out", default=None, help="Output JSON file path")
    p_ins.add_argument("--worldstate", action="store_true", help="Wrap entities in P5 worldstate/1")
    p_ins.add_argument("--category", default="mechanical", help="Entity category (default: mechanical)")
    p_ins.add_argument("--mesh-ref", default=None, help="Optional external mesh reference")
    p_ins.add_argument("--tick", type=int, default=0, help="World tick >= 0 (default: 0)")
    p_ins.add_argument("--ts", type=float, default=0.0, help="Timestamp in seconds (default: 0.0)")
    p_ins.add_argument("--tick-hz", type=float, default=10.0, help="Worldstate clock Hz > 0 (default: 10.0)")
    p_ins.add_argument("--confidence", type=float, default=0.5, help="Prior confidence in [0, 1]")

    p_mcp = sub.add_parser(
        "mcp-config",
        help="Generate DSH cordis.patch.yml insert snippet for Atta MCP",
    )
    p_mcp.add_argument("--python", required=True, dest="python_exe", help="Path to Atta venv python")
    p_mcp.add_argument("--profile", default="core", choices=list(_ALLOWED_PROFILES), help="Atta MCP profile")
    p_mcp.add_argument("--server-name", default="atta", help="MCP serverName (default: atta)")
    p_mcp.add_argument("--atta-home", default=None, help="Optional ATTA_HOME override")
    p_mcp.add_argument("--yaml", action="store_true", help="Include rendered YAML in output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning 0 on success or 2 on validation/usage error."""
    try:
        parser = _build_cli_parser()
        args = parser.parse_args(list(argv) if argv is not None else None)

        if args.command == "inspect-to-prior":
            entities: List[Dict[str, Any]] = []
            for input_path in args.inputs:
                doc = load_strict_json(input_path)
                entities.append(
                    facts_to_entity_prior(
                        doc,
                        category=args.category,
                        mesh_ref=args.mesh_ref,
                        tick=args.tick,
                        ts=args.ts,
                        confidence=args.confidence,
                    )
                )

            if args.worldstate:
                output_doc: Dict[str, Any] = build_prior_worldstate(
                    entities,
                    tick=args.tick,
                    t=args.ts,
                    tick_hz=args.tick_hz,
                )
            elif len(entities) == 1:
                output_doc = entities[0]
            else:
                output_doc = {
                    "schema": SCHEMA_PRIOR_BUNDLE,
                    "entities": sorted(entities, key=lambda item: item["eid"]),
                }

            rendered = json.dumps(output_doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if args.out is not None:
                out_raw = _validate_single_line(args.out, "--out")
                out_path = Path(out_raw)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered, encoding="utf-8", newline="\n")
                _emit_json(
                    {
                        "ok": True,
                        "schema": output_doc["schema"],
                        "n_entities": len(entities),
                        "out": str(out_path),
                        "eids": [ent["eid"] for ent in entities],
                    }
                )
            else:
                _emit_json(
                    {
                        "ok": True,
                        "schema": output_doc["schema"],
                        "n_entities": len(entities),
                        "result": output_doc,
                    }
                )
            return 0

        if args.command == "mcp-config":
            patch = dsh_mcp_patch_config(
                args.python_exe,
                profile=args.profile,
                server_name=args.server_name,
                atta_home=args.atta_home,
            )
            payload: Dict[str, Any] = {"ok": True, "config": patch}
            if args.yaml:
                payload["yaml"] = format_dsh_mcp_yaml(
                    args.python_exe,
                    profile=args.profile,
                    server_name=args.server_name,
                    atta_home=args.atta_home,
                )
            _emit_json(payload)
            return 0

        raise AttaPriorError("unsupported command: %r" % (args.command,))
    except (AttaPriorError, OSError, UnicodeDecodeError, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code == 0:
            return 0
        _emit_json({"ok": False, "error": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
