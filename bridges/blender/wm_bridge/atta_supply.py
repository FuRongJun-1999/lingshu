# -*- coding: utf-8 -*-
"""Read-only Atta-to-wm_bridge geometry supply adapter (pure standard library).

Consumes an Atta ``atta.deliver/v3`` directory only after passing
``wm_bridge.atta_receipt.verify_atta_receipt()``, converts verified OBJ meshes
from declared units (``mm`` -> ``m``, or ``m`` -> ``m``) in Z-up coordinates,
canonicalizes face ordering via ``wm_bridge.geom`` (so ``mesh.obj``
carries ``# normalize: scale=1.0 center=(0.000000,0.000000,0.000000)`` and is
byte-deterministic), and writes a portable ``supply_receipt.json`` with no host
absolute paths.

Design invariants
-----------------
* Pure Python standard library only; zero ``lingshu.world`` mutations.
* Fail-closed on unverified receipts, missing/unknown units, non-finite OBJ
  coordinates, out-of-range face indices, empty geometry, or output paths
  overlapping the source delivery root.
* ``synthetic_ground_truth: True`` and explicit ``geometry_proof`` are always
  preserved: tessellated OBJ derivatives are never promoted to exact CAD or
  real-camera RGB-to-3D reconstruction evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import atta_receipt as AR
from . import geom as G
from . import manifest as M

SCHEMA_SUPPLY = "wm_bridge.atta_supply/1"

_UNIT_TO_METERS: Dict[str, float] = {
    "mm": 1e-3,
    "m": 1.0,
}

_DEFAULT_RGB: Tuple[float, float, float] = (0.66, 0.62, 0.53)

MATERIAL_RGB: Dict[str, Tuple[float, float, float]] = {
    "default": _DEFAULT_RGB,
    "ceramic": (0.66, 0.62, 0.53),
    "steel": (0.58, 0.60, 0.63),
    "aluminum": (0.77, 0.79, 0.82),
    "aluminium": (0.77, 0.79, 0.82),
    "brass": (0.78, 0.58, 0.25),
    "copper": (0.79, 0.43, 0.30),
    "titanium": (0.54, 0.52, 0.49),
    "iron": (0.42, 0.43, 0.45),
    "bronze": (0.55, 0.39, 0.22),
    "gold": (0.85, 0.66, 0.22),
    "silver": (0.86, 0.87, 0.88),
    "pla": (0.76, 0.77, 0.79),
    "abs": (0.22, 0.23, 0.25),
    "nylon": (0.82, 0.80, 0.74),
    "plastic": (0.68, 0.68, 0.70),
    "wood": (0.46, 0.30, 0.17),
    "rubber": (0.08, 0.08, 0.09),
    "glass": (0.75, 0.84, 0.88),
    "matte_black": (0.05, 0.05, 0.05),
    "matte_white": (0.85, 0.85, 0.83),
}

_SAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AttaSupplyError(ValueError):
    """Atta delivery could not be safely converted to a bridge geometry supply."""


def _sanitize_ident(raw: Optional[str], fallback: str) -> str:
    text = str(raw or "").strip()
    cleaned = _SAFE_IDENT_RE.sub("_", text).strip("_")
    return cleaned or fallback


def _validate_filename(name: Any, label: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise AttaSupplyError("%s 必须是非空文件名：%r" % (label, name))
    stripped = name.strip()
    if "/" in stripped or "\\" in stripped or stripped in (".", ".."):
        raise AttaSupplyError("%s 必须是单级文件名：%r" % (label, name))
    if Path(stripped).name != stripped or Path(stripped).drive:
        raise AttaSupplyError("%s 非法文件名：%r" % (label, name))
    try:
        AR.require_portable_path(stripped)
    except AR.AttaEvidenceError as exc:
        raise AttaSupplyError("%s 非法文件名：%r" % (label, name)) from exc
    return stripped


def _resolve_material(doc: Mapping[str, Any]) -> Tuple[str, Tuple[float, float, float]]:
    raw_mat = doc.get("material")
    if not isinstance(raw_mat, str) or not raw_mat.strip():
        finish = doc.get("finish")
        if isinstance(finish, Mapping):
            raw_mat = finish.get("material")
    if not isinstance(raw_mat, str) or not raw_mat.strip():
        return "M_default", _DEFAULT_RGB
    key = raw_mat.strip().lower()
    rgb = MATERIAL_RGB.get(key, _DEFAULT_RGB)
    slug = _sanitize_ident(key, "default")
    return "M_%s" % slug, rgb


def _material_name(value: str, line_no: int) -> str:
    # The downstream MTL reader takes one token after newmtl.
    if not value or re.search(r"[\x00-\x1f/\\:]", value):
        raise AttaSupplyError("invalid material name at line %d" % line_no)
    return value


def _parse_mtl(text: str) -> Dict[str, Optional[Tuple[float, float, float]]]:
    colors = {}
    current = None
    for line_no, raw in enumerate(text.splitlines(), 1):
        fields = raw.partition("#")[0].split(None, 1)
        if not fields:
            continue
        tag, value = fields[0], fields[1].strip() if len(fields) == 2 else ""
        if tag == "newmtl":
            current = _material_name(value, line_no)
            if current in colors:
                raise AttaSupplyError("duplicate newmtl: %r" % current)
            colors[current] = None
        elif tag == "Kd":
            if current is None or colors[current] is not None:
                raise AttaSupplyError("unexpected Kd at line %d" % line_no)
            try:
                rgb = tuple(float(x) for x in value.split())
            except ValueError as exc:
                raise AttaSupplyError("invalid Kd at line %d" % line_no) from exc
            if len(rgb) != 3 or not all(0.0 <= c <= 1.0 for c in rgb):
                raise AttaSupplyError("Kd requires three finite channels in [0,1] at line %d" % line_no)
            colors[current] = rgb
        # Texture paths and other shader parameters are never followed.
    return colors


def _parse_scale(scale: Any) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise AttaSupplyError("scale 必须是有限正数，收到 %r" % (scale,))
    val = float(scale)
    if not math.isfinite(val) or val <= 0.0:
        raise AttaSupplyError("scale 必须是有限正数，收到 %r" % (scale,))
    return val


def _parse_obj_index(tok: str, n_verts: int, line_no: int) -> int:
    head = tok.split("/", 1)[0]
    try:
        idx = int(head)
    except ValueError as exc:
        raise AttaSupplyError("第 %d 行面索引非法：%r" % (line_no, tok)) from exc
    if idx == 0:
        raise AttaSupplyError("第 %d 行 OBJ 顶点索引不得为 0：%r" % (line_no, tok))
    vi = idx - 1 if idx > 0 else n_verts + idx
    if not (0 <= vi < n_verts):
        raise AttaSupplyError(
            "第 %d 行面索引越界：%r（当前已读顶点数 %d）" % (line_no, tok, n_verts)
        )
    return vi


def parse_atta_obj(
    text: str,
    *,
    default_name: str = "model",
    scale: float = 1e-3,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Parse an Atta Wavefront OBJ into scaled Z-up metre mesh dicts.

    Supports ``v``, ``o``/``g``, ``mtllib``, ``usemtl`` and ``f`` (triangles, quads, and n-gons via
    fan triangulation; positive 1-based and negative relative indices).
    Each group's referenced vertices are compacted to local 0-based indices so
    ``wm_bridge.geom.write_obj()`` emits self-contained, byte-reproducible groups.
    """
    if not isinstance(text, str):
        raise AttaSupplyError("OBJ 内容必须是字符串")
    scale_val = _parse_scale(scale)
    base_group = _sanitize_ident(default_name, "model")

    global_verts: List[Tuple[float, float, float]] = []
    group_order: List[str] = []
    group_tris: Dict[str, List[Tuple[int, int, int]]] = {}
    group_materials: Dict[str, List[Optional[str]]] = {}
    libraries: List[str] = []
    current_material = None
    current_group: Optional[str] = None

    stats: Dict[str, int] = {
        "v_in": 0,
        "f_in": 0,
        "tri_in": 0,
        "quad_in": 0,
        "ngon_in": 0,
        "tris_out": 0,
        "degenerate_dropped": 0,
    }

    def _ensure_group(name: str) -> str:
        if name not in group_tris:
            group_order.append(name)
            group_tris[name] = []
            group_materials[name] = []
        return name

    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.partition("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v":
            if len(parts) != 4:
                raise AttaSupplyError("第 %d 行顶点必须含 3 个坐标：%r" % (line_no, raw_line))
            try:
                coords = tuple(float(tok) for tok in parts[1:4])
            except ValueError as exc:
                raise AttaSupplyError("第 %d 行顶点非数值：%r" % (line_no, raw_line)) from exc
            if not all(math.isfinite(c) for c in coords):
                raise AttaSupplyError("第 %d 行顶点含非有限数值：%r" % (line_no, raw_line))
            scaled = (coords[0] * scale_val, coords[1] * scale_val, coords[2] * scale_val)
            if not all(math.isfinite(c) for c in scaled):
                raise AttaSupplyError("第 %d 行顶点缩放溢出：%r" % (line_no, raw_line))
            global_verts.append(scaled)
        elif tag in ("o", "g"):
            raw_name = line[len(tag):].strip()
            current_group = _ensure_group(_sanitize_ident(raw_name, base_group))
        elif tag == "mtllib":
            # Multiple declarations and sibling filenames containing spaces.
            for ref in re.split(r"(?<=\.mtl)\s+", line[len(tag):].strip(), flags=re.I):
                filename = _validate_filename(ref.removeprefix("./"), "mtllib")
                if not filename.lower().endswith(".mtl"):
                    raise AttaSupplyError("mtllib must reference a sibling .mtl file")
                if filename not in libraries:
                    libraries.append(filename)
        elif tag == "usemtl":
            current_material = _material_name(line[len(tag):].strip(), line_no)
        elif tag == "f":
            toks = parts[1:]
            if len(toks) < 3:
                raise AttaSupplyError("第 %d 行面顶点数不足 3：%r" % (line_no, raw_line))
            stats["f_in"] += 1
            if len(toks) == 3:
                stats["tri_in"] += 1
            elif len(toks) == 4:
                stats["quad_in"] += 1
            else:
                stats["ngon_in"] += 1
            vis = [_parse_obj_index(tok, len(global_verts), line_no) for tok in toks]
            target = current_group if current_group is not None else _ensure_group(base_group)
            bucket = group_tris[target]
            for i in range(2, len(vis)):
                tri = (vis[0], vis[i - 1], vis[i])
                if len({tri[0], tri[1], tri[2]}) < 3:
                    stats["degenerate_dropped"] += 1
                    continue
                bucket.append(tri)
                group_materials[target].append(current_material)

    stats["v_in"] = len(global_verts)
    meshes: List[Dict[str, Any]] = []
    used_names: Dict[str, int] = {}

    for gname in group_order:
        tris_global = group_tris[gname]
        if not tris_global:
            continue
        used_global = sorted({gi for t in tris_global for gi in t})
        remap = {gi: li for li, gi in enumerate(used_global)}
        local_verts = [global_verts[gi] for gi in used_global]
        local_tris = [(remap[a], remap[b], remap[c]) for a, b, c in tris_global]
        cnt = used_names.get(gname, 0)
        used_names[gname] = cnt + 1
        final_name = gname if cnt == 0 else "%s_%d" % (gname, cnt)
        mesh = {
            "name": final_name,
            "verts": local_verts,
            "tris": local_tris,
        }
        if libraries or any(group_materials[gname]):
            mesh["mtllibs"] = libraries
            mesh["face_materials"] = group_materials[gname]
        meshes.append(mesh)
        stats["tris_out"] += len(local_tris)

    if not global_verts or not meshes or stats["tris_out"] == 0:
        raise AttaSupplyError("OBJ 为空或不含有效三角面")
    return meshes, stats


def _source_text(path: Path, claim: Optional[Mapping[str, Any]]) -> Tuple[str, str, int]:
    """Bind the bytes used for conversion to their verified row or sidecar digest."""
    limit = claim["bytes"] if claim is not None else 16 << 20
    with AR._open_receipt_file(path) as stream:
        data = stream.read(limit + 1)
    digest = hashlib.sha256(data).hexdigest()
    if claim is not None and (len(data) != limit or digest != claim["sha256"]):
        raise AttaSupplyError("delivery file changed during import: %s" % path.name)
    if len(data) > limit:
        raise AttaSupplyError("MTL sidecar is too large")
    try:
        return data.decode("utf-8-sig"), digest, len(data)
    except UnicodeDecodeError as exc:
        raise AttaSupplyError("invalid UTF-8 in %s" % path.name) from exc


def _load_libraries(obj_path, libraries, root, verified, cache, sources):
    palette = {}
    for name in libraries:
        # Names have already passed the single-component check. Keep the
        # original path so the regular-file helper can refuse symlinks.
        path = obj_path.with_name(name)
        if not AR._inside(root, path):
            raise AttaSupplyError("mtllib outside delivery root")
        if path not in cache:
            claim = verified.get(path)
            text, digest, size = _source_text(path, claim)
            cache[path] = _parse_mtl(text)
            sources.append({"name": path.relative_to(root).as_posix(), "sha256": digest,
                            "bytes": size, "manifest_verified": claim is not None})
        for material, rgb in cache[path].items():
            if material in palette and palette[material] != rgb:
                raise AttaSupplyError("ambiguous mtllib definition: %s" % material)
            palette[material] = rgb
    return palette


def _assign_materials(mesh, palette, default, slots, colors):
    """Resolve colors within this OBJ, then allocate unique names in the combined MTL."""
    raw_names = mesh.get("face_materials")
    if raw_names is None:
        raw_names = [None] * len(mesh["tris"])
    names = {}
    for raw in sorted(set(raw_names), key=lambda name: name or ""):
        label = raw or default[0]
        rgb = palette.get(raw)
        if rgb is None:
            rgb = MATERIAL_RGB.get(raw.lower().removeprefix("m_"), default[1]) if raw else default[1]
        key = (label, rgb)
        if key not in slots:
            base = re.sub(r"\s+", "_", label)
            token = base
            number = 1
            while token in colors:
                number += 1
                token = "%s_%d" % (base, number)
            slots[key] = token
            colors[token] = rgb
        names[raw] = slots[key]
    mapped = [names[name] for name in raw_names]
    mesh["face_materials"] = mapped
    mesh["material"] = mapped[0]
    mesh["materials"] = [(name, colors[name]) for name in sorted(set(mapped))]


def _canonical_materials(mesh):
    """Mirror geom's cyclic triangle order, breaking identical-face ties by material."""
    buckets = {}
    for tri, name in zip(mesh["tris"], mesh["face_materials"], strict=True):
        buckets.setdefault(name, []).append(tri)
    if len(buckets) == 1:
        yield from mesh["face_materials"]
        return
    pairs = ((tri, name) for name, tris in buckets.items() for tri in G.canonical_tris(tris))
    for _, name in sorted(pairs):
        yield name


def _write_meshes(mtl_path, obj_path, meshes, head):
    if all(len(mesh["materials"]) == 1 for mesh in meshes):
        G.write_obj(str(mtl_path), str(obj_path), meshes, head=head)
        return
    # geom formats one usemtl per group. Replace just those switches, leaving
    # the canonical vertices, global face indices and shared topology intact.
    text, mtl_rows, _ = G.format_obj(meshes, head=head, mtl_name=mtl_path.name)
    names = (name for mesh in meshes for name in _canonical_materials(mesh))
    active = None
    with obj_path.open("w", encoding="utf-8", newline="\n") as stream:
        for line in text.splitlines():
            if line.startswith("usemtl "):
                active = None
                continue
            if line.startswith("f "):
                name = next(names)
                if active != name:
                    stream.write("usemtl %s\n" % name)
                    active = name
            stream.write(line + "\n")
    mtl_path.write_text("\n".join(mtl_rows) + "\n", encoding="utf-8", newline="\n")


def _single_mesh_facts(verts: Sequence[Tuple[float, float, float]],
                       tris: Sequence[Tuple[int, int, int]]) -> Dict[str, Any]:
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    bmin = [round(min(xs), 6), round(min(ys), 6), round(min(zs), 6)]
    bmax = [round(max(xs), 6), round(max(ys), 6), round(max(zs), 6)]
    size = [round(bmax[i] - bmin[i], 6) for i in range(3)]

    vol6 = 0.0
    half_edges: Dict[Tuple[int, int], int] = {}
    for a, b, c in tris:
        v0, v1, v2 = verts[a], verts[b], verts[c]
        cx = v1[1] * v2[2] - v1[2] * v2[1]
        cy = v1[2] * v2[0] - v1[0] * v2[2]
        cz = v1[0] * v2[1] - v1[1] * v2[0]
        vol6 += v0[0] * cx + v0[1] * cy + v0[2] * cz
        for u, v in ((a, b), (b, c), (c, a)):
            half_edges[(u, v)] = half_edges.get((u, v), 0) + 1

    signed_vol = vol6 / 6.0
    watertight = bool(tris) and all(
        cnt == 1 and half_edges.get((v, u), 0) == 1
        for (u, v), cnt in half_edges.items()
    )
    return {
        "vertices": len(verts),
        "faces": len(tris),
        "bbox_min_m": bmin,
        "bbox_max_m": bmax,
        "size_m": size,
        "signed_volume_m3": round(signed_vol, 12),
        "watertight": watertight,
        "outward_oriented": bool(watertight and signed_vol > 0.0),
    }


def compute_mesh_facts(meshes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute pure-stdlib bbox, signed volume, and half-edge watertightness."""
    if not meshes:
        raise AttaSupplyError("meshes 不能为空")
    part_rows: List[Dict[str, Any]] = []
    all_mins: List[List[float]] = []
    all_maxs: List[List[float]] = []
    total_v = 0
    total_f = 0
    total_vol = 0.0
    all_wt = True
    all_out = True
    for ob in meshes:
        verts = ob["verts"]
        tris = ob["tris"]
        facts = _single_mesh_facts(verts, tris)
        part_rows.append({"name": str(ob["name"]), **facts})
        all_mins.append(facts["bbox_min_m"])
        all_maxs.append(facts["bbox_max_m"])
        total_v += facts["vertices"]
        total_f += facts["faces"]
        total_vol += facts["signed_volume_m3"]
        all_wt = all_wt and facts["watertight"]
        all_out = all_out and facts["outward_oriented"]

    bmin = [round(min(r[i] for r in all_mins), 6) for i in range(3)]
    bmax = [round(max(r[i] for r in all_maxs), 6) for i in range(3)]
    size = [round(bmax[i] - bmin[i], 6) for i in range(3)]
    return {
        "part_count": len(part_rows),
        "vertices": total_v,
        "faces": total_f,
        "bbox_min_m": bmin,
        "bbox_max_m": bmax,
        "size_m": size,
        "signed_volume_m3": round(total_vol, 12),
        "watertight": all_wt,
        "outward_oriented": all_out,
        "parts": part_rows,
    }


def supply_from_atta(
    scene_dir: os.PathLike[str] | str,
    out_dir: os.PathLike[str] | str,
    *,
    manifest_path: Optional[os.PathLike[str] | str] = None,
    allow_degraded: bool = False,
    allow_partial: bool = False,
    require_method: str = AR.METHOD,
    manifest_out: Optional[os.PathLike[str] | str] = None,
    units_override: Optional[str] = None,
    obj_name: str = "mesh.obj",
    mtl_name: str = "mesh.mtl",
    receipt_name: str = "supply_receipt.json",
) -> Dict[str, Any]:
    """Verify an Atta delivery and export deterministic Z-up metre OBJ/MTL."""
    obj_fn = _validate_filename(obj_name, "obj_name")
    mtl_fn = _validate_filename(mtl_name, "mtl_name")
    receipt_fn = _validate_filename(receipt_name, "receipt_name")
    if len({obj_fn.casefold(), mtl_fn.casefold(), receipt_fn.casefold()}) != 3:
        raise AttaSupplyError("obj_name / mtl_name / receipt_name 必须互不相同")

    if units_override is not None:
        if not isinstance(units_override, str) or units_override.strip().lower() not in _UNIT_TO_METERS:
            raise AttaSupplyError("units_override 非法，仅支持 'mm' 或 'm'：%r" % (units_override,))
        override_norm: Optional[str] = units_override.strip().lower()
    else:
        override_norm = None

    scene_root = Path(scene_dir).expanduser().resolve()
    out_root = Path(out_dir).expanduser().resolve()
    if out_root == scene_root or AR._inside(scene_root, out_root):
        raise AttaSupplyError("out_dir 不能与 scene_dir 重合或位于其内部")

    if manifest_out is not None:
        man_out_path = Path(manifest_out).expanduser().resolve()
        if man_out_path == scene_root or AR._inside(scene_root, man_out_path):
            raise AttaSupplyError("manifest_out 不能位于 scene_dir 内部")
        if man_out_path in {out_root / obj_fn, out_root / mtl_fn, out_root / receipt_fn}:
            raise AttaSupplyError("manifest_out 不能覆盖导出制品文件")
    else:
        man_out_path = None

    # 1. Fail-closed verification gate BEFORE touching out_dir.
    summary = AR.verify_atta_receipt(
        scene_root,
        manifest_path=manifest_path,
        allow_degraded=allow_degraded,
        allow_partial=allow_partial,
        require_method=require_method,
    )

    obj_rows = [
        row for row in summary["files"]
        if row.get("ok") and row.get("format") == "obj"
    ]
    if not obj_rows:
        raise AttaSupplyError("已验证交付中不含可用的 obj 文件")
    obj_rows.sort(key=lambda r: (str(r.get("part") or ""), Path(r["path"]).name))

    raw_doc = AR.load_strict_json(summary["manifest_path"])
    default_material = _resolve_material(raw_doc)
    verified = {Path(row["path"]): row for row in summary["files"] if row["ok"]}
    mtl_cache = {}
    source_mtl_meta = []
    material_slots = {}
    colors = {}
    counts = Counter()
    has_materials = False

    # 2. Parse & convert every verified OBJ into Z-up metres.
    collected: List[Dict[str, Any]] = []
    used_group_names: Dict[str, int] = {}
    agg_stats: Dict[str, int] = {
        "v_in": 0,
        "f_in": 0,
        "tri_in": 0,
        "quad_in": 0,
        "ngon_in": 0,
        "tris_out": 0,
        "degenerate_dropped": 0,
    }
    source_obj_meta: List[Dict[str, Any]] = []

    for row in obj_rows:
        raw_units = override_norm if override_norm is not None else (row.get("units") or summary.get("units"))
        if not isinstance(raw_units, str) or raw_units.strip().lower() not in _UNIT_TO_METERS:
            raise AttaSupplyError("OBJ 缺少有效单位（仅支持 'mm' 或 'm'）：%r" % (raw_units,))
        unit_norm = raw_units.strip().lower()
        scale = _UNIT_TO_METERS[unit_norm]

        source = Path(row["path"])
        text, _, _ = _source_text(source, row)

        part_label = row.get("part")
        default_group = str(part_label) if part_label else Path(row["path"]).stem
        parsed_meshes, st = parse_atta_obj(text, default_name=default_group, scale=scale)
        libraries = parsed_meshes[0].get("mtllibs", [])
        palette = _load_libraries(source, libraries, scene_root, verified, mtl_cache, source_mtl_meta)
        for k, v in st.items():
            agg_stats[k] = agg_stats.get(k, 0) + int(v)

        for ob in parsed_meshes:
            base_nm = ob["name"]
            if len(obj_rows) > 1 and part_label:
                part_slug = _sanitize_ident(str(part_label), "part")
                if not base_nm.startswith(part_slug):
                    base_nm = "%s_%s" % (part_slug, base_nm)
            cnt = used_group_names.get(base_nm, 0)
            used_group_names[base_nm] = cnt + 1
            uniq_name = base_nm if cnt == 0 else "%s_%d" % (base_nm, cnt)
            ob["name"] = uniq_name
            has_materials |= "face_materials" in ob
            _assign_materials(ob, palette, default_material, material_slots, colors)
            counts.update(ob["face_materials"])
            collected.append(ob)

        source_obj_meta.append({
            "part": part_label,
            "name": Path(row["path"]).name,
            "sha256": row["sha256"],
            "bytes": row["bytes"],
            "units": unit_norm,
        })

    # Sort deterministically before computing facts and writing OBJ.
    collected.sort(key=lambda m: m["name"])
    geom_facts = compute_mesh_facts(collected)

    out_root.mkdir(parents=True, exist_ok=True)
    obj_path = out_root / obj_fn
    mtl_path = out_root / mtl_fn
    receipt_path = out_root / receipt_fn

    head = G.obj_head() + [
        "# source: %s model_id=%s" % (SCHEMA_SUPPLY, summary["model_id"]),
    ]
    _write_meshes(mtl_path, obj_path, collected, head)

    obj_sha = AR.sha256_file(obj_path)
    mtl_sha = AR.sha256_file(mtl_path)
    obj_bytes = os.path.getsize(obj_path)
    mtl_bytes = os.path.getsize(mtl_path)

    version_val = summary.get("version") if "version" in summary else raw_doc.get("version")
    codename_val = summary.get("codename") if "codename" in summary else raw_doc.get("codename")
    bevel_val = summary.get("bevel_policy") if "bevel_policy" in summary else raw_doc.get("bevel_policy")

    receipt: Dict[str, Any] = {
        "schema": SCHEMA_SUPPLY,
        "source": {
            "manifest_schema": summary["schema"],
            "method": summary.get("method"),
            "version": version_val,
            "codename": codename_val,
            "model_id": summary["model_id"],
            "spec_hash": summary["spec_hash"],
            "mesh_hash": summary["mesh_hash"],
            "verdict": summary["verdict"],
            "status": summary["status"],
            "bevel_policy": bevel_val,
            "obj_files": source_obj_meta,
        },
        "output": {
            "obj": obj_fn,
            "mtl": mtl_fn,
            "units": "m",
            "axes": "z-up",
            "normalize_line": G.NORMALIZE_LINE,
            "material": next(iter(colors)) if len(colors) == 1 else None,
            "obj_sha256": obj_sha,
            "obj_bytes": obj_bytes,
            "mtl_sha256": mtl_sha,
            "mtl_bytes": mtl_bytes,
        },
        "geometry": {
            **geom_facts,
            "parse_stats": agg_stats,
        },
        "synthetic_ground_truth": True,
        "geometry_proof": (
            "converted from verified Atta tessellated OBJ; visual/mesh derivatives "
            "are not exact CAD or real-camera RGB-to-3D reconstruction evidence"
        ),
    }

    if has_materials:
        receipt["source"]["mtl_files"] = source_mtl_meta
        receipt["output"].update(
            material_count=len(colors),
            materials=sorted(colors),
            faces_by_material=dict(sorted(counts.items())),
        )

    receipt_text = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(receipt_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(receipt_text)

    manifest_out_str: Optional[str] = None
    if man_out_path is not None:
        man_out_path.parent.mkdir(parents=True, exist_ok=True)
        M.write(str(out_root), [obj_fn, mtl_fn, receipt_fn], str(man_out_path), SCHEMA_SUPPLY)
        manifest_out_str = str(man_out_path)

    return {
        "receipt": receipt,
        "out_dir": str(out_root),
        "obj_path": str(obj_path),
        "mtl_path": str(mtl_path),
        "receipt_path": str(receipt_path),
        "manifest_out": manifest_out_str,
    }
