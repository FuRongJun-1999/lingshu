# -*- coding: utf-8 -*-
"""Strict tests for the read-only Atta-to-wm_bridge geometry supply adapter."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_ROOT = REPO_ROOT / "bridges" / "blender"
if str(BRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(BRIDGE_ROOT))

from wm_bridge import geom as G  # noqa: E402
from wm_bridge import manifest as M  # noqa: E402
from wm_bridge.atta_receipt import AttaEvidenceError  # noqa: E402
from wm_bridge.atta_supply import (  # noqa: E402
    SCHEMA_SUPPLY,
    AttaSupplyError,
    compute_mesh_facts,
    parse_atta_obj,
    supply_from_atta,
)


def _box_obj(sx: float, sy: float, sz: float, *, name: str = "box",
             offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
             quad_faces: bool = False) -> str:
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    ox, oy, oz = offset
    verts = [
        (ox - hx, oy - hy, oz - hz),
        (ox + hx, oy - hy, oz - hz),
        (ox + hx, oy + hy, oz - hz),
        (ox - hx, oy + hy, oz - hz),
        (ox - hx, oy - hy, oz + hz),
        (ox + hx, oy - hy, oz + hz),
        (ox + hx, oy + hy, oz + hz),
        (ox - hx, oy + hy, oz + hz),
    ]
    lines = ["o %s" % name]
    lines.extend("v %.6f %.6f %.6f" % v for v in verts)
    if quad_faces:
        quads = [
            (1, 4, 3, 2),
            (5, 6, 7, 8),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 4, 8, 7),
            (4, 1, 5, 8),
        ]
        lines.extend("f %d %d %d %d" % q for q in quads)
    else:
        tris = [
            (1, 4, 3), (1, 3, 2),
            (5, 6, 7), (5, 7, 8),
            (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6),
            (3, 4, 8), (3, 8, 7),
            (4, 1, 5), (4, 5, 8),
        ]
        lines.extend("f %d %d %d" % t for t in tris)
    return "\n".join(lines) + "\n"


def _write_delivery(
    root: Path,
    obj_files: list[tuple[str, bytes, dict]],
    *,
    units: object = "mm",
    material: str | None = "steel",
    verdict: str = "pass",
    errors: list | None = None,
    extra_files: list[dict] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for filename, payload, extra in obj_files:
        fpath = root / filename
        fpath.write_bytes(payload)
        row = {
            "format": fpath.suffix.lstrip("."),
            "path": filename,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        row.update(extra)
        files.append(row)
    if extra_files:
        files.extend(extra_files)
    doc = {
        "schema": "atta.deliver/v3",
        "method": "atta.deliver/v3",
        "model_id": "mdl_supply_001",
        "spec_hash": "a" * 64,
        "mesh_hash": "b" * 64,
        "units": units,
        "verify": {
            "verdict": verdict,
            "level": "standard",
            "receipt": "verify.json",
        },
        "files": files,
        "errors": [] if errors is None else errors,
    }
    if material is not None:
        doc["material"] = material
    mpath = root / "model_manifest.json"
    mpath.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return mpath


def test_single_part_mm_obj_supply_roundtrip_and_strict_manifest(tmp_path):
    scene_dir = tmp_path / "atta_in"
    out_dir = tmp_path / "supply_out"
    manifest_out = tmp_path / "supply_manifest.json"

    obj_bytes = _box_obj(80.0, 50.0, 6.0, name="bracket", offset=(0.0, 0.0, 3.0)).encode("utf-8")
    _write_delivery(scene_dir, [("bracket.obj", obj_bytes, {})], units="mm", material="aluminum")

    res = supply_from_atta(scene_dir, out_dir, manifest_out=manifest_out)
    receipt = res["receipt"]
    assert receipt["schema"] == SCHEMA_SUPPLY
    assert receipt["synthetic_ground_truth"] is True
    assert "not exact CAD" in receipt["geometry_proof"]
    assert receipt["output"]["units"] == "m"
    assert receipt["output"]["axes"] == "z-up"
    assert receipt["output"]["normalize_line"] == G.NORMALIZE_LINE
    assert receipt["output"]["material"] == "M_aluminum"

    geom = receipt["geometry"]
    assert geom["part_count"] == 1
    assert geom["size_m"] == [0.08, 0.05, 0.006]
    assert geom["watertight"] is True
    assert geom["outward_oriented"] is True
    assert abs(geom["signed_volume_m3"] - (0.08 * 0.05 * 0.006)) < 1e-12

    parsed = G.parse_obj(Path(res["obj_path"]).read_text(encoding="utf-8"))
    assert len(parsed["meshes"]) == 1
    assert parsed["meshes"][0]["name"] == "bracket"

    man = M.load(str(manifest_out))
    ok, problems = M.verify(man, str(out_dir), strict=True)
    assert ok is True and problems == []

    # Receipt must be portable: zero host absolute paths.
    receipt_text = Path(res["receipt_path"]).read_text(encoding="utf-8")
    assert str(tmp_path) not in receipt_text
    assert str(scene_dir) not in receipt_text


def test_multipart_combined_obj_with_global_indices(tmp_path):
    scene_dir = tmp_path / "asm_in"
    out_dir = tmp_path / "asm_out"

    # Simulate Atta assembly OBJ: multiple `o` groups sharing global 1-based vertex stream.
    part_a = _box_obj(40.0, 40.0, 10.0, name="base", offset=(0.0, 0.0, 5.0)).splitlines()
    # Second box offset in vertex indices by +8 (8 vertices in base)
    part_b_raw = _box_obj(10.0, 10.0, 20.0, name="pin", offset=(0.0, 0.0, 20.0)).splitlines()
    part_b = []
    for ln in part_b_raw:
        if ln.startswith("f "):
            idxs = [str(int(tok) + 8) for tok in ln.split()[1:]]
            part_b.append("f " + " ".join(idxs))
        else:
            part_b.append(ln)
    combined = ("\n".join(part_a + part_b) + "\n").encode("utf-8")
    _write_delivery(scene_dir, [("asm.obj", combined, {})], units="mm", material="steel")

    res = supply_from_atta(scene_dir, out_dir)
    geom = res["receipt"]["geometry"]
    assert geom["part_count"] == 2
    assert {p["name"] for p in geom["parts"]} == {"base", "pin"}
    assert geom["size_m"] == [0.04, 0.04, 0.03]
    assert geom["watertight"] is True
    assert geom["outward_oriented"] is True

    parsed = G.parse_obj(Path(res["obj_path"]).read_text(encoding="utf-8"))
    assert [m["name"] for m in parsed["meshes"]] == ["base", "pin"]


def test_legacy_per_part_obj_rows_merge_cleanly(tmp_path):
    scene_dir = tmp_path / "legacy_in"
    out_dir = tmp_path / "legacy_out"
    b1 = _box_obj(20.0, 20.0, 20.0, name="body", offset=(0.0, 0.0, 10.0)).encode("utf-8")
    b2 = _box_obj(10.0, 10.0, 5.0, name="cap", offset=(0.0, 0.0, 22.5)).encode("utf-8")
    _write_delivery(
        scene_dir,
        [
            ("model_envelope.obj", b1, {"part": "envelope"}),
            ("model_fins.obj", b2, {"part": "fins"}),
        ],
        units="mm",
        material="brass",
    )

    res = supply_from_atta(scene_dir, out_dir)
    assert res["receipt"]["geometry"]["part_count"] == 2
    assert {p["name"] for p in res["receipt"]["geometry"]["parts"]} == {
        "envelope_body", "fins_cap",
    }
    assert len(res["receipt"]["source"]["obj_files"]) == 2


def test_face_order_shuffling_yields_byte_identical_mesh_obj(tmp_path):
    lines = _box_obj(30.0, 20.0, 10.0, name="part").splitlines()
    hdr = [ln for ln in lines if not ln.startswith("f ")]
    faces = [ln for ln in lines if ln.startswith("f ")]
    rotated_faces = []
    for ln in reversed(faces):
        toks = ln.split()[1:]
        rotated_faces.append("f %s %s %s" % (toks[1], toks[2], toks[0]))

    s1 = tmp_path / "s1"
    s2 = tmp_path / "s2"
    o1 = tmp_path / "o1"
    o2 = tmp_path / "o2"
    _write_delivery(s1, [("m.obj", ("\n".join(hdr + faces) + "\n").encode("utf-8"), {})])
    _write_delivery(s2, [("m.obj", ("\n".join(hdr + rotated_faces) + "\n").encode("utf-8"), {})])

    r1 = supply_from_atta(s1, o1)
    r2 = supply_from_atta(s2, o2)
    assert r1["receipt"]["output"]["obj_sha256"] == r2["receipt"]["output"]["obj_sha256"]
    assert Path(r1["obj_path"]).read_bytes() == Path(r2["obj_path"]).read_bytes()


def test_end_to_end_load_and_render_with_lingshu_mesh3d(tmp_path):
    from lingshu.world import mesh3d
    from lingshu.world.world3d import Camera3D

    scene_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    obj_bytes = _box_obj(80.0, 50.0, 6.0, name="bracket", offset=(0.0, 0.0, 3.0)).encode("utf-8")
    _write_delivery(scene_dir, [("bracket.obj", obj_bytes, {})], units="mm", material="copper")

    res = supply_from_atta(scene_dir, out_dir)
    cat = "__test_atta_bracket__"
    saved = dict(mesh3d.MESH_LIBRARY)
    try:
        reg = mesh3d.register_mesh(cat, res["obj_path"], res["mtl_path"], axis_swap=True)
        assert reg["dropped"] == 0
        assert reg["tris"] == 12
        geom = mesh3d.MESH_LIBRARY[cat]
        lo, hi = geom.bounds()
        # Z-up (0.08, 0.05, 0.006) -> Y-up (0.08, 0.006, 0.05) after axis_swap=True
        assert abs((hi[0] - lo[0]) - 0.08) < 1e-6
        assert abs((hi[1] - lo[1]) - 0.006) < 1e-6
        assert abs((hi[2] - lo[2]) - 0.05) < 1e-6

        zb = mesh3d.ZBuffer(64, 64)
        cam = Camera3D(fov_deg=60.0, cx=0.0, cy=0.0, cz=-0.25)
        stats: dict = {}
        mesh3d.render_mesh_bitmap(geom, (0.0, 0.0, 0.0), cam, 64, 64, zb.depth, zb.color, stats=stats)
        assert stats.get("pixels_shaded", 0) > 0
    finally:
        mesh3d.MESH_LIBRARY.clear()
        mesh3d.MESH_LIBRARY.update(saved)


def test_tampered_obj_rejected_before_creating_out_dir(tmp_path):
    scene_dir = tmp_path / "tampered"
    out_dir = tmp_path / "should_not_exist"
    obj_bytes = _box_obj(10.0, 10.0, 10.0).encode("utf-8")
    _write_delivery(scene_dir, [("m.obj", obj_bytes, {})])
    (scene_dir / "m.obj").write_bytes(b"corrupted")

    with pytest.raises(AttaEvidenceError):
        supply_from_atta(scene_dir, out_dir)
    assert not out_dir.exists()


def test_partial_and_degraded_require_explicit_opt_in(tmp_path):
    scene_dir = tmp_path / "partial"
    obj_bytes = _box_obj(10.0, 10.0, 10.0).encode("utf-8")
    _write_delivery(
        scene_dir,
        [("m.obj", obj_bytes, {})],
        verdict="degraded",
        errors=[{"format": "step", "code": "brep_unsupported"}],
    )

    with pytest.raises(AttaEvidenceError):
        supply_from_atta(scene_dir, tmp_path / "out1")
    with pytest.raises(AttaEvidenceError):
        supply_from_atta(scene_dir, tmp_path / "out2", allow_degraded=True)

    res = supply_from_atta(
        scene_dir, tmp_path / "out3", allow_degraded=True, allow_partial=True,
    )
    assert res["receipt"]["source"]["verdict"] == "degraded"
    assert res["receipt"]["source"]["status"] == "partial"


def test_missing_obj_and_bad_units_and_overlap_rejected(tmp_path):
    scene_no_obj = tmp_path / "no_obj"
    scene_no_obj.mkdir()
    stl_path = scene_no_obj / "m.stl"
    stl_path.write_bytes(b"solid")
    _write_delivery(
        scene_no_obj,
        [],
        extra_files=[{
            "format": "stl",
            "path": "m.stl",
            "bytes": 5,
            "sha256": hashlib.sha256(b"solid").hexdigest(),
        }],
    )
    with pytest.raises(AttaSupplyError, match="obj"):
        supply_from_atta(scene_no_obj, tmp_path / "out_no_obj")

    scene_bad_unit = tmp_path / "bad_unit"
    _write_delivery(scene_bad_unit, [("m.obj", _box_obj(10, 10, 10).encode("utf-8"), {})], units="cm")
    with pytest.raises(AttaSupplyError, match="单位"):
        supply_from_atta(scene_bad_unit, tmp_path / "out_bad_unit")

    scene_ok = tmp_path / "ok"
    _write_delivery(scene_ok, [("m.obj", _box_obj(10, 10, 10).encode("utf-8"), {})], units="mm")
    for bad_out in (scene_ok, scene_ok / "nested"):
        with pytest.raises(AttaSupplyError, match="out_dir"):
            supply_from_atta(scene_ok, bad_out)
    for bad_override in ("cm", "", True, 123):
        with pytest.raises(AttaSupplyError, match="units_override"):
            supply_from_atta(scene_ok, tmp_path / "out_ovr", units_override=bad_override)


@pytest.mark.parametrize("bad_obj", [
    "v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n",
    "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n",
    "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n",
    "# comment only\n",
    "v 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
])
def test_parse_atta_obj_rejects_malformed_geometry(bad_obj):
    with pytest.raises(AttaSupplyError):
        parse_atta_obj(bad_obj)


def test_parse_atta_obj_quad_fan_triangulation_and_negative_indices():
    obj_txt = _box_obj(10.0, 10.0, 10.0, name="qbox", quad_faces=True)
    meshes, stats = parse_atta_obj(obj_txt, scale=1e-3)
    assert stats["quad_in"] == 6
    assert stats["tris_out"] == 12
    facts = compute_mesh_facts(meshes)
    assert facts["watertight"] is True
    assert facts["size_m"] == [0.01, 0.01, 0.01]

    # Negative relative indices + no `o`/`g` header uses default_name
    neg_obj = "v 0 0 0\nv 1000 0 0\nv 0 1000 0\nf -3 -2 -1\n"
    meshes2, _ = parse_atta_obj(neg_obj, default_name="tri", scale=1e-3)
    assert meshes2[0]["name"] == "tri"
    assert meshes2[0]["verts"] == [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]


def test_invalid_utf8_obj_rejected(tmp_path):
    scene_dir = tmp_path / "bad_utf8"
    _write_delivery(scene_dir, [("m.obj", b"\xff\xfe\x80", {})], units="mm")
    with pytest.raises(AttaSupplyError, match="UTF-8"):
        supply_from_atta(scene_dir, tmp_path / "out_utf8")


def test_cli_import_atta_exit_codes_and_manifest(tmp_path, capsys):
    from wm_bridge import cli

    scene_dir = tmp_path / "cli_in"
    out_dir = tmp_path / "cli_out"
    man_out = tmp_path / "cli_manifest.json"
    _write_delivery(scene_dir, [("m.obj", _box_obj(20, 10, 5).encode("utf-8"), {})], units="mm")

    rc = cli.main([
        "import-atta", str(scene_dir),
        "--out", str(out_dir),
        "--manifest-out", str(man_out),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["report"]["receipt"]["geometry"]["size_m"] == [0.02, 0.01, 0.005]
    ok, problems = M.verify(M.load(str(man_out)), str(out_dir), strict=True)
    assert ok is True and problems == []

    # Invalid/non-existent scene dir -> exit code 2 + structured JSON
    assert cli.main(["import-atta", str(tmp_path / "missing"), "--out", str(tmp_path / "o2")]) == 2
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False


def test_no_atta_or_blender_runtime_dependency():
    import ast

    text = (BRIDGE_ROOT / "wm_bridge" / "atta_supply.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    forbidden = {"atta", "bpy", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_isolated_subprocess_import(tmp_path):
    scene_dir = tmp_path / "iso_in"
    out_dir = tmp_path / "iso_out"
    _write_delivery(scene_dir, [("m.obj", _box_obj(10, 10, 10).encode("utf-8"), {})], units="mm")
    cmd = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from wm_bridge.atta_supply import supply_from_atta; "
        "r = supply_from_atta(sys.argv[2], sys.argv[3]); "
        "assert r['receipt']['geometry']['watertight'] is True"
    )
    subprocess.run([sys.executable, "-I", "-c", cmd, str(BRIDGE_ROOT), str(scene_dir), str(out_dir)], check=True)
