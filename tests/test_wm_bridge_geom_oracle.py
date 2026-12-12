# -*- coding: utf-8 -*-
"""Focused tests for fail-closed guards and roundtrips in wm_bridge.geom, contract, and oracle."""
from __future__ import annotations

import json
import math
import os
import sys

import pytest

BRIDGE_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "bridges", "blender",
)
if BRIDGE_ROOT not in sys.path:
    sys.path.insert(0, BRIDGE_ROOT)

from wm_bridge import contract as C  # noqa: E402
from wm_bridge import geom as G  # noqa: E402
from wm_bridge import oracle as O  # noqa: E402
from wm_bridge import world_atta as WA  # noqa: E402


def _sample_links():
    return {
        "arm": {
            "anchor": [0.0, 0.0, 0.0],
            "parts": [
                {
                    "kind": "box",
                    "pos": [0.0, 0.5, 0.0],
                    "size": [0.2, 1.0, 0.2],
                    "color": [120, 130, 140],
                    "rot": [0.0, 0.0, 0.0],
                }
            ],
        }
    }


def _sample_shapes_doc(**overrides):
    doc = G.build_shapes_doc(_sample_links(), source="test/fixture", export_frame=0)
    doc.update(overrides)
    return doc


def _sample_oracle_doc(**scene_overrides):
    scene = O.scene_stub("fixture", tick_hz=30.0, world_size=10.0, units="m", export_frame=0)
    scene.update(scene_overrides)
    tracks = [O.track_record("arm", 0, (1.0, 2.0, 3.0), rot_quat=[1.0, 0.0, 0.0, 0.0])]
    return {"schema": O.SCHEMA_ORACLE, "scene": scene, "tracks": tracks}


# ------------------------------------------------------------------ OBJ / geom roundtrips & guards
def test_obj_format_parse_canonical_tris_roundtrip():
    meshes = [
        {
            "name": "Prism",
            "verts": [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            "tris": [(2, 1, 0), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
            "material": "M_body",
            "materials": [("M_body", (0.2, 0.4, 0.6))],
        }
    ]
    text1, mtl_rows, summary = G.format_obj(meshes, mtl_name="mesh.mtl")
    parsed = G.parse_obj(text1)
    text2, mtl_rows2, _ = G.format_obj(parsed["meshes"], mtl_name="mesh.mtl")
    assert text2 == text1
    assert parsed["mtllib"] == "mesh.mtl"
    assert mtl_rows == ["newmtl M_body", "Kd 0.200000 0.400000 0.600000"]
    assert mtl_rows2 == []
    assert summary["vertices"] == 4 and summary["faces"] == 4
    # Cyclic rotation preserves winding: (2, 1, 0) -> (0, 2, 1), not sorted (0, 1, 2)
    assert G.canonical_tris([(2, 1, 0)]) == [(0, 2, 1)]


@pytest.mark.parametrize("coord", ["nan", "inf", "-inf", "abc"])
def test_parse_obj_rejects_nonfinite_or_nonnumeric_vertex(coord):
    bad_obj = (
        G.NORMALIZE_LINE
        + f"\nv {coord} 0 0\nv 1 0 0\nv 0 1 0\ng P\nusemtl M\nf 1 2 3\n"
    )
    with pytest.raises(G.GeomError):
        G.parse_obj(bad_obj)


def test_parse_obj_rejects_bad_vertex_arity_and_empty_group():
    with pytest.raises(G.GeomError):
        G.parse_obj(G.NORMALIZE_LINE + "\nv 0 0\ng P\n")
    with pytest.raises(G.GeomError, match="没有顶点"):
        G.parse_obj(G.NORMALIZE_LINE + "\ng EmptyGroup\ng NextGroup\n")


def test_mat3_euler_and_quat_roundtrips():
    for degs in ((-40.0, 35.0, 0.0), (0.0, -135.0, 0.0), (25.0, -60.0, 110.0)):
        rad = tuple(math.radians(d) for d in degs)
        m = G.mat3_from_euler_xyz(rad)
        e2 = G.mat3_to_euler_xyz(m)
        m2 = G.mat3_from_euler_xyz(e2)
        assert max(abs(m[i][j] - m2[i][j]) for i in range(3) for j in range(3)) < 1e-12
        q = G.mat3_to_quat(m)
        m3 = G.quat_to_mat3(q)
        assert max(abs(m[i][j] - m3[i][j]) for i in range(3) for j in range(3)) < 1e-12


# ------------------------------------------------------------------ shapes.json export_frame guards
def test_shapes_doc_roundtrip_and_legacy_read(tmp_path):
    doc = G.build_shapes_doc(_sample_links(), source="test/fixture", export_frame=4)
    ok, why = G.validate_shapes_doc(doc)
    assert (ok, why) == (True, "")

    out = tmp_path / "shapes.json"
    summary = G.write_shapes(str(out), _sample_links(), source="test/fixture", export_frame=4)
    assert summary["export_frame"] == 4
    loaded = G.read_shapes(str(out))
    assert loaded["export_frame"] == 4

    legacy_path = tmp_path / "legacy_shapes.json"
    legacy_doc = {k: v for k, v in doc.items() if k != "export_frame"}
    legacy_path.write_text(json.dumps(legacy_doc), encoding="utf-8")
    with pytest.raises(G.GeomError, match="export_frame"):
        G.read_shapes(str(legacy_path))
    migrated = G.read_shapes(str(legacy_path), legacy_frame=2)
    assert migrated["export_frame"] == 2
    assert migrated["_legacy_frame_declared"] is True


@pytest.mark.parametrize("bad_frame", [None, True, False, 1.5, -1, "0"])
def test_shapes_rejects_invalid_export_frame(tmp_path, bad_frame):
    with pytest.raises(G.GeomError):
        G.build_shapes_doc(_sample_links(), export_frame=bad_frame)

    doc = _sample_shapes_doc(export_frame=bad_frame)
    ok, why = G.validate_shapes_doc(doc)
    assert not ok
    assert "export_frame" in why

    bad_path = tmp_path / "bad_shapes.json"
    bad_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(G.GeomError):
        G.read_shapes(str(bad_path))

    if bad_frame is not None:
        legacy_path = tmp_path / "legacy.json"
        legacy_doc = {k: v for k, v in _sample_shapes_doc().items() if k != "export_frame"}
        legacy_path.write_text(json.dumps(legacy_doc), encoding="utf-8")
        with pytest.raises(G.GeomError):
            G.read_shapes(str(legacy_path), legacy_frame=bad_frame)


# ------------------------------------------------------------------ contract guards
@pytest.mark.parametrize("bad_quat", [[0, 0, 0, 0], [0.0, 0.0, 0.0, 0.0], [1e-12, 0.0, 0.0, 0.0]])
def test_contract_rejects_zero_norm_rot_quat(bad_quat):
    rec = {
        "entity": "e",
        "tick": 0,
        "pos": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rot_quat": bad_quat,
    }
    ok, why = C.validate_record(rec)
    assert not ok
    assert "rot_quat" in why


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("name", ""),
        ("name", "   "),
        ("name", 123),
        ("units", ""),
        ("units", "  "),
        ("units", None),
        ("tick_hz", float("nan")),
        ("tick_hz", float("inf")),
        ("tick_hz", 0),
        ("tick_hz", -1),
        ("tick_hz", True),
        ("tick_hz", "30"),
        ("world_size", float("nan")),
        ("world_size", float("-inf")),
        ("world_size", 0.0),
        ("world_size", -5.0),
        ("world_size", False),
        ("export_frame", -1),
        ("export_frame", True),
        ("export_frame", 1.5),
        ("export_frame", "0"),
    ],
)
def test_contract_validate_doc_rejects_invalid_scene_fields(field, bad_val):
    doc = _sample_oracle_doc(**{field: bad_val})
    ok, why = C.validate_doc(doc)
    assert not ok
    assert field in why


def test_contract_validate_doc_allows_optional_or_none_export_frame():
    doc = _sample_oracle_doc()
    doc["scene"].pop("export_frame")
    assert C.validate_doc(doc) == (True, "")
    doc["scene"]["export_frame"] = None
    assert C.validate_doc(doc) == (True, "")


# ------------------------------------------------------------------ oracle guards & roundtrips
def test_oracle_roundtrip_and_legacy_frame(tmp_path):
    scene = O.scene_stub("demo", tick_hz=24.0, world_size=12.0, units="m", export_frame=1)
    tracks = [
        O.track_record("arm", 0, (0.0, 0.0, 0.0), rot_quat=[1.0, 0.0, 0.0, 0.0]),
        O.track_record("arm", 1, (1.0, 0.0, 0.0), rot_quat=[1.0, 0.0, 0.0, 0.0]),
    ]
    doc = O.build_doc(scene, tracks)
    out = tmp_path / "oracle.jsonl"
    summary = O.write_oracle(str(out), doc)
    assert summary["export_frame"] == 1 and summary["tracks"] == 2
    loaded = O.read_oracle(str(out))
    assert loaded["scene"]["export_frame"] == 1
    assert len(loaded["tracks"]) == 2

    # Legacy file without export_frame
    legacy_path = tmp_path / "legacy_oracle.jsonl"
    legacy_scene = dict(scene)
    legacy_scene.pop("export_frame")
    lines = [
        json.dumps({"schema": O.SCHEMA_ORACLE, "scene": legacy_scene}),
        json.dumps(tracks[0]),
    ]
    legacy_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(O.OracleContractError, match="export_frame"):
        O.read_oracle(str(legacy_path))
    migrated = O.read_oracle(str(legacy_path), legacy_frame=0)
    assert migrated["scene"]["export_frame"] == 0
    assert migrated["legacy_frame_declared"] is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": ""}, "name"),
        ({"name": "  "}, "name"),
        ({"units": ""}, "units"),
        ({"units": "  "}, "units"),
        ({"tick_hz": float("nan")}, "tick_hz"),
        ({"tick_hz": float("inf")}, "tick_hz"),
        ({"tick_hz": 0}, "tick_hz"),
        ({"tick_hz": -10}, "tick_hz"),
        ({"tick_hz": True}, "tick_hz"),
        ({"world_size": float("nan")}, "world_size"),
        ({"world_size": 0}, "world_size"),
        ({"world_size": -1}, "world_size"),
        ({"world_size": False}, "world_size"),
        ({"export_frame": -1}, "export_frame"),
        ({"export_frame": True}, "export_frame"),
        ({"export_frame": 1.5}, "export_frame"),
    ],
)
def test_oracle_scene_stub_rejects_invalid_params(kwargs, match):
    params = {"name": "demo", "tick_hz": 24.0, "world_size": 10.0, "units": "m", "export_frame": 0}
    params.update(kwargs)
    with pytest.raises(O.OracleContractError, match=match):
        O.scene_stub(**params)


def test_oracle_track_record_rejects_zero_norm_quat():
    with pytest.raises(O.OracleContractError, match="rot_quat"):
        O.track_record("arm", 0, (0.0, 0.0, 0.0), rot_quat=[0.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("bad_frame", [-1, True, 1.5, None])
def test_oracle_read_oracle_rejects_bad_export_frame_and_legacy_frame(tmp_path, bad_frame):
    head = {
        "schema": O.SCHEMA_ORACLE,
        "scene": {
            "name": "demo",
            "tick_hz": 24.0,
            "world_size": 10.0,
            "units": "m",
            "export_frame": bad_frame,
        },
    }
    p = tmp_path / "bad_oracle.jsonl"
    p.write_text(json.dumps(head) + "\n", encoding="utf-8")
    with pytest.raises(O.OracleContractError):
        O.read_oracle(str(p))

    if bad_frame is not None:
        legacy_head = {
            "schema": O.SCHEMA_ORACLE,
            "scene": {"name": "demo", "tick_hz": 24.0, "world_size": 10.0, "units": "m"},
        }
        lp = tmp_path / "legacy_bad.jsonl"
        lp.write_text(json.dumps(legacy_head) + "\n", encoding="utf-8")
        with pytest.raises(O.OracleContractError):
            O.read_oracle(str(lp), legacy_frame=bad_frame)


# ------------------------------------------------------------------ world_atta compatibility
def test_world_atta_replay_remains_unaffected(tmp_path):
    scene_dir = tmp_path / "s_ok"
    scene_dir.mkdir()
    head = {
        "schema": O.SCHEMA_ORACLE,
        "scene": {
            "name": "s_ok",
            "seed": 1,
            "tick_hz": 1.0,
            "world_size": 2.0,
            "units": "m",
            "export_frame": 0,
            "motion": "static_snapshot",
        },
    }
    row = {"entity": "part_a", "tick": 0, "pos": {"x": 1.0, "y": 2.0, "z": 3.0}, "rot_quat": [1.0, 0.0, 0.0, 0.0]}
    (scene_dir / "oracle.jsonl").write_text(
        json.dumps(head) + "\n" + json.dumps(row) + "\n",
        encoding="utf-8",
    )
    scene = WA.load_scene(scene_dir)
    assert scene["entities"] == ["part_a"]
    assert WA.actual_at_tick(scene)[0]["entity"] == "part_a"
    assert WA.as_observations(scene)[0]["eid"] == "part_a"
