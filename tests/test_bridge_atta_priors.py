# -*- coding: utf-8 -*-
"""Tests for bridges.atta pure-stdlib P4/P5 prior adapter and DSH MCP config."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIORS_PATH = REPO_ROOT / "bridges" / "atta" / "priors.py"
INIT_PATH = REPO_ROOT / "bridges" / "atta" / "__init__.py"

# Load this checkout's out-of-wheel adapter even after lingshu filters cwd.
_spec = importlib.util.spec_from_file_location("_test_atta_priors", PRIORS_PATH)
assert _spec is not None and _spec.loader is not None
_priors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_priors)

MM_TO_M = _priors.MM_TO_M
SCHEMA_ATTA_FACTS = _priors.SCHEMA_ATTA_FACTS
SCHEMA_ENTITY = _priors.SCHEMA_ENTITY
SCHEMA_PRIOR_BUNDLE = _priors.SCHEMA_PRIOR_BUNDLE
SCHEMA_WORLDSTATE = _priors.SCHEMA_WORLDSTATE
AttaPriorError = _priors.AttaPriorError
build_prior_worldstate = _priors.build_prior_worldstate
dsh_mcp_patch_config = _priors.dsh_mcp_patch_config
facts_to_entity_prior = _priors.facts_to_entity_prior
format_dsh_mcp_yaml = _priors.format_dsh_mcp_yaml
load_strict_json = _priors.load_strict_json
main = _priors.main


def _sample_facts(*, name: str = "bracket-01", units: str = "mm") -> dict:
    return {
        "model_id": "mdl_46341ef951",
        "name": name,
        "quality": "draft",
        "bbox_mm": {
            "min": [0.0, 0.0, 0.0],
            "max": [80.0, 50.0, 6.0],
            "size": [80.0, 50.0, 6.0],
            "center": [40.0, 25.0, 3.0],
            "diag_mm": 94.5304,
        },
        "volume_mm3": 23397.7827,
        "area_mm2": 9660.7326,
        "closed": True,
        "genus": 2,
        "components": 1,
        "n_vertices": 264,
        "n_tris": 532,
        "euler": -2,
        "boundary_edges": 0,
        "non_manifold_edges": 0,
        "material": "steel",
        "units": units,
        "exact": False,
        "method": SCHEMA_ATTA_FACTS,
        "one_line": "bracket-01: 80.0x50.0x6.0 mm; V=23.40 ml; closed=yes; genus=2",
    }


def _sample_inspect(*, name: str = "bracket-01", units: str = "mm") -> dict:
    facts = _sample_facts(name=name, units=units)
    return {
        "status": "ok",
        "model_id": facts["model_id"],
        "name": name,
        "model": {
            "model_id": facts["model_id"],
            "name": name,
            "kind": "graph",
            "spec_hash": "a" * 64,
            "mesh_hash": "b" * 64,
            "material": "steel",
            "quality": "draft",
        },
        "facts": facts,
        "verify": {"verdict": "pass", "pass": True},
        "verdict": "pass",
    }


def test_pure_stdlib_zero_forbidden_imports():
    forbidden = {"atta", "bpy", "numpy", "scipy", "trimesh"}
    for path in (INIT_PATH, PRIORS_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, (path, alias.name)
                    assert not alias.name.startswith("lingshu.world"), (path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, (path, node.module)
                assert not node.module.startswith("lingshu.world"), (path, node.module)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                target = node.args[0].value
                assert target.split(".")[0] not in forbidden, (path, target)
                assert not target.startswith("lingshu.world"), (path, target)


def test_load_strict_json_with_and_without_lingshu_local_file(tmp_path, monkeypatch):
    good_file = tmp_path / "good.json"
    good_file.write_text('{"a": 1, "b": {"c": 2.5}}', encoding="utf-8")

    # 1) Normal path (reusing lingshu._local_file when importable)
    assert load_strict_json(good_file) == {"a": 1, "b": {"c": 2.5}}

    # 2) Simulated -I standalone environment where lingshu is not on sys.path
    real_import_module = importlib.import_module

    def _no_lingshu(name, package=None):
        if name == "lingshu._local_file":
            raise ModuleNotFoundError("No module named 'lingshu'", name="lingshu")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _no_lingshu)
    assert load_strict_json(good_file) == {"a": 1, "b": {"c": 2.5}}

    # Rejects directory even in fallback mode
    with pytest.raises(AttaPriorError):
        load_strict_json(tmp_path)


@pytest.mark.parametrize(
    "raw_text",
    [
        '{"a": 1, "a": 2}',
        '{"nested": {"k": 1, "k": 2}}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        '{"x": -1e999}',
        "[1, 2, 3]",
        '"just a string"',
    ],
)
def test_load_strict_json_rejects_malformed_inputs(tmp_path, raw_text):
    bad = tmp_path / "bad.json"
    bad.write_text(raw_text, encoding="utf-8")
    with pytest.raises(AttaPriorError):
        load_strict_json(bad)


def test_load_strict_json_rejects_bad_utf8_and_missing(tmp_path):
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe{}")
    with pytest.raises(AttaPriorError):
        load_strict_json(bad_utf8)

    with pytest.raises(AttaPriorError):
        load_strict_json(tmp_path / "missing.json")


def test_facts_to_entity_prior_from_inspect_and_coord_conversion():
    doc = _sample_inspect()
    ent = facts_to_entity_prior(
        doc,
        category="mechanical",
        mesh_ref="mesh://bracket-01",
        tick=7,
        ts=12.5,
        confidence=0.72,
    )

    assert ent["schema"] == SCHEMA_ENTITY
    assert re.fullmatch(r"e_[0-9a-f]{12}", ent["eid"])
    assert ent["category"] == "mechanical"

    # Z-up (40, 25, 3) mm -> Y-up det=+1 (0.04, 0.003, -0.025) m
    assert ent["geometry"]["center"] == pytest.approx([0.04, 0.003, -0.025], abs=1e-12)
    assert ent["geometry"]["size"] == pytest.approx([0.08, 0.006, 0.05], abs=1e-12)
    assert ent["geometry"]["rot"] == [0.0, 0.0, 0.0]
    assert ent["geometry"]["shape"] == "mesh"
    assert ent["geometry"]["mesh_ref"] == "mesh://bracket-01"

    assert ent["appearance"]["material"] == "steel"
    assert ent["appearance"]["color"] == [168, 174, 182]

    # Strict prior discipline: NEVER observed!
    ev = ent["evidence"]
    assert ev["kind"] == "prior"
    assert ev["confidence"] == pytest.approx(0.72)
    assert ev["credibility"] == {"visual": 0.0, "geometry": 0.72}
    assert ev["verification"] == "weak"
    assert ev["provenance"][0]["tool"] == "atta_metrology"
    assert ev["provenance"][0]["tick"] == 7
    assert ev["provenance"][0]["ts"] == 12.5
    assert ev["provenance"][0]["model_id"] == "mdl_46341ef951"
    assert ev["provenance"][0]["spec_hash"] == "a" * 64
    assert ev["provenance"][0]["mesh_hash"] == "b" * 64

    assert ent["time"] == {"first_seen": 7, "last_seen": 7, "observed_tick": None}

    attrs = ent["attrs"]
    assert attrs["synthetic"] is True
    assert attrs["source_schema"] == SCHEMA_ATTA_FACTS
    assert attrs["verdict"] == "pass"
    met = attrs["metrology"]
    assert met["volume_m3"] == pytest.approx(23397.7827 * (MM_TO_M ** 3))
    assert met["area_m2"] == pytest.approx(9660.7326 * (MM_TO_M ** 2))
    assert met["closed"] is True
    assert met["genus"] == 2
    assert met["components"] == 1
    assert met["n_vertices"] == 264
    assert met["n_tris"] == 532
    assert met["euler"] == -2
    assert met["boundary_edges"] == 0
    assert met["non_manifold_edges"] == 0
    assert met["exact"] is False


def test_facts_to_entity_prior_standalone_meter_units_and_mass_props():
    facts = _sample_facts(name="meter-part", units="m")
    facts["bbox_mm"]["center"] = [1.0, 2.0, 3.0]
    facts["bbox_mm"]["size"] = [0.5, 0.4, 0.3]
    facts["volume_mm3"] = 0.06
    facts["area_mm2"] = 0.94
    facts["mass_properties"] = {
        "volume_mm3": 60000000.0,
        "centroid_mm": [1000.0, 2000.0, 3000.0],
        "density_kg_m3": 7850.0,
        "mass_kg": 471.0,
        "exact": False,
    }

    ent = facts_to_entity_prior(facts, center_override_m=[10.0, 1.5, -2.0])
    assert ent["geometry"]["center"] == [10.0, 1.5, -2.0]
    assert ent["geometry"]["size"] == pytest.approx([0.5, 0.3, 0.4])
    assert ent["attrs"]["metrology"]["volume_m3"] == pytest.approx(0.06)
    assert ent["attrs"]["metrology"]["area_m2"] == pytest.approx(0.94)
    assert ent["attrs"]["mass_properties"]["mass_kg"] == 471.0

    # Deterministic eid across repeated calls
    ent2 = facts_to_entity_prior(copy.deepcopy(facts), center_override_m=[10.0, 1.5, -2.0])
    assert ent["eid"] == ent2["eid"]


@pytest.mark.parametrize("intent", ["manufacture", "asset", "scene", "concept"])
def test_intent_and_open_shell_genus_are_preserved_as_priors(intent):
    from lingshu.world.recon import contracts

    doc = _sample_inspect()
    doc["verify"]["intent"] = intent
    if intent != "manufacture":
        doc["facts"].update(closed=False, genus=None, volume_mm3=0, boundary_edges=4)
    ent = facts_to_entity_prior(doc)
    assert ent["attrs"]["intent"] == ent["evidence"]["provenance"][0]["intent"] == intent
    assert ent["attrs"]["metrology"]["genus"] == doc["facts"]["genus"]
    assert ent["evidence"]["kind"] == "prior" and ent["attrs"]["synthetic"] is True
    assert ent["evidence"]["prior_source"] == SCHEMA_ATTA_FACTS
    assert contracts.validate_entity(ent)["attrs"]["intent"] == intent
    standalone = dict(doc["facts"], intent=intent)
    assert facts_to_entity_prior(standalone)["attrs"]["intent"] == intent
    ws = build_prior_worldstate([ent])
    assert contracts.validate_worldstate(ws)["stats"]["n_observed"] == 0


@pytest.mark.parametrize("closed,genus", [
    (True, None), (True, True), (True, -1), (False, False), (False, 1.0), (False, "0"), (0, None),
])
def test_genus_rejects_invalid_or_missing_values(closed, genus):
    facts = dict(_sample_facts(), closed=closed, genus=genus)
    with pytest.raises(AttaPriorError, match="genus|closed"):
        facts_to_entity_prior(facts)
    facts["closed"] = False
    del facts["genus"]
    with pytest.raises(AttaPriorError, match="genus"):
        facts_to_entity_prior(facts)


@pytest.mark.parametrize("invalid", ["art", "ASSET", " concept ", "", True, None, [], {}])
def test_reject_unknown_or_shadowed_intent(invalid):
    doc = _sample_inspect()
    doc["verify"]["intent"] = invalid
    with pytest.raises(AttaPriorError, match="intent"):
        facts_to_entity_prior(doc)
    doc["verify"]["intent"] = "asset"
    doc["facts"]["intent"] = invalid
    with pytest.raises(AttaPriorError, match="intent"):
        facts_to_entity_prior(doc)
    doc["facts"]["intent"] = "scene"
    with pytest.raises(AttaPriorError, match="intent"):
        facts_to_entity_prior(doc)


def test_material_map_summarizes_tags_presets_and_pbr_deterministically():
    doc = _sample_inspect()
    palette = {
        "seat": {"base_color": [0.9, 0.1, 0.3], "roughness": 0.8},
        "frame": "wood", "cap": {"color": "#abc", "metallic": 0.9},
        "base": [15, 40, 210], "*": "#ff0000", "trim": {"preset": "gold"},
    }
    doc["model"]["material_map"] = palette
    ent = facts_to_entity_prior(doc)
    summary = ent["attrs"]["material_map"]
    assert summary["count"] == len(palette) and summary["tags"] == sorted(palette)
    assert summary["assignments"]["frame"] == "wood"
    assert summary["assignments"]["trim"] == "gold"
    assert summary["assignments"]["cap"] == "#abc"
    assert summary == ent["evidence"]["provenance"][0]["material_map"]
    assert summary == build_prior_worldstate([ent])["entities"][0]["attrs"]["material_map"]
    facts = dict(doc["facts"], material_map=dict(reversed(list(palette.items()))))
    assert summary == facts_to_entity_prior(facts)["attrs"]["material_map"]
    palette["seat"]["roughness"] = 0.4
    assert summary["sha256"] != facts_to_entity_prior(doc)["attrs"]["material_map"]["sha256"]
    palette["base"][0] = 255
    assert summary["assignments"]["base"] == [15, 40, 210]


@pytest.mark.parametrize("bad", [
    None, {}, [], "gold", {"": "wood"}, {1: "steel"}, {"a": ""}, {"a": {}}, {"a": True},
    {"a": []}, {"a": [1, 2]}, {"a": [1, 2, True]}, {"a": [0.1, 0.5, 2.0]},
    {"a": [255, 256, 100]}, {"a": "#xyz"}, {"a": {"preset": ""}}, {"a": {"unknown": 1}},
    {"a": {"color": "#12"}}, {"a": {"metallic": float("inf")}}, {"a": {"roughness": -1}},
])
def test_bad_material_maps_fail_closed(bad):
    with pytest.raises(AttaPriorError, match="material_map"):
        facts_to_entity_prior(dict(_sample_facts(), material_map=bad))


def test_layout_projects_into_valid_p5_relations_with_registered_endpoints():
    from lingshu.world.recon import contracts

    docs = [_sample_inspect(name=name) for name in ("lamp", "desk", "pot")]
    for i, doc in enumerate(docs):
        doc["model"]["model_id"] = "model_%d" % i
    docs[0]["layout"] = [
        {"op": "place_on", "item": "lamp", "surface": "desk", "offset_mm": [5, 0, 0]},
        {"op": "next_to", "item": "pot", "ref": "lamp", "side": "+x", "gap_mm": 10},
        {"op": "facing", "item": "pot", "target": "model_0"},
    ]
    entities = [facts_to_entity_prior(doc) for doc in docs]
    lamp, desk, pot = [e["eid"] for e in entities]
    rules = entities[0]["attrs"]["layout"]
    assert rules == entities[0]["evidence"]["provenance"][0]["layout"]
    assert rules[0]["offset_m"] == [0.005, 0.0, 0.0]
    assert rules[1]["gap_m"] == 0.01
    ws = build_prior_worldstate(entities, t=3.5)
    assert ws == build_prior_worldstate(reversed(entities), t=3.5)
    assert contracts.worldstate_hash(ws) == ws["hash"]
    assert contracts.validate_worldstate(ws)["relations"] == ws["relations"]
    assert ws["stats"] == {"n_relations": 3, "n_observed": 0, "n_prior": 3, "n_entities": 3}
    assert [(r["src"], r["dst"], r["kind"], r["op"]) for r in ws["relations"]] == [
        (lamp, desk, "on", "place_on"),
        (pot, lamp, "adjacent", "next_to"),
        (pot, lamp, "adjacent", "facing"),
    ]
    assert ws["relations"][2]["weight"] == 0
    for relation in ws["relations"]:
        source = relation["provenance"][0]
        assert source["kind"] == "prior" and source["synthetic"] is True
        assert source["op"] == relation["op"] and relation["ts"] == 3.5
    assert all(e["evidence"]["kind"] == "prior" and e["attrs"]["synthetic"] is True
               for e in ws["entities"])


def test_layout_report_retains_part_scope_and_rotates_point_target_once():
    facts = _sample_facts(name="assembly")
    facts["layout"] = {"placements": [
        {"op": "ground", "item": "desk", "z_m": 0},
        {"op": "place_on", "item": "lamp", "surface": "desk", "ray_hit": True, "support": "surface"},
        {"op": "next_to", "item": "pot", "ref": "lamp", "side": "+x", "gap_m": 0.01},
        {"op": "facing", "item": "pot", "target_point_mm": [100, 200, 300]},
    ]}
    ent = facts_to_entity_prior(facts)
    ws = build_prior_worldstate([ent])
    assert len(ent["evidence"]["provenance"][0]["layout"]) == 4
    assert ws["stats"]["n_relations"] == 3
    assert all(r["src"] == r["dst"] == ent["eid"] for r in ws["relations"])
    assert ws["relations"][0]["src_part"] == "lamp"
    assert ws["relations"][0]["dst_part"] == "desk"
    assert ws["relations"][2]["target_point_m"] == pytest.approx([0.1, 0.3, -0.2])
    assert ws["relations"][2]["provenance"][0]["target_point_m"] == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.parametrize("layout", [
    None, {}, "place_on", {"placements": "bad"}, [None], [{"op": "unknown", "item": "a"}],
    [{"op": "place_on", "surface": "b"}], [{"op": "next_to", "item": "a"}],
    [{"op": "facing", "item": "a", "target": "a"}],
    [{"op": "next_to", "item": "a", "ref": "b", "side": "front"}],
    [{"op": "facing", "item": "a", "target_point_m": [1, float("nan"), 0]}],
    [{"op": "next_to", "item": "a", "ref": "b", "gap_mm": True}],
])
def test_malformed_layout_is_rejected(layout):
    with pytest.raises(AttaPriorError, match="layout"):
        facts_to_entity_prior(dict(_sample_inspect(), layout=layout))


@pytest.mark.parametrize("key,value", [("synthetic", False), ("synthetic", 1), ("observed_tick", 0)])
def test_worldstate_cannot_claim_measured_evidence(key, value):
    ent = facts_to_entity_prior(_sample_facts())
    ent["attrs" if key == "synthetic" else "time"][key] = value
    with pytest.raises(AttaPriorError, match=key):
        build_prior_worldstate([ent])


def test_facts_to_entity_prior_rejects_invalid_inputs():
    base = _sample_inspect()

    # Unknown units
    bad_units = copy.deepcopy(base)
    bad_units["facts"]["units"] = "unknown"
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(bad_units)

    # Non-positive bbox size
    bad_size = copy.deepcopy(base)
    bad_size["facts"]["bbox_mm"]["size"] = [10.0, 0.0, 5.0]
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(bad_size)

    # Non-finite center
    bad_center = copy.deepcopy(base)
    bad_center["facts"]["bbox_mm"]["center"] = [0.0, float("nan"), 0.0]
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(bad_center)

    # Invalid confidence / tick / ts / category / closed / mass_properties
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, confidence=1.5)
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, confidence=True)
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, tick=-1)
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, tick=True)
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, ts=float("inf"))
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, category="   ")
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(base, center_override_m=[1.0, float("nan"), 2.0])

    bad_closed = copy.deepcopy(base)
    bad_closed["facts"]["closed"] = 1
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(bad_closed)

    bad_mass = copy.deepcopy(base)
    bad_mass["facts"]["mass_properties"] = {"mass_kg": float("nan")}
    with pytest.raises(AttaPriorError):
        facts_to_entity_prior(bad_mass)


def test_build_prior_worldstate_determinism_and_guards():
    doc_a = _sample_inspect(name="part-a")
    doc_b = _sample_inspect(name="part-b")
    doc_b["model"]["model_id"] = "mdl_9fa7eb720a"
    doc_b["facts"]["model_id"] = "mdl_9fa7eb720a"
    doc_b["facts"]["bbox_mm"]["center"] = [0.0, 0.0, 13.0]

    ent_a = facts_to_entity_prior(doc_a)
    ent_b = facts_to_entity_prior(doc_b)

    ws_ab = build_prior_worldstate([ent_a, ent_b], tick=3, t=1.5, tick_hz=20.0)
    ws_ba = build_prior_worldstate([ent_b, ent_a], tick=3, t=1.5, tick_hz=20.0)

    assert ws_ab == ws_ba
    assert ws_ab["schema"] == SCHEMA_WORLDSTATE
    assert ws_ab["coord"] == {
        "frame": "y-up-right-handed",
        "unit": "m",
        "origin": [0.0, 0.0, 0.0],
        "quant": 0.01,
    }
    assert ws_ab["stats"] == {
        "n_entities": 2,
        "n_observed": 0,
        "n_prior": 2,
        "n_relations": 0,
    }
    assert ws_ab["hash"].startswith("sha256:") and len(ws_ab["hash"]) == 71
    assert [e["eid"] for e in ws_ab["entities"]] == sorted([ent_a["eid"], ent_b["eid"]])

    # Rejects empty, observed entity, duplicate eid, bad clock
    with pytest.raises(AttaPriorError):
        build_prior_worldstate([])

    observed_ent = copy.deepcopy(ent_a)
    observed_ent["evidence"]["kind"] = "observed"
    with pytest.raises(AttaPriorError):
        build_prior_worldstate([observed_ent])

    with pytest.raises(AttaPriorError):
        build_prior_worldstate([ent_a, copy.deepcopy(ent_a)])

    with pytest.raises(AttaPriorError):
        build_prior_worldstate([ent_a], tick_hz=0.0)


def test_dsh_mcp_patch_config_and_yaml():
    cfg = dsh_mcp_patch_config(
        "/opt/atta-venv/bin/python",
        profile="full",
        server_name="atta",
        atta_home="/var/lib/atta",
    )
    entry = cfg["insert"][0]
    assert entry["id"] == "mcp-atta-geometry"
    assert entry["name"] == "@deepseek-ai/dsh-mcp-client"
    assert entry["config"]["serverName"] == "atta"
    assert entry["config"]["transport"] == "stdio"
    assert entry["config"]["command"] == "/opt/atta-venv/bin/python"
    assert entry["config"]["args"] == ["-I", "-X", "utf8", "-m", "atta.agent.mcp", "--profile", "full"]
    assert entry["config"]["env"] == {"ATTA_HOME": "/var/lib/atta"}

    yaml_text = format_dsh_mcp_yaml("/opt/atta-venv/bin/python", profile="core")
    assert "- insert:" in yaml_text
    assert "serverName: atta" in yaml_text
    assert "'--profile', 'core'" in yaml_text

    with pytest.raises(AttaPriorError):
        dsh_mcp_patch_config("/opt/atta/python", profile="invalid")
    with pytest.raises(AttaPriorError):
        dsh_mcp_patch_config("", profile="core")
    with pytest.raises(AttaPriorError):
        dsh_mcp_patch_config("/opt/atta/python\nrm -rf /", profile="core")
    with pytest.raises(AttaPriorError):
        dsh_mcp_patch_config("/opt/atta/python", server_name="bad name")


def test_cli_inspect_to_prior_and_isolated_python_run(tmp_path, capsys):
    doc1 = _sample_inspect(name="bracket-01")
    doc2 = _sample_inspect(name="flange-01")
    doc2["model"]["model_id"] = "mdl_9fa7eb720a"
    doc2["facts"]["model_id"] = "mdl_9fa7eb720a"

    in1 = tmp_path / "bracket.json"
    in2 = tmp_path / "flange.json"
    in1.write_text(json.dumps(doc1), encoding="utf-8")
    in2.write_text(json.dumps(doc2), encoding="utf-8")

    # 1) Single file -> P4 entity/1
    out1 = tmp_path / "entity.json"
    rc1 = main(["inspect-to-prior", str(in1), "--out", str(out1), "--category", "bracket"])
    assert rc1 == 0
    stdout1 = json.loads(capsys.readouterr().out)
    assert stdout1["ok"] is True
    assert stdout1["schema"] == SCHEMA_ENTITY
    ent_doc = json.loads(out1.read_text(encoding="utf-8"))
    assert ent_doc["schema"] == SCHEMA_ENTITY
    assert ent_doc["evidence"]["kind"] == "prior"

    # 2) Multi file without --worldstate -> prior_bundle/1
    out_bundle = tmp_path / "bundle.json"
    rc_b = main(["inspect-to-prior", str(in1), str(in2), "--out", str(out_bundle)])
    assert rc_b == 0
    capsys.readouterr()
    bundle_doc = json.loads(out_bundle.read_text(encoding="utf-8"))
    assert bundle_doc["schema"] == SCHEMA_PRIOR_BUNDLE
    assert len(bundle_doc["entities"]) == 2

    # 3) Multi file with --worldstate -> P5 worldstate/1
    out_ws = tmp_path / "ws.json"
    rc_ws = main(["inspect-to-prior", str(in1), str(in2), "--worldstate", "--out", str(out_ws)])
    assert rc_ws == 0
    capsys.readouterr()
    ws_doc = json.loads(out_ws.read_text(encoding="utf-8"))
    assert ws_doc["schema"] == SCHEMA_WORLDSTATE
    assert ws_doc["stats"]["n_observed"] == 0
    assert ws_doc["stats"]["n_prior"] == 2

    # 4) Error path returns exit code 2 with ok=False
    rc_err = main(["inspect-to-prior", str(tmp_path / "does_not_exist.json")])
    assert rc_err == 2
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["ok"] is False and "error" in err_out

    # 5) Real `python -I` standalone run from tmp_path (lingshu NOT on sys.path)
    out_iso = tmp_path / "iso_ws.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            str(PRIORS_PATH),
            "inspect-to-prior",
            str(in1),
            str(in2),
            "--worldstate",
            "--out",
            str(out_iso),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    iso_reply = json.loads(proc.stdout)
    assert iso_reply["ok"] is True
    assert iso_reply["schema"] == SCHEMA_WORLDSTATE
    assert json.loads(out_iso.read_text(encoding="utf-8"))["hash"] == ws_doc["hash"]
