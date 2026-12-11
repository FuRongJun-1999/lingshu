# -*- coding: utf-8 -*-
"""Regression guards for wm_bridge.factory.geo.assembly (pure stdlib, fail-closed)."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "bridges" / "blender"
ASSEMBLY_PATH = BRIDGE / "wm_bridge" / "factory" / "geo" / "assembly.py"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

from wm_bridge.factory.geo import assembly as A  # noqa: E402


# --------------------------------------------------------------------------- positive roundtrips
def test_topo_order_and_mat_roundtrips():
    ordered = A.topo_order([
        {"name": "tip", "parent": "arm", "anchor": (1.0, 0.0, 0.0)},
        {"name": "arm", "parent": "base", "anchor": (0.0, 0.0, 1.0)},
        {"name": "base", "parent": None, "anchor": (0.0, 0.0, 0.0)},
    ])
    assert [l["name"] for l in ordered] == ["base", "arm", "tip"]

    t = A.mat_from_trans((1.0, -2.0, 3.0))
    r = A.mat_from_axis_angle("z", 90.0)
    m = A.mat_mul(t, r)
    ident = A.mat_mul(m, A.mat_inv_rigid(m))
    for i in range(4):
        for j in range(4):
            assert ident[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-12)

    p = A.mat_apply(r, (1.0, 0.0, 0.0))
    assert p == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)


def test_joint_value_and_hierarchy_world_mats_roundtrip():
    assert A.joint_value({"kind": "static"}, 5, 24) is None
    assert A.joint_value({}, 5, 24) is None
    assert A.joint_value({"kind": "spin", "period_s": 2.0, "phase_deg": 10.0}, 12, 24) == (
        "rot", pytest.approx(100.0)
    )
    assert A.joint_value({"kind": "swing", "period_s": 4.0, "amp_deg": 30.0}, 1, 1) == (
        "rot", pytest.approx(30.0)
    )
    assert A.joint_value({"kind": "prismatic", "period_s": 4.0, "amp_m": 0.5}, 1, 1) == (
        "trans", pytest.approx(0.5)
    )
    assert A.joint_value(
        {"kind": "ease", "keys": [[0.0, 0.0], [2.0, 20.0]], "unit": "deg"}, 1, 1
    ) == ("rot", pytest.approx(10.0))
    assert A.joint_value(
        {"kind": "ease", "keys": [[0.0, 1.0], [2.0, 5.0]], "unit": "m"}, 10, 1
    ) == ("trans", pytest.approx(5.0))

    spec = {
        "scene": {"fps": 4, "frame_start": 0, "frame_end": 4},
        "links": [
            {"name": "child", "parent": "root", "anchor": (1.0, 0.0, 0.0)},
            {"name": "root", "parent": None, "anchor": (0.0, 0.0, 0.0)},
        ],
        "joints": [
            {"link": "root", "kind": "spin", "axis": "z", "period_s": 4.0},
        ],
    }
    mats = A.link_world_mats(spec, frame=1, tick_hz=1.0)
    assert (mats["child"][0][3], mats["child"][1][3], mats["child"][2][3]) == pytest.approx(
        (0.0, 1.0, 0.0), abs=1e-12
    )
    pm = A.part_world_mat(mats["child"], {"pos": (0.0, 0.0, 2.0), "rot_deg": (0.0, 0.0, 0.0)})
    assert A.mat_apply(pm, (0.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 2.0), abs=1e-12)


# --------------------------------------------------------------------------- topology guards
@pytest.mark.parametrize(
    "links",
    [
        [{"name": "A", "parent": "A"}],
        [{"name": "A", "parent": "B"}, {"name": "B", "parent": "A"}],
        [
            {"name": "C", "parent": "A"},
            {"name": "A", "parent": "B"},
            {"name": "B", "parent": "A"},
        ],
        [{"name": "A", "parent": "MISSING"}],
        [{"name": "A", "parent": ""}],
        [{"name": "A", "parent": None}, {"name": "A", "parent": None}],
    ],
)
def test_topo_order_rejects_cycles_missing_parent_and_duplicates(links):
    with pytest.raises(A.AssemblyError):
        A.topo_order(links)


# --------------------------------------------------------------------------- numeric & joint guards
@pytest.mark.parametrize(
    "bad_hz",
    [0, 0.0, -24.0, float("nan"), float("inf"), -float("inf"), True, False, "24", 10 ** 400, None],
)
def test_bad_tick_hz_rejected_in_joint_value_and_link_world_mats(bad_hz):
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": "spin", "period_s": 1.0}, 1, bad_hz)

    spec_bad_fps = {
        "scene": {"fps": bad_hz},
        "links": [{"name": "r", "parent": None, "anchor": (0.0, 0.0, 0.0)}],
        "joints": [],
    }
    with pytest.raises(A.AssemblyError):
        A.link_world_mats(spec_bad_fps, 0)

    if bad_hz is not None:
        spec_ok_fps = {
            "scene": {"fps": 24.0},
            "links": [{"name": "r", "parent": None, "anchor": (0.0, 0.0, 0.0)}],
            "joints": [],
        }
        with pytest.raises(A.AssemblyError):
            A.link_world_mats(spec_ok_fps, 0, tick_hz=bad_hz)


@pytest.mark.parametrize(
    "bad_frame",
    [float("nan"), float("inf"), -float("inf"), True, False, "1", 10 ** 400, None],
)
def test_bad_frame_rejected(bad_frame):
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": "static"}, bad_frame, 24.0)
    spec = {
        "scene": {"fps": 24.0},
        "links": [{"name": "r", "parent": None, "anchor": (0.0, 0.0, 0.0)}],
        "joints": [],
    }
    with pytest.raises(A.AssemblyError):
        A.link_world_mats(spec, bad_frame)


@pytest.mark.parametrize(
    "bad_period",
    [0, 0.0, -1.0, float("nan"), float("inf"), True, False, None],
)
@pytest.mark.parametrize(
    "joint_base",
    [
        {"kind": "spin"},
        {"kind": "swing", "amp_deg": 10.0},
        {"kind": "prismatic", "amp_m": 0.5},
    ],
)
def test_bad_period_s_rejected(joint_base, bad_period):
    j = dict(joint_base, period_s=bad_period)
    with pytest.raises(A.AssemblyError):
        A.joint_value(j, 1, 24.0)


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), True, False, None])
def test_bad_amp_and_phase_rejected(bad_num):
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": "swing", "period_s": 1.0, "amp_deg": bad_num}, 1, 24.0)
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": "prismatic", "period_s": 1.0, "amp_m": bad_num}, 1, 24.0)
    if bad_num is not None:
        with pytest.raises(A.AssemblyError):
            A.joint_value({"kind": "spin", "period_s": 1.0, "phase_deg": bad_num}, 1, 24.0)
        with pytest.raises(A.AssemblyError):
            A.joint_value(
                {"kind": "swing", "period_s": 1.0, "amp_deg": 5.0, "phase_deg": bad_num},
                1,
                24.0,
            )


@pytest.mark.parametrize(
    "bad_keys",
    [
        [],
        None,
        [[0.0, 1.0], [0.0, 2.0]],
        [[1.0, 1.0], [0.5, 2.0]],
        [[0.0, 0.0], [1.0, float("nan")]],
        [[0.0, 0.0], [float("inf"), 1.0]],
        [[True, 0.0], [1.0, 1.0]],
        [[0.0, False], [1.0, 1.0]],
        [[0.0]],
    ],
)
def test_ease_rejects_empty_non_increasing_and_non_finite_keys(bad_keys):
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": "ease", "keys": bad_keys, "unit": "deg"}, 0, 24.0)


@pytest.mark.parametrize("bad_unit", ["rad", "", "mm", 123])
def test_ease_rejects_invalid_unit(bad_unit):
    with pytest.raises(A.AssemblyError):
        A.joint_value(
            {"kind": "ease", "keys": [[0.0, 0.0], [1.0, 1.0]], "unit": bad_unit},
            1,
            24.0,
        )


def test_unknown_or_empty_kind_rejected():
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": "teleport"}, 1, 24.0)
    with pytest.raises(A.AssemblyError):
        A.joint_value({"kind": ""}, 1, 24.0)


# --------------------------------------------------------------------------- matrix / vector guards
@pytest.mark.parametrize("bad_scalar", [float("nan"), float("inf"), -float("inf"), True, False, 10 ** 400])
def test_matrix_and_vector_inputs_reject_non_finite_and_bool(bad_scalar):
    with pytest.raises(A.AssemblyError):
        A.mat_from_trans((bad_scalar, 0.0, 0.0))
    with pytest.raises(A.AssemblyError):
        A.mat_from_axis_angle("z", bad_scalar)
    with pytest.raises(A.AssemblyError):
        A.mat_apply(A.IDENT, (0.0, bad_scalar, 0.0))

    bad_mat = (
        (1.0, 0.0, 0.0, bad_scalar),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    with pytest.raises(A.AssemblyError):
        A.mat_apply(bad_mat, (0.0, 0.0, 0.0))
    with pytest.raises(A.AssemblyError):
        A.mat_inv_rigid(bad_mat)
    with pytest.raises(A.AssemblyError):
        A.mat_mul(A.IDENT, bad_mat)
    with pytest.raises(A.AssemblyError):
        A.part_world_mat(bad_mat, {})
    with pytest.raises(A.AssemblyError):
        A.part_world_mat(A.IDENT, {"pos": (bad_scalar, 0.0, 0.0)})
    with pytest.raises(A.AssemblyError):
        A.part_world_mat(A.IDENT, {"rot_deg": (0.0, bad_scalar, 0.0)})


# --------------------------------------------------------------------------- stdlib-only check
def test_assembly_is_pure_stdlib_ast_and_isolated_import():
    tree = ast.parse(ASSEMBLY_PATH.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), f"Non-stdlib imports found: {imported}"

    code = (
        "import importlib.abc, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'lingshu', 'bpy', 'numpy'}:\n"
        "            raise RuntimeError('forbidden import: ' + fullname)\n"
        "sys.meta_path.insert(0, Block())\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from wm_bridge.factory.geo import assembly as A\n"
        "assert A.joint_value({'kind': 'spin', 'period_s': 2.0}, 1, 2) == ('rot', 90.0)\n"
        "print('STDLIB_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-S", "-X", "utf8", "-c", code, str(BRIDGE)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "STDLIB_OK" in res.stdout
