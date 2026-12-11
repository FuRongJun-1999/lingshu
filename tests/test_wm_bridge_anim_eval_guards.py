"""Fail-closed numeric and format guards for wm_bridge.factory.anim.eval."""
from __future__ import annotations

import ast
import importlib.abc
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "bridges" / "blender"
EVAL_PATH = BRIDGE / "wm_bridge" / "factory" / "anim" / "eval.py"

if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

from wm_bridge.factory.anim import eval as E


BAD_OPT_NUMS = (
    float("nan"),
    float("inf"),
    -float("inf"),
    True,
    False,
    "1.0",
    10**400,
)
BAD_NUMS = BAD_OPT_NUMS + (None,)
NON_POS_OPT_NUMS = (0, 0.0, -0.0, -1.0) + BAD_OPT_NUMS
NON_POS_NUMS = (0, 0.0, -0.0, -1.0) + BAD_NUMS


def _spec(fps=24.0):
    return {
        "schema": "wmfactory.spec/1",
        "name": "anim_eval_guard",
        "scene": {"fps": fps},
        "links": [{"name": "arm", "anchor": [0.0, 0.0, 0.0], "parts": []}],
        "joints": [],
    }


def test_positive_roundtrips_kinematic_and_physics():
    # Quaternion / unit / elliptic helpers
    u = E._unit((0.0, 3.0, 4.0))
    assert math.isclose(math.hypot(*u), 1.0, rel_tol=0.0, abs_tol=1e-12)
    q = E.quat_from_axis_angle((0.0, 0.0, 2.0), math.pi / 2.0)
    rotated = E.quat_rotate(q, (1.0, 0.0, 0.0))
    assert math.isclose(rotated[0], 0.0, abs_tol=1e-12)
    assert math.isclose(rotated[1], 1.0, abs_tol=1e-12)
    assert math.isclose(rotated[2], 0.0, abs_tol=1e-12)

    assert math.isclose(E.elliptic_k(0.0), 0.5 * math.pi, rel_tol=1e-12)
    assert math.isclose(E._jacobi_cn(0.0, 0.5), 1.0, rel_tol=1e-12)
    assert math.isclose(E._eased_phase(1.0, 2.0, "linear"), 0.5, rel_tol=1e-12)
    assert math.isclose(E._eased_phase(1.0, 2.0, "bezier"), 0.5, rel_tol=1e-12)

    # Kinematic scalar evaluations
    assert E._scalar_of({"kind": "static"}, 5, 24) == (0.0, True)
    val_spin, is_rot = E._scalar_of({"kind": "spin", "period_s": 2.0, "phase_deg": 90.0}, 12, 24)
    assert is_rot and math.isclose(val_spin, math.pi, rel_tol=1e-12)
    val_swing, is_rot = E._scalar_of({"kind": "swing", "period_s": 4.0, "amp_deg": 30.0}, 24, 24)
    assert is_rot and math.isclose(val_swing, math.radians(30.0), rel_tol=1e-12)
    val_prism, is_rot = E._scalar_of({"kind": "prismatic", "period_s": 4.0, "amp_m": 0.5}, 24, 24)
    assert (not is_rot) and math.isclose(val_prism, 0.5, rel_tol=1e-12)
    val_ease, is_rot = E._scalar_of({"kind": "ease", "keys": [[0.0, 0.0], [1.0, 2.0]], "unit": "m"}, 12, 24)
    assert (not is_rot) and math.isclose(val_ease, 1.0, rel_tol=1e-12)

    # Physics truth and eval_at roundtrips
    st = E.spring_truth({"omega0": 2.0, "zeta": 0.25})
    assert math.isclose(st["period_undamped"], math.pi, rel_tol=1e-12)
    assert st["period_damped"] > st["period_undamped"]

    pt = E.pendulum_truth({"length_m": 9.80665, "g_m_s2": 9.80665, "theta0_deg": 60.0})
    assert math.isclose(pt["omega0"], 1.0, rel_tol=1e-12)
    assert pt["period_exact_elliptic"] > pt["period_small_angle"]

    for zeta in (0.0, 0.2, 1.0, 1.5):
        env0 = E._decay_envelope(0.0, 2.0, zeta)
        assert math.isclose(env0, 1.0, rel_tol=1e-12)

    spring_m = {"link": "arm", "kind": "spring", "axis": "z", "omega0": 2.0, "zeta": 0.2, "amp": 0.4, "offset": 0.1}
    assert E.validate_motion(spring_m)[0]
    pose = E.eval_at(_spec(24.0), 0, motions=[spring_m])["arm"]
    assert math.isclose(pose["pos"][2], 0.5, rel_tol=1e-12)

    pend_m = {"link": "arm", "kind": "pendulum", "axis": "y", "length_m": 2.0, "g_m_s2": 8.0, "theta0_deg": 15.0}
    assert E.validate_motion(pend_m)[0]
    pose_p = E.eval_at(_spec(24.0), 12, motions=[pend_m])["arm"]
    assert all(math.isfinite(c) for c in pose_p["quat"])


def test_scalar_of_fps_guard_raises_anim_error_with_context():
    for bad_fps in NON_POS_NUMS:
        with pytest.raises(E.AnimError) as exc_info:
            E._scalar_of({"kind": "static"}, 0, bad_fps, where="joint[arm]")
        msg = str(exc_info.value)
        assert "joint[arm]" in msg
        assert "fps" in msg


@pytest.mark.parametrize("bad", NON_POS_NUMS)
def test_spin_swing_prismatic_period_guard(bad):
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "spin", "period_s": bad}, 1, 24)
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "swing", "period_s": bad, "amp_deg": 10.0}, 1, 24)
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "prismatic", "period_s": bad, "amp_m": 1.0}, 1, 24)


@pytest.mark.parametrize("bad", BAD_OPT_NUMS)
def test_spin_swing_prismatic_optional_finite_guards(bad):
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "spin", "period_s": 1.0, "phase_deg": bad}, 1, 24)
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "swing", "period_s": 1.0, "amp_deg": 10.0, "phase_deg": bad}, 1, 24)


@pytest.mark.parametrize("bad", BAD_NUMS)
def test_swing_prismatic_required_finite_guards(bad):
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "swing", "period_s": 1.0, "amp_deg": bad}, 1, 24)
    with pytest.raises(E.AnimError):
        E._scalar_of({"kind": "prismatic", "period_s": 1.0, "amp_m": bad}, 1, 24)


def test_spring_and_pendulum_guards():
    for bad_pos in NON_POS_NUMS:
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "spring", "omega0": bad_pos, "amp": 1.0}, 1, 24)
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "spring", "period_s": bad_pos, "amp": 1.0}, 1, 24)
        with pytest.raises(E.AnimError):
            E.spring_truth({"omega0": bad_pos})
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "pendulum", "length_m": bad_pos, "theta0_deg": 10.0}, 1, 24)
        with pytest.raises(E.AnimError):
            E.pendulum_truth({"length_m": bad_pos, "theta0_deg": 10.0})

    for bad_pos_opt in NON_POS_OPT_NUMS:
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "pendulum", "length_m": 1.0, "g_m_s2": bad_pos_opt, "theta0_deg": 10.0}, 1, 24)
        with pytest.raises(E.AnimError):
            E.pendulum_truth({"length_m": 1.0, "g_m_s2": bad_pos_opt, "theta0_deg": 10.0})

    for bad_zeta in (-0.1,) + BAD_OPT_NUMS:
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "spring", "omega0": 1.0, "zeta": bad_zeta, "amp": 1.0}, 1, 24)
        with pytest.raises(E.AnimError):
            E.spring_truth({"omega0": 1.0, "zeta": bad_zeta})
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "pendulum", "omega0": 1.0, "zeta": bad_zeta, "theta0_deg": 10.0}, 1, 24)
        with pytest.raises(E.AnimError):
            E.pendulum_truth({"omega0": 1.0, "zeta": bad_zeta, "theta0_deg": 10.0})
        assert not E.validate_motion({"link": "arm", "kind": "spring", "omega0": 1.0, "zeta": bad_zeta})[0]

    for bad in BAD_OPT_NUMS:
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "spring", "omega0": 1.0, "amp": bad}, 1, 24)
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "spring", "omega0": 1.0, "offset": bad}, 1, 24)
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "pendulum", "omega0": 1.0, "theta0_deg": bad}, 1, 24)
        with pytest.raises(E.AnimError):
            E._scalar_of({"kind": "pendulum", "omega0": 1.0, "offset_deg": bad}, 1, 24)
        with pytest.raises(E.AnimError):
            E.pendulum_truth({"omega0": 1.0, "theta0_deg": bad})


def test_math_helper_guards():
    for bad in BAD_NUMS:
        with pytest.raises(E.AnimError):
            E._eased_phase(bad, 1.0, "linear")
        with pytest.raises(E.AnimError):
            E._decay_envelope(bad, 1.0, 0.0)
        with pytest.raises(E.AnimError):
            E._decay_envelope(0.0, 1.0, bad)
        with pytest.raises(E.AnimError):
            E.elliptic_k(bad)
        with pytest.raises(E.AnimError):
            E._jacobi_cn(bad, 0.5)
        with pytest.raises(E.AnimError):
            E._jacobi_cn(0.5, bad)
        with pytest.raises(E.AnimError):
            E.quat_from_axis_angle((0.0, 0.0, 1.0), bad)
        with pytest.raises(E.AnimError):
            E._unit((bad, 0.0, 1.0))

    for bad_pos in NON_POS_NUMS:
        with pytest.raises(E.AnimError):
            E._eased_phase(0.0, bad_pos, "linear")
        with pytest.raises(E.AnimError):
            E._decay_envelope(0.0, bad_pos, 0.0)

    with pytest.raises(E.AnimError):
        E._eased_phase(1e308, 1e-308, "linear")
    with pytest.raises(E.AnimError):
        E._decay_envelope(0.0, 1.0, -0.01)
    for k_oob in (-1.0, 1.0, -1.5, 1.5):
        with pytest.raises(E.AnimError):
            E.elliptic_k(k_oob)
        with pytest.raises(E.AnimError):
            E._jacobi_cn(0.5, k_oob)

    for bad_vec in ((0.0, 0.0, 0.0), (1e-16, 0.0, 0.0), (1.5e308, 1.5e308, 1.5e308), (1.0, 2.0), "xyz"):
        with pytest.raises(E.AnimError):
            E._unit(bad_vec)
        with pytest.raises(E.AnimError):
            E.quat_from_axis_angle(bad_vec, 0.5)


def test_eval_module_is_pure_stdlib_ast_and_subprocess():
    tree = ast.parse(EVAL_PATH.read_text(encoding="utf-8"), filename=str(EVAL_PATH))
    stdlib = sys.stdlib_module_names
    forbidden = {"bpy", "numpy", "scipy", "lingshu", "mathutils"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib and top not in forbidden, f"non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert node.module is not None
                top = node.module.split(".")[0]
                assert top in stdlib and top not in forbidden, f"non-stdlib from-import: {node.module}"
            else:
                mod = node.module or ""
                assert mod.split(".")[0] not in forbidden, f"forbidden relative import: {mod}"

    probe_code = """
import importlib.abc
import sys
class BlockThirdParty(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lingshu', 'bpy', 'numpy', 'scipy', 'mathutils'}:
            raise RuntimeError('forbidden import: ' + fullname)
sys.meta_path.insert(0, BlockThirdParty())
sys.path.insert(0, sys.argv[1])
from wm_bridge.factory.anim import eval as E
assert E._scalar_of({'kind': 'prismatic', 'period_s': 2.0, 'amp_m': 1.0}, 1, 2)[1] is False
print('STDLIB_ONLY_OK')
"""
    res = subprocess.run(
        [sys.executable, "-B", "-S", "-X", "utf8", "-c", probe_code, str(BRIDGE)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "STDLIB_ONLY_OK" in res.stdout
