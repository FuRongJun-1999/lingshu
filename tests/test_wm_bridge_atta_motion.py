# -*- coding: utf-8 -*-
"""Tests for read-only Atta kinematic sweep adapter and World-Atta v2 contract."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_ROOT = REPO_ROOT / "bridges" / "blender"
if str(BRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(BRIDGE_ROOT))

from wm_bridge import atta_motion as AM  # noqa: E402
from wm_bridge import geom as G  # noqa: E402
from wm_bridge import manifest as M  # noqa: E402
from wm_bridge import world_atta as WA  # noqa: E402


def _sample_motion_doc(*, collision_on_step1=False, status1="ok", worst_res=0.002):
    cf = []
    if collision_on_step1:
        cf.append({
            "step": 1,
            "value": 90.0,
            "collisions": [
                {
                    "a": "arm",
                    "b": "post",
                    "volume_mm3": 125.0,
                    "reliable": True,
                }
            ],
        })
    return {
        "schema": AM.SCHEMA_ATTA_MOTION,
        "ok": not collision_on_step1 and status1 == "ok",
        "steps": 2,
        "max_residual_mm": worst_res,
        "has_dynamic_collision": collision_on_step1,
        "min_swept_clearance_mm": 0.0 if collision_on_step1 else 12.5,
        "swept_envelope_mm": {
            "min_mm": [-50.0, -50.0, 0.0],
            "max_mm": [100.0, 100.0, 40.0],
            "size_mm": [150.0, 150.0, 40.0],
        },
        "collision_frames": cf,
        "frames": [
            {
                "step": 0,
                "value": 0.0,
                "status": "ok",
                "worst_residual_mm": 0.0,
                "has_collision": False,
                "min_clearance_mm": 12.5,
                "poses": {
                    "base": {"translate_mm": [0.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0]},
                    "arm": {"translate_mm": [0.0, 0.0, 10.0], "rotate_deg": [0.0, 0.0, 0.0]},
                    "post": {"translate_mm": [0.0, 30.0, 10.0], "rotate_deg": [0.0, 0.0, 0.0]},
                },
            },
            {
                "step": 1,
                "value": 90.0,
                "status": status1,
                "worst_residual_mm": worst_res,
                "has_collision": collision_on_step1,
                "min_clearance_mm": 0.0 if collision_on_step1 else 14.0,
                "poses": {
                    "base": {"translate_mm": [0.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0]},
                    "arm": {"translate_mm": [0.0, 0.0, 10.0], "rotate_deg": [0.0, 0.0, 90.0]},
                    "post": {"translate_mm": [0.0, 30.0, 10.0], "rotate_deg": [0.0, 0.0, 0.0]},
                },
            },
        ],
    }


def _write_clean_delivery(deliv_dir: Path, *, obj_text: str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"):
    deliv_dir.mkdir(parents=True, exist_ok=True)
    obj_path = deliv_dir / "part.obj"
    obj_bytes = obj_text.encode("utf-8")
    obj_path.write_bytes(obj_bytes)
    sha = hashlib.sha256(obj_bytes).hexdigest()
    manifest = {
        "schema": "atta.deliver/v3",
        "method": "atta.deliver/v3",
        "version": "1.3.5beta",
        "codename": "gauss-core",
        "model_id": "m_arm_test",
        "spec_hash": "a" * 64,
        "mesh_hash": "b" * 64,
        "units": "mm",
        "status": "ok",
        "verify": {"verdict": "pass", "exact": False, "receipt": "verify.receipt.json"},
        "files": [
            {
                "format": "obj",
                "part": "arm",
                "path": "part.obj",
                "bytes": len(obj_bytes),
                "sha256": sha,
                "units": "mm",
                "ok": True,
            }
        ],
        "errors": [],
    }
    man_path = deliv_dir / "model_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return man_path


def test_pose_atta_to_lingshu_scales_mm_and_preserves_se3_axis_rotation():
    # (100, 200, 300) mm Z-up -> (0.1, 0.3, -0.2) m Y-up
    # Rz(+90 deg) in Z-up conjugates under AXIS_MAP (det=+1) to Ry(+90 deg) in Y-up.
    pos, quat = AM.pose_atta_to_lingshu([100.0, 200.0, 300.0], [0.0, 0.0, 90.0])
    assert pos == pytest.approx((0.1, 0.3, -0.2), abs=1e-9)
    half = math.sqrt(0.5)
    assert quat == pytest.approx([half, 0.0, half, 0.0], abs=1e-9)

    rot = G.quat_to_mat3(quat)
    assert G.mat3_det(rot) == pytest.approx(1.0, abs=1e-9)


def test_motion_to_oracle_driver_unit_and_collision_attribution():
    doc = _sample_motion_doc(collision_on_step1=True)

    # driver_unit="deg" populates joint_deg cleanly.
    oracle_deg, summary = AM.motion_to_oracle_doc(
        doc,
        scene_name="arm_col",
        tick_hz=10.0,
        export_frame=1,
        driver_unit="deg",
    )
    assert summary["frame_count"] == 2
    assert summary["has_dynamic_collision"] is True
    assert summary["collision_steps"] == [1]
    assert oracle_deg["scene"]["export_frame"] == 1
    assert oracle_deg["scene"]["motion"] == "kinematic_sweep"

    by_key = {(r["tick"], r["entity"]): r for r in oracle_deg["tracks"]}
    assert by_key[(1, "arm")]["joint_deg"] == pytest.approx(90.0)
    assert by_key[(1, "arm")]["part_in_collision"] is True
    assert by_key[(1, "arm")]["colliding_with"] == ["post"]
    assert by_key[(1, "base")]["part_in_collision"] is False
    assert by_key[(1, "base")]["colliding_with"] == []

    # driver_unit="mm" or None must NOT fabricate joint_deg.
    oracle_mm, _ = AM.motion_to_oracle_doc(doc, scene_name="arm_mm", driver_unit="mm")
    assert all("joint_deg" not in row for row in oracle_mm["tracks"])
    oracle_none, _ = AM.motion_to_oracle_doc(doc, scene_name="arm_none", driver_unit=None)
    assert all("joint_deg" not in row for row in oracle_none["tracks"])


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: d.update({"schema": "other"}), "schema"),
        (lambda d: d.update({"frames": []}), "frames"),
        (lambda d: d.update({"steps": 99}), "steps"),
        (lambda d: d["frames"][1].update({"step": 2}), "连续递增"),
        (lambda d: d["frames"][1].update({"worst_residual_mm": float("nan")}), "非有限"),
        (lambda d: d["frames"][1].update({"has_collision": 1}), "bool"),
        (lambda d: d["frames"][1]["poses"].pop("post"), "部件集合不一致"),
        (lambda d: d["frames"][1]["poses"]["arm"].update({"translate_mm": [True, 0, 0]}), "禁止 bool"),
        (lambda d: d["frames"][1].update({"status": "solver_error"}), "status"),
        (
            lambda d: (
                d.update({"has_dynamic_collision": False}),
                d["frames"][1].update({"has_collision": True}),
            ),
            "矛盾",
        ),
        (
            lambda d: d.update({
                "collision_frames": [{"step": 0, "value": 0.0, "collisions": [{"a": "arm", "b": "post"}]}]
            }),
            "has_collision!=True",
        ),
        (
            lambda d: (
                d["frames"][1].update({"has_collision": True}),
                d.update({"collision_frames": [{"step": 1, "collisions": [{"a": "ghost", "b": "post"}]}]}),
            ),
            "未知部件",
        ),
        (
            lambda d: (
                d["frames"][1].update({"has_collision": True}),
                d.update({"collision_frames": [{"step": 1, "collisions": [{"a": "arm", "b": "arm"}]}]}),
            ),
            "自碰撞",
        ),
    ],
)
def test_validate_motion_doc_rejects_malformed_inputs(mutator, match):
    doc = _sample_motion_doc()
    mutator(doc)
    with pytest.raises(AM.AttaMotionError, match=match):
        AM.validate_motion_doc(doc)


def test_solve_status_residual_and_collision_policy_gates():
    uc = _sample_motion_doc(status1="under_constrained")
    with pytest.raises(AM.AttaMotionError, match="under_constrained"):
        AM.validate_motion_doc(uc)
    assert AM.validate_motion_doc(uc, allow_under_constrained=True)["frame_count"] == 2

    cf = _sample_motion_doc(status1="conflict")
    with pytest.raises(AM.AttaMotionError, match="conflict"):
        AM.validate_motion_doc(cf)
    assert AM.validate_motion_doc(cf, allow_conflict=True)["frame_count"] == 2

    col = _sample_motion_doc(collision_on_step1=True)
    with pytest.raises(AM.AttaMotionError, match="reject_collision"):
        AM.validate_motion_doc(col, reject_collision=True)

    with pytest.raises(AM.AttaMotionError, match="超过上限"):
        AM.validate_motion_doc(_sample_motion_doc(worst_res=0.5), max_residual_mm=0.1)


@pytest.mark.parametrize("field,value", [
    ("top", None), ("top", 0), ("top", "false"),
    ("complete", None), ("complete", 1), ("complete", "true"),
    ("unresolved", None), ("unresolved", {}), ("unresolved", ""),
    ("nfev", True), ("nfev", -1), ("nfev", 1.0), ("nfev", "1"), ("nfev", None),
])
def test_motion_completeness_types_are_mandatory_even_with_override(field, value):
    doc = _sample_motion_doc()
    if field == "top":
        doc["complete"] = value
    else:
        doc["frames"][1][field] = value
    with pytest.raises(AM.AttaMotionError, match="complete" if field == "top" else field):
        AM.validate_motion_doc(doc, allow_incomplete=True)


@pytest.mark.parametrize("top,frame,steps,count", [
    (False, {"complete": True, "unresolved": []}, [], 0),
    (None, {"complete": False}, [1], 0),
    (None, {"unresolved": [{"a": "base", "b": "arm"}]}, [1], 1),
    (True, {"complete": False}, [1], 0),
    (True, {"complete": True, "unresolved": ["pair1", "pair2"]}, [1], 2),
])
def test_incomplete_sweeps_require_explicit_override(top, frame, steps, count):
    doc = _sample_motion_doc()
    if top is not None:
        doc["complete"] = top
    doc["frames"][1].update(frame)
    original = json.dumps(doc)
    with pytest.raises(AM.AttaMotionError, match="allow_incomplete"):
        AM.motion_to_oracle_doc(doc, scene_name="sweep")
    with pytest.raises(AM.AttaMotionError, match="allow_incomplete"):
        AM.validate_motion_doc(doc, allow_incomplete=1)
    oracle, summary = AM.motion_to_oracle_doc(doc, scene_name="sweep", allow_incomplete=True)
    for meta in (summary, oracle["scene"]):
        assert meta["complete"] is False
        assert meta["declared_complete"] is top
        assert meta["incomplete_steps"] == steps
        assert meta["unresolved_count"] == count
    assert json.dumps(doc) == original
    assert oracle["scene"]["evidence_boundary"]["tier"] == "E1"
    assert oracle["scene"]["evidence_boundary"]["kind"] == "synthetic_kinematic_ground_truth"


def test_completeness_is_independent_of_status_and_collision():
    doc = _sample_motion_doc(collision_on_step1=True)
    assert AM.validate_motion_doc(doc)["complete"] is None
    for step, frame in enumerate(doc["frames"]):
        frame.update(complete=True, nfev=step, unresolved=[])
    oracle, summary = AM.motion_to_oracle_doc(doc, scene_name="col")
    assert summary["complete"] is True
    assert summary["unresolved_count"] == 0
    assert all(row["nfev"] == row["tick"] and row["frame_complete"] for row in oracle["tracks"])
    doc["complete"] = False
    with pytest.raises(AM.AttaMotionError, match="reject_collision"):
        AM.validate_motion_doc(doc, allow_incomplete=True, reject_collision=True)
    doc["frames"][0]["status"] = "conflict"
    with pytest.raises(AM.AttaMotionError, match="conflict"):
        AM.validate_motion_doc(doc, allow_incomplete=True)


def test_load_motion_json_rejects_overflow_and_duplicate_keys(tmp_path):
    ov = tmp_path / "overflow.json"
    ov.write_text('{"schema": "atta.assembly.motion/v1", "x": 1e999}', encoding="utf-8")
    with pytest.raises(AM.AttaMotionError, match="非有限"):
        AM.load_motion_json(ov)

    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(AM.AttaMotionError, match="重复键"):
        AM.load_motion_json(dup)


def test_export_motion_oracle_containment_delivery_manifest_and_replay(tmp_path):
    motion_path = tmp_path / "sweep.json"
    motion_path.write_text(json.dumps(_sample_motion_doc(collision_on_step1=True)), encoding="utf-8")
    deliv_dir = tmp_path / "delivery"
    _write_clean_delivery(deliv_dir)

    # Containment guards must reject before creating out_dir.
    bad_nested_out = tmp_path / "out_overlap"
    bad_nested_motion = bad_nested_out / "sweep.json"
    bad_nested_out.mkdir()
    bad_nested_motion.write_text("{}", encoding="utf-8")
    target_sub_out = bad_nested_out
    with pytest.raises(AM.AttaMotionError, match="重合或位于 out_dir 之内"):
        AM.export_motion_oracle(bad_nested_motion, target_sub_out)

    new_bad_out = tmp_path / "must_not_exist"
    with pytest.raises(AM.AttaMotionError, match="out_dir 之内"):
        AM.export_motion_oracle(motion_path, new_bad_out, manifest_out=tmp_path / "outside.json")
    assert not new_bad_out.exists()

    with pytest.raises(AM.AttaMotionError, match="不得覆盖"):
        AM.export_motion_oracle(motion_path, new_bad_out, manifest_out=new_bad_out / "oracle.jsonl")
    assert not new_bad_out.exists()

    with pytest.raises(AM.AttaMotionError, match="互为父子"):
        AM.export_motion_oracle(motion_path, deliv_dir / "sub", delivery_dir=deliv_dir)

    # Valid export with delivery receipt provenance & self-checked manifest.
    out_dir = tmp_path / "scene_out"
    res = AM.export_motion_oracle(
        motion_path,
        out_dir,
        scene_name="arm_demo",
        export_frame=1,
        driver_unit="deg",
        delivery_dir=deliv_dir,
        manifest_out=out_dir / "manifest.json",
    )
    assert res["report"]["schema"] == AM.SCHEMA_MOTION_REPORT
    assert res["report"]["delivery_provenance"]["model_id"] == "m_arm_test"
    assert (out_dir / "oracle.jsonl").is_file()
    assert (out_dir / "motion_report.json").is_file()
    assert (out_dir / "manifest.json").is_file()

    man = M.load(str(out_dir / "manifest.json"))
    ok, problems = M.verify(man, str(out_dir), strict=False)
    assert ok is True and problems == []

    # Tampered delivery fails closed and does not create out_dir.
    (deliv_dir / "part.obj").write_text("tampered\n", encoding="utf-8")
    tampered_out = tmp_path / "tampered_out"
    with pytest.raises(AM.AttaMotionError, match="交付核验失败"):
        AM.export_motion_oracle(motion_path, tampered_out, delivery_dir=deliv_dir)
    assert not tampered_out.exists()

    # Load exported scene through world_atta v2 replay provider.
    scene = WA.load_scene(out_dir)
    assert WA.ticks(scene) == [0, 1]
    assert WA.metadata(scene)["has_dynamic_collision"] is True
    obs1 = WA.as_observations(scene, tick=1)
    assert [o["eid"] for o in obs1] == ["arm", "base", "post"]
    arm_obs = obs1[0]
    assert arm_obs["has_collision"] is True
    assert arm_obs["part_in_collision"] is True
    assert arm_obs["oracle"]["colliding_with"] == ["post"]
    assert arm_obs["pos"] == pytest.approx([0.0, 0.01, 0.0], abs=1e-6)


@pytest.mark.parametrize("module", ["wm_bridge.atta_motion", "wm_bridge.cli"])
def test_cli_import_motion_roundtrip_and_failure_exit_codes(tmp_path, module):
    motion_path = tmp_path / "motion.json"
    motion_path.write_text(json.dumps(_sample_motion_doc()), encoding="utf-8")
    out_dir = tmp_path / "cli_out"

    proc_ok = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            module,
            "import-motion",
            str(motion_path),
            "--out",
            str(out_dir),
            "--driver-unit",
            "mm",
        ],
        cwd=str(BRIDGE_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    payload = json.loads(proc_ok.stdout)
    assert payload["ok"] is True
    assert payload["report"]["frame_count"] == 2

    bad_out = tmp_path / "cli_bad_out"
    bad_motion = tmp_path / "bad_motion.json"
    bad_doc = _sample_motion_doc(status1="conflict")
    bad_motion.write_text(json.dumps(bad_doc), encoding="utf-8")
    proc_bad = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            module,
            "import-motion",
            str(bad_motion),
            "--out",
            str(bad_out),
        ],
        cwd=str(BRIDGE_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_bad.returncode == 2
    bad_payload = json.loads(proc_bad.stdout)
    assert bad_payload["ok"] is False
    assert not bad_out.exists()


def test_main_cli_incomplete_report_and_replay_from_external_cwd(tmp_path):
    doc = _sample_motion_doc()
    doc["complete"] = True
    for step, fr in enumerate(doc["frames"]):
        fr.update(nfev=step, complete=bool(step), unresolved=[{"error": "unknown"}] * (step + 1))
    src = tmp_path / "motion.json"
    src.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "out"
    command = [
        sys.executable, "-X", "utf8", "-m", "wm_bridge.cli", "import-motion", str(src),
        "--out", str(out), "--export-frame", "1", "--driver-unit", "deg",
        "--manifest-out", str(out / "manifest.json"),
    ]
    env = dict(os.environ, PYTHONPATH=str(BRIDGE_ROOT))
    failed = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True,
                            encoding="utf-8", timeout=30)
    assert failed.returncode == 2
    assert "allow_incomplete" in json.loads(failed.stdout)["error"]
    assert not out.exists()
    passed = subprocess.run(command + ["--allow-incomplete"], cwd=tmp_path, env=env,
                            capture_output=True, encoding="utf-8", timeout=30)
    assert passed.returncode == 0, (passed.stdout, passed.stderr)
    report = json.loads((out / "motion_report.json").read_text(encoding="utf-8"))
    assert json.loads(passed.stdout)["report"] == report
    scene = WA.load_scene(out)
    for meta in (scene["scene"], report):
        assert meta["complete"] is False
        assert meta["unresolved_count"] == 3
        assert meta["incomplete_steps"] == [0, 1]
        assert meta["export_frame"] == 1
    assert WA.metadata(scene)["kind"] == "synthetic_kinematic_ground_truth"
    for tick, rows in WA.iter_ticks(scene):
        assert all(row["frame_complete"] is False and row["nfev"] == tick for row in rows)
        assert all(row["unresolved_count"] == tick + 1 for row in rows)
    assert M.verify(M.load(str(out / "manifest.json")), str(out), strict=False) == (True, [])


def test_no_forbidden_runtime_deps_and_isolated_import(tmp_path):
    forbidden = {"atta", "bpy", "numpy", "scipy", "trimesh", "manifold3d"}
    for fname in ("atta_motion.py", "world_atta.py"):
        src = (BRIDGE_ROOT / "wm_bridge" / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in forbidden and not alias.name.startswith("lingshu.world")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".", 1)[0]
                assert top not in forbidden and not mod.startswith("lingshu.world")

    motion_path = tmp_path / "iso_motion.json"
    motion_path.write_text(json.dumps(_sample_motion_doc()), encoding="utf-8")
    out_dir = tmp_path / "iso_out"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BRIDGE_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            (
                "import sys; sys.path.insert(0, %r); "
                "from wm_bridge import atta_motion as AM, world_atta as WA; "
                "AM.export_motion_oracle(%r, %r, scene_name='iso'); "
                "s = WA.load_scene(%r); assert WA.ticks(s) == [0, 1]; "
                "print('ISO_OK')"
            )
            % (str(BRIDGE_ROOT), str(motion_path), str(out_dir), str(out_dir)),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ISO_OK" in proc.stdout
