"""End-to-end and failure checks for the zero-Blender world benchmark."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_ROOT = ROOT / "bridges" / "blender"
BENCH_SCRIPT = ROOT / "bench" / "bench_zero_blender_world_model.py"
sys.path[:0] = [str(ROOT), str(BRIDGE_ROOT)]

from bench import bench_zero_blender_world_model as bench


def _without_timings(report):
    stable = copy.deepcopy(report)
    assert stable["summary"].pop("total_elapsed_s") > 0
    for stage in stable["stages"].values():
        assert stage.pop("elapsed_s") > 0
    return stable


def test_synthetic_pipeline_is_deterministic_and_leaves_no_state(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.tempfile, "tempdir", str(tmp_path))
    library = dict(bench.mesh3d.MESH_LIBRARY)
    result = bench.run_benchmark(mode="synthetic")
    again = bench.run_benchmark(mode="synthetic")
    assert bench.mesh3d.MESH_LIBRARY == library
    assert not list(tmp_path.iterdir())
    assert _without_timings(result) == _without_timings(again)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["schema"] == "lingshu.zero_blender_world_eval/1"
    assert result["mode"] == "synthetic" and result["repeats"] == 1
    assert result["passed"] is result["summary"]["passed"] is True
    stages = result["stages"]
    assert len(stages) == 4 and all(row["passed"] is True for row in stages.values())

    supply = stages["stage_1_supply_zbuffer"]
    assert supply["receipt_status"] == "ok" and supply["verdict"] == "pass"
    assert supply["verified_files"] >= 1 and supply["watertight_supply"] is True
    assert (supply["vertices"], supply["faces"], supply["dropped_faces"]) == (8, 12, 0)
    assert 0 < supply["rendered_pixels"] < 96 * 72
    assert supply["center_depth_m"] == pytest.approx(0.26, abs=1e-6)
    assert supply["size_m"] == pytest.approx([0.12, 0.08, 0.06])
    assert supply["size_y_up_m"] == pytest.approx([0.12, 0.06, 0.08])
    assert supply["center_y_up_m"] == pytest.approx([0, 0.03, 0])

    oracle = stages["stage_2_kinematic_oracle"]
    assert oracle["motion"] == "kinematic_sweep"
    assert oracle["total"] == (oracle["ticks"] - 1) * oracle["entities"] > 0
    assert oracle["hits"] == oracle["point_hits"] == oracle["total"]
    assert oracle["hit_rate"] == oracle["point_hit_rate"] == oracle["bound_coverage"] == 1.0
    # A frozen slider misses by 0.18 m per step, with two other entities stationary.
    assert 0 <= oracle["mean_point_error_m"] < 0.18 / oracle["entities"]
    assert oracle["max_point_error_m"] < oracle["point_threshold_m"]
    assert oracle["has_collision"] is oracle["cleared"] is True
    assert oracle["collision_events"] == len(oracle["collision_attribution"]) == 1
    assert oracle["collision_attribution"] == [
        {"tick": 4, "partners": {"slider": ["stop"], "stop": ["slider"], "guide": []}},
    ]

    prior = stages["stage_3_geometry_prior"]
    assert prior["eid"].startswith("e_") and prior["synthetic"] is True
    assert prior["evidence_kind"] == "prior" and prior["n_observed"] == 0
    assert prior["n_prior"] == prior["n_entities"] >= 1
    assert prior["worldstate_hash"].startswith("sha256:") and len(prior["worldstate_hash"]) == 71

    truth = stages["stage_4_multiview_3d_eval"]
    views = truth["per_view"]
    assert truth["views"] == len(views) == 6
    assert all(v["abs_z_error_m"]["samples"] > 0 for v in views)
    assert truth["min_iou"] == min(v["foreground_iou"] for v in views) >= 0.99
    assert truth["max_median_err_m"] == max(v["abs_z_error_m"]["median"] for v in views) <= 1e-3
    assert truth["watertight"] is True and truth["euler_characteristic"] == 2
    assert truth["alignment"] == "sim3" and truth["sim3_scale"] == pytest.approx(1.0)
    assert 0 <= truth["chamfer_l1_m"] <= 1e-4
    assert 0 <= truth["hausdorff_m"] <= 1e-3
    assert _without_timings(result)["summary"] == {
        "dropped_faces": 0, "n_observed": 0, "hit_rate": 1.0, "total_verified": oracle["total"],
        "passed": True, "watertight": True, "min_iou": truth["min_iou"],
        "max_median_err_m": truth["max_median_err_m"], "chamfer_l1_m": truth["chamfer_l1_m"],
        "hausdorff_m": truth["hausdorff_m"],
    }


def _cli(cwd, *args, check=True):
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(BENCH_SCRIPT), *args],
        cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", check=check, timeout=30,
    )


def test_cli_table_and_strict_output_from_unrelated_cwd(tmp_path):
    out = tmp_path / "reports" / "eval.json"
    proc = _cli(tmp_path, "--mode", "synthetic", "--output", str(out))
    for label in ("Supply / ZBuffer", "Kinematic oracle", "Geometry prior", "Multiview / 3D", "Total"):
        assert label in proc.stdout
    assert "PASS" in proc.stdout and "FAIL" not in proc.stdout
    report = bench.load_strict_json(out)
    assert report["passed"] and report["summary"]["total_verified"] > 0
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert tmp_path.name not in out.read_text(encoding="utf-8")


def test_cli_json_repeats_and_saved_artifacts(tmp_path):
    out = tmp_path / "report.json"
    proc = _cli(tmp_path, "--mode", "synthetic", "--json", "--repeats", "2",
                "--workdir", "saved runs", "--output", str(out))
    assert proc.stdout == out.read_text(encoding="utf-8")
    report = bench.load_strict_json(out)
    assert report["passed"] and report["repeats"] == 2
    stages = report["stages"]
    runs = list((tmp_path / "saved runs").iterdir())
    assert len(runs) == 2
    for run in runs:
        supply = bench.load_strict_json(run / "supply/supply_receipt.json")
        assert supply["output"]["obj_sha256"] == stages["stage_1_supply_zbuffer"]["obj_sha256"]
        assert (run / "supply/mesh.mtl").stat().st_size > 0
        motion = bench.load_strict_json(run / "oracle/motion_report.json")
        assert motion["delivery_provenance"]["mesh_hash"] == supply["source"]["mesh_hash"]
        assert motion["collision_steps"] == [4]
        oracle = (run / "oracle/oracle.jsonl").read_bytes()
        assert hashlib.sha256(oracle).hexdigest() == motion["oracle_sha256"]
        state = bench.load_strict_json(run / "worldstate.json")
        assert state["hash"] == stages["stage_3_geometry_prior"]["worldstate_hash"]
        assert (run / state["entities"][0]["geometry"]["mesh_ref"]).is_file()
        cameras = bench.load_strict_json(run / "truth/cameras.json")["cameras"]
        rows = stages["stage_4_multiview_3d_eval"]["per_view"]
        for camera, row in zip(cameras, rows, strict=True):
            png = (run / "images" / camera["image"]).read_bytes()
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            assert hashlib.sha256(png).hexdigest() == row["png_sha256"]
            with np.load(run / camera["depth"], allow_pickle=False) as data:
                mask = data["mask"].astype(bool)
                assert mask.sum() == row["rendered_foreground_pixels"] > 0
                assert np.isfinite(data["depth_z"][mask]).all()


@pytest.mark.parametrize("args, message", [
    (["--mode", "atta-cli"], "--atta-python"),
    (["--mode", "atta-cli", "--atta-python", "./missing-interpreter"], "--atta-python"),
    (["--repeats", "0"], "--repeats"),
])
def test_cli_errors_fail_without_publishing_a_report(tmp_path, args, message):
    proc = _cli(tmp_path, *args, "--json", "--output", "result.json", check=False)
    assert proc.returncode != 0 and message in proc.stderr
    assert proc.stdout == "" and not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("kwargs", [{"mode": "unknown"}, {"repeats": True}, {"repeats": -1}])
def test_reject_invalid_python_arguments(kwargs):
    with pytest.raises(ValueError):
        bench.run_benchmark(**kwargs)


def test_failed_external_command_never_falls_back_to_synthetic(monkeypatch):
    def failed_cli(command, **kwargs):
        assert command[0] == sys.executable
        assert command[command.index("-m") + 1:][:3] == ["atta", "--json", "model"]
        assert kwargs["encoding"] == "utf-8"
        assert kwargs["env"]["ATTA_BLENDER"] == "__nonexistent__"
        home = Path(kwargs["env"]["ATTA_HOME"])
        assert home.is_dir() and home.parent == kwargs["cwd"]
        return subprocess.CompletedProcess(command, 1, stdout='{"ok":false,"error":"build failed"}')

    monkeypatch.setattr(bench.subprocess, "run", failed_cli)
    with pytest.raises(RuntimeError, match="build failed"):
        bench.run_benchmark("atta-cli", atta_python=sys.executable)


def test_tampered_geometry_rejected_before_supply(monkeypatch, tmp_path):
    write = bench._synthetic_delivery

    def tampered(root):
        write(root)
        obj = root / "delivery/model.obj"
        obj.write_bytes(obj.read_bytes().replace(b"-60", b"-70"))

    monkeypatch.setattr(bench, "_synthetic_delivery", tampered)
    with pytest.raises(ValueError, match="sha256"):
        bench.run_benchmark(workdir=tmp_path)
    assert not list(tmp_path.glob("*/supply"))


def test_mismatched_prior_is_rejected(monkeypatch):
    make_prior = bench.facts_to_entity_prior

    def shifted(*args, **kwargs):
        entity = make_prior(*args, **kwargs)
        entity["geometry"]["center"][1] += 0.01
        return entity

    monkeypatch.setattr(bench, "facts_to_entity_prior", shifted)
    with pytest.raises(ValueError, match="Prior and mesh bounds"):
        bench.run_benchmark()


def test_reject_corrupted_collision_partners(monkeypatch):
    read = bench.world_atta.as_observations

    def wrong_partner(scene, tick):
        obs = read(scene, tick=tick)
        if obs[0]["has_collision"]:
            obs[0]["oracle"]["colliding_with"] = ["slider"]
        return obs

    monkeypatch.setattr(bench.world_atta, "as_observations", wrong_partner)
    with pytest.raises(ValueError, match="Collision attribution"):
        bench.run_benchmark()


def test_stale_predictions_cannot_pass(monkeypatch):
    monkeypatch.setattr(bench.UnifiedWorldModel, "verify",
                        lambda model: {"tick": model.tick, "stale_observation": True})
    with pytest.raises(ValueError, match="future verification"):
        bench.run_benchmark()


def test_raycast_uses_nearest_camera_z_including_off_axis_pixels():
    camera = {"width": 3, "height": 1, "intrinsics": [[1, 0, 1.5], [0, 1, 0.5], [0, 0, 1]],
              "cam_from_world": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1]]}
    vertices = np.array([[-1, -1, 3], [4, -1, 3], [-1, 3, 3],
                         [-1, -1, 5], [8, -1, 5], [-1, 3, 5]])
    triangles = np.array([[0, 1, 2], [5, 4, 3]])
    depth = bench._raycast_depth(camera, vertices, triangles)
    assert np.isinf(depth[0, 0])
    np.testing.assert_allclose(depth[0, 1:], [2.0, 2.0])


@pytest.mark.parametrize("damage", ["shift_depth", "empty_mask", "bad_depth"])
def test_corrupted_saved_truth_cannot_pass(monkeypatch, capsys, damage):
    generate = bench.zero_blender_truth.generate_truth_scene

    def shifted(vertices, triangles, root, **kwargs):
        result = generate(vertices, triangles, root, **kwargs)
        path = root / "truth/depth/view-000.npz"
        with np.load(path, allow_pickle=False) as data:
            depth, mask = data["depth_z"], data["mask"]
        if damage == "empty_mask":
            mask.fill(0)
        elif damage == "bad_depth":
            depth[mask > 0] = np.nan
        else:
            depth += 0.01
        np.savez_compressed(path, depth_z=depth, mask=mask)
        return result

    monkeypatch.setattr(bench.zero_blender_truth, "generate_truth_scene", shifted)
    if damage != "shift_depth":
        with pytest.raises(ValueError, match="foreground"):
            bench.run_benchmark()
        return
    assert bench.main(["--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is report["summary"]["passed"] is False
    assert report["summary"]["max_median_err_m"] == pytest.approx(0.01, abs=1e-6)
    assert report["stages"]["stage_4_multiview_3d_eval"]["passed"] is False


def test_nonfinite_evaluation_is_never_published(monkeypatch, tmp_path, capsys):
    evaluate = bench.evaluate_mesh_3d.evaluate_mesh_pair

    def invalid(*args, **kwargs):
        return {**evaluate(*args, **kwargs), "hausdorff_max_m": float("inf")}

    monkeypatch.setattr(bench.evaluate_mesh_3d, "evaluate_mesh_pair", invalid)
    out = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--json", "--output", str(out)])
    assert exc.value.code != 0 and not out.exists()
    assert capsys.readouterr().out == ""


def test_repeats_reject_drift_even_when_all_stages_pass(monkeypatch):
    run_once = bench._run_once
    hashes = iter(["a" * 64, "b" * 64])

    def drifting(*args):
        stages = run_once(*args)
        stages["stage_1_supply_zbuffer"]["obj_sha256"] = next(hashes)
        return stages

    monkeypatch.setattr(bench, "_run_once", drifting)
    with pytest.raises(RuntimeError, match="Non-deterministic stage_1"):
        bench.run_benchmark(repeats=2)
