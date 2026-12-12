"""Checks against known camera geometry and explicit reconstruction truth."""

import math

import numpy as np
import pytest

from lingshu.world.recon import (
    calibrate, calibrate_distortion, camera_io, camera_spec, contracts,
    eval_recon, pipelines, scenes, three_view, two_view, worldstate,
)
from lingshu.world.recon.reconstruct import associate
from lingshu.world.recon.reconstruct.geometry import PinholeCamera


def test_camera_spec_round_trips_blender_projection():
    camera = camera_spec.from_camera_spec(
        sensor="fullframe", lens_mm=36, resolution=(640, 480),
        eye=(1.0, 2.0, 3.0), yaw_deg=12, pitch_deg=-4)
    rebuilt = camera_io.import_blender(camera_io.export_blender(camera))
    assert rebuilt["intrinsics"]["fx"] == pytest.approx(640)
    assert rebuilt["extrinsics"]["eye"] == pytest.approx((1.0, 2.0, 3.0))
    before = PinholeCamera.from_p2(camera).project((2.0, 1.0, 10.0))
    after = PinholeCamera.from_p2(rebuilt).project((2.0, 1.0, 10.0))
    assert before is not None
    assert after == pytest.approx(before)


def test_chessboard_calibration_recovers_known_intrinsics():
    points = calibrate.chessboard_object_points(6, 5, square=0.2)
    views = []
    for pitch, yaw in [(0.2, 0.1), (-0.2, 0.3), (0.3, -0.2), (-0.4, -0.1)]:
        cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rotation = rx @ ry
        translation = np.array([-0.5, -0.3, 4.0])
        position = points @ rotation.T + translation
        pixels = position[:, :2] / position[:, 2, None]
        pixels = pixels * [520.0, 510.0] + [312.0, 238.0]
        views.append({"R": rotation, "t": translation, "pixels": pixels})

    result = calibrate.calibrate_from_chessboards(views, (640, 480), square=0.2)
    intrinsics = result["camera"]["intrinsics"]
    assert [intrinsics[key] for key in ("fx", "fy", "cx", "cy")] == pytest.approx(
        [520.0, 510.0, 312.0, 238.0])
    assert result["n_points"] == 120
    assert result["residual_px"] < 1e-6


def test_distortion_solver_reports_success_only_with_convergence(monkeypatch):
    def residual(value):
        return value - 3.0

    initial = np.array([0.0])
    good = calibrate_distortion.levenberg_marquardt(residual, initial)
    assert good["converged"]
    assert good["x"] == pytest.approx([3.0])

    def failed_solve(*_args):
        raise np.linalg.LinAlgError("synthetic solve failure")

    monkeypatch.setattr(np.linalg, "solve", failed_solve)
    failed = calibrate_distortion.levenberg_marquardt(residual, initial)
    assert not failed["converged"]
    assert failed["cost"] == pytest.approx(9.0)
    assert failed["x"] == pytest.approx(initial)


def test_two_view_ransac_rejects_mismatched_pixels():
    rng = np.random.default_rng(8)
    points = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 10.0], size=(76, 3))
    first = points[:, :2] / points[:, 2, None] * 400 + [320, 240]
    second = (points[:, :2] + [0.75, 0]) / points[:, 2, None] * 400 + [320, 240]
    second[-12:, 1] += 45
    result = two_view.ransac_fundamental(first, second, threshold_px=0.05, iters=150, seed=7)
    assert result["n_inliers"] == 64
    assert result["inlier_mask"][:64].all()
    assert not result["inlier_mask"][64:].any()


def test_three_view_translation_checks_coplanarity():
    straight = three_view.translation_consistency(
        np.eye(3), [1, 0, 0], np.eye(3), [0, 1, 0], [2, 6, 0])
    skew = three_view.translation_consistency(
        np.eye(3), [1, 0, 0], np.eye(3), [0, 1, 0], [0, 0, 1])
    assert straight == {"ok": True, "residual": 0.0}
    assert skew == {"ok": True, "residual": 1.0}


def test_entity_association_preserves_an_independent_three_view_point():
    cameras = {
        str(i): contracts.camera_from_fov((320, 240), 62, eye)
        for i, eye in enumerate(((-1, 0, 0), (1, 0, 0), (0, 1, 0)))
    }
    point = (0.1, 0.25, 6.0)
    observed = {}
    for name, camera in cameras.items():
        x, y, _ = PinholeCamera.from_p2(camera).project(point)
        observed[name] = [{
            "bbox": [x - 4, y - 4, x + 4, y + 4],
            "category": "red-box-center-small",
            "frame_id": 0, "tick": 0, "source": "synthetic", "confidence": 0.9,
        }]
    result = associate.associate(observed, cameras, merge_dist=0.05)
    assert not result["failed"]
    entity, = result["entities"]
    assert entity["geometry"]["center"] == pytest.approx(point)
    assert entity["evidence"]["verification"] == "strong"
    assert {item["view"] for item in entity["evidence"]["provenance"]} == set(cameras)


def test_pipeline_keeps_prior_separate_from_given_pose_measurements():
    scene = scenes.build_scene(scenes.make_scene("basic", seed=9))
    prior = pipelines.baseline_prior(scene, scene["views"][0]["view_id"])
    measure = pipelines.recon_multiview(scene)
    assert prior["entities"] and measure["entities"]
    assert {e["evidence"]["kind"] for e in prior["entities"]} == {"prior"}
    assert {e["evidence"]["kind"] for e in measure["entities"]} == {"observed"}
    errors = [item["err_raw_m"] for item in measure["triangulation"] if item["ok"]]
    assert errors and max(errors) < 1e-4


def test_worldstate_snapshot_and_similarity_alignment_have_known_values():
    state = worldstate.WorldState(tick=2)
    state.add_camera("cam0", contracts.camera_from_fov((320, 240), 62, (0, 0, 0)))
    ent = state.add("box", (0, 1, 5), (1, 1, 1), kind="prior", prior_source="fixture")
    first = state.to_doc()
    assert first["tick"] == 2
    assert first["hash"] == state.to_doc()["hash"]
    state.remove(ent["eid"])
    assert first["hash"] != state.to_doc()["hash"]

    source = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
    truth = 2.5 * source + [3, -6, 1]
    metrics = eval_recon.alignment_report(source, truth)
    assert metrics["s_used"] == pytest.approx(2.5)
    assert metrics["rmse_m"] < 1e-10


def _camera_doc_with_basis(basis):
    return {
        "schema": contracts.SCHEMA_CAM,
        "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        "extrinsics": {"eye": [0.0, 0.0, 0.0]},
        "pose_source": "given",
        "basis": basis,
    }


@pytest.mark.parametrize(
    "basis",
    [
        np.eye(3).tolist(),
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        np.diag([-1.0, -1.0, 1.0]).tolist(),
    ],
)
def test_validate_camera_accepts_proper_rotation_basis(basis):
    validated = contracts.validate_camera(_camera_doc_with_basis(basis))
    assert np.asarray(validated["basis"]) == pytest.approx(np.asarray(basis))


@pytest.mark.parametrize(
    "basis",
    [
        np.diag([-1.0, 1.0, 1.0]).tolist(),
        np.diag([-1.0, -1.0, -1.0]).tolist(),
    ],
)
def test_validate_camera_rejects_reflection_basis_matrices(basis):
    with pytest.raises(contracts.ContractError, match="basis:"):
        contracts.validate_camera(_camera_doc_with_basis(basis))


def test_validate_camera_rejects_nonfinite_basis_determinant(monkeypatch):
    monkeypatch.setattr(np.linalg, "det", lambda _mat: float("nan"))
    with pytest.raises(contracts.ContractError, match="basis:"):
        contracts.validate_camera(_camera_doc_with_basis(np.eye(3).tolist()))
