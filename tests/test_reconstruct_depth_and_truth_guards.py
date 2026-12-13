"""Native depth lifetime and independent truth checks without model or renderer dependencies."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")

from lingshu.world.reconstruct import depth


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name):
    path = REPO_ROOT / "tools" / "reconstruct" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assets = _load_tool("evaluate_truth_assets")
integration = _load_tool("check_integration")


@pytest.mark.parametrize("mode", ["", "bad", False, []])
def test_invalid_convolution_mode_never_falls_back_or_changes_environment(monkeypatch, mode):
    monkeypatch.setenv("DA_CONV", "direct")
    with pytest.raises(ValueError) as error:
        depth.convolution_mode(mode)
    assert str(error.value) == f"unsupported DA_CONV: {mode!r}"
    with pytest.raises(ValueError, match="unsupported DA_CONV"):
        with depth.depth_convolution(mode):
            pytest.fail("entered context with an invalid convolution mode")
    assert os.environ["DA_CONV"] == "direct"


@pytest.mark.parametrize("value", ["", "bad"])
def test_convolution_environment_is_validated_unless_overridden(monkeypatch, value):
    monkeypatch.setenv("DA_CONV", value)
    with pytest.raises(ValueError, match="unsupported DA_CONV"):
        depth.convolution_mode()
    assert depth.convolution_mode("auto") == "auto"
    with depth.depth_convolution("im2col"):
        assert depth.convolution_mode() == "im2col"
    assert os.environ["DA_CONV"] == value


def test_convolution_default_and_unset_environment(monkeypatch):
    monkeypatch.delenv("DA_CONV", raising=False)
    assert depth.convolution_mode() in {"auto", "direct"}
    with pytest.raises(ValueError, match="unsupported DA_CONV"):
        depth.convolution_mode("")
    with pytest.raises(ValueError, match="unsupported DA_CONV"):
        with depth.depth_convolution(None):
            pytest.fail("None is only valid for mode selection")
    with depth.depth_convolution("winograd"):
        assert os.environ["DA_CONV"] == "winograd"
    assert "DA_CONV" not in os.environ


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_invalid_threads_precede_native_setup(tmp_path, monkeypatch, threads):
    register, loader = Mock(), Mock()
    monkeypatch.setattr(depth, "os", SimpleNamespace(name="nt", add_dll_directory=register))
    monkeypatch.setattr(depth.ctypes, "CDLL", loader)
    with pytest.raises(ValueError, match="threads must be a positive integer"):
        depth.DepthEngine(tmp_path / "adapter.dll", tmp_path / "model", threads=threads)
    register.assert_not_called()
    loader.assert_not_called()


@pytest.fixture
def engine(tmp_path, monkeypatch):
    lib = Mock()
    lib.da_capi_load.return_value = 7
    lib.da_capi_last_error.return_value = b"mock inference failure"
    monkeypatch.setattr(depth.ctypes, "CDLL", Mock(return_value=lib))
    with depth.DepthEngine(tmp_path / "lib" / "adapter.dll", tmp_path / "model") as instance:
        yield instance


def _dense_output(engine, *, shape=(1, 2), missing=None, status=0):
    buffers = [None if i == missing else (ctypes.c_float * 2)(i, i + 0.5) for i in range(3)]

    def infer(ctx, path, height, width, depth_ptr, conf_ptr, sky_ptr, *pose):
        assert ctx == 7
        ctypes.cast(height, ctypes.POINTER(ctypes.c_int))[0] = shape[0]
        ctypes.cast(width, ctypes.POINTER(ctypes.c_int))[0] = shape[1]
        for out, buffer in zip((depth_ptr, conf_ptr, sky_ptr), buffers):
            if buffer is not None:
                ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(buffer)
        if isinstance(status, Exception):
            raise status
        return status

    engine.lib.da_capi_depth_dense.side_effect = infer
    return buffers


def _assert_freed_once(engine, buffers):
    expected = [ctypes.addressof(buffer) for buffer in buffers if buffer is not None]
    freed = [call.args[0].value for call in engine.lib.da_capi_free_floats.call_args_list]
    assert sorted(freed) == sorted(expected)


def test_closed_engine_never_passes_null_context_to_native_code(engine, tmp_path):
    engine.close()
    with pytest.raises(RuntimeError, match="DepthEngine is closed"):
        engine.predict(tmp_path / "view.png")
    engine.lib.da_capi_depth_dense.assert_not_called()


@pytest.mark.parametrize("missing", [None, 0, 1, 2])
def test_native_error_frees_even_partially_populated_buffers(engine, tmp_path, missing):
    buffers = _dense_output(engine, status=1, missing=missing)
    with pytest.raises(RuntimeError, match="mock inference failure"):
        engine.predict(tmp_path / "view.png")
    _assert_freed_once(engine, buffers)


def test_failed_release_still_attempts_remaining_buffers(engine, tmp_path):
    buffers = _dense_output(engine)
    engine.lib.da_capi_free_floats.side_effect = [RuntimeError("release failed"), None, None]
    with pytest.raises(RuntimeError, match="release failed"):
        engine.predict(tmp_path / "view.png")
    _assert_freed_once(engine, buffers)


@pytest.mark.parametrize("stage", ["inference", "error_detail", "copy"])
def test_exceptions_after_native_allocation_free_all_buffers(engine, tmp_path, monkeypatch, stage):
    error = RuntimeError("interrupted")
    if stage == "inference":
        buffers = _dense_output(engine, status=error)
    elif stage == "error_detail":
        buffers = _dense_output(engine, status=1)
        engine.lib.da_capi_last_error.side_effect = error
    else:
        buffers = _dense_output(engine)
        monkeypatch.setattr(np.ctypeslib, "as_array", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match="interrupted"):
        engine.predict(tmp_path / "view.png")
    _assert_freed_once(engine, buffers)


@pytest.mark.parametrize("shape", [(0, 2), (-1, 2), (1, 0), (1, -2), (-1, -2)])
def test_invalid_native_dimensions_fail_before_buffer_read(engine, tmp_path, monkeypatch, shape):
    buffers = _dense_output(engine, shape=shape)
    read = Mock()
    monkeypatch.setattr(np.ctypeslib, "as_array", read)
    with pytest.raises(RuntimeError, match="invalid depth dimensions"):
        engine.predict(tmp_path / "view.png")
    read.assert_not_called()
    _assert_freed_once(engine, buffers)


@pytest.mark.parametrize("missing", [0, 1])
def test_missing_required_buffer_releases_the_others(engine, tmp_path, missing):
    buffers = _dense_output(engine, missing=missing)
    with pytest.raises(RuntimeError, match="depth and confidence"):
        engine.predict(tmp_path / "view.png")
    _assert_freed_once(engine, buffers)


def test_successful_prediction_owns_copies_after_native_release(engine, tmp_path):
    buffers = _dense_output(engine, missing=2)
    result = engine.predict(tmp_path / "view.png", include_pose=False)
    _assert_freed_once(engine, buffers)
    buffers[0][0] = buffers[1][0] = -1
    np.testing.assert_array_equal(result["depth"], [[0, .5]])
    np.testing.assert_array_equal(result["confidence"], [[1, 1.5]])
    assert result["extrinsics"] is result["intrinsics"] is None


def _camera():
    return {"width": 3, "height": 2, "image": "view.png", "depth": "truth/view.npz",
            "intrinsics": np.eye(3).tolist(), "cam_from_world": np.eye(3, 4).tolist()}


@pytest.mark.parametrize("dimension", ["width", "height"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_camera_rays_require_positive_integer_dimensions(dimension, value):
    with pytest.raises(ValueError, match=dimension):
        assets.camera_rays({**_camera(), dimension: value})


@pytest.mark.parametrize(("key", "value"), [
    ("cam_from_world", np.eye(4)),
    ("cam_from_world", [[1, 0, 0, np.nan], [0, 1, 0, 0], [0, 0, 1, 0]]),
    ("cam_from_world", [[1, .2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]),
    ("cam_from_world", [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]),
    ("cam_from_world", np.zeros((3, 4))),
    ("intrinsics", np.eye(3, 4)),
    ("intrinsics", [[1, 0, np.inf], [0, 1, 0], [0, 0, 1]]),
    ("intrinsics", np.diag([0, 1, 1])),
    ("intrinsics", np.diag([-1, 1, 1])),
    ("intrinsics", np.diag([1, 0, 1])),
    ("intrinsics", np.diag([1, -1, 1])),
    ("intrinsics", np.diag([1, 1, 0])),
    ("intrinsics", np.diag([1, 1, 1e-14])),
])
def test_invalid_camera_matrices_raise_value_error(key, value):
    with pytest.raises(ValueError, match=key):
        assets.camera_rays({**_camera(), key: value})


def test_rigid_camera_preserves_forward_depth():
    camera = _camera()
    camera["cam_from_world"] = [[0, -1, 0, 2], [1, 0, 0, -1], [0, 0, 1, -3]]
    rays = assets.camera_rays(camera)
    assert rays.shape == (2, 3, 6)
    np.testing.assert_allclose(rays[0, 0], [1, 2, 3, .5, -.5, 1])


def _write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


@pytest.fixture
def asset_scene(tmp_path, monkeypatch):
    o3d = Mock()
    monkeypatch.setitem(sys.modules, "open3d", o3d)
    cast = o3d.t.geometry.RaycastingScene.return_value.cast_rays
    cast.return_value = {"t_hit": SimpleNamespace(numpy=lambda: np.ones((2, 3)))}
    _write_json(tmp_path / "truth/cameras.json", {"truth_source": "fixture", "cameras": [_camera()]})
    np.savez(tmp_path / "truth/mesh.npz", vertices=np.eye(3), triangles=[[0, 1, 2]])
    return tmp_path / "truth/view.npz", cast


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_validate_scene_checks_threads_before_loading(tmp_path, threads):
    with pytest.raises(ValueError, match="threads"):
        assets.validate_scene(tmp_path, threads)


@pytest.mark.parametrize("record", [{}, {"cameras": []}])
def test_scene_requires_cameras(tmp_path, record):
    _write_json(tmp_path / "truth/cameras.json", record)
    with pytest.raises(ValueError, match="contains no cameras"):
        assets.validate_scene(tmp_path)


def test_scene_checks_camera_dimensions_even_if_shape_compares_equal(asset_scene, tmp_path):
    path, cast = asset_scene
    _write_json(tmp_path / "truth/cameras.json", {"cameras": [{**_camera(), "width": True}]})
    np.savez(path, depth_z=np.ones((2, 1)), mask=np.ones((2, 1)))
    with pytest.raises(ValueError, match="width"):
        assets.validate_scene(tmp_path)
    cast.assert_not_called()


@pytest.mark.parametrize("invalid", [2, -1, .5, np.nan, np.inf, "1"])
def test_nonbinary_masks_are_rejected_before_casting(asset_scene, tmp_path, invalid):
    path, cast = asset_scene
    np.savez(path, depth_z=np.ones((2, 3)), mask=[[0, 1, 1], [0, 1, invalid]])
    with pytest.raises(ValueError, match="binary"):
        assets.validate_scene(tmp_path)
    cast.assert_not_called()


@pytest.mark.parametrize("field", ["depth_z", "mask"])
@pytest.mark.parametrize("shape", [(1, 3), (2, 1), (3,), (2, 3, 1)])
def test_truth_arrays_must_match_camera_even_if_broadcastable(asset_scene, tmp_path, field, shape):
    path, cast = asset_scene
    data = {"depth_z": np.ones((2, 3)), "mask": np.ones((2, 3))}
    data[field] = np.ones(shape)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="height and width"):
        assets.validate_scene(tmp_path)
    cast.assert_not_called()


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.float32])
def test_binary_truth_masks_are_accepted(asset_scene, tmp_path, dtype):
    path, cast = asset_scene
    np.savez(path, depth_z=np.ones((2, 3)), mask=np.ones((2, 3), dtype=dtype))
    result = assets.validate_scene(tmp_path)
    assert result["passed"] and len(result["views"]) == 1
    cast.assert_called_once()


def _suite_args(root, ids):
    _write_json(root / "suite.json", {"scenes": [{"id": cid} for cid in ids]})
    return ["--suite", str(root), "--output", str(root / "result.json")]


@pytest.mark.parametrize(("ids", "flags"), [
    ([], []), (["valid"], ["--cases"]), (["valid"], ["--threads", "0"]),
    (["valid"], ["--cases", "unknown"]), (["valid"], ["--cases", "../escape"]),
    (["valid"], ["--cases", "/abs/path"]),
])
def test_invalid_suite_arguments_fail_closed(tmp_path, ids, flags):
    with pytest.raises(SystemExit) as exc:
        assets.main(_suite_args(tmp_path, ids) + flags)
    assert exc.value.code == 2
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("cid", ["", ".", "..", "../escape", "/abs/path", r"..\escape",
                                 "nested/scene", r"nested\scene", "Q:relative", None])
def test_invalid_suite_id_rejected_even_when_unselected(tmp_path, monkeypatch, cid):
    validate = Mock()
    monkeypatch.setattr(assets, "validate_scene", validate)
    with pytest.raises(SystemExit) as exc:
        assets.main(_suite_args(tmp_path, ["valid", cid]) + ["--cases", "valid"])
    assert exc.value.code == 2
    validate.assert_not_called()


def test_resolved_scene_must_remain_under_suite_root(tmp_path, monkeypatch):
    # Simulate a directory link without requiring symlink privileges on Windows.
    root = tmp_path.resolve()
    resolve = Path.resolve

    def resolve_link(path, *args, **kwargs):
        return root.parent if path == root / "linked" else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_link)
    with pytest.raises(SystemExit) as exc:
        assets.main(_suite_args(root, ["linked"]))
    assert exc.value.code == 2


def test_valid_suite_selection_preserves_fixed_denominator(tmp_path, monkeypatch):
    validate = Mock(return_value={"status": "measured", "passed": True})
    monkeypatch.setattr(assets, "validate_scene", validate)
    args = _suite_args(tmp_path, ["first", "second"])
    assert assets.main(args + ["--cases", "first"]) == 1
    validate.assert_called_once_with(tmp_path.resolve() / "first", 2)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["summary"] == {"measured": 1, "passed": 1, "fixed_denominator": 2}
    assert assets.main(args) == 0


@pytest.fixture
def reconstruction(monkeypatch):
    point = (0., 0., 2.)
    pixel = (1., 1.)
    observation = {"image": "view.png", "pixel_xy": pixel}
    track = {"point3D_id": 1, "xyz": point, "observations": [observation]}
    camera = Mock(width=3, height=2)
    camera.project.return_value = pixel
    camera.camera_depth.return_value = 2.
    camera.unproject.return_value = point
    camera.as_camera3d.return_value.project.return_value = pixel
    camera.to_virtual_pixel.return_value = pixel
    report = {"verification": {"reprojection": {"rmse_px": 0.}, "dense_cross_view_depth_abs_rel": {}},
              "stages": {"fusion": {"mesh_triangles": 1, "mesh_provenance": {}}},
              "timings_seconds": {}, "resource_usage": {"peak_process_tree_rss_mb": 1.}}
    reconstruction = SimpleNamespace(
        cameras={"view.png": camera}, iter_tracks=Mock(return_value=[track]),
        triangulate_track=Mock(return_value=point), report=report, units="relative",
        coordinate_scale=1., manifest=[{}], inferred_images=[], unregistered_images=[],
    )
    model = SimpleNamespace(scene=object(), entities={}, load_reconstruction=Mock(), reconstruction=reconstruction)
    monkeypatch.setattr(integration, "WorldModel", lambda: model)
    return reconstruction


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("stage", ["projected pixel", "sparse reprojection error", "inverse projection error",
                                   "virtual projection error", "sparse reprojection RMSE"])
def test_integration_rejects_nonfinite_arithmetic(tmp_path, reconstruction, stage, value):
    camera = reconstruction.cameras["view.png"]
    if stage == "projected pixel":
        camera.project.return_value = (1., value)
    elif stage == "sparse reprojection error":
        reconstruction.iter_tracks.return_value[0]["observations"][0]["pixel_xy"] = (value, 1.)
    elif stage == "inverse projection error":
        camera.unproject.return_value = (0., value, 2.)
    elif stage == "virtual projection error":
        camera.as_camera3d.return_value.project.return_value = (value, 1.)
    else:
        reconstruction.report["verification"]["reprojection"]["rmse_px"] = value
    with pytest.raises(AssertionError, match=f"{stage} is not finite"):
        integration.check_run(tmp_path)


def test_matching_infinite_rmse_cannot_pass_isclose(tmp_path, reconstruction):
    # A finite residual can overflow when squared.
    reconstruction.iter_tracks.return_value[0]["observations"][0]["pixel_xy"] = (1e200, 1.)
    reconstruction.report["verification"]["reprojection"]["rmse_px"] = float("inf")
    with pytest.raises(AssertionError, match="RMSE is not finite"):
        integration.check_run(tmp_path)


@pytest.mark.parametrize("tracks", [[], [{"xyz": (0., 0., 1.), "observations": []}]])
def test_integration_requires_observations(tmp_path, reconstruction, tracks):
    reconstruction.iter_tracks.return_value = tracks
    with pytest.raises(AssertionError, match="reconstruction has no sparse observations"):
        integration.check_run(tmp_path)


def test_integration_accepts_finite_roundtrip_and_virtual_near_plane(tmp_path, reconstruction):
    assert integration.check_run(tmp_path)["status"] == "passed"
    reconstruction.cameras["view.png"].as_camera3d.return_value.project.return_value = None
    assert integration.check_run(tmp_path)["sparse_observations"] == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_integration_cli_refuses_nonfinite_json(tmp_path, monkeypatch, capsys, value):
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["check_integration", "--run", str(tmp_path), "--output", str(output)])
    monkeypatch.setattr(integration.importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(integration, "check_run", lambda directory: {"timing": value})
    with pytest.raises(ValueError, match="Out of range float"):
        integration.main()
    assert not output.exists()
    assert capsys.readouterr().out == ""


@pytest.fixture
def diagnostics(monkeypatch):
    pytest.importorskip("scipy")
    tool = _load_tool("evaluate_truth_diagnostics")
    evaluator = tool._load_evaluator()
    # Keep the real benchmark fit, pose errors, depth acceptance and mask IoU.
    mesh = SimpleNamespace(vertices=np.eye(3), triangles=np.array([[0, 1, 2]]))
    o3d = SimpleNamespace(io=SimpleNamespace(read_triangle_mesh=lambda path: mesh))
    monkeypatch.setitem(sys.modules, "open3d", o3d)
    raycast = Mock(side_effect=[np.full((2, 3), value, dtype=bool) for value in (False, True, True)])
    evaluator._raycast_mask = raycast
    camera = SimpleNamespace(width=3, height=2, img_from_cam=lambda rays: rays[:, :2])
    evaluator._source_camera_map = Mock(return_value={"0.png": camera})
    monkeypatch.setattr(tool, "_load_evaluator", lambda: evaluator)
    return SimpleNamespace(tool=tool, mesh=mesh, raycast=raycast, source_cameras=evaluator._source_camera_map)


def _diagnostic_inputs(root, source=(-1, 0, 1), truth=(-1, 0, 1)):
    scene, run = root / "scene", root / "run"
    cameras, poses, manifest = [], {}, []
    for i, (predicted_x, truth_x) in enumerate(zip(source, truth)):
        image = f"{i}.png"
        camera = {**_camera(), "image": image, "depth": f"truth/{i}.npz"}
        camera["cam_from_world"][0][3] = -truth_x
        cameras.append(camera)
        poses[image] = {**_camera(), "source_index": i}
        poses[image]["cam_from_world"][0][3] = -predicted_x
        manifest.append({"name": image, "source": image})
    _write_json(scene / "truth/cameras.json", {"cameras": cameras})
    _write_json(run / "02_sparse/poses.json", poses)
    _write_json(run / "00_input/input_manifest.json", manifest)
    _write_json(run / "report.json", {"stages": {
        "alignment": {"external_metric_conversion": {"meters_per_sfm_unit": None}},
        "fusion": {"confidence_percentile": 25},
    }})
    np.savez(scene / "truth/mesh.npz", vertices=np.eye(3))
    for i, camera in enumerate(cameras):
        np.savez(scene / camera["depth"], depth_z=np.ones((2, 3)), mask=np.full((2, 3), i != 1))
    return scene, run


def test_diagnostics_require_matched_registered_poses(tmp_path, diagnostics):
    scene, run = _diagnostic_inputs(tmp_path)
    _write_json(run / "00_input/input_manifest.json", [{"name": "0.png", "source": "unmatched.png"}])
    with pytest.raises(ValueError, match="no matched registered poses"):
        diagnostics.tool.evaluate(scene, run)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("empty_depth_file", [False, True])
def test_diagnostics_empty_masks_and_missing_depth(tmp_path, diagnostics, empty_depth_file):
    scene, run = _diagnostic_inputs(tmp_path)
    if empty_depth_file:
        folder = run / "04_alignment/depth_aligned"
        folder.mkdir(parents=True)
        np.savez(folder / "0.npz", depth=np.empty((0, 0)))
    result = diagnostics.tool.evaluate(scene, run)
    json.dumps(result, allow_nan=False)
    empty_prediction, empty_truth, match = result["silhouette"]
    assert empty_prediction["precision"] == 0.0 and empty_prediction["fn"] == 6
    assert empty_truth["recall"] == 0.0 and empty_truth["fp"] == 6
    assert match["precision"] == match["recall"] == match["iou"] == 1.0
    assert result["primary_center_umeyama_unchanged"]["scale"] == pytest.approx(1.)
    assert result["orientation_gauge_diagnostic_only"]["transform"]["scale"] == pytest.approx(1.)
    assert result["mesh_extent"]["outside_fraction"] == 0.0
    assert result["depth_truncation_diagnostic"]["max_depth_units"] == 1e-4
    assert "minimum" in result["depth_truncation_diagnostic"]["source"]
    assert result["depth_background"] == []
    diagnostics.source_cameras.assert_not_called()


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("collapsed", [False, True])
def test_diagnostics_empty_mesh_and_collapsed_baseline(tmp_path, diagnostics, collapsed):
    centers = (0, 0, 0) if collapsed else (-1, 0, 1)
    scene, run = _diagnostic_inputs(tmp_path, centers, centers)
    diagnostics.mesh.vertices = np.empty((0, 3))
    diagnostics.mesh.triangles = np.empty((0, 3), dtype=np.int32)
    result = diagnostics.tool.evaluate(scene, run)
    json.dumps(result, allow_nan=False)
    extent = result["mesh_extent"]
    assert extent["vertices"] == extent["vertices_outside_gt_box_plus_margin"] == 0
    assert extent["predicted_min"] is extent["predicted_max"] is None
    assert extent["outside_fraction"] == 0.0
    diagnostics.raycast.assert_not_called()
    assert len(result["silhouette"]) == 3
    assert all(row["precision"] == row["recall"] == 0.0 for row in result["silhouette"])
    if collapsed:
        assert result["primary_center_umeyama_unchanged"] is None
        assert result["orientation_gauge_diagnostic_only"]["transform"]["scale"] == 0.0
        singular = result["center_singular_values"]
        for prefix in ("predicted", "truth"):
            assert singular[f"{prefix}_second_over_first"] is None
            assert singular[f"{prefix}_third_over_first"] is None


@pytest.mark.parametrize(("source", "truth"), [
    ((0, 0, 0), (-1, 0, 1)), ((-1, 0, 1), (0, 0, 0)), ((0,), (0,)), ((0, 1), (0, 1)),
])
def test_unobservable_alignment_cannot_score_nonempty_geometry(tmp_path, diagnostics, source, truth):
    scene, run = _diagnostic_inputs(tmp_path, source, truth)
    result = diagnostics.tool.evaluate(scene, run)
    json.dumps(result, allow_nan=False)
    assert result["primary_center_umeyama_unchanged"] is None
    assert result["common_world_rotation_degrees"] is None
    assert result["mesh_extent"]["vertices"] == 3
    assert result["mesh_extent"]["outside_fraction"] is None
    assert result["silhouette"] == []
    diagnostics.raycast.assert_not_called()


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("source", [(.1, .1, .1), (-1e200, 0, 1e200)])
def test_roundoff_or_overflow_cannot_determine_scale(tmp_path, diagnostics, source):
    scene, run = _diagnostic_inputs(tmp_path, source=source)
    result = diagnostics.tool.evaluate(scene, run)
    json.dumps(result, allow_nan=False)
    assert result["primary_center_umeyama_unchanged"] is None
    assert result["orientation_gauge_diagnostic_only"]["transform"]["scale"] == 0.0


def test_nonfinite_mesh_cannot_reach_raycast(tmp_path, diagnostics):
    scene, run = _diagnostic_inputs(tmp_path)
    diagnostics.mesh.vertices[0, 0] = np.nan
    with pytest.raises(ValueError, match="aligned mesh vertices must be finite"):
        diagnostics.tool.evaluate(scene, run)
    diagnostics.raycast.assert_not_called()


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("valid", [False, True])
def test_diagnostics_depth_thresholds_are_finite_or_null(tmp_path, diagnostics, valid):
    scene, run = _diagnostic_inputs(tmp_path)
    folder = run / "04_alignment/depth_aligned"
    folder.mkdir(parents=True)
    np.savez(folder / "0.npz", depth=np.full((2, 3), 2. if valid else np.nan),
             confidence=np.full((2, 3), 1. if valid else np.inf))
    result = diagnostics.tool.evaluate(scene, run)
    json.dumps(result, allow_nan=False)
    assert result["depth_truncation_diagnostic"]["max_depth_units"] == pytest.approx(2.2 if valid else 1e-4)
    row, = result["depth_background"]
    assert row["confidence_cutoff"] == (1. if valid else None)
    assert row["accepted_foreground_samples"] == (6 if valid else 0)


def test_diagnostics_cli_refuses_nonfinite_json(tmp_path, diagnostics, monkeypatch):
    output = tmp_path / "result.json"
    monkeypatch.setattr(diagnostics.tool, "evaluate", lambda *args: {"bad": float("nan")})
    with pytest.raises(ValueError, match="Out of range float"):
        diagnostics.tool.main(["--run", str(tmp_path), "--scene", str(tmp_path), "--output", str(output)])
    assert not output.exists()
