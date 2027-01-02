# -*- coding: utf-8 -*-
"""active_mapping 测试：多步 NBV 主动探索闭环与未知空间收敛。"""
import numpy as np
import pytest

from lingshu.world.recon import distort_render as DR, three_view as T3
from lingshu.world.recon.reconstruct import active_mapping as AM


def _R_from_cam(cam):
    ext = cam["extrinsics"]
    cols = [
        np.asarray(
            DR._rotation_inverse(
                *e, ext["yaw_deg"], ext["pitch_deg"], ext.get("roll_deg", 0.0)
            )
        )
        for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    ]
    return np.column_stack(cols).T


def test_active_exploration_reduces_unknown_and_grows_map():
    sc = DR.make_distorted_scene(
        seed=7, size=(640, 360), f_rel=0.60, k1=0.10, k2=-0.02,
        views=6, scatter=40, big_planes=False,
    )
    all_imgs = [(DR.render_scene(sc, k) * 255).astype(np.uint8) for k in range(6)]
    h, w = all_imgs[0].shape[:2]
    f = sc["f"]
    K = T3.intrinsics(f, w, h)

    def und(p):
        xn, yn = DR.undistort_to_normalized(
            p[:, 0], p[:, 1], f, w / 2.0, h / 2.0, sc["k1"], sc["k2"]
        )
        return np.column_stack([f * xn + w / 2.0, h / 2.0 - f * yn])

    # 将视图 0, 1 相对位姿定为参考尺度，构造候选视角 3, 4, 5（在初始相机系下）
    Rc = [_R_from_cam(v["camera"]) for v in sc["views"]]
    eyes = [np.asarray(v["camera"]["extrinsics"]["eye"], float) for v in sc["views"]]
    R0 = Rc[0]
    b01 = float(np.linalg.norm(eyes[1] - eyes[0]))
    cand_indices = [3, 4, 5]
    cand_poses = []
    for vi in cand_indices:
        Ri = Rc[vi] @ R0.T
        ti = -Ri @ ((eyes[vi] - eyes[0]) / max(b01, 1e-9))
        cand_poses.append((Ri, ti))

    res = AM.run_active_exploration(
        all_imgs[:3],
        cand_poses,
        observe_fn=lambda idx: all_imgs[cand_indices[idx]],
        K=K,
        undistort_fn=und,
        image_size=(w, h),
        max_steps=2,
        voxel_resolution=16,
        seed=0,
    )
    assert res["ok"], res.get("reason")
    assert len(res["history"]) == 3
    # 探索后未知空间占比下降（或自由空间增加），3D 地标点显著增长
    assert res["unknown_after"] <= res["unknown_before"]
    assert res["points_after"] > res["points_before"]


def test_active_mapping_validates_inputs():
    with pytest.raises(AM.ActiveMappingError):
        AM.run_active_exploration([np.zeros((16, 16, 3), np.uint8)] * 2, [(np.eye(3), np.zeros(3))], lambda i: None, np.eye(3))


def test_routed_capture_registers_at_the_requested_camera_position():
    scene = DR.make_distorted_scene(seed=7, size=(640, 360), f_rel=0.60, k1=0.10, k2=-0.02,
                                    views=6, scatter=40, big_planes=False)
    w, h = scene["size"]
    f = scene["f"]
    K = T3.intrinsics(f, w, h)
    cameras = [view["camera"] for view in scene["views"][:3]]
    for i, camera in enumerate(cameras):
        camera["extrinsics"].update(yaw_deg=(i - 1) * 5, pitch_deg=(i - 1) * 2)
    images = [(DR.render_scene(scene, i) * 255).astype(np.uint8) for i in range(3)]

    def undistort(pixels):
        x, y = DR.undistort_to_normalized(pixels[:, 0], pixels[:, 1], f, w/2, h/2,
                                          scene["k1"], scene["k2"])
        return np.column_stack([f*x + w/2, h/2 - f*y])

    # Express the rendered camera centers in the first camera's unit-baseline frame.
    eyes = np.array([c["extrinsics"]["eye"] for c in cameras])
    baseline = np.linalg.norm(eyes[1] - eyes[0])
    r0, r2 = _R_from_cam(cameras[0]), _R_from_cam(cameras[2])
    start = r0 @ (eyes[2] - eyes[0]) / baseline
    eye = eyes[2] + r2.T @ np.array([-0.25, 0, 0])
    ext = cameras[2]["extrinsics"]
    camera = DR.camera_doc(eye, ext["yaw_deg"] + 6, ext["pitch_deg"], f, (w, h),
                           k1=scene["k1"], k2=scene["k2"])
    rotation = _R_from_cam(camera) @ r0.T
    goal = r0 @ (eye - eyes[0]) / baseline
    events = []

    def move(route):
        np.testing.assert_allclose(route[0], start)
        np.testing.assert_allclose(route[-1], goal)
        events.append("move")
        return True

    def capture(index):
        assert index == 0 and events == ["move"]
        events.append("capture")
        scene["views"].append({"camera": camera})
        return (DR.render_scene(scene, len(scene["views"]) - 1) * 255).astype(np.uint8)

    result = AM.run_active_exploration(images, [(rotation, -rotation @ goal)], capture, K,
                                       undistort_fn=undistort, start_world=start, move_fn=move, max_steps=1)
    assert result["ok"], result.get("reason")
    first, last = result["history"]
    assert events == ["move", "capture"] and first["movement"] == "confirmed"
    assert first["nbv_gain"] > 0 and first["view_registered"]
    assert result["engine"].last_sfm["registered_views"] == [0, 1, 2, 3]
    assert np.linalg.norm(np.asarray(first["registered_center"]) - goal) < 0.1
    assert last["n_points"] > first["n_points"]



@pytest.mark.parametrize("max_steps", [0, 1])
def test_mapping_requires_visibility_before_reporting_success_or_observing(monkeypatch, max_steps):
    class SparseOnlyEngine(AM.WorldReconEngine):
        def ingest_sequence(self, *args, **kwargs):
            return {"ok": True, "sfm": {"n_points": 20}, "n_entities": 0, "visibility": None}

    def unexpected_observation(index):
        pytest.fail("A new observation requires a valid visibility grid")

    monkeypatch.setattr(AM, "WorldReconEngine", SparseOnlyEngine)
    images = [np.zeros((16, 16, 3), dtype=np.uint8)] * 3
    poses = [(np.eye(3), np.zeros(3))]
    result = AM.run_active_exploration(
        images, poses, unexpected_observation, np.eye(3), max_steps=max_steps,
    )

    assert result["ok"] is False
    assert result["history"] == []
    assert result["reason"]


@pytest.fixture
def divided_map(monkeypatch):
    from lingshu.world.recon.reconstruct.visibility import FREE, OCCUPIED, UNKNOWN

    class MappedRoom(AM.WorldReconEngine):
        def recommend_next_view(self, candidate_poses, *args, **kwargs):
            result = super().recommend_next_view(candidate_poses, *args, **kwargs)
            if result["ok"]:
                self.capture_pose = candidate_poses[result["best_index"]]
            return result

        def ingest_sequence(self, images, K, **options):
            grid = np.full((17, 9, 13), FREE, dtype=np.int8)
            grid[8, :, :] = OCCUPIED
            grid[10:, :, 5:] = UNKNOWN
            grid[1:4, :, 6:8] = UNKNOWN
            self.last_visibility = {"grid": grid}
            self.last_voxels = {"bounds": ((0, 0, 0), (16, 8, 12)), "voxel_size": np.ones(3)}
            if len(images) > 3:
                self.last_sfm = {"poses": {len(images) - 1: self.capture_pose}}
            return {"ok": True, "sfm": {"registered_views": list(range(len(images))), "n_points": 15},
                    "n_entities": 1, "visibility": {"unknown_frac": float((grid == UNKNOWN).mean())}}

    monkeypatch.setattr(AM, "WorldReconEngine", MappedRoom)
    images = [np.zeros((64, 64, 3), dtype=np.uint8)] * 3
    poses = [(np.eye(3), -np.array([x, 4., 2.])) for x in (12, 3, 4)]
    K = np.array([[45., 0, 32], [0, 45., 32], [0, 0, 1.]])
    return images, poses, K


def test_external_grid_selects_the_same_reachable_pose_and_rejects_unknown_start(divided_map):
    images, poses, K = divided_map
    engine = AM.WorldReconEngine()
    engine.ingest_sequence(images, K)
    grid = engine.last_visibility["grid"]
    bounds = engine.last_voxels["bounds"]
    start = [2.2, 4., 1.5]
    expected = engine.recommend_next_view(poses, K, (64, 64), start_world=start)
    result = engine.recommend_view_from_grid(grid, bounds, poses, K, (64, 64), start_world=start)
    assert result == expected
    assert result["best_index"] == 2 and result["waypoints"][0] == start
    assert all(point[0] < 7 for point in result["waypoints"])
    rejected = engine.recommend_view_from_grid(grid, bounds, poses, K, (64, 64), start_world=[2., 4., 7.])
    assert not rejected["ok"] and rejected["reason"] == "no_reachable_view"


def test_exploration_moves_to_the_highest_gain_reachable_view(divided_map):
    images, poses, K = divided_map
    observed = []
    def observe(index):
        observed.append(index)
        return images[0]

    offline = AM.run_active_exploration(images, poses, observe, K, max_steps=1)
    assert observed == [0] and offline["history"][0]["nbv_gain"] == 84
    observed.clear()
    starts = []
    def move(points):
        starts.append(points[0])
        assert all(p[0] < 7 for p in points)
        assert len(starts) == len(observed) + 1
        return True

    result = AM.run_active_exploration(images, poses, observe, K, max_steps=2,
                                       start_world=[2.2, 4., 1.5], move_fn=move)
    assert result["ok"] and observed == [2, 1]
    assert starts == [(2.2, 4., 1.5), (4., 4., 2.)]
    assert [r["nbv_gain"] for r in result["history"][:2]] == [16, 12]
    assert all(r["movement"] == "confirmed" for r in result["history"][:2])


@pytest.mark.parametrize("receipt", [False, None, {"ok": False}])
def test_unconfirmed_movement_does_not_request_an_image(divided_map, receipt):
    images, poses, K = divided_map
    result = AM.run_active_exploration(images, poses, lambda i: pytest.fail("unexpected image"), K,
                                       start_world=[2, 4, 2], move_fn=lambda waypoints: receipt)
    assert not result["ok"] and result["reason"] == "movement_unconfirmed"
    assert result["history"][-1]["movement"] == "unconfirmed"


def test_no_route_or_no_gain_stops_before_observing(divided_map):
    images, poses, K = divided_map
    def unexpected(*args):
        pytest.fail("there is no informative reachable candidate")

    result = AM.run_active_exploration(images, poses[:1], unexpected, K, start_world=[2, 4, 2],
                                       move_fn=unexpected)
    assert not result["ok"] and result["reason"] == "no_reachable_view"
    assert result["history"][0]["chosen_cand"] is None

    engine = AM.WorldReconEngine()
    engine.ingest_sequence(images, K)
    engine.last_visibility["grid"].fill(0)
    rec = engine.recommend_next_view(poses, K, (64, 64), start_world=[2, 4, 2])
    assert rec["best_index"] is None and rec["reason"] == "no_information_gain"


def test_missing_navigation_reference_stops_before_observing(divided_map, monkeypatch):
    images, poses, K = divided_map
    original = AM.WorldReconEngine.ingest_sequence
    def shifted_map(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        out["sfm"]["registered_views"] = [1, 2, 3]
        return out

    monkeypatch.setattr(AM.WorldReconEngine, "ingest_sequence", shifted_map)
    result = AM.run_active_exploration(images, poses, lambda i: pytest.fail("unexpected image"), K,
                                       start_world=[2, 4, 2])
    assert not result["ok"] and result["reason"] == "navigation_reference_unavailable"


def test_acquired_but_unregistered_view_does_not_advance_exploration(divided_map, monkeypatch):
    images, poses, K = divided_map
    original = AM.WorldReconEngine.ingest_sequence
    def partial_map(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        out["sfm"]["registered_views"] = [0, 1, 2]
        return out

    monkeypatch.setattr(AM.WorldReconEngine, "ingest_sequence", partial_map)
    requests = []
    def capture(index):
        requests.append(index)
        return images[0]

    result = AM.run_active_exploration(images, poses, capture, K, max_steps=2,
                                       start_world=[2, 4, 2], move_fn=lambda route: True)
    assert not result["ok"] and result["reason"] == "view_unregistered"
    assert requests == [2] and result["history"][0]["view_registered"] is False
    assert result["history"][0]["movement"] == "confirmed"


def test_registered_view_at_wrong_position_stops_before_next_move(divided_map, monkeypatch):
    images, poses, K = divided_map
    original = AM.WorldReconEngine.ingest_sequence

    def misplaced(self, images, *args, **kwargs):
        out = original(self, images, *args, **kwargs)
        if len(images) > 3:
            self.last_sfm["poses"][len(images) - 1] = (np.eye(3), -np.array([1., 4., 2.]))
        return out

    monkeypatch.setattr(AM.WorldReconEngine, "ingest_sequence", misplaced)
    moves = []

    def move(route):
        moves.append(route)
        return True

    result = AM.run_active_exploration(images, poses, lambda i: images[0], K,
                                       start_world=[2, 4, 2], move_fn=move, max_steps=2)
    assert not result["ok"] and result["reason"] == "view_position_mismatch"
    first = result["history"][0]
    assert len(moves) == 1 and first["view_registered"] and first["position_error"] == 3


def test_boundary_candidate_is_filtered_before_movement(divided_map, monkeypatch):
    from lingshu.world.recon.reconstruct.visibility import UNKNOWN

    images, _, K = divided_map
    engine_type = AM.WorldReconEngine
    native_ingest = engine_type.ingest_sequence

    def ingest(self, *args, **kwargs):
        report = native_ingest(self, *args, **kwargs)
        self.last_visibility["grid"][5:7, :, 6:8] = UNKNOWN
        return report

    monkeypatch.setattr(engine_type, "ingest_sequence", ingest)
    # The wall at x=8 is inflated through x=7. x=6.5 touches x=7
    # even though nearest-index rounding maps it to the free cell at x=6.
    boundary = (np.eye(3), -np.array([6.5, 4., 2.]))
    calls = []
    result = AM.run_active_exploration(
        images, [boundary], lambda index: calls.append(("capture", index)), K,
        start_world=(2, 4, 2), move_fn=lambda route: calls.append(("move", route)) or True,
    )
    assert not result["ok"] and result["reason"] == "no_reachable_view"
    assert not calls
