"""Regression and end-to-end verification tests for world_video world-model upgrades.

Covers:
1. Upgraded VideoWorld physics dynamics (kinematic / damped / Bayesian ensemble) and bounded latent occlusion rollout.
2. Pure-CPU uncalibrated pseudo-3D depth cues, perspective looming, and front/back occlusion ordering.
3. Multi-ROI native tracking with deterministic IDs, pairwise interaction/occlusion detection, simulate(), and bit-exact pause/resume.
4. Closed-loop Perception -> World Prediction -> SpacetimeMemoryEngine verification -> Memory-calibrated cold-start policy.
"""

import json
import math
import sqlite3
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lingshu.core.core import SpacetimeMemoryEngine
from lingshu.world_video import session
from lingshu.world_video.__main__ import main
from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.geometry import center


def _rows(db: Path):
    with sqlite3.connect(db) as con:
        return list(con.execute("SELECT n, record FROM frames ORDER BY n"))


def _make_two_target_video(path: Path, frames: int = 32):
    import cv2

    rng = np.random.default_rng(20261207)
    w, h = 192, 144
    bg = np.full((h, w, 3), (45, 52, 58), dtype=np.uint8)
    tex_a = cv2.resize(
        rng.integers(30, 245, (6, 6, 3), dtype=np.uint8),
        (24, 24),
        interpolation=cv2.INTER_NEAREST,
    )
    tex_b = cv2.resize(
        rng.integers(30, 245, (6, 6, 3), dtype=np.uint8),
        (24, 24),
        interpolation=cv2.INTER_NEAREST,
    )
    # Give distinct tint so appearance is unmistakable
    tex_a[:, :, 2] = np.clip(tex_a[:, :, 2].astype(np.int32) + 80, 0, 255).astype(np.uint8)
    tex_b[:, :, 0] = np.clip(tex_b[:, :, 0].astype(np.int32) + 80, 0, 255).astype(np.uint8)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (w, h))
    assert writer.isOpened()
    try:
        for n in range(frames):
            img = bg.copy()
            # Target A moves rightward in lower foreground (closer on ground plane)
            xa = 24 + 3 * n
            ya = 78
            # Target B moves leftward in upper background (farther on ground plane)
            xb = 140 - 3 * n
            yb = 56
            if 0 <= xb and xb + 24 <= w:
                img[yb : yb + 24, xb : xb + 24] = tex_b
            if 0 <= xa and xa + 24 <= w:
                img[ya : ya + 24, xa : xa + 24] = tex_a
            writer.write(img)
    finally:
        writer.release()
    return [24, 78, 24, 24], [140, 56, 24, 24]


def test_physics_kinematic_and_ensemble_beat_hold_on_curved_and_braking_motion():
    world = VideoWorld(320, 240)
    # Stop-and-go accelerating / braking trajectory
    x, v = 30.0, 0.0
    errs, hold_errs, modes = [], [], set()
    for n in range(45):
        if n < 15:
            v += 0.6
        elif n < 25:
            v *= 0.72
        elif n < 32:
            v = 0.0
        else:
            v -= 0.5
        x = max(10.0, min(280.0, x + v))
        rec = world.step(n, n / 30.0, [dict(label="person", box=[x, 100, 18, 32], score=0.95)])
        obj = rec["objects"][0]
        modes.add(obj["mode"])
        if obj["verified"] is not None:
            errs.append(obj["verified"]["error_px"])
            hold_errs.append(obj["verified"]["hold_error_px"])
    mean_err = sum(errs) / len(errs)
    mean_hold = sum(hold_errs) / len(hold_errs)
    assert mean_err < 0.25 * mean_hold
    assert "kinematic" in modes or "ensemble" in modes


def test_object_permanence_latent_rollout_never_fabricates_observations_and_attributes_occlusion():
    world = VideoWorld(240, 160)
    # Track A (front, lower ground contact) moves right; Track B (back, higher) moves left into A then disappears.
    for n in range(5):
        dets = [
            dict(label="person", box=[40 + 4 * n, 84, 28, 44], score=0.95, template_id="T00001"),
            dict(label="person", box=[92 - 4 * n, 60, 26, 40], score=0.90, template_id="T00002"),
        ]
        rec = world.step(n, n / 10.0, dets)

    # Frame 5: overlap with T00001 clearly in front (lower bottom edge + T00002 score drops)
    ov_rec = world.step(
        5,
        0.5,
        [
            dict(label="person", box=[60, 84, 28, 44], score=0.95, template_id="T00001"),
            dict(label="person", box=[68, 60, 26, 40], score=0.55, template_id="T00002"),
        ],
    )
    ov_inter = [it for it in ov_rec["interactions"] if it["relation"] == "overlapping"]
    assert len(ov_inter) == 1
    assert ov_inter[0]["front_id"] == "T00001"
    assert ov_inter[0]["back_id"] == "T00002"
    assert ov_inter[0]["calibrated"] is False
    assert "ground_contact" in ov_inter[0]["depth_cues"]
    assert "appearance_retention" in ov_inter[0]["depth_cues"]

    # Frames 6..8: T00002 disappears behind T00001. Must NEVER appear in `objects`!
    radii = []
    for n in (6, 7, 8):
        gap_rec = world.step(
            n,
            n / 10.0,
            [dict(label="person", box=[60 + 4 * (n - 5), 84, 28, 44], score=0.95, template_id="T00001")],
        )
        assert [o["id"] for o in gap_rec["objects"]] == ["T00001"]
        assert gap_rec["unseen"] == ["T00002"]
        lat = gap_rec["latent"]["T00002"]
        assert lat["observed"] is False
        assert lat["gap_frames"] == n - 5
        assert lat["occluded_by"] == "T00001"
        radii.append(lat["radius_px"])
        assert any(
            it["relation"] == "occluding" and it["front_id"] == "T00001" and it["back_id"] == "T00002"
            for it in gap_rec["interactions"]
        )
    assert radii[0] < radii[1] < radii[2]

    # Legacy checkpoint restore compatibility (missing new optional fields)
    legacy_state = {
        "next_id": world.next_id,
        "tracks": {
            "T00001": {
                "label": "person",
                "path": world.tracks["T00001"]["path"],
                "box": world.tracks["T00001"]["box"],
                "forecast": world.tracks["T00001"]["forecast"],
                "proposals": world.tracks["T00001"]["proposals"],
                "mode": world.tracks["T00001"]["mode"],
                "radius": world.tracks["T00001"]["radius"],
                "errors": world.tracks["T00001"]["errors"],
                "residuals": world.tracks["T00001"]["residuals"],
            }
        },
    }
    restored = VideoWorld(240, 160, legacy_state)
    res_rec = restored.step(
        9, 0.9, [dict(label="person", box=[76, 84, 28, 44], score=0.95, template_id="T00001")]
    )
    assert res_rec["objects"][0]["depth"]["calibrated"] is False


def test_pseudo_3d_depth_looming_trends():
    world = VideoWorld(200, 150)
    # Object approaching camera (box grows + bottom moves down)
    for n in range(6):
        side = 16 + 4 * n
        rec = world.step(n, n / 10.0, [dict(label="car", box=[80, 40 + 4 * n, side, side], score=0.9)])
    d_app = rec["objects"][0]["depth"]
    assert d_app["calibrated"] is False
    assert d_app["looming_rate"] > 0.025
    assert d_app["depth_trend"] == "approaching"
    assert d_app["scale_ratio"] > 1.5

    # Object receding from camera (box shrinks)
    world2 = VideoWorld(200, 150)
    for n in range(6):
        side = 44 - 4 * n
        rec2 = world2.step(n, n / 10.0, [dict(label="car", box=[80, 70 - 3 * n, side, side], score=0.9)])
    d_rec = rec2["objects"][0]["depth"]
    assert d_rec["looming_rate"] < -0.025
    assert d_rec["depth_trend"] == "receding"
    assert d_rec["scale_ratio"] < 0.7


def test_multi_roi_native_tracking_simulate_and_bit_exact_resume(tmp_path):
    pytest.importorskip("cv2")
    video = tmp_path / "two_targets.avi"
    roi_a, roi_b = _make_two_target_video(video, frames=26)
    whole = tmp_path / "whole.sqlite"
    resumed = tmp_path / "resumed.sqlite"

    info_whole = session.analyze(video, whole, "native-verified", [roi_a, roi_b])
    assert info_whole["complete"] and info_whole["roi"] == [roi_a, roi_b]

    paused = session.analyze(video, resumed, "native-verified", [roi_a, roi_b], limit=13)
    assert not paused["complete"] and paused["last_frame"] == 12
    info_res = session.analyze(video, resumed, "native-verified", [roi_a, roi_b])
    assert info_res["complete"]
    assert _rows(whole) == _rows(resumed)

    # Verify both deterministic tracks exist and simulate() works natively!
    f0 = session.get_frame(whole, 0)
    assert [o["id"] for o in f0["objects"]] == ["T00001", "T00002"]
    # Find a frame with both targets observed and run counterfactual relation simulation
    sim_frame = None
    saw_interaction = False
    for n in range(1, 26):
        rec = session.get_frame(whole, n)
        if len(rec["objects"]) == 2 and sim_frame is None and n >= 5:
            sim_frame = n
        if rec.get("interactions"):
            saw_interaction = True
    assert sim_frame is not None
    assert saw_interaction
    sim = session.simulate(whole, sim_frame, "T00001", "T00002", "seek", horizon=4)
    assert sim["verification"] == "unverified" and sim["committed"] is False
    assert sim["baseline_xy"] != sim["alternative_xy"]

    # CLI multi-ROI analyze + resume round-trip
    cli_db = tmp_path / "cli_multi.sqlite"
    argv = [
        "analyze", str(video), str(cli_db),
        "--mode", "native-verified",
        "--roi", *(str(v) for v in roi_a),
        "--roi", *(str(v) for v in roi_b),
        "--limit", "6",
    ]
    assert main(argv) == 0
    assert main(["resume", str(cli_db), "--source", str(video)]) == 0
    assert _rows(cli_db) == _rows(whole)


def test_closed_loop_memory_sync_and_cold_start_calibration(tmp_path):
    pytest.importorskip("cv2")
    import cv2

    # Build a crisp constant-velocity video so Episode 1 learns strong motion calibration
    # and Episode 2 benefits measurably from memory-calibrated cold-start priors!
    def build_moving_clip(dest: Path, start_x: int, dx: int, frames: int = 20):
        w, h = 192, 128
        writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"MJPG"), 12, (w, h))
        assert writer.isOpened()
        try:
            for n in range(frames):
                img = np.full((h, w, 3), 255, dtype=np.uint8)
                cx = start_x + dx * n
                cv2.circle(img, (cx, 64), 14, (20, 20, 220), -1)
                writer.write(img)
        finally:
            writer.release()

    ep1_vid = tmp_path / "ep1.avi"
    ep2_vid = tmp_path / "ep2.avi"
    build_moving_clip(ep1_vid, start_x=28, dx=6, frames=20)
    build_moving_clip(ep2_vid, start_x=24, dx=7, frames=14)

    ep1_db = tmp_path / "ep1.sqlite"
    mem_db = tmp_path / "brain_mem.sqlite"
    assert session.analyze(ep1_vid, ep1_db, "shapes")["complete"]

    # 1. Sync Episode 1 verified residuals into SpacetimeMemoryEngine (both direct + idempotent re-sync)
    mem = SpacetimeMemoryEngine(str(mem_db))
    try:
        receipt1 = session.sync_memory(ep1_db, mem)
        assert not receipt1["skipped_duplicate"]
        assert receipt1["calibration_node_id"]
        assert receipt1["info_gap_recorded"] is not None
        assert receipt1["recommended_mode"] != "hold"
        assert len(mem._gap_history) >= 1

        # Re-syncing exact same snapshot must be idempotent
        receipt_dup = session.sync_memory(ep1_db, mem)
        assert receipt_dup["skipped_duplicate"] is True

        priors = session.load_memory_priors(mem, mode="shapes")
        assert priors is not None
        assert priors["sessions_used"] == 1
        assert priors["recommended_mode"] != "hold"
    finally:
        mem.close()

    # 2. Compare Episode 2 cold-start (frames 0..4) WITHOUT memory vs WITH memory priors!
    ep2_cold = tmp_path / "ep2_cold.sqlite"
    ep2_warm = tmp_path / "ep2_warm.sqlite"
    ep2_warm_res = tmp_path / "ep2_warm_res.sqlite"
    assert session.analyze(ep2_vid, ep2_cold, "shapes")["complete"]
    assert session.analyze(ep2_vid, ep2_warm, "shapes", memory=mem_db)["complete"]

    # Verify pause/resume preserves priors bit-exact!
    assert not session.analyze(ep2_vid, ep2_warm_res, "shapes", memory=mem_db, limit=5)["complete"]
    assert main(["resume", str(ep2_warm_res), "--source", str(ep2_vid)]) == 0
    assert _rows(ep2_warm) == _rows(ep2_warm_res)

    fc_cold = session.review_forecasts(ep2_cold, start=0, end=4)["overall"]
    fc_warm = session.review_forecasts(ep2_warm, start=0, end=4)["overall"]
    assert fc_warm["verified"] == fc_cold["verified"] == 5
    # Memory-calibrated Episode 2 must strictly reduce cold-start forecast pixel error!
    assert fc_warm["mean_error"] < fc_cold["mean_error"]

    # 3. Verify CLI `sync-memory` and `--memory` flags
    cli_mem = tmp_path / "cli_mem.sqlite"
    assert main(["sync-memory", str(ep1_db), str(cli_mem)]) == 0
    cli_ep2 = tmp_path / "cli_ep2.sqlite"
    assert main(["analyze", str(ep2_vid), str(cli_ep2), "--mode", "shapes", "--memory", str(cli_mem)]) == 0
    assert _rows(cli_ep2) == _rows(ep2_warm)



def test_memory_sync_distinguishes_rois_but_deduplicates_session_copy(tmp_path):
    from contextlib import closing

    pytest.importorskip("cv2")
    video = tmp_path / "targets.avi"
    a, b = _make_two_target_video(video, frames=26)
    db_a, db_b, copy_a = (tmp_path / name for name in ("a.sqlite", "b.sqlite", "copy.sqlite"))
    first, second = (session.analyze(video, db, "native-verified", roi)
                     for db, roi in ((db_a, a), (db_b, b)))
    assert first["complete"] and second["complete"]
    assert first["sha256"] == second["sha256"] and first["last_frame"] == second["last_frame"] == 25
    assert first["roi"] != second["roi"]
    with closing(session.connect(db_a, True)) as source, closing(sqlite3.connect(copy_a)) as dest:
        source.backup(dest)

    memory = SpacetimeMemoryEngine(str(tmp_path / "memory.sqlite"))
    try:
        original = session.sync_memory(db_a, memory)
        again = session.sync_memory(copy_a, memory)
        other_roi = session.sync_memory(db_b, memory)
        assert not original["skipped_duplicate"]
        assert again["skipped_duplicate"]
        assert again["calibration_node_id"] == original["calibration_node_id"]
        assert not other_roi["skipped_duplicate"]
        assert other_roi["session_key"] != original["session_key"]
        assert len(memory.store.get_nodes_by_tag("forecast_calibration", limit=10)) == 2
    finally:
        memory.close()



def test_memory_sync_reads_one_committed_snapshot_during_resume(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    video = tmp_path / "resume-during-sync.avi"
    roi, _ = _make_two_target_video(video, frames=26)
    db = tmp_path / "session.sqlite"
    paused = session.analyze(video, db, "native-verified", roi, limit=7)
    assert paused["last_frame"] == 6 and not paused["complete"]
    assert session.review_forecasts(db)["overall"]["verified"] == 6
    original = session._session_info
    resumed = False

    def read_then_resume(con):
        nonlocal resumed
        info = original(con)
        if not resumed:
            resumed = True
            assert info["last_frame"] == 6
            assert session.analyze(video, db, "native-verified", roi)["complete"]
        return info

    memory = SpacetimeMemoryEngine(str(tmp_path / "memory.sqlite"))
    try:
        monkeypatch.setattr(session, "_session_info", read_then_resume)
        first = session.sync_memory(db, memory)
        nodes = memory.store.get_nodes_by_tag(first["session_key"], limit=10)
        calibration = next(n.spatial_coordinates for n in nodes if "forecast_calibration" in n.tags)
        assert resumed and session.session_info(db)["last_frame"] == 25
        assert (calibration["frames"], calibration["verified"]) == (7, 6)
        assert calibration["mean_error_px"] is not None
        second = session.sync_memory(db, memory)
        assert second["session_key"] != first["session_key"] and not second["skipped_duplicate"]
        assert len(memory.store.get_nodes_by_tag("forecast_calibration", limit=10)) == 2
    finally:
        memory.close()


def _make_textured_canvas(seed=20261208, h=300, w=560):
    import cv2

    rng = np.random.default_rng(seed)
    canvas = rng.integers(35, 220, (h, w, 3), dtype=np.uint8)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    for _ in range(160):
        cx, cy = int(rng.integers(16, w - 16)), int(rng.integers(16, h - 16))
        rad = int(rng.integers(4, 13))
        col = tuple(int(v) for v in rng.integers(10, 245, 3))
        cv2.circle(canvas, (cx, cy), rad, col, -1)
    return canvas


def test_camera_egomotion_estimator_accuracy_masking_and_fail_closed_checkpoint():
    import cv2
    from lingshu.world_video.perception import CameraMotionEstimator

    canvas = _make_textured_canvas(seed=101, h=260, w=420)
    f0 = canvas[40:220, 40:280].copy()
    # Shift camera window right by +10 px, down by +6 px -> background moves (-10, -6) px in image space
    f1 = canvas[46:226, 50:290].copy()
    # Paint a large fast-moving foreground object moving in the opposite direction to test exclude_boxes
    fg_box = [70, 50, 72, 72]
    f0[50:122, 70:142] = np.flip(f0[50:122, 70:142], axis=1)
    f1[50:122, 120:192] = f0[50:122, 70:142]

    est = CameraMotionEstimator()
    m0 = est.update(f0)
    assert m0["valid"] is False
    saved = json.loads(json.dumps(est.state()))
    restored = CameraMotionEstimator(saved)

    m1 = est.update(f1, exclude_boxes=[fg_box])
    m1_res = restored.update(f1, exclude_boxes=[fg_box])
    assert m1 == m1_res
    assert m1["valid"] is True and m1["inliers"] >= 8
    assert abs(m1["dx"] - (-10.0)) < 0.75
    assert abs(m1["dy"] - (-6.0)) < 0.75
    assert abs(m1["scale"] - 1.0) < 0.02

    # Solid featureless frame fails closed to valid=False
    blank = np.full_like(f0, 120)
    est_blank = CameraMotionEstimator()
    est_blank.update(blank)
    assert est_blank.update(blank)["valid"] is False

    # Corrupt checkpoints must fail closed
    for bad in (
        "not-a-dict",
        {"shape": [0, 10], "frame_size": [240, 180], "gray": saved["gray"]},
        {"shape": [10, 10], "frame_size": [240, 180], "gray": "!!!invalid!!!"},
        {"shape": [10, 10], "frame_size": [240, 180], "gray": saved["gray"]},
    ):
        with pytest.raises(ValueError):
            CameraMotionEstimator(bad)


def test_camera_egomotion_improves_panning_forecasts_and_latent_occlusion_rollout():
    pytest.importorskip("cv2")
    from lingshu.world_video.perception import CameraMotionEstimator

    canvas = _make_textured_canvas(seed=202, h=300, w=620)
    w_v, h_v = 240, 180
    cam_xs = []
    ox = 20.0
    for n in range(34):
        cam_xs.append(ox)
        ox += 6.0 + 3.5 * math.sin(n * 0.28)

    est = CameraMotionEstimator()
    w_no_ego = VideoWorld(w_v, h_v)
    w_ego = VideoWorld(w_v, h_v)
    errs_no, errs_ego = [], []
    lat_no, lat_ego = [], []
    ego_modes = set()

    for n, x_cam in enumerate(cam_xs):
        ix = int(round(x_cam))
        frame = canvas[50 : 50 + h_v, ix : ix + w_v].copy()
        sx = 250.0 - float(ix)
        dets = (
            []
            if 18 <= n <= 22
            else [{"label": "car", "box": [sx - 12, 78, 24, 24], "score": 0.95}]
        )
        cm = est.update(frame, exclude_boxes=[d["box"] for d in dets])
        r0 = w_no_ego.step(n, n / 25.0, dets)
        r1 = w_ego.step(n, n / 25.0, dets, camera_motion=cm)
        if r1["objects"]:
            ego_modes.add(r1["objects"][0]["mode"])
            if r1["objects"][0]["verified"] is not None:
                errs_no.append(r0["objects"][0]["verified"]["error_px"])
                errs_ego.append(r1["objects"][0]["verified"]["error_px"])
        if 18 <= n <= 22:
            assert r1["objects"] == []
            lat = r1["latent"]["T00001"]
            assert lat["observed"] is False and lat["ego_compensated"] is True
            lat_no.append(math.dist(r0["latent"]["T00001"]["expected_xy"], [sx, 90.0]))
            lat_ego.append(math.dist(lat["expected_xy"], [sx, 90.0]))
        if n == 23:
            # Target reappearing after 5-frame panning occlusion keeps original ID!
            assert r1["objects"][0]["id"] == "T00001"

    assert sum(errs_ego) / len(errs_ego) < sum(errs_no) / len(errs_no)
    assert sum(lat_ego) / len(lat_ego) < 0.35 * (sum(lat_no) / len(lat_no))
    assert sum(lat_ego) / len(lat_ego) < 1.0
    assert "ego_hold" in ego_modes or "ego_kinematic" in ego_modes or "ensemble" in ego_modes


def test_review_physics_classifies_laws_ego_stabilizes_panning_and_runs_bare_stdlib(tmp_path):
    import subprocess
    import sys
    from contextlib import closing

    db = tmp_path / "physics_suite.sqlite"
    fps = 20.0
    width, height = 320, 240
    info = {
        "schema": 1,
        "sha256": "0" * 64,
        "mode": "objects",
        "roi": None,
        "source": "synthetic.avi",
        "fps": fps,
        "width": width,
        "height": height,
        "advertised_frames": 30,
    }
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,?,29,'{}',1)", (session.encode(info),))
        for n in range(30):
            t = n / fps
            # Camera pans right by +5 px/frame -> image-space background shifts dx = -5 px/frame
            cam = {
                "valid": True,
                "model": "similarity",
                "dx": -5.0 if n > 0 else 0.0,
                "dy": 0.0,
                "scale": 1.0,
                "rotation_rad": 0.0,
                "inliers": 40,
                "confidence": 0.95,
                "matrix": [1.0, 0.0, -5.0 if n > 0 else 0.0, 0.0, 1.0, 0.0],
            }
            # T00001: world-stationary object (apparent x shifts -5*n in image coords)
            x_stat = 220.0 - 5.0 * n
            # T00002: uniform world velocity (+40 px/s in x -> +2 px/frame in world, -3 px/frame in image)
            x_uni = 120.0 + 40.0 * t - 5.0 * n
            # T00003: ballistic drop with g = 9.80665 m/s^2 at 20 px/m (ay_world = -196.133 px/s^2 -> y_img += 0.5*196.133*t^2)
            x_proj = 160.0 + 20.0 * t - 5.0 * n
            y_proj = 30.0 - 50.0 * t + 0.5 * (9.80665 * 20.0) * t * t
            # T00004: 2D circular orbit in world coordinates (center 160, 120, radius 40, omega=2.5 rad/s)
            x_circ = 160.0 + 40.0 * math.cos(2.5 * t) - 5.0 * n
            y_circ = 120.0 + 40.0 * math.sin(2.5 * t)
            # T00005: damped deceleration in world x: x(t) = 200 - 80 * exp(-2.2 * t)
            x_damp = 200.0 - 80.0 / math.exp(2.2 * t) - 5.0 * n

            objs = [
                {"id": "T00001", "label": "post", "box": [x_stat - 6, 100, 12, 12], "score": 0.95, "mode": "hold", "next_xy": [x_stat, 106], "radius_px": 4.0, "verified": None},
                {"id": "T00002", "label": "car", "box": [x_uni - 6, 120, 12, 12], "score": 0.95, "mode": "velocity", "next_xy": [x_uni, 126], "radius_px": 4.0, "verified": None},
                {"id": "T00003", "label": "ball", "box": [x_proj - 6, y_proj - 6, 12, 12], "score": 0.95, "mode": "kinematic", "next_xy": [x_proj, y_proj], "radius_px": 4.0, "verified": None},
                {"id": "T00004", "label": "drone", "box": [x_circ - 6, y_circ - 6, 12, 12], "score": 0.95, "mode": "kinematic", "next_xy": [x_circ, y_circ], "radius_px": 4.0, "verified": None},
                {"id": "T00005", "label": "puck", "box": [x_damp - 6, 150, 12, 12], "score": 0.95, "mode": "damped", "next_xy": [x_damp, 156], "radius_px": 4.0, "verified": None},
            ]
            if n < 3:
                objs.append({"id": "T00006", "label": "brief", "box": [40, 40, 10, 10], "score": 0.9, "mode": "hold", "next_xy": [45, 45], "radius_px": 4.0, "verified": None})
            rec = {"n": n, "time": t, "objects": objs, "unseen": [], "latent": {}, "interactions": [], "camera": cam}
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(rec)))

    # 1) Uncalibrated ego-compensated physics classification (frames 0..24, verified against frame 29)
    rep = session.review_physics(db, ego_compensated=True, start=0, end=24, horizon=5)
    assert rep["calibrated"] is False and rep["units"] == "pixels" and rep["ego_frames_used"] == 29
    assert rep["tracks"]["T00001"]["kind"] == "static"
    assert rep["tracks"]["T00002"]["kind"] == "uniform"
    assert rep["tracks"]["T00003"]["kind"] == "accelerated" and rep["tracks"]["T00003"]["ballistic_like"] is True
    assert rep["tracks"]["T00004"]["kind"] == "circular"
    assert rep["tracks"]["T00005"]["kind"] == "damped"
    assert rep["tracks"]["T00006"]["kind"] == "insufficient_samples"
    # Multi-step 5-frame future verification against committed frame 29 must be near-zero error!
    for tid in ("T00001", "T00002", "T00003", "T00004", "T00005"):
        fc = rep["tracks"][tid]["future_check"]
        assert fc["status"] == "observed" and fc["error_px"] < 0.25

    # Without ego compensation, world-stationary T00001 looks uniform (panning artifact)!
    rep_no_ego = session.review_physics(db, "T00001", ego_compensated=False, start=0, end=24)
    assert rep_no_ego["tracks"]["T00001"]["kind"] == "uniform"

    # 2) Calibrated metric physics classification recovers true gravity projectile (g = 9.80665 m/s^2)!
    rep_cal = session.review_physics(db, "T00003", ego_compensated=True, start=0, end=24, pixels_per_meter=20.0)
    assert rep_cal["calibrated"] is True and rep_cal["units"] == "meters"
    assert rep_cal["tracks"]["T00003"]["kind"] == "projectile"

    # 3) sync_memory writes physics_law nodes into SpacetimeMemoryEngine
    mem = SpacetimeMemoryEngine(str(tmp_path / "phys_mem.sqlite"))
    try:
        receipt = session.sync_memory(db, mem)
        assert receipt["physics_laws"]["T00001"] == "static"
        assert receipt["physics_laws"]["T00002"] == "uniform"
        law_nodes = mem.store.get_nodes_by_tag("physics_law", limit=10)
        assert len(law_nodes) >= 1
    finally:
        mem.close()

    # 4) Bare stdlib CLI (`python -E -S`) must execute `physics` with zero third-party packages!
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, "-E", "-S", "-X", "utf8", "-m", "lingshu.world_video", "physics", str(db), "--end", "24", "--horizon", "5"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    cli_out = json.loads(run.stdout)
    assert cli_out["tracks"]["T00004"]["kind"] == "circular"

    # 5) Shot-cut transition (valid=True -> valid=False) must split segments & fail-closed future_check,
    # while continuous valid=False featureless clips preserve contiguous segments!
    cut_db = tmp_path / "physics_cut.sqlite"
    with closing(session.connect(cut_db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,?,15,'{}',1)", (session.encode(info),))
        for n in range(16):
            t = n / fps
            cam_valid = n != 12
            cam = {
                "valid": cam_valid,
                "model": "similarity",
                "dx": -2.0 if (n > 0 and cam_valid) else 0.0,
                "dy": 0.0,
                "scale": 1.0,
                "rotation_rad": 0.0,
                "inliers": 30 if cam_valid else 0,
                "confidence": 0.9 if cam_valid else 0.0,
                "matrix": [1.0, 0.0, -2.0 if (n > 0 and cam_valid) else 0.0, 0.0, 1.0, 0.0],
            }
            x = 180.0 - 2.0 * n if n < 12 else 90.0 + 3.0 * (n - 12)
            rec = {
                "n": n,
                "time": t,
                "objects": [{"id": "T00001", "label": "car", "box": [x - 5, 80, 10, 10], "score": 0.9, "mode": "hold", "next_xy": [x, 85], "radius_px": 4.0, "verified": None}],
                "unseen": [],
                "latent": {},
                "interactions": [],
                "camera": cam,
            }
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(rec)))
    cut_rep = session.review_physics(cut_db, "T00001", ego_compensated=True, start=0, end=11, horizon=3)
    assert cut_rep["tracks"]["T00001"]["kind"] == "static"
    assert cut_rep["tracks"]["T00001"]["future_check"]["status"] == "camera_break"
    cut_full = session.review_physics(cut_db, "T00001", ego_compensated=True, start=0, end=15, horizon=2)
    assert cut_full["tracks"]["T00001"]["segment_frames"] == [0, 11]


def test_multi_target_parallel_matches_serial_bit_exact(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from lingshu.world_video.perception import ASSETS

    video = ASSETS / "real-demo.avi"
    import cv2

    with session.video_reader(video) as cap:
        ok, frame0 = cap.read()
        assert ok
    h, w = frame0.shape[:2]
    rois = [
        [w // 6, h // 4, w // 6, h // 4],
        [w // 2, h // 4, w // 6, h // 4],
        [w // 5, h // 2, w // 6, h // 4],
        [w // 2, h // 2, w // 6, h // 4],
    ]
    par_db = tmp_path / "par.sqlite"
    ser_db = tmp_path / "ser.sqlite"
    assert session.analyze(video, par_db, "native-verified", rois, limit=24)["last_frame"] == 23

    orig_tpe = session.ThreadPoolExecutor

    class SerialTargetPool(orig_tpe):
        def __init__(self, max_workers=None, thread_name_prefix="", *args, **kwargs):
            if thread_name_prefix == "world-video-targets":
                max_workers = 1
            super().__init__(max_workers=max_workers, thread_name_prefix=thread_name_prefix, *args, **kwargs)

    monkeypatch.setattr(session, "ThreadPoolExecutor", SerialTargetPool)
    assert session.analyze(video, ser_db, "native-verified", rois, limit=24)["last_frame"] == 23
    assert _rows(par_db) == _rows(ser_db)
    from contextlib import closing

    with closing(sqlite3.connect(par_db)) as c1, closing(sqlite3.connect(ser_db)) as c2:
        assert c1.execute("SELECT checkpoint FROM session WHERE id=1").fetchone() == c2.execute(
            "SELECT checkpoint FROM session WHERE id=1"
        ).fetchone()


def test_gui_multi_roi_latent_occlusion_and_physics_review(tmp_path):
    import sys
    import time
    from types import SimpleNamespace
    from lingshu.world_video import gui
    from lingshu.world_video.demo import make_demo

    pytest.importorskip("cv2")
    if gui.tk is None:
        pytest.skip("Tk is not installed")
    try:
        root = gui.tk.Tk()
    except gui.tk.TclError:
        if sys.platform == "win32":
            raise
        pytest.skip("The desktop test requires a display")
    root.withdraw()
    try:
        video = make_demo(tmp_path / "gui_demo.avi", 16, 8, True)
        db = tmp_path / "gui_demo.sqlite"
        assert session.analyze(video, db, "shapes")["complete"]

        studio = gui.Studio(root, demo=video)
        studio.load_source(video, "native-verified")
        root.update()
        # Normal drag sets first ROI; Shift+drag appends second ROI cleanly
        ox, oy, sc = studio.mapping
        studio.begin_box(SimpleNamespace(x=ox + 10 * sc, y=oy + 10 * sc))
        studio.end_box(SimpleNamespace(x=ox + 30 * sc, y=oy + 30 * sc, state=0))
        assert len(studio.roi) == 4 and isinstance(studio.roi[0], int)
        studio.begin_box(SimpleNamespace(x=ox + 50 * sc, y=oy + 20 * sc))
        studio.end_box(SimpleNamespace(x=ox + 70 * sc, y=oy + 40 * sc, state=0x0001))
        assert isinstance(studio.roi, list) and len(studio.roi) == 2

        # Paint with latent occlusion + ego-motion + front/back interaction must render without error
        synthetic_rec = {
            "n": 4,
            "time": 0.5,
            "objects": [
                {
                    "id": "T00001",
                    "label": "target",
                    "box": [20, 20, 20, 20],
                    "score": 0.95,
                    "next_xy": [34.0, 30.0],
                    "radius_px": 4.0,
                    "mode": "ego_hold",
                    "verified": {"error_px": 0.8, "hold_error_px": 3.5, "inside": True, "previous_mode": "ego_hold"},
                    "depth": {"relative_depth": 0.4, "depth_trend": "steady", "calibrated": False},
                }
            ],
            "unseen": ["T00002"],
            "latent": {
                "T00002": {
                    "gap_frames": 2,
                    "expected_xy": [42.0, 32.0],
                    "radius_px": 7.5,
                    "observed": False,
                    "occluded_by": "T00001",
                    "ego_compensated": True,
                }
            },
            "interactions": [
                {"pair": ["T00001", "T00002"], "relation": "occluding", "front_id": "T00001", "back_id": "T00002", "calibrated": False}
            ],
            "camera": {"valid": True, "dx": -3.2, "dy": 0.4, "scale": 1.0, "rotation_rad": 0.0},
        }
        studio.show(studio.frame, synthetic_rec, 4)
        root.update()
        detail_text = studio.details.get()
        assert "镜头静止补偿" in detail_text and "镜头补偿" in detail_text and "T00001 在 T00002 前" in detail_text

        assert "上步误差  0.8 px" in detail_text  # No radius in legacy receipts.
        first = synthetic_rec["objects"][0]
        second = dict(first, id="T00003", next_xy=[52., 24.], radius_px=12.,
                      radius_evidence={"method": "rolling_quantile", "samples": 28},
                      verified={"error_px": 8., "radius_px": 3., "inside": False})
        studio.show(studio.frame, dict(synthetic_rec, objects=[first, second]), 4)
        studio.objects.selection_set("T00003")
        root.update()
        assert "下步半径  12.0 px · 同类 28 次" in studio.details.get()
        assert "上步误差/半径  8.0/3.0 px" in studio.details.get()
        for _ in range(2):
            ox, oy, scale = studio.mapping
            assert len(studio.canvas.find_withtag("forecast_radius")) == 1
            assert studio.canvas.coords("forecast_radius") == pytest.approx([
                ox + 40 * scale, oy + 12 * scale, ox + 64 * scale, oy + 36 * scale,
            ])
            studio.paint()
        studio.objects.selection_remove("T00003")
        root.update()
        assert not studio.canvas.find_withtag("forecast_radius")

        # Open Track Review panel on real analyzed DB and confirm physics law line renders
        studio.db = db
        studio.complete = True
        studio.open_review()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            root.update()
            if studio.review_id is not None:
                break
            time.sleep(0.05)
        assert studio.review_id is not None
        labels = [w.cget("text") for w in studio.panel.winfo_children() if isinstance(w, gui.tk.Label)]
        assert any("物理规律" in text for text in labels)
    finally:
        root.destroy()



def test_review_physics_excludes_tracks_only_seen_after_fit_window(tmp_path):
    from contextlib import closing

    db = tmp_path / "future-only.sqlite"
    info = {"schema": 1, "sha256": "0" * 64, "mode": "objects", "roi": None,
            "source": "synthetic.avi", "fps": 20.0, "width": 320, "height": 240,
            "advertised_frames": 10}
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,?,9,'{}',1)", (session.encode(info),))
        for n in range(10):
            objects = [{"id": "T00001", "label": "present", "box": [2 * n, 10, 4, 4]}]
            if n > 5:
                objects.append({"id": "T00002", "label": "future-only", "box": [30, 30, 4, 4]})
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(
                {"n": n, "time": n / 20, "objects": objects}
            )))
    report = session.review_physics(db, start=0, end=5, horizon=3)
    assert set(report["tracks"]) == {"T00001"}
    assert report["tracks"]["T00001"]["future_check"] == {
        "status": "observed", "target_frame": 8, "error_px": 0.0, "hold_error_px": 6.0,
    }
    with pytest.raises(ValueError, match="T00002"):
        session.review_physics(db, "T00002", start=0, end=5, horizon=3)
