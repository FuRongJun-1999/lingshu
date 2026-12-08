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
