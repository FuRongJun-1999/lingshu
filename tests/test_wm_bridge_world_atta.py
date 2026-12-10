# -*- coding: utf-8 -*-
"""Synthetic-only tests for the external World-Atta replay provider."""
from __future__ import annotations

import json
import os
import sys

import pytest

BRIDGE_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "bridges", "blender",
)
if BRIDGE_ROOT not in sys.path:
    sys.path.insert(0, BRIDGE_ROOT)

from wm_bridge.world_atta import (  # noqa: E402
    WorldAttaProviderError,
    actual_at_tick,
    as_observations,
    iter_actual,
    iter_ticks,
    load_scene,
    metadata,
    ticks,
)


def _write_scene(root, *, tracks=None, name="s_fixture", motion="static_snapshot", export_frame=0):
    scene = root / name
    scene.mkdir()
    header = {
        "schema": "wm_bridge.oracle/1",
        "scene": {
            "name": name,
            "seed": 1,
            "tick_hz": 1.0,
            "world_size": 2.0,
            "units": "m",
            "export_frame": export_frame,
            "coordinates": "right-handed Y-up",
            "motion": motion,
        },
    }
    rows = tracks or [
        {"entity": "z_part", "tick": 0, "pos": {"x": 2, "y": 0, "z": 0}, "category": "mechanical"},
        {"entity": "a_part", "tick": 0, "pos": {"x": 1, "y": 0, "z": 0}, "category": "mechanical"},
    ]
    (scene / "oracle.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in [header, *rows]) + "\n",
        encoding="utf-8",
    )
    return scene


def test_load_scene_and_actual_frame_are_stable_and_read_only(tmp_path):
    scene_dir = _write_scene(tmp_path)
    scene = load_scene(scene_dir)
    assert scene["scene"]["name"] == "s_fixture"
    assert scene["entities"] == ["a_part", "z_part"]
    assert [row["entity"] for row in actual_at_tick(scene)] == ["a_part", "z_part"]
    assert metadata(scene)["synthetic"] is True
    first = actual_at_tick(scene)
    first[0]["pos"]["x"] = 999
    assert actual_at_tick(scene)[0]["pos"]["x"] == 1.0


def test_as_observations_preserves_oracle_and_provenance(tmp_path):
    scene = load_scene(_write_scene(tmp_path))
    observations = as_observations(scene)
    assert [row["eid"] for row in observations] == ["a_part", "z_part"]
    assert all(row["kind"] == "synthetic_ground_truth" for row in observations)
    assert all(row["provenance"]["scene"] == "s_fixture" for row in observations)
    assert observations[0]["oracle"]["entity"] == observations[0]["eid"]


def test_nonzero_tick_is_an_explicit_static_snapshot_error(tmp_path):
    scene = load_scene(_write_scene(tmp_path))
    with pytest.raises(WorldAttaProviderError, match="tick=0"):
        list(iter_actual(scene, tick=1))
    with pytest.raises(WorldAttaProviderError, match="tick=0"):
        actual_at_tick(scene, tick=1)


@pytest.mark.parametrize("scene_id", ["missing", "../s_fixture", ""])
def test_bad_scene_id_fails_closed(tmp_path, scene_id):
    _write_scene(tmp_path)
    with pytest.raises(WorldAttaProviderError):
        load_scene(tmp_path, scene_id)


def test_nonstatic_motion_and_nonzero_export_frame_are_rejected(tmp_path):
    with pytest.raises(WorldAttaProviderError, match="static_snapshot"):
        load_scene(_write_scene(tmp_path, name="moving", motion="dynamic"))
    with pytest.raises(WorldAttaProviderError, match="export_frame=0"):
        load_scene(_write_scene(tmp_path, name="frame1", export_frame=1))


def test_duplicate_entity_tick_is_rejected_by_oracle_contract(tmp_path):
    rows = [
        {"entity": "same", "tick": 0, "pos": {"x": 0, "y": 0, "z": 0}},
        {"entity": "same", "tick": 0, "pos": {"x": 1, "y": 0, "z": 0}},
    ]
    with pytest.raises(WorldAttaProviderError, match="契约"):
        load_scene(_write_scene(tmp_path, name="duplicate", tracks=rows))


def test_nonfinite_oracle_value_is_rejected(tmp_path):
    rows = [{"entity": "bad", "tick": 0,
             "pos": {"x": float("nan"), "y": 0, "z": 0}}]
    with pytest.raises(WorldAttaProviderError, match="契约"):
        load_scene(_write_scene(tmp_path, name="nan", tracks=rows))


def _write_kinematic_scene(
    root,
    *,
    name="s_kinematic",
    export_frame=1,
    frame_count=3,
    tracks=None,
    has_dynamic_collision=False,
):
    scene = root / name
    scene.mkdir(parents=True, exist_ok=True)
    header = {
        "schema": "wm_bridge.oracle/1",
        "scene": {
            "name": name,
            "seed": 7,
            "tick_hz": 10.0,
            "world_size": 4.0,
            "units": "m",
            "export_frame": export_frame,
            "coordinates": "lingshu Y-up / +Z forward",
            "motion": "kinematic_sweep",
            "frame_count": frame_count,
            "has_dynamic_collision": has_dynamic_collision,
        },
    }
    if tracks is None:
        tracks = [
            {
                "entity": "base",
                "tick": 0,
                "pos": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rot_quat": [1.0, 0.0, 0.0, 0.0],
                "category": "mechanical",
                "has_collision": False,
                "part_in_collision": False,
            },
            {
                "entity": "slider",
                "tick": 0,
                "pos": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rot_quat": [1.0, 0.0, 0.0, 0.0],
                "category": "mechanical",
                "has_collision": False,
                "part_in_collision": False,
            },
            {
                "entity": "base",
                "tick": 1,
                "pos": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rot_quat": [1.0, 0.0, 0.0, 0.0],
                "category": "mechanical",
                "has_collision": False,
                "part_in_collision": False,
            },
            {
                "entity": "slider",
                "tick": 1,
                "pos": {"x": 0.05, "y": 0.0, "z": 0.0},
                "rot_quat": [1.0, 0.0, 0.0, 0.0],
                "category": "mechanical",
                "has_collision": False,
                "part_in_collision": False,
            },
            {
                "entity": "base",
                "tick": 2,
                "pos": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rot_quat": [1.0, 0.0, 0.0, 0.0],
                "category": "mechanical",
                "has_collision": True,
                "part_in_collision": False,
            },
            {
                "entity": "slider",
                "tick": 2,
                "pos": {"x": 0.1, "y": 0.0, "z": 0.0},
                "rot_quat": [1.0, 0.0, 0.0, 0.0],
                "category": "mechanical",
                "has_collision": True,
                "part_in_collision": True,
            },
        ]
    (scene / "oracle.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in [header, *tracks]) + "\n",
        encoding="utf-8",
    )
    return scene


def test_kinematic_sweep_multitick_replay_and_immutability(tmp_path):
    scene_dir = _write_kinematic_scene(tmp_path, has_dynamic_collision=True)
    scene = load_scene(scene_dir)
    assert ticks(scene) == [0, 1, 2]
    assert scene["entities"] == ["base", "slider"]

    meta = metadata(scene)
    assert meta["kind"] == "synthetic_kinematic_ground_truth"
    assert meta["motion"] == "kinematic_sweep"
    assert meta["synthetic"] is True
    assert meta["tick"] == 1
    assert meta["ticks"] == [0, 1, 2]
    assert meta["frame_count"] == 3
    assert meta["has_dynamic_collision"] is True

    all_frames = list(iter_ticks(scene))
    assert [t for t, _rows in all_frames] == [0, 1, 2]
    assert [r["entity"] for r in all_frames[1][1]] == ["base", "slider"]
    assert all_frames[2][1][1]["pos"]["x"] == pytest.approx(0.1)

    obs1 = as_observations(scene, tick=1)
    assert [o["eid"] for o in obs1] == ["base", "slider"]
    assert all(o["kind"] == "synthetic_kinematic_ground_truth" for o in obs1)
    assert all(o["provenance"]["motion"] == "kinematic_sweep" for o in obs1)
    assert obs1[1]["rot_quat"] == [1.0, 0.0, 0.0, 0.0]

    # Returned copies must never mutate loaded scene state.
    obs1[1]["pos"][0] = 999.0
    assert actual_at_tick(scene, tick=1)[1]["pos"]["x"] == pytest.approx(0.05)

    with pytest.raises(WorldAttaProviderError, match="tick=3"):
        actual_at_tick(scene, tick=3)
    with pytest.raises(WorldAttaProviderError, match="tick=-1"):
        list(iter_actual(scene, tick=-1))


@pytest.mark.parametrize(
    "case_name,kwargs,match",
    [
        (
            "gap",
            {
                "frame_count": 2,
                "export_frame": 0,
                "tracks": [
                    {"entity": "a", "tick": 0, "pos": {"x": 0, "y": 0, "z": 0}},
                    {"entity": "a", "tick": 2, "pos": {"x": 1, "y": 0, "z": 0}},
                ],
            },
            "连续递增",
        ),
        (
            "nonzero_start",
            {
                "frame_count": 2,
                "export_frame": 1,
                "tracks": [
                    {"entity": "a", "tick": 1, "pos": {"x": 0, "y": 0, "z": 0}},
                    {"entity": "a", "tick": 2, "pos": {"x": 1, "y": 0, "z": 0}},
                ],
            },
            "从 0 连续递增",
        ),
        (
            "bad_export_frame",
            {"export_frame": 5},
            "export_frame",
        ),
        (
            "bad_frame_count",
            {"frame_count": 99},
            "frame_count",
        ),
        (
            "missing_entity_mid_sweep",
            {
                "frame_count": 2,
                "export_frame": 0,
                "tracks": [
                    {"entity": "a", "tick": 0, "pos": {"x": 0, "y": 0, "z": 0}},
                    {"entity": "b", "tick": 0, "pos": {"x": 1, "y": 0, "z": 0}},
                    {"entity": "a", "tick": 1, "pos": {"x": 0.1, "y": 0, "z": 0}},
                ],
            },
            "实体集合.*不一致",
        ),
    ],
)
def test_kinematic_sweep_malformed_sequences_fail_closed(tmp_path, case_name, kwargs, match):
    scene_dir = _write_kinematic_scene(tmp_path, name=case_name, **kwargs)
    with pytest.raises(WorldAttaProviderError, match=match):
        load_scene(scene_dir)


def test_kinematic_sweep_drives_unified_world_model_verify(tmp_path):
    from lingshu.world.world_model import UnifiedWorldModel

    scene = load_scene(_write_kinematic_scene(tmp_path, name="wm_verify_demo"))
    wm = UnifiedWorldModel(size=8, seed=42)
    wm.perceive(as_observations(scene, tick=0), tool="world-atta", tick=0)
    wm.perceive(as_observations(scene, tick=1), tool="world-atta", tick=1)
    wm.generate(horizon=1)
    wm.perceive(as_observations(scene, tick=2), tool="world-atta", tick=2)
    verdict = wm.verify()

    assert verdict.get("stale_observation") is not True
    assert verdict["total"] == 2
    assert verdict["hits"] == 2
    assert verdict["hit_rate"] == pytest.approx(1.0)
