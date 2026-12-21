"""Prequential radius calibration must never change the identity or point forecast."""

from copy import deepcopy
import json

from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.uncertainty import MAX_SCORES, MIN_SCORES, _estimate


def _box(x, y=10, label="moving", size=16):
    return {"label": label, "box": [x, y, size, size], "score": .9}


def _frame(n, count=12):
    return [_box(32 * j + (j % 4 + 1) * (n % 4)) for j in range(count)]


def test_a_score_uses_the_scale_that_existed_before_the_error_and_cannot_rewrite_the_past():
    world = VideoWorld(160, 120)
    before = world.step(0, 0., [_box(20)])["objects"][0]
    snapshot = deepcopy(before)
    assert before["radius_evidence"]["scale"] == 4
    current = world.step(1, 1., [_box(32)])["objects"][0]
    assert before == snapshot
    assert world.radius_history["moving"]["early"]["scores"] == [12 / 4]
    assert current["radius_evidence"]["scale"] == 8
    assert current["radius_evidence"]["samples"] == 1
    assert current["radius_evidence"]["reason"] == "not_enough_samples"
    assert current["verified"]["radius_px"] == before["radius_px"]
    assert not current["verified"]["inside"] and current["radius_px"] == 12


def test_early_and_established_scores_do_not_cross_and_the_radius_is_recomputable():
    world = VideoWorld(640, 120)
    rows = [world.step(n, n / 30, _frame(n))["objects"] for n in range(6)]
    assert rows[1][0]["radius_evidence"]["method"] == "track"
    assert rows[2][0]["radius_evidence"]["samples"] == MIN_SCORES
    assert rows[2][0]["radius_evidence"]["phase"] == "early"
    assert rows[3][0]["radius_evidence"]["samples"] == 0
    assert rows[3][0]["radius_evidence"]["phase"] == "established"
    for frame in (2, 5):
        for obj in rows[frame]:
            ev = obj["radius_evidence"]
            assert ev["method"] == "rolling_quantile" and ev["rank"] == 23
            low, high = ev["bounds_px"]
            assert round(max(low, min(ev["factor"] * ev["scale"], high)), 4) == obj["radius_px"]
    assert any(o["radius_px"] != o["radius_evidence"]["track_radius_px"] for o in rows[2])


def test_majority_static_does_not_erase_a_new_tracks_measured_displacement():
    world = VideoWorld(1800, 120)
    for n in range(3):
        boxes = [_box(32 * j) for j in range(35)] + [_box(1500 + n * 12)]
        moving = world.step(n, n / 30, boxes)["objects"][-1]
        if n:
            assert moving["radius_px"] == 12 and moving["radius_evidence"]["reason"] == "zero_quantile"
    assert moving["verified"]["inside"]
    for n in (1, 2):
        assert _estimate(12., n, 8., [.1] * 24, boxes[-1]["box"])[0] == 12.
        assert _estimate(12., n, 8., [1e6] * 24, boxes[-1]["box"])[0] == 18.


def test_missing_frames_never_contribute_and_inactive_groups_expire():
    world = VideoWorld(640, 120)
    world.step(0, 0., _frame(0))
    world.step(1, 1., _frame(1))
    old = deepcopy(world.radius_history)
    world.step(2, 2., [])
    recovered = world.step(3, 3., _frame(3))["objects"]
    assert all(o["verified"] is None for o in recovered)
    assert world.radius_history == old
    for i in range(4, world.MAX_GAP + 3):
        world.step(i, i, [])
    assert not world.radius_history


def test_templates_and_other_categories_never_inherit_or_feed_the_anonymous_pool():
    world = VideoWorld(640, 160)
    for n in range(4):
        template = dict(_box(n, y=80), template_id="marker")
        rows = world.step(n, n, [*_frame(n), template, _box(n, 120, "different")])["objects"]
        assert rows[-2]["id"] == "marker" and "radius_evidence" not in rows[-2]
        assert rows[-1]["radius_evidence"]["method"] == "track"
    assert len(world.radius_history["moving"]["early"]["scores"]) == 36
    assert len(world.radius_history["different"]["early"]["scores"]) == 3


def test_state_is_bounded_and_reordering_detections_cannot_change_the_calibration():
    world = VideoWorld(640, 120)
    previous = [world.step(n, n / 30, _frame(n)) for n in range(35)]
    assert len(world.radius_history["moving"]["established"]["scores"]) == MAX_SCORES
    state = json.loads(json.dumps(world.state(), allow_nan=False))
    same = VideoWorld(640, 120, deepcopy(state))
    reverse = VideoWorld(640, 120, deepcopy(state))
    # Rebuild the world graph as a session resume would do.
    for row in previous:
        same.project(row["n"], row["objects"])
        reverse.project(row["n"], row["objects"])
    inputs = _frame(35)
    a = same.step(35, 35 / 30, inputs)["objects"]
    assert a == world.step(35, 35 / 30, inputs)["objects"]
    b = reverse.step(35, 35 / 30, inputs[::-1])["objects"]
    assert same.radius_history == reverse.radius_history
    assert {x["id"]: x["radius_evidence"] for x in a} == {x["id"]: x["radius_evidence"] for x in b}


def test_legacy_checkpoint_starts_calibrating_only_after_issuing_a_scale():
    original = VideoWorld(640, 120)
    original.step(0, 0., _frame(0))
    old = json.loads(json.dumps(original.state()))
    old.pop("radius_history", None)
    for t in old["tracks"].values():
        del t["radius_basis"]
    world = VideoWorld(640, 120, state=old)
    objects = world.step(1, 1., _frame(1))["objects"]
    assert all(o["verified"] and o["radius_evidence"]["samples"] == 0 for o in objects)
    world.step(2, 2., _frame(2))
    assert len(world.radius_history["moving"]["early"]["scores"]) == len(objects)


def test_calibration_changes_radii_without_changing_centers_or_numbering(monkeypatch):
    from lingshu.world_video import engine

    def clip():
        world = VideoWorld(640, 120)
        return [world.step(n, n / 30, _frame(n) if n != 9 else []) for n in range(20)]

    after = clip()
    monkeypatch.setattr(engine, "calibrate_radii", lambda *args: None)
    before = clip()
    changed = 0
    for a, b in zip(before, after, strict=True):
        assert a["unseen"] == b["unseen"]
        for old, new in zip(a["objects"], b["objects"], strict=True):
            for key in ("id", "next_xy", "association", "mode", "box"):
                assert old[key] == new[key]
            assert old["radius_px"] == new["radius_evidence"]["track_radius_px"]
            changed += old["radius_px"] != new["radius_px"]
    assert changed > 0


def test_cold_start_keeps_the_session_prior_and_established_adaptation_is_bounded():
    world = VideoWorld(640, 120, priors={"radius_scale": 1.5})
    first = world.step(0, 0., [_box(4)])["objects"][0]
    assert first["radius_px"] == first["radius_evidence"]["track_radius_px"] == 6
    assert first["radius_evidence"]["method"] == "track"
    box = first["box"]
    # An early quantile cannot remove a cold prior or inflate it without limit.
    assert _estimate(20., 0, 1., [0.1] * MIN_SCORES, box)[0] == 5
    assert _estimate(20., 0, 1., [500.] * MIN_SCORES, box)[0] == 30
    assert _estimate(6., 3, 1., [0.1] * MIN_SCORES, box)[0] == 4
    assert _estimate(6., 3, 1., [500.] * MIN_SCORES, box)[0] == 9
