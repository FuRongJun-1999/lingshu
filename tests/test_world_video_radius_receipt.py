"""Ensure surprise memories cite the radius the observer actually issued."""

from contextlib import closing
import json

import pytest

from lingshu.core.core import SpacetimeMemoryEngine
from lingshu.world_video import session
from lingshu.world_video.engine import VideoWorld


def _two_frames():
    world = VideoWorld(160, 120)
    first = world.step(0, 0.0, [{"label": "block", "template_id": "A", "box": [20, 20, 10, 10]}])
    resumed = VideoWorld(160, 120, json.loads(json.dumps(world.state())))
    second = resumed.step(1, 1 / 30, [{"label": "block", "template_id": "A", "box": [28, 20, 10, 10]}])
    return first, second


def _write(db, rows):
    info = dict(schema=1, sha256="0" * 64, mode="objects", roi=None, source="clip.avi", fps=30,
                width=160, height=120, advertised_frames=rows[-1]["n"] + 1)
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,?,?,'{}',1)", (session.encode(info), rows[-1]["n"]))
        for row in rows:
            con.execute("INSERT INTO frames VALUES(?,?)", (row["n"], session.encode(row)))


@pytest.mark.parametrize("legacy", [True, False])
def test_memory_uses_the_issued_radius_not_the_one_fitted_after_seeing_the_error(tmp_path, legacy):
    before, after = _two_frames()
    issued = before["objects"][0]
    current = after["objects"][0]
    receipt = current["verified"]
    assert issued["radius_px"] == 3 and current["radius_px"] == 8
    assert receipt["radius_px"] == 3 and receipt["error_px"] == 8 and not receipt["inside"]
    assert (receipt["from_frame"], receipt["for_frame"]) == (0, 1)
    if legacy:
        for key in ("from_frame", "for_frame", "radius_px"):
            del receipt[key]

    path = tmp_path / "frames.sqlite"
    _write(path, [before, after])
    with closing(SpacetimeMemoryEngine(str(tmp_path / "memory.sqlite"))) as memory:
        result = session.sync_memory(path, memory)
        assert result["empirical_coverage"] == 0 and result["unqualified_radius_checks"] == 0
        assert session.sync_memory(path, memory)["skipped_duplicate"]
        event, = memory.store.get_nodes_by_tag("forecast_surprise", limit=5)
        assert event.spatial_coordinates == {"frame": 1, "from_frame": 0, "track_id": "A",
                                              "radius_px": 3, "error_px": 8}
        assert "半径=3.0px" in event.content


@pytest.mark.parametrize("modification", [
    {"from_frame": 1}, {"for_frame": 2}, {"radius_px": 8.0}, {"error_px": 4.0},
    {"inside": True}, {"previous_mode": "velocity"}, {"radius_px": True},
])
def test_conflicting_evidence_cannot_become_a_radius_sample(modification):
    before, after = _two_frames()
    obj = after["objects"][0]
    obj["verified"].update(modification)
    assert session._checked_radius(before["objects"][0], obj, 1) is None


@pytest.mark.parametrize("missing", ["frame", "track", "radius"])
def test_no_coverage_credit_or_surprise_without_an_issued_forecast(tmp_path, missing):
    before, after = _two_frames()
    if missing == "frame":
        after["n"] = 2
    elif missing == "track":
        before["objects"][0]["id"] = "B"
    else:
        del before["objects"][0]["radius_px"]
    path = tmp_path / "bad.sqlite"
    _write(path, [before, after])
    with closing(SpacetimeMemoryEngine(str(tmp_path / "memory.sqlite"))) as memory:
        result = session.sync_memory(path, memory)
        assert result["empirical_coverage"] is None and result["info_gap_recorded"] is None
        assert result["unqualified_radius_checks"] == 1
        assert not memory.store.get_nodes_by_tag("forecast_surprise", limit=1)


def test_single_pass_sync_reuses_forecast_metrics_and_bounds_events(tmp_path, monkeypatch):
    rows = []
    for n in range(10):
        obj = dict(id="A", label="block", box=[2 * n, 4, 10, 10], next_xy=[2 * n + 5, 9],
                   mode="hold" if n < 3 else "velocity", radius_px=1,
                   verified={"error_px": 2, "inside": False} if n else None)
        back = str(n // 2)
        rows.append(dict(n=n, time=n / 30, objects=[obj], latent={back: {"occluded_by": "A"}},
                         interactions=[dict(relation="overlapping", front_id="A", back_id=back)]))
    path = tmp_path / "many.sqlite"
    _write(path, rows)
    scores = session.review_forecasts(path)
    statements = []
    connect = session.connect

    def traced(*args, **kwargs):
        con = connect(*args, **kwargs)
        con.set_trace_callback(statements.append)
        return con

    monkeypatch.setattr(session, "connect", traced)
    with closing(SpacetimeMemoryEngine(str(tmp_path / "memory.sqlite"))) as memory:
        receipt = session.sync_memory(path, memory)
        assert len([q for q in statements if "FROM FRAMES" in q.upper()]) == 1
        by_tag = memory.store.get_nodes_by_tag
        cal, = by_tag("forecast_calibration")
        data = cal.spatial_coordinates
        assert data["mean_error_px"] == scores["overall"]["mean_error"]
        assert data["mode_counts"] == {"hold": 3, "velocity": 6}
        assert data["verified"] == 9 and data["tracks"] == 1
        for tag, frames in (("forecast_surprise", [9, 8]), ("occlusion", [0, 2, 4]), ("depth_order", [0, 2])):
            events = sorted(by_tag(tag), key=lambda node: receipt["episode_nodes"].index(node.id))
            assert [item.spatial_coordinates["frame"] for item in events] == frames
        # Episodes can outrank their calibration after recall.
        monkeypatch.setattr(memory.store, "get_nodes_by_tag",
                            lambda tag, limit: list(reversed(by_tag(tag)))[:limit])
        assert session.sync_memory(path, memory)["calibration_node_id"] == cal.id
        assert len([q for q in statements if "FROM FRAMES" in q.upper()]) == 1


@pytest.mark.parametrize("camera_break, tie, status", [
    (False, False, "observed"), (True, False, "camera_break"), (False, True, "beyond_end"),
])
def test_physics_retains_horizon_inside_fit_window_and_prefers_latest_tie(tmp_path, camera_break, tie, status):
    path = tmp_path / "physics.sqlite"
    rows = []
    for n in range(16 if tie else 13):
        camera = dict(valid=not (camera_break and n == 7), matrix=[1, 0, 0, 0, 1, 0])
        obj = dict(id="A", label="box", box=[n, 2, 4, 4])
        rows.append(dict(n=n, time=n / 30, camera=camera, objects=[] if 7 <= n < 9 else [obj]))
    _write(path, rows)
    track = session.review_physics(path, horizon=4)["tracks"]["A"]
    assert track["n_samples"] == 7
    assert track["future_check"]["target_frame"] == (19 if tie else 10)
    assert track["future_check"]["status"] == status
    if status == "observed":
        assert track["future_check"]["error_px"] == 0
        assert session.review_physics(path, end=6, horizon=4)["tracks"]["A"] == track


def test_prior_weights_follow_each_predictor_and_legacy_receipts():
    from types import SimpleNamespace

    def node(**coords):
        return SimpleNamespace(tags=["mode:objects"], spatial_coordinates=coords)

    # One velocity sample in a long session must not outweigh nine in a short one.
    nodes = [
        node(verified=100, mode_errors={"hold": 5, "velocity": 10},
             mode_counts={"hold": 99, "velocity": 1}, empirical_coverage=0.9),
        node(verified=9, mode_errors={"hold": 5, "velocity": 0}, empirical_coverage=0.6),
        node(verified=True, mode_errors={"hold": 1000}),
        node(verified=float("inf"), empirical_coverage=0.5),
        node(verified=1, mode_errors={"velocity": 10**400, "unknown": 0}, empirical_coverage=100),
        node(verified=1, mode_counts={"velocity": False}, mode_errors={"velocity": 90}),
    ]
    store = SimpleNamespace(get_nodes_by_tag=lambda tag, limit: nodes)
    memory = SimpleNamespace(add_perception=None, store=store)
    priors = session.load_memory_priors(memory, mode="objects")
    assert priors["mode_errors"] == {"hold": 5, "velocity": 1}
    assert priors["sessions_used"] == 2
    assert priors["recommended_mode"] == "velocity"
    assert priors["radius_scale"] == round(1 + 0.5 * (0.85 - (90 + 5.4) / 109), 4)


@pytest.mark.parametrize("legacy", [True, False])
def test_sync_does_not_rewrite_partial_or_concurrently_added_calibration(tmp_path, monkeypatch, legacy):
    path = tmp_path / "two.sqlite"
    _write(path, _two_frames())
    with closing(SpacetimeMemoryEngine(str(tmp_path / "memory.sqlite"))) as memory:
        first = session.sync_memory(path, memory)
        original = memory.store.get_nodes_by_tag
        lookups = 0

        def lookup(key, limit):
            nonlocal lookups
            lookups += 1
            if not legacy and lookups == 1:
                return []  # Another sync becomes visible only on the second check.
            nodes = original(key, limit=limit)
            if legacy:
                for node in nodes:
                    node.spatial_coordinates.pop("unqualified_radius_checks", None)
            return nodes

        monkeypatch.setattr(memory.store, "get_nodes_by_tag", lookup)
        retry = session.sync_memory(path, memory)
        assert retry["skipped_duplicate"] and not retry["episode_nodes"]
        assert retry["calibration_node_id"] == first["calibration_node_id"]
        assert retry["empirical_coverage"] == first["empirical_coverage"]
        assert retry["unqualified_radius_checks"] == first["unqualified_radius_checks"]
        assert len(original("forecast_calibration")) == 1
