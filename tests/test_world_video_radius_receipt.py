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
