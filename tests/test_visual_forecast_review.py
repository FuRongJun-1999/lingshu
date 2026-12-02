import json
from contextlib import closing

import numpy as np
import pytest

from lingshu.world_video import session
from lingshu.world_video.__main__ import main
from lingshu.world_video.approach import COLORS, HEIGHT, WIDTH, MarkerCamera, _marker_detections
from lingshu.world_video.engine import ForecastComparison


def full_frame_detections(image):
    from lingshu.vision.mask_geometry import analyze_binary_components

    detections = []
    for label, color in COLORS.items():
        mask = np.all(image == color, axis=2)
        for obj in analyze_binary_components(mask.tolist())["components"]:
            x, y, right, bottom = obj["bbox"]
            size, area = (4, 16) if label == "body" else (10, 64)
            if not obj["touches_boundary"] and obj["area"] == area and right - x == bottom - y == size:
                detections.append({"label": label, "box": [x, y, size, size]})
    return detections


def test_color_crops_match_full_frame_at_borders_and_report_limit():
    camera = MarkerCamera()
    rng = np.random.default_rng(42)
    images = [camera.render([]), rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)]
    for _ in range(12):
        markers = [(label, (rng.uniform(1, 23), 1.5, rng.uniform(1, 23))) for label in ("body", "target") * 4]
        images.append(camera.render(markers))
    dense = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for y in (0, 6, 12, 18, 24, HEIGHT - 4):
        for x in (*range(1, WIDTH - 5, 5), WIDTH - 4):
            dense[y:y + 4, x:x + 4] = COLORS["body"]
    for image in [*images, dense, dense[:, ::-1]]:
        assert _marker_detections(image) == full_frame_detections(image)


def obj(track, x, guess, mode="velocity"):
    return {"id": track, "box": [x - 1, 9, 2, 2], "next_xy": [guess, 10], "mode": mode}


def add_frame(con, n, objects):
    con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode({"objects": objects})))
    con.execute("UPDATE session SET last_frame=? WHERE id=1", (n,))


@pytest.fixture
def recording(tmp_path):
    db = tmp_path / "trial.sqlite"
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,'{}',-1,'{}',0)")
        add_frame(con, 0, [obj("A", 10, 12), obj("B", 20, 20, "hold")])
        add_frame(con, 1, [obj("A", 13, 13, "hold")])
        add_frame(con, 2, [])
        add_frame(con, 3, [obj("A", 30, 34), obj("B", 22, 22, "hold")])
    return db


def test_report_partitions_forecasts_and_uses_the_next_frame_outside_the_window(recording, capsys):
    assert main(["forecasts", str(recording)]) == 0
    report = json.loads(capsys.readouterr().out)
    total = report["overall"]
    assert total == {"issued": 5, "verified": 1, "unobserved": 2, "pending": 2, "beyond_end": 0,
                     "unqualified": 0, "mean_error": 1, "mean_hold_error": 3, "skill_vs_hold": pytest.approx(2 / 3)}
    assert report["by_group"]["velocity"]["issued"] == 2
    assert report["by_group"]["hold"]["mean_error"] is None
    assert main(["forecasts", str(recording), "--track", "A", "--start", "0", "--end", "0"]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["overall"]["issued"] == selected["overall"]["verified"] == 1
    assert selected["overall"]["mean_error"] == 1


def test_scores_are_a_committed_snapshot_even_if_a_writer_finishes(recording, monkeypatch):
    verify = ForecastComparison.verify

    def finish_during_comparison(scores, *args):
        with closing(session.connect(recording)) as con, con:
            add_frame(con, 4, [obj("A", 34, 34, "hold"), obj("B", 22, 22, "hold")])
            con.execute("UPDATE session SET complete=1")
        verify(scores, *args)

    with monkeypatch.context() as patch:
        patch.setattr(ForecastComparison, "verify", finish_during_comparison)
        first = session.review_forecasts(recording)
    assert first["last_frame"] == 3 and first["overall"]["pending"] == 2
    final = session.review_forecasts(recording)
    assert final["complete"] and final["last_frame"] == 4
    assert final["overall"]["issued"] == 7 and final["overall"]["verified"] == 3
    assert final["overall"]["beyond_end"] == 2 and final["overall"]["pending"] == 0
    stationary = final["by_group"]["hold"]
    assert stationary["verified"] == 1 and stationary["mean_hold_error"] == 0
    assert stationary["skill_vs_hold"] is None


def test_missing_record_does_not_link_nonadjacent_observations(recording):
    with closing(session.connect(recording)) as con, con:
        con.execute("DELETE FROM frames WHERE n=1")
    total = session.review_forecasts(recording, "A", start=0, end=0)["overall"]
    assert total["issued"] == total["unobserved"] == 1 and total["mean_error"] is None
    assert session.review_forecasts(recording, "A")["overall"]["verified"] == 0


@pytest.mark.parametrize("args", [["--track", "absent"], ["--start", "-1"], ["--end", "4"],
                                  ["--start", "2", "--end", "1"]])
def test_cli_rejects_unavailable_track_and_range(recording, args, capsys):
    assert main(["forecasts", str(recording), *args]) == 1
    assert capsys.readouterr().err
