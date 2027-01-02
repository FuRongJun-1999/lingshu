import json
from contextlib import closing
from copy import deepcopy

import pytest

from lingshu.world_video import session
from lingshu.world_video.__main__ import main
from lingshu.world_video.engine import VideoWorld


def detections(x):
    return [{"box": [x, 16, 12, 12], "label": "marker", "template_id": "A"}]


def test_issue_before_observation_resumes_exactly_and_restarts_after_a_gap():
    model = VideoWorld(240, 100)
    for n in range(20):
        row = model.step(n, n / 30, detections(10 + 2 * n))
    obs = row["objects"][0]
    assert obs["recommended_horizon"] == 5
    assert [q["target_frame"] for q in obs["forecasts"].values()] == [22, 24]
    frozen = deepcopy(row)
    # Restore a serialized tracker and replay the graph's epoch as the SQLite
    # resume path does. Future observations must not change issued predictions.
    resumed = VideoWorld(240, 100, json.loads(session.encode(model.state())))
    for n in range(20):
        resumed.project(n, [dict(detections(10 + 2 * n)[0], id="A")])
    for n, readings in ((20, detections(43)), (21, []), (22, detections(44))):
        current = model.step(n, n / 30, readings)
        assert resumed.step(n, n / 30, readings) == current
        if readings:
            assert current["objects"][0]["recommended_horizon"] == 1
    assert current["objects"][0]["forecasts"]["5"]["verified_samples"] == 0
    assert row == frozen


def test_sqlite_snapshot_legacy_gap_and_source_time_cli(tmp_path, capsys):
    db = tmp_path / "review.sqlite"
    model = VideoWorld(160, 90)
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,'{}',5,'{}',0)")
        for n in range(6):
            record = model.step(n, n / 12, [] if n == 2 else detections(10 + n))
            if n == 0:  # An old session may be resumed by a newer package.
                del record["objects"][0]["forecasts"]
                del record["objects"][0]["recommended_horizon"]
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(record)))
    assert session.forecast_at(db, 0, "A")["forecasts"]["3"]["status"] == "not_recorded"
    assert main(["prediction", str(db), "1", "A"]) == 0
    detail = json.loads(capsys.readouterr().out)
    assert detail["source_time"] == pytest.approx(1 / 12)
    assert detail["forecasts"]["3"]["missing_frame"] == 2
    assert detail["forecasts"]["5"]["status"] == "pending"
    report = session.review_forecasts(db, "A", horizon=3)
    assert report["not_recorded"] == 1
    assert report["overall"]["unobserved"] == 1
    assert report["overall"]["pending"] == 3
    assert report["overall"]["issued"] == 4
    assert "not_recorded" not in session.review_forecasts(db, horizon=1)
    with closing(session.connect(db)) as con, con:
        con.execute("UPDATE session SET complete=1")
    assert session.forecast_at(db, 1, "A")["forecasts"]["5"]["status"] == "beyond_end"
    assert main(["forecasts", str(db), "--track", "A", "--horizon", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["overall"]["beyond_end"] == 3
    with pytest.raises(ValueError, match="没有目标"):
        session.forecast_at(db, 2, "A")


def test_window_scores_the_original_prediction_and_never_skips_a_missing_frame(tmp_path):
    db = tmp_path / "motion.sqlite"
    model = VideoWorld(240, 120)
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,'{}',15,'{}',1)")
        for n in range(16):
            record = model.step(n, n / 30, detections(10 + 2 * n))
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(record)))
    # Five-step predictions issued during cold start are still settling at n=9.
    assert session.forecast_at(db, 9, "A")["recommended_horizon"] == 3
    detail = session.forecast_at(db, 10, "A")
    assert detail["recommended_horizon"] == 5
    assert detail["forecasts"]["5"]["observed_xy"] == [46, 22]
    assert detail["forecasts"]["5"]["error_px"] == 0
    scores = session.review_forecasts(db, "A", start=10, end=10, horizon=5)
    assert scores["overall"]["verified"] == 1 and scores["overall"]["mean_hold_error"] == 10
    with closing(session.connect(db)) as con, con:
        con.execute("DELETE FROM frames WHERE n=11")
    assert session.forecast_at(db, 10, "A")["forecasts"]["5"]["missing_frame"] == 11
    assert session.review_forecasts(db, "A", start=10, end=10, horizon=5)["overall"]["unobserved"] == 1
