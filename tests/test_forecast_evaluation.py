"""The numeric verifier and saved-session CLI must work with the bare package."""

import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from lingshu.world.forecast_evaluation import ForecastComparison


def test_missing_and_invalid_samples_keep_paired_denominators():
    scores = ForecastComparison("scene_units")
    scores.verify("ready", (1, 0, 0), (0, 0, 0), (2, 0, 0))
    scores.miss("ready", "unobserved")
    with pytest.raises(ValueError):
        scores.verify("ready", (1, 0, 0), (0, 0, 0), (float("nan"), 0, 0))
    total = scores.report()["overall"]
    assert total["issued"] == 2 and total["verified"] == total["unobserved"] == 1
    assert (total["mean_error"], total["mean_hold_error"], total["skill_vs_hold"]) == (1, 2, 0.5)


def test_forecast_cli_reads_existing_session_without_site_packages(tmp_path):
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "session.sqlite"
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE session(id,info,last_frame,checkpoint,complete)")
        con.execute("INSERT INTO session VALUES (1,'{}',1,'{}',1)")
        con.execute("CREATE TABLE frames(n INTEGER PRIMARY KEY,record TEXT)")
        for n, x in enumerate([0, 4]):
            obj = {"id": "A", "box": [x, 0, 2, 2], "mode": "velocity", "next_xy": [4, 1]}
            con.execute("INSERT INTO frames VALUES (?,?)", (n, json.dumps({"objects": [obj]})))
    run = subprocess.run([sys.executable, "-E", "-S", "-X", "utf8", "-m", "lingshu.world_video",
                          "forecasts", str(db)], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True)
    total = json.loads(run.stdout)["overall"]
    assert total["verified"] == total["beyond_end"] == 1
    assert total["mean_error"] == 1 and total["mean_hold_error"] == 4


def test_existing_imports_resolve_to_the_same_implementations():
    pytest.importorskip("numpy")
    from lingshu.world_video import engine, geometry, perception, session

    assert engine.ForecastComparison is session.ForecastComparison is ForecastComparison
    assert perception.center is geometry.center and perception.iou is geometry.iou
    for name in ("ObjectDetector", "RegionTracker", "shape_observations"):
        assert getattr(session, name) is getattr(perception, name)
