from copy import deepcopy

import pytest

from lingshu.core.core import SpacetimeMemoryEngine
from lingshu.world.world_model import UnifiedWorldModel


def observation(tick):
    return {"eid": "a", "category": "marker", "pos": [tick + 2, 1.5, 2]}


def test_interleaved_forecasts_verify_through_the_public_engine():
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        def see(tick):
            engine.world_model("perceive", {"tick": tick, "observations": [observation(tick)]})

        for tick in range(1, 7):
            see(tick)
        for horizon in (3, 1):
            engine.world_model("generate", {"horizon": horizon})
        for tick, expected in ((7, 1), (8, 0), (9, 1)):
            see(tick)
            report = engine.world_model("verify")["verify"]
            assert report["total"] == expected
            if expected:
                assert report["mean_distance"] == 0
            due = engine.world_model("verify_due")["verify_due"]
            assert due["tick"] == tick
            assert [p["source_tick"] for p in due["forecasts"]] == [6] * expected
            assert [p["horizon"] for p in due["forecasts"]] == [tick - 6] * expected
    finally:
        engine.close()


def test_shared_target_keeps_each_source_and_scored_values_are_isolated():
    wm = UnifiedWorldModel()
    for tick in range(1, 7):
        wm.perceive([observation(tick)], tick=tick)
    for tick in (6, 7, 8):
        if tick > 6:
            wm.perceive([observation(tick)], tick=tick)
        # Reissuing the same source and target replaces the same forecast.
        wm.generate(horizon=9 - tick)
        live = wm.generate(horizon=9 - tick)
        live["predictions"]["a"]["predicted"][0] = -100
    wm.perceive([observation(9)], tick=9)
    wm.generate()  # Reading older forecasts does not alter the new live prior.
    assert wm.verify()["stale_observation"]
    receipts = wm.verify_due()["forecasts"]
    assert [(r["source_tick"], r["horizon"], r["mean_distance"]) for r in receipts] == [
        (6, 3, 0), (7, 2, 0), (8, 1, 0)]
    receipts[0]["details"][0]["actual"][0] = -101
    receipts[1]["details"][0]["predicted"][0] = -102
    assert all(r["mean_distance"] == 0 for r in wm.verify_due()["forecasts"])


def test_single_and_multi_horizon_reports_distinguish_point_and_bound_hits():
    wm = UnifiedWorldModel()
    wm.perceive([observation(1)], tick=1)
    forecast = wm.generate(horizon=3)["predictions"]["a"]
    assert forecast["bound"] > wm.hit_threshold
    offset = (forecast["bound"] + wm.hit_threshold) / 2
    x, y, z = forecast["predicted"]
    wm.perceive([{**observation(4), "pos": [x + offset, y, z]}], tick=4)
    for receipt in [wm.verify(), *wm.verify_due()["forecasts"]]:
        assert (receipt["hits"], receipt["point_hits"], receipt["total"]) == (1, 0, 1)
        assert receipt["hit_rate"] == 0 and receipt["bound_coverage"] == 1


def test_gaps_and_counterfactuals_create_no_verification_evidence():
    wm = UnifiedWorldModel()
    wm.perceive([observation(1)], tick=1)
    for horizon in (1, 3, 5):
        wm.generate(horizon=horizon)
    before = deepcopy(wm._forecasts_due)
    wm.counterfactual(horizon=4)
    assert wm._forecasts_due == before
    wm.perceive([], tick=4)
    result, = wm.verify_due()["forecasts"]
    assert result["total"] == 0 and result["pending"] == 1
    assert result["details"][0]["actual"] is None
    wm.perceive([observation(5)], tick=5)
    assert wm.verify_due()["forecasts"] == []
    assert list(wm._forecasts_due) == [6]


def test_physics_failure_does_not_publish_a_forecast(monkeypatch):
    from lingshu.world import physics_predict, world_model

    monkeypatch.setitem(world_model._WM_FACTORY, "generate", UnifiedWorldModel.generate)
    monkeypatch.setattr(UnifiedWorldModel, "generate", UnifiedWorldModel.generate)
    physics_predict.install()
    wm = UnifiedWorldModel()
    wm.perceive([observation(1)], tick=1)
    first = wm.generate(horizon=3)["predictions"]
    wm.tick_hz = 0
    with pytest.raises(ValueError):
        wm.generate(horizon=1)
    assert wm._last_prediction is first
    assert set(wm._forecasts_due) == {4}
