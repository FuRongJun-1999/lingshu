import pytest

from lingshu.world.recon.predict_horizon import HorizonError, HorizonEstimator


def test_missing_reading_leaves_estimate_and_streak_unchanged():
    estimator = HorizonEstimator(extend_after=2)
    assert estimator.update(1.0)["verdict"] == "held"
    assert estimator.update(None)["verdict"] == "unverified"
    assert estimator.t_h == estimator.init_ticks
    assert estimator.quiet_streak == 1

    grown = estimator.update(0.8)
    assert grown["verdict"] == "grown"
    assert grown["ema_hit"] == pytest.approx(0.94)
    assert grown["t_h"] == pytest.approx(17.6)
    shrunk = estimator.update(0.7, drift_detected=True)
    assert shrunk["verdict"] == "shrunk"
    assert shrunk["ema_hit"] == pytest.approx(0.868)
    assert shrunk["t_h"] == pytest.approx(12.32)


def test_horizon_requires_a_finite_upper_limit():
    with pytest.raises(HorizonError):
        HorizonEstimator(max_ticks=float("inf"))
