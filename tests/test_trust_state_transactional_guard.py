"""Trust input validation is atomic and rejects overflowing integers."""
from __future__ import annotations

import json
import sys
from contextlib import closing

import pytest

from lingshu.core.core import SpacetimeMemoryEngine, _require_finite


def _persisted_self_model(engine):
    metadata = engine.store.get_meta(engine.SELF_MODEL_META_KEY)
    return json.loads(metadata[engine.SELF_MODEL_META_KEY])


def test_require_finite_translates_float_conversion_overflow():
    with pytest.raises(ValueError, match="必须是实数"):
        _require_finite("score", 10**400)


def test_require_finite_does_not_fail_while_formatting_an_oversized_integer():
    # int.__repr__ itself raises ValueError beyond Python's digit safety limit.
    with pytest.raises(ValueError, match="score 必须是实数"):
        _require_finite("score", 10**5000)


@pytest.mark.parametrize("field", ["p_trust", "p_gap"])
def test_rejected_optional_trust_field_does_not_partially_update(field):
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        engine.update_trust_state(0.2, 1, p_trust=0.25, p_gap=0.75)
        before_state = dict(engine.self_model.trust_state)
        before_history = list(engine.self_model.trust_history)
        before_snapshot = _persisted_self_model(engine)

        with pytest.raises(ValueError):
            kwargs = {"p_trust": 0.9, "p_gap": 0.1}
            kwargs[field] = 10**400
            engine.update_trust_state(0.8, 2, **kwargs)

        assert engine.self_model.trust_state == before_state
        assert engine.self_model.trust_history == before_history
        assert engine.store.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE layer='self'"
        ).fetchone()[0] == 1

        # An unrelated save must not publish any partial values from rejection.
        engine.update_self({"current_goal": "unrelated successful save"})
        after_snapshot = _persisted_self_model(engine)
        assert after_snapshot["trust_state"] == before_snapshot["trust_state"]
        assert after_snapshot["trust_history"] == before_snapshot["trust_history"]
    finally:
        engine.close()


def test_all_trust_fields_are_validated_before_any_assignment():
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        engine.update_trust_state(0.2, 1, p_trust=0.25, p_gap=0.75)
        before = dict(engine.self_model.trust_state)
        with pytest.raises(ValueError):
            engine.update_trust_state(0.8, 2, p_trust=10**400, p_gap=0.1)
        assert engine.self_model.trust_state == before
    finally:
        engine.close()


def test_optional_none_preserves_values_while_zero_updates_explicitly():
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        engine.update_trust_state(0.2, 1, p_trust=0.25, p_gap=0.75)
        engine.update_trust_state(0.3, 2)
        assert engine.self_model.trust_state["p_trust"] == 0.25
        assert engine.self_model.trust_state["p_gap"] == 0.75

        engine.update_trust_state(0.4, 3, p_trust=0.0, p_gap=0.0)
        assert engine.self_model.trust_state["p_trust"] == 0.0
        assert engine.self_model.trust_state["p_gap"] == 0.0
    finally:
        engine.close()


@pytest.mark.parametrize("prior_updates", [0, 2])
@pytest.mark.parametrize("round_no", ["late", None, True, 1.5],
                         ids=["string", "null", "bool", "fraction"])
def test_rejected_round_does_not_publish_a_partial_trust_update(prior_updates, round_no):
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        engine.update_self({"current_goal": "baseline"})
        for current_round in range(1, prior_updates + 1):
            engine.update_trust_state(0.2, current_round, p_trust=0.25, p_gap=0.75)
        before = _persisted_self_model(engine)

        with pytest.raises(ValueError, match="round_no"):
            engine.update_trust_state(0.8, round_no, p_trust=0.9, p_gap=0.1)

        assert engine.self_model.trust_state == before["trust_state"]
        assert engine.self_model.trust_history == before["trust_history"]
        assert engine.store.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE modality='trust_state'"
        ).fetchone()[0] == prior_updates
        engine.update_self({"current_goal": "later valid save"})
        after = _persisted_self_model(engine)
        assert after["trust_state"] == before["trust_state"]
        assert after["trust_history"] == before["trust_history"]
    finally:
        engine.close()


def test_unserializable_round_is_rejected_before_appending_history():
    digit_limit = sys.get_int_max_str_digits()
    if not digit_limit:
        pytest.skip("decimal integer conversion limit is disabled")
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        engine.update_trust_state(0.3, 1)
        before = _persisted_self_model(engine)
        with pytest.raises(ValueError, match="round_no"):
            engine.update_trust_state(0.5, 10 ** digit_limit)
        assert engine.self_model.trust_history == before["trust_history"]
        assert engine.self_model.trust_state == before["trust_state"]
        assert _persisted_self_model(engine) == before
    finally:
        engine.close()


def test_large_round_gap_preserves_and_persists_a_finite_weight():
    engine = SpacetimeMemoryEngine(":memory:")
    try:
        engine.update_trust_state(0.0, 1)
        engine.update_trust_state(0.0, 2)
        engine.update_trust_state(1.0, 10**155)

        model = _persisted_self_model(engine)
        assert model["trust_history"][-1]["round"] == 10**155
        assert 0 < model["trust_state"]["e_weight"] < sys.float_info.min
    finally:
        engine.close()


def test_valid_update_recovers_after_a_legacy_invalid_round(tmp_path):
    database = str(tmp_path / "legacy-trust.db")
    with closing(SpacetimeMemoryEngine(database)) as engine:
        engine.update_trust_state(0.2, 1)
        engine.update_trust_state(0.3, 2)
        # Older versions could save an invalid round among the first two rows.
        legacy = _persisted_self_model(engine)
        legacy["trust_history"][-1]["round"] = None
        engine.store.set_meta(engine.SELF_MODEL_META_KEY, json.dumps(legacy))

    with closing(SpacetimeMemoryEngine(database)) as engine:
        assert engine.self_model.trust_history[-1]["round"] is None
        engine.update_trust_state(0.7, 3)
        model = _persisted_self_model(engine)
        assert model["trust_history"][-2]["round"] is None
        assert model["trust_state"]["e_weight"] == 0.0
        engine.update_trust_state(0.8, 4)
        assert _persisted_self_model(engine)["trust_state"]["e_weight"] == pytest.approx(-0.09)
