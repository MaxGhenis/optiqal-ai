"""The home page shows what the model gives now, not what it once gave."""

from __future__ import annotations

import json

import pytest

from scripts import build_home_example as builder


def test_the_home_page_shows_the_models_own_numbers():
    shown, now = json.loads(builder.OUT.read_text()), builder.home_example()
    assert shown["person"] == now["person"]
    assert len(shown["rows"]) == len(now["rows"]) == builder.STEPS
    for row, model in zip(shown["rows"], now["rows"]):
        # Another machine may round the last digit the other way.
        assert row == {
            **model,
            "days": pytest.approx(model["days"], abs=0.11),
            "p_benefit": pytest.approx(model["p_benefit"], abs=0.011),
        }
