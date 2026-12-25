"""The home page's example comes from the calculator, or from this repository's model."""

from __future__ import annotations

import io
import json

import pytest

from scripts import build_home_example as builder


def test_the_home_page_shows_the_models_own_numbers():
    shown, now = json.loads(builder.OUT.read_text()), builder.home_example()
    assert shown["person"] == now["person"]
    assert len(shown["rows"]) == len(now["rows"]) == builder.STEPS
    if "taken_from" in shown:
        # The live calculator still runs an older model, so only the form is the same.
        assert shown["taken_from"].startswith(f"{builder.LIVE} on 20")
        assert shown["request"] == builder.REQUEST
        assert all(row.keys() == now["rows"][0].keys() for row in shown["rows"])
        return
    for row, model in zip(shown["rows"], now["rows"]):
        # Another machine may round the last digit the other way.
        assert row == {
            **model,
            "days": pytest.approx(model["days"], abs=0.11),
            "p_benefit": pytest.approx(model["p_benefit"], abs=0.011),
        }


def test_the_live_example_is_the_calculators_answer_to_the_same_request(monkeypatch):
    sent = []

    def urlopen(request, timeout):
        sent.append((request.full_url, json.loads(request.data)))
        return io.BytesIO(json.dumps(answer).encode())

    def item(item_id, category, chance, cost, days):
        return {
            "id": item_id,
            "display_category": category,
            "p_benefit": chance,
            "annual_cost": cost,
            "net_days_ci": days,
        }

    steps = [("b", "Runs", 2.0), ("a", "Walks", 3.0), ("c", "Pills", 1.0), ("d", "", 0)]
    answer = {
        "items": [
            item("a", "exercise", 1, 5, [3.0, 3.0]),
            item("b", "exercise", 0.77, 10, [-1.0, 4.0]),
            item("c", "rx", 0.91, 120, [0.5, 1.5]),
        ],
        "frontier": [
            {"added_intervention": item_id, "added_name": name, "marginal_days": days}
            for item_id, name, days in steps
        ],
    }
    monkeypatch.setattr(builder.urllib.request, "urlopen", urlopen)
    example = builder.live_example()
    assert sent == [(builder.LIVE, builder.REQUEST)]
    assert example["taken_from"].startswith(f"{builder.LIVE} on ")
    assert example["request"] == builder.REQUEST
    fields = ("name", "category", "days", "p_benefit", "annual_cost")
    assert example["rows"] == [
        dict(zip(fields, row, strict=True))
        for row in (
            ("Runs", "exercise", 2.0, 0.77, 10),
            # No range around its days, so no chance of a benefit.
            ("Walks", "exercise", 3.0, None, 5),
            ("Pills", "rx", 1.0, 0.91, 120),
        )
    ]
