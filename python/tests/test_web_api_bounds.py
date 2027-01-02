"""Input-bound guards for the web API.

These protect the FastAPI engine on the direct (non-Next) path: an
out-of-range age drives an effectively unbounded life-table loop, a zero
height divides by zero in BMI, and an unbounded ``n_simulations`` lets one
request exhaust CPU/memory.
"""

from __future__ import annotations

import pytest

from optiqal import web_api

VALID_PROFILE = {
    "age": 37,
    "sex": "male",
    "weight_kg": 72,
    "height_cm": 175.0,
    "smoker": False,
    "has_diabetes": False,
    "has_hypertension": False,
    "activity_level": "active",
}


@pytest.mark.parametrize(
    "field,value",
    [
        ("age", -1_000_000),
        ("age", 500),
        ("height_cm", 0),
        ("weight_kg", 0),
    ],
)
def test_baseline_rejects_out_of_range_profile(field, value):
    payload = {"profile": {**VALID_PROFILE, field: value}}
    with pytest.raises(ValueError):
        web_api.build_baseline_response(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("age", -1_000_000),
        ("height_cm", 0),
        ("weight_kg", 0),
    ],
)
def test_frontier_rejects_out_of_range_profile(field, value):
    payload = {"profile": {**VALID_PROFILE, field: value}}
    with pytest.raises(ValueError):
        web_api.build_frontier_response(payload)


@pytest.mark.parametrize(
    "builder",
    [web_api.build_baseline_response, web_api.build_frontier_response],
)
@pytest.mark.parametrize(
    "answer",
    [
        {"has_hypertension": None},
        {"has_hypertension": "unknown"},
        {"has_hypertension": None, "hypertension_probability": 0.5},
        {"hypertension_probability": 0.5},
        {"hypertension_probability": 1},
    ],
)
def test_an_unknown_hypertension_status_is_not_read_as_a_no(builder, answer):
    """A field left out is a no, because that is where the public form starts."""
    left_out = {k: v for k, v in VALID_PROFILE.items() if k != "has_hypertension"}
    with pytest.raises(ValueError, match="hypertension"):
        builder({"profile": left_out | answer, "n_simulations": 16})


def test_a_hypertension_field_left_out_is_a_no(monkeypatch):
    monkeypatch.delenv("OPTIQAL_PERSON")
    left_out = {k: v for k, v in VALID_PROFILE.items() if k != "has_hypertension"}
    answered, not_answered, yes = (
        web_api.build_baseline_response({"profile": profile})
        for profile in (VALID_PROFILE, left_out, left_out | {"has_hypertension": True})
    )
    assert not_answered == answered != yes


@pytest.mark.parametrize(
    "builder",
    [web_api.build_baseline_response, web_api.build_frontier_response],
)
@pytest.mark.parametrize("sleep_hours", [-1, 25, 1_000_000])
@pytest.mark.parametrize(
    "sleep_metrics",
    [None, {"routine_score": 90}, {"duration_hours": 7}],
    ids=["no_sleep_metrics", "partial_sleep_metrics", "explicit_duration"],
)
def test_web_responses_reject_out_of_range_profile_sleep(
    builder, sleep_hours, sleep_metrics
):
    """Both endpoints validate the profile's sleep hours on every request, even
    when sleep_metrics is present (the frontier used to skip the check then)."""
    payload = {
        "profile": {**VALID_PROFILE, "sleep_hours_per_night": sleep_hours},
        "sleep_metrics": sleep_metrics,
    }
    with pytest.raises(ValueError, match="sleep_hours_per_night"):
        builder(payload)


@pytest.mark.parametrize(
    "sleep_metrics",
    [
        {"breathing_score": 80},
        {"spo2": 150},
        {"snore_pct": -1},
        {"sleep_quality_score": 101},
    ],
)
def test_baseline_rejects_out_of_range_sleep_metrics(sleep_metrics):
    with pytest.raises(ValueError):
        web_api.build_baseline_response(
            {"profile": dict(VALID_PROFILE), "sleep_metrics": sleep_metrics}
        )


def test_frontier_clamps_n_simulations():
    payload = {"profile": dict(VALID_PROFILE), "n_simulations": 100_000_000}
    response = web_api.build_frontier_response(payload)
    assert response["meta"]["n_simulations"] == 20_000


def test_bounded_simulations_floor_and_default():
    assert web_api._bounded_simulations(0) == 1
    assert web_api._bounded_simulations(-5) == 1
    assert web_api._bounded_simulations("not a number") == 5000
    assert web_api._bounded_simulations(3000) == 3000
