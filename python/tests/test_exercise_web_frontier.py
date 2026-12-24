"""Exercise items on the public frontier. Synthetic default profile only."""

from __future__ import annotations

from optiqal.web_api import build_frontier_response_with_policy


def _rows(activity_level):
    response = build_frontier_response_with_policy(
        {
            "profile": {
                "age": 35,
                "sex": "male",
                "weight_kg": 75,
                "height_cm": 175,
                "smoker": False,
                "has_diabetes": False,
                "has_hypertension": False,
                "activity_level": activity_level,
            },
            "n_simulations": 300,
        }
    )
    return {row["id"]: row for row in response["items"]}


def test_interval_and_strength_items_gain_life_on_the_public_frontier():
    rows = _rows("light")
    for item_id in (
        "hiit_1x_week",
        "hiit_2x_week",
        "hiit_3x_week",
        "tempo_run_1x_week",
        "strength_maintenance",
    ):
        assert rows[item_id]["mort_qaly"] > 0.0, item_id
        assert rows[item_id]["qol_qaly"] > 0.0, item_id
    # Easy work in place of other easy work at the same volume adds no fitness.
    assert rows["zone2_cardio_2x_week"]["mort_qaly"] == 0.0
    assert rows["zone2_cardio_2x_week"]["qol_qaly"] > 0.0


def test_a_third_interval_session_is_not_worth_more_than_two():
    """It adds no fitness, and it costs some recovery."""
    for activity_level in ("sedentary", "light", "active"):
        rows = _rows(activity_level)
        two, three = rows["hiit_2x_week"], rows["hiit_3x_week"]
        assert three["qol_qaly"] < two["qol_qaly"]
        assert three["total_qaly"] < two["total_qaly"]


def test_an_active_person_gains_less_life_from_exercise():
    light, active = _rows("light"), _rows("active")
    for item_id in ("hiit_2x_week", "strength_maintenance"):
        gain, active_gain = light[item_id]["mort_qaly"], active[item_id]["mort_qaly"]
        assert 0.0 < active_gain < 0.5 * gain, item_id
