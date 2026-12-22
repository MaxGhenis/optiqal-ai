"""The web frontier's exercise-model switch reproduces the pre-change output.

Synthetic default profile only. The pinned rows are the base commit's
(2ddb81e9, before exercise items had mortality legs) public frontier for this
request, computed in a clean checkout of that commit.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from optiqal.catalog import CATALOG, get_catalog, legacy_exercise_catalog_entries
from optiqal.public_frontier_benchmark import (
    CANONICAL_PUBLIC_FRONTIER_SCENARIOS,
    evaluate_public_frontier_case,
)
from optiqal.web_api import build_frontier_response_with_policy

DEFAULT_35M = {
    "profile": {
        "age": 35,
        "sex": "male",
        "weight_kg": 75,
        "height_cm": 175,
        "smoker": False,
        "has_diabetes": False,
        "has_hypertension": False,
        "activity_level": "light",
    },
    "n_simulations": 300,
}
NUMERIC_FIELDS = (
    "total_qaly",
    "mort_qaly",
    "qol_qaly",
    "harm_qaly",
    "days",
    "p_benefit",
    "cost_per_qaly",
)
# Base commit 2ddb81e9, same request: every item row and frontier step.
PRE_CHANGE_ITEM_TOTALS = {
    "hiit_2x_week": 0.0152,
    "hiit_3x_week": 0.013,
    "tempo_run_1x_week": 0.0109,
    "hiit_1x_week": 0.0096,
    "zone2_cardio_2x_week": 0.0069,
    "strength_maintenance": 0.0021,
}
PRE_CHANGE_FRONTIER = (("hiit_2x_week", 0.0152), ("strength_maintenance", 0.0172))
PRE_CHANGE_DIGEST = "f34661813ecf0c8e2d85e35da4926b42e39d7bee652187da036b9baf1f9d1ff4"


def _numeric_view(response: dict) -> dict:
    return {
        "items": [
            {key: row.get(key) for key in ("id", *NUMERIC_FIELDS)}
            for row in response["items"]
        ],
        "frontier": [
            {
                key: step.get(key)
                for key in (
                    "added_intervention",
                    "total_qaly",
                    "marginal_qaly",
                    "total_days",
                )
            }
            for step in response["frontier"]
        ],
    }


@pytest.fixture(scope="module")
def legacy_response() -> dict:
    return build_frontier_response_with_policy(
        {**DEFAULT_35M, "exercise_model": "legacy"}
    )


def test_legacy_frontier_reproduces_the_pre_change_response(legacy_response):
    view = _numeric_view(legacy_response)
    totals = {row["id"]: row["total_qaly"] for row in view["items"]}
    assert totals == PRE_CHANGE_ITEM_TOTALS
    assert all(row["mort_qaly"] == 0.0 for row in view["items"])
    assert (
        tuple((s["added_intervention"], s["total_qaly"]) for s in view["frontier"])
        == PRE_CHANGE_FRONTIER
    )
    text = json.dumps(view, sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == PRE_CHANGE_DIGEST, text


def test_keyword_switch_matches_the_payload_switch(legacy_response):
    keyword = build_frontier_response_with_policy(DEFAULT_35M, exercise_model="legacy")
    assert _numeric_view(keyword) == _numeric_view(legacy_response)


def test_measured_is_the_web_default_and_moves_exercise_rows(legacy_response):
    default = build_frontier_response_with_policy(DEFAULT_35M)
    explicit = build_frontier_response_with_policy(
        {**DEFAULT_35M, "exercise_model": "measured"}
    )
    assert _numeric_view(default) == _numeric_view(explicit)
    by_id = {row["id"]: row for row in default["items"]}
    assert by_id["strength_maintenance"]["mort_qaly"] > 0.0
    assert by_id["hiit_2x_week"]["mort_qaly"] > 0.0
    assert by_id["zone2_cardio_2x_week"]["mort_qaly"] == 0.0
    legacy_by_id = {row["id"]: row for row in legacy_response["items"]}
    # The QoL leg of every exercise item is the same under both models.
    for item_id, row in by_id.items():
        assert row["qol_qaly"] == legacy_by_id[item_id]["qol_qaly"], item_id


def test_unknown_exercise_model_is_rejected():
    with pytest.raises(ValueError, match="exercise_model"):
        build_frontier_response_with_policy({**DEFAULT_35M, "exercise_model": "x"})
    with pytest.raises(ValueError, match="exercise_model"):
        get_catalog(exercise_model="x")


def test_get_catalog_switch_swaps_only_the_exercise_entries():
    # Ground-up-only shells are left out of the generic catalog by default
    # (test_preventive_items); include them to compare against all of CATALOG.
    legacy = get_catalog(exercise_model="legacy", include_ground_up_only=True)
    measured = get_catalog(include_ground_up_only=True)
    swapped = legacy_exercise_catalog_entries()
    assert set(legacy) == set(measured) == set(CATALOG)
    for item_id in CATALOG:
        if item_id in swapped:
            assert legacy[item_id] == swapped[item_id]
        else:
            assert legacy[item_id] is measured[item_id] is CATALOG[item_id]


def test_benchmark_passes_the_switch_through():
    scenario = CANONICAL_PUBLIC_FRONTIER_SCENARIOS[0]
    scenario = type(scenario)(
        id=scenario.id,
        label=scenario.label,
        description=scenario.description,
        payload={**scenario.payload, "n_simulations": 100},
        rules=scenario.rules,
        tags=scenario.tags,
    )
    legacy = evaluate_public_frontier_case(scenario, exercise_model="legacy")
    via_payload = build_frontier_response_with_policy(
        {**scenario.payload, "exercise_model": "legacy"}
    )
    assert _numeric_view(legacy.response) == _numeric_view(via_payload)
