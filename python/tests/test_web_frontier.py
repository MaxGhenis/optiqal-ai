"""Contract tests for the public web frontier bridge."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from optiqal.catalog import CATALOG, OMEGA3_AF_DOSE_BAND_GROUP

PYTHON_DIR = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PYTHON_DIR / "scripts" / "web_frontier.py"


def run_web_frontier(payload: dict) -> dict:
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        cwd=PYTHON_DIR,
    )
    return json.loads(result.stdout)


SLEEP_REQUEST = {
    "profile": {
        "age": 39,
        "sex": "male",
        "weight_kg": 74.8,
        "height_cm": 178.0,
        "smoker": False,
        "has_diabetes": False,
        "has_hypertension": False,
        "activity_level": "active",
        "sleep_hours_per_night": 7.0,
    },
    "sleep_metrics": {
        "duration_hours": 6.8,
        "breathing_score": 0.78,
        "spo2": 95.1,
        "snore_pct": 3.2,
        "airway_response_signal": 0.4,
    },
    "n_simulations": 500,
}


def test_web_frontier_emits_branching_sleep_sequence_and_states():
    response = run_web_frontier(SLEEP_REQUEST)

    assert any(
        lane["id"] == "consumer_public" for lane in response["public_policy"]["lanes"]
    )
    assert any(
        condition["id"] == "airway_signal"
        for condition in response["public_policy"]["conditions"]
    )
    assert any(
        condition["id"] == "osa_therapy_signal"
        for condition in response["public_policy"]["conditions"]
    )
    assert any(
        condition["id"] == "nasal_dryness_signal"
        for condition in response["public_policy"]["conditions"]
    )
    airway_condition = next(
        condition
        for condition in response["public_policy"]["conditions"]
        if condition["id"] == "airway_signal"
    )
    assert airway_condition["evaluation_kind"] == "sleep_any_threshold"
    assert airway_condition["score_threshold"] is None
    assert any(
        rule["signal"] == "sleep_breathing_burden"
        for rule in airway_condition["thresholds"]
    )
    policy_items = {item["id"]: item for item in response["public_policy"]["items"]}
    assert policy_items["apap_nightly"]["lane"] == "conditional_public"
    assert policy_items["apap_nightly"]["condition"] == "osa_therapy_signal"
    assert policy_items["humidifier_nightly"]["condition"] == "nasal_dryness_signal"
    assert policy_items["mouth_tape_nightly"]["lane"] == "personal_only"
    assert policy_items["hiit_2x_week"]["lane"] == "consumer_public"

    assert [step["id"] for step in response["decision_sequence"]] == [
        "conservative_airway_support",
        "primary_osa_therapy_choice",
    ]

    state_ids = [state["id"] for state in response["decision_states"]]
    assert state_ids == [
        "conservative_airway_support",
        "primary_osa_therapy_choice",
    ]
    assert "rx_after_apap_if_needed" not in state_ids
    assert "rx_after_oral_appliance_if_needed" not in state_ids

    # A choice counts what its items cost over the years they are used, as the item
    # list does.
    lifetime = {item["id"]: item["total_cost"] for item in response["items"]}
    options = [
        option
        for state in response["decision_states"]
        if state["kind"] == "choice"
        for option in state["options"]
    ]
    assert any(option["marginal_cost_value"] > 1_000 for option in options)
    for option in options:
        cost = sum(lifetime[item_id] for item_id in option["added_item_ids"])
        assert option["marginal_cost_value"] == pytest.approx(cost, abs=1)

    branching_state = response["decision_states"][-1]
    assert branching_state["kind"] == "choice"
    assert branching_state["best_biology_option_id"] is not None
    exposed_option_item_ids = {
        item_id
        for state in response["decision_states"]
        if state["kind"] == "choice"
        for option in state["options"]
        for item_id in option["added_item_ids"]
    }
    assert exposed_option_item_ids.isdisjoint(
        {
            "trazodone_50mg",
            "doxepin_3mg",
            "daridorexant_25mg",
            "lemborexant_5mg",
            "suvorexant_10mg",
        }
    )


@pytest.mark.parametrize("held", [[], ["apap_nightly"]])
def test_a_choice_pays_for_a_kit_once_and_not_if_the_stack_has_it(held, monkeypatch):
    """Say strips and Nasacort are sold only in a kit, together with APAP."""
    from optiqal.bundles import BUNDLES, Bundle
    from optiqal.web_api import build_frontier_response

    kit = ("apap_nightly", "nasal_strips_nightly", "nasacort_nightly")
    monkeypatch.setitem(BUNDLES, "kit", Bundle("kit", "Kit", 300, kit))
    for item_id in kit:
        entry = replace(
            CATALOG[item_id], annual_cost=0, bundle_id="kit", bundle_cost_share=100.0
        )
        monkeypatch.setitem(CATALOG, item_id, entry)
    response = build_frontier_response(
        {**SLEEP_REQUEST, "current_stack_ids": held, "n_simulations": 64}
    )
    choices = {
        option["id"]: option
        for state in response["decision_states"]
        if state["id"] == "conservative_airway_support"
        for option in state["options"]
    }
    yearly = 0 if held else 300
    for item_id in kit[1:]:
        assert choices[item_id]["marginal_annual_cost"] == yearly
        lifetime = choices[item_id]["marginal_cost_value"]
        # With the kit in the stack, only the few days longer that the person lives.
        assert 0 <= lifetime < 30 if held else lifetime > 300 * 10
    both = choices["combined_airway_support"]
    assert set(kit[1:]) < set(both["added_item_ids"])
    others = [choices[i] for i in both["added_item_ids"] if i not in kit]
    assert both["marginal_annual_cost"] == yearly + sum(
        option["marginal_annual_cost"] for option in others
    )
    dearest = max(choices[i]["marginal_cost_value"] for i in kit[1:])
    assert both["marginal_cost_value"] == pytest.approx(
        dearest + sum(option["marginal_cost_value"] for option in others), abs=2
    )


def test_web_frontier_can_emit_support_only_sleep_pathway():
    payload = {
        "profile": {
            "age": 39,
            "sex": "male",
            "weight_kg": 74.8,
            "height_cm": 178.0,
            "smoker": False,
            "has_diabetes": False,
            "has_hypertension": False,
            "activity_level": "active",
            "sleep_hours_per_night": 6.8,
        },
        "sleep_metrics": {
            "duration_hours": 6.8,
            "breathing_score": 0.76,
            "spo2": 95.7,
            "snore_pct": 0.8,
            "airway_response_signal": 0.06,
        },
        "current_stack_ids": ["strength_maintenance"],
        "n_simulations": 500,
    }

    response = run_web_frontier(payload)

    assert [step["id"] for step in response["decision_sequence"]] == [
        "conservative_airway_support"
    ]
    assert [state["id"] for state in response["decision_states"]] == [
        "conservative_airway_support"
    ]
    frontier_ids = [step["added_intervention"] for step in response["frontier"]]
    assert "head_elevation_nightly" in frontier_ids
    assert "nasacort_nightly" in frontier_ids
    assert "apap_nightly" not in frontier_ids
    assert "oral_appliance_custom" not in frontier_ids
    assert "humidifier_nightly" not in frontier_ids
    assert "mouth_tape_nightly" not in frontier_ids


def test_web_frontier_can_offer_humidifier_when_nasal_dryness_signal_is_strong():
    payload = {
        "profile": {
            "age": 39,
            "sex": "male",
            "weight_kg": 74.8,
            "height_cm": 178.0,
            "smoker": False,
            "has_diabetes": False,
            "has_hypertension": False,
            "activity_level": "active",
            "sleep_hours_per_night": 6.8,
        },
        "sleep_metrics": {
            "duration_hours": 6.8,
            "breathing_score": 0.78,
            "spo2": 95.1,
            "snore_pct": 3.2,
            "airway_response_signal": 0.4,
        },
        "n_simulations": 500,
    }

    response = run_web_frontier(payload)

    support_state = next(
        state
        for state in response["decision_states"]
        if state["id"] == "conservative_airway_support"
    )
    option_ids = {option["id"] for option in support_state["options"]}
    assert "humidifier_nightly" in option_ids


def test_current_conservative_sleep_action_preserves_primary_osa_branch():
    payload = {
        "profile": {
            "age": 39,
            "sex": "male",
            "weight_kg": 74.8,
            "height_cm": 178.0,
            "smoker": False,
            "has_diabetes": False,
            "has_hypertension": False,
            "activity_level": "active",
            "sleep_hours_per_night": 7.0,
        },
        "sleep_metrics": {
            "duration_hours": 6.8,
            "breathing_score": 0.78,
            "spo2": 95.1,
            "snore_pct": 3.2,
            "airway_response_signal": 0.4,
        },
        "current_stack_ids": ["head_elevation_nightly"],
        "n_simulations": 500,
    }

    response = run_web_frontier(payload)

    assert [state["id"] for state in response["decision_states"]] == [
        "primary_osa_therapy_choice"
    ]
    assert [step["id"] for step in response["decision_sequence"]] == [
        "primary_osa_therapy_choice"
    ]
    therapy_state = response["decision_states"][0]
    assert {
        item_id
        for option in therapy_state["options"]
        for item_id in option["added_item_ids"]
    } == {"apap_nightly", "oral_appliance_custom"}


FRONTIER_REQUEST = {
    "profile": {
        "age": 58,
        "sex": "male",
        "weight_kg": 104.0,
        "height_cm": 172.0,
        "smoker": False,
        "has_diabetes": False,
        "has_hypertension": True,
        "activity_level": "sedentary",
        "sleep_hours_per_night": 6.5,
    },
    "current_stack_ids": ["hiit_2x_week"],
    "n_simulations": 400,
}


def test_frontier_ranker_receives_hazard_aware_combination(monkeypatch):
    """The deployed /frontier path must pass the multiplicative-hazard combiner
    to the ranker (not silently fall back to additive QALY summing).
    """
    import optiqal.web_api as web_api

    captured: dict = {}
    original = web_api.rank_interventions_by_marginal_cost_per_qaly

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(web_api, "rank_interventions_by_marginal_cost_per_qaly", spy)

    web_api.build_frontier_response(FRONTIER_REQUEST)

    assert captured.get("item_mortality_hrs"), "ranker did not receive item HRs"
    assert captured.get("preselected") == ["hiit_2x_week"]
    assert "hiit_2x_week" in captured.get("single_qalys", {})
    fn = captured.get("mortality_qaly_fn")
    assert fn is not None, "ranker did not receive a mortality_qaly_fn"
    # The combiner integrates a joint hazard once, so two HR-0.7 effects yield
    # strictly less than twice one HR-0.7 effect (no shared-survival double-count).
    assert fn(0.7 * 0.7) < 2 * fn(0.7)


def test_overlap_shrinks_gains_and_never_refunds_a_harm(monkeypatch):
    """The stack rule must see each item's gain, not its gain net of harm."""
    from optiqal import analyzer, web_api

    seen: dict = {}
    for module, name in (
        (analyzer, "build_stack_interaction_penalty_fn"),
        (web_api, "rank_interventions_by_marginal_cost_per_qaly"),
    ):

        def spy(*args, _original=getattr(module, name), **kwargs):
            seen.update(kwargs)
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)
    # Made up: a current item that raises mortality.
    current = "hiit_2x_week"
    entry = replace(
        CATALOG[current],
        hr_observed=1.3,
        has_direct_mortality_effect=True,
        qol_annual=0.0,
    )
    catalog = {**CATALOG, current: entry}
    monkeypatch.setattr(web_api, "get_catalog", lambda categories=None: catalog)
    # Also made up: the omega-3 items are public.
    omega3 = ["omega3_clo", "omega3_epa_2g"]
    lane = web_api.public_recommendation_lane
    monkeypatch.setattr(
        web_api,
        "public_recommendation_lane",
        lambda item, **kwargs: (
            "consumer_public" if item.id in omega3 else lane(item, **kwargs)
        ),
    )
    web_api.build_frontier_response(
        {**FRONTIER_REQUEST, "current_stack_ids": [current, *omega3]}
    )

    # A mortality loss has no hazard ratio below 1 to carry it, so it adds here.
    assert seen["item_mortality_hrs"][current] == 1.0
    assert seen["item_qol_qalys"][current] == seen["single_qalys"][current] < 0.0
    shared = seen["item_shared_parts"]
    assert shared.keys() == seen["item_qalys"].keys()
    assert sorted(i for i, by_group in shared.items() if by_group) == omega3
    for item_id in omega3:
        assert shared[item_id][OMEGA3_AF_DOSE_BAND_GROUP] < 0.0
        assert shared[item_id][CATALOG[item_id].deaths_group] > 0.0
    harm = {
        item_id: gain - seen["single_qalys"][item_id]
        for item_id, gain in seen["item_qalys"].items()
    }
    assert min(harm.values()) >= -1e-12
    assert harm["semaglutide"] > 0


def test_current_stack_changes_the_next_action():
    payload = {
        "profile": {
            "age": 35,
            "sex": "male",
            "weight_kg": 75.0,
            "height_cm": 175.0,
            "smoker": False,
            "has_diabetes": False,
            "has_hypertension": False,
            "activity_level": "light",
            "sleep_hours_per_night": 7.0,
        },
        "n_simulations": 200,
    }

    initial = run_web_frontier(payload)
    first_id = initial["frontier"][0]["added_intervention"]
    reranked = run_web_frontier({**payload, "current_stack_ids": [first_id]})

    assert first_id not in {step["added_intervention"] for step in reranked["frontier"]}
    assert all(
        first_id in step["selected_interventions"] for step in reranked["frontier"]
    )
    current_item = next(item for item in initial["items"] if item["id"] == first_id)
    expected_candidates = [
        item
        for item in initial["items"]
        if item["id"] != first_id
        and (
            current_item["exclusive_group"] is None
            or item["exclusive_group"] != current_item["exclusive_group"]
        )
    ]
    assert reranked["meta"]["rankable_count"] == len(expected_candidates)


def test_current_stack_rejects_mutually_exclusive_items():
    import optiqal.web_api as web_api

    with pytest.raises(ValueError, match="mutually exclusive"):
        web_api.build_frontier_response(
            {
                "profile": {
                    "age": 35,
                    "sex": "male",
                    "weight_kg": 75.0,
                    "height_cm": 175.0,
                    "smoker": False,
                    "has_diabetes": False,
                    "has_hypertension": False,
                    "activity_level": "light",
                },
                "current_stack_ids": ["hiit_1x_week", "hiit_2x_week"],
                "n_simulations": 100,
            }
        )

    with pytest.raises(ValueError, match="non-public"):
        web_api.build_frontier_response(
            {
                "profile": {
                    "age": 35,
                    "sex": "male",
                    "weight_kg": 75.0,
                    "height_cm": 175.0,
                    "smoker": False,
                    "has_diabetes": False,
                    "has_hypertension": False,
                    "activity_level": "light",
                },
                "current_stack_ids": ["vitamin_d_2000"],
                "n_simulations": 100,
            }
        )


def test_current_statin_leaves_one_starting_rate_for_the_whole_frontier(monkeypatch):
    from optiqal import analyzer, lifecycle, web_api

    answers = {
        **FRONTIER_REQUEST["profile"],
        "age": 65,
        "weight_kg": 82,
        "height_cm": 175,
        "smoker": True,
        "activity_level": "moderate",
    }

    def rate(person):
        return (
            100000
            * lifecycle.annual_death_rates(person.age, person.sex, person).vascular[0]
        )

    profile = web_api._request_profile(answers)
    assert rate(profile) == pytest.approx(347.73, abs=0.01)
    config = analyzer.AnalysisConfig(profile=profile, n_simulations=64)
    direct = analyzer.analyze(config, current_stack=["statin_5mg"])
    assert config.profile is profile
    assert rate(direct.config.profile) == pytest.approx(366.81, abs=0.01)
    seen = {}
    for module, name in (
        (analyzer, "simulate_catalog"),
        (analyzer, "effective_hr_for_mortality_qaly"),
        (analyzer, "mortality_qaly_for_combined_hr"),
    ):

        def watch(*args, _name=name, _original=getattr(module, name), **kwargs):
            person = kwargs["profile"] if _name == "simulate_catalog" else args[0]
            assert seen.setdefault(_name, person) is person
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, watch)

    web_api.build_frontier_response(
        {"profile": answers, "current_stack_ids": ["statin_5mg"], "n_simulations": 64}
    )
    assert len(seen) == 3
    assert all(person is seen["simulate_catalog"] for person in seen.values())
    assert seen["simulate_catalog"] == direct.config.profile


def test_ineligible_public_current_item_remains_visible():
    payload = {
        "profile": {
            "age": 35,
            "sex": "male",
            "weight_kg": 75.0,
            "height_cm": 175.0,
            "smoker": False,
            "has_diabetes": False,
            "has_hypertension": False,
            "activity_level": "light",
            "sleep_hours_per_night": 7.0,
        },
        "current_stack_ids": ["statin_5mg"],
        "n_simulations": 200,
    }

    response = run_web_frontier(payload)
    current_item = next(
        item for item in response["items"] if item["id"] == "statin_5mg"
    )
    assert current_item["public_lane"] == "conditional_public"
    assert current_item["pricing_status"] == "priced"
    assert current_item["annual_cost"] == 120.0
    assert current_item["cost_per_qaly"] is not None


def test_web_frontier_items_carry_confidence_intervals():
    """Every ranked item must expose an 80% interval that brackets its point.

    The engine runs Monte Carlo draws but historically collapsed them to a
    single number; the UI cannot show uncertainty without these fields.

    Uses a higher-risk profile so the frontier surfaces mortality-bearing items
    (e.g. a statin) whose draws have genuine spread — that is where a real
    interval must appear. (For a healthy young profile the frontier only surfaces
    tiny-effect lifestyle items whose modelled effect is near-deterministic, so a
    degenerate interval there is correct, not a placeholder — manufacturing width
    would be fake uncertainty.)
    """
    payload = {
        "profile": {
            "age": 58,
            "sex": "male",
            "weight_kg": 95.0,
            "height_cm": 175.0,
            "smoker": True,
            "has_diabetes": False,
            "has_hypertension": True,
            "activity_level": "light",
            "sleep_hours_per_night": 7.0,
        },
        "n_simulations": 800,
    }

    response = run_web_frontier(payload)
    items = response["items"]
    assert items, "expected ranked items"

    for item in items:
        qaly_ci = item.get("net_qaly_ci")
        days_ci = item.get("net_days_ci")
        assert isinstance(qaly_ci, list) and len(qaly_ci) == 2, (
            f"{item['id']} missing net_qaly_ci"
        )
        assert isinstance(days_ci, list) and len(days_ci) == 2, (
            f"{item['id']} missing net_days_ci"
        )
        assert qaly_ci[0] <= qaly_ci[1], (
            f"{item['id']} net_qaly_ci unordered: {qaly_ci}"
        )
        assert days_ci[0] <= days_ci[1], (
            f"{item['id']} net_days_ci unordered: {days_ci}"
        )
        # days interval is the QALY interval rescaled to days
        assert days_ci[0] == round(qaly_ci[0] * 365.25, 1)
        assert days_ci[1] == round(qaly_ci[1] * 365.25, 1)
        # The interval is the p10/p90 of the net-QALY draws and total_qaly is
        # their mean, so it must bracket the point for every item (degenerate
        # [x, x] brackets x trivially; a [0, 0] placeholder for a non-zero point
        # would fail here).
        assert qaly_ci[0] <= item["total_qaly"] <= qaly_ci[1], (
            f"{item['id']} net_qaly_ci {qaly_ci} does not bracket "
            f"total_qaly {item['total_qaly']}"
        )

    # The mortality-bearing items must carry a genuinely non-degenerate interval
    # (this is what would regress to [0, 0] if the producer stopped emitting real
    # draws). For this profile that includes the statin/GLP-1 lane.
    mortality_items = [it for it in items if abs(it.get("mort_qaly", 0.0)) > 1e-3]
    assert mortality_items, "expected at least one mortality-bearing ranked item"
    assert any(it["net_qaly_ci"][0] < it["net_qaly_ci"][1] for it in mortality_items), (
        "mortality-bearing items have degenerate net_qaly_ci — producer not emitting real draws"
    )
