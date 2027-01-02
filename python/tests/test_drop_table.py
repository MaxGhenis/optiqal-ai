"""The drop table prices an item by what the stack loses and saves without it."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal import CATALOG
from optiqal.catalog import OMEGA3_AF_DOSE_BAND_GROUP
from optiqal.protocol_ground_up import (
    StackSpec,
    build_state_marginal_decision_table,
    evaluate_protocol_state,
    resolved_context,
)
from optiqal.simulate import QalyDraws

CARDIO_IDS = (
    "statin_5mg",
    "metformin_500mg",
    "garlic_1200",
    "cocoa_flavanols_500",
    "omega3_clo",
    "omega3_epa_2g",
    "magnesium_200",
)


def _fake_estimate(item_id: str, qaly: float, index: int, person) -> dict:
    rng = np.random.default_rng(500 + index)
    rest = rng.normal(loc=qaly, scale=0.003, size=pgu.N_SIMULATIONS)
    # Of the two omega-3 items, a stack charges the higher dose alone.
    af_charge = {OMEGA3_AF_DOSE_BAND_GROUP: np.full(pgu.N_SIMULATIONS, -0.0002)}
    qaly_draws = QalyDraws(rest, af_charge if item_id.startswith("omega3") else {})
    draws = qaly_draws.net()
    return {
        "id": item_id,
        "name": CATALOG[item_id].name,
        "total_qaly": round(float(np.mean(draws)), 4),
        "modeled_total_cost": 100.0 * (index + 1),
        "cost_per_qaly": round(100.0 * (index + 1) / qaly),
        "reference_case_status": "reference_case",
        "qaly_lineage": {"issues": []},
        "_risk_person": person,
        "_qaly_draws": qaly_draws,
        "_total_draws": draws,
        "_benefit_overlap_qaly": max(qaly, 0.0),
        "_non_sleep_benefit_overlap_qaly": max(qaly, 0.0),
    }


def test_an_item_that_costs_nothing_to_keep_costs_zero():
    """And not minus zero, which prints as -0.0 in the JSON file."""
    estimates, specs, context = _cardio_inputs([0.002] * len(CARDIO_IDS))
    estimates["statin_5mg"]["modeled_total_cost"] = 0.0
    rows = build_state_marginal_decision_table(
        [{"id": i, "status": "taking"} for i in CARDIO_IDS], estimates, specs, context
    )
    kept = {row["id"]: row["continue_in_stack_cost"] for row in rows}
    assert str(kept.pop("statin_5mg")) == "0.0"
    for item_id, cost in kept.items():
        assert cost == estimates[item_id]["modeled_total_cost"]


def _cardio_inputs(qalys):
    context = resolved_context(None, {})
    estimates = {
        item_id: _fake_estimate(item_id, q, i, context.person)
        for i, (item_id, q) in enumerate(zip(CARDIO_IDS, qalys))
    }
    specs = {
        item_id: StackSpec(item_id, person=context.person, low_qaly=-1.0, high_qaly=1.0)
        for item_id in CARDIO_IDS
    }
    return estimates, specs, context


qalys_strategy = st.lists(
    st.floats(min_value=0.0005, max_value=0.01),
    min_size=len(CARDIO_IDS),
    max_size=len(CARDIO_IDS),
)


@settings(max_examples=25, deadline=None)
@given(
    qalys=qalys_strategy,
    current=st.sets(st.sampled_from(CARDIO_IDS), min_size=2),
)
def test_drop_equals_minus_add_in_full_state(qalys, current):
    estimates, specs, context = _cardio_inputs(qalys)
    with_x = [
        {"id": item_id, "status": "taking" if item_id in current else "considering"}
        for item_id in CARDIO_IDS
    ]
    target = sorted(current)[0]
    without_x = [
        {
            "id": row["id"],
            "status": "considering" if row["id"] == target else row["status"],
        }
        for row in with_x
    ]
    drop = next(
        row
        for row in build_state_marginal_decision_table(
            with_x, estimates, specs, context
        )
        if row["id"] == target
    )
    add = next(
        row
        for row in build_state_marginal_decision_table(
            without_x, estimates, specs, context
        )
        if row["id"] == target
    )
    assert drop["action"] == "drop" and add["action"] == "add"
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == pytest.approx(-add["delta_cost"], abs=1e-9)

    rest = [
        item_id for item_id in CARDIO_IDS if item_id in current and item_id != target
    ]
    full = evaluate_protocol_state(sorted(current), estimates, specs, context)
    added = evaluate_protocol_state(rest + [target], estimates, specs, context)
    without = evaluate_protocol_state(rest, estimates, specs, context)
    drop_raw = float(np.mean(without["_draws"] - full["_draws"]))
    add_raw = float(np.mean(added["_draws"] - without["_draws"]))
    assert drop_raw == -add_raw
    assert full["stack_interaction_qaly"] == added["stack_interaction_qaly"]


@settings(max_examples=25, deadline=None)
@given(qalys=qalys_strategy)
def test_drop_table_in_stack_cost_per_qaly_identity(qalys):
    """In-stack $/QALY = cost dropping saves / QALY the stack loses."""
    estimates, specs, context = _cardio_inputs(qalys)
    protocol_items = [{"id": item_id, "status": "taking"} for item_id in CARDIO_IDS]
    full = evaluate_protocol_state(list(CARDIO_IDS), estimates, specs, context)
    for row in build_state_marginal_decision_table(
        protocol_items, estimates, specs, context
    ):
        without = evaluate_protocol_state(
            [item_id for item_id in CARDIO_IDS if item_id != row["id"]],
            estimates,
            specs,
            context,
        )
        lost_qaly = float(np.mean(full["_draws"] - without["_draws"]))
        saved_cost = float(full["modeled_total_cost"]) - float(
            without["modeled_total_cost"]
        )
        assert row["in_stack_cost_per_qaly"] == pgu.marginal_cost_per_qaly(
            saved_cost, lost_qaly
        )
        assert row["action"] == "drop"
        assert row["continue_in_stack_qaly"] == -row["drop_qaly"]
        assert row["continue_in_stack_cost"] == pytest.approx(
            estimates[row["id"]]["modeled_total_cost"], abs=0.01
        )
        alone = evaluate_protocol_state([row["id"]], estimates, specs, context)
        assert row["standalone_cost_per_qaly"] == pgu.marginal_cost_per_qaly(
            float(alone["modeled_total_cost"]), float(np.mean(alone["_draws"]))
        )
        if lost_qaly <= 0:
            assert row["in_stack_cost_per_qaly"] is None
        else:
            assert row["in_stack_cost_per_qaly"] == round(saved_cost / lost_qaly)
        assert row["continue_in_stack_qaly"] == round(lost_qaly, 4)


def test_drop_table_labels_in_stack_and_standalone_columns():
    rows = [
        {
            "name": "Kept",
            "status": "taking",
            "drop_qaly": -0.002,
            "drop_days": -0.7,
            "p_drop_benefit": 0.2,
            "continue_total_qaly": 0.006,
            "continue_in_stack_qaly": 0.002,
            "continue_in_stack_cost": 1000.0,
            "in_stack_cost_per_qaly": 500_000,
            "in_stack_cost_label": "priced",
            "standalone_cost_per_qaly": 166_667,
            "standalone_cost_label": "priced",
            "standalone_total_cost": 1000.0,
            "reference_case_status": "reference_case",
        },
        {
            "name": "Hurts",
            "status": "taking",
            "drop_qaly": 0.001,
            "drop_days": 0.4,
            "p_drop_benefit": 0.7,
            "continue_total_qaly": 0.003,
            "continue_in_stack_qaly": -0.001,
            "continue_in_stack_cost": 400.0,
            "in_stack_cost_per_qaly": None,
            "in_stack_cost_label": "net negative",
            "standalone_cost_per_qaly": 133_333,
            "standalone_cost_label": "priced",
            "standalone_total_cost": 400.0,
            "reference_case_status": "reference_case",
        },
    ]
    lines = pgu.render_current_stack_drop_table(rows)
    assert "In-stack $/QALY" in lines[0] and "Standalone $/QALY" in lines[0]
    assert "| $500,000 | $166,667 |" in lines[2]
    assert "| net negative | $133,333 |" in lines[3]
