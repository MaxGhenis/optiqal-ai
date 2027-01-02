"""Insurance-aware costing on the personalized ground-up path.

``catalog.InsuranceContext`` already prices the catalog path at expected
out-of-pocket cost. The ground-up path used to cost every item at cash retail,
so devices and prescriptions were priced at sticker there even when a payer
covers them. These tests pin that ``ProtocolContext.insurance`` reaches every
ground-up cost, and that the default ``UNINSURED`` context is an exact no-op.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal.catalog import (
    CATALOG,
    DC_MEDICAID_MANAGED_CARE,
    UNINSURED,
    AccessProfile,
    InsuranceContext,
)
from optiqal.protocol_ground_up import (
    build_additional_specs,
    build_specs,
    build_state_marginal_decision_table,
    cost_per_qaly,
    cost_perspective_payload,
    estimate_item,
    evaluate_protocol_state,
    item_annual_costs,
    load_baseline,
    load_protocol_items,
    modeled_total_cost,
    resolve_protocol_context,
)
from optiqal.sleep_stack import optimize_sleep_stack

COVERABLE_IDS = (
    "apap_nightly",
    "oral_appliance_custom",
    "daridorexant_25mg",
    "lemborexant_5mg",
    "suvorexant_10mg",
    "trazodone_50mg",
    "doxepin_3mg",
)
UNCOVERABLE_IDS = ("magnesium_200", "garlic_1200", "nasacort_nightly")

ACCESS_TIERS = (
    "behavioral",
    "otc",
    "generic_rx",
    "brand_rx_prior_auth",
    "dme_rx",
    "specialist_device",
    "cash_pay",
)
OUTLOOKS = ("na", "likely", "mixed", "unlikely")


@pytest.fixture(scope="module")
def pipeline():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    items = {item["id"]: item for item in load_protocol_items()}
    return baseline, specs, items


def _estimates(pipeline, context, item_ids):
    baseline, specs, items = pipeline
    return {
        item_id: estimate_item(
            items[item_id], specs[item_id], baseline, context, include_draws=True
        )
        for item_id in item_ids
    }


# --- the conversion -------------------------------------------------------


def test_default_protocol_context_is_uninsured():
    assert pgu.DEFAULT_PROTOCOL_CONTEXT.insurance is UNINSURED
    assert resolve_protocol_context(None).insurance is UNINSURED


def test_uninsured_keeps_every_authored_price_exactly():
    """Every protocol item: same value, same type, so the JSON is unchanged."""
    for item in load_protocol_items():
        sticker = item["annual_cost"]
        got_sticker, got_patient = item_annual_costs(item["id"], sticker, UNINSURED)
        assert got_sticker is sticker
        assert got_patient is sticker
        for years in (0.5, 10, 15.3, 40):
            assert modeled_total_cost(got_patient, years) == modeled_total_cost(
                sticker, years
            )


def test_uninsured_estimates_reproduce_the_cash_cost_formula(pipeline, monkeypatch):
    """Every item's cost and $/QALY match the pre-insurance formula exactly."""
    monkeypatch.setattr(pgu, "N_SIMULATIONS", 400)
    baseline, specs, items = pipeline
    context = replace(resolve_protocol_context(None), insurance=UNINSURED)
    for item_id, item in items.items():
        estimate = estimate_item(
            item, specs[item_id], baseline, context, include_draws=True
        )
        years = estimate["assumptions"]["cost_years"]
        old_total = modeled_total_cost(item["annual_cost"], years)
        old_cpq = cost_per_qaly(old_total, float(np.mean(estimate["_total_draws"])))
        assert estimate["modeled_total_cost"] == round(old_total, 2), item_id
        assert estimate["cost_per_qaly"] == (
            None if old_cpq is None else round(old_cpq)
        ), item_id
        assert estimate["annual_cost"] == item["annual_cost"]
        assert estimate["sticker_annual_cost"] == estimate["patient_annual_cost"]
        assert estimate["insurance_context"] == "cash_price"


@settings(max_examples=200, deadline=None)
@given(
    sticker=st.floats(min_value=0.0, max_value=1e6, allow_nan=False),
    tier=st.sampled_from(ACCESS_TIERS),
    outlook=st.sampled_from(OUTLOOKS),
    denial=st.fixed_dictionaries(
        {key: st.floats(min_value=0.0, max_value=1.0) for key in OUTLOOKS}
    ),
)
def test_sticker_contexts_never_change_a_price(sticker, tier, outlook, denial):
    """cost_share 1 means every claim costs sticker, whatever the denial prior."""
    context = InsuranceContext(name="any_sticker", cost_share=1.0, denial_rate=denial)
    access = AccessProfile(tier=tier, coverage_outlook=outlook)
    expected = float(sticker) if sticker > 0 else 0.0
    assert context.patient_cost(sticker, access) == expected
    assert pgu.is_sticker_perspective(context)


def test_a_plan_that_pays_for_no_catalog_item_is_at_sticker():
    """No item has the outlook "unlikely", so this plan lowers no price."""
    plan = InsuranceContext(name="odd", cost_share=0.5, denial_rate={"unlikely": 0.2})
    assert pgu.is_sticker_perspective(plan)
    assert not pgu.is_sticker_perspective(
        InsuranceContext(name="some", cost_share=0.5, denial_rate={"mixed": 0.2})
    )


@settings(max_examples=200, deadline=None)
@given(
    item_id=st.sampled_from(sorted(CATALOG)),
    sticker=st.floats(min_value=0.0, max_value=1e5, allow_nan=False),
    low=st.floats(min_value=0.0, max_value=1.0),
    high=st.floats(min_value=0.0, max_value=1.0),
)
def test_patient_cost_is_bounded_and_monotone_in_cost_share(
    item_id, sticker, low, high
):
    low, high = sorted((low, high))
    cheap = InsuranceContext(name="cheap", cost_share=low)
    dear = InsuranceContext(name="dear", cost_share=high)
    _, cheap_cost = item_annual_costs(item_id, sticker, cheap)
    _, dear_cost = item_annual_costs(item_id, sticker, dear)
    assert 0.0 <= cheap_cost <= dear_cost <= sticker + 1e-9


# --- the ground-up path ---------------------------------------------------


def test_medicaid_lowers_coverable_costs_and_leaves_qalys_alone(pipeline):
    ids = COVERABLE_IDS + UNCOVERABLE_IDS
    base = resolve_protocol_context(None)
    cash = _estimates(pipeline, base, ids)
    covered = _estimates(
        pipeline, replace(base, insurance=DC_MEDICAID_MANAGED_CARE), ids
    )
    for item_id in ids:
        c, m = cash[item_id], covered[item_id]
        # QALYs are clinical; price must not move them.
        assert m["total_qaly"] == c["total_qaly"]
        assert m["p_benefit"] == c["p_benefit"]
        np.testing.assert_array_equal(m["_total_draws"], c["_total_draws"])
        # The sticker is still reported so the discount is auditable.
        assert m["sticker_annual_cost"] == c["sticker_annual_cost"]
        years = m["assumptions"]["cost_years"]
        assert m["modeled_total_cost"] == round(
            modeled_total_cost(m["patient_annual_cost"], years), 2
        )
        assert m["annual_cost"] == m["patient_annual_cost"]
        assert m["insurance_context"] == "dc_medicaid_managed_care"
    for item_id in COVERABLE_IDS:
        assert covered[item_id]["patient_annual_cost"] < cash[item_id]["annual_cost"]
        assert (
            covered[item_id]["modeled_total_cost"] < cash[item_id]["modeled_total_cost"]
        )
    for item_id in UNCOVERABLE_IDS:
        assert covered[item_id]["patient_annual_cost"] == cash[item_id]["annual_cost"]
        assert (
            covered[item_id]["modeled_total_cost"]
            == cash[item_id]["modeled_total_cost"]
        )


def test_state_drop_and_add_costs_use_the_patient_price(pipeline):
    """Full-state costs and the drop table reach insurance through estimates."""
    _, specs, _ = pipeline
    context = replace(
        resolve_protocol_context(None), insurance=DC_MEDICAID_MANAGED_CARE
    )
    context = pgu.apply_profile_inputs(context, pipeline[0])
    ids = ("apap_nightly", "magnesium_200", "trazodone_50mg")
    estimates = _estimates(pipeline, context, ids)
    protocol_items = [
        {"id": "apap_nightly", "status": "testing"},
        {"id": "magnesium_200", "status": "taking"},
        {"id": "trazodone_50mg", "status": "considering"},
    ]
    state = evaluate_protocol_state(
        ["apap_nightly", "magnesium_200"], estimates, specs, context
    )
    assert state["modeled_total_cost"] == pytest.approx(
        estimates["apap_nightly"]["modeled_total_cost"]
        + estimates["magnesium_200"]["modeled_total_cost"],
        abs=0.01,
    )
    rows = {
        row["id"]: row
        for row in build_state_marginal_decision_table(
            protocol_items, estimates, specs, context
        )
    }
    apap = rows["apap_nightly"]
    assert apap["action"] == "drop"
    assert apap["delta_cost"] == pytest.approx(
        -estimates["apap_nightly"]["modeled_total_cost"], abs=0.01
    )
    assert apap["patient_annual_cost"] < apap["sticker_annual_cost"]
    trazodone = rows["trazodone_50mg"]
    assert trazodone["action"] == "add"
    assert trazodone["delta_cost"] == pytest.approx(
        estimates["trazodone_50mg"]["modeled_total_cost"], abs=0.01
    )


def test_cost_perspective_payload_names_the_context():
    cash = cost_perspective_payload(UNINSURED)
    assert cash["insurance_context"] == "cash_price"
    assert cash["perspective"] == "sticker"
    # A plan that leaves the whole price to the person is no different, by any name.
    no_help = replace(DC_MEDICAID_MANAGED_CARE, cost_share=1.0)
    assert cost_perspective_payload(no_help)["perspective"] == "sticker"
    # So is one that denies every claim, though it would pay well.
    denies_all = replace(DC_MEDICAID_MANAGED_CARE, denial_rate={})
    assert cost_perspective_payload(denies_all)["perspective"] == "sticker"
    for little_help in (
        replace(DC_MEDICAID_MANAGED_CARE, cost_share=0.99),
        replace(DC_MEDICAID_MANAGED_CARE, denial_rate={"mixed": 0.99}),
    ):
        assert cost_perspective_payload(little_help)["perspective"] != "sticker"
    covered = cost_perspective_payload(DC_MEDICAID_MANAGED_CARE)
    assert covered["insurance_context"] == "dc_medicaid_managed_care"
    assert covered["perspective"] == "patient_out_of_pocket"
    assert covered["denial_rate"] == dict(DC_MEDICAID_MANAGED_CARE.denial_rate)
    assert "health-sector" in covered["note"]


def test_sleep_stack_labels_the_insurance_perspective(pipeline):
    ids = ("apap_nightly", "oral_appliance_custom", "magnesium_200")
    protocol_items = [
        {"id": "apap_nightly", "name": "APAP", "status": "considering"},
        {"id": "oral_appliance_custom", "name": "OA", "status": "considering"},
        {"id": "magnesium_200", "name": "Mg", "status": "taking"},
    ]
    _, specs, _ = pipeline
    base = pgu.apply_profile_inputs(resolve_protocol_context(None), pipeline[0])
    labels = {}
    for context in (base, replace(base, insurance=DC_MEDICAID_MANAGED_CARE)):
        estimates = _estimates(pipeline, context, ids)
        result = optimize_sleep_stack(
            protocol_items,
            estimates,
            specs,
            context,
            universe_ids=list(ids),
            wtps=(200_000,),
            top_n=3,
            p_best_top_k=3,
        )
        labels[context.insurance.name] = result["perspective"]
    assert labels == {
        "cash_price": "cash",
        "dc_medicaid_managed_care": "patient_out_of_pocket:dc_medicaid_managed_care",
    }
