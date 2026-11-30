"""Preventive catalog items (red-team fix 8): the annual influenza vaccine.

Synthetic profiles and the synthetic health DB from conftest only.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal import preventive_items as pi
from optiqal import protocol_ground_up as pgu
from optiqal.catalog import (
    CATALOG,
    DC_MEDICAID_MANAGED_CARE,
    UNINSURED,
    AccessProfile,
    InsuranceContext,
    public_display_category,
)
from optiqal.harm_annotations import DIRECT_HARM_EVIDENCE
from optiqal.profile import Profile
from optiqal.qol_annotations import GENERAL_QOL_EVIDENCE

FLU = pi.FLU_VACCINE_ID
SYNTHETIC_PROFILE = Profile(40, "male", "normal", "never", False)
N_TEST_SIMULATIONS = 2_000


@pytest.fixture(scope="module", autouse=True)
def _fewer_draws():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pgu, "N_SIMULATIONS", N_TEST_SIMULATIONS)
        yield


@pytest.fixture(scope="module")
def ground_up():
    context = replace(pgu.resolve_protocol_context(None), profile=SYNTHETIC_PROFILE)
    baseline = pgu.load_baseline(context)
    context = pgu.apply_profile_inputs(context, baseline)
    specs = dict(pgu.build_specs(baseline, context))
    specs.update(pgu.build_additional_specs(baseline, context))
    items = {item["id"]: item for item in pgu.load_protocol_items(context)}
    return context, baseline, specs, items


def _estimate(ground_up, item_id, spec=None, context=None):
    base_context, baseline, specs, items = ground_up
    return pgu.estimate_item(
        items[item_id],
        specs[item_id] if spec is None else spec,
        baseline,
        base_context if context is None else context,
        include_draws=True,
    )


# --- the catalog entry ----------------------------------------------------


def test_flu_vaccine_is_a_null_catalog_shell_with_a_sourced_harm():
    entry = CATALOG[FLU]
    assert entry.category == "rx_candidate"
    assert pgu.status_for_category(entry.category) in pgu.ACTIONABLE_STATUSES
    # The generic entry carries no typed benefit claim; the ground-up spec does.
    assert entry.hr_observed == 1.0
    assert entry.qol_annual == 0.0
    assert entry.annual_cost == pytest.approx(21.08 + 22.04)
    assert [harm.id for harm in entry.harm_effects] == ["post_vaccination_fever"]
    assert DIRECT_HARM_EVIDENCE[(FLU, "post_vaccination_fever")].sourced
    assert public_display_category(entry) == "service"
    assert entry.access_profile.aca_preventive


def test_fever_harm_is_the_cochrane_excess_times_the_ari_qald():
    assert pi.FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS == pytest.approx(
        (0.023 - 0.015) * 0.34 / 365.0
    )


# --- the ground-up value --------------------------------------------------


def test_flu_vaccine_appears_in_ground_up_with_a_positive_finite_value(ground_up):
    _, _, specs, items = ground_up
    assert FLU in specs and FLU in items
    assert pgu.is_actionable_item(items[FLU])
    estimate = _estimate(ground_up, FLU)
    for key in ("total_qaly", "mortality_qaly", "general_qol_qaly", "direct_harm_qaly"):
        assert math.isfinite(estimate[key]), key
    # Fewer cases and deaths: both benefit legs are positive, the fever harm
    # negative, and the net is a benefit.
    assert estimate["mortality_qaly"] > 0
    assert estimate["general_qol_qaly"] > 0
    assert estimate["direct_harm_qaly"] < 0
    assert estimate["total_qaly"] > 0
    assert estimate["within_range"]
    guard = estimate["qol_evidence"]["general_qol"]
    assert guard["anchor"] == "published_delta"
    assert guard["multiplier_mean"] == pytest.approx(
        GENERAL_QOL_EVIDENCE[FLU].multiplier_mean
    )
    assert f"age {SYNTHETIC_PROFILE.age}" in estimate["personalization"]


def test_flu_vaccine_spec_applies_the_mortality_study_quality_shrinkage(ground_up):
    context, baseline, specs, _ = ground_up
    spec = specs[FLU]
    raw = spec.model_details["flu_vaccine"]["observed_hr_before_shrinkage"]
    assert raw < 1.0
    # meta_analysis_rcts keeps 80% of the log HR.
    assert math.log(spec.observed_hr) == pytest.approx(0.8 * math.log(raw))
    assert (spec.conf_alpha, spec.conf_beta) == (3.75, 4.0)


def test_null_vaccine_effect_gives_exactly_zero_benefit(ground_up):
    context, baseline, _, _ = ground_up
    spec = pgu.build_flu_vaccine_spec(baseline, context, vaccine_rr=1.0)
    assert spec.observed_hr == 1.0
    assert spec.qol_annual == 0.0
    estimate = _estimate(ground_up, FLU, spec=spec)
    assert estimate["mortality_qaly"] == 0.0
    assert estimate["general_qol_qaly"] == 0.0
    # Only the sourced fever harm is left.
    assert estimate["total_qaly"] == pytest.approx(estimate["direct_harm_qaly"])


def test_flu_value_rises_with_the_season_burden(ground_up):
    context, baseline, _, _ = ground_up
    totals = [
        _estimate(
            ground_up,
            FLU,
            spec=pgu.build_flu_vaccine_spec(
                baseline, context, burden_multiplier=multiplier
            ),
        )["total_qaly"]
        for multiplier in (0.0, 0.5, 1.0, 2.0)
    ]
    assert totals == sorted(totals)
    assert totals[0] < 0 < totals[-1]


@settings(max_examples=60, deadline=None)
@given(
    age=st.integers(min_value=18, max_value=90),
    sex=st.sampled_from(["male", "female"]),
    low=st.floats(min_value=0.0, max_value=3.0),
    high=st.floats(min_value=0.0, max_value=3.0),
)
def test_flu_parameters_are_monotone_in_attack_rate(age, sex, low, high):
    low, high = sorted((low, high))
    profile = Profile(age, sex, "normal", "never", False)
    mild = pi.flu_vaccine_parameters(profile, burden_multiplier=low)
    heavy = pi.flu_vaccine_parameters(profile, burden_multiplier=high)
    assert 0.0 <= mild.qol_annual <= heavy.qol_annual
    assert 1.0 >= mild.observed_hr >= heavy.observed_hr > 0.0
    assert math.isfinite(heavy.log_sd) and heavy.log_sd >= 0.0


@settings(max_examples=40, deadline=None)
@given(
    age=st.integers(min_value=18, max_value=85),
    sex=st.sampled_from(["male", "female"]),
)
def test_flu_parameters_follow_the_cdc_age_bands(age, sex):
    profile = Profile(age, sex, "normal", "never", False)
    params = pi.flu_vaccine_parameters(profile)
    assert params.years[0].age == age
    illness, deaths, _ = pi.flu_burden_for_age(age)
    assert params.years[0].illness_per_100k == illness
    assert params.years[0].deaths_per_100k == deaths
    for row in params.years:
        assert row.qol_gain_qaly == pytest.approx(
            pi.flu_burden_for_age(row.age)[0] / 1e5 * (1 - 0.41) * 1.74 / 365.0
        )


# --- harms ----------------------------------------------------------------


def test_sourced_fever_harm_is_not_shrunk_under_any_guard(ground_up):
    context, _, _, _ = ground_up
    harms = {
        mode: _estimate(ground_up, FLU, context=replace(context, harm_guard=mode))[
            "direct_harm_qaly"
        ]
        for mode in ("symmetric", "symmetric_floor", "benefits_only")
    }
    assert harms["symmetric"] == harms["symmetric_floor"] == harms["benefits_only"]
    assert harms["symmetric"] < 0


# --- insurance ------------------------------------------------------------


def test_flu_pricing_under_each_insurance_context():
    entry = CATALOG[FLU]
    sticker = entry.annual_cost
    access = entry.access_profile
    likely_denial = UNINSURED.denial_rate["likely"]
    got_sticker, got_patient = pgu.item_annual_costs(FLU, sticker, UNINSURED)
    assert got_sticker is sticker and got_patient is sticker
    assert DC_MEDICAID_MANAGED_CARE.patient_cost(sticker, access) == pytest.approx(
        sticker * likely_denial
    )
    aca_plan = InsuranceContext(name="aca", cost_share=0.4, covers_aca_preventive=True)
    plain_plan = InsuranceContext(name="plain", cost_share=0.4)
    assert aca_plan.patient_cost(sticker, access) == pytest.approx(
        sticker * likely_denial
    )
    assert plain_plan.patient_cost(sticker, access) == pytest.approx(
        sticker * ((1 - likely_denial) * 0.4 + likely_denial)
    )
    # The flag only touches ACA preventive items.
    other = CATALOG["apap_nightly"]
    assert aca_plan.patient_cost(
        other.annual_cost, other.access_profile
    ) == plain_plan.patient_cost(other.annual_cost, other.access_profile)


def test_aca_coverage_flag_is_not_a_sticker_perspective():
    assert pgu.is_sticker_perspective(UNINSURED)
    assert not pgu.is_sticker_perspective(
        InsuranceContext(name="aca", cost_share=1.0, covers_aca_preventive=True)
    )
    payload = pgu.cost_perspective_payload(UNINSURED)
    assert payload["covers_aca_preventive"] is False


ACCESS_TIERS = (
    "behavioral",
    "otc",
    "generic_rx",
    "brand_rx_prior_auth",
    "dme_rx",
    "specialist_device",
    "cash_pay",
)


@settings(max_examples=200, deadline=None)
@given(
    sticker=st.floats(min_value=0.0, max_value=1e5, allow_nan=False),
    tier=st.sampled_from(ACCESS_TIERS),
    outlook=st.sampled_from(("na", "likely", "mixed", "unlikely")),
    aca=st.booleans(),
    cost_share=st.floats(min_value=0.0, max_value=1.0),
)
def test_aca_coverage_never_raises_a_price(sticker, tier, outlook, aca, cost_share):
    access = AccessProfile(tier=tier, coverage_outlook=outlook, aca_preventive=aca)
    covered = InsuranceContext(
        name="aca", cost_share=cost_share, covers_aca_preventive=True
    )
    plain = InsuranceContext(name="plain", cost_share=cost_share)
    with_flag = covered.patient_cost(sticker, access)
    without = plain.patient_cost(sticker, access)
    assert 0.0 <= with_flag <= without <= sticker + 1e-9
    if not aca:
        assert with_flag == without
    # The uninsured default ignores the item flag entirely.
    expected = float(sticker) if sticker > 0 else 0.0
    assert UNINSURED.patient_cost(sticker, access) == expected


def test_insurance_moves_cost_not_qalys(ground_up):
    context, _, _, _ = ground_up
    cash = _estimate(ground_up, FLU)
    covered = _estimate(
        ground_up,
        FLU,
        context=replace(
            context,
            insurance=InsuranceContext(
                name="aca", cost_share=0.4, covers_aca_preventive=True
            ),
        ),
    )
    np.testing.assert_array_equal(cash["_total_draws"], covered["_total_draws"])
    assert covered["patient_annual_cost"] < cash["patient_annual_cost"]
    assert covered["sticker_annual_cost"] == cash["sticker_annual_cost"]


# --- state decisions ------------------------------------------------------


def _state_rows(ground_up, statuses):
    context, baseline, specs, items = ground_up
    protocol_items = [
        {**items[item_id], "status": status} for item_id, status in statuses.items()
    ]
    estimates = {item_id: _estimate(ground_up, item_id) for item_id in statuses}
    rows = pgu.build_state_marginal_decision_table(
        protocol_items, estimates, specs, context, baseline
    )
    return {row["id"]: row for row in rows}


def test_flu_drop_is_negated_add(ground_up):
    added = _state_rows(ground_up, {FLU: "considering", "vitamin_d_2000": "taking"})
    dropped = _state_rows(ground_up, {FLU: "taking", "vitamin_d_2000": "taking"})
    add, drop = added[FLU], dropped[FLU]
    assert add["action"] == "add" and drop["action"] == "drop"
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == -add["delta_cost"]
    assert add["delta_qaly"] > 0
