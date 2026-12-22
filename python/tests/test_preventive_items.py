"""Preventive catalog items (red-team fix 8): flu vaccine, BP cuff, alcohol.

Synthetic profiles and the synthetic health DB from conftest only.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import assume, given, settings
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
from optiqal.sleep_items import CBT_I_ID, SLEEP_EXTENSION_ID, ZOLPIDEM_MOTN_ID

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


# --- ground-up-only: the null shells stay out of the generic analysis -----

CATALOG_CATEGORIES = sorted({entry.category for entry in CATALOG.values()})


SHELL_IDS = {
    *pi.PREVENTIVE_ITEM_IDS,
    CBT_I_ID,
    SLEEP_EXTENSION_ID,
    ZOLPIDEM_MOTN_ID,
}


def test_ground_up_only_entries_are_exactly_the_null_shells():
    shells = {item_id for item_id, e in CATALOG.items() if e.ground_up_only}
    assert shells == SHELL_IDS
    for item_id in shells:
        entry = CATALOG[item_id]
        assert entry.hr_observed == 1.0 and entry.qol_annual == 0.0
        assert not any((entry.sleep_component_relief or {}).values())


@settings(max_examples=60, deadline=None)
@given(
    categories=st.one_of(
        st.none(),
        st.lists(st.sampled_from(CATALOG_CATEGORIES), unique=True),
    ),
    exercise_model=st.sampled_from(["measured", "legacy"]),
)
def test_get_catalog_leaves_ground_up_only_entries_out(categories, exercise_model):
    from optiqal.catalog import get_catalog

    generic = get_catalog(categories, exercise_model=exercise_model)
    full = get_catalog(
        categories, exercise_model=exercise_model, include_ground_up_only=True
    )
    assert not any(entry.ground_up_only for entry in generic.values())
    # Leaving them out removes exactly the ground-up-only entries, nothing else.
    assert generic == {
        item_id: entry for item_id, entry in full.items() if not entry.ground_up_only
    }
    if categories is None and exercise_model == "measured":
        assert full == CATALOG


def test_generic_analysis_never_lists_the_null_shells():
    """The protocol page generator lists analyze().item_results by category.

    A null shell there would read as the item's value (the flu vaccine as net
    harmful from its fever harm alone; alcohol as an item being considered).
    """
    from optiqal.analyzer import AnalysisConfig, analyze
    from optiqal.catalog import simulate_catalog

    ids = SHELL_IDS
    categories = sorted({CATALOG[item_id].category for item_id in ids})
    result = analyze(
        AnalysisConfig(
            profile=SYNTHETIC_PROFILE, n_simulations=200, categories=categories
        )
    )
    listed = {row["id"] for row in result.item_results}
    assert listed and not ids & listed
    rows = simulate_catalog(SYNTHETIC_PROFILE, n_simulations=200, categories=categories)
    assert rows and not ids & {row["id"] for row in rows}
    # Passing the entries explicitly still simulates them (the caller's choice).
    explicit = simulate_catalog(
        SYNTHETIC_PROFILE,
        n_simulations=200,
        catalog_entries={item_id: CATALOG[item_id] for item_id in ids},
    )
    assert {row["id"] for row in explicit} == ids


def test_ground_up_path_keeps_the_ground_up_only_items(ground_up):
    _, _, specs, items = ground_up
    for item_id in pi.PREVENTIVE_ITEM_IDS:
        assert item_id in items and item_id in specs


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


def test_flu_attack_rate_switch_moves_only_the_qol_leg(ground_up):
    context, baseline, specs, _ = ground_up
    assert pgu.ProtocolContext.__dataclass_fields__["flu_attack_rate"].default == (
        "cdc"
    )
    assert specs[FLU] == pgu.build_flu_vaccine_spec(baseline, context)
    trial = pgu.build_flu_vaccine_spec(
        baseline, replace(context, flu_attack_rate="trial_control")
    )
    assert trial == pgu.build_flu_vaccine_spec(
        baseline, context, attack_rate="trial_control"
    )
    assert trial.observed_hr == specs[FLU].observed_hr
    assert trial.log_sd == specs[FLU].log_sd
    assert 0.0 < trial.qol_annual < specs[FLU].qol_annual
    assert trial.model_details["flu_vaccine"]["attack_rate"] == "trial_control"
    assert "control-arm" in trial.personalization
    with pytest.raises(ValueError, match="attack_rate"):
        pgu.build_flu_vaccine_spec(
            baseline, replace(context, flu_attack_rate="surveillance")
        )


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
    attack_rate=st.sampled_from(pi.FLU_ATTACK_RATES),
)
def test_flu_parameters_are_monotone_in_attack_rate(age, sex, low, high, attack_rate):
    low, high = sorted((low, high))
    profile = Profile(age, sex, "normal", "never", False)
    mild = pi.flu_vaccine_parameters(
        profile, burden_multiplier=low, attack_rate=attack_rate
    )
    heavy = pi.flu_vaccine_parameters(
        profile, burden_multiplier=high, attack_rate=attack_rate
    )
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
        rr = 0.41 if row.age < 65 else 0.42
        assert row.vaccine_rr == rr
        assert row.qol_gain_qaly == pytest.approx(
            pi.flu_burden_for_age(row.age)[0] / 1e5 * (1 - rr) * 1.74 / 365.0
        )


@pytest.mark.parametrize(
    "age,rr,ci,control",
    [
        (10, 0.41, (0.36, 0.47), 0.023),
        (16, 0.41, (0.36, 0.47), 0.023),
        (40, 0.41, (0.36, 0.47), 0.023),
        (64, 0.41, (0.36, 0.47), 0.023),
        (65, 0.42, (0.27, 0.66), 0.06),
        (90, 0.42, (0.27, 0.66), 0.06),
    ],
)
def test_flu_rr_by_age_is_the_cochrane_review_for_that_population(age, rr, ci, control):
    # Healthy adults 16-65 (PMID 29388196) below 65; adults 65+ (PMID
    # 29388197) from 65.
    assert pi.flu_vaccine_efficacy_for_age(age) == (rr, ci, control)


def test_flu_horizon_switches_to_the_elderly_rr_at_65():
    profile = Profile(60, "male", "normal", "never", False)
    params = pi.flu_vaccine_parameters(profile)
    assert [(row.age, row.vaccine_rr) for row in params.years] == [
        (60.0 + t, 0.41 if t < 5 else 0.42) for t in range(10)
    ]
    single = pi.flu_vaccine_parameters(profile, vaccine_rr=pi.FLU_VACCINE_RR)
    assert {row.vaccine_rr for row in single.years} == {0.41}
    # 0.42 averts slightly less than 0.41 in the 65+ seasons.
    assert params.observed_hr > single.observed_hr
    assert params.qol_annual < single.qol_annual


def _first_form_flu(profile, horizon_years=10, discount_rate=0.03):
    """flu_vaccine_parameters as commit 9d68bd52 computed it (reference copy)."""
    from optiqal.lifecycle import get_mortality_rate
    from optiqal.sleep_overlap import mortality_exposure_weights

    weights = mortality_exposure_weights(profile, 1.0, discount_rate)
    n_years = min(horizon_years, len(weights))
    averted = 1.0 - 0.41
    qol, log_hr = [], []
    for t in range(n_years):
        age = float(profile.age + t)
        illness, deaths, _ = pi.flu_burden_for_age(age)
        qol.append(illness / 1e5 * averted * 1.74 / 365.0)
        reduction = min(
            deaths / 1e5 * averted / get_mortality_rate(age, profile.sex), 0.99
        )
        log_hr.append(math.log(1.0 - reduction))
    discounts = [1.0 / (1.03**t) for t in range(n_years)]
    qol_annual = sum(q * d for q, d in zip(qol, discounts)) / sum(discounts)
    window = weights[:n_years]
    mean_log_hr = sum(h * w for h, w in zip(log_hr, window)) / sum(window)
    _, _, (lo, hi) = pi.flu_burden_for_age(profile.age)
    rel = math.hypot(
        math.log(hi / lo) / (2 * 1.959964),
        0.41 * (math.log(0.47 / 0.36) / (2 * 1.959964)) / averted,
    )
    return qol_annual, math.exp(mean_log_hr), abs(mean_log_hr) * rel


@settings(max_examples=40, deadline=None)
@given(
    age=st.integers(min_value=18, max_value=90),
    sex=st.sampled_from(["male", "female"]),
)
def test_single_rr_override_reproduces_the_first_form_exactly(age, sex):
    profile = Profile(age, sex, "normal", "never", False)
    params = pi.flu_vaccine_parameters(profile, vaccine_rr=pi.FLU_VACCINE_RR)
    qol_annual, observed_hr, log_sd = _first_form_flu(profile)
    assert params.qol_annual == pytest.approx(qol_annual, rel=1e-12)
    assert params.observed_hr == pytest.approx(observed_hr, rel=1e-12)
    assert params.log_sd == pytest.approx(log_sd, rel=1e-12)
    if age + params.horizon_years - 1 < 65:
        # A horizon that stays below 65 never meets the elderly RR.
        assert pi.flu_vaccine_parameters(profile) == replace(
            params, vaccine_rr_override=None
        )


@pytest.mark.parametrize("age", [40, 70])
def test_trial_control_attack_rate_reproduces_the_trial_risk(age):
    profile = Profile(age, "male", "normal", "never", False)
    cdc = pi.flu_vaccine_parameters(profile)
    trial = pi.flu_vaccine_parameters(profile, attack_rate="trial_control")
    rr, _, control = pi.flu_vaccine_efficacy_for_age(age)
    assert trial.years[0].illness_per_100k == pytest.approx(control * 1e5)
    assert trial.years[0].qol_gain_qaly == pytest.approx(
        control * (1 - rr) * 1.74 / 365.0
    )
    # Only the QoL leg moves; deaths stay on the CDC rate.
    assert trial.observed_hr == cdc.observed_hr
    assert trial.log_sd == cdc.log_sd
    assert [row.log_hazard_ratio for row in trial.years] == [
        row.log_hazard_ratio for row in cdc.years
    ]
    if age == 40:
        # CDC 11,654 per 100,000 vs the trials' 2.3%: about 5 times.
        assert cdc.qol_annual / trial.qol_annual == pytest.approx(
            11654.3 / 2300.0, rel=1e-9
        )
    with pytest.raises(ValueError, match="attack_rate"):
        pi.flu_vaccine_parameters(profile, attack_rate="surveillance")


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


# --- home blood-pressure cuff ---------------------------------------------

BP = pi.BP_CUFF_ID


def _with_hypertension(baseline, profile, blood_pressure=None, mode="prior"):
    """A baseline copy whose hypertension input is resolved for ``profile``."""
    hypertension = pgu.resolve_hypertension_input(profile, blood_pressure or {}, mode)
    return {
        **baseline,
        "profile_inputs": {**baseline["profile_inputs"], "hypertension": hypertension},
    }


def _readings(sbp, dbp, days=10):
    return {
        "mean_systolic": float(sbp),
        "n_systolic_days": days,
        "mean_diastolic": float(dbp),
        "n_diastolic_days": days,
    }


def test_bp_cuff_is_a_null_otc_catalog_shell():
    entry = CATALOG[BP]
    assert entry.category == "rx_candidate"
    assert entry.hr_observed == 1.0 and entry.qol_annual == 0.0
    assert entry.harm_effects == []
    assert entry.access_profile.tier == "otc"
    assert not entry.access_profile.aca_preventive
    assert public_display_category(entry) == "service"
    # The one-time price, spread over the lead time, discounts back to $40.
    discounted = sum(
        entry.annual_cost / (1.03**year)
        for year in range(int(pi.BP_CUFF_LEAD_TIME_YEARS))
    )
    assert discounted == pytest.approx(pi.BP_CUFF_PRICE_USD, abs=0.02)


def test_bp_treatment_hr_is_ettehad_per_10_scaled_to_the_trial_reduction():
    assert pi.bp_treatment_hazard_ratio() == pytest.approx(
        0.87 ** (pi.BP_TREATMENT_SBP_REDUCTION_MMHG / 10)
    )
    assert pi.bp_treatment_hazard_ratio(10.0) == pytest.approx(0.87)
    assert pi.bp_treatment_hazard_ratio(0.0) == 1.0


def test_unknown_bp_status_gives_a_positive_finite_value(ground_up):
    context, baseline, specs, _ = ground_up
    assert baseline["profile_inputs"]["hypertension"]["status"] == "unknown"
    spec = specs[BP]
    assert spec.input_status is None
    assert 0.9 < spec.observed_hr < 1.0
    estimate = _estimate(ground_up, BP)
    assert math.isfinite(estimate["total_qaly"]) and estimate["total_qaly"] > 0
    assert estimate["mortality_qaly"] > 0
    assert estimate["qol_qaly"] == 0.0
    assert "input_status" not in estimate
    details = estimate["assumptions"]["model_details"]["bp_cuff"]
    assert details["applies"] and 0 < details["effective_exponent"] < 1
    # The personalization is built at run time from the resolved input.
    assert "NCHS Data Brief 511" in spec.personalization
    assert f"{details['p_undetected_hypertension']:.1%}" in spec.personalization


@pytest.mark.parametrize(
    ("profile_changes", "blood_pressure", "status"),
    [
        ({"has_hypertension": True}, None, "declared_hypertensive"),
        ({"taking_bp_medication": True}, None, "treated_hypertensive"),
        ({}, _readings(150, 95), "measured_hypertensive"),
        ({}, _readings(112, 70), "measured_normotensive"),
    ],
)
def test_known_bp_status_makes_the_cuff_not_applicable(
    ground_up, profile_changes, blood_pressure, status
):
    context, baseline, _, items = ground_up
    profile = replace(SYNTHETIC_PROFILE, **profile_changes)
    context = replace(context, profile=profile)
    baseline = _with_hypertension(baseline, profile, blood_pressure)
    assert baseline["profile_inputs"]["hypertension"]["status"] == status
    spec = pgu.build_bp_cuff_spec(baseline, context)
    assert spec.input_status == "not_applicable"
    assert spec.missing_inputs == ()
    assert spec.observed_hr == 1.0 and spec.qol_annual == 0.0
    assert "Does not apply" in spec.personalization
    estimate = pgu.estimate_item(items[BP], spec, baseline, context, include_draws=True)
    assert estimate["total_qaly"] == 0.0
    assert estimate["input_status"] == "not_applicable"
    np.testing.assert_array_equal(estimate["_total_draws"], 0.0)


def test_unknown_bp_without_a_prior_needs_the_bp_input(ground_up):
    context, baseline, _, items = ground_up
    # SYNTHETIC_PROFILE, not context.profile: apply_profile_inputs has already
    # written the NCHS prior onto the context's profile.
    context = replace(
        context, profile=SYNTHETIC_PROFILE, unknown_hypertension="assume_false"
    )
    baseline = _with_hypertension(baseline, SYNTHETIC_PROFILE, mode="assume_false")
    assert baseline["profile_inputs"]["hypertension"]["probability"] is None
    spec = pgu.build_bp_cuff_spec(baseline, context)
    assert spec.input_status == "needs_input"
    assert spec.missing_inputs == ("blood_pressure",)
    assert "Needs your blood pressure" in spec.personalization
    estimate = pgu.estimate_item(items[BP], spec, baseline, context)
    assert estimate["total_qaly"] == 0.0
    assert estimate["missing_inputs"] == ["blood_pressure"]


def test_bp_readings_in_health_db_rule_the_cuff_out(synthetic_snapshot):
    """End to end: normotensive synthetic readings make the item not apply."""
    conn, context = synthetic_snapshot
    conn.execute(
        "CREATE TABLE metrics (date TEXT, source TEXT, key TEXT, value REAL, unit TEXT)"
    )
    rows = []
    for day in range(1, 8):
        rows.append((f"2026-01-0{day}", "synthetic", "bp_systolic", 114.0, "mmHg"))
        rows.append((f"2026-01-0{day}", "synthetic", "bp_diastolic", 72.0, "mmHg"))
    conn.executemany(
        "INSERT INTO metrics (date, source, key, value, unit) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    context = replace(context, profile=SYNTHETIC_PROFILE, self_reported_routine=None)
    baseline = pgu.load_baseline(context)
    status = baseline["profile_inputs"]["hypertension"]["status"]
    assert status == "measured_normotensive"
    spec = pgu.build_preventive_specs(baseline, context)[BP]
    assert spec.input_status == "not_applicable"


@settings(max_examples=200, deadline=None)
@given(
    age=st.integers(min_value=18, max_value=95),
    sex=st.sampled_from(["male", "female"]),
    low=st.floats(min_value=0.0, max_value=1.0),
    high=st.floats(min_value=0.0, max_value=1.0),
    treated_share=st.floats(min_value=0.0, max_value=1.0),
)
def test_bp_cuff_chain_is_bounded_and_monotone(age, sex, low, high, treated_share):
    low, high = sorted((low, high))

    def params(probability):
        return pi.bp_cuff_parameters(
            {"status": "declared_probability", "probability": probability},
            age,
            sex,
            treated_share,
        )

    lo, hi = params(low), params(high)
    for p in (lo, hi):
        assert p.applies
        assert 0.0 <= p.p_undetected_hypertension <= 1.0
        assert 0.0 <= p.treatment_uptake <= 1.0
        assert 0.0 <= p.effective_exponent <= 1.0
        assert p.treatment_hr <= p.observed_hr <= 1.0
        assert 0.0 <= p.log_sd <= p.treatment_log_sd
    # More chance of hypertension never makes the check worth less.
    assert hi.effective_exponent >= lo.effective_exponent
    assert hi.observed_hr <= lo.observed_hr


@settings(max_examples=100, deadline=None)
@given(
    status=st.sampled_from(pi.BP_STATUSES_KNOWN),
    probability=st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)),
    age=st.integers(min_value=18, max_value=95),
    sex=st.sampled_from(["male", "female"]),
    treated_share=st.floats(min_value=0.0, max_value=1.0),
)
def test_known_bp_status_never_applies(status, probability, age, sex, treated_share):
    params = pi.bp_cuff_parameters(
        {"status": status, "probability": probability}, age, sex, treated_share
    )
    assert not params.applies
    assert params.effective_exponent == 0.0
    assert params.observed_hr == 1.0 and params.log_sd == 0.0


def test_untreated_conditioning_lowers_the_undetected_share_consistently():
    """p(1-a)/(1-pt) is P(hypertensive and unaware | untreated) under NCHS 511."""
    age, sex = 45, "male"
    unconditioned = pgu.hypertension_prevalence_prior(age, sex, untreated=False)
    conditioned = pgu.hypertension_prevalence_prior(age, sex, untreated=True)
    treated = conditioned["treated_share"]
    a = pi.hypertension_awareness(age, sex)
    params = pi.bp_cuff_parameters(
        {
            "status": "unknown",
            "probability": conditioned["probability"],
            "prior": conditioned,
        },
        age,
        sex,
        treated,
    )
    p = unconditioned["probability"]
    assert params.p_undetected_hypertension == pytest.approx(
        p * (1 - a) / (1 - p * treated)
    )
    # Unaware hypertensives are untreated, so conditioning on "untreated" raises
    # their share of the population.
    assert params.p_undetected_hypertension >= p * (1 - a)


@pytest.mark.parametrize(
    "insurance",
    [
        UNINSURED,
        DC_MEDICAID_MANAGED_CARE,
        InsuranceContext(name="aca", cost_share=0.2, covers_aca_preventive=True),
    ],
)
def test_bp_cuff_is_paid_in_cash_under_every_insurance_context(insurance):
    entry = CATALOG[BP]
    assert insurance.patient_cost(entry.annual_cost, entry.access_profile) == (
        pytest.approx(entry.annual_cost)
    )


def test_bp_cuff_drop_is_negated_add(ground_up):
    added = _state_rows(ground_up, {BP: "considering", "vitamin_d_2000": "taking"})
    dropped = _state_rows(ground_up, {BP: "taking", "vitamin_d_2000": "taking"})
    add, drop = added[BP], dropped[BP]
    assert add["action"] == "add" and drop["action"] == "drop"
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == -add["delta_cost"]
    assert add["delta_qaly"] > 0


# --- item input statuses (needs_input / not_applicable) --------------------


def test_make_spec_rejects_an_unknown_input_status():
    with pytest.raises(ValueError, match="input status"):
        pgu.make_spec(BP, observed_hr=1.0, log_sd=0.0, input_status="maybe")


def test_apply_spec_input_statuses_sets_status_and_keeps_the_listed_one():
    specs = {
        BP: pgu.make_spec(
            BP,
            observed_hr=1.0,
            log_sd=0.0,
            input_status="needs_input",
            missing_inputs=("blood_pressure",),
        ),
        FLU: pgu.make_spec(FLU, observed_hr=1.0, log_sd=0.0),
    }
    items = [
        {"id": BP, "status": "considering"},
        {"id": FLU, "status": "considering"},
        {"id": "no_spec", "status": "taking"},
    ]
    updated = pgu.apply_spec_input_statuses(items, specs)
    assert updated[0] == {
        "id": BP,
        "status": "needs_input",
        "listed_status": "considering",
        "input_status": "needs_input",
        "missing_inputs": ["blood_pressure"],
    }
    assert updated[1:] == items[1:]
    assert items[0]["status"] == "considering"  # input not mutated


def test_input_status_summary_and_markdown_lines():
    estimates = [
        {"id": BP, "input_status": "needs_input", "missing_inputs": ["blood_pressure"]},
        {"id": FLU},
        {"id": "other", "input_status": "not_applicable", "missing_inputs": []},
    ]
    summary = pgu.item_input_status_summary(estimates)
    assert summary == {
        "needs_input": [{"id": BP, "missing_inputs": ["blood_pressure"]}],
        "not_applicable": ["other"],
    }
    lines = pgu.render_item_input_status_lines({"item_input_status": summary})
    assert lines[0].startswith(f"- {BP}: **needs input** (blood_pressure)")
    assert lines[1] == "- other: does not apply on current inputs (value 0)"
    assert pgu.render_item_input_status_lines({}) == []


@pytest.mark.parametrize("input_status", pgu.ITEM_INPUT_STATUSES)
def test_input_status_items_are_left_out_of_rankings_and_optimizers(
    ground_up, input_status
):
    from optiqal import sleep_stack

    context, baseline, specs, items = ground_up
    held = replace(
        specs[BP],
        observed_hr=1.0,
        log_sd=0.0,
        input_status=input_status,
        missing_inputs=("blood_pressure",) if input_status == "needs_input" else (),
    )
    specs = {**specs, BP: held}
    protocol_items = pgu.apply_spec_input_statuses(
        [
            {**items[BP], "status": "considering"},
            {**items[FLU], "status": "considering"},
            {**items["vitamin_d_2000"], "status": "taking"},
        ],
        specs,
    )
    assert protocol_items[0]["status"] == input_status
    estimates = [
        pgu.estimate_item(
            item, specs[item["id"]], baseline, context, include_draws=True
        )
        for item in protocol_items
    ]
    by_id = {estimate["id"]: estimate for estimate in estimates}
    assert by_id[BP]["total_qaly"] == 0.0
    assert by_id[BP]["status"] == input_status
    rankings = pgu.build_decision_rankings(estimates)
    for rows in rankings.values():
        assert BP not in {row["id"] for row in rows}
    assert FLU in {row["id"] for row in rankings["actionable_by_total_qaly"]}
    assert BP not in pgu.optimizable_protocol_item_ids(protocol_items)
    assert BP not in pgu.active_state_item_ids(protocol_items)
    assert not sleep_stack._is_candidate(protocol_items[0])
    rows = pgu.build_state_marginal_decision_table(
        protocol_items, by_id, specs, context, baseline
    )
    assert BP not in {row["id"] for row in rows}
    assert FLU in {row["id"] for row in rows}


def test_main_reports_and_excludes_input_status_items(tmp_path, monkeypatch):
    """End to end on the synthetic DB, with no prevalence prior for BP."""
    import json

    monkeypatch.setattr(pgu, "N_SIMULATIONS", 1_000)
    out_json, out_md = tmp_path / "ground-up.json", tmp_path / "ground-up.md"
    context = replace(
        pgu.resolve_protocol_context(None),
        output_json=out_json,
        output_md=out_md,
        self_reported_routine=None,
        unknown_hypertension="assume_false",
    )
    pgu.main(context)
    payload = json.loads(out_json.read_text())
    status = payload["summary"]["item_input_status"]
    assert {"id": BP, "missing_inputs": ["blood_pressure"]} in status["needs_input"]
    # The synthetic DB logs no alcohol and nothing is declared.
    assert {
        "id": pi.ALCOHOL_STOP_ID,
        "missing_inputs": ["alcohol_drinks_per_week"],
    } in status["needs_input"]
    items = {item["id"]: item for item in payload["items"]}
    assert items[BP]["status"] == "needs_input"
    assert items[BP]["total_qaly"] == 0.0
    assert items[FLU]["total_qaly"] > 0
    for held in (BP, pi.ALCOHOL_STOP_ID):
        assert items[held]["total_qaly"] == 0.0
        for rows in payload["rankings"].values():
            assert held not in {row["id"] for row in rows}
        assert held not in {row["id"] for row in payload["state_marginal_decisions"]}
    assert f"- {BP}: **needs input** (blood_pressure)" in out_md.read_text()


def test_protocol_metadata_exports_the_input_status():
    from optiqal.protocol_personalization import protocol_metadata_from_specs

    ranged = {"low_qaly": -0.001, "high_qaly": 0.02}
    specs = {
        BP: pgu.make_spec(
            BP,
            observed_hr=1.0,
            log_sd=0.0,
            input_status="needs_input",
            missing_inputs=("blood_pressure",),
            **ranged,
        ),
        FLU: pgu.make_spec(FLU, observed_hr=1.0, log_sd=0.0, **ranged),
    }
    metadata = protocol_metadata_from_specs(specs)
    assert metadata[BP]["input_status"] == "needs_input"
    assert metadata[BP]["missing_inputs"] == ["blood_pressure"]
    assert "input_status" not in metadata[FLU]


# --- stop drinking alcohol --------------------------------------------------

ALCOHOL = pi.ALCOHOL_STOP_ID


def _with_alcohol(baseline, drinks_per_week):
    """A baseline copy whose alcohol input is a synthetic declared intake."""
    from optiqal.self_report import SelfReportedRoutine

    routine = (
        None
        if drinks_per_week is None
        else SelfReportedRoutine(alcohol_drinks_per_week=drinks_per_week)
    )
    alcohol = pgu.resolve_alcohol_input(SYNTHETIC_PROFILE, {}, routine)
    return {
        **baseline,
        "profile_inputs": {**baseline["profile_inputs"], "alcohol": alcohol},
    }


def _alcohol_estimate(ground_up, drinks_per_week, include_draws=True):
    context, baseline, _, items = ground_up
    baseline = _with_alcohol(baseline, drinks_per_week)
    spec = pgu.build_alcohol_stop_spec(baseline, context)
    estimate = pgu.estimate_item(
        items[ALCOHOL], spec, baseline, context, include_draws=include_draws
    )
    return spec, estimate


def test_alcohol_is_a_null_behavioral_catalog_shell():
    entry = CATALOG[ALCOHOL]
    assert pgu.status_for_category(entry.category) in pgu.ACTIONABLE_STATUSES
    assert entry.hr_observed == 1.0 and entry.qol_annual == 0.0
    assert entry.annual_cost == 0 and entry.harm_effects == []
    assert entry.sleep_component_relief == {}
    assert entry.access_profile.tier == "behavioral"
    assert public_display_category(entry) == "service"
    for insurance in (UNINSURED, DC_MEDICAID_MANAGED_CARE):
        assert insurance.patient_cost(entry.annual_cost, entry.access_profile) == 0.0
    evidence = pgu.sleep_relief_evidence_for(ALCOHOL)
    assert evidence is not None and evidence.anchor == "published_delta"


def test_alcohol_band_cis_match_the_point_estimate_bands():
    from optiqal.profile import ALCOHOL_ALL_CAUSE_MORTALITY_RR

    rr_bands = [lower for lower, _ in ALCOHOL_ALL_CAUSE_MORTALITY_RR]
    ci_bands = [lower for lower, _ in pi.ALCOHOL_ALL_CAUSE_MORTALITY_RR_CI]
    assert rr_bands == ci_bands
    for (_, rr), (_, (low, high)) in zip(
        ALCOHOL_ALL_CAUSE_MORTALITY_RR, pi.ALCOHOL_ALL_CAUSE_MORTALITY_RR_CI
    ):
        assert low < rr < high


def test_stopping_heavy_drinking_inverts_the_zhao_rr():
    # 28 drinks/week = 56 g/day, the 45-64 g/day band (RR 1.19).
    assert pi.alcohol_change_hazard_ratio(28.0) == pytest.approx(1 / 1.19)
    assert pi.alcohol_change_log_sd(28.0) == pytest.approx(
        math.log(1.32 / 1.07) / (2 * 1.959964)
    )
    # 3 drinks/week sits in a band with RR below 1: no excess, no change.
    assert pi.alcohol_change_hazard_ratio(3.0) == 1.0
    assert pi.alcohol_change_log_sd(3.0) == 0.0
    # Cutting from 42 to 14 drinks/week: 1.05 / 1.35.
    assert pi.alcohol_change_hazard_ratio(42.0, 14.0) == pytest.approx(1.05 / 1.35)
    with pytest.raises(ValueError):
        pi.alcohol_change_hazard_ratio(3.0, 7.0)


@settings(max_examples=200, deadline=None)
@given(
    low=st.floats(min_value=0.0, max_value=100.0),
    high=st.floats(min_value=0.0, max_value=100.0),
)
def test_alcohol_hazard_ratio_is_bounded_and_monotone(low, high):
    low, high = sorted((low, high))
    for drinks in (low, high):
        hr = pi.alcohol_change_hazard_ratio(drinks)
        assert 1 / 1.35 - 1e-12 <= hr <= 1.0
        assert pi.alcohol_change_hazard_ratio(drinks, drinks) == 1.0
    # A heavier drinker never gains less from stopping.
    assert pi.alcohol_change_hazard_ratio(high) <= pi.alcohol_change_hazard_ratio(low)
    # Cutting to an intake never beats stopping.
    assert pi.alcohol_change_hazard_ratio(high, low) >= pi.alcohol_change_hazard_ratio(
        high
    )


def _synthetic_study(rei, mean_spo2=95.0, nadir_spo2=88.0, study_type="home"):
    from optiqal.sleep import SleepStudyResult

    return SleepStudyResult(
        study_type=study_type, rei=rei, mean_spo2=mean_spo2, nadir_spo2=nadir_spo2
    )


def _blended_breathing_burden(study, wearable):
    """The breathing burden the engine gives a wearable burden plus this study."""
    from optiqal.sleep import _study_breathing_burden

    s = _study_breathing_burden(study)
    return max(wearable, 0.25 * wearable + 0.75 * s)


def _first_form_relief(study, breathing_burden, drinks, target=0.0):
    """The relief exactly as commit 03d1cc21 computed it (reference copy)."""
    from optiqal.sleep import _study_breathing_burden

    if study is None or breathing_burden <= 0:
        return 0.0
    share = min(max(drinks, 0.0), 7.0) / 7.0 - min(max(target, 0.0), 7.0) / 7.0
    if share <= 0:
        return 0.0
    ahi = 7.10 if study.rei >= 5.0 else 2.33
    without = replace(
        study,
        rei=max(study.rei - share * ahi, 0.0),
        mean_spo2=min(study.mean_spo2 + share * 0.60, 100.0),
        nadir_spo2=min(study.nadir_spo2 + share * 1.25, 100.0),
    )
    s_with = _study_breathing_burden(study)
    s_without = _study_breathing_burden(without)
    b = float(breathing_burden)
    wearable = max(4.0 * b - 3.0 * s_with, 0.0) if s_with >= b else b
    b_without = max(wearable, 0.25 * wearable + 0.75 * s_without)
    return min(max(1.0 - b_without / b, 0.0), 1.0)


# The engine's largest study-burden slopes (sleep._study_breathing_burden):
# severity core 0.025 per event/h (REI 5-15), 0.06/3 per SpO2 point (mean),
# 0.10/6 per point (nadir), times the 1.08 home-study multiplier. With the
# 0.75 study weight in the blend, these bound how fast the dose-scaled relief
# can rise per drink a week.
def _dose_scaled_relief_slope_bound(breathing_burden):
    per_trial_dose = 1.08 * (
        0.025 * pi.ALCOHOL_AHI_INCREASE
        + 0.06 / 3.0 * pi.ALCOHOL_MEAN_SPO2_DROP
        + 0.10 / 6.0 * pi.ALCOHOL_NADIR_SPO2_DROP
    )
    per_drink_week = per_trial_dose / (7.0 * pi.ALCOHOL_TRIAL_DRINKS_PER_NIGHT)
    return 0.75 * per_drink_week / breathing_burden


REI_BOTH_SIDES_OF_5 = st.floats(min_value=2.0, max_value=9.0)


def test_alcohol_breathing_default_and_modes():
    assert pi.ALCOHOL_BREATHING_MODES == ("dose_scaled", "off", "per_drink_night")
    assert pi.DEFAULT_ALCOHOL_BREATHING_MODE == "dose_scaled"
    field = pgu.ProtocolContext.__dataclass_fields__["alcohol_breathing"]
    assert field.default == "dose_scaled"
    study = _synthetic_study(6.0)
    with pytest.raises(ValueError, match="alcohol_breathing"):
        pi.alcohol_breathing_relief(study, 0.3, 7.0, mode="nightly")


def test_alcohol_trial_dose_is_the_kolla_median():
    # Kolla 2018: median 0.5 g/kg at 70 kg, 14 g per drink = 2.5 drinks a night.
    assert pi.ALCOHOL_TRIAL_DRINKS_PER_NIGHT == pytest.approx(2.5)
    assert pi.alcohol_trial_dose_exposure(0.0) == 0.0
    assert pi.alcohol_trial_dose_exposure(17.5) == pytest.approx(1.0)
    # Not extrapolated past 6 drinks every night.
    assert pi.alcohol_trial_dose_exposure(42.0) == pytest.approx(6.0 / 2.5)
    assert pi.alcohol_trial_dose_exposure(100.0) == pi.alcohol_trial_dose_exposure(42.0)


@settings(max_examples=200, deadline=None)
@given(
    rei=REI_BOTH_SIDES_OF_5,
    mean_spo2=st.floats(min_value=92.0, max_value=97.0),
    nadir_spo2=st.floats(min_value=80.0, max_value=95.0),
    wearable=st.floats(min_value=0.0, max_value=0.3),
    drinks=st.floats(min_value=0.0, max_value=44.0),
    step=st.floats(min_value=1e-6, max_value=2.0),
)
def test_dose_scaled_relief_is_continuous_in_drinks_across_rei_5(
    rei, mean_spo2, nadir_spo2, wearable, drinks, step
):
    """No jump in drinks/week, for studies on either side of the REI-5 step."""
    study = _synthetic_study(rei, mean_spo2, nadir_spo2)
    burden = _blended_breathing_burden(study, wearable)
    low = pi.alcohol_breathing_relief(study, burden, drinks)
    high = pi.alcohol_breathing_relief(study, burden, drinks + step)
    assert 0.0 <= low <= high <= 1.0
    assert high - low <= _dose_scaled_relief_slope_bound(burden) * step + 1e-12


def test_first_form_jumps_at_the_rei_5_step_and_dose_scaled_does_not():
    """The artifact the review found: a mild study crossing REI 5."""
    study = _synthetic_study(5.5)
    burden = _blended_breathing_burden(study, 0.1)
    # 7.10/h x drinks/7 removes 0.5 events/h at 0.493 drinks/week.
    before, after = 0.49, 0.50
    jump = pi.alcohol_breathing_relief(
        study, burden, after, mode="per_drink_night"
    ) - pi.alcohol_breathing_relief(study, burden, before, mode="per_drink_night")
    bound = _dose_scaled_relief_slope_bound(burden) * (after - before)
    assert jump > 100 * bound
    smooth = pi.alcohol_breathing_relief(study, burden, after) - (
        pi.alcohol_breathing_relief(study, burden, before)
    )
    assert 0.0 <= smooth <= bound
    # At 3 drinks/week the first form removes most of the burden; the
    # dose-scaled form a few percent.
    first = pi.alcohol_breathing_relief(study, burden, 3.0, mode="per_drink_night")
    scaled = pi.alcohol_breathing_relief(study, burden, 3.0)
    assert first > 0.5 and 0.0 < scaled < 0.05


@settings(max_examples=200, deadline=None)
@given(
    rei=st.floats(min_value=0.5, max_value=12.0),
    delta=st.floats(min_value=1e-6, max_value=0.5),
    exposure=st.floats(min_value=0.0, max_value=2.4),
)
def test_step_free_study_drop_is_continuous_in_rei(rei, delta, exposure):
    from optiqal.sleep import _study_breathing_burden

    def drop(value):
        study = _synthetic_study(value)
        without = pi._study_without_alcohol(study, exposure, pi.ALCOHOL_AHI_INCREASE)
        return study, without, pi.step_free_study_burden_drop(study, without)

    study, without, low = drop(rei)
    _, _, high = drop(rei + delta)
    # Each end moves with slope at most 0.025 x 1.08 per event/h.
    assert abs(high - low) <= 2 * 0.025 * 1.08 * delta + 1e-12
    assert low >= -1e-12
    if not (without.rei < pi.ENGINE_STUDY_REI_STEP <= study.rei):
        # Off the step it is the engine's own difference.
        assert low == _study_breathing_burden(study) - _study_breathing_burden(without)


@settings(max_examples=200, deadline=None)
@given(
    rei=st.floats(min_value=0.0, max_value=40.0),
    wearable=st.floats(min_value=0.0, max_value=0.5),
    burden=st.one_of(st.none(), st.floats(min_value=0.01, max_value=1.0)),
    drinks=st.floats(min_value=0.0, max_value=60.0),
    target=st.floats(min_value=0.0, max_value=60.0),
)
def test_first_form_mode_reproduces_the_first_form_exactly(
    rei, wearable, burden, drinks, target
):
    study = _synthetic_study(rei)
    if burden is None:
        burden = _blended_breathing_burden(study, wearable)
    assume(burden > 0)
    assert pi.alcohol_breathing_relief(
        study, burden, drinks, target, mode="per_drink_night"
    ) == _first_form_relief(study, burden, drinks, target)


@settings(max_examples=100, deadline=None)
@given(
    rei=st.floats(min_value=0.0, max_value=40.0),
    low=st.floats(min_value=0.0, max_value=60.0),
    high=st.floats(min_value=0.0, max_value=60.0),
    burden=st.floats(min_value=0.01, max_value=1.0),
    mode=st.sampled_from(pi.ALCOHOL_BREATHING_MODES),
)
def test_breathing_relief_is_bounded_and_monotone(rei, low, high, burden, mode):
    study = _synthetic_study(rei)
    low, high = sorted((low, high))
    lo = pi.alcohol_breathing_relief(study, burden, low, mode=mode)
    hi = pi.alcohol_breathing_relief(study, burden, high, mode=mode)
    assert 0.0 <= lo <= hi <= 1.0
    assert pi.alcohol_breathing_relief(study, burden, high, high, mode=mode) == 0.0
    assert pi.alcohol_breathing_relief(None, burden, high, mode=mode) == 0.0
    assert pi.alcohol_breathing_relief(study, burden, 0.0, mode=mode) == 0.0
    if mode == "off":
        assert hi == 0.0


def test_unknown_alcohol_intake_needs_input(ground_up):
    _, baseline, specs, _ = ground_up
    # The synthetic DB has no nutrition table and no routine is declared.
    assert baseline["profile_inputs"]["alcohol"]["needs_input"]
    assert specs[ALCOHOL].input_status == "needs_input"
    spec, estimate = _alcohol_estimate(ground_up, None)
    assert spec.input_status == "needs_input"
    assert spec.missing_inputs == ("alcohol_drinks_per_week",)
    assert "Needs your alcohol intake" in spec.personalization
    assert estimate["total_qaly"] == 0.0
    assert estimate["missing_inputs"] == ["alcohol_drinks_per_week"]


def test_declared_zero_alcohol_does_not_apply(ground_up):
    spec, estimate = _alcohol_estimate(ground_up, 0.0)
    assert spec.input_status == "not_applicable"
    assert spec.missing_inputs == ()
    assert "Does not apply" in spec.personalization
    assert estimate["total_qaly"] == 0.0
    assert estimate["input_status"] == "not_applicable"
    np.testing.assert_array_equal(estimate["_total_draws"], 0.0)


def test_heavy_drinking_gives_a_positive_finite_value(ground_up):
    from optiqal.confounding import publication_bias_correct

    spec, estimate = _alcohol_estimate(ground_up, 28.0)
    assert spec.input_status is None
    assert spec.observed_hr == pytest.approx(
        publication_bias_correct(1 / 1.19, study_quality="cohort_meta_analysis")
    )
    assert (spec.conf_alpha, spec.conf_beta) == pytest.approx((1.6, 4.0))
    assert spec.has_direct_mortality_effect
    assert spec.sleep_component_relief["breathing"] > 0
    assert math.isfinite(estimate["total_qaly"]) and estimate["total_qaly"] > 0
    assert estimate["mortality_qaly"] > 0
    assert estimate["modeled_total_cost"] == 0.0
    assert "45-65 g/day" in spec.personalization
    assert "28.0 drinks/week" in spec.personalization


def test_light_drinking_has_no_mortality_leg(ground_up):
    spec, estimate = _alcohol_estimate(ground_up, 3.0)
    assert spec.input_status is None
    assert spec.observed_hr == 1.0 and spec.log_sd == 0.0
    assert not spec.has_direct_mortality_effect
    assert estimate["mortality_qaly"] == 0.0
    # Only the breathing leg is left.
    assert estimate["total_qaly"] >= 0.0


@pytest.mark.parametrize("drinks", [3.0, 28.0])
def test_alcohol_breathing_mode_moves_only_the_breathing_leg(ground_up, drinks):
    context, baseline, _, items = ground_up
    baseline = _with_alcohol(baseline, drinks)
    specs = {
        mode: pgu.build_alcohol_stop_spec(
            baseline, replace(context, alcohol_breathing=mode)
        )
        for mode in pi.ALCOHOL_BREATHING_MODES
    }
    default = pgu.build_alcohol_stop_spec(baseline, context)
    assert default == specs["dose_scaled"]
    for mode, spec in specs.items():
        assert spec.model_details["breathing_mode"] == mode
        # The mortality leg does not depend on the breathing mode.
        assert spec.observed_hr == default.observed_hr
        assert spec.log_sd == default.log_sd
    assert specs["off"].sleep_component_relief == {}
    reliefs = {
        mode: spec.model_details["breathing_relief"] for mode, spec in specs.items()
    }
    assert reliefs["off"] == 0.0
    assert 0.0 <= reliefs["dose_scaled"] <= reliefs["per_drink_night"]
    off = pgu.estimate_item(items[ALCOHOL], specs["off"], baseline, context)
    if drinks == 3.0:
        # No mortality excess at 3 drinks/week, so nothing is left with it off.
        assert off["total_qaly"] == 0.0
    else:
        assert off["total_qaly"] == pytest.approx(off["mortality_qaly"])
    with pytest.raises(ValueError, match="alcohol_breathing"):
        pgu.build_alcohol_stop_spec(
            baseline, replace(context, alcohol_breathing="nightly")
        )


def test_alcohol_value_rises_with_intake(ground_up):
    values = [
        _alcohol_estimate(ground_up, drinks, include_draws=False)[1]["total_qaly"]
        for drinks in (0.0, 3.0, 14.0, 28.0, 42.0)
    ]
    assert values[0] == 0.0
    assert values == sorted(values)
    assert values[-1] > values[2] > 0


def test_logged_alcohol_in_health_db_values_the_item(synthetic_snapshot):
    """End to end: logged synthetic drinks make the item apply."""
    conn, context = synthetic_snapshot
    conn.execute("CREATE TABLE nutrition (date TEXT, alcohol_drinks REAL)")
    conn.executemany(
        "INSERT INTO nutrition (date, alcohol_drinks) VALUES (?, ?)",
        [(f"2026-01-{day:02d}", 4.0) for day in range(1, 29)],
    )
    conn.commit()
    context = replace(context, profile=SYNTHETIC_PROFILE, self_reported_routine=None)
    baseline = pgu.load_baseline(context)
    alcohol = baseline["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "logged"
    assert alcohol["drinks_per_week"] == pytest.approx(28.0)
    spec = pgu.build_preventive_specs(baseline, context)[ALCOHOL]
    assert spec.input_status is None
    assert spec.observed_hr < 1.0


def test_declared_zero_routine_through_load_baseline(synthetic_snapshot):
    from optiqal.self_report import SelfReportedRoutine

    _, context = synthetic_snapshot
    context = replace(
        context,
        profile=SYNTHETIC_PROFILE,
        self_reported_routine=SelfReportedRoutine(alcohol_drinks_per_week=0),
    )
    baseline = pgu.load_baseline(context)
    assert baseline["profile_inputs"]["alcohol"]["status"] == "self_report"
    spec = pgu.build_preventive_specs(baseline, context)[ALCOHOL]
    assert spec.input_status == "not_applicable"


def test_alcohol_drop_is_negated_add(ground_up):
    context, baseline, specs, items = ground_up
    baseline = _with_alcohol(baseline, 28.0)
    specs = {**specs, ALCOHOL: pgu.build_alcohol_stop_spec(baseline, context)}

    def rows(status):
        protocol_items = [
            {**items[ALCOHOL], "status": status},
            {**items["vitamin_d_2000"], "status": "taking"},
        ]
        estimates = {
            item["id"]: pgu.estimate_item(
                item, specs[item["id"]], baseline, context, include_draws=True
            )
            for item in protocol_items
        }
        table = pgu.build_state_marginal_decision_table(
            protocol_items, estimates, specs, context, baseline
        )
        return {row["id"]: row for row in table}

    add, drop = rows("watching")[ALCOHOL], rows("taking")[ALCOHOL]
    assert add["action"] == "add" and drop["action"] == "drop"
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == -add["delta_cost"] == 0.0
    assert add["delta_qaly"] > 0


# --- review fixes -----------------------------------------------------------


@pytest.mark.parametrize("age", [99, 100, 105])
def test_flu_vaccine_past_the_life_table_is_not_valued(ground_up, age):
    context, baseline, _, items = ground_up
    context = replace(context, profile=replace(SYNTHETIC_PROFILE, age=age))
    spec = pgu.build_flu_vaccine_spec(baseline, context)
    params = pi.flu_vaccine_parameters(context.profile)
    if params.horizon_years:
        assert spec.input_status is None
        return
    assert params.observed_hr == 1.0 and params.qol_annual == 0.0
    assert spec.input_status == "not_applicable"
    estimate = pgu.estimate_item(items[FLU], spec, baseline, context)
    assert estimate["modeled_total_cost"] == 0.0


def test_flu_deaths_scale_with_the_persons_own_risk(ground_up):
    """The hazard ratio transports proportionally: twice the risk, twice the
    averted deaths. A smoker and a never-smoker of one age share the ratio."""
    context, baseline, _, _ = ground_up
    smoker = replace(SYNTHETIC_PROFILE, smoking_status="current")
    specs = [
        pgu.build_flu_vaccine_spec(baseline, replace(context, profile=profile))
        for profile in (SYNTHETIC_PROFILE, smoker)
    ]
    assert specs[0].observed_hr == pytest.approx(specs[1].observed_hr, rel=2e-3)
    values = [
        pgu.simulate_structured_qaly(spec, FLU, profile=profile)["mortality_qaly"]
        for spec, profile in zip(specs, (SYNTHETIC_PROFILE, smoker))
    ]
    assert values[1] > 1.3 * values[0] > 0.0
    assert "scaled by how yours compares" in specs[0].personalization


@pytest.mark.parametrize("status", ["needs_input", "not_applicable"])
def test_an_item_held_by_its_inputs_costs_nothing(ground_up, status):
    """The cuff kept its price when it did not apply."""
    context, baseline, specs, items = ground_up
    assert _estimate(ground_up, BP)["modeled_total_cost"] > 0.0
    held = replace(specs[BP], input_status=status, annual_cost=None)
    estimate = pgu.estimate_item(items[BP], held, baseline, context)
    for key in ("modeled_total_cost", "annual_cost", "sticker_annual_cost"):
        assert estimate[key] == 0.0
    entry = pgu.apply_spec_to_catalog_entry(CATALOG[BP], held)
    assert entry.annual_cost == 0.0


def test_stopping_alcohol_counts_its_mortality_once(ground_up):
    """Zhao's ratio is for all-cause death, so the breathing relief adds
    quality of life but no second mortality gain."""
    context, baseline, _, items = ground_up
    drinker = replace(SYNTHETIC_PROFILE, alcohol_drinks_per_week=30.0)
    context = replace(context, profile=drinker)
    baseline = {**baseline, "derived": dict(baseline["derived"])}
    burdens = dict(baseline["derived"]["sleep_component_burdens"])
    baseline["derived"]["sleep_component_burdens"] = {**burdens, "breathing": 0.6}
    losses = dict(baseline["derived"]["sleep_component_losses"])
    baseline["derived"]["sleep_component_losses"] = {**losses, "breathing": 0.02}
    spec = pgu.build_alcohol_stop_spec(baseline, context)
    assert spec.sleep_relief_adds_mortality is False
    relieved = replace(spec, sleep_component_relief={"breathing": 0.5})
    item = items[pi.ALCOHOL_STOP_ID]

    def value(chosen):
        return pgu.estimate_item(item, chosen, baseline, context)

    plain = value(replace(spec, sleep_component_relief={}))
    once = value(relieved)
    twice = value(replace(relieved, sleep_relief_adds_mortality=True))
    assert once["mortality_qaly"] == plain["mortality_qaly"]
    assert twice["mortality_qaly"] >= once["mortality_qaly"]
    assert once["sleep_qol_qaly"] > plain["sleep_qol_qaly"] == 0.0
    assert once["assumptions"]["sleep_mortality_hr_multiplier"] == 1.0
