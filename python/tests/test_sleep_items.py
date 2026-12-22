"""Metric-change sleep items: CBT-I, sleep extension, zolpidem MOTN rescue.

Every number here is synthetic. Profiles are built by writing synthetic sleep
rows into a copy of the conftest health DB (``synthetic_snapshot``), so the
items run through ``load_baseline`` and the same engine as every other item.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pg
from optiqal.catalog import (
    CATALOG,
    COVERABLE_TIERS,
    DC_MEDICAID_MANAGED_CARE,
    UNINSURED,
    InsuranceContext,
)
from optiqal.confounding import CATEGORY_PRIORS
from optiqal.harm_annotations import HARM_GUARD_MODES
from optiqal.qol_annotations import SLEEP_RELIEF_EVIDENCE
from optiqal.sleep import (
    COMPONENT_MAX_ANNUAL_QALY_LOSS,
    SLEEP_COMPONENT_BENEFIT_TAGS,
    SleepMetrics,
    counterfactual_component_relief,
)
from optiqal.sleep_items import (
    BEDTIME_TIME_OF_DAY_LABELS,
    CBT_I_COURSE_PRICE_USD,
    CBT_I_ID,
    CBT_I_LATENCY_DELTA_MIN,
    CBT_I_QOL_YEARS,
    CBT_I_WASO_DELTA_MIN,
    CMS_PFS_2026_CPT_90791_USD,
    CMS_PFS_2026_CPT_90834_USD,
    NADAC_ZOLPIDEM_SL_USD_PER_TABLET,
    POST_BEDTIME_TIME_OF_DAY_LABELS,
    SLEEP_EXTENSION_ID,
    SLEEP_EXTENSION_MEASURED_DELTA_H,
    SLEEP_EXTENSION_QOL_YEARS,
    ZOLPIDEM_MOTN_DOSE_MG,
    ZOLPIDEM_MOTN_EFFECT_PER_NIGHT,
    ZOLPIDEM_MOTN_ID,
    ZOLPIDEM_MOTN_QOL_YEARS,
    ZOLPIDEM_MOTN_REDUCED_DOSE_MG,
    cbt_i_effect,
    metrics_with_measured_duration_change,
    read_hypnotic_rescue_log,
    sleep_extension_effect,
    time_of_day_class,
    withheld_hypnotic_rescue_log,
    zolpidem_motn_dose_mg,
    zolpidem_motn_effect,
    zolpidem_motn_personalization,
)
from optiqal.sleep_stack import select_sleep_stack_universe

N_TEST_SIMULATIONS = 400


def _continuity_burden(waso: float, latency: float) -> float:
    """Independent recomputation of the engine's continuity burden."""

    def clamp(value: float) -> float:
        return max(0.0, min(1.0, value))

    return clamp(
        0.7 * clamp((waso - 20.0) / 40.0) + 0.3 * clamp((latency - 20.0) / 30.0)
    )


def _set_sleep(conn, **columns) -> None:
    assignments = ", ".join(f"{name} = ?" for name in columns)
    conn.execute(f"UPDATE sleep_nights SET {assignments}", tuple(columns.values()))
    conn.commit()


def _pipeline(context):
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
    specs = pg.build_specs(baseline, context)
    specs.update(pg.build_additional_specs(baseline, context))
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    return baseline, context, specs, items


def _estimate(pipeline, item_id, **context_changes):
    baseline, context, specs, items = pipeline
    return pg.estimate_item(
        items[item_id],
        specs[item_id],
        baseline,
        replace(context, **context_changes),
        include_draws=True,
    )


@pytest.fixture
def small_sims(monkeypatch):
    monkeypatch.setattr(pg, "N_SIMULATIONS", N_TEST_SIMULATIONS)


# --- CBT-I: catalog, cost, access ------------------------------------------


def test_cbt_i_catalog_entry():
    entry = CATALOG[CBT_I_ID]
    assert entry.category == "sleep_candidate"
    assert entry.hr_observed == 1.0
    assert entry.qol_annual == 0.0
    assert entry.harm_effects == []
    assert entry.exclusive_group is None
    assert entry.interaction_tags == []
    # Components it acts on, at zero: the relief is personal and computed at
    # runtime by the ground-up spec.
    assert dict(entry.sleep_component_relief) == {"continuity": 0.0}
    assert entry.benefit_tags == [SLEEP_COMPONENT_BENEFIT_TAGS["continuity"]]
    assert entry.qol_years == CBT_I_QOL_YEARS == 1.0
    other = CATEGORY_PRIORS["other"]
    assert (entry.conf_alpha, entry.conf_beta) == (other.alpha, other.beta)
    assert CBT_I_ID in SLEEP_RELIEF_EVIDENCE
    assert SLEEP_RELIEF_EVIDENCE[CBT_I_ID].study_quality == "rct_open_label"
    assert CBT_I_ID in pg.ITEMS_ADDED_AFTER_RANGE_FREEZE


def test_cbt_i_course_price_is_the_fee_schedule_sum_charged_once():
    # One conversion factor (the general 2026 rate, 33.4009) for both codes.
    assert CMS_PFS_2026_CPT_90791_USD == 173.35
    assert CMS_PFS_2026_CPT_90834_USD == 113.90
    assert CBT_I_COURSE_PRICE_USD == round(173.35 + 4 * 113.90, 2) == 628.95
    entry = CATALOG[CBT_I_ID]
    assert entry.annual_cost == CBT_I_COURSE_PRICE_USD
    # A one-time course: the discounted cost over its one-year window is the
    # course price exactly, whatever the discount rate.
    for rate in (0.0, 0.03, 0.05):
        assert (
            pg.modeled_total_cost(entry.annual_cost, entry.qol_years, rate)
            == CBT_I_COURSE_PRICE_USD
        )


def test_clinician_service_tier_is_coverable_and_uninsured_is_a_no_op():
    access = CATALOG[CBT_I_ID].access_profile
    assert access.tier == "clinician_service"
    assert "clinician_service" in COVERABLE_TIERS
    sticker = CATALOG[CBT_I_ID].annual_cost
    got_sticker, got_patient = pg.item_annual_costs(CBT_I_ID, sticker, UNINSURED)
    assert got_sticker is sticker and got_patient is sticker
    plan = InsuranceContext(name="synthetic_plan", cost_share=0.2)
    _, patient = pg.item_annual_costs(CBT_I_ID, sticker, plan)
    p_denied = plan.denial_rate[access.coverage_outlook]
    assert patient == pytest.approx(sticker * ((1 - p_denied) * 0.2 + p_denied))
    assert patient < sticker
    _, medicaid = pg.item_annual_costs(CBT_I_ID, sticker, DC_MEDICAID_MANAGED_CARE)
    assert medicaid == pytest.approx(sticker * p_denied)


# --- CBT-I: relief on synthetic profiles -----------------------------------


@pytest.mark.parametrize(
    ("waso", "latency"),
    [(45.0, 35.0), (70.0, 50.0), (100.0, 80.0), (30.0, 10.0)],
)
def test_cbt_i_relief_matches_the_closed_form(synthetic_snapshot, waso, latency):
    conn, context = synthetic_snapshot
    _set_sleep(conn, eight_waso_min=waso, eight_latency_min=latency)
    baseline = pg.load_baseline(context)
    spec = pg.build_additional_specs(baseline, context)[CBT_I_ID]
    before = _continuity_burden(waso, latency)
    after = _continuity_burden(
        max(0.0, waso + CBT_I_WASO_DELTA_MIN),
        max(0.0, latency + CBT_I_LATENCY_DELTA_MIN),
    )
    assert spec.missing_inputs == ()
    assert spec.sleep_component_relief["continuity"] == pytest.approx(
        1.0 - after / before
    )


def test_cbt_i_value_is_positive_finite_and_continuity_only(
    synthetic_snapshot, small_sims
):
    conn, context = synthetic_snapshot
    _set_sleep(conn, eight_waso_min=70.0, eight_latency_min=50.0)
    pipeline = _pipeline(context)
    estimate = _estimate(pipeline, CBT_I_ID)
    assert "input_status" not in estimate
    assert math.isfinite(estimate["total_qaly"])
    assert estimate["total_qaly"] > 0
    assert estimate["sleep_qol_qaly"] > 0
    # Continuity carries no mortality weight, and there are no harms.
    assert estimate["mortality_qaly"] == 0.0
    assert estimate["direct_harm_qaly"] == 0.0
    assert set(estimate["assumptions"]["sleep_component_relief"]) == {"continuity"}
    assert estimate["within_range"]
    assert estimate["modeled_total_cost"] == CBT_I_COURSE_PRICE_USD
    assert "continuity burden" in estimate["personalization"]


def test_cbt_i_is_exactly_zero_without_a_continuity_burden(small_sims):
    # The conftest profile's WASO and latency sit below the burden thresholds.
    pipeline = _pipeline(pg.resolve_protocol_context(None))
    estimate = _estimate(pipeline, CBT_I_ID)
    assert "input_status" not in estimate
    assert estimate["total_qaly"] == 0.0
    assert float(np.max(np.abs(estimate["_total_draws"]))) == 0.0


@pytest.mark.parametrize("mode", HARM_GUARD_MODES)
def test_cbt_i_has_no_harm_under_any_guard(synthetic_snapshot, small_sims, mode):
    conn, context = synthetic_snapshot
    _set_sleep(conn, eight_waso_min=70.0, eight_latency_min=50.0)
    estimate = _estimate(_pipeline(context), CBT_I_ID, harm_guard=mode)
    assert estimate["harm_evidence"] == []
    assert estimate["direct_harm_qaly"] == 0.0


def test_cbt_i_insurance_reaches_the_estimate(synthetic_snapshot, small_sims):
    conn, context = synthetic_snapshot
    _set_sleep(conn, eight_waso_min=70.0, eight_latency_min=50.0)
    pipeline = _pipeline(context)
    cash = _estimate(pipeline, CBT_I_ID, insurance=UNINSURED)
    covered = _estimate(pipeline, CBT_I_ID, insurance=DC_MEDICAID_MANAGED_CARE)
    assert cash["patient_annual_cost"] == cash["sticker_annual_cost"]
    assert covered["sticker_annual_cost"] == cash["sticker_annual_cost"]
    assert covered["patient_annual_cost"] < cash["patient_annual_cost"]
    assert covered["total_qaly"] == cash["total_qaly"]


# --- needs_input ------------------------------------------------------------


def test_cbt_i_needs_input_without_continuity_metrics(synthetic_snapshot, small_sims):
    conn, context = synthetic_snapshot
    _set_sleep(conn, eight_waso_min=None, eight_latency_min=None)
    baseline, context, specs, items = pipeline = _pipeline(context)
    assert specs[CBT_I_ID].missing_inputs == ("sleep_continuity_metrics",)
    assert specs[CBT_I_ID].sleep_component_relief == {}
    estimate = _estimate(pipeline, CBT_I_ID)
    assert estimate["input_status"] == "needs_input"
    assert estimate["missing_inputs"] == ["sleep_continuity_metrics"]
    assert estimate["total_qaly"] == 0.0
    # Not valued, so not priced: no course sticker on an unvalued estimate.
    assert estimate["sticker_annual_cost"] == 0.0
    assert "Needs input" in estimate["personalization"]
    assert not pg.is_actionable_item(estimate)

    # Relabel and check every ranking and optimizer entry point skips it.
    protocol_items = list(items.values())
    estimates_by_id = {CBT_I_ID: estimate}
    relabeled = pg.apply_spec_input_statuses(protocol_items, specs)
    by_id = {item["id"]: item for item in relabeled}
    assert by_id[CBT_I_ID]["status"] == "needs_input"
    assert "needs_input" not in pg.ACTIONABLE_STATUSES
    assert "needs_input" not in pg.CURRENT_STACK_STATUSES

    rankings = pg.build_decision_rankings([estimate])
    assert all(row["id"] != CBT_I_ID for rows in rankings.values() for row in rows)
    assert CBT_I_ID not in pg.optimizable_protocol_item_ids(relabeled)
    universe, excluded = select_sleep_stack_universe(
        relabeled, {CBT_I_ID: estimate}, baseline=baseline
    )
    assert CBT_I_ID not in universe
    small_items = [by_id[CBT_I_ID]]
    rows = pg.build_state_marginal_decision_table(
        small_items, estimates_by_id, specs, context, baseline
    )
    assert rows == []
    # Without the relabel the same item would have been an add row.
    assert pg.is_actionable_item(items[CBT_I_ID])


def test_needs_input_relabel_keeps_current_items_current():
    held = pg.make_spec(
        CBT_I_ID,
        observed_hr=1.0,
        log_sd=0.0,
        input_status="needs_input",
        missing_inputs=("something",),
    )
    item = {"id": CBT_I_ID, "status": "taking"}
    (updated,) = pg.apply_spec_input_statuses([item], {CBT_I_ID: held})
    assert updated["status"] == updated["listed_status"] == "taking"
    assert updated["input_status"] == "needs_input"
    assert pg.active_state_item_ids([updated]) == [CBT_I_ID]
    assert pg.optimizable_protocol_item_ids([updated]) == []


# --- DROP = -ADD --------------------------------------------------------------


def test_cbt_i_drop_is_negated_add_in_the_full_state(synthetic_snapshot, small_sims):
    conn, context = synthetic_snapshot
    _set_sleep(conn, eight_waso_min=70.0, eight_latency_min=50.0)
    baseline, context, specs, items = _pipeline(context)
    state_ids = ["melatonin_300mcg", "glycine_2g", CBT_I_ID]
    estimates = {
        item_id: pg.estimate_item(
            items[item_id], specs[item_id], baseline, context, include_draws=True
        )
        for item_id in state_ids
    }
    as_candidate = [
        {**items["melatonin_300mcg"], "status": "taking"},
        {**items["glycine_2g"], "status": "taking"},
        {**items[CBT_I_ID], "status": "watching"},
    ]
    as_current = [{**item, "status": "taking"} for item in as_candidate]
    add = next(
        row
        for row in pg.build_state_marginal_decision_table(
            as_candidate, estimates, specs, context, baseline
        )
        if row["id"] == CBT_I_ID
    )
    drop = next(
        row
        for row in pg.build_state_marginal_decision_table(
            as_current, estimates, specs, context, baseline
        )
        if row["id"] == CBT_I_ID
    )
    assert add["action"] == "add" and drop["action"] == "drop"
    assert add["delta_qaly"] > 0
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == -add["delta_cost"]
    assert drop["delta_ci80"] == [-add["delta_ci80"][1], -add["delta_ci80"][0]]


# --- invariants of the counterfactual relief ---------------------------------


_minutes = st.floats(0.0, 150.0, allow_nan=False, allow_infinity=False)
_reduction = st.floats(0.0, 90.0, allow_nan=False, allow_infinity=False)


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(waso=_minutes, latency=_minutes, small=_reduction, extra=_reduction)
def test_continuity_relief_is_bounded_and_monotone_in_the_change(
    waso, latency, small, extra
):
    metrics = SleepMetrics(waso_min=waso, latency_min=latency)

    def relief(cut: float) -> float:
        changed = replace(
            metrics,
            waso_min=max(0.0, waso - cut),
            latency_min=max(0.0, latency - cut),
        )
        return counterfactual_component_relief(metrics, changed, ("continuity",))[
            "continuity"
        ]

    smaller, larger = relief(small), relief(small + extra)
    assert 0.0 <= smaller <= larger <= 1.0
    if _continuity_burden(waso, latency) == 0.0:
        assert smaller == larger == 0.0
    assert relief(0.0) == 0.0


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(waso=_minutes, latency=_minutes)
def test_cbt_i_relief_never_exceeds_the_burden_it_acts_on(waso, latency):
    inputs = {"metrics": {"waso_min": waso, "latency_min": latency}}
    effect = cbt_i_effect(inputs)
    assert effect.needs_input == ()
    relief = effect.relief["continuity"]
    assert 0.0 <= relief <= 1.0
    before = _continuity_burden(waso, latency)
    after = _continuity_burden(
        max(0.0, waso + CBT_I_WASO_DELTA_MIN),
        max(0.0, latency + CBT_I_LATENCY_DELTA_MIN),
    )
    assert relief == pytest.approx(0.0 if before == 0 else 1.0 - after / before)
    # Annual QoL credited before the guard is at most the component's loss.
    annual = COMPONENT_MAX_ANNUAL_QALY_LOSS["continuity"] * before * relief
    assert annual <= COMPONENT_MAX_ANNUAL_QALY_LOSS["continuity"] * before + 1e-15


def test_cbt_i_needs_input_only_when_both_continuity_metrics_are_missing():
    assert cbt_i_effect({"metrics": {}}).needs_input == ("sleep_continuity_metrics",)
    assert cbt_i_effect({"metrics": {"waso_min": 50.0}}).needs_input == ()
    assert cbt_i_effect({"metrics": {"latency_min": 50.0}}).needs_input == ()


_OUTLOOKS = ("na", "likely", "mixed", "unlikely")


@settings(max_examples=150, deadline=None, derandomize=True, database=None)
@given(
    sticker=st.floats(0.0, 10_000.0, allow_nan=False, allow_infinity=False),
    share=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    outlook=st.sampled_from(_OUTLOOKS),
)
def test_clinician_service_patient_cost_is_bounded_by_the_sticker(
    sticker, share, outlook
):
    from optiqal.catalog import AccessProfile

    access = AccessProfile(tier="clinician_service", coverage_outlook=outlook)
    expected_sticker = float(sticker) if sticker > 0 else 0.0
    cost = InsuranceContext(name="synthetic", cost_share=share).patient_cost(
        sticker, access
    )
    assert 0.0 <= cost <= expected_sticker + 1e-9
    assert UNINSURED.patient_cost(sticker, access) == expected_sticker
    assert (
        InsuranceContext(name="sticker", cost_share=1.0).patient_cost(sticker, access)
        == expected_sticker
    )


def test_new_sleep_items_stay_off_the_public_lane():
    from optiqal.catalog import public_recommendation_lane

    for item_id in (CBT_I_ID, SLEEP_EXTENSION_ID, ZOLPIDEM_MOTN_ID):
        assert public_recommendation_lane(CATALOG[item_id]) == "personal_only"


# --- Sleep extension ----------------------------------------------------------


def _set_durations(conn, hours) -> None:
    """Every night's asleep hours on both devices (WHOOP as light sleep)."""
    if hours is None:
        conn.execute(
            "UPDATE sleep_nights SET whoop_light_min = NULL, whoop_deep_min = NULL, "
            "whoop_rem_min = NULL, eight_sleep_min = NULL"
        )
    else:
        conn.execute(
            "UPDATE sleep_nights SET whoop_light_min = ?, whoop_deep_min = 0, "
            "whoop_rem_min = 0, eight_sleep_min = ?",
            (hours * 60.0, hours * 60.0),
        )
    conn.commit()


def _short_ramp(hours: float) -> float:
    """Independent point-mode short-sleep ramp: 7 h edge, 1.5 h width."""
    return max(0.0, min(1.0, (7.0 - hours) / 1.5))


def test_sleep_extension_catalog_entry():
    entry = CATALOG[SLEEP_EXTENSION_ID]
    assert entry.category == "sleep_candidate"
    assert entry.annual_cost == 0.0
    assert entry.access_profile.tier == "behavioral"
    assert entry.hr_observed == 1.0 and entry.qol_annual == 0.0
    assert entry.harm_effects == [] and entry.exclusive_group is None
    assert dict(entry.sleep_component_relief) == {"duration": 0.0}
    assert entry.benefit_tags == [SLEEP_COMPONENT_BENEFIT_TAGS["duration"]]
    assert entry.qol_years == SLEEP_EXTENSION_QOL_YEARS
    assert SLEEP_EXTENSION_MEASURED_DELTA_H == 1.2
    assert SLEEP_RELIEF_EVIDENCE[SLEEP_EXTENSION_ID].study_quality == (
        "rct_objective_endpoint"
    )
    assert SLEEP_EXTENSION_ID in pg.ITEMS_ADDED_AFTER_RANGE_FREEZE


@pytest.mark.parametrize("hours", [5.0, 5.8, 6.2, 6.6, 7.4])
def test_sleep_extension_relief_matches_the_point_ramp(synthetic_snapshot, hours):
    conn, context = synthetic_snapshot
    _set_durations(conn, hours)
    context = replace(
        context, duration_construct="measured", duration_burden_mode="point"
    )
    baseline = pg.load_baseline(context)
    spec = pg.build_additional_specs(baseline, context)[SLEEP_EXTENSION_ID]
    before = _short_ramp(hours)
    after = _short_ramp(hours + 1.2)
    expected = 0.0 if before == 0 else 1.0 - after / before
    assert spec.missing_inputs == ()
    assert spec.sleep_component_relief["duration"] == pytest.approx(expected)


def test_sleep_extension_value_is_positive_free_and_finite(
    synthetic_snapshot, small_sims
):
    conn, context = synthetic_snapshot
    _set_durations(conn, 6.0)
    pipeline = _pipeline(context)
    estimate = _estimate(pipeline, SLEEP_EXTENSION_ID)
    assert "input_status" not in estimate
    assert math.isfinite(estimate["total_qaly"]) and estimate["total_qaly"] > 0
    assert estimate["sleep_qol_qaly"] > 0
    # Duration carries mortality weight, so relief also lowers the hazard.
    assert estimate["mortality_qaly"] > 0
    assert estimate["direct_harm_qaly"] == 0.0
    assert estimate["modeled_total_cost"] == 0.0
    assert estimate["cost_per_qaly"] is None
    covered = _estimate(
        pipeline, SLEEP_EXTENSION_ID, insurance=DC_MEDICAID_MANAGED_CARE
    )
    assert covered["patient_annual_cost"] == 0.0
    assert "does not value time" in estimate["personalization"]


@pytest.mark.parametrize("hours", [8.6, 9.5])
def test_sleep_extension_is_exactly_zero_for_long_sleepers(
    synthetic_snapshot, small_sims, hours
):
    conn, context = synthetic_snapshot
    _set_durations(conn, hours)
    context = replace(context, duration_burden_mode="point")
    estimate = _estimate(_pipeline(context), SLEEP_EXTENSION_ID)
    assert estimate["assumptions"]["sleep_component_relief"]["duration"] == 0.0
    assert estimate["total_qaly"] == 0.0


def test_sleep_extension_value_falls_as_baseline_duration_rises(
    synthetic_snapshot, small_sims
):
    conn, context = synthetic_snapshot
    values = []
    for hours in (5.8, 6.2, 6.6, 7.0, 7.4, 7.8):
        _set_durations(conn, hours)
        values.append(_estimate(_pipeline(context), SLEEP_EXTENSION_ID)["total_qaly"])
    assert values == sorted(values, reverse=True)
    assert values[0] > values[-1]


def test_sleep_extension_needs_input_without_measured_duration(
    synthetic_snapshot, small_sims
):
    conn, context = synthetic_snapshot
    _set_durations(conn, None)
    baseline, context, specs, items = pipeline = _pipeline(context)
    assert specs[SLEEP_EXTENSION_ID].missing_inputs == ("measured_sleep_duration",)
    estimate = _estimate(pipeline, SLEEP_EXTENSION_ID)
    assert estimate["input_status"] == "needs_input"
    assert estimate["total_qaly"] == 0.0
    relabeled = pg.apply_spec_input_statuses(list(items.values()), specs)
    assert SLEEP_EXTENSION_ID not in pg.optimizable_protocol_item_ids(relabeled)
    rankings = pg.build_decision_rankings([estimate])
    assert all(
        row["id"] != SLEEP_EXTENSION_ID for rows in rankings.values() for row in rows
    )
    universe, _ = select_sleep_stack_universe(
        relabeled, {SLEEP_EXTENSION_ID: estimate}, baseline=baseline
    )
    assert SLEEP_EXTENSION_ID not in universe


def test_sleep_extension_drop_is_negated_add(synthetic_snapshot, small_sims):
    conn, context = synthetic_snapshot
    _set_durations(conn, 6.0)
    baseline, context, specs, items = _pipeline(context)
    ids = ["melatonin_300mcg", SLEEP_EXTENSION_ID]
    estimates = {
        item_id: pg.estimate_item(
            items[item_id], specs[item_id], baseline, context, include_draws=True
        )
        for item_id in ids
    }
    as_candidate = [
        {**items["melatonin_300mcg"], "status": "taking"},
        {**items[SLEEP_EXTENSION_ID], "status": "watching"},
    ]
    as_current = [{**item, "status": "taking"} for item in as_candidate]

    def row(protocol_items):
        return next(
            r
            for r in pg.build_state_marginal_decision_table(
                protocol_items, estimates, specs, context, baseline
            )
            if r["id"] == SLEEP_EXTENSION_ID
        )

    add, drop = row(as_candidate), row(as_current)
    assert add["delta_qaly"] > 0
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == -add["delta_cost"] == 0.0


_SWITCHES = st.tuples(
    st.sampled_from(["calibrated_self_report", "measured"]),
    st.sampled_from(["duration_dependent", "flat"]),
    st.sampled_from(["expected", "point"]),
    st.sampled_from(["symmetric", "one_sided"]),
)
# Below about 5.7 measured hours the duration burden is already saturated at
# 1, so adding 1.2 h relieves less the shorter the baseline: the engine's
# ramp caps the burden. Monotonicity holds from there up (see the progress
# notes; a 4 h sleeper getting less credit is a property of the burden
# function, not of this item).
_MONOTONE_FROM_H = 5.7


def _duration_burden_reduction(measured, sd, switches):
    construct, offset, mode, prior = switches
    inputs = {
        "metrics": {},
        "measured_hours": measured,
        "measured_sd_h": sd,
        "duration_construct": construct,
        "offset_mode": offset,
        "duration_burden_mode": mode,
        "duration_threshold_prior": prior,
    }
    from optiqal.sleep import estimate_sleep_burden

    # The baseline's metrics carry the construct-scale duration of the same
    # measured hours, as load_baseline writes them.
    base = metrics_with_measured_duration_change(inputs, 0.0)
    inputs["metrics"] = {
        "duration_hours": base.duration_hours,
        "duration_sd_hours": base.duration_sd_hours,
    }
    after = metrics_with_measured_duration_change(inputs, 1.2)
    kwargs = {"duration_burden_mode": mode, "duration_threshold_prior": prior}
    before = estimate_sleep_burden(base, **kwargs).component_burdens["duration"]
    later = estimate_sleep_burden(after, **kwargs).component_burdens["duration"]
    relief = sleep_extension_effect(inputs).relief["duration"]
    return before, later, relief


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(
    low=st.floats(_MONOTONE_FROM_H, 12.0, allow_nan=False, allow_infinity=False),
    gap=st.floats(0.0, 4.0, allow_nan=False, allow_infinity=False),
    sd=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    switches=_SWITCHES,
)
def test_sleep_extension_burden_relief_is_non_increasing_in_baseline(
    low, gap, sd, switches
):
    b0, b1, r = _duration_burden_reduction(low, sd, switches)
    c0, c1, q = _duration_burden_reduction(low + gap, sd, switches)
    # Relief fractions are in [0, 1], and the relieved burden (what the QoL
    # and mortality legs scale with) never rises with baseline duration.
    assert 0.0 <= r <= 1.0 and 0.0 <= q <= 1.0
    assert c0 * q <= b0 * r + 1e-12
    assert b0 * r == pytest.approx(max(0.0, b0 - b1), abs=1e-12)


def test_sleep_extension_needs_input_only_without_measured_duration():
    assert sleep_extension_effect({"metrics": {}}).needs_input == (
        "measured_sleep_duration",
    )


# --- Zolpidem middle-of-the-night rescue -------------------------------------
#
# Dose logs below are synthetic: labels, strengths and counts are invented to
# exercise each branch, and dates are offsets from the synthetic DB's anchor.

_SUPPLEMENTS_DDL = (
    "CREATE TABLE IF NOT EXISTS supplements "
    "(date TEXT, name TEXT, dose_mg REAL, time_of_day TEXT)"
)


def _anchor(conn) -> str:
    return conn.execute("SELECT MAX(date) FROM sleep_nights").fetchone()[0]


def _log_doses(conn, rows) -> None:
    """rows: (days_before_anchor, name, dose_mg, time_of_day)."""
    from datetime import date, timedelta

    end = date.fromisoformat(str(_anchor(conn))[:10])
    conn.execute(_SUPPLEMENTS_DDL)
    conn.executemany(
        "INSERT INTO supplements (date, name, dose_mg, time_of_day) "
        "VALUES (?, ?, ?, ?)",
        [
            ((end - timedelta(days=back)).isoformat(), name, dose, label)
            for back, name, dose, label in rows
        ],
    )
    conn.commit()


def _publishing(snapshot):
    """The snapshot with the dose log read and published (switch on)."""
    conn, context = snapshot
    return conn, replace(context, publish_hypnotic_log=True)


def _rescue_rows(nights: int, dose: float = 3.5, label: str = "night_waking"):
    return [(back, "Zolpidem SL", dose, label) for back in range(nights)]


def _rescue_profile(conn) -> None:
    _set_sleep(conn, eight_waso_min=70.0, eight_latency_min=50.0)
    _set_durations(conn, 6.0)


def test_zolpidem_catalog_entry_and_label_constants():
    from optiqal.catalog import SEDATION_STACK_RULE

    entry = CATALOG[ZOLPIDEM_MOTN_ID]
    assert entry.category == "sleep_candidate"
    assert entry.hr_observed == 1.0 and entry.qol_annual == 0.0
    assert entry.annual_cost == 0.0  # priced per rescue night at runtime
    assert entry.qol_years == ZOLPIDEM_MOTN_QOL_YEARS
    assert entry.exclusive_group == "insomnia_rx"
    assert entry.interaction_tags == ["sedating"]
    assert entry.interaction_rules == [SEDATION_STACK_RULE]
    # No authored harm sizes: the labels give none.
    assert entry.harm_effects == []
    assert dict(entry.sleep_component_relief) == {"continuity": 0.0, "duration": 0.0}
    assert entry.access_profile.tier == "generic_rx"
    other = CATEGORY_PRIORS["other"]
    assert (entry.conf_alpha, entry.conf_beta) == (other.alpha, other.beta)
    assert SLEEP_RELIEF_EVIDENCE[ZOLPIDEM_MOTN_ID].study_quality == (
        "rct_objective_endpoint"
    )
    assert ZOLPIDEM_MOTN_ID in pg.ITEMS_ADDED_AFTER_RANGE_FREEZE
    # PSG least-squares means minus placebo (dose-finding trial, Table 3).
    assert ZOLPIDEM_MOTN_EFFECT_PER_NIGHT == {
        3.5: {"waso_delta_min": -18.43, "tst_delta_min": 25.87},
        1.75: {"waso_delta_min": -11.23, "tst_delta_min": 14.68},
    }
    assert NADAC_ZOLPIDEM_SL_USD_PER_TABLET == {3.5: 5.83760, 1.75: 4.80666}


@pytest.mark.parametrize(
    ("sex", "age", "dose"),
    [
        ("male", 40, ZOLPIDEM_MOTN_DOSE_MG),
        ("male", 65, ZOLPIDEM_MOTN_DOSE_MG),
        ("male", 66, ZOLPIDEM_MOTN_REDUCED_DOSE_MG),
        ("female", 40, ZOLPIDEM_MOTN_REDUCED_DOSE_MG),
        ("female", 70, ZOLPIDEM_MOTN_REDUCED_DOSE_MG),
        # No label dose for another sex value: the lower one.
        ("other", 40, ZOLPIDEM_MOTN_REDUCED_DOSE_MG),
    ],
)
def test_zolpidem_dose_follows_the_label(sex, age, dose):
    assert zolpidem_motn_dose_mg(sex, age) == dose


def test_rescue_log_counts_nights_by_label_and_strength():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute(_SUPPLEMENTS_DDL)
    rows = [
        ("2030-03-31", "Zolpidem", 10.0, "night_waking"),  # above the MOTN max
        ("2030-03-31", "zolpidem", 3.5, "night_waking"),  # same night: one night
        ("2030-03-20", "Zolpidem SL", 1.75, None),  # untimed: rescue night
        ("2030-03-10", "Ambien", 10.0, "bedtime"),  # bedtime: not a rescue
        ("2030-03-05", "zolpidem", 0.0, "morning"),  # strength not recorded
        ("2030-03-01", "Sleepy Brand X", 3.5, "night_waking"),  # mapped product
        ("2029-11-01", "zolpidem", 3.5, "night_waking"),  # outside the window
        ("2030-03-15", "Melatonin", 0.3, "bedtime"),  # not zolpidem
    ]
    conn.executemany("INSERT INTO supplements VALUES (?, ?, ?, ?)", rows)
    log = read_hypnotic_rescue_log(
        conn, "2030-03-31", product_names=("Sleepy Brand X",)
    )
    assert log["status"] == "logged"
    assert log["rescue_nights"] == 4
    assert log["bedtime_doses"] == 1
    assert log["rescue_nights_timing_not_recorded"] == 1
    assert log["doses_above_motn_max"] == 2  # incl. the bedtime 10 mg dose
    assert log["rescue_doses_above_motn_max"] == 1
    assert log["rescue_above_motn_max_time_of_day_counts"] == {"night_waking": 1}
    assert log["doses_within_motn_max"] == 3
    assert log["doses_strength_not_recorded"] == 1
    # "morning" cannot be placed relative to bedtime: a rescue night whose
    # timing is unknown.
    assert log["rescue_nights_timing_unknown"] == 1
    assert log["timing_unknown_time_of_day_counts"] == {"morning": 1}
    assert log["doses_above_motn_max_timing_unknown"] == 0
    assert log["rows_outside_window"] == 1
    assert log["window_nights"] == 91
    assert log["rescue_nights_per_year"] == pytest.approx(4 * 365.25 / 91)
    assert log["time_of_day_counts"] == {
        "bedtime": 1,
        "morning": 1,
        "night_waking": 3,
        "not_recorded": 1,
    }
    # Counts only: no date leaves the reader.
    assert "2030" not in repr(log)

    assert read_hypnotic_rescue_log(conn, None)["status"] == "no_window"
    empty = sqlite3.connect(":memory:")
    assert read_hypnotic_rescue_log(empty, "2030-03-31")["status"] == "no_table"
    empty.execute(_SUPPLEMENTS_DDL)
    empty.execute("INSERT INTO supplements VALUES ('2030-03-30', 'Glycine', 2, NULL)")
    assert read_hypnotic_rescue_log(empty, "2030-03-31")["status"] == "no_rows"


@pytest.mark.parametrize(
    ("label", "timing"),
    [
        ("bedtime", "bedtime"),
        ("Before bed", "bedtime"),
        ("evening", "bedtime"),
        ("night_waking", "post_bedtime"),
        ("middle-of-the-night", "post_bedtime"),
        ("pre_dawn", "post_bedtime"),
        ("morning", "unknown"),
        ("afternoon", "unknown"),
        ("night", "unknown"),
        ("", "not_recorded"),
        (None, "not_recorded"),
    ],
)
def test_time_of_day_labels_are_classed_three_ways(label, timing):
    assert time_of_day_class(label) == timing


def _memory_log(rows):
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute(_SUPPLEMENTS_DDL)
    conn.executemany("INSERT INTO supplements VALUES (?, ?, ?, ?)", rows)
    return read_hypnotic_rescue_log(conn, "2030-03-31")


def _text_for(log):
    effect = zolpidem_motn_effect(
        {"metrics": {"waso_min": 60.0}}, log, sex="male", age=40
    )
    return zolpidem_motn_personalization(log, effect, sex="male", age=40)


def test_an_evening_dose_is_not_a_rescue_night_and_not_called_off_label():
    log = _memory_log(
        [
            ("2030-03-30", "zolpidem", 10.0, "evening"),
            ("2030-03-20", "zolpidem", 3.5, "night_waking"),
        ]
    )
    assert log["bedtime_doses"] == 1
    assert log["rescue_nights"] == 1
    assert log["doses_above_motn_max"] == 1
    assert log["rescue_doses_above_motn_max"] == 0
    text = _text_for(log)
    assert "outside the labels' timing" not in text
    assert "1 dose(s) logged at bedtime or in the evening" in text


def test_a_dose_of_unknown_timing_counts_but_is_never_called_off_label():
    log = _memory_log(
        [
            ("2030-03-30", "zolpidem", 10.0, "morning"),
            ("2030-03-29", "zolpidem", 10.0, None),
        ]
    )
    assert log["rescue_nights"] == 2
    assert log["rescue_nights_timing_unknown"] == 1
    assert log["rescue_nights_timing_not_recorded"] == 1
    assert log["doses_above_motn_max_timing_unknown"] == 2
    assert log["rescue_doses_above_motn_max"] == 0
    text = _text_for(log)
    assert "outside the labels' timing" not in text
    assert "('morning') the model cannot place relative to bedtime" in text
    assert "1 rescue night(s) have no time of day recorded" in text


_LABELS = st.one_of(
    st.sampled_from(
        sorted(BEDTIME_TIME_OF_DAY_LABELS | POST_BEDTIME_TIME_OF_DAY_LABELS)
        + ["morning", "afternoon", "night", "Evening", "Early AM", ""]
    ),
    st.none(),
    st.text(max_size=12),
)


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(
    rows=st.lists(
        st.tuples(
            st.integers(0, 90),
            _LABELS,
            st.sampled_from([None, 0.0, 1.75, 3.5, 5.0, 10.0]),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_rescue_counts_follow_the_label_classes(rows):
    from datetime import date, timedelta

    end = date(2030, 3, 31)
    dated = [
        ((end - timedelta(days=back)).isoformat(), "zolpidem", dose, label)
        for back, label, dose in rows
    ]
    log = _memory_log(dated)
    classes = [(day, time_of_day_class(label), dose) for day, _, dose, label in dated]
    assert log["rescue_nights"] == len(
        {day for day, timing, _ in classes if timing != "bedtime"}
    )
    assert log["bedtime_doses"] == sum(timing == "bedtime" for _, timing, _ in classes)
    above = [(timing, dose) for _, timing, dose in classes if dose and dose > 3.5]
    post_bedtime_above = sum(timing == "post_bedtime" for timing, _ in above)
    assert log["rescue_doses_above_motn_max"] == post_bedtime_above
    assert log["doses_above_motn_max"] == len(above)
    assert log["doses_above_motn_max_timing_unknown"] == sum(
        timing in ("unknown", "not_recorded") for timing, _ in above
    )
    # Only a post-bedtime dose above the MOTN maximum is ever called
    # outside the labels' timing.
    text = _text_for(log)
    assert ("outside the labels' timing" in text) == (post_bedtime_above > 0)


@pytest.mark.parametrize("with_table", [False, True])
def test_zolpidem_needs_input_without_logged_doses(
    synthetic_snapshot, small_sims, with_table
):
    conn, context = _publishing(synthetic_snapshot)
    if with_table:
        # A dose log with other products but no zolpidem.
        _log_doses(conn, [(1, "Glycine", 2000.0, "bedtime")])
    baseline, context, specs, items = pipeline = _pipeline(context)
    status = baseline["derived"]["hypnotic_rescue_log"]["status"]
    assert status == ("no_rows" if with_table else "no_table")
    spec = specs[ZOLPIDEM_MOTN_ID]
    assert spec.missing_inputs == ("zolpidem_rescue_frequency",)
    assert spec.sleep_component_relief == {}
    estimate = _estimate(pipeline, ZOLPIDEM_MOTN_ID)
    assert estimate["input_status"] == "needs_input"
    assert estimate["total_qaly"] == 0.0
    assert estimate["sticker_annual_cost"] == 0.0
    assert "Needs input" in estimate["personalization"]

    relabeled = pg.apply_spec_input_statuses(list(items.values()), specs)
    by_id = {item["id"]: item for item in relabeled}
    assert by_id[ZOLPIDEM_MOTN_ID]["status"] == "needs_input"
    assert ZOLPIDEM_MOTN_ID not in pg.optimizable_protocol_item_ids(relabeled)
    rankings = pg.build_decision_rankings([estimate])
    assert all(
        row["id"] != ZOLPIDEM_MOTN_ID for rows in rankings.values() for row in rows
    )
    universe, _ = select_sleep_stack_universe(
        relabeled, {ZOLPIDEM_MOTN_ID: estimate}, baseline=baseline
    )
    assert ZOLPIDEM_MOTN_ID not in universe
    rows = pg.build_state_marginal_decision_table(
        [by_id[ZOLPIDEM_MOTN_ID]], {ZOLPIDEM_MOTN_ID: estimate}, specs, context
    )
    assert rows == []


# --- The publish switch for the dose log (default off) -----------------------

_LOG_KEYS_THAT_REVEAL_USE = (
    "rescue_nights",
    "doses_above_motn_max",
    "time_of_day_counts",
    "rescue_nights_in_window",
    "rescue_nights_per_year",
    "outside the labels",
)


def test_the_dose_log_is_withheld_by_default():
    assert (
        pg.ProtocolContext.__dataclass_fields__["publish_hypnotic_log"].default is False
    )
    assert pg.resolve_protocol_context(None).publish_hypnotic_log is False


def test_withheld_log_leaves_the_output_independent_of_the_log(
    synthetic_snapshot, small_sims
):
    conn, context = synthetic_snapshot
    _rescue_profile(conn)
    before = _pipeline(context)
    reference = pg.public_estimate_payload(_estimate(before, ZOLPIDEM_MOTN_ID))
    # Post-bedtime doses above the MOTN maximum: the most revealing log.
    _log_doses(conn, _rescue_rows(12, dose=10.0, label="pre_dawn"))
    after = _pipeline(context)
    baseline, _, specs, _ = after
    assert baseline["derived"]["hypnotic_rescue_log"] == (
        withheld_hypnotic_rescue_log()
    )
    assert baseline == before[0]
    spec = specs[ZOLPIDEM_MOTN_ID]
    assert spec.missing_inputs == ("zolpidem_rescue_frequency",)
    assert spec.annual_cost == 0.0
    estimate = _estimate(after, ZOLPIDEM_MOTN_ID)
    assert estimate["input_status"] == "needs_input"
    assert estimate["total_qaly"] == 0.0
    assert estimate["sticker_annual_cost"] == 0.0
    assert "Not valued in this output" in estimate["personalization"]
    public = pg.public_estimate_payload(estimate)
    assert public == reference
    text = repr(public) + repr(baseline["derived"]["hypnotic_rescue_log"])
    for key in _LOG_KEYS_THAT_REVEAL_USE:
        assert key not in text

    # Switch on: the same log is read and valued, as before the switch.
    published = _pipeline(replace(context, publish_hypnotic_log=True))
    log = published[0]["derived"]["hypnotic_rescue_log"]
    assert log["status"] == "logged" and log["published"] is True
    assert log["rescue_nights"] == 12
    assert log["rescue_doses_above_motn_max"] == 12
    on = _estimate(published, ZOLPIDEM_MOTN_ID)
    assert "input_status" not in on
    assert on["total_qaly"] > 0
    assert "outside the labels' timing" in on["personalization"]


@settings(
    max_examples=8,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    rows=st.lists(
        st.tuples(
            st.integers(0, 120),
            st.sampled_from(["zolpidem", "Ambien", "Zolpidem SL", "Glycine"]),
            st.sampled_from([None, 0.0, 1.75, 3.5, 10.0]),
            st.sampled_from(["bedtime", "evening", "night_waking", "morning", None]),
        ),
        max_size=10,
    )
)
def test_withheld_baseline_is_the_same_for_any_dose_log(synthetic_snapshot, rows):
    conn, context = synthetic_snapshot
    conn.execute("DROP TABLE IF EXISTS supplements")
    conn.commit()
    reference = pg.load_baseline(context)
    _log_doses(conn, rows)
    assert pg.load_baseline(context) == reference


def test_main_withholds_a_logged_dose_history_by_default(
    synthetic_snapshot, small_sims, tmp_path
):
    import json

    conn, context = synthetic_snapshot
    _rescue_profile(conn)
    _log_doses(conn, _rescue_rows(12, dose=10.0, label="pre_dawn"))
    context = replace(
        context,
        output_json=tmp_path / "ground-up.json",
        output_md=tmp_path / "ground-up.md",
        self_reported_routine=None,
    )
    pg.main(context)
    raw = (tmp_path / "ground-up.json").read_text()
    payload = json.loads(raw)
    assert payload["baseline"]["derived"]["hypnotic_rescue_log"] == (
        withheld_hypnotic_rescue_log()
    )
    item = next(row for row in payload["items"] if row["id"] == ZOLPIDEM_MOTN_ID)
    assert item["input_status"] == "needs_input"
    assert item["status"] == "needs_input"
    for text in (raw, (tmp_path / "ground-up.md").read_text()):
        for key in _LOG_KEYS_THAT_REVEAL_USE:
            assert key not in text


def test_zolpidem_with_no_rescue_night_in_the_window_is_zero(
    synthetic_snapshot, small_sims
):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    # Logged, but only before the window and at bedtime.
    _log_doses(
        conn,
        [(200, "Zolpidem SL", 3.5, "night_waking"), (3, "zolpidem", 3.5, "bedtime")],
    )
    pipeline = _pipeline(context)
    spec = pipeline[2][ZOLPIDEM_MOTN_ID]
    assert spec.missing_inputs == ()
    assert spec.annual_cost == 0.0
    assert all(value == 0.0 for value in spec.sleep_component_relief.values())
    estimate = _estimate(pipeline, ZOLPIDEM_MOTN_ID)
    assert "input_status" not in estimate
    assert estimate["total_qaly"] == 0.0


def test_zolpidem_value_and_cost_scale_with_logged_rescue_nights(
    synthetic_snapshot, small_sims
):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    _log_doses(conn, _rescue_rows(20))
    pipeline = _pipeline(context)
    baseline = pipeline[0]
    assert baseline["derived"]["hypnotic_rescue_log"]["rescue_nights"] == 20
    estimate = _estimate(pipeline, ZOLPIDEM_MOTN_ID)
    assert "input_status" not in estimate
    assert math.isfinite(estimate["total_qaly"]) and estimate["total_qaly"] > 0
    assert estimate["sleep_qol_qaly"] > 0
    # Added sleep time lowers the duration burden, which carries mortality
    # weight; there are no quantified harms.
    assert estimate["mortality_qaly"] > 0
    assert estimate["direct_harm_qaly"] == 0.0
    assert set(estimate["assumptions"]["sleep_component_relief"]) == {
        "continuity",
        "duration",
    }
    nights_per_year = 20 * 365.25 / 91
    expected = round(NADAC_ZOLPIDEM_SL_USD_PER_TABLET[3.5] * nights_per_year, 2)
    assert estimate["sticker_annual_cost"] == pytest.approx(expected)
    assert estimate["within_range"]
    details = estimate["assumptions"]["model_details"]
    assert details["dose_mg"] == 3.5
    assert set(details["harms_not_quantified"]) == {
        "next_day_impairment",
        "complex_sleep_behaviours",
        "sleep_apnea_desaturation",
        "label_adverse_reactions",
    }


def test_zolpidem_relief_is_what_the_logged_doses_are_already_buying():
    """The measured nights include the doses, so relief looks back, not ahead."""
    log = _memory_log(
        [
            (f"2030-03-{day:02d}", "zolpidem", 3.5, "night_waking")
            for day in range(1, 26)
        ]
    )
    share = log["rescue_nights_per_year"] / 365.25
    measured = {"waso_min": 32.0, "latency_min": 20.0}
    effect = zolpidem_motn_effect({"metrics": measured}, log, sex="male", age=40)
    per_night = ZOLPIDEM_MOTN_EFFECT_PER_NIGHT[3.5]["waso_delta_min"]
    now = _continuity_burden(32.0, 20.0)
    without = _continuity_burden(32.0 - share * per_night, 20.0)
    assert without > now > 0.0
    assert effect.relief["continuity"] == pytest.approx((without - now) / now)
    assert "sleep you would lose without them" in _text_for(log)


def test_zolpidem_says_when_the_measured_burden_is_too_small_to_hold_the_gain():
    log = _memory_log(
        [
            (f"2030-03-{day:02d}", "zolpidem", 3.5, "night_waking")
            for day in range(1, 31)
        ]
    )
    effect = zolpidem_motn_effect(
        {"metrics": {"waso_min": 20.1, "latency_min": 20.0}}, log, sex="male", age=40
    )
    assert effect.relief["continuity"] == 1.0
    assert effect.model_details["understated_components"] == ["continuity"]
    text = zolpidem_motn_personalization(log, effect, sex="male", age=40)
    assert "too low for sleep continuity" in text


def test_zolpidem_tells_a_missing_measurement_from_a_missing_dose_log():
    log = _memory_log([("2030-03-20", "zolpidem", 3.5, "night_waking")])
    effect = zolpidem_motn_effect({"metrics": {}}, log, sex="male", age=40)
    assert effect.needs_input == ("sleep_continuity_and_duration_metrics",)
    text = zolpidem_motn_personalization(log, effect, sex="male", age=40)
    assert "doses are logged" in text
    assert "no zolpidem dose is logged" not in text


def test_zolpidem_insurance_reaches_the_estimate(synthetic_snapshot, small_sims):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    _log_doses(conn, _rescue_rows(12))
    pipeline = _pipeline(context)
    cash = _estimate(pipeline, ZOLPIDEM_MOTN_ID, insurance=UNINSURED)
    assert cash["sticker_annual_cost"] > 0
    assert cash["patient_annual_cost"] == cash["sticker_annual_cost"]
    plan = InsuranceContext(name="synthetic_plan", cost_share=0.25)
    covered = _estimate(pipeline, ZOLPIDEM_MOTN_ID, insurance=plan)
    p_denied = plan.denial_rate[
        CATALOG[ZOLPIDEM_MOTN_ID].access_profile.coverage_outlook
    ]
    assert covered["sticker_annual_cost"] == cash["sticker_annual_cost"]
    assert covered["patient_annual_cost"] == pytest.approx(
        cash["sticker_annual_cost"] * ((1 - p_denied) * 0.25 + p_denied), abs=0.01
    )
    assert covered["total_qaly"] == cash["total_qaly"]


@pytest.mark.parametrize("mode", HARM_GUARD_MODES)
def test_zolpidem_has_no_quantified_harm_under_any_guard(
    synthetic_snapshot, small_sims, mode
):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    _log_doses(conn, _rescue_rows(10))
    estimate = _estimate(_pipeline(context), ZOLPIDEM_MOTN_ID, harm_guard=mode)
    assert estimate["harm_evidence"] == []
    assert estimate["direct_harm_qaly"] == 0.0


def test_zolpidem_personalization_reports_out_of_label_use_from_the_log(
    synthetic_snapshot,
):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    _log_doses(
        conn,
        _rescue_rows(4, dose=10.0, label="pre_dawn")
        + [(5, "zolpidem", 5.0, "bedtime"), (6, "zolpidem", None, "pre_dawn")],
    )
    baseline, context, specs, _ = _pipeline(context)
    text = specs[ZOLPIDEM_MOTN_ID].personalization
    log = baseline["derived"]["hypnotic_rescue_log"]
    assert log["rescue_doses_above_motn_max"] == 4
    assert log["doses_above_motn_max"] == 5  # the bedtime 5 mg dose too
    assert "5 rescue nights" in text
    assert "outside the labels' timing: 4 dose(s) logged at 'pre_dawn'" in text
    assert "1 dose(s) logged at bedtime or in the evening are not counted" in text
    assert "1 logged dose(s) have no strength recorded" in text
    assert "4-hours-remaining rule cannot be checked" in text
    # The synthetic conftest stack holds trazodone, another sedating item.
    assert CATALOG["trazodone_50mg"].name in text
    # Label 2.3's lower dose is not applied: the text says what is assumed.
    assert "as if the other were stopped" in text


def test_zolpidem_personalization_is_quiet_for_label_conformant_use():
    log = {
        "status": "logged",
        "window_days": 90,
        "window_nights": 91,
        "rescue_nights": 6,
        "bedtime_doses": 0,
        "rescue_nights_per_year": 6 * 365.25 / 91,
        "time_of_day_counts": {"night_waking": 6},
        "doses_above_motn_max": 0,
        "rescue_doses_above_motn_max": 0,
        "rescue_above_motn_max_time_of_day_counts": {},
        "doses_within_motn_max": 6,
        "doses_strength_not_recorded": 0,
        "rescue_nights_timing_not_recorded": 0,
        "rows_outside_window": 0,
    }
    inputs = {"metrics": {"waso_min": 60.0}}
    effect = zolpidem_motn_effect(inputs, log, sex="female", age=40)
    text = zolpidem_motn_personalization(log, effect, sex="female", age=40)
    assert "1.75 mg" in text and "for women and anyone over 65" in text
    assert "outside the labels" not in text
    assert "no time of day recorded" not in text
    assert "You also take" not in text
    # The label's alcohol warning goes to everyone, so it reveals no answer.
    assert "combining zolpidem with alcohol" in text


def test_zolpidem_add_row_carries_the_sedation_rule_with_another_hypnotic(
    synthetic_snapshot, small_sims
):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    _log_doses(conn, _rescue_rows(10))
    baseline, context, specs, items = _pipeline(context)
    ids = ["trazodone_50mg", "glycine_2g", ZOLPIDEM_MOTN_ID]
    estimates = {
        item_id: pg.estimate_item(
            items[item_id], specs[item_id], baseline, context, include_draws=True
        )
        for item_id in ids
    }

    def add_row(current_ids):
        protocol_items = [
            {**items[item_id], "status": "taking"} for item_id in current_ids
        ] + [{**items[ZOLPIDEM_MOTN_ID], "status": "watching"}]
        return next(
            row
            for row in pg.build_state_marginal_decision_table(
                protocol_items, estimates, specs, context, baseline
            )
            if row["id"] == ZOLPIDEM_MOTN_ID
        )

    with_hypnotic = add_row(["trazodone_50mg", "glycine_2g"])
    without = add_row(["glycine_2g"])
    assert with_hypnotic["state_interaction_delta_qaly"] < 0
    assert without["state_interaction_delta_qaly"] == 0
    # The optimizers hold at most one insomnia_rx item.
    assert pg.exclusive_group_by_id(["trazodone_50mg", ZOLPIDEM_MOTN_ID]) == {
        "trazodone_50mg": "insomnia_rx",
        ZOLPIDEM_MOTN_ID: "insomnia_rx",
    }
    assert pg.feasible_protocol_state(
        ["trazodone_50mg", ZOLPIDEM_MOTN_ID],
        pg.exclusive_group_by_id(["trazodone_50mg", ZOLPIDEM_MOTN_ID]),
    ) in (["trazodone_50mg"], [ZOLPIDEM_MOTN_ID])


def test_zolpidem_drop_is_negated_add(synthetic_snapshot, small_sims):
    conn, context = _publishing(synthetic_snapshot)
    _rescue_profile(conn)
    _log_doses(conn, _rescue_rows(15))
    baseline, context, specs, items = _pipeline(context)
    ids = ["melatonin_300mcg", ZOLPIDEM_MOTN_ID]
    estimates = {
        item_id: pg.estimate_item(
            items[item_id], specs[item_id], baseline, context, include_draws=True
        )
        for item_id in ids
    }
    as_candidate = [
        {**items["melatonin_300mcg"], "status": "taking"},
        {**items[ZOLPIDEM_MOTN_ID], "status": "watching"},
    ]
    as_current = [{**item, "status": "taking"} for item in as_candidate]

    def row(protocol_items):
        return next(
            r
            for r in pg.build_state_marginal_decision_table(
                protocol_items, estimates, specs, context, baseline
            )
            if r["id"] == ZOLPIDEM_MOTN_ID
        )

    add, drop = row(as_candidate), row(as_current)
    assert add["delta_qaly"] > 0
    assert drop["delta_qaly"] == -add["delta_qaly"]
    assert drop["delta_cost"] == -add["delta_cost"]
    assert add["delta_cost"] > 0


def _logged(nights: int) -> dict:
    return {
        "status": "logged",
        "window_days": 90,
        "window_nights": 91,
        "rescue_nights": nights,
        "rescue_nights_per_year": nights * 365.25 / 91,
    }


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(
    # Short-side baselines: adding at most 26 min keeps every switch's
    # duration burden on its non-increasing branch (checked on a grid).
    measured=st.floats(3.5, 6.0, allow_nan=False, allow_infinity=False),
    sd=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    waso=_minutes,
    fewer=st.integers(0, 91),
    extra=st.integers(0, 91),
    switches=_SWITCHES,
    sex=st.sampled_from(["male", "female"]),
)
def test_zolpidem_relief_and_cost_are_monotone_in_rescue_nights(
    measured, sd, waso, fewer, extra, switches, sex
):
    more = min(91, fewer + extra)
    construct, offset, mode, prior = switches
    inputs = {
        "metrics": {"waso_min": waso},
        "measured_hours": measured,
        "measured_sd_h": sd,
        "duration_construct": construct,
        "offset_mode": offset,
        "duration_burden_mode": mode,
        "duration_threshold_prior": prior,
    }
    base = metrics_with_measured_duration_change(inputs, 0.0)
    inputs["metrics"].update(
        duration_hours=base.duration_hours, duration_sd_hours=base.duration_sd_hours
    )
    low = zolpidem_motn_effect(inputs, _logged(fewer), sex=sex, age=40)
    high = zolpidem_motn_effect(inputs, _logged(more), sex=sex, age=40)
    for component in ("continuity", "duration"):
        assert 0.0 <= low.relief[component] <= 1.0
        assert low.relief[component] <= high.relief[component] + 1e-9
    if fewer == 0:
        assert low.relief == {"continuity": 0.0, "duration": 0.0}
        assert low.annual_cost == 0.0
    dose = zolpidem_motn_dose_mg(sex, 40)
    price = NADAC_ZOLPIDEM_SL_USD_PER_TABLET[dose]
    assert low.annual_cost == round(price * fewer * 365.25 / 91, 2)
    assert low.annual_cost <= high.annual_cost
