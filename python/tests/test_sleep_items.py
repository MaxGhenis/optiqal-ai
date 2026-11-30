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
from hypothesis import given, settings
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
    CBT_I_COURSE_PRICE_USD,
    CBT_I_ID,
    CBT_I_LATENCY_DELTA_MIN,
    CBT_I_QOL_YEARS,
    CBT_I_WASO_DELTA_MIN,
    CMS_PFS_2026_CPT_90791_USD,
    CMS_PFS_2026_CPT_90834_USD,
    SLEEP_EXTENSION_ID,
    SLEEP_EXTENSION_MEASURED_DELTA_H,
    SLEEP_EXTENSION_QOL_YEARS,
    cbt_i_effect,
    metrics_with_measured_duration_change,
    sleep_extension_effect,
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
    assert CMS_PFS_2026_CPT_90791_USD == 173.35
    assert CMS_PFS_2026_CPT_90834_USD == 114.47
    assert CBT_I_COURSE_PRICE_USD == round(173.35 + 4 * 114.47, 2) == 631.23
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
    assert spec.needs_input == ()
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
    assert estimate["value_status"] == "estimated"
    assert estimate["needs_input"] == []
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
    assert estimate["value_status"] == "estimated"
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
    assert specs[CBT_I_ID].needs_input == ("sleep_continuity_metrics",)
    assert specs[CBT_I_ID].sleep_component_relief == {}
    estimate = _estimate(pipeline, CBT_I_ID)
    assert estimate["value_status"] == "needs_input"
    assert estimate["needs_input"] == ["sleep_continuity_metrics"]
    assert estimate["total_qaly"] == 0.0
    assert "Needs input" in estimate["personalization"]
    assert not pg.is_actionable_item(estimate)

    # Relabel and check every ranking and optimizer entry point skips it.
    protocol_items = list(items.values())
    estimates_by_id = {CBT_I_ID: estimate}
    relabeled = pg.apply_needs_input_status(protocol_items, estimates_by_id)
    by_id = {item["id"]: item for item in relabeled}
    assert by_id[CBT_I_ID]["status"] == pg.NEEDS_INPUT_STATUS
    assert estimate["status"] == pg.NEEDS_INPUT_STATUS
    assert pg.NEEDS_INPUT_STATUS not in pg.ACTIONABLE_STATUSES
    assert pg.NEEDS_INPUT_STATUS not in pg.CURRENT_STACK_STATUSES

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
    item = {"id": "x", "status": "taking"}
    estimate = {"id": "x", "status": "taking", "needs_input": ["something"]}
    relabeled = pg.apply_needs_input_status([item], {"x": estimate})
    assert relabeled[0]["status"] == "taking"
    assert estimate["status"] == "taking"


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

    assert public_recommendation_lane(CATALOG[CBT_I_ID]) == "personal_only"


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
    assert spec.needs_input == ()
    assert spec.sleep_component_relief["duration"] == pytest.approx(expected)


def test_sleep_extension_value_is_positive_free_and_finite(
    synthetic_snapshot, small_sims
):
    conn, context = synthetic_snapshot
    _set_durations(conn, 6.0)
    pipeline = _pipeline(context)
    estimate = _estimate(pipeline, SLEEP_EXTENSION_ID)
    assert estimate["value_status"] == "estimated"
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
    assert specs[SLEEP_EXTENSION_ID].needs_input == ("measured_sleep_duration",)
    estimate = _estimate(pipeline, SLEEP_EXTENSION_ID)
    assert estimate["value_status"] == "needs_input"
    assert estimate["total_qaly"] == 0.0
    relabeled = pg.apply_needs_input_status(
        list(items.values()), {SLEEP_EXTENSION_ID: estimate}
    )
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
