"""Expected (smooth) sleep-duration burden over baseline and threshold
uncertainty. Synthetic data only."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from optiqal.protocol_ground_up import load_baseline
from optiqal.sleep import (
    DURATION_THRESHOLD_SD_H,
    LONG_SLEEP_RAMP_H,
    LONG_SLEEP_THRESHOLD_H,
    SHORT_SLEEP_RAMP_H,
    SHORT_SLEEP_THRESHOLD_H,
    SleepMetrics,
    duration_burden,
    estimate_sleep_burden,
)
from optiqal.sleep_baseline import (
    NIGHTLY_SD_H,
    duration_for_construct,
    duration_sd_for_construct,
    self_report_offset_sd_hours,
)

# |E f(X) - f(mu)| <= Lip(f) E|X - mu| = Lip(f) sd sqrt(2/pi); the duration
# hinge is (1/1.5 + 1/2)-Lipschitz (the two ramps never overlap).
HINGE_LIPSCHITZ = 1.0 / SHORT_SLEEP_RAMP_H + 1.0 / LONG_SLEEP_RAMP_H

hours = st.floats(min_value=0.0, max_value=16.0, allow_nan=False)
sds = st.floats(min_value=0.0, max_value=3.0, allow_nan=False)
positive_sds = st.floats(min_value=1e-6, max_value=3.0, allow_nan=False)
measured_hours = st.floats(min_value=0.0, max_value=14.0, allow_nan=False)


def _hinge(duration):
    """The sharp-edged burden: no uncertainty in the duration or the thresholds."""
    short = (SHORT_SLEEP_THRESHOLD_H - duration) / SHORT_SLEEP_RAMP_H
    long = (duration - LONG_SLEEP_THRESHOLD_H) / LONG_SLEEP_RAMP_H
    return min(1.0, max(0.0, short, long))


@given(mu=hours, sd=sds, threshold_sd=sds)
def test_expected_burden_is_bounded_and_within_lipschitz_bound_of_hinge(
    mu, sd, threshold_sd
):
    value = duration_burden(mu, sd, threshold_sd_hours=threshold_sd)
    assert 0.0 <= value <= 1.0
    total_sd = math.hypot(sd, threshold_sd)
    bound = HINGE_LIPSCHITZ * total_sd * math.sqrt(2.0 / math.pi) + 1e-12
    assert abs(value - _hinge(mu)) <= bound


@given(mu=hours, sd=st.floats(min_value=0.0, max_value=1e-7, allow_nan=False))
def test_vanishing_sigma_recovers_the_hinge_at_every_mean(mu, sd):
    exact = duration_burden(mu, 0.0, threshold_sd_hours=0.0)
    assert exact == _hinge(mu)
    near = duration_burden(mu, sd, threshold_sd_hours=0.0)
    assert abs(near - _hinge(mu)) <= 1e-7


@settings(max_examples=200)
@given(
    first=st.floats(min_value=0.0, max_value=8.0, allow_nan=False),
    second=st.floats(min_value=0.0, max_value=8.0, allow_nan=False),
    sd=sds,
    threshold_sd=sds,
)
def test_expected_burden_is_non_increasing_up_to_eight_hours(
    first, second, sd, threshold_sd
):
    # Below the 7-9 h midpoint the short-sleep ramp dominates; above it the
    # long-sleep ramp makes the burden U-shaped, as the hinge itself is.
    low, high = sorted((first, second))
    assert (
        duration_burden(high, sd, threshold_sd_hours=threshold_sd)
        <= duration_burden(low, sd, threshold_sd_hours=threshold_sd) + 1e-12
    )


@given(mu=hours, step=st.floats(min_value=0.0, max_value=1.0), sd=sds)
def test_expected_burden_is_lipschitz_continuous_in_the_mean(mu, step, sd):
    gap = abs(duration_burden(mu + step, sd) - duration_burden(mu, sd))
    assert gap <= HINGE_LIPSCHITZ * step + 1e-12


@given(sd=positive_sds, threshold_sd=sds)
def test_expected_burden_is_strictly_positive_at_the_threshold(sd, threshold_sd):
    assert (
        duration_burden(SHORT_SLEEP_THRESHOLD_H, sd, threshold_sd_hours=threshold_sd)
        > 0.0
    )
    # The default threshold SD alone already removes the cliff.
    assert duration_burden(SHORT_SLEEP_THRESHOLD_H) > 0.0
    assert duration_burden(SHORT_SLEEP_THRESHOLD_H + 0.05) > 0.0


@pytest.mark.parametrize(
    ("mu", "sd"), [(6.5, 0.4), (7.0, 0.3), (5.0, 1.0), (9.5, 0.5), (8.0, 2.0)]
)
def test_closed_form_matches_numerical_integration(mu, sd):
    grid = np.linspace(mu - 12 * sd, mu + 12 * sd, 200_001)
    density = np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    hinge = np.array([_hinge(float(x)) for x in grid])
    numerical = float(trapezoid(density * hinge, grid))
    assert duration_burden(mu, sd, threshold_sd_hours=0.0) == pytest.approx(
        numerical, abs=1e-8
    )


@pytest.mark.parametrize("mu", [6.6, 8.0, 9.0, 10.8])
def test_threshold_sd_adds_in_quadrature(mu):
    combined = duration_burden(mu, 0.3, threshold_sd_hours=0.4)
    assert combined == pytest.approx(
        duration_burden(mu, 0.5, threshold_sd_hours=0.0), rel=1e-9
    )
    assert DURATION_THRESHOLD_SD_H == pytest.approx(1 / math.sqrt(12))


@pytest.mark.parametrize("mu", [6.6, 7.0, 8.0, 9.0, 10.8])
def test_both_uncertainties_reach_both_ramps(mu, sd=0.3, threshold_sd=0.4):
    """Integrate over the hours and over each threshold, one ramp at a time."""
    z = np.linspace(-8.0, 8.0, 1601)
    weight = np.exp(-0.5 * z**2)
    weight /= weight.sum()
    slept, error = mu + sd * z[:, None], threshold_sd * z[None, :]
    expected = 0.0
    for gap, ramp in (
        (SHORT_SLEEP_THRESHOLD_H + error - slept, SHORT_SLEEP_RAMP_H),
        (slept - LONG_SLEEP_THRESHOLD_H - error, LONG_SLEEP_RAMP_H),
    ):
        expected += float(weight @ np.clip(gap / ramp, 0.0, 1.0) @ weight)
    assert expected > 1e-3
    assert duration_burden(mu, sd, threshold_sd_hours=threshold_sd) == pytest.approx(
        expected, abs=1e-5
    )


def test_a_sleep_estimate_averages_over_the_threshold():
    """Seven hours with no measurement error still carries the threshold's."""
    burden = estimate_sleep_burden(SleepMetrics(duration_hours=7.0)).component_burdens[
        "duration"
    ]
    assert burden == pytest.approx(duration_burden(7.0, 0.0))
    assert burden > 0.0
    wider = SleepMetrics(duration_hours=7.0, duration_sd_hours=0.4)
    assert estimate_sleep_burden(wider).component_burdens["duration"] == pytest.approx(
        duration_burden(7.0, 0.4)
    )
    assert duration_burden(None) == 0.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="duration_sd_hours"):
        duration_burden(7.0, -0.1)
    with pytest.raises(ValueError, match="threshold_sd_hours"):
        duration_burden(7.0, 0.1, threshold_sd_hours=float("nan"))


@given(measured=measured_hours, measured_sd=sds)
def test_construct_sd_combines_components(measured, measured_sd):
    assert duration_sd_for_construct(measured, measured_sd, "measured") == (measured_sd)
    calibrated = duration_sd_for_construct(
        measured, measured_sd, "calibrated_self_report"
    )
    offset_sd = self_report_offset_sd_hours(measured)
    # The mapping never stretches a difference, nor shrinks it below 34/60.
    assert calibrated <= math.hypot(measured_sd, offset_sd) + 1e-12
    assert calibrated >= math.hypot(34 / 60 * measured_sd, offset_sd) - 1e-12
    assert offset_sd > 0.0
    assert duration_sd_for_construct(None, 0.1, "measured") is None


def test_baseline_expected_burden_uses_every_sigma_component(
    synthetic_snapshot, synthetic_sleep_durations
):
    conn, context = synthetic_snapshot
    # Both devices on the 30 nights of the last month (WHOOP 6.6 h, Eight 6.0 h),
    # and WHOOP missing on the other 61, which are short Eight nights.
    synthetic_sleep_durations(conn, [(6.6, 6.0)] * 30 + [(None, 5.2)] * 61)
    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    # (30 * 6.0 + 61 * 5.2) / 91 = 5.46, which the files give as 5.5.
    mean = (6.6 + 5.5) / 2
    # Half of the distance between the averages, and WHOOP's one month of ten nights.
    measured_sd = math.hypot((6.6 - 5.5) / 2, NIGHTLY_SD_H / math.sqrt(10))
    assert sigma["measured_sd_h"] == pytest.approx(measured_sd, abs=1e-4)
    calibrated = duration_for_construct(mean, "calibrated_self_report")
    calibrated_sd = duration_sd_for_construct(
        mean, measured_sd, "calibrated_self_report"
    )
    assert sigma["calibrated_self_report_sd_h"] == pytest.approx(
        calibrated_sd, abs=1e-4
    )
    assert sigma["construct_sd_h"] == sigma["calibrated_self_report_sd_h"]
    assert sigma["threshold_sd_h"] == pytest.approx(DURATION_THRESHOLD_SD_H, abs=1e-4)
    assert sigma["total_sd_h"] == pytest.approx(
        math.hypot(calibrated_sd, DURATION_THRESHOLD_SD_H), abs=1e-4
    )
    burden = duration_burden(calibrated, calibrated_sd)
    assert new["calibrated_self_report_duration_burden"] == pytest.approx(burden)
    assert new["sleep_component_burdens"]["duration"] == pytest.approx(burden, abs=1e-3)
    assert new["measured_duration_burden"] == pytest.approx(
        duration_burden(mean, measured_sd)
    )
    measured = load_baseline(replace(context, duration_construct="measured"))
    assert measured["derived"]["sleep_duration_uncertainty"][
        "construct_sd_h"
    ] == pytest.approx(measured_sd, abs=1e-4)
