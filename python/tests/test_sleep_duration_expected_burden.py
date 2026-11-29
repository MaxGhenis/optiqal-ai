"""Expected (smooth) sleep-duration burden over baseline and threshold
uncertainty. Synthetic data only."""

from __future__ import annotations

import math
import statistics
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline
from optiqal.sleep import (
    DURATION_THRESHOLD_SD_H,
    LONG_SLEEP_RAMP_H,
    SHORT_SLEEP_RAMP_H,
    SHORT_SLEEP_THRESHOLD_H,
    SleepMetrics,
    _duration_burden,
    duration_burden,
    estimate_sleep_burden,
    expected_duration_burden,
)
from optiqal.sleep_baseline import (
    duration_for_construct,
    duration_sd_for_construct,
    self_report_offset_sd_hours,
    self_report_scale_slope,
)

# |E f(X) - f(mu)| <= Lip(f) E|X - mu| = Lip(f) sd sqrt(2/pi); the duration
# hinge is (1/1.5 + 1/2)-Lipschitz (the two ramps never overlap).
HINGE_LIPSCHITZ = 1.0 / SHORT_SLEEP_RAMP_H + 1.0 / LONG_SLEEP_RAMP_H

hours = st.floats(min_value=0.0, max_value=16.0, allow_nan=False)
sds = st.floats(min_value=0.0, max_value=3.0, allow_nan=False)
positive_sds = st.floats(min_value=1e-6, max_value=3.0, allow_nan=False)
measured_hours = st.floats(min_value=0.0, max_value=14.0, allow_nan=False)


@given(mu=hours, sd=sds, threshold_sd=sds)
def test_expected_burden_is_bounded_and_within_lipschitz_bound_of_hinge(
    mu, sd, threshold_sd
):
    value = expected_duration_burden(mu, sd, threshold_sd_hours=threshold_sd)
    assert 0.0 <= value <= 1.0
    total_sd = math.hypot(sd, threshold_sd)
    bound = HINGE_LIPSCHITZ * total_sd * math.sqrt(2.0 / math.pi) + 1e-12
    assert abs(value - _duration_burden(mu)) <= bound


@given(mu=hours, sd=st.floats(min_value=0.0, max_value=1e-7, allow_nan=False))
def test_vanishing_sigma_recovers_the_hinge_at_every_mean(mu, sd):
    exact = expected_duration_burden(mu, 0.0, threshold_sd_hours=0.0)
    assert exact == _duration_burden(mu)
    near = expected_duration_burden(mu, sd, threshold_sd_hours=0.0)
    assert abs(near - _duration_burden(mu)) <= 1e-7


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
        expected_duration_burden(high, sd, threshold_sd_hours=threshold_sd)
        <= expected_duration_burden(low, sd, threshold_sd_hours=threshold_sd) + 1e-12
    )


@given(mu=hours, step=st.floats(min_value=0.0, max_value=1.0), sd=sds)
def test_expected_burden_is_lipschitz_continuous_in_the_mean(mu, step, sd):
    gap = abs(
        expected_duration_burden(mu + step, sd) - expected_duration_burden(mu, sd)
    )
    assert gap <= HINGE_LIPSCHITZ * step + 1e-12


@given(sd=positive_sds, threshold_sd=sds)
def test_expected_burden_is_strictly_positive_at_the_threshold(sd, threshold_sd):
    assert (
        expected_duration_burden(
            SHORT_SLEEP_THRESHOLD_H, sd, threshold_sd_hours=threshold_sd
        )
        > 0.0
    )
    # The default threshold SD alone already removes the cliff.
    assert expected_duration_burden(SHORT_SLEEP_THRESHOLD_H) > 0.0
    assert expected_duration_burden(SHORT_SLEEP_THRESHOLD_H + 0.05) > 0.0


@pytest.mark.parametrize(
    ("mu", "sd"), [(6.5, 0.4), (7.0, 0.3), (5.0, 1.0), (9.5, 0.5), (8.0, 2.0)]
)
def test_closed_form_matches_numerical_integration(mu, sd):
    grid = np.linspace(mu - 12 * sd, mu + 12 * sd, 200_001)
    density = np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    hinge = np.array([_duration_burden(float(x)) for x in grid])
    numerical = float(np.trapezoid(density * hinge, grid))
    assert expected_duration_burden(mu, sd, threshold_sd_hours=0.0) == pytest.approx(
        numerical, abs=1e-8
    )


def test_threshold_sd_adds_in_quadrature():
    combined = expected_duration_burden(6.6, 0.3, threshold_sd_hours=0.4)
    assert combined == pytest.approx(
        expected_duration_burden(6.6, 0.5, threshold_sd_hours=0.0)
    )
    assert DURATION_THRESHOLD_SD_H == pytest.approx(1 / math.sqrt(12))


@given(mu=st.one_of(st.none(), hours), sd=st.one_of(st.none(), sds))
def test_point_mode_is_the_old_hinge_exactly(mu, sd):
    assert duration_burden(mu, sd, mode="point") == _duration_burden(mu)
    metrics = SleepMetrics(duration_hours=mu, duration_sd_hours=sd)
    assert estimate_sleep_burden(
        metrics, duration_burden_mode="point"
    ).component_burdens["duration"] == _duration_burden(mu)


def test_expected_mode_is_the_default_everywhere():
    metrics = SleepMetrics(duration_hours=7.0)
    assert estimate_sleep_burden(metrics).component_burdens[
        "duration"
    ] == pytest.approx(expected_duration_burden(7.0, None))
    assert estimate_sleep_burden(metrics).component_burdens["duration"] > 0.0
    assert duration_burden(None) == 0.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="duration burden mode"):
        duration_burden(7.0, mode="bogus")
    with pytest.raises(ValueError, match="duration_sd_hours"):
        expected_duration_burden(7.0, -0.1)
    with pytest.raises(ValueError, match="threshold_sd_hours"):
        expected_duration_burden(7.0, 0.1, threshold_sd_hours=float("nan"))


@given(measured=measured_hours, measured_sd=sds)
def test_construct_sd_combines_components(measured, measured_sd):
    assert duration_sd_for_construct(measured, measured_sd, "measured") == (measured_sd)
    calibrated = duration_sd_for_construct(
        measured, measured_sd, "calibrated_self_report"
    )
    slope = self_report_scale_slope(measured)
    offset_sd = self_report_offset_sd_hours(measured)
    assert calibrated == pytest.approx(math.hypot(slope * measured_sd, offset_sd))
    assert offset_sd > 0.0
    assert duration_sd_for_construct(None, 0.1, "measured") is None


def test_baseline_expected_burden_uses_every_sigma_component(
    synthetic_snapshot, synthetic_sleep_durations
):
    conn, context = synthetic_snapshot
    # Arbitrary 91-night window: both devices on 30 nights (WHOOP 6.6 h, Eight
    # 6.0 h), and WHOOP missing on the other 61, which are short Eight nights.
    synthetic_sleep_durations(conn, [(6.6, 6.0)] * 30 + [(None, 5.2)] * 61)
    old_context = replace(
        context,
        device_pairing_mode="unpaired",
        offset_mode="flat",
        duration_burden_mode="point",
    )
    old = load_baseline(old_context)["derived"]
    old_measured = (6.6 + (30 * 6.0 + 61 * 5.2) / 91) / 2
    assert old["measured_sleep_h_90d"] == round(old_measured, 2)
    assert old["combined_sleep_h_90d"] == round(old_measured + 0.8, 2)
    assert old["calibrated_self_report_duration_burden"] == _duration_burden(
        old_measured + 0.8
    )
    assert old["measured_duration_burden"] == _duration_burden(old_measured)
    assert old["sleep_duration_uncertainty"]["total_sd_h"] == 0.0

    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    assert sigma["duration_burden_mode"] == "expected"
    paired_measured = (30 * 6.3 + 61 * 5.5) / 91
    values = [6.3] * 30 + [5.5] * 61
    measured_sd = math.hypot(0.3, statistics.stdev(values) / math.sqrt(91))
    assert sigma["measured_sd_h"] == pytest.approx(measured_sd, abs=1e-4)
    calibrated = duration_for_construct(paired_measured, "calibrated_self_report")
    calibrated_sd = duration_sd_for_construct(
        paired_measured, measured_sd, "calibrated_self_report"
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
        duration_burden(paired_measured, measured_sd)
    )
    measured = load_baseline(replace(context, duration_construct="measured"))
    assert measured["derived"]["sleep_duration_uncertainty"][
        "construct_sd_h"
    ] == pytest.approx(measured_sd, abs=1e-4)
    # Each switch alone is reachable and moves the output it governs.
    for field, value, moved in (
        ("device_pairing_mode", "unpaired", "measured_sleep_h_90d"),
        ("offset_mode", "flat", "calibrated_self_report_sleep_h_90d"),
        ("duration_burden_mode", "point", "calibrated_self_report_duration_burden"),
    ):
        one = load_baseline(replace(context, **{field: value}))["derived"]
        assert one["sleep_duration_uncertainty"][field] == value
        assert one[moved] != new[moved]
