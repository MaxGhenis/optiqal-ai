"""Prior on the 7 h short-sleep threshold in the expected duration burden.

Watson 2015 (PMC4513271) puts the edge in [6, 7] h by consensus. The
symmetric Normal(7, 1/12) prior and the one-sided Uniform[6, 7] prior are
both available. Synthetic data only."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline
from optiqal.sleep import (
    DEFAULT_DURATION_THRESHOLD_PRIOR,
    DURATION_THRESHOLD_SD_H,
    LONG_SLEEP_RAMP_H,
    LONG_SLEEP_THRESHOLD_H,
    SHORT_SLEEP_RAMP_H,
    SHORT_SLEEP_THRESHOLD_H,
    SHORT_SLEEP_THRESHOLD_ONE_SIDED_LOW_H,
    SleepMetrics,
    _duration_burden,
    _expected_ramp,
    duration_burden,
    estimate_sleep_burden,
    expected_duration_burden,
    short_threshold_moments,
)

HINGE_LIPSCHITZ = 1.0 / SHORT_SLEEP_RAMP_H + 1.0 / LONG_SLEEP_RAMP_H
hours = st.floats(min_value=0.0, max_value=16.0, allow_nan=False)
sds = st.floats(min_value=0.0, max_value=3.0, allow_nan=False)


def _one_sided(mu, sd=0.0, **kwargs):
    return expected_duration_burden(mu, sd, threshold_prior="one_sided", **kwargs)


def _long_part(mu, sd_h=0.0):
    sd = math.hypot(sd_h, DURATION_THRESHOLD_SD_H)
    return _expected_ramp(mu - LONG_SLEEP_THRESHOLD_H, sd, LONG_SLEEP_RAMP_H)


def test_symmetric_is_the_default_and_the_uniform_spans_the_consensus_hour():
    assert DEFAULT_DURATION_THRESHOLD_PRIOR == "symmetric"
    assert SHORT_SLEEP_THRESHOLD_ONE_SIDED_LOW_H == 6.0
    assert short_threshold_moments() == (7.0, DURATION_THRESHOLD_SD_H)
    mean, sd = short_threshold_moments("one_sided")
    assert mean == 6.5
    # Uniform[6, 7] has the same SD as the symmetric prior, 1/sqrt(12) h.
    assert sd == pytest.approx(DURATION_THRESHOLD_SD_H)
    assert short_threshold_moments("one_sided", short_threshold_low_hours=6.5)[
        1
    ] == pytest.approx(0.5 / math.sqrt(12))


@given(mu=st.floats(min_value=6.0, max_value=7.0, allow_nan=False))
def test_one_sided_without_duration_sd_is_the_uniform_average_of_the_ramp(mu):
    # E over T ~ U[6, 7] of (T - mu) / 1.5 on T > mu: (7 - mu)^2 / 3.
    expected = (SHORT_SLEEP_THRESHOLD_H - mu) ** 2 / 3.0 + _long_part(mu)
    assert _one_sided(mu) == pytest.approx(expected, abs=1e-12)


@given(mu=st.floats(min_value=7.0, max_value=16.0, allow_nan=False))
def test_one_sided_short_part_vanishes_from_seven_hours_without_duration_sd(mu):
    assert _one_sided(mu) == pytest.approx(min(1.0, _long_part(mu)), abs=1e-12)


@given(mu=hours, sd=sds)
def test_one_sided_is_bounded_and_continuous(mu, sd):
    value = _one_sided(mu, sd)
    assert 0.0 <= value <= 1.0
    step = 1e-3
    gap = abs(_one_sided(mu + step, sd) - value)
    assert gap <= HINGE_LIPSCHITZ * step + 1e-12


@settings(max_examples=200)
@given(
    first=st.floats(min_value=0.0, max_value=8.0, allow_nan=False),
    second=st.floats(min_value=0.0, max_value=8.0, allow_nan=False),
    sd=sds,
)
def test_one_sided_is_non_increasing_up_to_eight_hours(first, second, sd):
    low, high = sorted((first, second))
    assert _one_sided(high, sd) <= _one_sided(low, sd) + 1e-12


@given(sd=st.floats(min_value=1e-6, max_value=3.0, allow_nan=False))
def test_one_sided_is_positive_at_seven_hours_with_duration_sd(sd):
    assert _one_sided(SHORT_SLEEP_THRESHOLD_H, sd) > 0.0


@given(mu=hours, sd=sds)
def test_a_degenerate_uniform_at_seven_is_the_symmetric_prior_with_no_sd(mu, sd):
    # Uniform[7, 7] is a point threshold; with no threshold SD on 9 h either,
    # both priors reduce to the normal ramp over sd_H alone.
    one_sided = _one_sided(
        mu, sd, short_threshold_low_hours=7.0, threshold_sd_hours=0.0
    )
    symmetric = expected_duration_burden(mu, sd, threshold_sd_hours=0.0)
    assert one_sided == pytest.approx(symmetric, abs=1e-12)
    if sd == 0.0:
        assert one_sided == pytest.approx(_duration_burden(mu), abs=1e-12)


@given(mu=hours, sd=sds)
def test_point_mode_ignores_the_prior(mu, sd):
    assert duration_burden(
        mu, sd, mode="point", threshold_prior="one_sided"
    ) == _duration_burden(mu)


@pytest.mark.parametrize(
    ("mu", "sd", "low"),
    [(5.0, 0.3, 6.0), (6.5, 0.2, 6.0), (7.0, 0.15, 6.0), (6.8, 0.4, 6.5)],
)
def test_one_sided_closed_form_matches_numerical_integration(mu, sd, low):
    thresholds = np.linspace(low, SHORT_SLEEP_THRESHOLD_H, 1001)
    grid = np.linspace(mu - 12 * sd, mu + 12 * sd, 4001)
    density = np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    per_threshold = [
        np.trapezoid(density * np.clip((t - grid) / SHORT_SLEEP_RAMP_H, 0, 1), grid)
        for t in thresholds
    ]
    numerical = float(np.trapezoid(per_threshold, thresholds)) / (
        SHORT_SLEEP_THRESHOLD_H - low
    )
    closed = _one_sided(mu, sd, short_threshold_low_hours=low) - _long_part(mu, sd)
    assert closed == pytest.approx(numerical, abs=1e-6)


def test_invalid_prior_or_bound_raises():
    with pytest.raises(ValueError, match="threshold prior"):
        expected_duration_burden(7.0, 0.1, threshold_prior="bogus")
    with pytest.raises(ValueError, match="threshold prior"):
        duration_burden(7.0, mode="point", threshold_prior="bogus")
    with pytest.raises(ValueError, match="threshold prior"):
        short_threshold_moments("bogus")
    with pytest.raises(ValueError, match="short_threshold_low_hours"):
        _one_sided(7.0, 0.1, short_threshold_low_hours=7.5)


def test_one_sided_removes_the_seven_hour_web_burden():
    # Web/public path: a reported 7 h with no measurement SD.
    metrics = SleepMetrics(duration_hours=7.0)
    symmetric = estimate_sleep_burden(metrics).component_burdens["duration"]
    one_sided = estimate_sleep_burden(
        metrics, duration_threshold_prior="one_sided"
    ).component_burdens["duration"]
    assert symmetric == pytest.approx(expected_duration_burden(7.0, 0.0))
    assert symmetric > 0.05
    assert one_sided == pytest.approx(_long_part(7.0), abs=1e-12)
    assert one_sided < 1e-12


def test_baseline_threshold_prior_switch(synthetic_snapshot):
    _, context = synthetic_snapshot
    default = load_baseline(context)["derived"]
    sigma = default["sleep_duration_uncertainty"]
    assert sigma["duration_threshold_prior"] == "symmetric"
    assert sigma["short_threshold_mean_h"] == 7.0
    assert sigma["short_threshold_sd_h"] == pytest.approx(
        DURATION_THRESHOLD_SD_H, abs=1e-4
    )

    one_sided = load_baseline(replace(context, duration_threshold_prior="one_sided"))
    derived = one_sided["derived"]
    sigma_one = derived["sleep_duration_uncertainty"]
    assert sigma_one["duration_threshold_prior"] == "one_sided"
    assert sigma_one["short_threshold_mean_h"] == 6.5
    assert sigma_one["construct_sd_h"] == sigma["construct_sd_h"]
    assert sigma_one["total_sd_h"] == pytest.approx(
        math.hypot(sigma["construct_sd_h"], DURATION_THRESHOLD_SD_H), abs=1e-3
    )
    calibrated = derived["calibrated_self_report_sleep_h_90d"]
    burden = duration_burden(
        calibrated, sigma_one["construct_sd_h"], threshold_prior="one_sided"
    )
    assert derived["calibrated_self_report_duration_burden"] == pytest.approx(
        burden, abs=1e-3
    )
    # Uniform[6, 7] has mean 6.5 h, so it never carries more short-sleep
    # burden than the symmetric prior here (calibrated duration above 7 h).
    assert (
        derived["calibrated_self_report_duration_burden"]
        <= default["calibrated_self_report_duration_burden"]
    )
