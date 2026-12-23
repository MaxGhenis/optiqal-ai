"""Duration-dependent measured-to-self-report offset (Lauderdale 2008)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from optiqal.protocol_ground_up import load_baseline
from optiqal.sleep_baseline import (
    LAUDERDALE_BIAS_SE_H,
    LAUDERDALE_CALIBRATION_BETA,
    LAUDERDALE_CALIBRATION_BETA_SE,
    LAUDERDALE_ZERO_OFFSET_H,
    duration_for_construct,
    duration_sd_for_construct,
    self_report_offset_hours,
    self_report_offset_sd_hours,
)

measured_hours = st.floats(min_value=0.0, max_value=14.0, allow_nan=False)


def test_offset_matches_lauderdale_published_figures_at_its_anchor_points():
    # Version of record, PMID 18854708 abstract: reports rise 34 min per
    # measured hour; 6.8 h reported at the 6 h measured mean; over-reports of
    # 1.2 h at 5 h and 0.4 h at 7 h measured (given to 0.1 h).
    assert LAUDERDALE_CALIBRATION_BETA == 34 / 60
    assert self_report_offset_hours(6.0) == pytest.approx(0.80, abs=1e-12)
    assert self_report_offset_hours(5.0) == pytest.approx(0.80 + 26 / 60, abs=1e-12)
    assert self_report_offset_hours(7.0) == pytest.approx(0.80 - 26 / 60, abs=1e-12)
    assert round(self_report_offset_hours(5.0), 1) == 1.2
    assert round(self_report_offset_hours(7.0), 1) == 0.4
    assert self_report_offset_hours(6.0 + 0.80 / (26 / 60)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_offset_uncertainty_comes_from_the_author_manuscript_cis():
    # PMC2785092 (NIHMS159093) Table 2: bias 95% CI 0.71-0.88 h, beta
    # 0.35-0.67. The published analysis's CIs were not available.
    assert LAUDERDALE_BIAS_SE_H == pytest.approx((0.88 - 0.71) / (2 * 1.959964))
    assert LAUDERDALE_CALIBRATION_BETA_SE == pytest.approx(
        (0.67 - 0.35) / (2 * 1.959964)
    )


@given(first=measured_hours, second=measured_hours)
def test_offset_is_non_negative_and_non_increasing(first, second):
    low, high = sorted((first, second))
    assert self_report_offset_hours(low) >= self_report_offset_hours(high) >= 0.0
    # More measured sleep never means less sleep on the self-report scale.
    assert duration_for_construct(
        high, "calibrated_self_report"
    ) >= duration_for_construct(low, "calibrated_self_report")


@given(measured=measured_hours)
def test_the_measured_construct_takes_no_offset(measured):
    assert duration_for_construct(measured, "measured") == measured


@pytest.mark.parametrize(
    "measured", [5.0, 7.0, 7.6, LAUDERDALE_ZERO_OFFSET_H, 8.2, 9.5, 24.0]
)
@pytest.mark.parametrize("measured_sd", [0.05, 0.4, 1.0, 5.0, 100.0])
def test_the_sd_is_the_spread_of_the_mapping(measured, measured_sd):
    """Against numerical integration of the mapping over the measured spread."""
    grid = np.linspace(-12.0, 12.0, 20_001)
    density = np.exp(-0.5 * grid**2) / math.sqrt(2.0 * math.pi)
    mapped = np.array(
        [
            duration_for_construct(measured + measured_sd * z, "calibrated_self_report")
            for z in grid
        ]
    )
    mean = trapezoid(density * mapped, grid)
    spread = math.sqrt(trapezoid(density * (mapped - mean) ** 2, grid))
    assert duration_sd_for_construct(
        measured, measured_sd, "calibrated_self_report"
    ) == pytest.approx(
        math.hypot(spread, self_report_offset_sd_hours(measured)), abs=1e-6, rel=1e-6
    )
    # The mean is the mapping at the measured hours, which is at most this far off.
    assert (
        -1e-6 * max(1.0, measured_sd)
        <= mean - duration_for_construct(measured, "calibrated_self_report")
        <= 0.173 * measured_sd + 1e-6
    )


@given(measured_sd=st.floats(min_value=0.0, max_value=3.0, allow_nan=False))
def test_the_sd_has_the_mapping_slope_away_from_the_join_and_no_jump_at_it(measured_sd):
    def sd(measured):
        return duration_sd_for_construct(
            measured, measured_sd, "calibrated_self_report"
        )

    far = 60.0 * measured_sd + 1.0
    for measured, slope in (
        (LAUDERDALE_ZERO_OFFSET_H - far, LAUDERDALE_CALIBRATION_BETA),
        (LAUDERDALE_ZERO_OFFSET_H + far, 1.0),
    ):
        assert sd(measured) == pytest.approx(
            math.hypot(slope * measured_sd, self_report_offset_sd_hours(measured))
        )
    join = LAUDERDALE_ZERO_OFFSET_H
    assert sd(join - 1e-9) == pytest.approx(sd(join + 1e-9), abs=1e-6)


@given(measured=measured_hours)
def test_offset_sd_is_smallest_at_the_centre(measured):
    centre = self_report_offset_sd_hours(6.0)
    assert self_report_offset_sd_hours(measured) >= centre > 0.0
    assert centre == LAUDERDALE_BIAS_SE_H


def test_the_offset_and_its_sd_stop_changing_where_the_offset_reaches_zero():
    assert LAUDERDALE_ZERO_OFFSET_H == pytest.approx(7.846, abs=1e-3)
    assert self_report_offset_hours(LAUDERDALE_ZERO_OFFSET_H - 0.1) > 0.0
    for measured in (LAUDERDALE_ZERO_OFFSET_H, 9.0, 11.0):
        assert self_report_offset_hours(measured) == pytest.approx(0.0, abs=1e-12)
        assert self_report_offset_sd_hours(measured) == pytest.approx(0.157, abs=1e-3)


def test_baseline_uses_the_duration_dependent_offset(synthetic_snapshot):
    _, context = synthetic_snapshot
    # Synthetic fixture: WHOOP and Eight both 7.0 h on every night.
    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    assert new["measured_sleep_h"] == 7.0
    assert sigma["self_report_offset_h"] == pytest.approx(0.80 - 26 / 60, abs=1e-4)
    assert new["calibrated_self_report_sleep_h"] == 7.37
