"""Duration-dependent measured-to-self-report offset (Lauderdale 2008)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline
from optiqal.sleep_baseline import (
    LAUDERDALE_BIAS_AT_CENTER_H,
    LAUDERDALE_BIAS_SE_H,
    LAUDERDALE_CALIBRATION_BETA,
    LAUDERDALE_CALIBRATION_BETA_SE,
    MEASURED_TO_SELF_REPORT_OFFSET_H,
    duration_for_construct,
    self_report_offset_hours,
    self_report_offset_sd_hours,
    self_report_scale_slope,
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
    assert LAUDERDALE_BIAS_AT_CENTER_H == MEASURED_TO_SELF_REPORT_OFFSET_H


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
def test_flat_offset_is_the_old_construct(measured):
    assert self_report_offset_hours(measured, "flat") == 0.8
    assert (
        duration_for_construct(measured, "calibrated_self_report", "flat")
        == measured + 0.8
    )
    assert self_report_scale_slope(measured, "flat") == 1.0
    assert duration_for_construct(measured, "measured") == measured


@given(measured=st.floats(min_value=0.5, max_value=7.5, allow_nan=False))
def test_scale_slope_matches_the_mapping_derivative(measured):
    step = 1e-6
    numeric = (
        duration_for_construct(measured + step, "calibrated_self_report")
        - duration_for_construct(measured - step, "calibrated_self_report")
    ) / (2 * step)
    assert self_report_scale_slope(measured) == pytest.approx(numeric, abs=1e-6)


@given(measured=measured_hours)
def test_offset_sd_is_smallest_at_the_centre(measured):
    centre = self_report_offset_sd_hours(6.0)
    assert self_report_offset_sd_hours(measured) >= centre > 0.0
    assert self_report_offset_sd_hours(measured, "flat") == pytest.approx(centre)


def test_invalid_offset_mode_raises():
    with pytest.raises(ValueError, match="offset mode"):
        self_report_offset_hours(6.0, "bogus")
    with pytest.raises(ValueError, match="offset mode"):
        duration_for_construct(6.0, "calibrated_self_report", "bogus")


def test_baseline_uses_the_duration_dependent_offset(synthetic_snapshot):
    _, context = synthetic_snapshot
    # Synthetic fixture: WHOOP and Eight both 7.0 h on every night.
    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    assert new["measured_sleep_h_90d"] == 7.0
    assert sigma["offset_mode"] == "duration_dependent"
    assert sigma["self_report_offset_h"] == pytest.approx(0.80 - 26 / 60, abs=1e-4)
    assert sigma["self_report_scale_slope"] == pytest.approx(34 / 60)
    assert new["calibrated_self_report_sleep_h_90d"] == 7.37
    old = load_baseline(replace(context, offset_mode="flat"))["derived"]
    assert old["calibrated_self_report_sleep_h_90d"] == 7.8
    assert old["sleep_duration_uncertainty"]["self_report_offset_h"] == 0.8
