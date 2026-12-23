"""WHOOP and Eight Sleep nights paired before averaging duration. Synthetic."""

from __future__ import annotations

import math
import statistics

import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline, sleep_duration_line
from optiqal.sleep_baseline import (
    MIN_DEVICE_NIGHTS,
    MIN_PAIRED_NIGHTS,
    SPARSE_NIGHT_SD_H,
    combine_device_nights,
)

night_hours = st.floats(min_value=3.0, max_value=10.0, allow_nan=False)
coverage = st.sampled_from(["both", "whoop", "eight"])


def _nights_strategy(min_size=MIN_DEVICE_NIGHTS + MIN_PAIRED_NIGHTS):
    return st.lists(
        st.tuples(night_hours, coverage), min_size=min_size, max_size=60
    ).filter(lambda rows: sum(1 for _, c in rows if c == "both") >= MIN_PAIRED_NIGHTS)


def _observe(rows, whoop_shift=0.0, eight_shift=0.0):
    nights = []
    for truth, which in rows:
        whoop = truth + whoop_shift if which in ("both", "whoop") else None
        eight = truth + eight_shift if which in ("both", "eight") else None
        nights.append((whoop, eight))
    return nights


@given(values=st.lists(night_hours, min_size=MIN_PAIRED_NIGHTS, max_size=60))
def test_identical_devices_give_the_simple_mean(values):
    result = combine_device_nights([(v, v) for v in values])
    assert result.status == "paired"
    assert result.hours == pytest.approx(statistics.fmean(values), abs=1e-12)
    assert result.device_disagreement_sd_h == 0.0


@given(rows=_nights_strategy(), shift=st.floats(min_value=-1.5, max_value=1.5))
def test_swapping_device_labels_changes_nothing(rows, shift):
    nights = _observe(rows, whoop_shift=shift)
    swapped = [(eight, whoop) for whoop, eight in nights]
    first = combine_device_nights(nights)
    second = combine_device_nights(swapped)
    assert first.hours == second.hours
    assert first.device_disagreement_sd_h == second.device_disagreement_sd_h
    assert first.sampling_sd_h == second.sampling_sd_h
    assert first.status == second.status


@given(rows=_nights_strategy())
def test_single_device_nights_do_not_shift_the_estimate_when_devices_agree(rows):
    result = combine_device_nights(_observe(rows))
    truth = statistics.fmean(value for value, _ in rows)
    assert result.hours == pytest.approx(truth, abs=1e-9)
    assert result.device_disagreement_sd_h == pytest.approx(0.0, abs=1e-12)


@given(rows=_nights_strategy(), shift=st.floats(min_value=-1.5, max_value=1.5))
def test_coverage_does_not_bias_devices_with_a_constant_offset(rows, shift):
    # WHOOP reads `shift` above Eight every night. The paired estimate sits on
    # the midpoint scale whatever nights each device missed.
    result = combine_device_nights(_observe(rows, whoop_shift=shift))
    truth = statistics.fmean(value for value, _ in rows)
    assert result.hours == pytest.approx(truth + shift / 2, abs=1e-9)
    assert result.device_disagreement_sd_h == pytest.approx(abs(shift) / 2, abs=1e-9)
    assert result.device_difference_mean_h == pytest.approx(shift, abs=1e-9)


@given(rows=_nights_strategy(), shift=st.floats(min_value=-1.5, max_value=1.5))
def test_sampling_sd_is_the_standard_error_of_the_night_values(rows, shift):
    result = combine_device_nights(_observe(rows, whoop_shift=shift))
    # On the midpoint scale every night equals truth + shift / 2.
    values = [truth + shift / 2 for truth, _ in rows]
    assert result.sampling_sd_h == pytest.approx(
        statistics.stdev(values) / math.sqrt(len(values)), abs=1e-9
    )
    assert result.sd_h == pytest.approx(
        math.hypot(result.device_disagreement_sd_h, result.sampling_sd_h)
    )


def test_coverage_does_not_bias_the_average():
    # Eight reports only on the 20 short nights, WHOOP on all 40, and they agree.
    # Averaging each device's own mean would give 5.75 h.
    rows = [(5.0, "both")] * 20 + [(8.0, "whoop")] * 20
    assert combine_device_nights(_observe(rows)).hours == pytest.approx(6.5)


def test_too_few_paired_nights_fall_back_to_the_mean_of_device_means():
    nights = [(6.0, 7.0)] * (MIN_PAIRED_NIGHTS - 1)
    nights += [(6.0, None)] * MIN_DEVICE_NIGHTS + [(None, 7.0)] * MIN_DEVICE_NIGHTS
    result = combine_device_nights(nights)
    assert result.status == "insufficient_paired_nights"
    assert result.hours == pytest.approx(6.5)
    assert result.device_disagreement_sd_h == pytest.approx(0.5)
    assert result.sampling_sd_h == 0.0


def test_a_device_needs_the_minimum_nights():
    nights = [(6.0, 8.0)] * (MIN_DEVICE_NIGHTS - 1) + [(6.0, None)] * 30
    result = combine_device_nights(nights)
    assert result.status == "single_device"
    assert result.devices == ("whoop",)
    assert result.hours == pytest.approx(6.0)


def test_a_few_nights_count_with_a_wide_standard_error():
    """Too few nights is not the same as no loss."""
    result = combine_device_nights([(5.0, None)] * (MIN_DEVICE_NIGHTS - 1))
    assert (result.hours, result.status) == (5.0, "few_nights")
    assert result.devices == ("whoop",)
    assert result.sampling_sd_h == pytest.approx(
        SPARSE_NIGHT_SD_H / math.sqrt(MIN_DEVICE_NIGHTS - 1)
    )
    # A wider spread between the nights than the assumed one is kept.
    spread = combine_device_nights([(3.0, None), (None, 9.0)])
    assert spread.hours == pytest.approx(6.0)
    assert spread.sampling_sd_h == pytest.approx(3.0)
    # Nights both devices saw show how far they disagree.
    both = combine_device_nights([(6.0, 7.0), (None, None), (6.0, None)])
    assert both.hours == pytest.approx(6.25)
    assert both.nights == 2
    assert both.device_disagreement_sd_h == pytest.approx(0.5)


@pytest.mark.parametrize("nights", [[], [(None, None)] * 20])
def test_no_nights_give_no_duration(nights):
    result = combine_device_nights(nights)
    assert result.hours is None
    assert result.status == "no_nights"
    assert result.nights == 0


def test_the_standard_error_halves_across_two_unpaired_devices():
    whoop, eight = [5.0, 7.0] * MIN_DEVICE_NIGHTS, [6.0, 8.0] * MIN_DEVICE_NIGHTS
    alone = combine_device_nights([(value, None) for value in whoop])
    assert alone.status == "single_device"
    assert alone.sampling_sd_h == pytest.approx(
        statistics.stdev(whoop) / math.sqrt(len(whoop))
    )
    both = combine_device_nights(
        [(value, None) for value in whoop] + [(None, value) for value in eight]
    )
    assert both.status == "insufficient_paired_nights"
    assert both.sampling_sd_h == pytest.approx(alone.sampling_sd_h * math.sqrt(2) / 2)


def test_the_report_names_each_part_of_the_uncertainty():
    sigma = {
        "pairing_status": "few_nights",
        "paired_nights": 1,
        "nights": 4,
        "total_sd_h": 0.5,
        "construct_sd_h": 0.4,
        "threshold_sd_h": 0.3,
    }
    line = sleep_duration_line(
        {"measured_sleep_h_90d": 6.1, "sleep_duration_uncertainty": sigma}
    )
    assert "6.1 h (few nights; 1 of 4 nights paired)" in line
    assert "SD of 0.5 h: 0.4 h for the duration and 0.3 h for the 7 h and 9 h" in line
    unknown = sleep_duration_line(
        {"sleep_duration_uncertainty": {**sigma, "pairing_status": "no_nights"}}
    )
    assert "unknown" in unknown
    assert "None" not in unknown


def test_baseline_pairs_partial_coverage(synthetic_snapshot, synthetic_sleep_durations):
    conn, context = synthetic_snapshot
    # Arbitrary 91-night window: both devices on 30 nights (WHOOP 6.6 h, Eight
    # 6.0 h), and WHOOP missing on the other 61, which are short Eight nights.
    synthetic_sleep_durations(conn, [(6.6, 6.0)] * 30 + [(None, 5.2)] * 61)
    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    # Delta = 6.6 - 6.0 = +0.6; Eight-only nights move up by 0.3 h.
    assert new["measured_sleep_h_90d"] == round((30 * 6.3 + 61 * 5.5) / 91, 2)
    assert sigma["pairing_status"] == "paired"
    assert sigma["devices"] == ["whoop", "eight"]
    assert sigma["paired_nights"] == 30
    assert sigma["nights"] == 91
    assert sigma["device_difference_whoop_minus_eight_mean_h"] == 0.6
    assert sigma["device_disagreement_sd_h"] == 0.3
    values = [6.3] * 30 + [5.5] * 61
    assert sigma["sampling_sd_h"] == pytest.approx(
        statistics.stdev(values) / math.sqrt(91), abs=1e-4
    )
