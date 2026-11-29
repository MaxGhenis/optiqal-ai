"""WHOOP and Eight Sleep nights paired before averaging duration. Synthetic."""

from __future__ import annotations

import math
import statistics
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline
from optiqal.sleep_baseline import (
    MIN_DEVICE_NIGHTS,
    MIN_PAIRED_NIGHTS,
    combine_device_nights,
    measured_duration_hours,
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
def test_a_constant_device_offset_no_longer_biases_by_coverage(rows, shift):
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


def test_unpaired_average_is_biased_by_coverage_and_paired_is_not():
    # Eight reports only on short nights; WHOOP every night; devices agree.
    rows = [(5.0, "both")] * 20 + [(8.0, "whoop")] * 20
    nights = _observe(rows)
    window = {
        "whoop_sleep_h": statistics.fmean(w for w, _ in nights if w is not None),
        "eight_sleep_h": statistics.fmean(e for _, e in nights if e is not None),
    }
    assert measured_duration_hours(window) == pytest.approx(5.75)
    unpaired = combine_device_nights(nights, pairing_mode="unpaired", window=window)
    assert unpaired.hours == measured_duration_hours(window)
    assert combine_device_nights(nights).hours == pytest.approx(6.5)


def test_too_few_paired_nights_fall_back_to_the_unpaired_construct():
    nights = [(6.0, 7.0)] * (MIN_PAIRED_NIGHTS - 1)
    nights += [(6.0, None)] * MIN_DEVICE_NIGHTS + [(None, 7.0)] * MIN_DEVICE_NIGHTS
    result = combine_device_nights(nights)
    assert result.status == "insufficient_paired_nights"
    assert result.pairing_mode == "paired"
    assert result.hours == pytest.approx(6.5)
    assert result.device_disagreement_sd_h == pytest.approx(0.5)


def test_a_device_needs_the_minimum_nights():
    nights = [(6.0, 8.0)] * (MIN_DEVICE_NIGHTS - 1) + [(6.0, None)] * 30
    result = combine_device_nights(nights)
    assert result.status == "single_device"
    assert result.devices == ("whoop",)
    assert result.hours == pytest.approx(6.0)
    sparse = combine_device_nights([(6.0, None)] * (MIN_DEVICE_NIGHTS - 1))
    assert sparse.hours is None
    assert sparse.status == "no_device_with_enough_nights"
    assert sparse.nights == MIN_DEVICE_NIGHTS - 1


def test_unknown_pairing_mode_and_missing_window_raise():
    with pytest.raises(ValueError, match="pairing mode"):
        combine_device_nights([(6.0, 6.0)], pairing_mode="bogus")
    with pytest.raises(ValueError, match="sleep_window"):
        combine_device_nights([(6.0, 6.0)], pairing_mode="unpaired")


def test_baseline_pairs_partial_coverage_and_unpaired_reproduces_old(
    synthetic_snapshot, synthetic_sleep_durations
):
    conn, context = synthetic_snapshot
    # Arbitrary 91-night window: both devices on 30 nights (WHOOP 6.6 h, Eight
    # 6.0 h), and WHOOP missing on the other 61, which are short Eight nights.
    synthetic_sleep_durations(conn, [(6.6, 6.0)] * 30 + [(None, 5.2)] * 61)
    old = load_baseline(replace(context, device_pairing_mode="unpaired"))["derived"]
    eight_mean = (30 * 6.0 + 61 * 5.2) / 91
    assert old["measured_sleep_h_90d"] == round((6.6 + eight_mean) / 2, 2)
    assert old["sleep_duration_uncertainty"]["device_pairing_mode"] == "unpaired"

    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    # Delta = 6.6 - 6.0 = +0.6; Eight-only nights move up by 0.3 h.
    assert new["measured_sleep_h_90d"] == round((30 * 6.3 + 61 * 5.5) / 91, 2)
    assert sigma["device_pairing_mode"] == "paired"
    assert sigma["pairing_status"] == "paired"
    assert sigma["devices"] == ["whoop", "eight"]
    assert sigma["paired_nights"] == 30
    assert sigma["nights"] == 91
    assert sigma["device_difference_whoop_minus_eight_mean_h"] == 0.6
    assert sigma["device_difference_whoop_minus_eight_median_h"] == 0.6
    assert sigma["device_difference_whoop_minus_eight_sd_h"] == 0
    assert sigma["device_disagreement_sd_h"] == 0.3
    values = [6.3] * 30 + [5.5] * 61
    assert sigma["sampling_sd_h"] == pytest.approx(
        statistics.stdev(values) / math.sqrt(91), abs=1e-4
    )
