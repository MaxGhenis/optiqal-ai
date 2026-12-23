"""WHOOP and Eight Sleep nights combined into one habitual duration. Synthetic."""

from __future__ import annotations

import math
import statistics

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline, sleep_duration_lines
from optiqal.sleep_baseline import (
    DEVICE_BIAS_SD_H,
    MIN_NIGHTS_FOR_SPREAD,
    SPARSE_NIGHT_SD_H,
    combine_device_nights,
)

night_hours = st.floats(min_value=3.0, max_value=10.0, allow_nan=False)
coverage = st.sampled_from(["both", "whoop", "eight"])
# Two biases' offset has twice one bias's variance, and their mean has half.
PRIOR = 2 * DEVICE_BIAS_SD_H**2
HALFWAY_BIAS = DEVICE_BIAS_SD_H / math.sqrt(2)


def _nights_strategy():
    """At least ten nights that both devices recorded, and any others."""
    return st.builds(
        lambda shared, others: [(truth, "both") for truth in shared] + others,
        st.lists(night_hours, min_size=MIN_NIGHTS_FOR_SPREAD, max_size=30),
        st.lists(st.tuples(night_hours, coverage), max_size=30),
    )


def _observe(rows, whoop_shift=0.0):
    return [
        (
            truth + whoop_shift if which in ("both", "whoop") else None,
            truth if which in ("both", "eight") else None,
        )
        for truth, which in rows
    ]


@given(values=st.lists(night_hours, min_size=MIN_NIGHTS_FOR_SPREAD, max_size=60))
def test_identical_devices_give_the_simple_mean(values):
    result = combine_device_nights([(v, v) for v in values])
    assert result.paired_nights == result.nights == len(values)
    assert result.hours == pytest.approx(statistics.fmean(values), abs=1e-12)
    # Two devices that agree can still both be off.
    assert result.device_bias_sd_h == pytest.approx(HALFWAY_BIAS)


@given(
    nights=st.lists(
        st.tuples(st.none() | night_hours, st.none() | night_hours), max_size=40
    )
)
def test_any_window_gives_an_average_within_reach_of_its_nights(nights):
    result = combine_device_nights(nights)
    observed = [value for night in nights for value in night if value is not None]
    if not observed:
        assert (result.hours, result.nights, result.devices) == (None, 0, ())
        return
    # No night moves by more than half of the largest difference in the window.
    slack = (max(observed) - min(observed)) / 2 + 1e-9
    assert min(observed) - slack <= result.hours <= max(observed) + slack
    assert result.nights == sum(night != (None, None) for night in nights)
    assert HALFWAY_BIAS - 1e-12 <= result.device_bias_sd_h < math.inf
    assert result.sd_h == pytest.approx(
        math.hypot(result.device_bias_sd_h, result.sampling_sd_h)
    )
    swapped = combine_device_nights([(eight, whoop) for whoop, eight in nights])
    assert (swapped.hours, swapped.sd_h) == (result.hours, result.sd_h)


@given(rows=_nights_strategy(), shift=st.floats(min_value=-1.5, max_value=1.5))
def test_coverage_does_not_bias_devices_with_a_constant_offset(rows, shift):
    # WHOOP reads `shift` above Eight every night. The estimate sits halfway
    # between them whatever nights each device missed.
    result = combine_device_nights(_observe(rows, whoop_shift=shift))
    values = [truth + shift / 2 for truth, _ in rows]
    assert result.hours == pytest.approx(statistics.fmean(values), abs=1e-9)
    assert result.device_difference_mean_h == pytest.approx(shift, abs=1e-9)
    assert result.device_bias_sd_h == pytest.approx(
        max(HALFWAY_BIAS, abs(shift) / 2), abs=1e-9
    )
    assert result.sampling_sd_h == pytest.approx(
        statistics.stdev(values) / math.sqrt(len(values)), abs=1e-9
    )


@pytest.mark.parametrize("nights", [1, 9, 10, 90, 91])
def test_one_device_carries_its_whole_bias(nights):
    result = combine_device_nights([(None, 5.0)] * nights)
    assert (result.hours, result.devices) == (5.0, ("eight",))
    assert result.device_bias_sd_h == pytest.approx(DEVICE_BIAS_SD_H)
    # Too few nights is not the same as certain nights.
    few = nights < 10
    assert result.sampling_sd_h == pytest.approx(
        SPARSE_NIGHT_SD_H / math.sqrt(nights) if few else 0.0
    )


def test_a_wider_spread_between_a_few_nights_is_kept():
    result = combine_device_nights([(3.0, None), (9.0, None)])
    assert result.hours == pytest.approx(6.0)
    assert result.sampling_sd_h == pytest.approx(3.0)


def _offset(seen, error):
    """Posterior mean and SD of the offset, by hand."""
    precision = 1 / PRIOR + 1 / error**2
    return seen / error**2 / precision, 1 / math.sqrt(precision)


@pytest.mark.parametrize(
    ("nights", "seen", "error", "moved_by"),
    [
        # Nine shared nights that agree, and one more for each device.
        pytest.param(
            [(6.0, 6.0)] * 4
            + [(8.0, 8.0)] * 4
            + [(7.0, 7.0), (7.0, None), (None, 7.0)],
            0.0,
            1 / 3,
            0.0,
            id="nine-shared-nights-agree",
        ),
        # The shared nights agree, so 8 h and 4 h on the others are different
        # nights, not a 4 h offset.
        pytest.param(
            [(6.0, 6.0)] * 5 + [(8.0, None)] * 5 + [(None, 4.0)] * 5,
            0.0,
            1 / math.sqrt(5),
            0.0,
            id="different-nights-are-not-an-offset",
        ),
        # The gap averages 0 but swings by 1 h.
        pytest.param(
            [(7.5, 6.5)] * 5 + [(6.5, 7.5)] * 5 + [(7.0, None)] * 80,
            0.0,
            math.sqrt(10 / 9) / math.sqrt(10),
            (10 - 90) / 180,
            id="a-swinging-gap",
        ),
        # 90 of 91 readings are 7 h. The one that isn't, on the only shared night,
        # must not move the others by half of its 4 h gap.
        pytest.param(
            [(7.0, None)] * 80 + [(None, 7.0)] * 9 + [(7.0, 3.0)],
            4.0,
            1.0,
            (10 - 81) / 180,
            id="one-odd-shared-night",
        ),
        # Few enough shared nights that the median and the mean gap differ.
        pytest.param(
            [(7.0, 7.0), (7.0, 7.0), (7.0, 4.0)] + [(6.0, None)] * 12,
            1.0,
            math.sqrt(3) / math.sqrt(3),
            (3 - 15) / 30,
            id="three-shared-nights",
        ),
        # A reading of zero is a reading, on a shared night and on its own.
        pytest.param(
            [(1.0, 0.0)] * 4 + [(0.0, None)] * 6,
            1.0,
            1 / 2,
            (4 - 10) / 20,
            id="zero-is-a-reading",
        ),
        # No shared night: the 2 h gap may be the devices or the nights.
        pytest.param(
            [(6.0, None)] * 9 + [(None, 8.0)] * 3,
            -2.0,
            math.sqrt(1 + 1 / 9 + 1 / 3),
            (3 - 9) / 24,
            id="no-shared-night",
        ),
        # The devices' means, not their medians, and each mean's own error.
        pytest.param(
            [(5.0, None)] * 6 + [(8.0, None)] * 3 + [(None, 9.0)] * 2 + [(None, 6.0)],
            -2.0,
            math.sqrt(1 + 1.5**2 / 9 + 3 / 3),
            (3 - 9) / 24,
            id="no-shared-night-and-uneven-nights",
        ),
        pytest.param(
            [(6.0, None)] * 45 + [(None, 8.0)] * 46,
            -2.0,
            1.0,
            1 / 182,
            id="a-device-swapped-halfway",
        ),
    ],
)
def test_worked_examples(nights, seen, error, moved_by):
    offset, offset_sd = _offset(seen, error)
    values = [
        statistics.fmean(
            value
            for value in (
                None if whoop is None else whoop - offset / 2,
                None if eight is None else eight + offset / 2,
            )
            if value is not None
        )
        for whoop, eight in nights
    ]
    spread = statistics.stdev(values)
    if len(values) < MIN_NIGHTS_FOR_SPREAD:
        spread = max(spread, SPARSE_NIGHT_SD_H)
    result = combine_device_nights(nights)
    assert result.hours == pytest.approx(statistics.fmean(values), abs=1e-12)
    # The gap as measured, before any weight.
    shared = [night for night in nights if None not in night]
    assert result.paired_nights == len(shared)
    assert result.device_difference_mean_h == (
        pytest.approx(seen, abs=1e-12) if shared else None
    )
    assert result.sampling_sd_h == pytest.approx(spread / math.sqrt(len(values)))
    assert result.device_bias_sd_h == pytest.approx(
        math.hypot(max(HALFWAY_BIAS, abs(offset) / 2), moved_by * offset_sd)
    )


def test_the_worked_examples_in_hours():
    """The same windows as plain numbers, so that a wrong formula can't hide."""
    odd = combine_device_nights([(7.0, None)] * 80 + [(None, 7.0)] * 9 + [(7.0, 3.0)])
    assert (round(odd.hours, 2), round(odd.sd_h, 2)) == (6.32, 0.88)
    apart = combine_device_nights([(6.0, None)] * 9 + [(None, 8.0)] * 3)
    assert (round(apart.hours, 2), round(apart.sd_h, 2)) == (6.67, 0.49)
    agree = combine_device_nights(
        [(6.0, 6.0)] * 5 + [(8.0, None)] * 5 + [(None, 4.0)] * 5
    )
    assert (round(agree.hours, 2), round(agree.device_bias_sd_h, 2)) == (6.0, 0.42)
    far = combine_device_nights([(6.0, 9.0)] * 30)
    assert (far.hours, far.device_bias_sd_h) == (7.5, 1.5)


@pytest.mark.parametrize(
    ("whoop_only", "eight_only", "shared"),
    [(80, 9, 1), (75, 10, 5), (30, 20, 41), (90, 0, 0), (45, 46, 0), (5, 3, 0)],
)
@pytest.mark.parametrize(("bias_sd", "covered"), [(0.4, 0.94), (0.8, 0.82)])
def test_the_range_covers_the_truth(whoop_only, eight_only, shared, bias_sd, covered):
    """Redraw nights, device errors and biases, and see how often it holds.

    0.4 h is the spread of the six wearables' averages, 0.8 h is twice that.
    """
    rng = np.random.default_rng(20261223)
    total, inside = whoop_only + eight_only + shared, 0
    for _ in range(600):
        truth = rng.normal(7.0, 1.0, total)
        whoop, eight = (
            truth + rng.normal(0.0, bias_sd) + rng.normal(0.0, noise, total)
            for noise in (0.6, 0.7)
        )
        nights = [
            (
                None if whoop_only <= night < whoop_only + eight_only else whoop[night],
                None if night < whoop_only else eight[night],
            )
            for night in range(total)
        ]
        result = combine_device_nights(nights)
        inside += abs(result.hours - 7.0) < 1.96 * result.sd_h
    assert inside / 600 > covered


@pytest.mark.parametrize("nights", [[], [(None, None)] * 20])
def test_no_nights_give_no_duration(nights):
    result = combine_device_nights(nights)
    assert result.hours is None
    assert result.device_difference_mean_h is None
    assert (result.nights, result.paired_nights, result.devices) == (0, 0, ())


def test_baseline_pairs_partial_coverage(synthetic_snapshot, synthetic_sleep_durations):
    conn, context = synthetic_snapshot
    # Arbitrary 91-night window: both devices on 30 nights (WHOOP 6.6 h, Eight
    # 6.0 h), and WHOOP missing on the other 61, which are short Eight nights.
    synthetic_sleep_durations(conn, [(6.6, 6.0)] * 30 + [(None, 5.2)] * 61)
    new = load_baseline(context)["derived"]
    sigma = new["sleep_duration_uncertainty"]
    # The offset is 6.6 - 6.0 = +0.6; Eight-only nights move up by 0.3 h.
    assert new["measured_sleep_h_90d"] == round((30 * 6.3 + 61 * 5.5) / 91, 2)
    assert sigma["devices"] == ["whoop", "eight"]
    assert sigma["paired_nights"] == 30
    assert sigma["nights"] == 91
    assert sigma["device_difference_whoop_minus_eight_mean_h"] == 0.6
    assert sigma["device_bias_sd_h"] == pytest.approx(HALFWAY_BIAS, abs=1e-4)
    values = [6.3] * 30 + [5.5] * 61
    assert sigma["sampling_sd_h"] == pytest.approx(
        statistics.stdev(values) / math.sqrt(91), abs=1e-4
    )


@pytest.mark.parametrize(
    ("nights", "expected"),
    [
        (
            [(6.0, 7.0)] * 20 + [(None, None)] * 71,
            ["Whoop 6.0 h/night, Eight Sleep 7.0 h/night", "20 nights, 20 of them"],
        ),
        # Nine nights are too few for the window's own Eight average, and yet
        # they are nights that Eight measured.
        (
            [(6.0, 7.0)] * 9 + [(6.0, None)] * 82,
            ["Whoop 6.0 h/night, Eight Sleep under 10 nights", "91 nights, 9 of them"],
        ),
        (
            [(6.0, None)] * 91,
            ["Whoop 6.0 h/night, Eight Sleep not measured", "91 nights, 0 of them"],
        ),
        (
            [(None, 7.0)] * 91,
            ["Whoop not measured, Eight Sleep 7.0 h/night", "91 nights, 0 of them"],
        ),
        (
            [(None, None)] * 91,
            [
                "calibrated_self_report): not measured",
                "Whoop not measured, Eight Sleep not measured",
                "unknown",
            ],
        ),
    ],
)
def test_the_report_says_what_was_measured(
    synthetic_snapshot, synthetic_sleep_durations, nights, expected
):
    conn, context = synthetic_snapshot
    synthetic_sleep_durations(conn, nights)
    baseline = load_baseline(context)
    text = "\n".join(sleep_duration_lines(baseline))
    for phrase in expected:
        assert phrase in text
    assert "None" not in text
    sigma = baseline["derived"]["sleep_duration_uncertainty"]
    if sigma["nights"]:
        measured = baseline["derived"]["measured_sleep_h_90d"]
        assert f"Measured sleep duration: {measured} h over " in text
        assert (
            f"SD of {sigma['total_sd_h']} h: {sigma['construct_sd_h']} h for the "
            f"duration and {sigma['threshold_sd_h']} h for the 7 h and 9 h"
        ) in text
