"""WHOOP and Eight Sleep averages combined into one habitual duration. Synthetic."""

from __future__ import annotations

import math
import statistics

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiqal.protocol_ground_up import load_baseline, sleep_lines
from optiqal.sleep_baseline import DEVICE_BIAS_SD_H, NIGHTLY_SD_H, combine_devices

average = st.none() | st.floats(min_value=3.0, max_value=10.0)
# The mean of two independent errors has half of one error's variance.
TWO_DEVICES = DEVICE_BIAS_SD_H / math.sqrt(2)


def combine(whoop, eight):
    """Each device as (average hours, months that count)."""
    devices = {"whoop_sleep_h": whoop, "eight_sleep_h": eight}
    return combine_devices(
        {name: device[0] for name, device in devices.items()},
        {name: device[1] for name, device in devices.items()},
    )


@pytest.mark.parametrize(
    ("whoop", "eight", "hours", "device_sd", "nights"),
    [
        pytest.param((7.0, 3), (7.0, 3), 7.0, TWO_DEVICES, 30, id="agree"),
        # Under 0.85 h apart, the devices' own errors are the larger part.
        pytest.param((6.6, 3), (5.8, 3), 6.2, TWO_DEVICES, 30, id="close"),
        pytest.param((6.0, 3), (9.0, 3), 7.5, 1.5, 30, id="three-hours-apart"),
        # Two devices count equally, however many months each has.
        pytest.param((7.0, 3), (6.5, 1), 6.75, TWO_DEVICES, 10, id="one-month"),
        # Zero hours is a reading like any other.
        pytest.param((0.0, 2), (0.5, 3), 0.25, TWO_DEVICES, 20, id="zero"),
        # One device carries its whole error.
        pytest.param((7.0, 3), (None, 0), 7.0, DEVICE_BIAS_SD_H, 30, id="whoop"),
        pytest.param((None, 0), (5.0, 1), 5.0, DEVICE_BIAS_SD_H, 10, id="eight"),
    ],
)
def test_worked_examples(whoop, eight, hours, device_sd, nights):
    result = combine(whoop, eight)
    assert result.hours == pytest.approx(hours, abs=1e-12)
    assert result.devices == tuple(
        name for name, device in (("whoop", whoop), ("eight", eight)) if device[1]
    )
    assert result.device_sd_h == pytest.approx(device_sd, abs=1e-12)
    assert result.sampling_sd_h == pytest.approx(1.26 / math.sqrt(nights))


@given(
    whoop=average,
    eight=average,
    months=st.tuples(*[st.integers(min_value=1, max_value=3)] * 2),
)
def test_the_devices_are_interchangeable(whoop, eight, months):
    result = combine((whoop, months[0]), (eight, months[1]))
    swapped = combine((eight, months[1]), (whoop, months[0]))
    assert (result.hours, result.sd_h) == (swapped.hours, swapped.sd_h)
    averages = [hours for hours in (whoop, eight) if hours is not None]
    if not averages:
        assert (result.hours, result.devices, result.sd_h) == (None, (), 0.0)
        return
    assert result.hours == statistics.fmean(averages)
    assert result.sd_h == math.hypot(result.device_sd_h, result.sampling_sd_h)
    # The margin of error reaches both averages.
    for hours in averages:
        assert abs(hours - result.hours) <= result.sd_h


# WHOOP-only, Eight-only and shared nights.
WINDOWS = [(10, 10, 0), (80, 10, 0), (80, 0, 10), (5, 5, 5), (30, 20, 41), (0, 0, 91)]


def _device(nights):
    """A device's average as the files give it, and the most months that could count."""
    return round(nights.mean(), 1), min(3, len(nights) // 10)


def _draws(window, bias_sd, own_noise_sd=0.7, draws=1_500):
    """Combined durations of a person who sleeps 7 h, and the devices' mean error.

    A night differs from the next by NIGHTLY_SD_H, in part because of the device.
    """
    rng = np.random.default_rng(20261223)
    whoop_only, eight_only, _ = window
    total = sum(window)
    sleep_sd = math.sqrt(NIGHTLY_SD_H**2 - own_noise_sd**2)
    for _ in range(draws):
        truth = rng.normal(7.0, sleep_sd, total)
        errors = rng.normal(0.0, bias_sd, 2)
        whoop = truth + errors[0] + rng.normal(0.0, own_noise_sd, total)
        eight = truth + errors[1] + rng.normal(0.0, own_noise_sd, total)
        whoop = np.delete(whoop, slice(whoop_only, whoop_only + eight_only))
        eight = eight[whoop_only:]
        if not len(eight):
            yield combine(_device(whoop), (None, 0)), errors[0]
            continue
        yield combine(_device(whoop), _device(eight)), errors.mean()


@pytest.mark.parametrize("window", [*WINDOWS, (10, 0, 0), (91, 0, 0)])
def test_the_sampling_sd_is_not_too_narrow(window):
    """It is right for ten nights of one device, and otherwise at least the spread."""
    draws = list(_draws(window, DEVICE_BIAS_SD_H))
    actual = statistics.fmean(
        (result.hours - 7.0 - error) ** 2 for result, error in draws
    )
    stated = draws[0][0].sampling_sd_h ** 2
    assert stated > 0.88 * actual
    if window == (10, 0, 0):
        assert stated == pytest.approx(actual, rel=0.12)


@pytest.mark.parametrize("window", [*WINDOWS, (10, 0, 0), (91, 0, 0)])
@pytest.mark.parametrize(
    ("bias_sd", "least", "most"), [(0.4, 0.96, 1.0), (0.6, 0.93, 0.99), (0.8, 0.82, 1)]
)
def test_the_range_covers_the_truth(window, bias_sd, least, most):
    """How often a 95% range holds the truth, when the devices' errors are as large
    as the model takes them to be (0.6 h), as the six tested wearables' averages
    are spread (0.4 h), and twice that."""
    results = [result for result, _ in _draws(window, bias_sd)]
    inside = sum(abs(result.hours - 7.0) < 1.96 * result.sd_h for result in results)
    assert least <= inside / len(results) <= most


def test_baseline_averages_the_devices(synthetic_snapshot, synthetic_sleep_durations):
    conn, context = synthetic_snapshot
    # Both devices on the 30 nights of June (WHOOP 6.6 h, Eight 6.0 h). WHOOP is
    # missing in April and May, which are short Eight nights.
    synthetic_sleep_durations(conn, [(6.6, 6.0)] * 30 + [(None, 5.2)] * 61)
    baseline = load_baseline(context)
    assert baseline["sleep_3_months"]["whoop_sleep_h"] == 6.6
    # (30 * 6.0 + 61 * 5.2) / 91 = 5.46
    assert baseline["sleep_3_months"]["eight_sleep_h"] == 5.5
    derived = baseline["derived"]
    assert derived["measured_sleep_h"] == 6.05
    sigma = derived["sleep_duration_uncertainty"]
    assert sigma["devices"] == ["whoop", "eight"]
    assert sigma["device_sd_h"] == 0.55
    assert sigma["sampling_sd_h"] == round(NIGHTLY_SD_H / math.sqrt(10), 4)
    assert sigma["measured_sd_h"] == pytest.approx(
        math.hypot(sigma["device_sd_h"], sigma["sampling_sd_h"]), abs=1e-4
    )


@pytest.mark.parametrize(
    ("nights", "expected"),
    [
        (
            [(6.0, 7.0)] * 20 + [(None, None)] * 71,
            ["Whoop 6.0 h/night, Eight Sleep 7.0 h/night", "duration: 6.5 h."],
        ),
        (
            [(6.0, 7.0)] * 9 + [(6.0, None)] * 82,
            ["Whoop 6.0 h/night, Eight Sleep too few nights", "duration: 6.0 h."],
        ),
        (
            [(None, 7.0)] * 91,
            ["Whoop too few nights, Eight Sleep 7.0 h/night", "duration: 7.0 h."],
        ),
        (
            [(6.0, 7.0)] * 9 + [(None, None)] * 82,
            [
                "calibrated_self_report): unknown",
                "Whoop too few nights, Eight Sleep too few nights",
                "duration: too few nights. No device recorded 10 in any of the 3 "
                "full months read, so it is unknown",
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
    text = "\n".join(sleep_lines(baseline))
    for phrase in expected:
        assert phrase in text
    assert "- Three-month Whoop recovery: " in text
    assert "None" not in text
    sigma = baseline["derived"]["sleep_duration_uncertainty"]
    if sigma["devices"]:
        assert (
            f"SD of {sigma['total_sd_h']} h, which joins {sigma['construct_sd_h']} h "
            f"for the duration and {sigma['threshold_sd_h']} h for the 7 h and 9 h"
        ) in text
