"""Snapshot-anchored wearable inputs and explicit sleep-duration constructs."""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

from .sleep import _normal_cdf, _normal_pdf

DurationConstruct = Literal["calibrated_self_report", "measured"]

# Lauderdale et al. (2008), Epidemiology 19(6):838-45, PMID 18854708. Version
# of record, PubMed abstract (efetch, read 2026-11-29; errors-in-variables
# regression of reported on wrist-actigraph sleep, CARDIA Chicago, n=669):
# "Average measured sleep was 6 hours, whereas the average from subjective
# reports was 6.8 hours. Subjective reports increased on average by 34 minutes
# for each additional hour of measured sleep", so persons sleeping 5 h
# over-reported by 1.2 h and those sleeping 7 h by 0.4 h.
# https://pubmed.ncbi.nlm.nih.gov/18854708/
# Calibration slope beta = 34/60 and bias 0.8 h at the 6 h mean. The offset is
# report minus measured, offset(m) = bias + (beta - 1) (m - 6), clamped at zero:
# 1.23 h at 5 h and 0.37 h at 7 h, which round to the published 1.2 h and 0.4 h.
# The published Table 2 and its CIs are behind a subscription (journals.lww.com
# returned 403) and were not read. The free full text, PMC2785092, is the NIH
# author manuscript NIHMS159093 and reports an earlier analysis, not a rounding
# of the published one: 31 min per hour, r 0.45, over-reports of 1.3 h and
# 0.3 h; its Table 2 full sample (n=647) gives bias 0.80 h (95% CI 0.71-0.88)
# and beta 0.51 (95% CI 0.35-0.67).
# https://pmc.ncbi.nlm.nih.gov/articles/PMC2785092/
# Judgment: both wearables take the offset measured for wrist actigraphy. It is a
# population figure, not a calibration of either device.
# Judgment: the published analysis's standard errors are unknown, so take
# them from the manuscript's CI widths, placed around the published estimates.
LAUDERDALE_CENTER_MEASURED_H = 6.0
LAUDERDALE_BIAS_AT_CENTER_H = 0.80
LAUDERDALE_CALIBRATION_BETA = 34.0 / 60.0
LAUDERDALE_MANUSCRIPT_BIAS_95CI_H = (0.71, 0.88)
LAUDERDALE_MANUSCRIPT_BETA_95CI = (0.35, 0.67)
# The measured duration at which the offset reaches zero: 7.85 h.
LAUDERDALE_ZERO_OFFSET_H = LAUDERDALE_CENTER_MEASURED_H + (
    LAUDERDALE_BIAS_AT_CENTER_H / (1.0 - LAUDERDALE_CALIBRATION_BETA)
)
_Z_95 = 1.959963984540054
LAUDERDALE_BIAS_SE_H = (
    LAUDERDALE_MANUSCRIPT_BIAS_95CI_H[1] - LAUDERDALE_MANUSCRIPT_BIAS_95CI_H[0]
) / (2.0 * _Z_95)
LAUDERDALE_CALIBRATION_BETA_SE = (
    LAUDERDALE_MANUSCRIPT_BETA_95CI[1] - LAUDERDALE_MANUSCRIPT_BETA_95CI[0]
) / (2.0 * _Z_95)

# Judgment: require ten observed nights for each Eight metric in a window;
# fewer observations are too sparse to personalize that component reliably.
MIN_EIGHT_NIGHTS = 10
# How far one wearable's average can sit from other wearables', as an SD.
# Miller et al. (2022), Sensors 22(16):6317, Table 4, gives the mean error in total
# sleep time of six wearables against polysomnography, 53 adults for one
# laboratory night: 39.5 (Apple Watch), 43.8 (Garmin), -0.8 (Polar), 1.5 (Oura),
# -12.2 (WHOOP 3.0) and -5.5 min (Somfit). Their SD is 0.40 h. An error they all
# share, such as between polysomnography and the actigraphy that Lauderdale used,
# is not in it.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC9412437/
# Judgment: 0.6 h. Six devices leave both the mean and the SD uncertain (95% range
# of the SD 0.25 to 0.99 h), which makes it 0.56 h for a seventh device. Eight
# Sleep, a mattress sensor, was not tested, and a device can read one person
# further off than it reads the average person.
DEVICE_BIAS_SD_H = 0.6

# Judgment: fewer than ten values say little about their own spread, so it is
# taken as at least 1 h, both for the hours of a few nights and for the gap
# between two devices on a few shared nights. For the gap, the same table has the
# SD of one night's error across the 53 adults: 36 min for WHOOP 3.0 and 38 to
# 45 min for the others. Two such errors, if independent, give 0.88 to 0.97 h.
MIN_NIGHTS_FOR_SPREAD = MIN_EIGHT_NIGHTS
SPARSE_NIGHT_SD_H = 1.0

EIGHT_SLEEP_COLUMNS = {
    "eight_score": "eight_score",
    "eight_quality": "eight_quality_score",
    "eight_routine": "eight_routine_score",
    "eight_sleep_h": "eight_sleep_min / 60.0",
    "eight_waso": "eight_waso_min",
    "eight_latency": "eight_latency_min",
    "eight_social_jetlag": "ABS(eight_social_jetlag_min)",
    "eight_snore_pct": "eight_snore_pct",
}
WHOOP_ASLEEP_HOURS_SQL = "(whoop_light_min + whoop_deep_min + whoop_rem_min) / 60.0"
EIGHT_ASLEEP_HOURS_SQL = EIGHT_SLEEP_COLUMNS["eight_sleep_h"]


def sleep_window(conn: sqlite3.Connection, anchor_date: str | None, days: int) -> dict:
    """Read a window without turning missing observations into zeroes.

    Count each Eight metric independently: a device night with missing WASO
    must not make that component pass the coverage threshold.
    """
    aggregates = [
        "COUNT(*) AS nights",
        f"AVG({WHOOP_ASLEEP_HOURS_SQL}) AS whoop_sleep_h",
        "AVG(whoop_sleep_perf) AS whoop_sleep_perf",
        "AVG(whoop_recovery) AS whoop_recovery",
        "AVG(whoop_spo2) AS whoop_spo2",
    ]
    for name, expression in EIGHT_SLEEP_COLUMNS.items():
        aggregates.extend(
            [
                f"COUNT({expression}) AS {name}_nights",
                f"CASE WHEN COUNT({expression}) >= {MIN_EIGHT_NIGHTS} "
                f"THEN AVG({expression}) END AS {name}",
            ]
        )
    row = conn.execute(
        "SELECT "
        + ", ".join(aggregates)
        + " FROM sleep_nights WHERE date >= date(?, ?) AND date <= ?",
        (anchor_date, f"-{days} day", anchor_date),
    ).fetchone()
    return dict(row)


def sleep_duration_nights(
    conn: sqlite3.Connection, anchor_date: str | None, days: int
) -> list[tuple[Optional[float], Optional[float]]]:
    """Per-night (WHOOP, Eight) asleep hours in the same window as sleep_window.

    A device that did not report a night gives None for that night.
    """
    rows = conn.execute(
        f"SELECT {WHOOP_ASLEEP_HOURS_SQL}, {EIGHT_ASLEEP_HOURS_SQL} "
        "FROM sleep_nights WHERE date >= date(?, ?) AND date <= ? ORDER BY date",
        (anchor_date, f"-{days} day", anchor_date),
    ).fetchall()
    return [
        (
            None if row[0] is None else float(row[0]),
            None if row[1] is None else float(row[1]),
        )
        for row in rows
    ]


@dataclass(frozen=True)
class MeasuredDuration:
    """Measured (wearable-scale) habitual duration and its uncertainty.

    ``device_difference_mean_h`` is the mean of WHOOP minus Eight over the nights
    both recorded, None when there is no such night.

    ``device_bias_sd_h`` is how far the devices' own errors can move ``hours``, and
    ``sampling_sd_h`` how far the choice of nights can: the standard error from the
    spread between them. The second ignores night-to-night autocorrelation, which
    would widen it.
    """

    hours: Optional[float]
    nights: int
    paired_nights: int
    devices: Tuple[str, ...]
    device_difference_mean_h: Optional[float]
    device_bias_sd_h: float
    sampling_sd_h: float

    @property
    def sd_h(self) -> float:
        return math.hypot(self.device_bias_sd_h, self.sampling_sd_h)


def _standard_error(values: Sequence[float]) -> float:
    """Standard error of the mean, with a floor under the spread of a few values."""
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    if len(values) < MIN_NIGHTS_FOR_SPREAD:
        spread = max(spread, SPARSE_NIGHT_SD_H)
    return spread / math.sqrt(len(values))


def _device_offset(
    whoop: Sequence[float], eight: Sequence[float], gaps: Sequence[float]
) -> tuple[float, float]:
    """Mean and variance of the devices' offset, WHOOP minus Eight.

    Two biases with SD DEVICE_BIAS_SD_H differ by Normal(0, 2 SD^2) before any
    night is seen. ``gaps``, the nightly differences on shared nights, update
    that: one night counts for under half of its gap, and many settle it.

    With no shared night, the difference between the two devices' own means may
    be their offset or a real change between the nights they recorded.
    Judgment: it then counts for no more than one shared night, with an SD of at
    least 1 h.
    """
    prior = 2.0 * DEVICE_BIAS_SD_H**2
    if gaps:
        seen, error = statistics.fmean(gaps), _standard_error(gaps)
    elif whoop and eight:
        seen = statistics.fmean(whoop) - statistics.fmean(eight)
        error = math.hypot(
            SPARSE_NIGHT_SD_H, _standard_error(whoop), _standard_error(eight)
        )
    else:
        return 0.0, prior
    weight = prior / (prior + error**2)
    return weight * seen, weight * error**2


def combine_device_nights(
    nights: Sequence[tuple[Optional[float], Optional[float]]],
) -> MeasuredDuration:
    """Combine per-night (WHOOP, Eight) hours into one habitual duration.

    Every night counts once, on the scale halfway between the two devices:
    WHOOP - offset/2, Eight + offset/2, and the mean of the two when both
    recorded. If the offset is the same every night and ten shared nights show
    it, the nights a device missed do not shift the estimate.

    The devices' errors reach ``hours`` in two ways. The halfway scale has the
    mean of two biases, with SD DEVICE_BIAS_SD_H / sqrt(2). And an error in the
    offset moves ``hours`` by (n_E - n_W) / (2 n) times as much, where n_W and n_E
    are each device's nights and n is all nights. With one device the two combine
    to DEVICE_BIAS_SD_H.

    Judgment: the first is at least half the offset, which is more once the
    devices prove to be over 0.85 h apart. An offset that large says that
    DEVICE_BIAS_SD_H is too small for these two.

    It treats the devices as equally noisy from night to night. Only a window
    with no measured duration gives no hours.
    """
    whoop = [w for w, _ in nights if w is not None]
    eight = [e for _, e in nights if e is not None]
    gaps = [w - e for w, e in nights if w is not None and e is not None]
    if not whoop and not eight:
        return MeasuredDuration(None, 0, 0, (), None, 0.0, 0.0)
    offset, offset_variance = _device_offset(whoop, eight, gaps)
    halfway = [
        [
            hours + way * offset / 2.0
            for hours, way in ((w, -1.0), (e, 1.0))
            if hours is not None
        ]
        for w, e in nights
    ]
    values = [statistics.fmean(night) for night in halfway if night]
    moved_by = (len(eight) - len(whoop)) / (2.0 * len(values))
    return MeasuredDuration(
        hours=statistics.fmean(values),
        nights=len(values),
        paired_nights=len(gaps),
        devices=tuple(
            name for name, seen in (("whoop", whoop), ("eight", eight)) if seen
        ),
        device_difference_mean_h=statistics.fmean(gaps) if gaps else None,
        device_bias_sd_h=math.hypot(
            max(DEVICE_BIAS_SD_H / math.sqrt(2.0), abs(offset) / 2.0),
            moved_by * math.sqrt(offset_variance),
        ),
        sampling_sd_h=_standard_error(values),
    )


def _offset_linear_predictor(measured: float) -> float:
    return LAUDERDALE_BIAS_AT_CENTER_H + (LAUDERDALE_CALIBRATION_BETA - 1.0) * (
        measured - LAUDERDALE_CENTER_MEASURED_H
    )


def self_report_offset_hours(measured: float) -> float:
    """Self-report minus measured duration at measured habitual hours.

    Lauderdale's published slope, never negative. It falls 1 - 34/60 = 0.43 h
    per measured hour and reaches zero at 6 + 0.80 / (26/60) = 7.85 h.
    """
    return max(0.0, _offset_linear_predictor(float(measured)))


def self_report_offset_sd_hours(measured: float) -> float:
    """Standard error of the population offset at ``measured`` hours.

    Delta method on Lauderdale's intercept (at the centred 6 h mean, so taken
    as uncorrelated with the slope) and slope standard errors, which come from
    the author manuscript's 95% CIs. Above 7.85 h, where the offset is held at
    zero, the standard error is held at its 7.85 h value.
    """
    distance = (
        min(float(measured), LAUDERDALE_ZERO_OFFSET_H) - LAUDERDALE_CENTER_MEASURED_H
    )
    return math.hypot(LAUDERDALE_BIAS_SE_H, distance * LAUDERDALE_CALIBRATION_BETA_SE)


def _self_report_spread_ratio(measured: float, measured_sd: float) -> float:
    """SD of the self-report-scale hours over the SD of the measured hours.

    The mapping is f(M) = M + c max(0, z - M) with c = 1 - 34/60 and z the
    7.85 h where the offset reaches zero, for M ~ Normal(measured, measured_sd^2).
    With u = (z - measured) / measured_sd and Stein's lemma for the covariance,

        Var f(M) / Var M = 1 - 2 c Phi(u)
            + c^2 (Phi(u) + u^2 Phi(u) Phi(-u) + u phi(u) (1 - 2 Phi(u)) - phi(u)^2).

    It is 34/60 well below 7.85 h, 1 well above, and smooth between.
    """
    c = 1.0 - LAUDERDALE_CALIBRATION_BETA
    # Beyond 40 SDs the smaller tail and the density are zero in double precision.
    u = max(-40.0, min(40.0, (LAUDERDALE_ZERO_OFFSET_H - measured) / measured_sd))
    below, above, density = _normal_cdf(u), _normal_cdf(-u), _normal_pdf(u)
    offset_variance = (
        below
        + u * u * below * above
        + u * density * (1.0 - 2.0 * below)
        - density * density
    )
    return math.sqrt(1.0 - 2.0 * c * below + c * c * offset_variance)


def duration_for_construct(
    measured: float | None,
    construct: DurationConstruct,
) -> float | None:
    if construct not in ("measured", "calibrated_self_report"):
        raise ValueError(f"Unknown duration construct: {construct}")
    if measured is None:
        return None
    return measured + (
        self_report_offset_hours(measured)
        if construct == "calibrated_self_report"
        else 0.0
    )


def duration_sd_for_construct(
    measured: float | None,
    measured_sd: float,
    construct: DurationConstruct,
) -> float | None:
    """SD of habitual duration on the construct's scale.

    Calibrated: the SD of the self-report mapping over the measured hours'
    spread, with the offset's own standard error added in quadrature. The mean
    stays the mapping at the measured hours; averaging the mapping too would
    raise it by at most 0.17 of ``measured_sd``, at 7.85 h, and by next to
    nothing a few SDs below or above.
    """
    if construct not in ("measured", "calibrated_self_report"):
        raise ValueError(f"Unknown duration construct: {construct}")
    if measured is None:
        return None
    if construct == "measured":
        return float(measured_sd)
    spread = float(measured_sd)
    if spread > 0.0:
        spread *= _self_report_spread_ratio(float(measured), spread)
    return math.hypot(spread, self_report_offset_sd_hours(measured))


def rounded_window(window: dict) -> dict:
    return {
        key: (
            value
            if value is None or key == "nights" or key.endswith("_nights")
            else round(float(value), 2 if key.endswith("_h") else 1)
        )
        for key, value in window.items()
    }
