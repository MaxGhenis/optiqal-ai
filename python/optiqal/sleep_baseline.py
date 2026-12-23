"""Snapshot-anchored wearable inputs and explicit sleep-duration constructs."""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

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
# Judgment: a device with fewer than ten nights is left out of the duration when
# the other has ten or more (symmetric, so relabelling the devices changes
# nothing), and ten paired nights are needed before their offset is estimated.
MIN_DEVICE_NIGHTS = MIN_EIGHT_NIGHTS
MIN_PAIRED_NIGHTS = MIN_EIGHT_NIGHTS
# Judgment: with fewer than ten nights in all, the spread between those nights says
# little about the true night-to-night spread, so it is taken as at least 1 h.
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

    ``device_disagreement_sd_h``: if the two devices' biases against the
    actigraphy scale are exchangeable, b_W, b_E ~ iid Normal(0, tau^2), their
    observed offset Delta = b_W - b_E has E[Delta^2] = 2 tau^2, and the midpoint
    scale carries bias variance tau^2 / 2, estimated by Delta^2 / 4, so
    SD = |Delta| / 2.
    Judgment: the exchangeability; neither device is validated against the
    other here. With one device the disagreement is not estimable and is 0, so
    the total understates the uncertainty.

    ``sampling_sd_h``: the standard error of ``hours`` as an estimate of habitual
    duration, from the spread between nights. It ignores night-to-night
    autocorrelation, which would widen it.
    """

    hours: Optional[float]
    status: str
    nights: int
    paired_nights: int
    devices: Tuple[str, ...]
    device_difference_mean_h: Optional[float]
    device_disagreement_sd_h: float
    sampling_sd_h: float

    @property
    def sd_h(self) -> float:
        return math.hypot(self.device_disagreement_sd_h, self.sampling_sd_h)


def _standard_error(values: Sequence[float], min_sd: float = 0.0) -> float:
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return max(spread, min_sd) / math.sqrt(len(values))


def combine_device_nights(
    nights: Sequence[tuple[Optional[float], Optional[float]]],
) -> MeasuredDuration:
    """Combine per-night (WHOOP, Eight) hours into one habitual duration.

    With two devices, their offset Delta = mean(WHOOP - Eight) over nights both
    reported (at least MIN_PAIRED_NIGHTS) moves single-device nights onto the
    midpoint scale (WHOOP - Delta/2, Eight + Delta/2), and paired nights use the
    mean of the two. The estimate is the mean over all nights, so a device's
    missing nights do not shift it. With too few paired nights it is the mean of
    the two devices' own means.

    A device with fewer than MIN_DEVICE_NIGHTS nights is left out if the other
    has enough. If neither does, every night still counts, with a standard error
    wide enough for so few nights. ``status`` names the case. Only a window with
    no nights gives no duration.
    """
    whoop = [w for w, _ in nights if w is not None]
    eight = [e for _, e in nights if e is not None]
    difference = [w - e for w, e in nights if w is not None and e is not None]
    delta = statistics.fmean(difference) if difference else None
    devices = tuple(
        name
        for name, values in (("whoop", whoop), ("eight", eight))
        if len(values) >= MIN_DEVICE_NIGHTS
    )
    count = sum(1 for w, e in nights if w is not None or e is not None)
    hours, disagreement, sampling = None, 0.0, 0.0
    if not count:
        status = "no_nights"
    elif not devices:
        status = "few_nights"
        devices = tuple(
            name for name, values in (("whoop", whoop), ("eight", eight)) if values
        )
        values = [
            statistics.fmean(value for value in night if value is not None)
            for night in nights
            if night != (None, None)
        ]
        hours = statistics.fmean(values)
        sampling = _standard_error(values, min_sd=SPARSE_NIGHT_SD_H)
        disagreement = abs(delta) / 2.0 if difference else 0.0
    elif len(devices) == 1:
        status = "single_device"
        values = whoop if devices == ("whoop",) else eight
        count = len(values)
        hours, sampling = statistics.fmean(values), _standard_error(values)
    elif len(difference) < MIN_PAIRED_NIGHTS:
        status = "insufficient_paired_nights"
        means = statistics.fmean(whoop), statistics.fmean(eight)
        hours, disagreement = sum(means) / 2.0, abs(means[0] - means[1]) / 2.0
        sampling = math.hypot(_standard_error(whoop), _standard_error(eight)) / 2.0
    else:
        status = "paired"
        values = []
        for w, e in nights:
            if w is not None and e is not None:
                values.append((w + e) / 2.0)
            elif w is not None:
                values.append(w - delta / 2.0)
            elif e is not None:
                values.append(e + delta / 2.0)
        hours, sampling = statistics.fmean(values), _standard_error(values)
        disagreement = abs(delta) / 2.0
    return MeasuredDuration(
        hours=hours,
        status=status,
        nights=count,
        paired_nights=len(difference),
        devices=devices,
        device_difference_mean_h=delta,
        device_disagreement_sd_h=disagreement,
        sampling_sd_h=sampling,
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


def self_report_scale_slope(measured: float) -> float:
    """d(self-report-scale hours) / d(measured hours) at ``measured``."""
    if _offset_linear_predictor(float(measured)) <= 0.0:
        return 1.0
    return LAUDERDALE_CALIBRATION_BETA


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

    Calibrated: measured-scale error passes through the local slope of the
    self-report mapping, and the offset's own standard error adds in quadrature.
    """
    if construct not in ("measured", "calibrated_self_report"):
        raise ValueError(f"Unknown duration construct: {construct}")
    if measured is None:
        return None
    if construct == "measured":
        return float(measured_sd)
    return math.hypot(
        self_report_scale_slope(measured) * float(measured_sd),
        self_report_offset_sd_hours(measured),
    )


def rounded_window(window: dict) -> dict:
    return {
        key: (
            value
            if value is None or key == "nights" or key.endswith("_nights")
            else round(float(value), 2 if key.endswith("_h") else 1)
        )
        for key, value in window.items()
    }
