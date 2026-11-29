"""Snapshot-anchored wearable inputs and explicit sleep-duration constructs."""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass, replace
from typing import Literal, Optional, Sequence, Tuple

DurationConstruct = Literal["calibrated_self_report", "measured"]
# How two wearables combine into one measured duration. "paired" puts every
# night on one scale using the device offset seen on nights both reported;
# "unpaired" (pre-2026-11-29) averages each device's own window mean.
DevicePairingMode = Literal["paired", "unpaired"]
DEVICE_PAIRING_MODES: Tuple[str, ...] = ("paired", "unpaired")
# How measured duration maps to the self-report scale of the 7 h threshold.
OffsetMode = Literal["duration_dependent", "flat"]
OFFSET_MODES: Tuple[str, ...] = ("duration_dependent", "flat")

# Lauderdale et al. (2008), PMID 18854708, abstract fetched 2026-09-23:
# CARDIA mean actigraphy sleep was 6.0 h versus 6.8 h self-reported.
# https://pubmed.ncbi.nlm.nih.gov/18854708/
# Judgment: transport the mean 0.8 h difference to both wearables so their
# duration is comparable with the self-report construct of the 7 h threshold.
# This population offset is not an individual calibration of either device.
# Used only by offset_mode="flat".
MEASURED_TO_SELF_REPORT_OFFSET_H = 0.8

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
# Judgment: the published analysis's standard errors are unknown, so take
# them from the manuscript's CI widths, placed around the published estimates.
LAUDERDALE_CENTER_MEASURED_H = 6.0
LAUDERDALE_BIAS_AT_CENTER_H = 0.80
LAUDERDALE_CALIBRATION_BETA = 34.0 / 60.0
LAUDERDALE_MANUSCRIPT_BIAS_95CI_H = (0.71, 0.88)
LAUDERDALE_MANUSCRIPT_BETA_95CI = (0.35, 0.67)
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
# Judgment: the same ten-night floor applies to each device's duration in the
# paired construct (symmetric, so relabelling the devices changes nothing), and
# to the nights both devices report before their offset is estimated.
MIN_DEVICE_NIGHTS = MIN_EIGHT_NIGHTS
MIN_PAIRED_NIGHTS = MIN_EIGHT_NIGHTS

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


def measured_duration_hours(window: dict) -> float | None:
    """Unpaired construct: mean of each device's own window mean."""
    values = [
        float(window[key])
        for key in ("whoop_sleep_h", "eight_sleep_h")
        if window.get(key) is not None
    ]
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class MeasuredDuration:
    """Measured (wearable-scale) habitual duration and its uncertainty.

    ``device_disagreement_sd_h``: if the two devices' biases against the
    actigraphy scale are exchangeable, b_W, b_E ~ iid Normal(0, tau^2), their
    observed offset Delta = b_W - b_E estimates 2 tau^2, and the midpoint
    scale carries bias variance tau^2 / 2 = Delta^2 / 4, so SD = |Delta| / 2.
    Judgment: the exchangeability; neither device is validated against the
    other here. With one device the disagreement is not estimable and is 0.

    ``sampling_sd_h``: SD of the per-night values over sqrt(nights), the
    standard error of the window mean as an estimate of habitual duration. It
    ignores night-to-night autocorrelation, which would widen it.
    """

    hours: Optional[float]
    pairing_mode: str
    status: str
    nights: int
    paired_nights: int
    devices: Tuple[str, ...]
    device_difference_mean_h: Optional[float]
    device_difference_median_h: Optional[float]
    device_difference_sd_h: Optional[float]
    device_disagreement_sd_h: float
    sampling_sd_h: float

    @property
    def sd_h(self) -> float:
        return math.hypot(self.device_disagreement_sd_h, self.sampling_sd_h)


def _sd(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def _unpaired_measured_duration(
    nights: Sequence[tuple[Optional[float], Optional[float]]],
    window: dict,
    status: str,
    paired_nights: int,
    difference: Optional[Sequence[float]],
) -> MeasuredDuration:
    """The pre-2026-11-29 combination, with its uncertainty made explicit."""
    hours = measured_duration_hours(window)
    whoop = [w for w, _ in nights if w is not None]
    eight = [e for _, e in nights if e is not None]
    devices = tuple(
        name
        for name, key in (("whoop", "whoop_sleep_h"), ("eight", "eight_sleep_h"))
        if window.get(key) is not None
    )
    sampling_var = 0.0
    used = {"whoop": whoop, "eight": eight}
    for name in devices:
        values = used[name]
        if values:
            sampling_var += _sd(values) ** 2 / len(values)
    if devices:
        sampling_var /= len(devices) ** 2
    disagreement = 0.0
    if len(devices) == 2:
        disagreement = (
            abs(float(window["whoop_sleep_h"]) - float(window["eight_sleep_h"])) / 2.0
        )
    return MeasuredDuration(
        hours=hours,
        pairing_mode="unpaired",
        status=status,
        nights=sum(1 for w, e in nights if w is not None or e is not None),
        paired_nights=paired_nights,
        devices=devices,
        device_difference_mean_h=(statistics.fmean(difference) if difference else None),
        device_difference_median_h=(
            statistics.median(difference) if difference else None
        ),
        device_difference_sd_h=_sd(difference) if difference else None,
        device_disagreement_sd_h=disagreement,
        sampling_sd_h=math.sqrt(sampling_var),
    )


def combine_device_nights(
    nights: Sequence[tuple[Optional[float], Optional[float]]],
    *,
    pairing_mode: DevicePairingMode = "paired",
    window: Optional[dict] = None,
) -> MeasuredDuration:
    """Combine per-night (WHOOP, Eight) hours into one habitual duration.

    Paired: a device counts only with at least MIN_DEVICE_NIGHTS nights. The
    device offset Delta = mean(WHOOP - Eight) over nights both reported (at
    least MIN_PAIRED_NIGHTS) moves single-device nights onto the midpoint
    scale (WHOOP - Delta/2, Eight + Delta/2); paired nights use the mean of the
    two. The estimate is the mean over all nights, so a device's missing
    nights no longer shift the result. With too few paired nights it falls
    back to the unpaired construct and says so in ``status``.

    Unpaired needs ``window`` (from :func:`sleep_window`) and reproduces the
    pre-2026-11-29 ``measured_duration_hours`` exactly.
    """
    if pairing_mode not in DEVICE_PAIRING_MODES:
        raise ValueError(f"Unknown device pairing mode: {pairing_mode}")
    nights = list(nights)
    both = [(w, e) for w, e in nights if w is not None and e is not None]
    difference = [w - e for w, e in both]
    if pairing_mode == "unpaired":
        if window is None:
            raise ValueError("unpaired pairing needs the sleep_window aggregates")
        return _unpaired_measured_duration(
            nights, window, "unpaired", len(both), difference
        )

    whoop_count = sum(1 for w, _ in nights if w is not None)
    eight_count = sum(1 for _, e in nights if e is not None)
    use_whoop = whoop_count >= MIN_DEVICE_NIGHTS
    use_eight = eight_count >= MIN_DEVICE_NIGHTS
    devices = tuple(
        name for name, used in (("whoop", use_whoop), ("eight", use_eight)) if used
    )
    diff_stats = dict(
        device_difference_mean_h=statistics.fmean(difference) if difference else None,
        device_difference_median_h=(
            statistics.median(difference) if difference else None
        ),
        device_difference_sd_h=_sd(difference) if difference else None,
    )
    if not devices:
        return MeasuredDuration(
            hours=None,
            pairing_mode="paired",
            status="no_device_with_enough_nights",
            nights=sum(1 for w, e in nights if w is not None or e is not None),
            paired_nights=len(both),
            devices=(),
            device_disagreement_sd_h=0.0,
            sampling_sd_h=0.0,
            **diff_stats,
        )
    if len(devices) == 1:
        index = 0 if use_whoop else 1
        values = [night[index] for night in nights if night[index] is not None]
        return MeasuredDuration(
            hours=statistics.fmean(values),
            pairing_mode="paired",
            status="single_device",
            nights=len(values),
            paired_nights=len(both),
            devices=devices,
            device_disagreement_sd_h=0.0,
            sampling_sd_h=_sd(values) / math.sqrt(len(values)),
            **diff_stats,
        )
    if len(both) < MIN_PAIRED_NIGHTS:
        whoop = [w for w, _ in nights if w is not None]
        eight = [e for _, e in nights if e is not None]
        fallback_window = {
            "whoop_sleep_h": statistics.fmean(whoop),
            "eight_sleep_h": statistics.fmean(eight),
        }
        result = _unpaired_measured_duration(
            nights,
            fallback_window,
            "insufficient_paired_nights",
            len(both),
            difference,
        )
        return replace(result, pairing_mode="paired")

    delta = statistics.fmean(difference)
    values: list[float] = []
    for w, e in nights:
        if w is not None and e is not None:
            values.append((w + e) / 2.0)
        elif w is not None:
            values.append(w - delta / 2.0)
        elif e is not None:
            values.append(e + delta / 2.0)
    return MeasuredDuration(
        hours=statistics.fmean(values),
        pairing_mode="paired",
        status="paired",
        nights=len(values),
        paired_nights=len(both),
        devices=devices,
        device_disagreement_sd_h=abs(delta) / 2.0,
        sampling_sd_h=_sd(values) / math.sqrt(len(values)),
        **diff_stats,
    )


def _validate_offset_mode(offset_mode: str) -> None:
    if offset_mode not in OFFSET_MODES:
        raise ValueError(f"Unknown offset mode: {offset_mode}")


def _offset_linear_predictor(measured: float) -> float:
    return LAUDERDALE_BIAS_AT_CENTER_H + (LAUDERDALE_CALIBRATION_BETA - 1.0) * (
        measured - LAUDERDALE_CENTER_MEASURED_H
    )


def self_report_offset_hours(
    measured: float, offset_mode: OffsetMode = "duration_dependent"
) -> float:
    """Self-report minus measured duration at measured habitual hours.

    Duration-dependent: Lauderdale's published slope, never negative. It falls
    1 - 34/60 = 0.43 h per measured hour and reaches zero at
    6 + 0.80 / (26/60) = 7.85 h.
    """
    _validate_offset_mode(offset_mode)
    if offset_mode == "flat":
        return MEASURED_TO_SELF_REPORT_OFFSET_H
    return max(0.0, _offset_linear_predictor(float(measured)))


def self_report_offset_sd_hours(
    measured: float, offset_mode: OffsetMode = "duration_dependent"
) -> float:
    """Standard error of the population offset at ``measured`` hours.

    Delta method on Lauderdale's intercept (at the centred 6 h mean, so taken
    as uncorrelated with the slope) and slope standard errors, which come from
    the author manuscript's 95% CIs. Flat: the intercept SE. It is the SE of
    the unclamped linear predictor, so above 7.85 h, where the offset is held
    at zero, it still grows with distance from 6 h; it is small there for any
    habitual duration a wearable reports.
    """
    _validate_offset_mode(offset_mode)
    if offset_mode == "flat":
        return LAUDERDALE_BIAS_SE_H
    distance = float(measured) - LAUDERDALE_CENTER_MEASURED_H
    return math.hypot(LAUDERDALE_BIAS_SE_H, distance * LAUDERDALE_CALIBRATION_BETA_SE)


def self_report_scale_slope(
    measured: float, offset_mode: OffsetMode = "duration_dependent"
) -> float:
    """d(self-report-scale hours) / d(measured hours) at ``measured``."""
    _validate_offset_mode(offset_mode)
    if offset_mode == "flat" or _offset_linear_predictor(float(measured)) <= 0.0:
        return 1.0
    return LAUDERDALE_CALIBRATION_BETA


def duration_for_construct(
    measured: float | None,
    construct: DurationConstruct,
    offset_mode: OffsetMode = "duration_dependent",
) -> float | None:
    if construct not in ("measured", "calibrated_self_report"):
        raise ValueError(f"Unknown duration construct: {construct}")
    _validate_offset_mode(offset_mode)
    if measured is None:
        return None
    return measured + (
        self_report_offset_hours(measured, offset_mode)
        if construct == "calibrated_self_report"
        else 0.0
    )


def duration_sd_for_construct(
    measured: float | None,
    measured_sd: float,
    construct: DurationConstruct,
    offset_mode: OffsetMode = "duration_dependent",
) -> float | None:
    """SD of habitual duration on the construct's scale.

    Calibrated: measured-scale error passes through the local slope of the
    self-report mapping, and the offset's own standard error adds in quadrature.
    """
    if construct not in ("measured", "calibrated_self_report"):
        raise ValueError(f"Unknown duration construct: {construct}")
    _validate_offset_mode(offset_mode)
    if measured is None:
        return None
    if construct == "measured":
        return float(measured_sd)
    return math.hypot(
        self_report_scale_slope(measured, offset_mode) * float(measured_sd),
        self_report_offset_sd_hours(measured, offset_mode),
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
