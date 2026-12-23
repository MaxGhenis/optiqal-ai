"""Snapshot-anchored wearable inputs and explicit sleep-duration constructs."""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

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

# Judgment: averages cover full calendar months, so they change once a month, and a
# month counts for a reading once ten of its nights recorded it. Fewer are too few
# to describe a person's usual nights.
MIN_NIGHTS = 10
SLEEP_MONTHS = 3
TRAINING_MONTHS = 6
# Judgment: late readings settle first. A month counts once it has been over for this
# many days, because a device can fill in or correct its last nights later.
SETTLING_DAYS = 7
# The first day after the last month that counts, as SQLite modifiers of a date.
_SETTLED = f"'-{SETTLING_DAYS} days', 'start of month'"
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
# How much one person's sleep differs from night to night, as an SD.
# Knutson et al. (2007), Sleep 30(6):793-6, PubMed abstract (efetch, read
# 2026-12-22), 669 adults aged 38 to 50 who wore an actigraph for three days, twice:
# "a within-subject daily standard deviation (SD) of 1.26 hours" for sleep duration.
# https://pubmed.ncbi.nlm.nih.gov/17580601/
# It is the spread of what the actigraph read, its own error on each night included.
# Judgment: everyone takes this figure. Ten nights give only a rough one of their own.
NIGHTLY_SD_H = 1.26

SLEEP_READINGS = {
    "whoop_sleep_h": "(whoop_light_min + whoop_deep_min + whoop_rem_min) / 60.0",
    "whoop_recovery": "whoop_recovery",
    "whoop_spo2": "whoop_spo2",
    "eight_score": "eight_score",
    "eight_quality": "eight_quality_score",
    "eight_routine": "eight_routine_score",
    "eight_sleep_h": "eight_sleep_min / 60.0",
    "eight_waso": "eight_waso_min",
    "eight_latency": "eight_latency_min",
    "eight_social_jetlag": "ABS(eight_social_jetlag_min)",
    "eight_snore_pct": "eight_snore_pct",
}
TRAINING_READINGS = {
    "avg_strain": "whoop_strain",
    "avg_hrv": "whoop_hrv",
    "avg_rhr": "whoop_rhr",
    # The share of days: 1 for a day at or over the limit, 0 for one under it.
    "high_strain_share": "whoop_strain >= 14",
    "very_high_strain_share": "whoop_strain >= 16",
}
# Judgment: a share of days is rounded to 0.05 until three months count, because
# few days give only a rough share.
SHARES_OF_DAYS = ("high_strain_share", "very_high_strain_share")
MONTHS_FOR_A_FINE_SHARE = 3
# Averages are whole numbers but for these, which have this many decimals.
AVERAGE_DIGITS = {
    "whoop_sleep_h": 1,
    "eight_sleep_h": 1,
    "whoop_spo2": 1,
    "high_strain_share": 2,
    "very_high_strain_share": 2,
}


def last_full_month_end(conn: sqlite3.Connection, latest: str | None) -> str | None:
    """The last day of the last calendar month over for SETTLING_DAYS by ``latest``."""
    [end] = conn.execute(f"SELECT date(?, {_SETTLED}, '-1 day')", (latest,)).fetchone()
    return end


def month_averages(
    conn: sqlite3.Connection, latest: str | None, months: int, readings: dict[str, str]
) -> tuple[dict[str, float | None], dict[str, int]]:
    """Each reading's average over full calendar months, and how many of them count.

    The months are the last ``months`` that were over for SETTLING_DAYS by ``latest``.
    Each reading is counted on its own. A month where under MIN_NIGHTS nights recorded it
    is left out, and with no month left the average is None. The average is over the
    nights of the months that count, and is rounded here, so that the model reads
    what the files show. A share of days is rounded more while under three count.
    """
    columns = ", ".join(f"SUM({sql}), COUNT({sql})" for sql in readings.values())
    rows = conn.execute(
        f"SELECT {columns} FROM sleep_nights "
        f"WHERE date >= date(?, {_SETTLED}, ?) AND date < date(?, {_SETTLED}) "
        "GROUP BY strftime('%Y-%m', date)",
        (latest, f"-{months} months", latest),
    ).fetchall()
    averages: dict[str, float | None] = {}
    months_counted: dict[str, int] = {}
    for position, name in enumerate(readings):
        counted = [
            (row[2 * position], row[2 * position + 1])
            for row in rows
            if row[2 * position + 1] >= MIN_NIGHTS
        ]
        months_counted[name] = len(counted)
        if not counted:
            averages[name] = None
            continue
        average = sum(total for total, _ in counted) / sum(
            count for _, count in counted
        )
        if name in SHARES_OF_DAYS and len(counted) < MONTHS_FOR_A_FINE_SHARE:
            average = round(20 * average) / 20
        averages[name] = round(average, AVERAGE_DIGITS.get(name))
    return averages, months_counted


@dataclass(frozen=True)
class MeasuredDuration:
    """Measured (wearable-scale) habitual duration and its uncertainty.

    ``devices`` are those whose average is in ``hours``. ``device_sd_h`` is how far
    the devices leave ``hours`` open, and ``sampling_sd_h`` how far the choice of
    nights does.
    """

    hours: Optional[float]
    devices: Tuple[str, ...]
    device_sd_h: float
    sampling_sd_h: float

    @property
    def sd_h(self) -> float:
        return math.hypot(self.device_sd_h, self.sampling_sd_h)


def combine_devices(
    averages: dict[str, float | None], months_counted: dict[str, int]
) -> MeasuredDuration:
    """Combine WHOOP's and Eight Sleep's average hours into one habitual duration.

    Both arguments are those of :func:`month_averages`. Two devices count equally,
    however many nights each has: a device's error is the same on every night, so
    more nights do not shrink it.

    ``device_sd_h`` is DEVICE_BIAS_SD_H for one device, and that over sqrt(2) for
    the mean of two. Judgment: with two it is at least half the distance between
    their averages, which is more once they are over 0.85 h apart. The devices may
    read differently, or may have recorded different nights.

    ``sampling_sd_h`` is the standard error over nights, NIGHTLY_SD_H / sqrt(nights).
    Judgment: a month that counts is taken as MIN_NIGHTS nights, however many it has.
    Nights of one month resemble each other, so thirty of them say less about a
    person's usual sleep than thirty unrelated nights would. With two devices it is
    that of the one with fewer months. The mean of two averages varies no more than
    the one that varies more, whichever nights the two share. Rounding the averages
    to 0.1 h adds under 0.001 h^2 of variance, which is left out.
    """
    hours = {
        device: averages[f"{device}_sleep_h"]
        for device in ("whoop", "eight")
        if averages[f"{device}_sleep_h"] is not None
    }
    if not hours:
        return MeasuredDuration(None, (), 0.0, 0.0)
    apart = max(hours.values()) - min(hours.values())
    fewest = min(months_counted[f"{device}_sleep_h"] for device in hours)
    return MeasuredDuration(
        hours=statistics.fmean(hours.values()),
        devices=tuple(hours),
        device_sd_h=max(DEVICE_BIAS_SD_H / math.sqrt(len(hours)), apart / 2.0),
        sampling_sd_h=NIGHTLY_SD_H / math.sqrt(MIN_NIGHTS * fewest),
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
    It is exact but for floating-point rounding of the join, which can only show very
    close to it and for a tiny SD.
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
    raise it by at most 0.173 of ``measured_sd``, at 7.85 h, and by next to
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
