"""Measured exercise baseline and the sourced exercise dose-response legs.

The protocol pipeline used to model every exercise item as a QoL overlay with
``observed_hr=1.0`` and to describe the person's routine with hard-coded text.
This module reads the routine from the ``workouts`` table instead, keeps
ambiguous sessions as a stated range, falls back to a stated population prior
when the log is missing, and turns the sourced dose-response evidence into an
observed hazard ratio for each item. The engine's confounding prior then
shrinks that observed association; nothing here sets a causal share.

All personal values are computed at runtime from the health database. The
constants below are published figures (cited where they are defined) or
``# Judgment:`` choices that the module states and tests.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping

import numpy as np

ExerciseModel = Literal["measured", "legacy"]

WorkoutKind = Literal[
    "strength",
    "interval_capable",
    "easy_aerobic",
    "mobility",
    "untyped",
]
MsaStatus = Literal["yes", "no", "maybe"]
AerobicIntensity = Literal["moderate", "vigorous", "maybe"]

# Same window length and anchor as the sleep baseline (sleep_window: dates
# from anchor - 90 days through the anchor, inclusive).
WORKOUT_WINDOW_DAYS = 90
WINDOW_WEEKS = (WORKOUT_WINDOW_DAYS + 1) / 7.0

# Physical Activity Guidelines for Americans, 2nd ed. (ODPHP 2018), executive
# summary https://odphp.health.gov/sites/default/files/2019-10/PAG_ExecutiveSummary.pdf:
# adults should do 150-300 min/week of moderate or 75-150 min/week of vigorous
# aerobic activity "or an equivalent combination", so one vigorous minute counts
# as two moderate minutes; muscle-strengthening activities "on 2 or more days a
# week"; running is the summary's example of vigorous activity.
GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK = 150.0
GUIDELINE_VIGOROUS_MINUTE_WEIGHT = 2.0
GUIDELINE_MSA_SESSIONS_PER_WEEK = 2.0

# NCHS Data Brief 443 (NHIS 2020), https://www.cdc.gov/nchs/products/databriefs/db443.htm:
# 46.9% of US adults met the aerobic guideline and 31.0% met the
# muscle-strengthening guideline. Used only when the workout log is missing.
POPULATION_SHARE_MEETING_AEROBIC = 0.469
POPULATION_SHARE_MEETING_MSA = 0.310


@dataclass(frozen=True)
class WorkoutLabel:
    """How one workout label counts toward each exercise construct."""

    kind: WorkoutKind
    msa: MsaStatus
    aerobic: AerobicIntensity | None


# Explicit label table. A label missing from it is treated as untyped (never
# silently as strength or as nothing) and listed in ``unmapped_labels``.
# Judgment: only running counts as vigorous for guideline credit (the PAG's
# own example); the other machine and outdoor modes count as moderate, which
# can understate a person's aerobic volume but never overstates it.
WORKOUT_LABELS: dict[str, WorkoutLabel] = {
    "weightlifting": WorkoutLabel("strength", "yes", None),
    "weight-lifting": WorkoutLabel("strength", "yes", None),
    "powerlifting": WorkoutLabel("strength", "yes", None),
    "strength-training": WorkoutLabel("strength", "yes", None),
    "resistance-training": WorkoutLabel("strength", "yes", None),
    "running": WorkoutLabel("interval_capable", "no", "vigorous"),
    "rowing": WorkoutLabel("interval_capable", "no", "moderate"),
    "spin": WorkoutLabel("interval_capable", "no", "moderate"),
    "elliptical": WorkoutLabel("interval_capable", "no", "moderate"),
    "mountain-biking": WorkoutLabel("interval_capable", "no", "moderate"),
    "walking": WorkoutLabel("easy_aerobic", "no", "moderate"),
    "cycling": WorkoutLabel("easy_aerobic", "no", "moderate"),
    "commuting": WorkoutLabel("easy_aerobic", "no", "moderate"),
    "hiking-rucking": WorkoutLabel("easy_aerobic", "no", "moderate"),
    "pickleball": WorkoutLabel("easy_aerobic", "no", "moderate"),
    # Judgment: yoga can be muscle-strengthening for some styles, so its
    # minutes widen the strength range rather than count as strength.
    "yoga": WorkoutLabel("mobility", "maybe", None),
    # WHOOP's generic label: could be strength, sport or mobility work.
    "activity": WorkoutLabel("untyped", "maybe", "maybe"),
}
UNTYPED_LABEL = WorkoutLabel("untyped", "maybe", "maybe")


def normalize_label(label: Any) -> str:
    """Lower-case a workout label and join words with hyphens."""
    text = "" if label is None else str(label)
    return "-".join(text.strip().lower().replace("_", " ").split())


def label_for(label: Any) -> WorkoutLabel:
    return WORKOUT_LABELS.get(normalize_label(label), UNTYPED_LABEL)


@dataclass(frozen=True)
class ExerciseBaseline:
    """Weekly exercise rates over the workout window, or an unknown marker.

    Every ``*_range`` is ``(low, high)`` per week: ``low`` counts only sessions
    whose label settles the question, ``high`` adds every ambiguous session.
    """

    known: bool
    reason: str | None
    anchor_date: str | None
    window_days: int
    total_sessions: int
    sessions_per_week: Mapping[str, float]
    minutes_per_week: Mapping[str, float]
    msa_sessions_range: tuple[float, float]
    msa_minutes_range: tuple[float, float]
    easy_minutes_range: tuple[float, float]
    aerobic_equivalent_minutes_range: tuple[float, float]
    unmapped_labels: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        """JSON view; ``exercise_baseline_from_payload`` reads it back."""

        def pair(values: tuple[float, float]) -> list[float]:
            return [round(values[0], 3), round(values[1], 3)]

        return {
            "known": self.known,
            "reason": self.reason,
            "anchor_date": self.anchor_date,
            "window_days": self.window_days,
            "total_sessions": self.total_sessions,
            "sessions_per_week": {
                kind: round(value, 3) for kind, value in self.sessions_per_week.items()
            },
            "minutes_per_week": {
                kind: round(value, 3) for kind, value in self.minutes_per_week.items()
            },
            "msa_sessions_per_week_range": pair(self.msa_sessions_range),
            "msa_minutes_per_week_range": pair(self.msa_minutes_range),
            "easy_aerobic_minutes_per_week_range": pair(self.easy_minutes_range),
            "aerobic_moderate_equivalent_minutes_per_week_range": pair(
                self.aerobic_equivalent_minutes_range
            ),
            "unmapped_labels": list(self.unmapped_labels),
            "population_prior": None
            if self.known
            else {
                "share_meeting_aerobic_guideline": POPULATION_SHARE_MEETING_AEROBIC,
                "share_meeting_msa_guideline": POPULATION_SHARE_MEETING_MSA,
                "source": "NCHS Data Brief 443 (NHIS 2020)",
            },
        }


def exercise_baseline_from_payload(
    payload: Mapping[str, Any] | None,
) -> ExerciseBaseline:
    """Rebuild a baseline from its JSON view; a missing view is unknown."""
    if not payload:
        return unknown_exercise_baseline("the baseline carries no exercise data")
    if not payload.get("known"):
        return unknown_exercise_baseline(
            str(payload.get("reason") or "the exercise baseline is unknown"),
            payload.get("anchor_date"),
            int(payload.get("window_days") or WORKOUT_WINDOW_DAYS),
        )

    def pair(key: str) -> tuple[float, float]:
        low, high = payload[key]
        return float(low), float(high)

    return ExerciseBaseline(
        known=True,
        reason=None,
        anchor_date=payload.get("anchor_date"),
        window_days=int(payload["window_days"]),
        total_sessions=int(payload["total_sessions"]),
        sessions_per_week={
            kind: float(value) for kind, value in payload["sessions_per_week"].items()
        },
        minutes_per_week={
            kind: float(value) for kind, value in payload["minutes_per_week"].items()
        },
        msa_sessions_range=pair("msa_sessions_per_week_range"),
        msa_minutes_range=pair("msa_minutes_per_week_range"),
        easy_minutes_range=pair("easy_aerobic_minutes_per_week_range"),
        aerobic_equivalent_minutes_range=pair(
            "aerobic_moderate_equivalent_minutes_per_week_range"
        ),
        unmapped_labels=tuple(payload.get("unmapped_labels") or ()),
    )


_KINDS: tuple[WorkoutKind, ...] = (
    "strength",
    "interval_capable",
    "easy_aerobic",
    "mobility",
    "untyped",
)


def unknown_exercise_baseline(
    reason: str,
    anchor_date: str | None = None,
    window_days: int = WORKOUT_WINDOW_DAYS,
) -> ExerciseBaseline:
    zero = (0.0, 0.0)
    return ExerciseBaseline(
        known=False,
        reason=reason,
        anchor_date=anchor_date,
        window_days=window_days,
        total_sessions=0,
        sessions_per_week={kind: 0.0 for kind in _KINDS},
        minutes_per_week={kind: 0.0 for kind in _KINDS},
        msa_sessions_range=zero,
        msa_minutes_range=zero,
        easy_minutes_range=zero,
        aerobic_equivalent_minutes_range=zero,
        unmapped_labels=(),
    )


def summarize_workouts(
    rows: Iterable[tuple[Any, Any]],
    *,
    anchor_date: str | None,
    window_days: int = WORKOUT_WINDOW_DAYS,
) -> ExerciseBaseline:
    """Turn ``(activity, duration_min)`` rows into weekly rates.

    A window with no rows is unknown, not zero: a missing log says nothing
    about whether the person exercised.
    """
    weeks = (window_days + 1) / 7.0
    sessions = {kind: 0.0 for kind in _KINDS}
    minutes = {kind: 0.0 for kind in _KINDS}
    msa = [0.0, 0.0, 0.0, 0.0]  # sessions low, sessions high, minutes low, high
    easy = [0.0, 0.0]
    aerobic = [0.0, 0.0]
    unmapped: set[str] = set()
    total = 0
    for activity, duration in rows:
        total += 1
        normalized = normalize_label(activity)
        if normalized not in WORKOUT_LABELS:
            unmapped.add(normalized)
        label = label_for(activity)
        duration_min = 0.0
        if duration is not None:
            try:
                parsed = float(duration)
            except (TypeError, ValueError):
                parsed = 0.0
            if math.isfinite(parsed) and parsed > 0:
                duration_min = parsed
        sessions[label.kind] += 1.0
        minutes[label.kind] += duration_min
        if label.msa == "yes":
            msa[0] += 1.0
            msa[1] += 1.0
            msa[2] += duration_min
            msa[3] += duration_min
        elif label.msa == "maybe":
            msa[1] += 1.0
            msa[3] += duration_min
        if label.kind == "easy_aerobic":
            easy[0] += duration_min
            easy[1] += duration_min
        elif label.kind == "untyped":
            easy[1] += duration_min
        if label.aerobic == "vigorous":
            credit = GUIDELINE_VIGOROUS_MINUTE_WEIGHT * duration_min
            aerobic[0] += credit
            aerobic[1] += credit
        elif label.aerobic == "moderate":
            aerobic[0] += duration_min
            aerobic[1] += duration_min
        elif label.aerobic == "maybe":
            aerobic[1] += duration_min
    if total == 0:
        return unknown_exercise_baseline(
            f"no workouts logged in the {window_days}-day window",
            anchor_date,
            window_days,
        )
    return ExerciseBaseline(
        known=True,
        reason=None,
        anchor_date=anchor_date,
        window_days=window_days,
        total_sessions=total,
        sessions_per_week={kind: value / weeks for kind, value in sessions.items()},
        minutes_per_week={kind: value / weeks for kind, value in minutes.items()},
        msa_sessions_range=(msa[0] / weeks, msa[1] / weeks),
        msa_minutes_range=(msa[2] / weeks, msa[3] / weeks),
        easy_minutes_range=(easy[0] / weeks, easy[1] / weeks),
        aerobic_equivalent_minutes_range=(aerobic[0] / weeks, aerobic[1] / weeks),
        unmapped_labels=tuple(sorted(unmapped)),
    )


def load_exercise_baseline(
    conn: sqlite3.Connection,
    anchor_date: str | None,
    window_days: int = WORKOUT_WINDOW_DAYS,
) -> ExerciseBaseline:
    """Read the workout window ending at the sleep anchor; unknown if absent."""
    has_table = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'workouts'"
    ).fetchone()
    if not has_table:
        return unknown_exercise_baseline(
            "the health database has no workouts table", anchor_date, window_days
        )
    if anchor_date is None:
        return unknown_exercise_baseline(
            "no anchor date for the workout window", anchor_date, window_days
        )
    rows = conn.execute(
        "SELECT activity, duration_min FROM workouts "
        "WHERE date >= date(?, ?) AND date <= ? ORDER BY date, start_time",
        (anchor_date, f"-{window_days} day", anchor_date),
    ).fetchall()
    return summarize_workouts(
        [(row[0], row[1]) for row in rows],
        anchor_date=anchor_date,
        window_days=window_days,
    )


# ---------------------------------------------------------------------------
# Uncertainty over an ambiguous range
# ---------------------------------------------------------------------------
RANGE_QUADRATURE_POINTS = 9


def range_mean_and_sd(function, low: float, high: float) -> tuple[float, float]:
    """Mean and SD of ``function`` over a uniform range of the input."""
    if high <= low:
        value = float(function(low))
        return value, 0.0
    grid = np.linspace(low, high, RANGE_QUADRATURE_POINTS)
    values = np.array([float(function(x)) for x in grid])
    return float(values.mean()), float(values.std())


# ---------------------------------------------------------------------------
# Strength: muscle-strengthening dose-response (mortality leg)
# ---------------------------------------------------------------------------
# Momma 2022 Br J Sports Med (PMID 35228201; full text PMC9209691),
# non-linear dose-response of 6 cohorts: all-cause mortality "lowest RR (RR
# 0.83; 95% CI 0.79 to 0.86) was observed at 40 min/week" of
# muscle-strengthening activity vs none, and the RR stayed < 1.00 up to about
# 140 min/week. Cross-checks: any vs none RR 0.85 (0.79-0.93) in the same
# paper; Shailendra 2022 (PMID 35599175) any resistance training RR 0.85
# (0.77-0.93), lowest RR 0.74 near 60 min/week.
MSA_NADIR_MIN_PER_WEEK = 40.0
MSA_NADIR_RR = 0.83
# Judgment: the curve is the non-increasing envelope of the sourced points.
# Volume past the nadir earns nothing more, and the J-shaped rise is not
# charged as harm, because the authors call the higher-volume effect unclear.
STRENGTH_ITEM_TARGET_MIN_PER_WEEK = MSA_NADIR_MIN_PER_WEEK


def msa_log_rr(minutes_per_week: float) -> float:
    """Log RR of all-cause mortality vs no muscle-strengthening activity."""
    minutes = max(0.0, float(minutes_per_week))
    return (
        math.log(MSA_NADIR_RR)
        * min(minutes, MSA_NADIR_MIN_PER_WEEK)
        / (MSA_NADIR_MIN_PER_WEEK)
    )


def strength_log_hr_at(current_minutes: float) -> float:
    """Log observed HR of reaching the item dose from ``current_minutes``."""
    target = max(float(current_minutes), STRENGTH_ITEM_TARGET_MIN_PER_WEEK)
    return msa_log_rr(target) - msa_log_rr(current_minutes)


def strength_observed_hr(baseline: ExerciseBaseline) -> tuple[float, float]:
    """Observed HR and the extra log SD the ambiguous range adds."""
    if not baseline.known:
        # Population prior: people meeting the MSA guideline sit at or past
        # the nadir (no gain); the rest are placed at none.
        # Judgment: non-meeters placed at none (some do a little).
        p = POPULATION_SHARE_MEETING_MSA
        log_hr_none = strength_log_hr_at(0.0)
        mean = (1.0 - p) * log_hr_none
        sd = math.sqrt(p * (1.0 - p)) * abs(log_hr_none)
        return math.exp(mean), sd
    mean, sd = range_mean_and_sd(strength_log_hr_at, *baseline.msa_minutes_range)
    return math.exp(mean), sd


def strength_headroom_at(sessions_per_week: float) -> float:
    """Share of the twice-weekly MSA guideline the person does not yet meet."""
    return min(
        1.0, max(0.0, 1.0 - float(sessions_per_week) / GUIDELINE_MSA_SESSIONS_PER_WEEK)
    )


def strength_headroom(baseline: ExerciseBaseline) -> float:
    if not baseline.known:
        return 1.0 - POPULATION_SHARE_MEETING_MSA
    mean, _ = range_mean_and_sd(strength_headroom_at, *baseline.msa_sessions_range)
    return mean


# Judgment: at full headroom (no strength work) the strength QoL claim equals
# the HIIT 2x/week claim at full headroom (0.0045/yr): both are twice-weekly
# structured training on the same mild-motor-impairment function anchor.
STRENGTH_QOL_FULL_HEADROOM = 0.0045
# Legacy constant, kept only for exercise_model="legacy".
LEGACY_STRENGTH_QOL_ANNUAL = 0.0003


# ---------------------------------------------------------------------------
# Interval and tempo work: cardiorespiratory fitness route (mortality leg)
# ---------------------------------------------------------------------------
# Lang 2024 Br J Sports Med (PMID 38599681): every 1-MET higher CRF is
# associated with all-cause mortality HR 0.89 (95% CI 0.86-0.92) (the other
# pooled estimate is 0.83). Kodama 2009 JAMA (PMID 19454641) cross-check: RR
# 0.87 (0.84-0.90) per MET. The smaller (more conservative) Lang figure is used.
CRF_PER_MET_HR = 0.89
# Jette 1990 (PMID 2204507): 1 MET = 3.5 mL O2/kg/min.
ML_O2_PER_MET = 3.5
# Milanovic 2015 Sports Med (PMID 26243014), 28 controlled trials, healthy
# adults 18-45 (age 25.1 +- 5, baseline VO2max 40.8 +- 7.9 mL/kg/min): HIT vs
# endurance training +1.2 (+-0.9) mL/kg/min VO2max, with a further +0.8
# (+-1.3) for subjects with lower baseline fitness.
HIT_VS_ENDURANCE_VO2_GAIN = 1.2
HIT_LOWER_FITNESS_MODIFIER = 0.8
MILANOVIC_BASELINE_VO2_MEAN = 40.8
MILANOVIC_BASELINE_VO2_SD = 7.9
# Judgment: the full text is not open access, so the modifier's scaling could
# not be checked. It is read as the gap between subjects 1 SD below and 1 SD
# above the trials' mean baseline VO2max, applied linearly, and the person's
# position is clamped to +-1 SD so the meta-regression is never extrapolated.
FITNESS_Z_CLAMP = 1.0
# Judgment: the HIT-vs-endurance contrast is taken as the effect of a 2x/week
# program. Fewer sessions scale it down in proportion; a third session adds
# nothing (Lenk 2025, PMID 40976973: "no clear additional benefit" of 3x over
# 2x/week HIIT in recreational runners).
HIT_REFERENCE_SESSIONS_PER_WEEK = 2.0
# Judgment: one tempo run sits halfway between easy running and one interval
# session, as the catalog entry describes it ("intermediate").
TEMPO_SHARE_OF_ONE_HIIT_SESSION = 0.5

# Uth 2004 Eur J Appl Physiol (PMID 14624296): VO2max ~= 15.3 x HRmax/HRrest
# (well-trained men 21-51 y; SEE 4.7 mL/kg/min with age-predicted HRmax).
UTH_HR_RATIO_FACTOR = 15.3
# Tanaka 2001 J Am Coll Cardiol (PMID 11153730): HRmax = 208 - 0.7 x age.
TANAKA_HRMAX_INTERCEPT = 208.0
TANAKA_HRMAX_SLOPE = 0.7

CARDIO_SESSIONS: dict[str, float] = {
    "hiit_1x_week": 1.0,
    "hiit_2x_week": 2.0,
    "hiit_3x_week": 3.0,
}


def estimated_vo2max(resting_hr: float | None, age: float) -> float | None:
    """VO2max (mL/kg/min) from the heart-rate ratio, or None without a resting HR."""
    if resting_hr is None:
        return None
    try:
        rhr = float(resting_hr)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rhr) or rhr <= 0:
        return None
    hr_max = TANAKA_HRMAX_INTERCEPT - TANAKA_HRMAX_SLOPE * float(age)
    return UTH_HR_RATIO_FACTOR * hr_max / rhr


def fitness_z(vo2max: float | None) -> float:
    """Position in the Milanovic trials' baseline VO2max, clamped to +-1 SD."""
    if vo2max is None:
        return 0.0
    z = (float(vo2max) - MILANOVIC_BASELINE_VO2_MEAN) / MILANOVIC_BASELINE_VO2_SD
    return max(-FITNESS_Z_CLAMP, min(FITNESS_Z_CLAMP, z))


def hit_program_vo2_gain(vo2max: float | None) -> float:
    """Extra VO2max (mL/kg/min) of a 2x/week interval program over endurance work."""
    return HIT_VS_ENDURANCE_VO2_GAIN - HIT_LOWER_FITNESS_MODIFIER * fitness_z(
        vo2max
    ) / (2.0 * FITNESS_Z_CLAMP)


def cardio_item_vo2_gain(item_id: str, vo2max: float | None) -> float:
    program = hit_program_vo2_gain(vo2max)
    if item_id == "tempo_run_1x_week":
        return (
            program
            * TEMPO_SHARE_OF_ONE_HIIT_SESSION
            * min(1.0, HIT_REFERENCE_SESSIONS_PER_WEEK)
            / HIT_REFERENCE_SESSIONS_PER_WEEK
        )
    sessions = CARDIO_SESSIONS[item_id]
    return (
        program
        * min(sessions, HIT_REFERENCE_SESSIONS_PER_WEEK)
        / (HIT_REFERENCE_SESSIONS_PER_WEEK)
    )


def crf_observed_hr(vo2_gain_ml: float) -> float:
    """Observed HR of a VO2max gain, through the per-MET association."""
    return CRF_PER_MET_HR ** (max(0.0, float(vo2_gain_ml)) / ML_O2_PER_MET)


# ---------------------------------------------------------------------------
# Zone 2: aerobic volume route (mortality leg)
# ---------------------------------------------------------------------------
# Arem 2015 JAMA Intern Med (PMID 25844730), 661,137 adults, leisure-time
# activity vs none: < 1x the 7.5 MET-h/week minimum HR 0.80 (0.78-0.82);
# 1-2x 0.69 (0.67-0.70); 2-3x 0.63 (0.62-0.65); 3-5x 0.61 (0.59-0.62), the
# "upper threshold". Lee 2022 Circulation (PMID 35876019) agrees that gains
# above the guideline are small. Points are (multiple of the guideline, HR).
# Judgment: each category HR sits at its category midpoint, log-linear
# between points, flat past 3-5x (the >= 10x upturn is not charged as harm).
AREM_GUIDELINE_MULTIPLE_POINTS: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (0.5, 0.80),
    (1.5, 0.69),
    (2.5, 0.63),
    (4.0, 0.61),
)
# Judgment: two structured easy sessions bring a person below the aerobic
# guideline up to its minimum, and replace easy work at the same volume for
# anyone already there.
ZONE2_TARGET_GUIDELINE_MULTIPLE = 1.0
# Judgment: population non-meeters are placed at the midpoint of Arem's
# "< 1x" category when the workout log is missing.
POPULATION_NONMEETER_GUIDELINE_MULTIPLE = 0.5


def aerobic_log_rr(guideline_multiple: float) -> float:
    """Log HR of all-cause mortality vs no leisure-time aerobic activity."""
    x = max(0.0, float(guideline_multiple))
    points = AREM_GUIDELINE_MULTIPLE_POINTS
    if x >= points[-1][0]:
        return math.log(points[-1][1])
    for (x0, hr0), (x1, hr1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            weight = (x - x0) / (x1 - x0)
            return (1.0 - weight) * math.log(hr0) + weight * math.log(hr1)
    raise AssertionError("unreachable")  # pragma: no cover


def zone2_log_hr_at_multiple(guideline_multiple: float) -> float:
    target = max(float(guideline_multiple), ZONE2_TARGET_GUIDELINE_MULTIPLE)
    return aerobic_log_rr(target) - aerobic_log_rr(guideline_multiple)


def zone2_log_hr_at_minutes(moderate_equivalent_minutes: float) -> float:
    return zone2_log_hr_at_multiple(
        float(moderate_equivalent_minutes) / GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK
    )


def zone2_observed_hr(baseline: ExerciseBaseline) -> tuple[float, float]:
    if not baseline.known:
        p = POPULATION_SHARE_MEETING_AEROBIC
        log_hr_nonmeeter = zone2_log_hr_at_multiple(
            POPULATION_NONMEETER_GUIDELINE_MULTIPLE
        )
        mean = (1.0 - p) * log_hr_nonmeeter
        sd = math.sqrt(p * (1.0 - p)) * abs(log_hr_nonmeeter)
        return math.exp(mean), sd
    mean, sd = range_mean_and_sd(
        zone2_log_hr_at_minutes, *baseline.aerobic_equivalent_minutes_range
    )
    return math.exp(mean), sd


def zone2_headroom_at(easy_minutes_per_week: float) -> float:
    """Share of the guideline's 150 easy minutes the person does not yet do."""
    return min(
        1.0,
        max(
            0.0,
            1.0
            - float(easy_minutes_per_week) / GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK,
        ),
    )


def zone2_headroom(baseline: ExerciseBaseline) -> float:
    if not baseline.known:
        # Judgment: guideline meeters have no easy-volume headroom, the rest
        # full headroom.
        return 1.0 - POPULATION_SHARE_MEETING_AEROBIC
    mean, _ = range_mean_and_sd(zone2_headroom_at, *baseline.easy_minutes_range)
    return mean


def combine_log_sd(base: float, extra: float) -> float:
    """Widen an authored log SD by the spread an ambiguous input adds."""
    return math.sqrt(float(base) ** 2 + float(extra) ** 2)


# ---------------------------------------------------------------------------
# Generated personalization text
# ---------------------------------------------------------------------------
def _fmt_range(values: tuple[float, float], digits: int = 1, unit: str = "") -> str:
    low, high = values
    if abs(high - low) < 10 ** (-digits) / 2:
        return f"{low:.{digits}f}{unit}"
    return f"{low:.{digits}f}-{high:.{digits}f}{unit}"


def exercise_routine_summary(baseline: ExerciseBaseline) -> str:
    """One sentence on what the workout log shows, generated from the data."""
    if not baseline.known:
        return (
            f"Your exercise routine is unknown ({baseline.reason}), so I use a "
            f"population prior: {POPULATION_SHARE_MEETING_MSA:.0%} of US adults meet "
            f"the muscle-strengthening guideline and "
            f"{POPULATION_SHARE_MEETING_AEROBIC:.0%} the aerobic one (NHIS 2020)."
        )
    sessions = baseline.sessions_per_week
    minutes = baseline.minutes_per_week
    parts = [
        f"{sessions['interval_capable']:.1f} running/rowing-type sessions "
        f"({minutes['interval_capable']:.0f} min)",
        f"{sessions['easy_aerobic']:.1f} easy aerobic sessions "
        f"({minutes['easy_aerobic']:.0f} min)",
        f"{sessions['strength']:.1f} strength sessions ({minutes['strength']:.0f} min)",
    ]
    if sessions["untyped"] > 0 or sessions["mobility"] > 0:
        parts.append(
            f"{sessions['untyped'] + sessions['mobility']:.1f} untyped or mobility "
            "sessions that could be strength work"
        )
    return (
        f"Your workout log for the {baseline.window_days} days to "
        f"{baseline.anchor_date} averages, per week: " + "; ".join(parts) + "."
    )


def strength_personalization(baseline: ExerciseBaseline, observed_hr: float) -> str:
    summary = exercise_routine_summary(baseline)
    if not baseline.known:
        return (
            summary + " For the strength item that puts the gain from two weekly "
            f"sessions at an observed HR of {observed_hr:.3f} before confounding shrinkage."
        )
    low, high = baseline.msa_minutes_range
    ambiguity = (
        " The range counts untyped and mobility sessions as possible strength work;"
        " the log cannot say which they were."
        if high > low
        else ""
    )
    return (
        summary + f" That is {_fmt_range(baseline.msa_minutes_range, 0, ' min')} of "
        "muscle-strengthening work a week against the 2-day guideline and the "
        f"~{MSA_NADIR_MIN_PER_WEEK:.0f} min/week where the cohort dose-response bottoms "
        f"out, so two weekly sessions carry an observed HR of {observed_hr:.3f} before "
        "confounding shrinkage." + ambiguity
    )


def cardio_personalization(
    item_id: str,
    baseline: ExerciseBaseline,
    vo2max: float | None,
    vo2_gain: float,
    observed_hr: float,
) -> str:
    summary = exercise_routine_summary(baseline)
    if vo2max is None:
        fitness = (
            "No resting heart rate is available, so I assume the trials' average "
            "fitness."
        )
    else:
        z = fitness_z(vo2max)
        position = (
            "at least 1 SD above the trials' mean baseline, so the smallest fitted "
            "gain applies."
            if z >= FITNESS_Z_CLAMP
            else "at least 1 SD below the trials' mean baseline, so the largest "
            "fitted gain applies."
            if z <= -FITNESS_Z_CLAMP
            else "within 1 SD of the trials' mean baseline."
        )
        fitness = (
            f"Your resting heart rate implies VO2max ~{vo2max:.0f} mL/kg/min "
            f"(heart-rate ratio method), {position}"
        )
    return (
        f"{summary} {fitness} Replacing easier sessions with this work adds an "
        f"expected {vo2_gain:.2f} mL/kg/min VO2max (observed HR {observed_hr:.3f} "
        "before confounding shrinkage). The log has no time-in-zone data, so whether "
        "current runs already include intervals is unknown."
    )


def zone2_personalization(
    baseline: ExerciseBaseline, headroom: float, observed_hr: float
) -> str:
    summary = exercise_routine_summary(baseline)
    if not baseline.known:
        return (
            summary + f" Zone-2 headroom {headroom:.2f}; observed HR {observed_hr:.3f} "
            "for topping up to the aerobic guideline."
        )
    volume = baseline.aerobic_equivalent_minutes_range
    return (
        summary
        + f" Aerobic volume is {_fmt_range(volume, 0, ' moderate-equivalent min/week')}"
        f" against the 150-minute guideline, and easy aerobic work is "
        f"{_fmt_range(baseline.easy_minutes_range, 0, ' min/week')}, so zone-2 "
        f"headroom is {headroom:.2f} and the volume leg's observed HR is "
        f"{observed_hr:.3f} (zero gain at or above the guideline)."
    )
