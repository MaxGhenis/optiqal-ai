"""Exercise baseline and the sourced exercise dose-response legs.

The protocol pipeline used to model every exercise item as a QoL overlay with
``observed_hr=1.0`` and to describe the person's routine with hard-coded text.
This module takes the routine from two places instead:

* Strength and interval work come only from the declared routine
  (:class:`optiqal.self_report.SelfReportedRoutine`, source "self_report").
  The workout log cannot show them: a wearable files a combined lift-and-run
  session under one sport label and tags other lifting as a generic
  "activity", so no label count is evidence for or against either habit. An
  undeclared habit is unknown and takes a stated prior with a flag.
* Aerobic volume (for zone 2) comes from the ``workouts`` table, read by an
  explicit label table, with ambiguous sessions kept as a stated range.

The module turns the sourced dose-response evidence into an observed hazard
ratio for each item. The engine's confounding prior then shrinks that
observed association; nothing here sets a causal share.

All personal values are computed at runtime from the health database and the
declared routine. The constants below are published figures (cited where they
are defined) or ``# Judgment:`` choices that the module states and tests.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping

import numpy as np

from .self_report import DeclaredDose, SelfReportedRoutine

ExerciseModel = Literal["measured", "legacy"]

WorkoutKind = Literal[
    "labelled_lifting",
    "interval_capable",
    "easy_aerobic",
    "mobility",
    "untyped",
]
AerobicIntensity = Literal["moderate", "vigorous", "maybe"]
DoseStatus = Literal["declared", "unknown"]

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
# muscle-strengthening guideline. Used only when the input is unknown.
POPULATION_SHARE_MEETING_AEROBIC = 0.469
POPULATION_SHARE_MEETING_MSA = 0.310


@dataclass(frozen=True)
class WorkoutLabel:
    """How one workout label counts toward aerobic volume."""

    kind: WorkoutKind
    aerobic: AerobicIntensity | None


# Explicit label table, used for aerobic volume only. It never sets the
# strength or interval dose (see the module docstring). A label missing from
# it is treated as untyped (possibly aerobic) and listed in
# ``unmapped_labels``.
# Judgment: only running counts as vigorous for guideline credit (the PAG's
# own example); the other machine, outdoor and sport modes count as moderate,
# which can understate a person's aerobic volume but never overstates it.
# Caveat: a combined lift-and-run session is often labelled "running", so
# running minutes can include lifting minutes and the 2x vigorous credit
# then overstates aerobic volume. When the declared routine puts lifting
# inside workouts, the low end of the aerobic range removes the declared
# lifting minutes from each running session (``lift_minutes_per_running_session``).
WORKOUT_LABELS: dict[str, WorkoutLabel] = {
    "weightlifting": WorkoutLabel("labelled_lifting", None),
    "weight-lifting": WorkoutLabel("labelled_lifting", None),
    "powerlifting": WorkoutLabel("labelled_lifting", None),
    "strength-training": WorkoutLabel("labelled_lifting", None),
    "resistance-training": WorkoutLabel("labelled_lifting", None),
    "running": WorkoutLabel("interval_capable", "vigorous"),
    "rowing": WorkoutLabel("interval_capable", "moderate"),
    "spin": WorkoutLabel("interval_capable", "moderate"),
    "elliptical": WorkoutLabel("interval_capable", "moderate"),
    "swimming": WorkoutLabel("interval_capable", "moderate"),
    "mountain-biking": WorkoutLabel("interval_capable", "moderate"),
    "hiit": WorkoutLabel("interval_capable", "moderate"),
    "functional-fitness": WorkoutLabel("interval_capable", "moderate"),
    "tennis": WorkoutLabel("interval_capable", "moderate"),
    "basketball": WorkoutLabel("interval_capable", "moderate"),
    "soccer": WorkoutLabel("interval_capable", "moderate"),
    "walking": WorkoutLabel("easy_aerobic", "moderate"),
    "cycling": WorkoutLabel("easy_aerobic", "moderate"),
    "commuting": WorkoutLabel("easy_aerobic", "moderate"),
    "hiking-rucking": WorkoutLabel("easy_aerobic", "moderate"),
    "pickleball": WorkoutLabel("easy_aerobic", "moderate"),
    "yoga": WorkoutLabel("mobility", None),
    "stretching": WorkoutLabel("mobility", None),
    # WHOOP's generic label: could be lifting, sport or mobility work.
    "activity": WorkoutLabel("untyped", "maybe"),
}
UNTYPED_LABEL = WorkoutLabel("untyped", "maybe")
RUNNING_LABEL = "running"


def normalize_label(label: Any) -> str:
    """Lower-case a workout label and join words with hyphens."""
    text = "" if label is None else str(label)
    return "-".join(text.strip().lower().replace("_", " ").split())


def label_for(label: Any) -> WorkoutLabel:
    return WORKOUT_LABELS.get(normalize_label(label), UNTYPED_LABEL)


@dataclass(frozen=True)
class ExerciseBaseline:
    """Weekly workout rates over the window, or an unknown marker.

    Every ``*_range`` is ``(low, high)`` per week: ``low`` counts only sessions
    whose label settles the question (and removes any declared lifting from
    running sessions), ``high`` adds every ambiguous session.
    """

    known: bool
    reason: str | None
    anchor_date: str | None
    window_days: int
    total_sessions: int
    sessions_per_week: Mapping[str, float]
    minutes_per_week: Mapping[str, float]
    easy_minutes_range: tuple[float, float]
    aerobic_equivalent_minutes_range: tuple[float, float]
    unmapped_labels: tuple[str, ...]
    lift_minutes_per_running_session: float = 0.0

    @property
    def weeks(self) -> float:
        return (self.window_days + 1) / 7.0

    @property
    def workout_sessions_per_week(self) -> float | None:
        """All logged sessions per week, whatever their labels."""
        if not self.known:
            return None
        return self.total_sessions / self.weeks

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
            "easy_aerobic_minutes_per_week_range": pair(self.easy_minutes_range),
            "aerobic_moderate_equivalent_minutes_per_week_range": pair(
                self.aerobic_equivalent_minutes_range
            ),
            "lift_minutes_per_running_session": round(
                self.lift_minutes_per_running_session, 3
            ),
            "unmapped_labels": list(self.unmapped_labels),
            "population_prior": None
            if self.known
            else {
                "share_meeting_aerobic_guideline": POPULATION_SHARE_MEETING_AEROBIC,
                "source": "NCHS Data Brief 443 (NHIS 2020)",
            },
        }


def exercise_baseline_from_payload(
    payload: Mapping[str, Any] | None,
) -> ExerciseBaseline:
    """Rebuild a baseline from its JSON view; a missing view is unknown."""
    if not payload:
        return unknown_exercise_baseline("the baseline carries no workout data")
    if not payload.get("known"):
        return unknown_exercise_baseline(
            str(payload.get("reason") or "the workout baseline is unknown"),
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
        easy_minutes_range=pair("easy_aerobic_minutes_per_week_range"),
        aerobic_equivalent_minutes_range=pair(
            "aerobic_moderate_equivalent_minutes_per_week_range"
        ),
        unmapped_labels=tuple(payload.get("unmapped_labels") or ()),
        lift_minutes_per_running_session=float(
            payload.get("lift_minutes_per_running_session") or 0.0
        ),
    )


_KINDS: tuple[WorkoutKind, ...] = (
    "labelled_lifting",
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
        easy_minutes_range=zero,
        aerobic_equivalent_minutes_range=zero,
        unmapped_labels=(),
    )


def _duration_minutes(duration: Any) -> float:
    if duration is None:
        return 0.0
    try:
        parsed = float(duration)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) and parsed > 0 else 0.0


def summarize_workouts(
    rows: Iterable[tuple[Any, Any]],
    *,
    anchor_date: str | None,
    window_days: int = WORKOUT_WINDOW_DAYS,
    lift_minutes_per_running_session: float = 0.0,
) -> ExerciseBaseline:
    """Turn ``(activity, duration_min)`` rows into weekly rates.

    A window with no rows is unknown, not zero: a missing log says nothing
    about whether the person exercised. ``lift_minutes_per_running_session``
    (from the declared routine) lowers only the low end of the aerobic range.
    """
    weeks = (window_days + 1) / 7.0
    lift = max(0.0, float(lift_minutes_per_running_session))
    sessions = {kind: 0.0 for kind in _KINDS}
    minutes = {kind: 0.0 for kind in _KINDS}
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
        duration_min = _duration_minutes(duration)
        sessions[label.kind] += 1.0
        minutes[label.kind] += duration_min
        if label.kind == "easy_aerobic":
            easy[0] += duration_min
            easy[1] += duration_min
        elif label.kind == "untyped":
            easy[1] += duration_min
        if label.aerobic == "vigorous":
            low_minutes = (
                max(0.0, duration_min - lift)
                if normalized == RUNNING_LABEL
                else duration_min
            )
            aerobic[0] += GUIDELINE_VIGOROUS_MINUTE_WEIGHT * low_minutes
            aerobic[1] += GUIDELINE_VIGOROUS_MINUTE_WEIGHT * duration_min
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
        easy_minutes_range=(easy[0] / weeks, easy[1] / weeks),
        aerobic_equivalent_minutes_range=(aerobic[0] / weeks, aerobic[1] / weeks),
        unmapped_labels=tuple(sorted(unmapped)),
        lift_minutes_per_running_session=lift,
    )


def _workout_rows(
    conn: sqlite3.Connection, anchor_date: str, window_days: int
) -> list[tuple[Any, Any]]:
    rows = conn.execute(
        "SELECT activity, duration_min FROM workouts "
        "WHERE date >= date(?, ?) AND date <= ? ORDER BY date, start_time",
        (anchor_date, f"-{window_days} day", anchor_date),
    ).fetchall()
    return [(row[0], row[1]) for row in rows]


def load_exercise_baseline(
    conn: sqlite3.Connection,
    anchor_date: str | None,
    routine: SelfReportedRoutine | None = None,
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
    rows = _workout_rows(conn, anchor_date, window_days)
    baseline = summarize_workouts(
        rows, anchor_date=anchor_date, window_days=window_days
    )
    lift = lift_minutes_per_running_session(routine, baseline)
    if lift <= 0.0:
        return baseline
    return summarize_workouts(
        rows,
        anchor_date=anchor_date,
        window_days=window_days,
        lift_minutes_per_running_session=lift,
    )


# ---------------------------------------------------------------------------
# Declared doses (strength and intervals come only from the declared routine)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResolvedDose:
    """A declared habit in sessions (and minutes) per week, or unknown."""

    habit: str
    status: DoseStatus
    reason: str | None
    sessions_per_week: float | None
    minutes_per_session: float | None
    minutes_per_session_is_default: bool
    declared: DeclaredDose | None
    workout_sessions_per_week: float | None

    @property
    def known(self) -> bool:
        return self.status == "declared"

    @property
    def minutes_per_week(self) -> float | None:
        if self.sessions_per_week is None or self.minutes_per_session is None:
            return None
        return self.sessions_per_week * self.minutes_per_session

    def payload(self) -> dict[str, Any]:
        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 3)

        return {
            "status": self.status,
            "source": "self_report" if self.declared is not None else None,
            "reason": self.reason,
            "declared": None if self.declared is None else self.declared.payload(),
            "sessions_per_week": rounded(self.sessions_per_week),
            "minutes_per_session": rounded(self.minutes_per_session),
            "minutes_per_session_is_default": self.minutes_per_session_is_default,
            "minutes_per_week": rounded(self.minutes_per_week),
            "logged_workout_sessions_per_week": rounded(self.workout_sessions_per_week),
        }


def resolve_declared_dose(
    habit: str,
    declared: DeclaredDose | None,
    baseline: ExerciseBaseline,
    default_minutes_per_session: float | None = None,
) -> ResolvedDose:
    """Turn a declared habit into sessions per week.

    A share of workouts uses the count of every logged session, whatever its
    label, so a mislabelled session still counts. Nothing declared, or a
    positive share with no workout log to count, is unknown; a share of zero
    is zero sessions with or without a log.
    """
    rate = baseline.workout_sessions_per_week
    if declared is None:
        return ResolvedDose(
            habit=habit,
            status="unknown",
            reason=f"no {habit} routine is declared",
            sessions_per_week=None,
            minutes_per_session=None,
            minutes_per_session_is_default=False,
            declared=None,
            workout_sessions_per_week=rate,
        )
    if declared.sessions_per_week is not None:
        sessions = declared.sessions_per_week
    elif float(declared.share_of_workouts) == 0.0:
        # None of the workouts is none, however many there were.
        sessions = 0.0
    elif rate is None:
        return ResolvedDose(
            habit=habit,
            status="unknown",
            reason=(
                f"{habit} is declared as a share of workouts, but there is no "
                f"workout log to count sessions ({baseline.reason})"
            ),
            sessions_per_week=None,
            minutes_per_session=None,
            minutes_per_session_is_default=False,
            declared=declared,
            workout_sessions_per_week=None,
        )
    else:
        sessions = float(declared.share_of_workouts) * rate
    if declared.minutes_per_session is not None:
        minutes, is_default = declared.minutes_per_session, False
    else:
        minutes, is_default = (
            default_minutes_per_session,
            (default_minutes_per_session is not None),
        )
    return ResolvedDose(
        habit=habit,
        status="declared",
        reason=None,
        sessions_per_week=sessions,
        minutes_per_session=minutes,
        minutes_per_session_is_default=is_default,
        declared=declared,
        workout_sessions_per_week=rate,
    )


# ---------------------------------------------------------------------------
# Uncertainty over an ambiguous range
# ---------------------------------------------------------------------------
RANGE_QUADRATURE_POINTS = 2000


def range_mean_and_sd(function, low: float, high: float) -> tuple[float, float]:
    """Mean and SD of ``function`` over a uniform range of the input.

    A midpoint rule: every point stands for an equal slice of the range, so
    neither endpoint counts for more than its share.
    """
    if high <= low:
        value = float(function(low))
        return value, 0.0
    step = (high - low) / RANGE_QUADRATURE_POINTS
    grid = low + step * (np.arange(RANGE_QUADRATURE_POINTS) + 0.5)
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
STRENGTH_ITEM_SESSIONS_PER_WEEK = GUIDELINE_MSA_SESSIONS_PER_WEEK
# Judgment: when the routine declares strength sessions but not their length,
# each session is the item's own session (its 40 min/week dose over its two
# weekly sessions = 20 min).
STRENGTH_DEFAULT_MINUTES_PER_SESSION = (
    STRENGTH_ITEM_TARGET_MIN_PER_WEEK / STRENGTH_ITEM_SESSIONS_PER_WEEK
)


def resolve_strength_dose(
    routine: SelfReportedRoutine | None, baseline: ExerciseBaseline
) -> ResolvedDose:
    return resolve_declared_dose(
        "strength",
        None if routine is None else routine.strength,
        baseline,
        STRENGTH_DEFAULT_MINUTES_PER_SESSION,
    )


def lift_minutes_per_running_session(
    routine: SelfReportedRoutine | None, baseline: ExerciseBaseline
) -> float:
    """Declared lifting minutes that may sit inside each running session.

    Judgment: the declared share of workouts with lifting (a declared weekly
    count is turned into a share of logged sessions, capped at 1) times the
    declared or default minutes per session. Used only for the low end of
    the aerobic range.
    """
    dose = resolve_strength_dose(routine, baseline)
    rate = baseline.workout_sessions_per_week
    if not dose.known or not rate or dose.minutes_per_session is None:
        return 0.0
    share = min(1.0, float(dose.sessions_per_week) / rate)
    return share * float(dose.minutes_per_session)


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


def strength_observed_hr(dose: ResolvedDose) -> tuple[float, float]:
    """Observed HR and the extra log SD an unknown routine adds."""
    if not dose.known or dose.minutes_per_week is None:
        # Population prior: people meeting the MSA guideline sit at or past
        # the nadir (no gain); the rest are placed at none.
        # Judgment: non-meeters placed at none (some do a little).
        p = POPULATION_SHARE_MEETING_MSA
        log_hr_none = strength_log_hr_at(0.0)
        mean = (1.0 - p) * log_hr_none
        sd = math.sqrt(p * (1.0 - p)) * abs(log_hr_none)
        return math.exp(mean), sd
    return math.exp(strength_log_hr_at(dose.minutes_per_week)), 0.0


def strength_headroom_at(sessions_per_week: float) -> float:
    """Share of the twice-weekly MSA guideline the person does not yet meet."""
    return min(
        1.0, max(0.0, 1.0 - float(sessions_per_week) / GUIDELINE_MSA_SESSIONS_PER_WEEK)
    )


def strength_headroom(dose: ResolvedDose) -> float:
    if not dose.known:
        return 1.0 - POPULATION_SHARE_MEETING_MSA
    return strength_headroom_at(float(dose.sessions_per_week))


# Judgment: the strength QoL claim at full headroom (no strength work) is the
# generic catalog entry's authored 0.0003/yr, the only figure the repo had for
# this item. One value serves both paths: the catalog entry describes someone
# with no strength work (full headroom), and the protocol scales it by the
# declared headroom.
STRENGTH_QOL_FULL_HEADROOM = 0.0003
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
# endurance training +1.2 mL/kg/min VO2max, 95% confidence limits +-0.9.
# The abstract also reports person-level modifiers of that contrast: older
# subjects +1.8 (+-1.7) and lower baseline fitness +0.8 (+-1.3).
HIT_VS_ENDURANCE_VO2_GAIN = 1.2
HIT_VS_ENDURANCE_VO2_CL95 = 0.9
HIT_OLDER_SUBJECTS_MODIFIER = 1.8
HIT_LOWER_FITNESS_MODIFIER = 0.8
Z_95 = 1.959963984540054
# Judgment: neither modifier is applied to the mean (the full text is not open
# access, so the subgroup splits are unknown, and applying only the fitness
# one would bias the gain low for anyone older than the trials). Each is
# carried as spread instead: a person sits on an unknown side of each split,
# a +-m/2 two-point mixture with SD m/2, added in quadrature to the main
# effect's SD (CL95 / 1.96).
HIT_GAIN_SD = math.sqrt(
    (HIT_VS_ENDURANCE_VO2_CL95 / Z_95) ** 2
    + (HIT_OLDER_SUBJECTS_MODIFIER / 2.0) ** 2
    + (HIT_LOWER_FITNESS_MODIFIER / 2.0) ** 2
)
# Judgment: the HIT-vs-endurance contrast is taken as the effect of a 2x/week
# program. Fewer sessions scale it down in proportion; a third session adds
# nothing (Lenk 2025, PMID 40976973: "no clear additional benefit" of 3x over
# 2x/week HIIT in recreational runners).
HIT_REFERENCE_SESSIONS_PER_WEEK = 2.0
# Judgment: one tempo run sits halfway between easy running and one interval
# session, as the catalog entry describes it ("intermediate"), so it counts as
# half an interval session.
TEMPO_SHARE_OF_ONE_HIIT_SESSION = 0.5

# Each item's dose in interval sessions per week. An item sets a target: the
# routine then holds at least that dose. A person already at or above it
# gains nothing from the item.
INTERVAL_ITEM_SESSIONS: dict[str, float] = {
    "hiit_1x_week": 1.0,
    "hiit_2x_week": 2.0,
    "hiit_3x_week": 3.0,
    "tempo_run_1x_week": TEMPO_SHARE_OF_ONE_HIIT_SESSION,
}


def resolve_interval_dose(
    routine: SelfReportedRoutine | None, baseline: ExerciseBaseline
) -> ResolvedDose:
    return resolve_declared_dose(
        "interval", None if routine is None else routine.intervals, baseline
    )


def interval_program_vo2_gain(sessions_per_week: float) -> float:
    """VO2max gain (mL/kg/min) over endurance work of a weekly interval dose."""
    sessions = min(max(0.0, float(sessions_per_week)), HIT_REFERENCE_SESSIONS_PER_WEEK)
    return HIT_VS_ENDURANCE_VO2_GAIN * sessions / HIT_REFERENCE_SESSIONS_PER_WEEK


def interval_current_sessions(dose: ResolvedDose) -> float:
    """Current interval sessions per week.

    Judgment: no sourced population share of adults doing interval training
    was found, so an undeclared interval routine is priced as none (the
    item's upper bound) and flagged as needing input.
    """
    if not dose.known:
        return 0.0
    return float(dose.sessions_per_week)


def interval_item_vo2_gain(item_id: str, current_sessions: float) -> float:
    """Extra VO2max of the item over what the person already does."""
    current = max(0.0, float(current_sessions))
    target = max(current, INTERVAL_ITEM_SESSIONS[item_id])
    return interval_program_vo2_gain(target) - interval_program_vo2_gain(current)


def interval_item_unmet_share(item_id: str, current_sessions: float) -> float:
    """Share of the item's weekly interval dose the person does not yet do."""
    dose = INTERVAL_ITEM_SESSIONS[item_id]
    return min(1.0, max(0.0, (dose - max(0.0, float(current_sessions))) / dose))


def crf_observed_hr(vo2_gain_ml: float) -> float:
    """Observed HR of a VO2max gain, through the per-MET association."""
    return CRF_PER_MET_HR ** (max(0.0, float(vo2_gain_ml)) / ML_O2_PER_MET)


def crf_log_sd_extra(vo2_gain_ml: float) -> float:
    """Log-HR SD the Milanovic gain uncertainty adds to a CRF leg."""
    share = max(0.0, float(vo2_gain_ml)) / HIT_VS_ENDURANCE_VO2_GAIN
    return share * HIT_GAIN_SD * abs(math.log(CRF_PER_MET_HR)) / ML_O2_PER_MET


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


def describe_dose(dose: ResolvedDose) -> str:
    """One clause on a declared habit, generated from the declared input."""
    if not dose.known:
        return f"your {dose.habit} routine is unknown ({dose.reason})"
    declared = dose.declared
    if declared is not None and declared.share_of_workouts is not None:
        share = declared.share_of_workouts
        when = "at every workout" if share >= 1.0 else f"at {share:.0%} of workouts"
        text = f"you report {dose.habit} work {when}"
        if dose.workout_sessions_per_week is not None:
            # Without a log, only a share of zero is a known dose.
            text += (
                f", which at the logged {dose.workout_sessions_per_week:.1f} sessions "
                f"a week is {dose.sessions_per_week:.1f} sessions a week"
            )
    else:
        text = f"you report {dose.sessions_per_week:.1f} {dose.habit} sessions a week"
    if dose.minutes_per_week is not None:
        length = (
            f"{dose.minutes_per_session:.0f} min per session (a default; none declared)"
            if dose.minutes_per_session_is_default
            else f"{dose.minutes_per_session:.0f} min per session"
        )
        text += f" at {length}, ~{dose.minutes_per_week:.0f} min a week"
    return text


def exercise_routine_summary(
    baseline: ExerciseBaseline,
    strength: ResolvedDose | None = None,
    intervals: ResolvedDose | None = None,
) -> str:
    """What the log and the declared routine show, generated from the data."""
    if not baseline.known:
        log = (
            f"Your workout log is unavailable ({baseline.reason}), so aerobic volume "
            f"uses a population prior ({POPULATION_SHARE_MEETING_AEROBIC:.0%} of US "
            "adults meet the aerobic guideline, NHIS 2020)."
        )
    else:
        log = (
            f"Your workout log for the {baseline.window_days} days to "
            f"{baseline.anchor_date} has {baseline.workout_sessions_per_week:.1f} "
            "sessions a week, with "
            f"{_fmt_range(baseline.aerobic_equivalent_minutes_range, 0)} "
            "moderate-equivalent aerobic minutes a week by label."
        )
    doses = [dose for dose in (strength, intervals) if dose is not None]
    known = [describe_dose(dose) for dose in doses if dose.known]
    text = log
    if known:
        text += " From your declared routine: " + "; ".join(known) + "."
    for dose in doses:
        if not dose.known:
            clause = describe_dose(dose)
            text += " " + clause[0].upper() + clause[1:] + "."
    return text


def strength_personalization(
    baseline: ExerciseBaseline, dose: ResolvedDose, observed_hr: float
) -> str:
    summary = exercise_routine_summary(baseline, strength=dose)
    if not dose.known:
        return (
            summary + " Workout labels cannot show strength work, so the strength "
            f"leg uses a population prior: {POPULATION_SHARE_MEETING_MSA:.0%} of US "
            "adults meet the muscle-strengthening guideline (NHIS 2020). Two weekly "
            f"sessions then carry an observed HR of {observed_hr:.3f} before "
            "confounding shrinkage. Declare your strength routine to replace the prior."
        )
    return (
        summary + f" Against the 2-day guideline and the ~{MSA_NADIR_MIN_PER_WEEK:.0f} "
        "min/week where the cohort dose-response bottoms out, two weekly sessions "
        f"carry an observed HR of {observed_hr:.3f} before confounding shrinkage."
    )


def cardio_personalization(
    item_id: str,
    baseline: ExerciseBaseline,
    dose: ResolvedDose,
    vo2_gain: float,
    observed_hr: float,
) -> str:
    summary = exercise_routine_summary(baseline, intervals=dose)
    target = INTERVAL_ITEM_SESSIONS[item_id]
    if not dose.known:
        current = (
            " Workout labels cannot show interval work, and no population share of "
            "adults doing it was found, so the item is priced for someone who does "
            "none (an upper bound). Declare your interval routine to replace this."
        )
    elif interval_current_sessions(dose) >= target:
        current = (
            f" That meets the item's {target:g} interval-session dose already, so it "
            "adds nothing."
        )
    else:
        current = (
            f" The item raises that to {target:g} interval-session equivalents a week."
        )
    return (
        f"{summary}{current} The extra expected VO2max over endurance work is "
        f"{vo2_gain:.2f} mL/kg/min (observed HR {observed_hr:.3f} before confounding "
        "shrinkage)."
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
    caveat = (
        " Running-labelled sessions can include lifting, so the low end removes "
        f"up to {baseline.lift_minutes_per_running_session:.0f} declared lifting "
        "minutes from each, and never more than the session's length."
        if baseline.lift_minutes_per_running_session > 0
        else " Running-labelled sessions can include lifting, which would make "
        "these minutes overstate aerobic volume."
    )
    return (
        summary
        + f" Aerobic volume is {_fmt_range(volume, 0, ' moderate-equivalent min/week')}"
        f" against the 150-minute guideline, and easy aerobic work is "
        f"{_fmt_range(baseline.easy_minutes_range, 0, ' min/week')}, so zone-2 "
        f"headroom is {headroom:.2f} and the volume leg's observed HR is "
        f"{observed_hr:.3f} (zero gain at or above the guideline)." + caveat
    )
