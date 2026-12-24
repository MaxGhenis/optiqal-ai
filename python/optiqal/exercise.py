"""What an exercise item adds to a person's own routine.

Each habit has a dose-response curve. An item adds its own weekly dose to the
rest of the person's routine, and is worth the curve at the sum minus the curve
at the rest (:func:`item_doses`). The person's dose comes from two places:

* Strength and interval work come only from the declared routine
  (:class:`optiqal.self_report.SelfReportedRoutine`, source "self_report").
  The workout log can miss them: a wearable files a combined lift-and-run
  session under one sport label and tags other lifting as a generic
  "activity". So no label count sets either dose. Labels for lifting only decide
  how much of the declared lifting comes out of the runs. An undeclared habit is
  unknown and flagged. Strength then takes a population prior. Intervals count as
  none outside the stack, because no population figure was found.
* Aerobic volume (for zone 2) comes from the ``workouts`` table, read by an
  explicit label table, with ambiguous sessions kept as a stated range.

The mortality curves give an observed hazard ratio for each item. The engine's
confounding prior then shrinks that observed association; nothing here sets a
causal share. Judgment: strength and aerobic work are valued separately and
added, which is close to multiplying their ratios. Momma 2022 (PMID 35228201)
found 0.60 (95% CI 0.54-0.67, 3 studies) for both against neither. The curves
here give 0.83 x 0.69 = 0.57 for the same comparison.

All personal values are computed at runtime from the health database and the
declared routine. The constants below are published figures (cited where they
are defined) or ``# Judgment:`` choices that the module states and tests.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Any, Collection, Iterable, Literal, Mapping

import numpy as np

from .self_report import NOT_READ, DeclaredDose, SelfReportedRoutine

AerobicIntensity = Literal["moderate", "vigorous", "maybe"]
DoseStatus = Literal["declared", "unknown"]

# The anchor is the run's last sleep night. The window goes from 90 days before it
# through the anchor itself, so it has 91 days.
WORKOUT_WINDOW_DAYS = 90
# Judgment: a log that started less than four weeks before the anchor is too
# short to show a weekly routine.
MIN_WORKOUT_WINDOW_DAYS = 28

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


LIFTING_LABELS = (
    "weightlifting",
    "weight-lifting",
    "powerlifting",
    "strength-training",
    "resistance-training",
)
# How each label counts toward aerobic volume: None for work that carries no
# aerobic minutes. It never sets the strength or interval dose (see the module
# docstring). A label missing from it may be aerobic and is listed in
# ``unmapped_labels``.
# Judgment: only running counts as vigorous for guideline credit (the PAG's
# own example); the other machine, outdoor and sport modes count as moderate,
# which can understate a person's aerobic volume. An ambiguous session counts as
# moderate too, so the high end is too low for a run under another label. A
# combined lift-and-run session is often labelled "running", and then its lifting
# minutes overstate aerobic volume. So the low end of the aerobic range takes the
# routine's lifting out of the running (``unlogged_lifting_minutes_per_week``).
WORKOUT_LABELS: dict[str, AerobicIntensity | None] = {
    **dict.fromkeys(LIFTING_LABELS, None),
    "running": "vigorous",
    "rowing": "moderate",
    "spin": "moderate",
    "elliptical": "moderate",
    "swimming": "moderate",
    "mountain-biking": "moderate",
    "hiit": "moderate",
    "functional-fitness": "moderate",
    "tennis": "moderate",
    "basketball": "moderate",
    "soccer": "moderate",
    "walking": "moderate",
    "cycling": "moderate",
    "commuting": "moderate",
    "hiking-rucking": "moderate",
    "pickleball": "moderate",
    "yoga": None,
    "stretching": None,
    # WHOOP's generic label: could be lifting, sport or mobility work.
    "activity": "maybe",
}
RUNNING_LABEL = "running"


def normalize_label(label: Any) -> str:
    """Lower-case a workout label and join words with hyphens."""
    text = "" if label is None else str(label)
    return "-".join(text.strip().lower().replace("_", " ").split())


def aerobic_intensity(label: Any) -> AerobicIntensity | None:
    return WORKOUT_LABELS.get(normalize_label(label), "maybe")


@dataclass(frozen=True)
class ExerciseBaseline:
    """Weekly workout rates over the window, or an unknown marker.

    Every ``*_range`` is ``(low, high)`` per week: ``low`` counts only sessions
    whose label settles the question (and takes out the lifting that the running
    may hold), ``high`` adds every ambiguous session, as moderate work.

    A log can show how often someone trains and not for how long. Then
    ``volume_known`` is False, ``reason`` says why, the aerobic minutes are 0
    and the aerobic items use the population prior instead of them.
    """

    known: bool
    reason: str | None
    anchor_date: str | None
    window_days: int  # before the anchor date, which counts as one more
    total_sessions: int
    aerobic_equivalent_minutes_range: tuple[float, float]
    unmapped_labels: tuple[str, ...]
    running_minutes_per_week: float = 0.0  # by label, so with any lifting in it
    # The routine's lifting that the running may hold: 0 if the log has no run.
    unlogged_lifting_minutes_per_week: float = 0.0
    volume_known: bool = True
    running_sessions: int = 0  # in the whole window, like ``total_sessions``
    lifting_sessions: int = 0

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
            "volume_known": self.volume_known,
            "reason": self.reason,
            "anchor_date": self.anchor_date,
            "window_days": self.window_days,
            "total_sessions": self.total_sessions,
            "running_sessions": self.running_sessions,
            "lifting_sessions": self.lifting_sessions,
            "aerobic_moderate_equivalent_minutes_per_week_range": pair(
                self.aerobic_equivalent_minutes_range
            ),
            "running_minutes_per_week": round(self.running_minutes_per_week, 3),
            "unlogged_lifting_minutes_per_week": round(
                self.unlogged_lifting_minutes_per_week, 3
            ),
            "unmapped_labels": list(self.unmapped_labels),
            "population_prior": None
            if self.volume_known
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
            int(payload.get("window_days", WORKOUT_WINDOW_DAYS)),
        )

    def pair(key: str) -> tuple[float, float]:
        low, high = payload[key]
        return float(low), float(high)

    return ExerciseBaseline(
        known=True,
        volume_known=bool(payload.get("volume_known", True)),
        reason=payload.get("reason"),
        anchor_date=payload.get("anchor_date"),
        window_days=int(payload["window_days"]),
        total_sessions=int(payload["total_sessions"]),
        running_sessions=int(payload["running_sessions"]),
        lifting_sessions=int(payload["lifting_sessions"]),
        aerobic_equivalent_minutes_range=pair(
            "aerobic_moderate_equivalent_minutes_per_week_range"
        ),
        unmapped_labels=tuple(payload.get("unmapped_labels") or ()),
        running_minutes_per_week=float(payload["running_minutes_per_week"]),
        unlogged_lifting_minutes_per_week=float(
            payload["unlogged_lifting_minutes_per_week"]
        ),
    )


def unknown_exercise_baseline(
    reason: str,
    anchor_date: str | None = None,
    window_days: int = WORKOUT_WINDOW_DAYS,
) -> ExerciseBaseline:
    zero = (0.0, 0.0)
    return ExerciseBaseline(
        known=False,
        volume_known=False,
        reason=reason,
        anchor_date=anchor_date,
        window_days=window_days,
        total_sessions=0,
        aerobic_equivalent_minutes_range=zero,
        unmapped_labels=(),
    )


def _duration_minutes(duration: Any) -> float | None:
    """The session's length, or None when the log does not give one.

    A logged session can't last zero minutes, so a zero is a missing length.
    """
    try:
        parsed = float(duration)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _session_lengths(
    rows: Iterable[tuple[Any, Any]],
) -> list[tuple[str, float | None]]:
    """``(normalized label, minutes)`` with missing lengths filled in.

    Judgment: a missing length is not zero minutes. It is the mean of the sessions
    with the same label. If none of them has a length, a session that is sure to be
    aerobic takes the mean of all such sessions, and an ambiguous one the mean of all
    that can be aerobic. The first can't take the second's, because then an ambiguous
    session could raise the low end of the range. Any other length stays None.
    """
    sessions = [
        (normalize_label(activity), _duration_minutes(duration))
        for activity, duration in rows
    ]

    def mean_minutes(labels: set[str]) -> float | None:
        logged = [m for label, m in sessions if label in labels and m is not None]
        return math.fsum(logged) / len(logged) if logged else None

    aerobic = {label for label, _ in sessions if aerobic_intensity(label) is not None}
    sure = {label for label in aerobic if aerobic_intensity(label) != "maybe"}
    filled = {}
    for label in {label for label, minutes in sessions if minutes is None}:
        filled[label] = mean_minutes({label})
        if filled[label] is None and label in aerobic:
            filled[label] = mean_minutes(sure if label in sure else aerobic)
    return [
        (label, filled[label] if minutes is None else minutes)
        for label, minutes in sessions
    ]


def summarize_workouts(
    rows: Iterable[tuple[Any, Any]],
    *,
    anchor_date: str | None,
    window_days: int = WORKOUT_WINDOW_DAYS,
    unlogged_lifting_minutes_per_week: float = 0.0,
) -> ExerciseBaseline:
    """Turn ``(activity, duration_min)`` rows into weekly rates.

    A window with no rows is unknown, not zero: a missing log says nothing
    about whether the person exercised. Nor is a session with no length zero
    minutes: see :func:`_session_lengths`. ``unlogged_lifting_minutes_per_week``
    (from the declared routine) lowers only the low end of the aerobic range. It comes
    out of the running as a whole, so the low end holds for any spread over the runs.

    Judgment: a log without a single length says too little to show that someone
    does no aerobic work, even when none of its labels is aerobic. When it does give
    lengths, the sessions that can't be aerobic need none. Any other session whose
    length can't be filled in makes the volume unknown.
    """
    weeks = (window_days + 1) / 7.0
    lifting = max(0.0, float(unlogged_lifting_minutes_per_week))
    running = other = maybe = 0.0
    unmapped: set[str] = set()
    sessions = _session_lengths(rows)
    labels = [label for label, _ in sessions]
    total = len(sessions)
    any_length = any(minutes is not None for _, minutes in sessions)
    volume_known = any_length
    for normalized, duration_min in sessions:
        if normalized not in WORKOUT_LABELS:
            unmapped.add(normalized)
        intensity = aerobic_intensity(normalized)
        if intensity is None:
            continue
        if duration_min is None:
            volume_known = False
        elif intensity == "vigorous":  # only running is
            running += duration_min
        elif intensity == "moderate":
            other += duration_min
        else:
            maybe += duration_min
    if total == 0:
        return unknown_exercise_baseline(
            f"no workouts logged in the {window_days + 1}-day window",
            anchor_date,
            window_days,
        )
    reason = None
    low = high = 0.0
    if volume_known:
        weight = GUIDELINE_VIGOROUS_MINUTE_WEIGHT
        low = weight * max(0.0, running / weeks - lifting) + other / weeks
        high = weight * (running / weeks) + (other + maybe) / weeks
    else:
        which = ""
        if any_length:
            which = f" that {'are sure to' if maybe else 'can'} be aerobic"
        reason = f"none of its sessions{which} has a length"
    return ExerciseBaseline(
        known=True,
        volume_known=volume_known,
        reason=reason,
        anchor_date=anchor_date,
        window_days=window_days,
        total_sessions=total,
        aerobic_equivalent_minutes_range=(low, high),
        unmapped_labels=tuple(sorted(unmapped)),
        running_minutes_per_week=running / weeks if volume_known else 0.0,
        unlogged_lifting_minutes_per_week=lifting,
        running_sessions=labels.count(RUNNING_LABEL),
        lifting_sessions=sum(label in LIFTING_LABELS for label in labels),
    )


def _logged_window_days(
    conn: sqlite3.Connection, anchor_date: str, window_days: int
) -> int:
    """The part of the window that a log started inside it covers, in days.

    The days before the first session on record say nothing about the person's
    routine, so they don't count as weeks without exercise. The first session does
    count, so on a log of four to five weeks a weekly habit reads high, by a tenth on
    average.
    """
    first = conn.execute(
        "SELECT MIN(date(date)) FROM workouts WHERE date <= ?", (anchor_date,)
    ).fetchone()[0]
    if first is None:
        return window_days
    covered = (date.fromisoformat(anchor_date) - date.fromisoformat(first)).days
    return min(window_days, covered)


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
    window_days = _logged_window_days(conn, anchor_date, window_days)
    if window_days < MIN_WORKOUT_WINDOW_DAYS:
        return unknown_exercise_baseline(
            f"it starts {window_days} days before the anchor date, and a weekly rate "
            f"takes at least {MIN_WORKOUT_WINDOW_DAYS}",
            anchor_date,
            window_days,
        )
    rows = _workout_rows(conn, anchor_date, window_days)
    baseline = summarize_workouts(
        rows, anchor_date=anchor_date, window_days=window_days
    )
    lifting = unlogged_lifting_minutes_per_week(routine, baseline)
    if lifting <= 0.0:
        return baseline
    return summarize_workouts(
        rows,
        anchor_date=anchor_date,
        window_days=window_days,
        unlogged_lifting_minutes_per_week=lifting,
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
            "habit": self.habit,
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
    is zero sessions with or without a log. A declared session length, or else the
    default if there is one, stands even when the number of sessions is unknown.
    A published run reads neither the log nor the routine, so its reason says that
    and not that no routine is declared.
    """
    rate = baseline.workout_sessions_per_week
    minutes = None if declared is None else declared.minutes_per_session
    is_default = minutes is None and default_minutes_per_session is not None
    if is_default:
        minutes = default_minutes_per_session
    if declared is None:
        return ResolvedDose(
            habit=habit,
            status="unknown",
            reason=NOT_READ
            if baseline.reason == NOT_READ
            else f"no {habit} routine is declared",
            sessions_per_week=None,
            minutes_per_session=minutes,
            minutes_per_session_is_default=is_default,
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
                f"{habit} is declared as a share of workouts, but the workout log "
                f"gives no number of sessions ({baseline.reason})"
            ),
            sessions_per_week=None,
            minutes_per_session=minutes,
            minutes_per_session_is_default=is_default,
            declared=declared,
            workout_sessions_per_week=None,
        )
    else:
        sessions = float(declared.share_of_workouts) * rate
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
# The dose without an item and with it
# ---------------------------------------------------------------------------
def item_doses(
    current: float, item_dose: float, from_stack: float = 0.0
) -> tuple[float, float]:
    """A habit's weekly dose ``(without the item, with it)``.

    ``current`` is what the person does now. ``from_stack`` is the part of it that
    a stack item gives: this item, or the one it would replace.

    Judgment: an item is its own sessions on top of the rest of the routine,
    whether the person does them now or not. So a drop is the exact opposite of
    the add that undoes it, and a swap goes from one item's dose to the other's. There
    are three exceptions. When the log or the declared routine shows less than the whole
    dose of a stack item, the rest is zero, and not less. A log of more than one kind of
    work can't say which of it was zone 2 (:func:`zone2_rest_range`). And a session
    without a length takes the mean of others, which can change once the item's own
    sessions are no longer in the log.
    """
    rest = max(0.0, current - from_stack)
    return rest, rest + item_dose


# ---------------------------------------------------------------------------
# Uncertainty over an ambiguous dose
# ---------------------------------------------------------------------------
RANGE_QUADRATURE_POINTS = 2000


def range_values(function, low: float, high: float) -> np.ndarray:
    """``function`` at the middle of equal slices of the range of its input."""
    if high <= low:
        return np.array([float(function(low))])
    step = (high - low) / RANGE_QUADRATURE_POINTS
    grid = low + step * (np.arange(RANGE_QUADRATURE_POINTS) + 0.5)
    return np.array([float(function(x)) for x in grid])


def mean_hr_and_log_sd(
    log_hrs: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float]:
    """The mean hazard ratio of several possible doses, and their log spread.

    The mean is of the ratios, not of their logs, because the engine reads an
    observed HR as the mean of its draws.
    """
    log_hrs = np.asarray(log_hrs, dtype=float)
    center = np.average(log_hrs, weights=weights)
    variance = np.average((log_hrs - center) ** 2, weights=weights)
    return float(np.average(np.exp(log_hrs), weights=weights)), math.sqrt(variance)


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
STRENGTH_ITEM_MIN_PER_WEEK = MSA_NADIR_MIN_PER_WEEK
STRENGTH_ITEM_SESSIONS_PER_WEEK = GUIDELINE_MSA_SESSIONS_PER_WEEK
# Judgment: when the routine declares strength sessions but not their length,
# each session is the item's own session (its 40 min/week dose over its two
# weekly sessions = 20 min).
STRENGTH_DEFAULT_MINUTES_PER_SESSION = (
    STRENGTH_ITEM_MIN_PER_WEEK / STRENGTH_ITEM_SESSIONS_PER_WEEK
)
# Judgment: the yearly QoL gain of meeting the twice-weekly guideline, in
# proportion below it. The size is authored, not sourced. The public catalog
# entry describes someone who does no strength work, so it takes the whole gain.
STRENGTH_QOL_AT_GUIDELINE = 0.0003


def resolve_strength_dose(
    routine: SelfReportedRoutine | None, baseline: ExerciseBaseline
) -> ResolvedDose:
    return resolve_declared_dose(
        "strength",
        None if routine is None else routine.strength,
        baseline,
        STRENGTH_DEFAULT_MINUTES_PER_SESSION,
    )


def unlogged_lifting_minutes_per_week(
    routine: SelfReportedRoutine | None, baseline: ExerciseBaseline
) -> float:
    """The routine's weekly lifting that the log may show as running, in minutes.

    That is every lifting session of the routine that the log doesn't file under a
    lifting label. How it is spread over the runs is unknown, and some of it may be in
    none. So the low end of the aerobic range takes all of it out of the running, down
    to zero. Other workouts matter only to a routine declared as a share of them.

    Judgment: no aerobic label but running hides lifting. A session filed as lifting is
    one whole session of the routine, however long it was. A routine that gives no
    length has the strength item's own (``STRENGTH_DEFAULT_MINUTES_PER_SESSION``).
    """
    dose = resolve_strength_dose(routine, baseline)
    if not (dose.known and baseline.running_sessions and dose.minutes_per_session):
        return 0.0
    sessions = dose.sessions_per_week - baseline.lifting_sessions / baseline.weeks
    return max(0.0, sessions) * dose.minutes_per_session


def msa_log_rr(minutes_per_week: float) -> float:
    """Log RR of all-cause mortality vs no muscle-strengthening activity."""
    minutes = max(0.0, float(minutes_per_week))
    share = min(minutes, MSA_NADIR_MIN_PER_WEEK) / MSA_NADIR_MIN_PER_WEEK
    return math.log(MSA_NADIR_RR) * share


def msa_guideline_share(sessions_per_week: float) -> float:
    """Share of the twice-weekly guideline that a number of sessions meets."""
    return min(1.0, max(0.0, sessions_per_week) / GUIDELINE_MSA_SESSIONS_PER_WEEK)


def strength_item_sessions(
    dose: ResolvedDose, *, in_stack: bool = False
) -> tuple[float, float]:
    """Weekly strength sessions without the item and with it."""
    own = STRENGTH_ITEM_SESSIONS_PER_WEEK
    return item_doses(dose.sessions_per_week, own, own if in_stack else 0.0)


def strength_item_minutes(
    dose: ResolvedDose, *, in_stack: bool = False
) -> tuple[float, float]:
    """Weekly strength minutes without the item and with it.

    The item is two sessions of the length the person declares, or of 20 minutes
    when they declare none.
    """
    length = float(dose.minutes_per_session)
    without, with_item = strength_item_sessions(dose, in_stack=in_stack)
    return without * length, with_item * length


def strength_observed_hr(
    dose: ResolvedDose, *, in_stack: bool = False
) -> tuple[float, float]:
    """The item's observed HR and the extra log SD an unknown routine adds."""
    if not dose.known:
        # Population prior: people who meet the guideline gain nothing, whatever
        # their sessions' length. Judgment: the rest do no strength work (some do a
        # little), so the item is all they do.
        share = POPULATION_SHARE_MEETING_MSA
        item = STRENGTH_ITEM_SESSIONS_PER_WEEK * float(dose.minutes_per_session)
        return mean_hr_and_log_sd(
            np.array([0.0, msa_log_rr(item)]),
            np.array([share, 1.0 - share]),
        )
    without, with_item = strength_item_minutes(dose, in_stack=in_stack)
    return math.exp(msa_log_rr(with_item) - msa_log_rr(without)), 0.0


def strength_guideline_gain(dose: ResolvedDose, *, in_stack: bool = False) -> float:
    """Share of the twice-weekly guideline that the item adds."""
    if not dose.known:
        return 1.0 - POPULATION_SHARE_MEETING_MSA
    without, with_item = strength_item_sessions(dose, in_stack=in_stack)
    return msa_guideline_share(with_item) - msa_guideline_share(without)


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
# Judgment: one tempo run raises fitness more than easy running and less than an
# interval session does, so it counts as half an interval session.
TEMPO_SHARE_OF_ONE_HIIT_SESSION = 0.5

# Each item's dose in interval sessions per week.
INTERVAL_ITEM_SESSIONS: dict[str, float] = {
    "hiit_1x_week": 1.0,
    "hiit_2x_week": 2.0,
    "hiit_3x_week": 3.0,
    "tempo_run_1x_week": TEMPO_SHARE_OF_ONE_HIIT_SESSION,
}
# Judgment: the yearly QoL gain of a weekly interval dose over none, per unit of
# headroom, up to two sessions. A tempo run adds the rest of its own 0.0034 for a
# person who does no interval work. The sizes are authored, not sourced.
INTERVAL_QOL_BY_SESSIONS = (0.0, 0.0028, 0.0045)
TEMPO_QOL_BESIDE_INTERVALS = 0.0020
# Judgment: the yearly QoL loss of a third weekly session, and the recovery loss
# on top at the worst sleep, which falls to zero with good sleep. Headroom doesn't
# scale them: a high training load leaves less to gain, and no less to lose. The
# sizes are authored, not sourced.
THIRD_SESSION_LOSS = 0.0007
THIRD_SESSION_RECOVERY_LOSS = 0.0008


def resolve_interval_dose(
    routine: SelfReportedRoutine | None, baseline: ExerciseBaseline
) -> ResolvedDose:
    return resolve_declared_dose(
        "interval", None if routine is None else routine.intervals, baseline
    )


def interval_item_doses(
    item_id: str, dose: ResolvedDose, stack: Collection[str] = ()
) -> tuple[float, float]:
    """Weekly interval sessions without the item and with it.

    ``stack`` holds the ids of the items the person takes now, at most one of
    them an interval item. Its sessions are part of the declared routine, and
    happen even when the routine leaves them out.

    Judgment: no sourced population share of adults doing interval training
    was found, so an undeclared interval routine is priced as none outside the
    stack and flagged as needing input. That is the item's highest value, except for
    a third session where the loss is above the gain.
    """
    taken = [other for other in stack if other in INTERVAL_ITEM_SESSIONS]
    if len(taken) > 1:
        raise ValueError(
            "The stack holds more than one interval item, and only one can be "
            f"taken at a time: {', '.join(sorted(taken))}"
        )
    return item_doses(
        dose.sessions_per_week if dose.known else 0.0,
        INTERVAL_ITEM_SESSIONS[item_id],
        INTERVAL_ITEM_SESSIONS[taken[0]] if taken else 0.0,
    )


def interval_vo2_gain(sessions_per_week: float) -> float:
    """VO2max gain (mL/kg/min) over endurance work of a weekly interval dose."""
    sessions = min(max(0.0, float(sessions_per_week)), HIT_REFERENCE_SESSIONS_PER_WEEK)
    return HIT_VS_ENDURANCE_VO2_GAIN * sessions / HIT_REFERENCE_SESSIONS_PER_WEEK


def interval_qol(sessions_per_week: float) -> float:
    """Yearly QoL gain of a weekly interval dose over none, per unit of headroom."""
    points = range(len(INTERVAL_QOL_BY_SESSIONS))
    return float(np.interp(sessions_per_week, points, INTERVAL_QOL_BY_SESSIONS))


def interval_loss(sessions_per_week: float, sleep_need: float) -> float:
    """Yearly QoL loss of a weekly interval dose. Only a third session costs.

    Judgment: sessions past the third cost nothing more. No item brings more than
    three, but a routine and an item together can come to more.
    """
    third = min(max(0.0, sessions_per_week - HIT_REFERENCE_SESSIONS_PER_WEEK), 1.0)
    return third * (THIRD_SESSION_LOSS + THIRD_SESSION_RECOVERY_LOSS * sleep_need)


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
# Judgment: the item is two easy sessions of 75 minutes, which together make the
# guideline's weekly minimum, on top of the person's other aerobic work.
ZONE2_ITEM_MIN_PER_WEEK = GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK
# Judgment: when the log doesn't say, a person who doesn't meet the guideline does
# half of it, and one who does meet it does one and a half times it: the midpoints
# of Arem's "< 1x" and "1-2x" categories.
POPULATION_NONMEETER_MIN_PER_WEEK = 0.5 * GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK
POPULATION_MEETER_MIN_PER_WEEK = 1.5 * GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK


def aerobic_log_rr(moderate_equivalent_minutes: float) -> float:
    """Log HR of all-cause mortality vs no leisure-time aerobic activity."""
    multiples, hrs = zip(*AREM_GUIDELINE_MULTIPLE_POINTS)
    multiple = moderate_equivalent_minutes / GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK
    return float(np.interp(multiple, multiples, np.log(hrs)))


def aerobic_guideline_share(minutes_per_week: float) -> float:
    """Share of the guideline's 150 weekly minutes that ``minutes`` meets."""
    return min(
        1.0, max(0.0, minutes_per_week) / GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK
    )


def zone2_change(curve, rest: float) -> float:
    """``curve`` at the rest of the routine plus the item, minus at the rest."""
    without, with_item = item_doses(rest, ZONE2_ITEM_MIN_PER_WEEK)
    return curve(with_item) - curve(without)


def zone2_rest_range(
    baseline: ExerciseBaseline, *, in_stack: bool = False
) -> tuple[float, float]:
    """The weekly minutes without the item, as a range like the aerobic volume's.

    An item outside the stack leaves the whole volume. A stack item is part of it, and
    its 150 minutes come off at the weight that the log gave them. The log counts a
    minute of running as two, though the item is easy work wherever it's done. It doesn't
    say which sessions were the item. So the low end takes as much of the item as it can
    out of the running, and the high end as little. Neither is below zero, because the
    whole item is in the stack whatever the log shows of it.

    Judgment: any run can be the item, also one that is the routine's interval or tempo
    work, because the log doesn't tell them apart.
    """
    low, high = baseline.aerobic_equivalent_minutes_range
    if not in_stack:
        return low, high
    own = ZONE2_ITEM_MIN_PER_WEEK
    running = baseline.running_minutes_per_week
    without_lifting = max(0.0, running - baseline.unlogged_lifting_minutes_per_week)
    other = high - GUIDELINE_VIGOROUS_MINUTE_WEIGHT * running
    most_run = min(own, without_lifting)
    least_run = min(running, max(0.0, own - other))
    extra = GUIDELINE_VIGOROUS_MINUTE_WEIGHT - 1.0
    return (
        max(0.0, low - own - extra * most_run),
        max(0.0, high - own - extra * least_run),
    )


def _zone2_values(curve, baseline: ExerciseBaseline, in_stack: bool):
    """The item's change for each dose the person may have, and the weights.

    The population prior is for the rest of the routine, so the stack doesn't
    change it.
    """
    if not baseline.volume_known:
        share = POPULATION_SHARE_MEETING_AEROBIC
        rests = (POPULATION_MEETER_MIN_PER_WEEK, POPULATION_NONMEETER_MIN_PER_WEEK)
        return (
            np.array([zone2_change(curve, rest) for rest in rests]),
            np.array([share, 1.0 - share]),
        )

    rests = zone2_rest_range(baseline, in_stack=in_stack)
    return range_values(lambda rest: zone2_change(curve, rest), *rests), None


def zone2_observed_hr(
    baseline: ExerciseBaseline, *, in_stack: bool = False
) -> tuple[float, float]:
    """The item's observed HR and the extra log SD an unsure volume adds."""
    return mean_hr_and_log_sd(*_zone2_values(aerobic_log_rr, baseline, in_stack))


def zone2_guideline_gain(
    baseline: ExerciseBaseline, *, in_stack: bool = False
) -> float:
    """Share of the guideline's 150 weekly minutes that the item adds."""
    values, weights = _zone2_values(aerobic_guideline_share, baseline, in_stack)
    return float(np.average(values, weights=weights))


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
    prior = (
        f"so zone 2's value uses a population prior "
        f"({POPULATION_SHARE_MEETING_AEROBIC:.0%} of US adults meet the aerobic "
        "guideline, NHIS 2020)."
    )
    if not baseline.known:
        log = f"Your workout log is not used ({baseline.reason}), {prior}"
    elif not baseline.volume_known:
        log = (
            f"Your workout log for the {baseline.window_days + 1} days to "
            f"{baseline.anchor_date} has {baseline.workout_sessions_per_week:.1f} "
            f"sessions a week, but {baseline.reason}, {prior}"
        )
    else:
        log = (
            f"Your workout log for the {baseline.window_days + 1} days to "
            f"{baseline.anchor_date} has {baseline.workout_sessions_per_week:.1f} "
            "sessions a week, with "
            f"{_fmt_range(baseline.aerobic_equivalent_minutes_range, 0)} "
            "moderate-equivalent aerobic minutes a week by label"
        )
        if baseline.unlogged_lifting_minutes_per_week > 0:
            log += " (the low end less the lifting that the runs may hold)"
        log += "."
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


def _ask(dose: ResolvedDose, request: str) -> str:
    """A request for the missing answer, unless the run would not read it."""
    return "" if dose.reason == NOT_READ else f" {request}"


def _stack_note(in_stack: bool, replaces: bool) -> str:
    if in_stack:
        return " The item is in your stack."
    return " The item would replace one in your stack." if replaces else ""


def describe_change(
    doses: tuple[float, float],
    unit: str,
    *,
    in_stack: bool = False,
    replaces: bool = False,
) -> str:
    """What the item changes, in one or two sentences."""
    without, with_item = doses
    return (
        f"{_stack_note(in_stack, replaces)} The rest of your routine comes to "
        f"{round(without, 1):g} {unit}, and the item brings that to "
        f"{round(with_item, 1):g}."
    )


def strength_personalization(
    baseline: ExerciseBaseline,
    dose: ResolvedDose,
    observed_hr: float,
    *,
    in_stack: bool = False,
) -> str:
    summary = exercise_routine_summary(baseline, strength=dose)
    if not dose.known:
        return (
            summary
            + _stack_note(in_stack, False)
            + " Workout labels can miss strength work, so the strength "
            f"leg uses a population prior: {POPULATION_SHARE_MEETING_MSA:.0%} of US "
            "adults meet the muscle-strengthening guideline (NHIS 2020). Two weekly "
            f"sessions of {dose.minutes_per_session:.0f} minutes then carry an observed "
            f"HR of {observed_hr:.3f} before "
            "confounding shrinkage."
            + _ask(dose, "Declare your weekly strength sessions to replace the prior.")
        )
    doses = strength_item_minutes(dose, in_stack=in_stack)
    return (
        summary
        + describe_change(doses, "minutes a week", in_stack=in_stack)
        + f" The cohort dose-response bottoms out near {MSA_NADIR_MIN_PER_WEEK:.0f} "
        f"min/week. The item's observed HR is {observed_hr:.3f} before confounding "
        "shrinkage."
    )


def cardio_personalization(
    baseline: ExerciseBaseline,
    dose: ResolvedDose,
    doses: tuple[float, float],
    vo2_gain: float,
    observed_hr: float,
    *,
    in_stack: bool = False,
    replaces: bool = False,
) -> str:
    summary = exercise_routine_summary(baseline, intervals=dose)
    if not dose.known:
        change = (
            _stack_note(in_stack, replaces)
            + " Workout labels can miss interval work, and no population share of "
            "adults doing it was found, so the item is priced as if you do none "
            "outside your stack, which is usually its highest value."
            + _ask(dose, "Declare your weekly interval sessions to replace this.")
        )
    else:
        change = describe_change(
            doses, "interval sessions a week", in_stack=in_stack, replaces=replaces
        )
    return (
        f"{summary}{change} The extra expected VO2max over endurance work is "
        f"{vo2_gain:.2f} mL/kg/min (observed HR {observed_hr:.3f} before confounding "
        "shrinkage)."
    )


def zone2_personalization(
    baseline: ExerciseBaseline,
    guideline_gain: float,
    observed_hr: float,
    *,
    in_stack: bool = False,
) -> str:
    summary = exercise_routine_summary(baseline)
    value = (
        f" The item is {ZONE2_ITEM_MIN_PER_WEEK:.0f} minutes a week. It adds "
        f"{guideline_gain:.0%} of the guideline to the rest of your routine"
        f"{'' if baseline.volume_known else ', averaged over that prior'}. Its "
        f"observed HR is {observed_hr:.3f} before confounding shrinkage."
    )
    if not baseline.volume_known:
        return summary + _stack_note(in_stack, False) + value
    if in_stack:
        run = " Any of it that you run counts double there, like all running."
        value = (
            " The item is in your stack, so it is part of your volume."
            f"{run if baseline.running_minutes_per_week > 0 else ''}{value}"
        )
    volume = baseline.aerobic_equivalent_minutes_range
    caveat = (
        " Running-labelled sessions can include lifting. The log doesn't show "
        f"{baseline.unlogged_lifting_minutes_per_week:.0f} minutes a week of your "
        "routine's lifting (a session counts as "
        f"{STRENGTH_DEFAULT_MINUTES_PER_SESSION:.0f} minutes if you gave no length). So "
        "the low end takes them out of the running, or all of the running if that is "
        "less."
        if baseline.unlogged_lifting_minutes_per_week > 0
        else " Running-labelled sessions can include lifting, which would make "
        "these minutes overstate aerobic volume."
        if baseline.running_sessions
        else ""
    )
    return (
        summary
        + f" Aerobic volume is {_fmt_range(volume, 0, ' moderate-equivalent min/week')}"
        " against the 150-minute guideline." + value + caveat
    )
