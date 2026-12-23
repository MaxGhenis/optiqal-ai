"""Declared (self-reported) answers for the personalized protocol.

Some answers cannot be read from the health database, or are missing there: how
much strength and interval work a person does, weekly alcohol intake, whether
they take prescribed blood-pressure medication, and whether they have
hypertension. A wearable files a combined lift-and-run session under one sport
label and tags other lifting as a generic "activity", so the workout log cannot
show the first. The answers come from one declared structure,
:class:`SelfReportedRoutine`, whose ``source`` is always ``"self_report"``. An
answer left out of it is unknown, never zero and never "no".

The repository is public, so no person's answers are committed here. The
default protocol context reads them from the environment variable
``OPTIQAL_SELF_REPORT``, which holds either a path to a private JSON file or
the JSON itself, for example::

    {"strength": {"share_of_workouts": 1.0},
     "intervals": {"sessions_per_week": 2},
     "alcohol_drinks_per_week": 3,
     "taking_bp_medication": false}

The answers are private, so an error names what is wrong and never repeats it.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal, Mapping

SELF_REPORT_ENV = "OPTIQAL_SELF_REPORT"
SelfReportSource = Literal["self_report"]

# Why an answer or a log is unknown in a run that writes a public file.
NOT_READ = "not read for a published output"


def optional_bool(value: Any, name: str) -> bool | None:
    """A yes, a no or None; an error doesn't repeat the value."""
    # ``type(...) is bool`` rejects 0 and 1, which compare equal to False and
    # True: a numeric answer is a malformed file, not a yes or no.
    if value is None or type(value) is bool:
        return value
    raise ValueError(f"{name} must be true or false, or null if unknown")


def optional_number(value: Any, name: str, high: float = math.inf) -> float | None:
    """A finite float from 0 to ``high``, or None; an error doesn't repeat the value."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, or null if unknown")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not (math.isfinite(number) and 0 <= number <= high):
        limits = "0 or more" if math.isinf(high) else f"from 0 to {high:g}"
        raise ValueError(f"{name} must be a finite number, {limits}")
    return number


def _known_keys(data: Mapping[str, Any], cls: type) -> Mapping[str, Any]:
    allowed = [field.name for field in fields(cls)]
    if not data.keys() <= set(allowed):
        raise ValueError(
            f"a declared {cls.__name__} has only the keys {', '.join(allowed)}"
        )
    return data


@dataclass(frozen=True)
class DeclaredDose:
    """One declared training habit.

    Exactly one of ``sessions_per_week`` (a weekly count) or
    ``share_of_workouts`` (1.0 = "at every workout") is set. A share is turned
    into sessions per week with the count of logged workout sessions,
    whatever their labels. ``minutes_per_session`` is optional; the exercise
    model states the default it uses when it is missing.
    """

    sessions_per_week: float | None = None
    share_of_workouts: float | None = None
    minutes_per_session: float | None = None

    def __post_init__(self) -> None:
        sessions = optional_number(self.sessions_per_week, "sessions_per_week")
        share = optional_number(self.share_of_workouts, "share_of_workouts", 1.0)
        minutes = optional_number(self.minutes_per_session, "minutes_per_session")
        if (sessions is None) == (share is None):
            raise ValueError(
                "declare exactly one of sessions_per_week or share_of_workouts"
            )
        if minutes is not None and minutes <= 0:
            raise ValueError("minutes_per_session must be > 0 when declared")
        object.__setattr__(self, "sessions_per_week", sessions)
        object.__setattr__(self, "share_of_workouts", share)
        object.__setattr__(self, "minutes_per_session", minutes)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "DeclaredDose":
        return cls(**_known_keys(data, cls))

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelfReportedRoutine:
    """The person's declared answers.

    ``None`` in any field means that it was not declared (unknown).
    ``strength`` and ``intervals`` are training habits, and a dose of 0 means
    none. Both cover the whole week, protocol items included. A weekly tempo run
    counts as half an interval session. ``alcohol_drinks_per_week`` is usual intake in US standard drinks a
    week; a declared 0 means no drinking, not unknown. ``taking_bp_medication``
    is ``True`` when the person takes prescribed blood-pressure medication,
    ``False`` when they take none, and ``None`` (the key absent or ``null``)
    when it is unknown. ``hypertension_probability`` is 1 for a diagnosis, 0 for a
    person who knows they do not have hypertension, and a number between for a
    guess. A value set on the profile itself takes precedence over this one.
    """

    strength: DeclaredDose | None = None
    intervals: DeclaredDose | None = None
    alcohol_drinks_per_week: float | None = None
    taking_bp_medication: bool | None = None
    hypertension_probability: float | None = None
    source: SelfReportSource = "self_report"

    def __post_init__(self) -> None:
        if self.source != "self_report":
            raise ValueError("a self-reported routine has source 'self_report'")
        for habit in ("strength", "intervals"):
            dose = getattr(self, habit)
            if isinstance(dose, Mapping):
                object.__setattr__(self, habit, DeclaredDose.from_mapping(dose))
            elif not (dose is None or isinstance(dose, DeclaredDose)):
                raise ValueError(f"{habit} must be an object")
        object.__setattr__(
            self,
            "alcohol_drinks_per_week",
            optional_number(self.alcohol_drinks_per_week, "alcohol_drinks_per_week"),
        )
        object.__setattr__(
            self,
            "taking_bp_medication",
            optional_bool(self.taking_bp_medication, "taking_bp_medication"),
        )
        object.__setattr__(
            self,
            "hypertension_probability",
            optional_number(
                self.hypertension_probability, "hypertension_probability", 1.0
            ),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SelfReportedRoutine":
        return cls(**_known_keys(data, cls))

    def payload(self) -> dict[str, Any]:
        return asdict(self)


def self_reported_routine_from_payload(
    payload: Mapping[str, Any] | None,
) -> SelfReportedRoutine | None:
    """Rebuild a routine from its JSON view; ``None`` stays undeclared."""
    if not payload:
        return None
    return SelfReportedRoutine.from_mapping(payload)


def parse_self_report(raw: str | None) -> SelfReportedRoutine | None:
    """Parse the ``OPTIQAL_SELF_REPORT`` value: a JSON file path or inline JSON.

    An empty value means nothing is declared. A malformed value raises
    instead of silently becoming "unknown", because a declared input that
    vanishes would change the numbers without saying so.
    """
    text = "" if raw is None else raw.strip()
    if not text:
        return None
    inline = text.startswith("{")
    if not inline and not os.path.isfile(os.path.expanduser(text)):
        raise ValueError(f"{SELF_REPORT_ENV} is no JSON object and no file's path")
    try:
        data = json.loads(text if inline else Path(text).expanduser().read_text())
    except ValueError:
        data = None
    if not isinstance(data, Mapping):
        raise ValueError(f"{SELF_REPORT_ENV} must hold one JSON object")
    return SelfReportedRoutine.from_mapping(data)


def self_reported_routine_from_env() -> SelfReportedRoutine | None:
    return parse_self_report(os.environ.get(SELF_REPORT_ENV))
