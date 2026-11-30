"""Declared (self-reported) routine inputs for the personalized protocol.

Some habits cannot be read from the health database. A wearable files a
combined lift-and-run session under one sport label and tags other lifting
as a generic "activity", so the workout log cannot say how much strength or
interval work a person does. The routine therefore comes from one declared
structure, :class:`SelfReportedRoutine`, whose ``source`` is always
``"self_report"``. A habit left out of it is unknown, never zero and never
"already done": the exercise model then uses its stated population prior and
flags the input.

The same structure carries declared answers the database cannot hold:
weekly alcohol intake and whether the person takes prescribed
blood-pressure medication (``taking_bp_medication``: JSON ``true`` or
``false``; absent or ``null`` is unknown, never "no").

The repository is public, so no person's routine is committed here. The
default protocol context reads it from the environment variable
``OPTIQAL_SELF_REPORT``, which holds either a path to a private JSON file or
the JSON itself, for example::

    {"strength": {"share_of_workouts": 1.0},
     "intervals": {"sessions_per_week": 2},
     "alcohol_drinks_per_week": 3,
     "taking_bp_medication": false}
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

SELF_REPORT_ENV = "OPTIQAL_SELF_REPORT"
SelfReportSource = Literal["self_report"]


def _optional_bool(value: Any, name: str) -> bool | None:
    # ``type(...) is bool`` rejects 0 and 1, which compare equal to False and
    # True: a numeric answer is a malformed file, not a yes or no.
    if value is None or type(value) is bool:
        return value
    raise ValueError(f"{name} must be JSON true, false or null, got {value!r}")


def _optional_number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return number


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
        sessions = _optional_number(self.sessions_per_week, "sessions_per_week")
        share = _optional_number(self.share_of_workouts, "share_of_workouts")
        minutes = _optional_number(self.minutes_per_session, "minutes_per_session")
        if (sessions is None) == (share is None):
            raise ValueError(
                "declare exactly one of sessions_per_week or share_of_workouts"
            )
        if share is not None and share > 1.0:
            raise ValueError(f"share_of_workouts must be <= 1, got {share!r}")
        if minutes is not None and minutes <= 0:
            raise ValueError("minutes_per_session must be > 0 when declared")
        object.__setattr__(self, "sessions_per_week", sessions)
        object.__setattr__(self, "share_of_workouts", share)
        object.__setattr__(self, "minutes_per_session", minutes)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "DeclaredDose":
        allowed = {"sessions_per_week", "share_of_workouts", "minutes_per_session"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown declared-dose keys: {sorted(unknown)}")
        return cls(**{key: data[key] for key in allowed if key in data})

    def payload(self) -> dict[str, Any]:
        return {
            "sessions_per_week": self.sessions_per_week,
            "share_of_workouts": self.share_of_workouts,
            "minutes_per_session": self.minutes_per_session,
        }


@dataclass(frozen=True)
class SelfReportedRoutine:
    """The person's declared routine and inputs.

    ``None`` in any field means that habit or input was not declared
    (unknown). ``alcohol_drinks_per_week`` is carried for the alcohol-intake
    input (a declared 0 means no drinking, not unknown).
    ``taking_bp_medication`` is carried for the hypertension input: ``True``
    means the person takes prescribed blood-pressure medication, ``False``
    that they take none, and ``None`` (the key absent or ``null``) is
    unknown, never "no". A value set on the profile itself takes precedence
    over this one. The exercise model reads neither.
    """

    strength: DeclaredDose | None = None
    intervals: DeclaredDose | None = None
    alcohol_drinks_per_week: float | None = None
    taking_bp_medication: bool | None = None
    source: SelfReportSource = "self_report"

    def __post_init__(self) -> None:
        if self.source != "self_report":
            raise ValueError("a self-reported routine has source 'self_report'")
        object.__setattr__(
            self,
            "alcohol_drinks_per_week",
            _optional_number(self.alcohol_drinks_per_week, "alcohol_drinks_per_week"),
        )
        object.__setattr__(
            self,
            "taking_bp_medication",
            _optional_bool(self.taking_bp_medication, "taking_bp_medication"),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SelfReportedRoutine":
        allowed = {
            "strength",
            "intervals",
            "alcohol_drinks_per_week",
            "taking_bp_medication",
            "source",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown self-report keys: {sorted(unknown)}")

        def dose(key: str) -> DeclaredDose | None:
            value = data.get(key)
            if value is None:
                return None
            if not isinstance(value, Mapping):
                raise ValueError(f"{key} must be an object")
            return DeclaredDose.from_mapping(value)

        return cls(
            strength=dose("strength"),
            intervals=dose("intervals"),
            alcohol_drinks_per_week=data.get("alcohol_drinks_per_week"),
            taking_bp_medication=data.get("taking_bp_medication"),
            source=data.get("source", "self_report"),
        )

    def payload(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "strength": None if self.strength is None else self.strength.payload(),
            "intervals": None if self.intervals is None else self.intervals.payload(),
            "alcohol_drinks_per_week": self.alcohol_drinks_per_week,
            "taking_bp_medication": self.taking_bp_medication,
        }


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
    if not text.startswith("{"):
        path = Path(text).expanduser()
        if not path.is_file():
            raise ValueError(f"{SELF_REPORT_ENV} names no readable file: {path}")
        text = path.read_text()
    data = json.loads(text)
    if not isinstance(data, Mapping):
        raise ValueError(f"{SELF_REPORT_ENV} must hold a JSON object")
    return SelfReportedRoutine.from_mapping(data)


def self_reported_routine_from_env() -> SelfReportedRoutine | None:
    return parse_self_report(os.environ.get(SELF_REPORT_ENV))
