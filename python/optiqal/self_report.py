"""Declared (self-reported) answers for the personalized protocol.

Some answers cannot be read from the health database, or are missing there: how
much strength and interval work a person does, weekly alcohol intake, whether
they take prescribed blood-pressure medication, and whether they have
hypertension. A wearable files a combined lift-and-run session under one sport
label and tags other lifting as a generic "activity", so the workout log can
miss the first. The answers come from one declared structure,
:class:`SelfReportedRoutine`, whose ``source`` is always ``"self_report"``. An
answer left out of it is unknown, never zero and never "no".

The person file supplies the profile, routine and measurements together.
Errors name fields because a message may end up in a public log.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, get_args

if TYPE_CHECKING:
    from .profile import Profile
    from .protocol_ground_up import ProtocolContext
    from .sleep import SleepStudyResult

PERSON_ENV = "OPTIQAL_PERSON"
PERSON_SWITCHES = (
    "publish_personal_inputs",
    "publish_bp_readings",
    "publish_sleep_studies",
)
PERSON_PATHS = ("protocol_json", "health_db", "output_json", "output_md")
PERSON_FIELDS = {
    "profile",
    "insurance",
    "self_reported_routine",
    "sleep_studies",
    *PERSON_PATHS,
    *PERSON_SWITCHES,
}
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
    if not isinstance(data, Mapping):
        raise ValueError(f"{cls.__name__} must be an object")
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


def _object(value: Any, name: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    if value.keys() - keys:
        raise ValueError(f"{name} contains an unknown field")
    return value


def _choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")
    return value


def _date(value: Any, name: str, today: date) -> date:
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if parsed.isoformat() == value and parsed <= today:
                return parsed
    raise ValueError(f"{name} must be a date through today in YYYY-MM-DD form")


def _profile(data: Any, today: date) -> Profile:
    # Profile itself uses the validators in this module.
    from .profile import Profile
    from .protocol_ground_up import BP_SYSTOLIC_RANGE

    answers = _object(
        data, "profile", {f.name for f in fields(Profile)} | {"birth_date"}
    ).copy()
    if ("age" in answers) == ("birth_date" in answers):
        raise ValueError("profile needs exactly one of age or birth_date")
    age_field = "age"
    if "birth_date" in answers:
        age_field = "birth_date"
        born = _date(answers.pop("birth_date"), "profile.birth_date", today)
        answers["age"] = (
            today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        )
    if type(answers["age"]) is not int or not 18 <= answers["age"] <= 99:
        raise ValueError(f"profile.{age_field} must give a whole age from 18 to 99")
    _choice(answers.get("sex"), "profile.sex", ("male", "female"))
    for name, choices in {
        "bmi_category": ("normal", "overweight", "obese", "severely_obese"),
        "smoking_status": ("never", "former", "current", "not_current"),
        "activity_level": ("sedentary", "light", "moderate", "active"),
    }.items():
        if answers.setdefault(name, None) is not None:
            _choice(answers[name], f"profile.{name}", choices)
    answers.setdefault("has_diabetes", None)
    answers.setdefault("has_hypertension", None)
    if answers.get("genetic_profile") is not None:
        from .genetics import GeneticProfile
        from .genetics.cpic import Phenotype

        genes = _object(
            answers["genetic_profile"], "profile.genetic_profile", {"phenotypes"}
        )
        calls = _object(
            genes.get("phenotypes"), "genetic_profile.phenotypes", {"CYP2D6", "CYP2C19"}
        )
        for gene, call in calls.items():
            _choice(call, f"phenotypes.{gene}", get_args(Phenotype))
        answers["genetic_profile"] = GeneticProfile(phenotypes=calls)
    profile = Profile(**answers)
    low, high = BP_SYSTOLIC_RANGE
    if profile.systolic_bp is not None and not low <= profile.systolic_bp <= high:
        raise ValueError("profile.systolic_bp is outside the accepted range in mmHg")
    return profile


def _study(data: Any, index: int, today: date) -> SleepStudyResult:
    from .sleep import SLEEP_STUDY_EVENT_COUNT_FIELDS, SleepStudyResult

    name = f"sleep_studies[{index}]"
    fields_in_file = {f.name for f in fields(SleepStudyResult)} - {"nights"}
    night = _object(data, name, fields_in_file).copy()
    _choice(night.get("study_type"), f"{name}.study_type", ("home", "psg"))
    if night.get("study_date") is not None:
        _date(night["study_date"], f"{name}.study_date", today)
    for key in ("used_nasal_steroid", "used_nasal_strips"):
        optional_bool(night.get(key), f"{name}.{key}")
    for key in SLEEP_STUDY_EVENT_COUNT_FIELDS:
        count = night.get(key)
        if count is not None and (type(count) is not int or not 0 <= count <= 24 * 360):
            raise ValueError(f"{name}.{key} must be a whole count for one night")
    for key, high in {
        "total_sleep_hours": 24,
        "mean_spo2": 100,
        "nadir_spo2": 100,
        "supine_fraction": 1,
        "rei": 360,
        "supine_rei": 360,
    }.items():
        night[key] = optional_number(night.get(key), f"{name}.{key}", high)
    if night["rei"] is None:
        raise ValueError(f"{name}.rei is required")
    if night["total_sleep_hours"] == 0:
        raise ValueError(f"{name}.total_sleep_hours must be positive")
    if (
        night["mean_spo2"] is not None
        and night["nadir_spo2"] is not None
        and night["nadir_spo2"] > night["mean_spo2"]
    ):
        raise ValueError(f"{name}.nadir_spo2 cannot exceed mean_spo2")
    return SleepStudyResult(**night)


def _studies(data: Any, today: date) -> SleepStudyResult | None:
    from .sleep import pool_sleep_studies

    if not isinstance(data, list):
        raise ValueError("sleep_studies must be an array")
    nights = [_study(night, i, today) for i, night in enumerate(data)]
    if not nights:
        return None
    return pool_sleep_studies(nights)


def _path(value: Any, name: str, directory: Path) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be a nonempty file path")
    try:
        path = (directory / value).resolve()
        if path.parent.is_dir() and (not path.exists() or path.is_file()):
            return path
    except (ValueError, OSError, RuntimeError):
        pass
    raise ValueError(f"{name} must be a file path")


class _DuplicateFieldError(ValueError):
    """A repeated switch could silently turn publication on."""


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = {}
    for key, value in pairs:
        if key in data:
            # Only names from the schema are safe to include in an error.
            from .profile import Profile
            from .sleep import SleepStudyResult

            known = PERSON_FIELDS | {"birth_date", "phenotypes", "CYP2D6", "CYP2C19"}
            for cls in (Profile, SleepStudyResult, SelfReportedRoutine, DeclaredDose):
                known.update(field.name for field in fields(cls))
            name = key if key in known else "field"
            raise _DuplicateFieldError(f"person contains a repeated {name}")
        data[key] = value
    return data


def load_person(
    path: str | Path | None = None, *, today: date | None = None
) -> ProtocolContext:
    """Read one person's JSON on each run so a birthday or an edit takes effect."""
    from .catalog import DC_MEDICAID_MANAGED_CARE, UNINSURED
    from .protocol_ground_up import ProtocolContext

    if path is None:
        path = os.environ.get(PERSON_ENV)
    if path is None or not str(path).strip():
        raise ValueError(
            "Provide a person file with --person FILE or set OPTIQAL_PERSON."
        )
    source = _path(str(path), "person", Path.cwd())
    try:
        data = json.loads(
            source.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
        )
    except _DuplicateFieldError:
        raise
    except OSError:
        raise ValueError("cannot read the person file") from None
    except (ValueError, RecursionError):
        # A JSON parser error may hold the whole file.
        data = None
    _object(data, "person", PERSON_FIELDS)
    for key in PERSON_SWITCHES:
        if type(data.get(key, False)) is not bool:
            raise ValueError(f"{key} must be true or false")
    files = {}
    for key in PERSON_PATHS:
        if key == "health_db" and key in data and data[key] is None:
            files[key] = None
            continue
        file = _path(data.get(key), key, source.parent)
        if key in ("protocol_json", "health_db") and not file.is_file():
            raise ValueError(f"{key} must point to a file")
        for other in (source, *files.values()):
            if other is not None and (
                file == other
                or (file.exists() and other.exists() and file.samefile(other))
            ):
                raise ValueError(f"{key} must have its own file")
        files[key] = file
    plans = {plan.name: plan for plan in (UNINSURED, DC_MEDICAID_MANAGED_CARE)}
    plan = _choice(data.get("insurance", UNINSURED.name), "insurance", tuple(plans))
    routine = data.get("self_reported_routine")
    if routine is not None and not isinstance(routine, dict):
        raise ValueError("self_reported_routine must be an object")
    today = today or date.today()
    return ProtocolContext(
        **files,
        **{key: data.get(key, False) for key in PERSON_SWITCHES},
        profile=_profile(data.get("profile"), today),
        home_sleep_study=_studies(data.get("sleep_studies", []), today),
        self_reported_routine=self_reported_routine_from_payload(routine),
        insurance=plans[plan],
    )
