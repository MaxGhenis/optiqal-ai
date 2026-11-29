"""Declared (self-reported) profile inputs for the personalized protocol.

Some habits cannot be read from the health database. Alcohol intake is one:
an empty ``nutrition.alcohol_drinks`` log means "not logged", not "does not
drink". A person's own statement therefore comes from one declared structure,
:class:`SelfReportedRoutine`, whose ``source`` is always ``"self_report"``. A
habit left out of it is unknown, never zero.

Precedence for alcohol on the ground-up path: this self-report, then logged
``nutrition.alcohol_drinks`` rows, then unknown ("needs input").

The repository is public, so no person's self-report is committed here. The
default protocol context reads it from the environment variable
``OPTIQAL_SELF_REPORT``, which holds either a path to a private JSON file or
the JSON itself, for example::

    {"alcohol_drinks_per_week": 3}

This module keeps the names of the routine structure that the exercise model
uses for declared strength and interval work (``strength`` and ``intervals``
keys). This checkout models only the alcohol field; it accepts and carries the
two routine keys unchanged so one private file can hold the whole
self-report, but nothing here reads them.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping

SELF_REPORT_ENV = "OPTIQAL_SELF_REPORT"
SelfReportSource = Literal["self_report"]
_ROUTINE_KEYS = ("strength", "intervals")
_ALLOWED_KEYS = frozenset({*_ROUTINE_KEYS, "alcohol_drinks_per_week", "source"})


def _optional_number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return number


def _optional_routine(value: Any, name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class SelfReportedRoutine:
    """A person's declared inputs. ``None`` in a field means not declared.

    ``alcohol_drinks_per_week`` is usual intake in US standard drinks per
    week; a declared 0 means no drinking, not unknown. ``strength`` and
    ``intervals`` are carried for the exercise model and not read here.
    """

    strength: Mapping[str, Any] | None = field(default=None, hash=False)
    intervals: Mapping[str, Any] | None = field(default=None, hash=False)
    alcohol_drinks_per_week: float | None = None
    source: SelfReportSource = "self_report"

    def __post_init__(self) -> None:
        if self.source != "self_report":
            raise ValueError("a self-reported routine has source 'self_report'")
        object.__setattr__(
            self,
            "alcohol_drinks_per_week",
            _optional_number(self.alcohol_drinks_per_week, "alcohol_drinks_per_week"),
        )
        for key in _ROUTINE_KEYS:
            object.__setattr__(self, key, _optional_routine(getattr(self, key), key))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SelfReportedRoutine":
        unknown = set(data) - _ALLOWED_KEYS
        if unknown:
            raise ValueError(f"unknown self-report keys: {sorted(unknown)}")
        return cls(
            strength=data.get("strength"),
            intervals=data.get("intervals"),
            alcohol_drinks_per_week=data.get("alcohol_drinks_per_week"),
            source=data.get("source", "self_report"),
        )

    def payload(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "strength": None if self.strength is None else dict(self.strength),
            "intervals": None if self.intervals is None else dict(self.intervals),
            "alcohol_drinks_per_week": self.alcohol_drinks_per_week,
        }


def self_reported_routine_from_payload(
    payload: Mapping[str, Any] | None,
) -> SelfReportedRoutine | None:
    """Rebuild a self-report from its JSON view; ``None`` stays undeclared."""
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
