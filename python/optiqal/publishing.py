"""A published output is valued without the person's private inputs.

The protocol run writes its output to a public site's data folder by default.
Some of what it can use is not for that page: the declared routine (strength,
intervals), alcohol intake, blood-pressure status, medication and readings, the
workout log, the health insurance plan and any genetic profile.

Hiding those answers in a finished payload does not work, because the modeled
values, which items appear, their evidence labels and their texts all depend on
them. So unless ``ProtocolContext.publish_personal_inputs`` is set, the run never
has them: :func:`without_private_inputs` clears the answers and closes the logs
before anything is loaded. Every question is then unknown, and every price is the
cash retail price. The output is the
same whatever the answers are, and whether or not there are any.

The protocol file is not private. It is the public list of what the person
takes, and its items, statuses and times of day are published. The reader takes
only those, from fixed lists, so other text in that file goes nowhere.

For a run that uses the private inputs, set ``publish_personal_inputs`` and write
the output to a private path.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .catalog import cash_price_plan

if TYPE_CHECKING:
    from .protocol_ground_up import ProtocolContext

PRIVATE_INPUTS_NOTE = (
    "This output does not use private inputs: the declared routine, alcohol "
    "intake, blood pressure, workout log, insurance plan and genetic profile. It "
    "values every item as if those were unknown, whether or not they are on record, "
    "so an input listed as missing may be missing only here."
)

# What an unanswered question looks like on the profile.
UNANSWERED: dict[str, bool | float | None] = {
    "genetic_profile": None,
    "has_hypertension": False,
    "hypertension_probability": None,
    "taking_bp_medication": None,
    "alcohol_drinks_per_week": None,
}


def without_private_inputs(context: ProtocolContext) -> ProtocolContext:
    """``context`` with no private answer in it and its private logs closed."""
    return replace(
        context,
        profile=replace(context.profile, **UNANSWERED),
        profile_resolution=None,
        self_reported_routine=None,
        insurance=cash_price_plan(),
        read_private_logs=False,
    )
