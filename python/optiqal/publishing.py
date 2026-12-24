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

Right before the files are written, :func:`check_published` compares what goes into
them with public sources, and refuses if anything there differs.

For a run that uses the private inputs, set ``publish_personal_inputs`` and write
the output to a private path.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .bundles import purchase_cost
from .catalog import cash_price_plan

if TYPE_CHECKING:
    from .protocol_ground_up import ProtocolContext

PRIVATE_INPUTS_NOTE = (
    "This output does not use private inputs: the declared routine, alcohol "
    "intake, blood pressure, workout log, insurance plan and genetic profile. It "
    "values every item as if those were unknown, whether or not they are on record, "
    "so an input listed as missing may be missing only here."
)

CASH_PRICE_NOTE = (
    "Every price is cash retail: no insurance plan lowers one. A price the "
    'tables mark as "about" is an estimate.'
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


class UnsourcedOutputError(RuntimeError):
    """A published output has something that doesn't come from a public source."""


def _fields(value: Any, where: str = "") -> Iterator[tuple[str, str, Any]]:
    """Every field and list entry of a JSON value, as ``(path, name, value)``."""
    if isinstance(value, dict):
        for name, inner in value.items():
            path = f"{where}.{name}" if where else name
            yield path, name, inner
            yield from _fields(inner, path)
    elif isinstance(value, list):
        for position, inner in enumerate(value):
            path = f"{where}[{position}]"
            yield path, "", inner
            yield from _fields(inner, path)


def check_published(
    text: str,
    markdown: str,
    *,
    prices: Mapping[str, Mapping[str, Any]],
    answers: Mapping[str, Any],
) -> None:
    """Raise unless what the two files say about private inputs is public.

    ``text`` is the JSON file. ``prices`` has the price fields of each item, worked
    out without any plan, and ``answers`` the profile of a person who answered
    nothing. What the files say about insurance is compared with the words below. The
    error names the field and never its value.
    """

    def check(where: str, public: bool) -> None:
        if not public:
            raise UnsourcedOutputError(
                f"{where} differs from its public source, so nothing was written"
            )

    payload = json.loads(text)
    perspective = {
        "insurance_context": "cash_price",
        "perspective": "sticker",
        "note": CASH_PRICE_NOTE,
    }
    check("cost_perspective", payload["cost_perspective"] == perspective)
    check("sleep_stack.perspective", payload["sleep_stack"]["perspective"] == "cash")
    check(
        "the line about insurance",
        [line for line in markdown.splitlines() if "insurance context" in line]
        == [
            "- Cost perspective: sticker (cash retail); insurance context "
            f"`cash_price`. {CASH_PRICE_NOTE}"
        ],
    )
    for where, name, value in _fields(payload):
        check(where, name not in ("cost_share", "denial_rate"))
        if name == "insurance_context":
            check(where, value == "cash_price")
        if not isinstance(value, dict):
            continue
        # What is paid is the sticker price, and that price is there to compare with.
        sticker = value.get("sticker_annual_cost")
        if "patient_annual_cost" in value:
            check(
                f"{where}.patient_annual_cost", sticker == value["patient_annual_cost"]
            )
        if "sticker_annual_cost" in value and "annual_cost" in value:
            check(f"{where}.annual_cost", sticker == value["annual_cost"])
        if "item_ids" in value and "modeled_total_cost" in value:
            total = purchase_cost(value["item_ids"], prices, "modeled_total_cost")
            check(
                f"{where}.modeled_total_cost",
                value["modeled_total_cost"] == round(total, 2),
            )
    for item in payload["items"]:
        for name, price in prices[item["id"]].items():
            check(f"items.{item['id']}.{name}", item[name] == price)
    for name, answer in answers.items():
        check(f"profile.{name}", payload["profile"][name] == answer)
