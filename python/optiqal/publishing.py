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
only those, from fixed lists, so other text in that file goes nowhere. The names of
the products that the health database lists are free text, so a name that isn't in
``bundles.BUNDLES`` becomes "Other product 1" and so on.

The files are put together only from the fields in ``data/published_fields.json``
(:func:`only_listed_fields`). A field that isn't on that list is left out.

Right before the files are written, :func:`check_published` compares what goes into
them with public sources that a new process has read afresh, and refuses if anything
there differs.

For a run that uses the private inputs, set ``publish_personal_inputs`` and write
the output to a private path.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .bundles import BUNDLES, purchase_cost
from .catalog import CATALOG, cash_price_plan
from .profile import Profile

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


# The other fields of the profile, which a published file shows as they are.
PUBLIC_PROFILE_FIELDS = (
    "age",
    "sex",
    "bmi_category",
    "smoking_status",
    "has_diabetes",
    "activity_level",
)

# What a published run takes from the caller's context, beside those.
PUBLIC_CONTEXT_FIELDS = (
    "root",
    "protocol_json",
    "health_db",
    "output_json",
    "output_md",
    "home_sleep_study",
    "duration_construct",
    "breathing_mortality_gate_override",
    "overlap_mode",
    "residual_mode",
)

# The parts of ``load_baseline``'s result that private inputs, or free text in the
# health database, can change.
CHECKED_BASELINE_PARTS = (
    "self_reported_routine",
    "exercise_90d",
    "exercise_doses",
    "profile_inputs",
    "supplying_products",
)


def public_profile_answers(profile: Profile) -> dict[str, Any]:
    """The fields of a profile that may be published, by name."""
    return {name: getattr(profile, name) for name in PUBLIC_PROFILE_FIELDS}


def without_private_inputs(context: ProtocolContext) -> ProtocolContext:
    """A new context from the public fields of this one, with the private logs closed.

    It is a plain ``ProtocolContext`` with a plain ``Profile``. So a field that a class
    of the caller's own adds stays behind, and so does what such a class does.
    """
    from .protocol_ground_up import ProtocolContext as PlainContext

    return PlainContext(
        **{name: getattr(context, name) for name in PUBLIC_CONTEXT_FIELDS},
        profile=Profile(**public_profile_answers(context.profile), **UNANSWERED),
        insurance=cash_price_plan(),
        read_private_logs=False,
    )


# The path of every field that a published file may have. ``[]`` stands for the
# entries of a list, and ``<item>``, ``<product>`` and ``<number>`` for names that
# depend on the run.
PUBLISHED_FIELDS_PATH = Path(__file__).with_name("data") / "published_fields.json"

OTHER_PRODUCT = "Other product "
_PRODUCT_NAMES = {bundle.name for bundle in BUNDLES.values()}


def published_fields() -> frozenset[str]:
    return frozenset(json.loads(PUBLISHED_FIELDS_PATH.read_text()))


def _listed_name(name: str) -> str:
    if name in CATALOG:
        return "<item>"
    if name.isdigit():
        return "<number>"
    if name in _PRODUCT_NAMES or name.removeprefix(OTHER_PRODUCT).isdigit():
        return "<product>"
    return name


def only_listed_fields(
    value: Any, fields: Collection[str], left_out: set[str], where: str = ""
) -> Any:
    """A JSON value put together from the listed fields; ``left_out`` gets the others."""
    if isinstance(value, list):
        return [
            only_listed_fields(inner, fields, left_out, f"{where}[]") for inner in value
        ]
    if not isinstance(value, dict):
        return value
    listed = {}
    for name, inner in value.items():
        path = f"{where}.{_listed_name(name)}" if where else _listed_name(name)
        part = only_listed_fields(inner, fields, left_out, path)
        if path in fields:
            listed[name] = part
        else:
            left_out.add(path)
    return listed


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


def check_published(text: str, markdown: str, sources: Mapping[str, Any]) -> None:
    """Raise unless what the two files say about private inputs is public.

    ``text`` is the JSON file, and ``markdown`` is made from it. ``sources``
    (``public_sources.read_public_sources``) has the words about insurance and the price
    fields of each item for a run without any plan, the whole profile of a person who
    answered nothing, and the ``CHECKED_BASELINE_PARTS``. The error names the field and
    never its value.
    """

    def check(where: str, public: bool) -> None:
        if not public:
            raise UnsourcedOutputError(
                f"{where} differs from its public source, so nothing was written"
            )

    payload = json.loads(text)
    prices, insurance = sources["prices"], sources["cost_perspective"]
    check("cost_perspective", payload["cost_perspective"] == insurance)
    check("sleep_stack.perspective", payload["sleep_stack"]["perspective"] == "cash")
    check(
        "the line about insurance",
        [
            line
            for line in markdown.splitlines()
            if line.startswith("- Cost perspective:")
        ]
        == [
            "- Cost perspective: sticker (cash retail); insurance context "
            f"`cash_price`. {insurance['note']}"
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
    for name in sources["profile"] | payload["profile"]:
        check(
            f"profile.{name}" if name in sources["profile"] else "an unknown field",
            name in payload["profile"]
            and name in sources["profile"]
            and payload["profile"][name] == sources["profile"][name],
        )
    baseline = payload["baseline"]
    check("the list of parts in baseline", list(baseline) == sources["baseline_parts"])
    for name, part in sources["baseline"].items():
        check(f"baseline.{name}", baseline[name] == part)
