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

A published run keeps to the items of that file when it says which product an item
comes in. Product names are free text in the health database, so a name that isn't in
``bundles.BUNDLES`` becomes "Other product 1" and so on.

The files are put together only from the fields in ``data/published_fields.json``
(:func:`only_listed_fields`), each of which is there under a reason why it is public. A
field that isn't on that list is left out. No private answer has a place on it, not even
an empty one: the file has a second list for the fields that are never published. The
run names the fields that are on neither list. The check below sees everything that the
model gave, also what is left out.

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
from .harm_annotations import SPEC_HARM_EVIDENCE
from .profile import Profile
from .reference_case import PUBLIC_HEALTH_UTILITY_WEIGHTS
from .sleep import SLEEP_COMPONENT_UTILITY_WEIGHT_IDS

if TYPE_CHECKING:
    from .protocol_ground_up import ProtocolContext

PRIVATE_INPUTS_NOTE = (
    "This output does not use private inputs: the declared routine, alcohol "
    "intake, blood pressure, history of heart disease, workout log, insurance plan "
    "and genetic profile. It "
    "values every item as if those were unknown, whether or not they are on record, "
    "so an input listed as missing may be missing only here. "
    "The starting risk uses the lab results shown on the page."
)

# What an unanswered question looks like on the profile.
UNANSWERED: dict[str, bool | float | None] = {
    "genetic_profile": None,
    "systolic_bp": None,
    "egfr": None,
    "non_hdl": None,
    "has_vascular_disease": None,
    "has_hypertension": None,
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
    "labs",
    "latest_lab_date",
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


# Every field that a published file may have, each under the reason why it is public.
# A key of ``fields`` is where the fields are, or several such places joined by " | ".
# ``[]`` stands for the entries of a list, and a name like ``<item>`` for any name of
# that kind (``_KINDS_OF_NAMES``).
PUBLISHED_FIELDS_PATH = Path(__file__).with_name("data") / "published_fields.json"

OTHER_PRODUCT = "Other product "
_KINDS_OF_NAMES: dict[str, str] = {
    **dict.fromkeys(CATALOG, "<item>"),
    **{bundle.name: "<product>" for bundle in BUNDLES.values()},
    **{
        entry.exclusive_group: "<group>"
        for entry in CATALOG.values()
        if entry.exclusive_group
    },
    **{
        harm.id: "<harm>"
        for entry in CATALOG.values()
        for harm in [*entry.harm_effects, *entry.interaction_rules]
    },
    **{harm_id: "<harm>" for _, harm_id in SPEC_HARM_EVIDENCE},
    **dict.fromkeys(PUBLIC_HEALTH_UTILITY_WEIGHTS, "<weight>"),
    **dict.fromkeys(SLEEP_COMPONENT_UTILITY_WEIGHT_IDS, "<sleep part>"),
}


def published_fields() -> frozenset[str]:
    """The paths of the listed fields."""
    table = json.loads(PUBLISHED_FIELDS_PATH.read_text())["fields"]
    return frozenset(
        f"{place}.{name}" if place else name
        for places, reasons in table.items()
        for place in places.split(" | ")
        for names in reasons.values()
        for name in names
    )


def unknown_fields(left_out: Collection[str]) -> list[str]:
    """The fields of ``left_out`` that nobody has sorted into public or private yet."""
    table = json.loads(PUBLISHED_FIELDS_PATH.read_text())["never_published"]
    return sorted(set(left_out).difference(*table.values()))


def _listed_name(name: str) -> str:
    if name.isdigit():
        return "<number>"
    if name.startswith(OTHER_PRODUCT) and name.removeprefix(OTHER_PRODUCT).isdigit():
        return "<product>"
    return _KINDS_OF_NAMES.get(name, name)


def only_listed_fields(
    value: Any, fields: Collection[str], left_out: set[str], where: str = ""
) -> Any:
    """A JSON value put together from the listed fields.

    ``left_out`` gets the paths of the others, without a value and without what is
    inside them. Where a name could be a value, it becomes ``<other>`` there: if it
    isn't a plain field name, or if the place is a table by item, product or the like.
    """
    if isinstance(value, list):
        return [
            only_listed_fields(inner, fields, left_out, f"{where}[]") for inner in value
        ]
    if not isinstance(value, dict):
        return value
    listed = {}
    for name, inner in value.items():
        kind = _listed_name(name)
        path = f"{where}.{kind}" if where else kind
        if path in fields:
            listed[name] = only_listed_fields(inner, fields, left_out, path)
            continue
        if not name.isidentifier() or any(
            field.startswith(f"{where}.<") for field in fields
        ):
            path = f"{where}.<other>" if where else "<other>"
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


def check_profile(profile: Profile, sources: Mapping[str, Any]) -> None:
    for name, expected in sources["resolved"].items():
        if getattr(profile, name) != expected:
            raise UnsourcedOutputError(
                f"profile.{name} differs from its public source, so nothing was written"
            )


def check_published(text: str, markdown: str, sources: Mapping[str, Any]) -> None:
    """Raise unless a run and its report say only what is public about private inputs.

    ``text`` is all that the model gave, as JSON. The JSON file has its listed fields,
    and ``markdown`` is made from that file. An answer that the model used but the file
    leaves out is refused too, because the results rest on it. ``sources``
    (``public_sources.read_public_sources``) has the words about insurance and the price
    fields of each item for a run without any plan, the whole profile of a person who
    answered nothing, the ``CHECKED_BASELINE_PARTS``, and the items that the protocol
    file names. The error names the field and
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
        if name in ("genetic_rule_matches", "cost_overrides"):
            check(where, not value)
        if name == "hypertension_probability":
            check(where, value == sources["profile"][name])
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
    check(
        "the list of items with a product",
        baseline["supplying_products"].keys() <= set(sources["listed_items"]),
    )
    check("the list of parts in baseline", list(baseline) == sources["baseline_parts"])
    for name, part in sources["baseline"].items():
        check(f"baseline.{name}", baseline[name] == part)
