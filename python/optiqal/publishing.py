"""What the protocol output may say about a person's private inputs.

The protocol run writes its output to a public site's data folder by default.
The declared routine (strength, intervals), alcohol intake, blood-pressure
status and medication, and the workout log's weekly summary feed the model, but
their values are not for the page. ``ProtocolContext.publish_personal_inputs``
(off by default) decides: when it is off, :func:`without_revealing_items` leaves
out items whose presence or status states an answer, before anything is valued,
and :func:`redact_personal_inputs` removes the answers and the text built from
them from the finished payload.

The gate covers stated answers, not inference: an item's modeled value still
depends on the inputs, so a reader could infer some of them from it.
The hypnotic dose log keeps its own switch (``publish_hypnotic_log``), and
blood-pressure readings need ``publish_bp_readings`` as well as this one.
"""

from __future__ import annotations

from typing import Any

from .preventive_items import ALCOHOL_STOP_ID, BP_CUFF_ID

NOT_PUBLISHED: dict[str, Any] = {"published": False}
NOT_PUBLISHED_TEXT = (
    "Personalized from declared or logged inputs that this output does not publish."
)

# Said whenever the gate is closed, whether or not anything was left out: a note
# that appeared only then would itself give the answer away.
PRIVATE_INPUTS_NOTE = (
    "Private inputs are not published. An item that would state a private answer "
    "is left out of this output, including the current stack and its totals."
)

# Items whose text or model details quote the workout log or declared routine.
ROUTINE_TEXT_ITEM_IDS = frozenset(
    {
        "hiit_1x_week",
        "hiit_2x_week",
        "hiit_3x_week",
        "tempo_run_1x_week",
        "zone2_cardio_2x_week",
        "strength_maintenance",
        "traditional_sauna_4x_week",
    }
)
# Items whose text or model details quote blood-pressure status or medication.
BP_TEXT_ITEM_IDS = frozenset({"garlic_1200", "semaglutide", BP_CUFF_ID})

_BP_READING_FIELDS = ("mean_systolic", "mean_diastolic", "first_date", "last_date")
# Each is a direct function of the declared or logged weekly dose.
_ROUTINE_DERIVED_FIELDS = ("strength_headroom", "zone2_headroom")
_PRIVATE_PROFILE_FIELDS = (
    "has_hypertension",
    "hypertension_probability",
    "taking_bp_medication",
    "alcohol_drinks_per_week",
)


def without_revealing_items(
    protocol_items: list[dict[str, Any]], specs: dict[str, Any]
) -> list[dict[str, Any]]:
    """Drop items whose presence or input status states a private answer.

    A known alcohol intake shows as a "stop drinking" item that either applies
    or does not, and a blood-pressure cuff that does not apply says the status
    is known. While the input is missing, both items stay and ask for it.
    """

    def reveals(item_id: str) -> bool:
        spec = specs.get(item_id)
        if spec is None:
            return False
        if item_id == ALCOHOL_STOP_ID:
            return spec.input_status != "needs_input"
        return item_id == BP_CUFF_ID and spec.input_status == "not_applicable"

    return [item for item in protocol_items if not reveals(str(item["id"]))]


def _bp_answer_known(hypertension: dict[str, Any]) -> bool:
    return (
        hypertension.get("status") != "unknown"
        or hypertension.get("taking_bp_medication") is not None
    )


def redact_personal_inputs(payload: dict[str, Any]) -> dict[str, Any]:
    """A copy of the output payload without the private answers.

    Only known answers are replaced: an input the model lacks stays visible as
    missing, because that is what tells the reader the value is an assumption.
    The input payload is not modified.
    """
    baseline = dict(payload["baseline"])
    exercise = baseline.get("exercise_90d") or {}
    routine_known = bool(exercise.get("known")) or (
        baseline.get("self_reported_routine") is not None
    )
    for key in ("exercise_90d", "self_reported_routine"):
        if baseline.get(key) is not None:
            baseline[key] = dict(NOT_PUBLISHED)
    if baseline.get("exercise_doses") is not None:
        baseline["exercise_doses"] = {
            **NOT_PUBLISHED,
            "needs_input": list(baseline["exercise_doses"].get("needs_input") or []),
        }
    if routine_known and "derived" in baseline:
        baseline["derived"] = {
            key: value
            for key, value in baseline["derived"].items()
            if key not in _ROUTINE_DERIVED_FIELDS
        }

    inputs = dict(baseline.get("profile_inputs") or {})
    bp_known = _bp_answer_known(inputs.get("hypertension") or {"status": "unknown"})
    if bp_known:
        inputs["hypertension"] = {
            **NOT_PUBLISHED,
            "needs_input": inputs["hypertension"]["needs_input"],
        }
    elif (inputs.get("hypertension") or {}).get("readings"):
        # Too few readings to settle the status are still readings.
        readings = inputs["hypertension"]["readings"]
        inputs["hypertension"] = {
            **inputs["hypertension"],
            "readings": {
                **{k: v for k, v in readings.items() if k not in _BP_READING_FIELDS},
                "published": False,
            },
        }
    alcohol = inputs.get("alcohol")
    if alcohol and not alcohol["needs_input"]:
        inputs["alcohol"] = {**NOT_PUBLISHED, "needs_input": False}
    if "profile_inputs" in baseline:
        baseline["profile_inputs"] = inputs

    private_text = (ROUTINE_TEXT_ITEM_IDS if routine_known else frozenset()) | (
        BP_TEXT_ITEM_IDS if bp_known else frozenset()
    )
    return {
        **payload,
        "profile": {
            key: None if key in _PRIVATE_PROFILE_FIELDS else value
            for key, value in payload["profile"].items()
        },
        "baseline": baseline,
        "items": [
            _redact_item(item) if item["id"] in private_text else item
            for item in payload["items"]
        ],
    }


def _redact_item(item: dict[str, Any]) -> dict[str, Any]:
    redacted = {**item, "personalization": NOT_PUBLISHED_TEXT}
    assumptions = item.get("assumptions") or {}
    if "model_details" in assumptions:
        redacted["assumptions"] = {
            **assumptions,
            "model_details": dict(NOT_PUBLISHED),
        }
    return redacted
