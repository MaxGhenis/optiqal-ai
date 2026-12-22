"""The protocol output leaves out a person's private answers by default.

``ProtocolContext.publish_personal_inputs`` gates the declared routine,
alcohol intake, blood-pressure status and medication, and the workout log's
weekly summary. All values here are synthetic.
"""

import copy
import json
import re
from dataclasses import replace

import pytest

from optiqal import protocol_ground_up as pgu
from optiqal import publishing as pub
from optiqal.preventive_items import ALCOHOL_STOP_ID, BP_CUFF_ID
from optiqal.self_report import DeclaredDose, SelfReportedRoutine

# Distinctive values, so finding one in the output means the output leaked it.
ROUTINE = SelfReportedRoutine(
    strength=DeclaredDose(sessions_per_week=1.375, minutes_per_session=37.5),
    intervals=DeclaredDose(share_of_workouts=0.4375),
    alcohol_drinks_per_week=4.625,
    taking_bp_medication=True,
)
LEAKS = ("1.375", "37.5", "0.4375", "4.625", "4.6 drinks", "on BP medication")


def _states(text, value):
    """Whether ``text`` holds ``value`` as a whole number or phrase."""
    return re.search(rf"(?<![\d.]){re.escape(value)}(?!\d)", text) is not None


# Every declared answer, alone and at a second value.
DECLARATIONS = {
    "strength": SelfReportedRoutine(strength=DeclaredDose(sessions_per_week=3)),
    "intervals": SelfReportedRoutine(intervals=DeclaredDose(sessions_per_week=2)),
    "no_alcohol": SelfReportedRoutine(alcohol_drinks_per_week=0),
    "alcohol": SelfReportedRoutine(alcohol_drinks_per_week=7),
    "no_bp_medication": SelfReportedRoutine(taking_bp_medication=False),
    "bp_medication": SelfReportedRoutine(taking_bp_medication=True),
}


def _specs(routine):
    context = replace(pgu.resolve_protocol_context(None), self_reported_routine=routine)
    baseline = pgu.load_baseline(context)
    context = pgu.apply_profile_inputs(context, baseline)
    specs = pgu.build_specs(baseline, context)
    specs.update(pgu.build_additional_specs(baseline, context))
    return specs


def test_the_gate_is_off_by_default():
    field = pgu.ProtocolContext.__dataclass_fields__["publish_personal_inputs"]
    assert field.default is False
    assert pgu.resolve_protocol_context(None).publish_personal_inputs is False


@pytest.mark.parametrize("name", DECLARATIONS)
def test_every_item_whose_words_change_with_an_answer_is_redacted(name):
    """Differential: only listed items may say anything about an answer."""
    before, after = _specs(None), _specs(DECLARATIONS[name])
    words = ("personalization", "rationale", "general_qol_lineage_note")
    changed = {
        item_id
        for item_id, spec in after.items()
        if any(getattr(spec, f) != getattr(before[item_id], f) for f in words)
        or spec.model_details != before[item_id].model_details
        or spec.input_status != before[item_id].input_status
    }
    assert changed, "the declared answer reaches no item text"
    assert changed <= (
        pub.ROUTINE_TEXT_ITEM_IDS | pub.BP_TEXT_ITEM_IDS | {ALCOHOL_STOP_ID}
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """One end-to-end run: the payload before redaction, and what was written."""
    out = tmp_path_factory.mktemp("publishing")
    captured = {}

    def capture(payload):
        captured["raw"] = copy.deepcopy(payload)
        redacted = pub.redact_personal_inputs(payload)
        captured["unmodified"] = payload == captured["raw"]
        return redacted

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pgu, "N_SIMULATIONS", 500)
        patch.setattr(pgu, "redact_personal_inputs", capture)
        pgu.main(
            replace(
                pgu.resolve_protocol_context(None),
                output_json=out / "out.json",
                output_md=out / "out.md",
                self_reported_routine=ROUTINE,
            )
        )
    captured["json"] = (out / "out.json").read_text()
    captured["md"] = (out / "out.md").read_text()
    return captured


def test_the_run_held_the_answers_and_the_output_does_not(runs):
    raw = json.dumps(runs["raw"])
    for leak in ("1.375", "37.5", "0.4375", "4.625", "on BP medication"):
        assert _states(raw, leak), f"{leak} never reached the payload"
    for leak in LEAKS:
        assert not _states(runs["json"], leak), leak
        assert not _states(runs["md"], leak), leak


def test_the_written_payload_marks_what_it_withholds(runs):
    payload = json.loads(runs["json"])
    baseline = payload["baseline"]
    for key in ("exercise_90d", "self_reported_routine", "exercise_doses"):
        assert baseline[key] == {"published": False}
    assert baseline["profile_inputs"] == {
        "hypertension": {"published": False, "needs_input": False},
        "alcohol": {"published": False, "needs_input": False},
    }
    for key in (
        "has_hypertension",
        "hypertension_probability",
        "taking_bp_medication",
        "alcohol_drinks_per_week",
    ):
        assert payload["profile"][key] is None
    items = {item["id"]: item for item in payload["items"]}
    raw_items = {item["id"]: item for item in runs["raw"]["items"]}
    assert set(items) == set(raw_items)
    for item_id in (pub.ROUTINE_TEXT_ITEM_IDS | pub.BP_TEXT_ITEM_IDS) & set(items):
        assert items[item_id]["personalization"] == pub.NOT_PUBLISHED_TEXT
        # The modeled values are published; only the words behind them are not.
        assert items[item_id]["total_qaly"] == raw_items[item_id]["total_qaly"]
    assert "- Blood pressure: status known or partly known, not published" in runs["md"]
    assert "- Alcohol intake: known, not published" in runs["md"]


def test_items_that_state_an_answer_are_left_out_of_every_section(runs):
    for held in (ALCOHOL_STOP_ID, BP_CUFF_ID):
        assert f'"{held}"' not in runs["json"]


def test_redaction_leaves_the_payload_it_was_given_alone(runs):
    assert runs["unmodified"] is True


def test_missing_inputs_stay_visible():
    specs = _specs(None)
    items = [{"id": ALCOHOL_STOP_ID}, {"id": BP_CUFF_ID}, {"id": "garlic_1200"}]
    assert specs[ALCOHOL_STOP_ID].input_status == "needs_input"
    assert pub.without_revealing_items(items, specs) == items
