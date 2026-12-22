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
    for key in ("exercise_90d", "self_reported_routine"):
        assert baseline[key] == {"published": False}
    assert baseline["exercise_doses"] == {"published": False, "needs_input": []}
    for key in ("strength_headroom", "zone2_headroom"):
        assert key in runs["raw"]["baseline"]["derived"]
        assert key not in baseline["derived"]
    assert baseline["profile_inputs"] == {
        "hypertension": {"published": False},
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
    assert "- Blood pressure: answered or measured, not published" in runs["md"]
    assert "- Alcohol intake: known, not published" in runs["md"]
    assert payload["summary"]["private_inputs_note"] == pub.PRIVATE_INPUTS_NOTE
    assert f"- {pub.PRIVATE_INPUTS_NOTE}" in runs["md"]


def test_items_that_state_an_answer_are_left_out_of_every_section(runs):
    for held in (ALCOHOL_STOP_ID, BP_CUFF_ID):
        assert f'"{held}"' not in runs["json"]


def test_redaction_leaves_the_payload_it_was_given_alone(runs):
    assert runs["unmodified"] is True


def test_missing_inputs_stay_visible():
    context = replace(pgu.resolve_protocol_context(None), self_reported_routine=None)
    items = [{"id": ALCOHOL_STOP_ID}, {"id": BP_CUFF_ID}, {"id": "garlic_1200"}]
    assert _specs(None)[ALCOHOL_STOP_ID].input_status == "needs_input"
    baseline = pgu.load_baseline(context)
    assert pub.without_revealing_items(items, baseline) == items
    written = pub.redact_personal_inputs(_payload(context))
    flags = written["summary"]["needs_input"]
    assert {"blood_pressure", "alcohol_intake", "strength_routine"} <= set(flags)


def _payload(context):
    baseline = pgu.load_baseline(context)
    return {
        "baseline": baseline,
        "profile": pgu.profile_payload(context.profile),
        "summary": {"needs_input": pgu.needs_input_flags(baseline)},
        "items": [],
    }


def _written(changes, routine=None, readings=None):
    """Everything the gate lets out for one set of answers, except values.

    Modeled numbers depend on the answers by design (see ``publishing``), so
    this holds the ids, the texts, the flags and the input lines.
    """
    default = pgu.resolve_protocol_context(None)
    context = replace(
        default,
        profile=replace(default.profile, **changes),
        self_reported_routine=routine,
    )
    with pytest.MonkeyPatch.context() as patch:
        if readings is not None:
            patch.setattr(pgu, "read_blood_pressure", lambda conn: dict(readings))
        payload = _payload(context)
    baseline = payload["baseline"]
    context = pgu.apply_profile_inputs(context, baseline)
    specs = pgu.build_specs(baseline, context)
    specs.update(pgu.build_additional_specs(baseline, context))
    listed = pub.without_revealing_items([{"id": i} for i in sorted(specs)], baseline)
    payload["items"] = [
        {
            "id": item["id"],
            "personalization": specs[item["id"]].personalization,
            "input_status": specs[item["id"]].input_status,
            "missing_inputs": specs[item["id"]].missing_inputs,
            "assumptions": {"model_details": specs[item["id"]].model_details or {}},
        }
        for item in listed
    ]
    written = pub.redact_personal_inputs(payload)
    lines = pgu.render_profile_input_lines(written["baseline"]["profile_inputs"])
    return written, lines


def _days(systolic, diastolic):
    return {
        "n_days": 7,
        "n_systolic_days": 7,
        "n_diastolic_days": 7,
        "mean_systolic": systolic,
        "mean_diastolic": diastolic,
        "first_date": "2001-02-03",
        "last_date": "2001-02-09",
        "source": "synthetic",
    }


def _bp(value=None):
    """A self-report with or without a medication answer.

    Every blood-pressure case has one, so that having filled in a self-report
    at all is not what tells two answers apart.
    """
    return SelfReportedRoutine(taking_bp_medication=value, alcohol_drinks_per_week=2)


SAME_WHATEVER_THE_ANSWER = {
    "blood_pressure": [
        ({"taking_bp_medication": False}, _bp(), None),
        ({"taking_bp_medication": True}, _bp(), None),
        ({}, _bp(False), None),
        ({}, _bp(True), None),
        ({"has_hypertension": True}, _bp(), None),
        ({"hypertension_probability": 0.0}, _bp(), None),
        ({"hypertension_probability": 0.3}, _bp(), None),
        ({"hypertension_probability": 1.0}, _bp(), None),
        ({"hypertension_probability": 0.3}, _bp(False), None),
        ({}, _bp(), _days(112.0, 71.0)),
        ({}, _bp(), _days(151.0, 96.0)),
        ({}, _bp(False), _days(112.0, 71.0)),
    ],
    "alcohol": [
        ({}, SelfReportedRoutine(alcohol_drinks_per_week=drinks), None)
        for drinks in (0, 0.5, 4, 21)
    ],
    "strength": [
        ({}, SelfReportedRoutine(strength=DeclaredDose(**dose)), None)
        for dose in (
            {"sessions_per_week": 0},
            {"sessions_per_week": 5, "minutes_per_session": 50},
            {"share_of_workouts": 0},
            {"share_of_workouts": 0.6},
        )
    ],
    "intervals": [
        ({}, SelfReportedRoutine(intervals=DeclaredDose(**dose)), None)
        for dose in (
            {"sessions_per_week": 0},
            {"sessions_per_week": 3},
            {"share_of_workouts": 0},
            {"share_of_workouts": 0.6},
        )
    ],
}


@pytest.mark.parametrize("log", ["with_workout_log", "without_workout_log"])
@pytest.mark.parametrize("question", SAME_WHATEVER_THE_ANSWER)
def test_the_output_shows_that_a_question_was_answered_never_how(
    question, log, monkeypatch
):
    if log == "without_workout_log":
        empty = pgu.ex.unknown_exercise_baseline("no synthetic log")
        monkeypatch.setattr(pgu.ex, "load_exercise_baseline", lambda *a, **k: empty)
    unanswered = _written({})
    first, *others = (
        _written(*answer) for answer in SAME_WHATEVER_THE_ANSWER[question]
    )
    for other in others:
        assert other == first
    assert first != unanswered


def test_too_few_readings_to_classify_are_still_private(monkeypatch):
    """An unknown status keeps its flag but not the readings behind it."""
    readings = {
        "n_days": 1,
        "n_systolic_days": 1,
        "n_diastolic_days": 1,
        "mean_systolic": 141.5,
        "mean_diastolic": 88.5,
        "first_date": "2001-02-03",
        "last_date": "2001-02-03",
        "source": "synthetic",
    }
    monkeypatch.setattr(pgu, "read_blood_pressure", lambda conn: dict(readings))
    context = replace(pgu.resolve_protocol_context(None), publish_bp_readings=True)
    # The readings switch alone publishes nothing: it needs the personal one too.
    loaded = pgu.load_baseline(context)["profile_inputs"]["hypertension"]
    assert loaded["status"] == "unknown"
    assert "mean_systolic" not in loaded["readings"]
    # Nor does a payload built with them survive the gate.
    both = replace(context, publish_personal_inputs=True)
    payload = _payload(both)
    raw = payload["baseline"]["profile_inputs"]["hypertension"]["readings"]
    assert raw["mean_systolic"] == 141.5
    written = pub.redact_personal_inputs(payload)
    block = written["baseline"]["profile_inputs"]["hypertension"]
    assert block["needs_input"] is True
    assert block["readings"]["n_days"] == 1
    for leak in ("141.5", "88.5", "2001-02-03"):
        assert leak not in json.dumps(written)


def test_the_missing_routine_is_flagged_through_the_gate():
    payload = _payload(pgu.resolve_protocol_context(None))
    flags = pgu.needs_input_flags(payload["baseline"])
    assert {"strength_routine", "interval_routine"} <= set(flags)
    doses = pub.redact_personal_inputs(payload)["baseline"]["exercise_doses"]
    assert doses["published"] is False
    assert doses["needs_input"] == ["strength", "interval"]


@pytest.mark.parametrize("name", ["no_alcohol", "alcohol"])
def test_the_zolpidem_text_does_not_depend_on_declared_drinking(name):
    before, after = _specs(None), _specs(DECLARATIONS[name])
    assert (
        before["zolpidem_sl_motn"].personalization
        == after["zolpidem_sl_motn"].personalization
    )
