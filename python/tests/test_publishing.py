"""A published output is the same whatever the private inputs are.

``main`` writes to a public site's data folder by default. Unless
``publish_personal_inputs`` is set it runs without the declared routine, alcohol
intake, blood pressure and workout log, so nothing it writes can depend on them:
not a value, a text, a label, or which items are listed. All values here are
synthetic.
"""

import json
import shutil
import sqlite3
from dataclasses import fields, replace
from datetime import date, timedelta

import pytest

from optiqal import protocol_ground_up as pgu
from optiqal import publishing as pub
from optiqal.self_report import DeclaredDose, SelfReportedRoutine


def _answers(profile=None, **routine):
    """One set of private answers: profile fields and a declared routine."""
    return profile or {}, SelfReportedRoutine(**routine) if routine else None


# Every kind of answer to every question, one at a time, then all together.
ANSWERS = {
    **{
        f"intervals_{n}": _answers(intervals=DeclaredDose(sessions_per_week=n))
        for n in (0, 1, 2, 3)
    },
    "intervals_share": _answers(intervals=DeclaredDose(share_of_workouts=0.4)),
    "intervals_no_share": _answers(intervals=DeclaredDose(share_of_workouts=0)),
    "strength_0": _answers(strength=DeclaredDose(sessions_per_week=0)),
    "strength_5": _answers(
        strength=DeclaredDose(sessions_per_week=5, minutes_per_session=50)
    ),
    "alcohol_0": _answers(alcohol_drinks_per_week=0),
    "alcohol_21": _answers(alcohol_drinks_per_week=21),
    "alcohol_on_profile": _answers({"alcohol_drinks_per_week": 9.0}),
    "medication_yes": _answers(taking_bp_medication=True),
    "medication_no": _answers(taking_bp_medication=False),
    "medication_on_profile": _answers({"taking_bp_medication": True}),
    "diagnosis": _answers({"has_hypertension": True}),
    "probability_0": _answers({"hypertension_probability": 0.0}),
    "probability_guess": _answers({"hypertension_probability": 0.3}),
    "everything": _answers(
        {"has_hypertension": True, "alcohol_drinks_per_week": 11.0},
        strength=DeclaredDose(sessions_per_week=4),
        intervals=DeclaredDose(sessions_per_week=2),
        alcohol_drinks_per_week=4.0,
        taking_bp_medication=True,
    ),
}


def _context(answers, **changes):
    profile, routine = answers
    default = pgu.resolve_protocol_context(None)
    return replace(
        default,
        profile=replace(default.profile, **profile),
        self_reported_routine=routine,
        **changes,
    )


@pytest.fixture(scope="module")
def other_logs(tmp_path_factory):
    """The synthetic health.db with different private logs in it.

    High blood pressure and daily drinks are added and most workouts removed;
    the rest of the file is the same.
    """
    path = tmp_path_factory.mktemp("logs") / "other-logs.db"
    shutil.copy(pgu.resolve_protocol_context(None).health_db, path)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS metrics (date TEXT, key TEXT, value REAL, unit TEXT)"
    )
    conn.execute("DROP TABLE IF EXISTS nutrition")
    conn.execute("CREATE TABLE nutrition (date TEXT, alcohol_drinks REAL)")
    for offset in range(10):
        day = (date.today() - timedelta(days=offset)).isoformat()
        for key, value in (
            (pgu.BP_SYSTOLIC_KEYS[0], 151),
            (pgu.BP_DIASTOLIC_KEYS[0], 96),
        ):
            conn.execute(
                "INSERT INTO metrics (date, key, value, unit) VALUES (?, ?, ?, 'mmHg')",
                (day, key, value),
            )
        conn.execute("INSERT INTO nutrition VALUES (?, 2)", (day,))
    conn.execute("DELETE FROM workouts WHERE rowid % 5 != 0")
    conn.commit()
    conn.close()
    return path


def _loaded(context):
    """What a published run is computed from: its context and its baseline."""
    context = pub.without_private_inputs(context)
    return replace(context, health_db=None), pgu.load_baseline(context)


def test_the_private_inputs_are_off_by_default():
    context = pgu.resolve_protocol_context(None)
    assert context.publish_personal_inputs is False
    assert pub.UNANSWERED.keys() == set(pgu.RESOLVED_PROFILE_FIELDS)


@pytest.mark.parametrize("name", ANSWERS)
def test_a_published_run_starts_from_the_same_inputs_whatever_the_answer(
    name, other_logs
):
    """Everything after this point is computed from these two objects."""
    nothing = _loaded(_context(_answers()))
    assert _loaded(_context(ANSWERS[name])) == nothing
    assert _loaded(_context(ANSWERS[name], health_db=other_logs)) == nothing


def test_the_answers_and_logs_do_reach_a_private_run(other_logs):
    """The test above would pass on inputs that no run ever read."""
    plain = pgu.load_baseline(_context(_answers()))
    for name in ANSWERS:
        context = _context(ANSWERS[name])
        applied = pgu.apply_profile_inputs(context, pgu.load_baseline(context))
        assert (pgu.load_baseline(context), applied.profile) != (
            plain,
            pgu.apply_profile_inputs(_context(_answers()), plain).profile,
        ), name
    logs = pgu.load_baseline(_context(_answers(), health_db=other_logs))
    assert logs["profile_inputs"]["hypertension"]["status"] == "measured_hypertensive"
    assert logs["profile_inputs"]["alcohol"]["drinks_per_week"] == 14.0
    assert logs["exercise_90d"] != plain["exercise_90d"]


def _written(context, folder):
    """The text of the two files ``main`` writes."""
    folder.mkdir()
    out = folder / "out.json", folder / "out.md"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pgu, "N_SIMULATIONS", 64)
        patch.setattr(pgu.time, "perf_counter", lambda: 0.0)
        pgu.main(replace(context, output_json=out[0], output_md=out[1]))
    return tuple(path.read_text() for path in out)


@pytest.fixture(scope="module")
def nothing(tmp_path_factory):
    """What is published when nothing is answered and the logs are the plain ones."""
    return _written(_context(_answers()), tmp_path_factory.mktemp("out") / "nothing")


def test_a_published_run_says_what_it_leaves_out(nothing):
    payload = json.loads(nothing[0])
    assert payload["summary"]["private_inputs_note"] == pub.PRIVATE_INPUTS_NOTE
    assert f"- {pub.PRIVATE_INPUTS_NOTE}" in nothing[1]
    assert {
        "blood_pressure",
        "alcohol_intake",
        "strength_routine",
        "interval_routine",
        "workout_log",
    } <= set(payload["summary"]["needs_input"])
    assert nothing[1].count(pub.LOG_NOT_READ) >= 2


@pytest.mark.parametrize(
    "name, logs",
    [
        # One answer to each question, then the logs, then all of it at once.
        ("intervals_3", False),
        ("intervals_share", False),
        ("strength_5", False),
        ("alcohol_21", False),
        ("alcohol_on_profile", False),
        ("medication_yes", False),
        ("diagnosis", False),
        ("probability_0", False),
        ("nothing", True),
        ("everything", True),
    ],
)
def test_the_published_files_do_not_change_with_an_answer(
    tmp_path, nothing, other_logs, name, logs
):
    """End to end, byte for byte."""
    changes = {"health_db": other_logs, "publish_bp_readings": True} if logs else {}
    context = _context(ANSWERS.get(name) or _answers(), **changes)
    for wrote, reference in zip(_written(context, tmp_path / "out"), nothing):
        assert wrote.splitlines() == reference.splitlines()


def test_a_new_context_field_is_sorted_into_private_or_not():
    """A field added later has to be looked at before it can be published."""
    private = {"profile", "profile_resolution", "self_reported_routine"}
    private |= {"read_private_logs"}
    not_private = {
        "root",
        "protocol_json",
        "health_db",
        "output_json",
        "output_md",
        "home_sleep_study",
        "duration_construct",
        "device_pairing_mode",
        "offset_mode",
        "duration_burden_mode",
        "duration_threshold_prior",
        "breathing_mortality_gate_override",
        "overlap_mode",
        "overlap_order",
        "residual_mode",
        "harm_guard",
        "exercise_model",
        "insurance",
        "unknown_hypertension",
        "publish_bp_readings",
        "publish_hypnotic_log",
        "publish_personal_inputs",
        "alcohol_breathing",
        "flu_attack_rate",
    }
    assert {f.name for f in fields(pgu.ProtocolContext)} == private | not_private


@pytest.mark.parametrize("name", ["alcohol_0", "alcohol_21"])
def test_the_zolpidem_text_does_not_depend_on_declared_drinking(name):
    def text(answers):
        context = _context(answers)
        baseline = pgu.load_baseline(context)
        context = pgu.apply_profile_inputs(context, baseline)
        specs = pgu.build_additional_specs(baseline, context)
        return specs["zolpidem_sl_motn"].personalization

    assert text(ANSWERS[name]) == text(_answers())
