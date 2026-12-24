"""Declared alcohol intake: self-report, then the nutrition log, then unknown.

An empty ``nutrition.alcohol_drinks`` log says nothing about drinking, so a
person's own statement has to be an input. It comes from the declared
self-report structure (``optiqal.self_report``, source ``"self_report"``),
which beats logged rows; with neither, or with only a few logged days, intake is
unknown and flagged. A declared 0 is no drinking, not unknown.

All data here is synthetic.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    apply_profile_inputs,
    load_baseline,
    needs_input_flags,
    render_profile_input_lines,
    resolve_alcohol_input,
    resolve_protocol_context,
)
from optiqal.self_report import (
    SELF_REPORT_ENV,
    DeclaredDose,
    SelfReportedRoutine,
    parse_self_report,
    self_reported_routine_from_env,
    self_reported_routine_from_payload,
)


def _profile(**changes) -> Profile:
    base = Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="active",
    )
    return replace(base, **changes)


@pytest.fixture
def db_with(tmp_path):
    """Copy the synthetic session DB with synthetic nutrition rows."""

    def build(alcohol_rows=(), routine=None):
        path = tmp_path / "health.sqlite"
        with (
            sqlite3.connect(resolve_protocol_context(None).health_db) as source,
            sqlite3.connect(path) as target,
        ):
            source.backup(target)
        with sqlite3.connect(path) as conn:
            conn.execute("DROP TABLE IF EXISTS nutrition")
            conn.execute(
                "CREATE TABLE nutrition (date TEXT PRIMARY KEY, "
                "calories REAL, alcohol_drinks REAL)"
            )
            conn.executemany(
                "INSERT INTO nutrition (date, alcohol_drinks) VALUES (?, ?)",
                alcohol_rows,
            )
        return replace(
            resolve_protocol_context(None),
            health_db=path,
            self_reported_routine=routine,
        )

    return build


def _daily(values):
    """One row a day, up to today."""
    return [
        ((date.today() - timedelta(days=offset)).isoformat(), value)
        for offset, value in enumerate(values)
    ]


ENOUGH = pgu.ALCOHOL_MIN_LOGGED_DAYS


# --- precedence: profile > self-report > logged > unknown -------------------


def test_a_declared_zero_is_an_answer(db_with):
    context = db_with(routine=SelfReportedRoutine(alcohol_drinks_per_week=0))
    baseline = load_baseline(context)
    alcohol = baseline["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "self_report"
    assert alcohol["source"] == "self_report"
    assert alcohol["drinks_per_week"] == 0.0
    assert alcohol["needs_input"] is False
    assert "alcohol_intake" not in needs_input_flags(baseline)

    profile = apply_profile_inputs(context, baseline).profile
    assert profile.alcohol_drinks_per_week == 0.0


def test_self_report_beats_logged_rows(db_with):
    context = db_with(
        alcohol_rows=_daily([2] * ENOUGH),
        routine=SelfReportedRoutine(alcohol_drinks_per_week=0),
    )
    alcohol = load_baseline(context)["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "self_report"
    assert alcohol["drinks_per_week"] == 0.0
    # The log is still reported, so a disagreement is visible.
    assert alcohol["logged_n_days"] == ENOUGH
    assert alcohol["logged_drinks_per_week"] == pytest.approx(14.0)


def test_logged_rows_beat_unknown_and_unknown_is_flagged(db_with):
    logged = load_baseline(db_with(alcohol_rows=_daily([1, 0, 0, 0, 0, 0, 0] * 2)))
    assert logged["profile_inputs"]["alcohol"]["status"] == "logged"
    assert logged["profile_inputs"]["alcohol"]["drinks_per_week"] == pytest.approx(1.0)
    assert "alcohol_intake" not in needs_input_flags(logged)

    unknown = load_baseline(db_with())
    alcohol = unknown["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "needs_input"
    assert alcohol["drinks_per_week"] is None
    assert alcohol["declared_input_env"] == SELF_REPORT_ENV
    assert "alcohol_intake" in needs_input_flags(unknown)


def test_a_few_logged_days_are_not_usual_intake(db_with):
    """One logged evening out read as seven of them a week."""
    few = load_baseline(db_with(alcohol_rows=_daily([6] * (ENOUGH - 1))))
    alcohol = few["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "needs_input" and alcohol["drinks_per_week"] is None
    assert alcohol["logged_n_days"] == ENOUGH - 1
    assert "alcohol_intake" in needs_input_flags(few)
    line = render_profile_input_lines(few["profile_inputs"])[1]
    assert (
        f"{ENOUGH - 1} logged days in the 90 to the last sleep night and since" in line
    )
    assert f"({ENOUGH} needed)" in line


def test_text_in_the_log_that_is_not_utf_8_is_left_out(db_with):
    """SQLite's own error for it would repeat the text."""
    context = db_with(alcohol_rows=_daily([1.0] * ENOUGH))
    with sqlite3.connect(context.health_db) as conn:
        conn.execute(
            "UPDATE nutrition SET alcohol_drinks = CAST(x'33ff' AS TEXT) "
            "WHERE date = (SELECT MAX(date) FROM nutrition)"
        )
    baseline = load_baseline(context)
    few = baseline["profile_inputs"]["alcohol"]
    assert (few["logged_n_days"], few["logged_n_unusable"]) == (ENOUGH - 1, 1)
    # An answer worked out again from the same baseline keeps the count.
    assert pgu.alcohol_input_for(baseline, context) == few


def test_a_routine_without_alcohol_leaves_alcohol_unknown(db_with):
    context = db_with(
        routine=SelfReportedRoutine(strength=DeclaredDose(sessions_per_week=3))
    )
    alcohol = load_baseline(context)["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "needs_input"
    assert alcohol["needs_input"] is True


def test_a_value_set_on_the_profile_wins_over_self_report_and_log():
    intake = {
        "n_days": 7,
        "drinks_per_week": 14.0,
        "source": "nutrition.alcohol_drinks",
    }
    on_profile = resolve_alcohol_input(_profile(alcohol_drinks_per_week=3.0), intake)
    assert on_profile["status"] == "profile"
    assert on_profile["drinks_per_week"] == 3.0
    declared = resolve_alcohol_input(
        _profile(alcohol_drinks_per_week=3.0),
        intake,
        SelfReportedRoutine(alcohol_drinks_per_week=0),
    )
    assert declared["status"] == "profile"
    assert declared["drinks_per_week"] == 3.0


@settings(max_examples=200, deadline=None)
@given(
    declared=st.floats(min_value=0.0, max_value=200.0),
    logged=st.one_of(st.none(), st.floats(min_value=0.0, max_value=200.0)),
    n_days=st.integers(min_value=0, max_value=90),
    on_profile=st.one_of(st.none(), st.floats(min_value=0.0, max_value=200.0)),
)
def test_the_first_answer_in_the_precedence_wins_and_is_never_flagged(
    declared, logged, n_days, on_profile
):
    intake = {"n_days": n_days, "drinks_per_week": logged, "source": "synthetic"}
    resolved = resolve_alcohol_input(
        _profile(alcohol_drinks_per_week=on_profile),
        intake,
        SelfReportedRoutine(alcohol_drinks_per_week=declared),
    )
    if on_profile is None:
        assert resolved["status"] == "self_report"
        assert resolved["drinks_per_week"] == declared
    else:
        assert resolved["status"] == "profile"
        assert resolved["drinks_per_week"] == on_profile
    assert resolved["needs_input"] is False
    assert resolved["logged_drinks_per_week"] == logged


# --- the declared structure ---------------------------------------------------


def test_parse_self_report_reads_inline_json_and_files(tmp_path):
    assert parse_self_report(None) is None
    assert parse_self_report("  ") is None
    inline = parse_self_report('{"alcohol_drinks_per_week": 0}')
    assert inline == SelfReportedRoutine(alcohol_drinks_per_week=0.0)
    assert inline.source == "self_report"

    path = tmp_path / "self-report.json"
    path.write_text(
        json.dumps({"alcohol_drinks_per_week": 2, "strength": {"sessions_per_week": 3}})
    )
    from_file = parse_self_report(f" {path}\n")
    assert from_file.alcohol_drinks_per_week == 2.0
    # The exercise model reads the routine keys; here they only have to parse.
    assert from_file.strength == DeclaredDose(sessions_per_week=3)
    assert self_reported_routine_from_payload(from_file.payload()) == from_file
    assert self_reported_routine_from_payload(None) is None


@pytest.mark.parametrize(
    "raw",
    [
        '{"alcohol_drinks_per_week": -1}',
        '{"alcohol_drinks_per_week": true}',
        '{"alcohol_drinks_per_week": "made-up"}',
        '{"alcohol_drinks_per_week": NaN}',
        '{"taking_bp_medication": 1}',
        '{"taking_bp_medication": "made-up"}',
        '{"hypertension_probability": 1.01}',
        '{"hypertension_probability": true}',
        '{"strength": "made-up"}',
        '{"strength": {}}',
        '{"strength": {"made-up": 1}}',
        '{"strength": {"share_of_workouts": 1.01}}',
        '{"intervals": {"sessions_per_week": "made-up"}}',
        '{"intervals": {"sessions_per_week": 1, "minutes_per_session": 0}}',
        '{"made-up": 0}',
        '{"source": "made-up"}',
        '{"taking_bp_medication": "made-up',
        "[0]",
        "made-up" * 100,
        "/nonexistent/made-up.json",
    ],
)
def test_a_malformed_answer_stops_the_run_and_is_not_repeated(raw, tmp_path):
    path = tmp_path / "self-report.json"
    path.write_text(raw)
    for source in (raw, str(path)):
        with pytest.raises(ValueError) as error:
            parse_self_report(source)
        assert "made-up" not in str(error.value)
        assert error.value.__context__ is None


def test_a_file_that_is_not_text_stops_the_run_and_is_not_repeated(tmp_path):
    path = tmp_path / "self-report.json"
    path.write_bytes(b"\xffmade-up")
    with pytest.raises(ValueError) as error:
        parse_self_report(str(path))
    assert error.value.args == (f"{SELF_REPORT_ENV} must hold one JSON object",)
    assert error.value.__context__ is None


def test_default_context_reads_the_environment(monkeypatch):
    monkeypatch.setenv(SELF_REPORT_ENV, '{"alcohol_drinks_per_week": 1.5}')
    assert self_reported_routine_from_env() == SelfReportedRoutine(
        alcohol_drinks_per_week=1.5
    )
    # Read on each call, so it does not matter when the module was imported.
    context = pgu.resolve_protocol_context(None)
    assert context.self_reported_routine == self_reported_routine_from_env()
    assert pgu.DEFAULT_PROTOCOL_CONTEXT.self_reported_routine is None
    monkeypatch.delenv(SELF_REPORT_ENV)
    assert self_reported_routine_from_env() is None
    assert pgu.resolve_protocol_context(None).self_reported_routine is None


def test_routine_is_hashable_and_frozen():
    routine = SelfReportedRoutine(
        alcohol_drinks_per_week=0, strength=DeclaredDose(sessions_per_week=1)
    )
    hash(routine)
    with pytest.raises(FrozenInstanceError):
        routine.strength.sessions_per_week = 2  # type: ignore[misc]


# --- output ---------------------------------------------------------------


def test_markdown_shows_the_declared_value_not_needs_input(db_with):
    declared = load_baseline(
        db_with(routine=SelfReportedRoutine(alcohol_drinks_per_week=0))
    )
    lines = render_profile_input_lines(declared["profile_inputs"])
    alcohol_line = next(line for line in lines if line.startswith("- Alcohol"))
    assert "0.0 drinks/week (self report)" in alcohol_line
    assert "needs input" not in alcohol_line

    unknown = load_baseline(db_with())
    lines = render_profile_input_lines(unknown["profile_inputs"])
    alcohol_line = next(line for line in lines if line.startswith("- Alcohol"))
    assert "**needs input**" in alcohol_line
