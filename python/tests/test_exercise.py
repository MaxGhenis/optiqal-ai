"""Exercise baseline, declared routine, sourced mortality legs and the switch.

Everything here runs on synthetic data: the conftest health DB (its
``workouts`` table is a synthetic weekly pattern), rows built in the test and
synthetic declared routines. No person's routine appears here.
"""

from __future__ import annotations

import functools
import json
import math
import os
import shutil
import sqlite3
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.analyzer as analyzer_module
import optiqal.protocol_ground_up as pg
from optiqal import exercise as ex
from optiqal import self_report as sr
from optiqal.analyzer import AnalysisConfig, Decision
from optiqal.catalog import (
    CATALOG,
    GENERIC_STRENGTH_HR,
    STUDY_IDS_BY_ID,
    legacy_exercise_catalog_entries,
    simulate_catalog,
)
from optiqal.confounding import CATEGORY_PRIORS, INTERVENTION_PRIORS
from optiqal.evidence import load_studies
from optiqal.profile import Profile
from optiqal.qol_annotations import GENERAL_QOL_EVIDENCE

PROPERTY = settings(max_examples=150, deadline=None, derandomize=True, database=None)
SLOW_PROPERTY = settings(
    max_examples=20, deadline=None, derandomize=True, database=None
)

EXERCISE_IDS = pg.EXERCISE_ITEM_IDS
CARDIO_IDS = ("hiit_1x_week", "hiit_2x_week", "hiit_3x_week", "tempo_run_1x_week")
ANCHOR = "2026-06-30"
WEEKS = (ex.WORKOUT_WINDOW_DAYS + 1) / 7.0

# Synthetic declared routines (never a real person's).
EVERY_WORKOUT_LIFTING = sr.SelfReportedRoutine(
    strength=sr.DeclaredDose(share_of_workouts=1.0),
    intervals=sr.DeclaredDose(share_of_workouts=1.0),
    alcohol_drinks_per_week=2.0,
)
LOW_ROUTINE = sr.SelfReportedRoutine(
    strength=sr.DeclaredDose(sessions_per_week=0.5, minutes_per_session=20.0),
    intervals=sr.DeclaredDose(sessions_per_week=0.0),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _context(**changes) -> pg.ProtocolContext:
    return replace(pg.resolve_protocol_context(None), **changes)


@functools.lru_cache(maxsize=None)
def _baseline_for(routine: sr.SelfReportedRoutine | None) -> dict:
    return pg.load_baseline(_context(self_reported_routine=routine))


def _fixture_baseline() -> dict:
    return _baseline_for(None)


def _workouts_db(path, rows, *, with_table: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    if with_table:
        conn.execute(
            "CREATE TABLE workouts (date TEXT, start_time TEXT, activity TEXT, "
            "duration_min REAL, calories REAL, avg_hr REAL, max_hr REAL, "
            "source TEXT, notes TEXT)"
        )
        for day, activity, minutes in rows:
            conn.execute(
                "INSERT INTO workouts (date, start_time, activity, duration_min, "
                "source) VALUES (?, ?, ?, ?, 'synthetic')",
                (day, f"{day}T07:00:00", activity, minutes),
            )
        conn.commit()
    return conn


def _db_without_workouts(tmp_path) -> str:
    target = tmp_path / "no-workouts.sqlite"
    shutil.copyfile(os.environ["OPTIQAL_HEALTH_DB"], target)
    conn = sqlite3.connect(target)
    conn.execute("DROP TABLE workouts")
    conn.commit()
    conn.close()
    return str(target)


def _log(sessions: int, label: str = "running", minutes: float = 30.0):
    return ex.summarize_workouts([(label, minutes)] * sessions, anchor_date=ANCHOR)


def _aerobic_only(minutes_per_week: float, sessions: int = 13) -> ex.ExerciseBaseline:
    per_session = minutes_per_week * WEEKS / sessions
    return ex.summarize_workouts(
        [("walking", per_session)] * sessions, anchor_date=ANCHOR
    )


def _declared_strength(minutes_per_week: float, sessions: float = 2.0):
    per_session = minutes_per_week / sessions
    dose = (
        sr.DeclaredDose(sessions_per_week=0.0)
        if per_session <= 0
        else sr.DeclaredDose(
            sessions_per_week=sessions, minutes_per_session=per_session
        )
    )
    routine = sr.SelfReportedRoutine(strength=dose)
    return ex.resolve_strength_dose(routine, _log(13))


def _all_text(specs: dict) -> list[str]:
    return [
        text
        for item_id in (*EXERCISE_IDS, "traditional_sauna_4x_week")
        for text in (specs[item_id].personalization, specs[item_id].rationale)
        if text
    ]


label_strategy = st.sampled_from(
    [*ex.WORKOUT_LABELS, "Weight Lifting", "kayaking", "", None]
)
row_strategy = st.tuples(
    label_strategy,
    st.none() | st.just(math.nan) | st.floats(-10, 400),
)
dose_strategy = st.one_of(
    st.builds(
        sr.DeclaredDose,
        sessions_per_week=st.floats(0, 14),
        minutes_per_session=st.none() | st.floats(1, 120),
    ),
    st.builds(
        sr.DeclaredDose,
        share_of_workouts=st.floats(0, 1),
        minutes_per_session=st.none() | st.floats(1, 120),
    ),
)
routine_strategy = st.none() | st.builds(
    sr.SelfReportedRoutine,
    strength=st.none() | dose_strategy,
    intervals=st.none() | dose_strategy,
    alcohol_drinks_per_week=st.none() | st.floats(0, 40),
)


# ---------------------------------------------------------------------------
# Declared routine input
# ---------------------------------------------------------------------------
def test_self_report_parses_inline_json_and_files(tmp_path):
    data = {
        "strength": {"share_of_workouts": 1.0},
        "intervals": {"sessions_per_week": 2, "minutes_per_session": 15},
        "alcohol_drinks_per_week": 0,
    }
    inline = sr.parse_self_report(json.dumps(data))
    path = tmp_path / "routine.json"
    path.write_text(json.dumps(data))
    from_file = sr.parse_self_report(str(path))
    assert inline == from_file
    assert inline.source == "self_report"
    assert inline.strength == sr.DeclaredDose(share_of_workouts=1.0)
    assert inline.intervals.sessions_per_week == 2.0
    assert inline.alcohol_drinks_per_week == 0.0
    assert sr.parse_self_report(None) is None
    assert sr.parse_self_report("  ") is None


@pytest.mark.parametrize(
    "raw",
    [
        '{"strength": {"sessions_per_week": 2, "share_of_workouts": 1}}',
        '{"strength": {}}',
        '{"strength": {"share_of_workouts": 1.5}}',
        '{"strength": {"sessions_per_week": -1}}',
        '{"strength": {"sessions_per_week": true}}',
        '{"strength": {"sessions_per_week": 2, "minutes_per_session": 0}}',
        '{"lifting": {"sessions_per_week": 2}}',
        '{"source": "wearable"}',
        '{"alcohol_drinks_per_week": "none"}',
        "[1, 2]",
        "/nonexistent/routine.json",
    ],
)
def test_malformed_self_report_raises(raw):
    with pytest.raises(ValueError):
        sr.parse_self_report(raw)


def test_default_context_reads_the_env_var_and_tests_clear_it(monkeypatch):
    # conftest clears OPTIQAL_SELF_REPORT, so the default declares nothing.
    assert pg.DEFAULT_PROTOCOL_CONTEXT.self_reported_routine is None
    monkeypatch.setenv(sr.SELF_REPORT_ENV, '{"strength": {"sessions_per_week": 3}}')
    routine = sr.self_reported_routine_from_env()
    assert routine.strength.sessions_per_week == 3.0
    assert routine.intervals is None


@PROPERTY
@given(routine=routine_strategy)
def test_self_report_payload_roundtrips(routine):
    payload = None if routine is None else routine.payload()
    assert sr.self_reported_routine_from_payload(payload) == routine
    if routine is not None:
        assert sr.parse_self_report(json.dumps(payload)) == routine


# ---------------------------------------------------------------------------
# Label table and window (aerobic volume only)
# ---------------------------------------------------------------------------
def test_label_table_covers_every_fixture_label():
    """Every label in the synthetic log is mapped explicitly, none by fallback."""
    conn = sqlite3.connect(os.environ["OPTIQAL_HEALTH_DB"])
    labels = {row[0] for row in conn.execute("SELECT DISTINCT activity FROM workouts")}
    conn.close()
    assert labels
    assert {ex.normalize_label(label) for label in labels} <= set(ex.WORKOUT_LABELS)


def test_label_table_examples():
    assert ex.label_for("weightlifting") == ex.WorkoutLabel("labelled_lifting", None)
    assert ex.label_for("Weight Lifting").kind == "labelled_lifting"
    assert ex.label_for("running") == ex.WorkoutLabel("interval_capable", "vigorous")
    assert ex.label_for("rowing").aerobic == "moderate"
    assert ex.label_for("walking").kind == "easy_aerobic"
    assert ex.label_for("hiking_rucking").kind == "easy_aerobic"
    assert ex.label_for("yoga") == ex.WorkoutLabel("mobility", None)
    assert ex.label_for("activity") == ex.UNTYPED_LABEL
    assert ex.label_for("kayaking") == ex.UNTYPED_LABEL


def test_unknown_label_is_carried_as_untyped_range():
    baseline = ex.summarize_workouts([("kayaking", 60.0)], anchor_date=ANCHOR)
    assert baseline.known
    assert baseline.unmapped_labels == ("kayaking",)
    assert baseline.easy_minutes_range == pytest.approx((0.0, 60.0 / WEEKS))
    assert baseline.aerobic_equivalent_minutes_range == pytest.approx(
        (0.0, 60.0 / WEEKS)
    )


def test_running_gets_vigorous_guideline_credit():
    baseline = ex.summarize_workouts([("running", 30.0)], anchor_date=ANCHOR)
    low, high = baseline.aerobic_equivalent_minutes_range
    assert low == high == pytest.approx(60.0 / WEEKS)


def test_workout_window_is_inclusive_and_anchored(tmp_path):
    anchor = date.fromisoformat(ANCHOR)
    rows = [
        (anchor.isoformat(), "running", 30.0),
        ((anchor - timedelta(days=90)).isoformat(), "walking", 30.0),
        ((anchor - timedelta(days=91)).isoformat(), "weightlifting", 30.0),
        ((anchor + timedelta(days=1)).isoformat(), "weightlifting", 30.0),
    ]
    conn = _workouts_db(tmp_path / "w.sqlite", rows)
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert baseline.known
    assert baseline.total_sessions == 2
    assert baseline.sessions_per_week["labelled_lifting"] == 0.0
    assert baseline.workout_sessions_per_week == pytest.approx(2 / WEEKS)


def test_fixture_baseline_reads_the_window_ending_at_the_sleep_anchor():
    baseline = _fixture_baseline()
    payload = baseline["exercise_90d"]
    assert payload["known"] is True
    assert payload["anchor_date"] == baseline["window_anchor_date"]
    conn = sqlite3.connect(os.environ["OPTIQAL_HEALTH_DB"])
    dates = [
        date.fromisoformat(row[0]) for row in conn.execute("SELECT date FROM workouts")
    ]
    conn.close()
    anchor = date.fromisoformat(payload["anchor_date"])
    in_window = [d for d in dates if anchor - timedelta(days=90) <= d <= anchor]
    assert 0 < len(in_window) < len(dates)
    assert payload["total_sessions"] == len(in_window)
    assert baseline["derived"]["exercise_baseline_known"] is True


def test_empty_window_is_unknown_not_zero(tmp_path):
    conn = _workouts_db(tmp_path / "w.sqlite", [("2020-01-01", "running", 30.0)])
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert not baseline.known
    assert "no workouts" in baseline.reason
    assert baseline.workout_sessions_per_week is None


def test_missing_table_is_unknown(tmp_path):
    conn = _workouts_db(tmp_path / "w.sqlite", [], with_table=False)
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert not baseline.known
    assert "no workouts table" in baseline.reason


@PROPERTY
@given(rows=st.lists(row_strategy, max_size=40), lift=st.floats(0, 120))
def test_summary_ranges_are_ordered_and_roundtrip(rows, lift):
    baseline = ex.summarize_workouts(
        rows, anchor_date=ANCHOR, lift_minutes_per_running_session=lift
    )
    if not rows:
        assert not baseline.known
        return
    for low, high in (
        baseline.easy_minutes_range,
        baseline.aerobic_equivalent_minutes_range,
    ):
        assert 0.0 <= low <= high
    assert sum(baseline.sessions_per_week.values()) * WEEKS == pytest.approx(len(rows))
    payload = baseline.payload()
    assert ex.exercise_baseline_from_payload(payload).payload() == payload


@PROPERTY
@given(rows=st.lists(row_strategy, min_size=1, max_size=30), extra=st.floats(0, 200))
def test_an_untyped_session_widens_only_the_upper_ends(rows, extra):
    before = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    after = ex.summarize_workouts([*rows, ("activity", extra)], anchor_date=ANCHOR)
    for name in ("easy_minutes_range", "aerobic_equivalent_minutes_range"):
        low_before, high_before = getattr(before, name)
        low_after, high_after = getattr(after, name)
        assert low_after == pytest.approx(low_before)
        assert high_after >= high_before - 1e-12


@PROPERTY
@given(
    rows=st.lists(row_strategy, min_size=1, max_size=30),
    a=st.floats(0, 120),
    b=st.floats(0, 120),
)
def test_lift_caveat_lowers_only_the_low_aerobic_end(rows, a, b):
    """Declared lifting inside running sessions never raises aerobic credit."""
    small, large = sorted((a, b))
    none = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    less = ex.summarize_workouts(
        rows, anchor_date=ANCHOR, lift_minutes_per_running_session=small
    )
    more = ex.summarize_workouts(
        rows, anchor_date=ANCHOR, lift_minutes_per_running_session=large
    )
    assert (
        more.aerobic_equivalent_minutes_range[0]
        <= less.aerobic_equivalent_minutes_range[0] + 1e-9
        <= none.aerobic_equivalent_minutes_range[0] + 2e-9
    )
    assert (
        more.aerobic_equivalent_minutes_range[1]
        == less.aerobic_equivalent_minutes_range[1]
        == none.aerobic_equivalent_minutes_range[1]
    )
    assert more.easy_minutes_range == none.easy_minutes_range


def test_every_workout_lifting_removes_its_minutes_from_running_credit(tmp_path):
    anchor = date.fromisoformat(ANCHOR)
    rows = [
        ((anchor - timedelta(days=d)).isoformat(), "running", 60.0) for d in range(13)
    ]
    conn = _workouts_db(tmp_path / "w.sqlite", rows)
    plain = ex.load_exercise_baseline(conn, ANCHOR)
    lifted = ex.load_exercise_baseline(conn, ANCHOR, EVERY_WORKOUT_LIFTING)
    conn.close()
    lift = ex.STRENGTH_DEFAULT_MINUTES_PER_SESSION
    assert lifted.lift_minutes_per_running_session == lift
    assert plain.aerobic_equivalent_minutes_range == pytest.approx(
        (2 * 60 * 13 / WEEKS, 2 * 60 * 13 / WEEKS)
    )
    assert lifted.aerobic_equivalent_minutes_range == pytest.approx(
        (2 * (60 - lift) * 13 / WEEKS, 2 * 60 * 13 / WEEKS)
    )


# ---------------------------------------------------------------------------
# Strength: declared routine only
# ---------------------------------------------------------------------------
@PROPERTY
@given(
    rows=st.lists(row_strategy, min_size=1, max_size=30),
    relabel=st.lists(label_strategy, min_size=30, max_size=30),
    routine=routine_strategy,
)
def test_workout_labels_never_move_the_strength_or_interval_leg(rows, relabel, routine):
    """Changing only workout labels leaves strength and interval doses unchanged."""
    original = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    relabelled = ex.summarize_workouts(
        [(relabel[i], duration) for i, (_, duration) in enumerate(rows)],
        anchor_date=ANCHOR,
    )
    for resolve in (ex.resolve_strength_dose, ex.resolve_interval_dose):
        assert resolve(routine, original) == resolve(routine, relabelled)
    before = ex.resolve_strength_dose(routine, original)
    after = ex.resolve_strength_dose(routine, relabelled)
    assert ex.strength_observed_hr(before) == ex.strength_observed_hr(after)
    assert ex.strength_headroom(before) == ex.strength_headroom(after)
    for item_id in CARDIO_IDS:
        current_before = ex.interval_current_sessions(
            ex.resolve_interval_dose(routine, original)
        )
        current_after = ex.interval_current_sessions(
            ex.resolve_interval_dose(routine, relabelled)
        )
        assert ex.interval_item_vo2_gain(
            item_id, current_before
        ) == ex.interval_item_vo2_gain(item_id, current_after)


def test_relabelled_fixture_log_leaves_the_strength_spec_unchanged(tmp_path):
    """Spec level: every lifting label in the DB turned into "running"."""
    target = tmp_path / "relabelled.sqlite"
    shutil.copyfile(os.environ["OPTIQAL_HEALTH_DB"], target)
    conn = sqlite3.connect(target)
    conn.execute(
        "UPDATE workouts SET activity = 'running' WHERE activity = 'weightlifting'"
    )
    conn.execute(
        "UPDATE workouts SET activity = 'weightlifting' WHERE activity = 'walking'"
    )
    conn.commit()
    conn.close()
    for routine in (None, EVERY_WORKOUT_LIFTING, LOW_ROUTINE):
        base_context = _context(self_reported_routine=routine)
        moved_context = replace(base_context, health_db=target)
        base = pg.build_exercise_specs(pg.load_baseline(base_context), base_context)
        moved = pg.build_exercise_specs(pg.load_baseline(moved_context), moved_context)
        for item_id in ("strength_maintenance", *CARDIO_IDS):
            assert base[item_id].observed_hr == moved[item_id].observed_hr, item_id
            assert base[item_id].log_sd == moved[item_id].log_sd, item_id
        assert (
            base["strength_maintenance"].qol_annual
            == moved["strength_maintenance"].qol_annual
        )


@PROPERTY
@given(sessions=st.integers(5, 60), minutes=st.floats(5, 120))
def test_every_workout_strength_with_no_lifting_labels_reaches_the_flat_end(
    sessions, minutes
):
    """A log with zero lifting labels plus a declared every-workout routine."""
    log = _log(sessions, "running", minutes)
    assert log.sessions_per_week["labelled_lifting"] == 0.0
    routine = sr.SelfReportedRoutine(strength=sr.DeclaredDose(share_of_workouts=1.0))
    dose = ex.resolve_strength_dose(routine, log)
    assert dose.known
    assert dose.sessions_per_week == pytest.approx(sessions / WEEKS)
    assert dose.minutes_per_session_is_default
    hr, sd = ex.strength_observed_hr(dose)
    if dose.minutes_per_week >= ex.MSA_NADIR_MIN_PER_WEEK:
        assert hr == 1.0
    else:
        assert hr < 1.0
    assert sd == 0.0
    assert ex.strength_headroom(dose) == pytest.approx(
        ex.strength_headroom_at(sessions / WEEKS)
    )


def test_strength_default_minutes_is_the_items_own_session():
    assert ex.STRENGTH_DEFAULT_MINUTES_PER_SESSION == pytest.approx(
        ex.STRENGTH_ITEM_TARGET_MIN_PER_WEEK / ex.STRENGTH_ITEM_SESSIONS_PER_WEEK
    )
    declared = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=2.0, minutes_per_session=45.0)
    )
    dose = ex.resolve_strength_dose(declared, _log(13))
    assert dose.minutes_per_session == 45.0 and not dose.minutes_per_session_is_default
    assert dose.minutes_per_week == 90.0


@PROPERTY
@given(a=st.floats(0, 400), b=st.floats(0, 400))
def test_strength_hr_is_monotone_in_current_minutes(a, b):
    low, high = sorted((a, b))
    assert ex.strength_log_hr_at(low) <= ex.strength_log_hr_at(high) <= 0.0


@PROPERTY
@given(a=st.floats(0, 200), b=st.floats(0, 200), sessions=st.floats(0.5, 7))
def test_strength_observed_hr_is_monotone_in_declared_minutes(a, b, sessions):
    low, high = sorted((a, b))
    hr_low, _ = ex.strength_observed_hr(_declared_strength(low, sessions))
    hr_high, _ = ex.strength_observed_hr(_declared_strength(high, sessions))
    assert hr_low <= hr_high + 1e-12


@PROPERTY
@given(minutes=st.floats(ex.MSA_NADIR_MIN_PER_WEEK, 1000))
def test_strength_hr_is_exactly_null_past_the_flat_end(minutes):
    assert math.exp(ex.strength_log_hr_at(minutes)) == 1.0
    hr, sd = ex.strength_observed_hr(_declared_strength(minutes))
    assert hr == 1.0
    assert sd == 0.0


@PROPERTY
@given(minutes=st.floats(0, ex.MSA_NADIR_MIN_PER_WEEK * 0.999))
def test_strength_leg_is_nonzero_below_the_flat_end(minutes):
    hr, _ = ex.strength_observed_hr(_declared_strength(minutes))
    assert hr < 1.0
    assert hr >= ex.MSA_NADIR_RR - 1e-12


@pytest.mark.parametrize(
    "routine",
    [None, sr.SelfReportedRoutine(intervals=sr.DeclaredDose(sessions_per_week=1))],
)
def test_undeclared_strength_uses_the_flagged_population_prior(routine):
    dose = ex.resolve_strength_dose(routine, _log(13))
    assert not dose.known
    assert "no strength routine is declared" in dose.reason
    p = ex.POPULATION_SHARE_MEETING_MSA
    hr, sd = ex.strength_observed_hr(dose)
    assert hr == pytest.approx(math.exp((1 - p) * math.log(ex.MSA_NADIR_RR)))
    assert sd > 0
    assert ex.strength_headroom(dose) == pytest.approx(1 - p)
    assert dose.payload()["status"] == "unknown"


def test_share_of_workouts_without_a_log_is_unknown():
    log = ex.unknown_exercise_baseline("the health database has no workouts table")
    dose = ex.resolve_strength_dose(EVERY_WORKOUT_LIFTING, log)
    assert not dose.known
    assert "no workouts table" in dose.reason
    per_week = sr.SelfReportedRoutine(strength=sr.DeclaredDose(sessions_per_week=3))
    assert ex.resolve_strength_dose(per_week, log).known


# ---------------------------------------------------------------------------
# Unknown workout log: flagged population prior for aerobic volume
# ---------------------------------------------------------------------------
@PROPERTY
@given(
    reason=st.text(min_size=1, max_size=40),
    anchor=st.none() | st.just(ANCHOR),
)
def test_unknown_log_uses_the_flagged_population_prior(reason, anchor):
    baseline = ex.unknown_exercise_baseline(reason, anchor)
    payload = baseline.payload()
    assert payload["known"] is False
    assert payload["population_prior"] == {
        "share_meeting_aerobic_guideline": ex.POPULATION_SHARE_MEETING_AEROBIC,
        "source": "NCHS Data Brief 443 (NHIS 2020)",
    }
    assert not ex.exercise_baseline_from_payload(payload).known
    p_aer = ex.POPULATION_SHARE_MEETING_AEROBIC
    zone2_hr, _ = ex.zone2_observed_hr(baseline)
    assert zone2_hr == pytest.approx(
        math.exp(
            (1 - p_aer)
            * ex.zone2_log_hr_at_multiple(ex.POPULATION_NONMEETER_GUIDELINE_MULTIPLE)
        )
    )
    assert ex.zone2_headroom(baseline) == pytest.approx(1 - p_aer)
    summary = ex.exercise_routine_summary(baseline)
    assert "unavailable" in summary and "population prior" in summary


def test_missing_workouts_table_flows_to_flagged_specs(tmp_path):
    context = _context(health_db=_db_without_workouts(tmp_path))
    baseline = pg.load_baseline(context)
    assert baseline["derived"]["exercise_baseline_known"] is False
    assert baseline["exercise_90d"]["population_prior"] is not None
    assert baseline["exercise_doses"]["needs_input"] == ["strength", "interval"]
    assert baseline["derived"]["strength_headroom"] == round(
        1 - ex.POPULATION_SHARE_MEETING_MSA, 3
    )
    specs = pg.build_exercise_specs(baseline, context)
    for item_id in EXERCISE_IDS:
        text = specs[item_id].personalization
        assert "unavailable" in text or "unknown" in text, item_id
        assert specs[item_id].observed_hr < 1.0, item_id
    assert "population prior" in specs["strength_maintenance"].personalization
    assert "upper bound" in specs["hiit_2x_week"].personalization


# ---------------------------------------------------------------------------
# Zone 2 volume dose-response
# ---------------------------------------------------------------------------
@PROPERTY
@given(a=st.floats(0, 2000), b=st.floats(0, 2000))
def test_zone2_hr_is_monotone_in_current_volume(a, b):
    low, high = sorted((a, b))
    assert ex.zone2_log_hr_at_minutes(low) <= ex.zone2_log_hr_at_minutes(high) <= 0.0


@PROPERTY
@given(minutes=st.floats(ex.GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK, 3000))
def test_zone2_hr_is_exactly_null_at_or_above_the_guideline(minutes):
    assert math.exp(ex.zone2_log_hr_at_minutes(minutes)) == 1.0


@PROPERTY
@given(minutes=st.floats(0, ex.GUIDELINE_AEROBIC_MODERATE_MIN_PER_WEEK * 0.999))
def test_zone2_leg_is_nonzero_below_the_guideline(minutes):
    baseline = _aerobic_only(minutes)
    hr, _ = ex.zone2_observed_hr(baseline)
    assert hr < 1.0
    assert ex.zone2_headroom(baseline) > 0.0


def test_zone2_headroom_follows_easy_minutes_not_strain():
    assert ex.zone2_headroom(_aerobic_only(0.0)) == pytest.approx(1.0)
    assert ex.zone2_headroom(_aerobic_only(75.0)) == pytest.approx(0.5)
    assert ex.zone2_headroom(_aerobic_only(300.0)) == 0.0
    baseline = dict(_fixture_baseline())
    derived = dict(baseline["derived"])
    specs_a = pg.build_exercise_specs({**baseline, "derived": derived})
    specs_b = pg.build_exercise_specs(
        {**baseline, "derived": {**derived, "hiit_headroom": 0.15}}
    )
    assert (
        specs_a["zone2_cardio_2x_week"].qol_annual
        == specs_b["zone2_cardio_2x_week"].qol_annual
    )
    legacy = pg.build_exercise_specs(
        {**baseline, "derived": {**derived, "hiit_headroom": 0.15}},
        _context(exercise_model="legacy"),
    )
    assert legacy["zone2_cardio_2x_week"].qol_annual == pytest.approx(
        pg.ZONE2_QOL_PER_HEADROOM * 0.15
    )


def test_zone2_text_states_the_lift_and_run_caveat():
    plain = pg.build_exercise_specs(_fixture_baseline())
    assert "can include lifting" in plain["zone2_cardio_2x_week"].personalization
    lifted = pg.build_exercise_specs(_baseline_for(EVERY_WORKOUT_LIFTING))
    text = lifted["zone2_cardio_2x_week"].personalization
    assert "declared lifting minutes" in text


# ---------------------------------------------------------------------------
# Interval and tempo: CRF route, net of the declared interval dose
# ---------------------------------------------------------------------------
@PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), extra=st.floats(0, 20))
def test_interval_leg_is_null_at_or_above_the_item_dose(item_id, extra):
    current = ex.INTERVAL_ITEM_SESSIONS[item_id] + extra
    gain = ex.interval_item_vo2_gain(item_id, current)
    assert gain == 0.0
    assert ex.crf_observed_hr(gain) == 1.0
    assert ex.crf_log_sd_extra(gain) == 0.0
    assert ex.interval_item_unmet_share(item_id, current) == 0.0


@PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), a=st.floats(0, 20), b=st.floats(0, 20))
def test_interval_hr_is_monotone_in_the_declared_dose(item_id, a, b):
    low, high = sorted((a, b))
    hr_low = ex.crf_observed_hr(ex.interval_item_vo2_gain(item_id, low))
    hr_high = ex.crf_observed_hr(ex.interval_item_vo2_gain(item_id, high))
    assert hr_low <= hr_high <= 1.0
    assert ex.interval_item_unmet_share(item_id, low) >= ex.interval_item_unmet_share(
        item_id, high
    )


@PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), fraction=st.floats(0, 0.999))
def test_interval_leg_is_nonzero_below_the_item_dose(item_id, fraction):
    reachable = min(
        ex.INTERVAL_ITEM_SESSIONS[item_id], ex.HIT_REFERENCE_SESSIONS_PER_WEEK
    )
    gain = ex.interval_item_vo2_gain(item_id, fraction * reachable)
    assert gain > 0.0
    assert ex.crf_observed_hr(gain) < 1.0
    assert ex.crf_log_sd_extra(gain) > 0.0


def test_interval_gain_is_the_plain_milanovic_contrast():
    assert ex.interval_item_vo2_gain("hiit_2x_week", 0.0) == pytest.approx(1.2)
    assert ex.interval_item_vo2_gain("hiit_1x_week", 0.0) == pytest.approx(0.6)
    assert ex.interval_item_vo2_gain("tempo_run_1x_week", 0.0) == pytest.approx(0.3)
    assert ex.interval_item_vo2_gain("hiit_2x_week", 1.0) == pytest.approx(0.6)
    assert ex.HIT_GAIN_SD == pytest.approx(
        math.sqrt((0.9 / 1.959963984540054) ** 2 + 0.9**2 + 0.4**2)
    )


def test_third_hiit_session_adds_no_vo2max_over_two():
    for current in (0.0, 0.5, 1.0, 1.5):
        two = ex.interval_item_vo2_gain("hiit_2x_week", current)
        assert ex.interval_item_vo2_gain("hiit_3x_week", current) == two
    assert ex.interval_item_vo2_gain("hiit_1x_week", 0.0) == pytest.approx(
        ex.interval_item_vo2_gain("hiit_2x_week", 0.0) / 2
    )


def test_undeclared_intervals_are_priced_as_none_and_flagged():
    dose = ex.resolve_interval_dose(None, _log(13))
    assert not dose.known
    assert ex.interval_current_sessions(dose) == 0.0
    baseline = _fixture_baseline()
    assert "interval" in baseline["exercise_doses"]["needs_input"]
    specs = pg.build_exercise_specs(baseline)
    for item_id in CARDIO_IDS:
        assert specs[item_id].observed_hr == pytest.approx(
            ex.crf_observed_hr(ex.interval_item_vo2_gain(item_id, 0.0))
        )
        assert "upper bound" in specs[item_id].personalization


@SLOW_PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), extra=st.floats(0, 5))
def test_interval_specs_are_flat_at_or_above_the_declared_dose(item_id, extra):
    current = ex.INTERVAL_ITEM_SESSIONS[item_id] + extra
    routine = sr.SelfReportedRoutine(
        intervals=sr.DeclaredDose(sessions_per_week=current)
    )
    # The specs read the declared routine from the baseline payload.
    baseline = {**_fixture_baseline(), "self_reported_routine": routine.payload()}
    spec = pg.build_exercise_specs(baseline)[item_id]
    assert spec.observed_hr == 1.0
    # Nothing changes, so there is no gain and no recovery to lose.
    assert float(baseline["derived"]["sleep_need"]) > 0.0
    assert spec.qol_annual == spec.qol_penalty_annual == 0.0
    entry = pg.apply_spec_to_catalog_entry(CATALOG[item_id], spec)
    assert not entry.has_direct_mortality_effect


def test_interval_qol_scales_with_the_unmet_share():
    baseline = _fixture_baseline()
    h = float(baseline["derived"]["hiit_headroom"])
    routine = sr.SelfReportedRoutine(intervals=sr.DeclaredDose(sessions_per_week=1.0))
    specs = pg.build_exercise_specs(_baseline_for(routine))
    assert specs["hiit_2x_week"].qol_annual == pytest.approx(
        pg.HIIT_QOL_PER_HEADROOM["hiit_2x_week"] * h * 0.5
    )
    assert specs["hiit_1x_week"].qol_annual == 0.0
    assert specs["hiit_2x_week"].observed_hr == pytest.approx(ex.crf_observed_hr(0.6))


# ---------------------------------------------------------------------------
# HIIT 3x recovery penalty
# ---------------------------------------------------------------------------
@PROPERTY
@given(a=st.floats(0, 1), b=st.floats(0, 1), u=st.floats(0, 1), v=st.floats(0, 1))
def test_hiit_3x_penalty_grows_with_sleep_need_and_added_sessions(a, b, u, v):
    low, high = sorted((a, b))
    fewer, more = sorted((u, v))
    penalty = pg.hiit_3x_recovery_penalty
    assert 0.0 <= penalty(low, more) <= penalty(high, more)
    assert penalty(high, fewer) <= penalty(high, more)
    assert penalty(high, 0.0) == penalty(0.0, more) == 0.0
    # From no sessions, or without a declared dose, the whole loss applies.
    assert penalty(high) == pg.HIIT_3X_RECOVERY_PENALTY_PER_SLEEP_NEED * high


@SLOW_PROPERTY
@given(
    a=st.floats(0, 1),
    b=st.floats(0, 1),
    model=st.sampled_from(["measured", "legacy"]),
)
def test_hiit_3x_spec_penalty_grows_with_sleep_need(a, b, model):
    low, high = sorted((a, b))
    baseline = _fixture_baseline()
    context = _context(exercise_model=model)

    def qol(sleep_need):
        derived = {**baseline["derived"], "sleep_need": sleep_need}
        specs = pg.build_exercise_specs({**baseline, "derived": derived}, context)
        spec = specs["hiit_3x_week"]
        return spec.qol_annual - spec.qol_penalty_annual

    assert qol(low) >= qol(high)


# ---------------------------------------------------------------------------
# Spec level: mortality legs reach the simulation, null stays exact
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["declared_low", "undeclared", "no_log"])
def test_measured_specs_carry_mortality_legs_through_the_engine(case, tmp_path):
    if case == "declared_low":
        context = _context(self_reported_routine=LOW_ROUTINE)
    elif case == "undeclared":
        context = _context()
    else:
        context = _context(health_db=_db_without_workouts(tmp_path))
    baseline = pg.load_baseline(context)
    specs = pg.build_exercise_specs(baseline, context)
    sleep_estimate = pg.protocol_sleep_estimate_from_baseline_dict(baseline)
    for item_id in EXERCISE_IDS:
        spec = specs[item_id]
        assert (spec.conf_alpha, spec.conf_beta) == (
            CATEGORY_PRIORS["exercise"].alpha,
            CATEGORY_PRIORS["exercise"].beta,
        )
        entry = pg.apply_spec_to_catalog_entry(CATALOG[item_id], spec)
        result = pg.simulate_structured_qaly(
            spec, item_id, sleep_estimate=sleep_estimate, profile=context.profile
        )
        if spec.observed_hr < 1.0:
            assert entry.has_direct_mortality_effect, item_id
            assert result["mortality_qaly"] > 0.0, item_id
        else:
            assert spec.observed_hr == 1.0
            assert not entry.has_direct_mortality_effect, item_id
            assert result["mortality_qaly"] == 0.0, item_id
    for item_id in ("strength_maintenance", *CARDIO_IDS):
        assert specs[item_id].observed_hr < 1.0, item_id


def test_declared_full_routine_makes_strength_and_intervals_flat():
    baseline = _baseline_for(EVERY_WORKOUT_LIFTING)
    assert baseline["exercise_doses"]["needs_input"] == []
    assert baseline["self_reported_routine"]["source"] == "self_report"
    specs = pg.build_exercise_specs(baseline)
    strength = specs["strength_maintenance"]
    assert strength.observed_hr == 1.0
    assert strength.qol_annual == 0.0
    for item_id in CARDIO_IDS:
        assert specs[item_id].observed_hr == 1.0, item_id
        assert specs[item_id].qol_annual <= 0.0, item_id


def test_apply_spec_flag_overrides_only_when_set_and_non_null():
    base = CATALOG["zone2_cardio_2x_week"]
    assert not base.has_direct_mortality_effect
    claim = pg.make_spec(
        base.id,
        observed_hr=0.95,
        log_sd=0.05,
        low_qaly=0.0,
        high_qaly=0.01,
        has_direct_mortality_effect=True,
    )
    assert pg.apply_spec_to_catalog_entry(base, claim).has_direct_mortality_effect
    null = replace(claim, observed_hr=1.0)
    assert not pg.apply_spec_to_catalog_entry(base, null).has_direct_mortality_effect
    inherit = replace(claim, has_direct_mortality_effect=None)
    assert not pg.apply_spec_to_catalog_entry(base, inherit).has_direct_mortality_effect
    strength = CATALOG["strength_maintenance"]
    off = replace(claim, item_id=strength.id, has_direct_mortality_effect=False)
    assert not pg.apply_spec_to_catalog_entry(strength, off).has_direct_mortality_effect


def test_measured_is_the_default_exercise_model():
    assert pg.resolve_protocol_context(None).exercise_model == "measured"
    assert (
        pg.ProtocolContext.__dataclass_fields__["exercise_model"].default == "measured"
    )
    assert (
        pg.ProtocolContext.__dataclass_fields__["self_reported_routine"].default is None
    )


# ---------------------------------------------------------------------------
# Generated text
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["measured", "legacy"])
@pytest.mark.parametrize("routine", [None, EVERY_WORKOUT_LIFTING, LOW_ROUTINE])
def test_no_exercise_text_claims_a_daily_routine(model, routine):
    """No routine claim the inputs do not support; none of them says "daily"."""
    context = _context(exercise_model=model, self_reported_routine=routine)
    baseline = _baseline_for(routine)
    specs = pg.build_additional_specs(baseline, context)
    for text in _all_text(specs):
        assert "daily" not in text.lower(), text
        assert "already train" not in text.lower(), text
    for item_id in EXERCISE_IDS:
        assert "daily" not in CATALOG[item_id].notes.lower(), item_id
        annotation = GENERAL_QOL_EVIDENCE.get(item_id)
        if annotation is not None:
            assert "daily" not in annotation.note.lower(), item_id


def test_text_is_generated_from_the_declared_routine():
    specs = pg.build_exercise_specs(_baseline_for(EVERY_WORKOUT_LIFTING))
    strength = specs["strength_maintenance"].personalization
    assert "you report strength work at every workout" in strength
    assert "a default; none declared" in strength
    assert "observed HR 1.000" in strength or "HR of 1.000" in strength
    hiit = specs["hiit_2x_week"].personalization
    assert "you report interval work at every workout" in hiit
    assert "adds nothing" in hiit
    undeclared = pg.build_exercise_specs(_fixture_baseline())
    assert (
        "strength routine is unknown"
        in undeclared["strength_maintenance"].personalization
    )
    assert "interval routine is unknown" in undeclared["hiit_2x_week"].personalization


# ---------------------------------------------------------------------------
# Legacy model reproduces the earlier numbers, text and citations
# ---------------------------------------------------------------------------
def test_legacy_protocol_specs_reproduce_the_qol_only_model():
    baseline = _baseline_for(LOW_ROUTINE)
    derived = baseline["derived"]
    h = float(derived["hiit_headroom"])
    s = float(derived["sleep_need"])
    specs = pg.build_additional_specs(baseline, _context(exercise_model="legacy"))
    expected = {
        "hiit_1x_week": (0.06, 0.0028 * h, 0.0, 0.04),
        "hiit_2x_week": (0.07, 0.0045 * h, 0.0, 0.06),
        # Same as before except the corrected recovery-penalty sign.
        "hiit_3x_week": (0.08, 0.0038 * h, -0.005, 0.05),
        "zone2_cardio_2x_week": (0.05, 0.0018 * h, 0.0, 0.025),
        "tempo_run_1x_week": (0.06, 0.0034 * h, 0.0, 0.045),
        "strength_maintenance": (0.04, 0.0003, 0.0, 0.01),
    }
    for item_id, (log_sd, qol, low, high) in expected.items():
        spec = specs[item_id]
        assert spec.observed_hr == 1.0, item_id
        assert spec.log_sd == log_sd, item_id
        assert spec.qol_annual == pytest.approx(qol, rel=1e-15, abs=1e-18), item_id
        assert spec.qol_penalty_annual == pytest.approx(
            0.0008 * s if item_id == "hiit_3x_week" else 0.0
        )
        assert (spec.low_qaly, spec.high_qaly) == (low, high), item_id
        assert spec.qol_years == 12
        assert spec.has_direct_mortality_effect is None
        assert (
            spec.conf_alpha,
            spec.conf_beta,
        ) == pg._protocol_confounding_prior_values(item_id)
        rationale, sources = pg.LEGACY_EXERCISE_TEXT[item_id]
        assert spec.rationale == rationale, item_id
        assert spec.sources == sources, item_id
        assert tuple(spec.sources) == tuple(
            legacy_exercise_catalog_entries()[item_id].sources
        ), item_id


def test_legacy_protocol_estimates_have_no_mortality_leg():
    context = _context(exercise_model="legacy")
    baseline = pg.load_baseline(context)
    specs = pg.build_additional_specs(baseline, context)
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    for item_id in EXERCISE_IDS:
        estimate = pg.estimate_item(items[item_id], specs[item_id], baseline, context)
        assert estimate["mortality_qaly"] == 0.0, item_id


# Pre-change catalog numbers: the base commit's simulate_catalog rows for these
# entries (40-year-old man, 200 draws, seed 42), run on the synthetic profile.
LEGACY_CATALOG_TOTAL_QALY = {
    "hiit_1x_week": 0.009660618878898176,
    "hiit_2x_week": 0.015055886547133706,
    "hiit_3x_week": 0.012913041722474872,
    "zone2_cardio_2x_week": 0.00686133276046221,
    "tempo_run_1x_week": 0.010835967653011647,
    "strength_maintenance": 0.0020745605204465843,
}
LEGACY_CATALOG_LOG_SD = {
    "hiit_1x_week": 0.06,
    "hiit_2x_week": 0.07,
    "hiit_3x_week": 0.08,
    "zone2_cardio_2x_week": 0.05,
    "tempo_run_1x_week": 0.06,
    "strength_maintenance": 0.04,
}


def test_legacy_catalog_entries_reproduce_the_pre_change_numbers():
    entries = legacy_exercise_catalog_entries()
    assert set(entries) == set(EXERCISE_IDS)
    for item_id, entry in entries.items():
        assert entry.hr_observed == 1.0
        assert entry.log_sd == LEGACY_CATALOG_LOG_SD[item_id]
        assert entry.has_direct_mortality_effect is False
        prior = INTERVENTION_PRIORS[item_id]
        assert (entry.conf_alpha, entry.conf_beta) == (prior.alpha, prior.beta)
        assert entry.study_quality == "rct_standard"
        assert entry.to_intervention(pub_bias_shrinkage=0.30).mortality is None
    rows = simulate_catalog(
        catalog_entries=entries,
        profile=Profile(40, "male", "normal", "never", False),
        n_simulations=200,
        random_state=42,
    )
    by_id = {row["id"]: row for row in rows}
    for item_id, total in LEGACY_CATALOG_TOTAL_QALY.items():
        assert by_id[item_id]["mort_qaly"] == 0.0
        assert by_id[item_id]["total_qaly"] == pytest.approx(total, rel=1e-9)


# ---------------------------------------------------------------------------
# Generic catalog entries
# ---------------------------------------------------------------------------
def test_generic_catalog_entries_carry_sourced_mortality_legs():
    for item_id in CARDIO_IDS:
        entry = CATALOG[item_id]
        gain = ex.interval_item_vo2_gain(item_id, 0.0)
        assert entry.has_direct_mortality_effect
        assert entry.hr_observed == pytest.approx(ex.crf_observed_hr(gain))
        assert entry.hr_observed < 1.0
        assert entry.log_sd == pytest.approx(
            ex.combine_log_sd(LEGACY_CATALOG_LOG_SD[item_id], ex.crf_log_sd_extra(gain))
        )
    strength = CATALOG["strength_maintenance"]
    assert strength.has_direct_mortality_effect
    assert strength.hr_observed == GENERIC_STRENGTH_HR
    # One strength QoL value serves the generic entry and the protocol path.
    assert strength.qol_annual == ex.STRENGTH_QOL_FULL_HEADROOM
    row_ids = STUDY_IDS_BY_ID["strength_maintenance"]
    rows = {row.id: row for row in load_studies()}
    assert [rows[row_id].estimate.value for row_id in row_ids] == [GENERIC_STRENGTH_HR]
    for item_id in (*CARDIO_IDS, "strength_maintenance"):
        entry = CATALOG[item_id]
        assert (entry.conf_alpha, entry.conf_beta) == (
            CATEGORY_PRIORS["exercise"].alpha,
            CATEGORY_PRIORS["exercise"].beta,
        )
        assert entry.to_intervention(pub_bias_shrinkage=0.30).mortality is not None
    zone2 = CATALOG["zone2_cardio_2x_week"]
    assert zone2.hr_observed == 1.0
    assert zone2.to_intervention(pub_bias_shrinkage=0.30).mortality is None
    # Lang 2024's per-MET HR prices the CRF legs; items without one drop it.
    for item_id in EXERCISE_IDS:
        cites_lang = any("38599681" in source for source in CATALOG[item_id].sources)
        assert cites_lang == (item_id in CARDIO_IDS), item_id


def test_protocol_strength_qol_at_full_headroom_equals_the_generic_entry():
    routine = sr.SelfReportedRoutine(strength=sr.DeclaredDose(sessions_per_week=0.0))
    spec = pg.build_exercise_specs(_baseline_for(routine))["strength_maintenance"]
    assert spec.qol_annual == CATALOG["strength_maintenance"].qol_annual


@pytest.mark.parametrize("item_id", ["strength_maintenance", "hiit_2x_week"])
def test_drop_is_negated_add_for_exercise_mortality_legs(item_id):
    config = AnalysisConfig(
        profile=Profile(40, "male", "normal", "never", False),
        n_simulations=64,
        random_state=7,
    )
    add, add_draws = analyzer_module._evaluate_decision(
        Decision("add", item_id, "x"), config
    )
    drop, drop_draws = analyzer_module._evaluate_decision(
        Decision("drop", item_id, "x"), config
    )
    assert add["mort_qaly"] > 0.0
    assert drop["mort_qaly"] == -add["mort_qaly"]
    assert drop["total_qaly"] == -add["total_qaly"]
    np.testing.assert_array_equal(drop_draws, -add_draws)


# ---------------------------------------------------------------------------
# Declared shares, ranges and who the routine is read from
# ---------------------------------------------------------------------------
def test_a_zero_share_is_zero_sessions_even_without_a_log():
    no_log = ex.unknown_exercise_baseline("no workouts are logged")
    dose = ex.resolve_declared_dose(
        "strength", sr.DeclaredDose(share_of_workouts=0.0), no_log
    )
    assert dose.known
    assert dose.sessions_per_week == 0.0
    # A positive share still needs workouts to be a share of.
    assert not ex.resolve_declared_dose(
        "strength", sr.DeclaredDose(share_of_workouts=0.5), no_log
    ).known


@pytest.mark.parametrize("low, high", [(0.0, 1200.0), (100.0, 400.0), (0.0, 30.0)])
def test_a_range_is_averaged_over_the_whole_range(low, high):
    """Against fine numerical integration of the same kinked dose response."""

    def response(x):
        return max(0.9, 1.0 - x / 1000.0)

    grid = low + (high - low) * (np.arange(400_000) + 0.5) / 400_000
    values = np.maximum(0.9, 1.0 - grid / 1000.0)
    mean, sd = ex.range_mean_and_sd(response, low, high)
    assert mean == pytest.approx(values.mean(), abs=1e-6)
    assert sd == pytest.approx(values.std(), abs=1e-5)


def test_a_routine_in_the_context_wins_over_the_baselines():
    baseline = _baseline_for(LOW_ROUTINE)
    routine = sr.SelfReportedRoutine(intervals=sr.DeclaredDose(sessions_per_week=5.0))
    declared = pg.build_exercise_specs(
        baseline, _context(self_reported_routine=routine)
    )
    for item_id in CARDIO_IDS:
        assert declared[item_id].observed_hr == 1.0, item_id
        assert pg.build_exercise_specs(baseline)[item_id].observed_hr < 1.0, item_id


def test_hiit_3x_charges_its_loss_apart_from_its_gain():
    """Netting first would shrink the recovery loss with the benefit's guard."""
    context = _context(self_reported_routine=LOW_ROUTINE)
    baseline = pg.load_baseline(context)
    baseline["derived"]["sleep_need"] = 1.0
    spec = pg.build_exercise_specs(baseline, context)["hiit_3x_week"]
    assert spec.qol_annual > 0.0 and spec.qol_penalty_annual > 0.0
    item = next(i for i in pg.load_protocol_items(context) if i["id"] == "hiit_3x_week")

    def value(**changes):
        return pg.estimate_item(item, replace(spec, **changes), baseline, context)

    both = value()
    gain, loss = value(qol_penalty_annual=0.0), value(qol_annual=0.0)
    assert loss["general_qol_qaly"] < 0.0 < gain["general_qol_qaly"]
    assert both["general_qol_qaly"] == pytest.approx(
        gain["general_qol_qaly"] + loss["general_qol_qaly"], abs=2e-4
    )
    # Overlap may shrink the gain only.
    assert both["non_sleep_benefit_qaly"] == gain["non_sleep_benefit_qaly"]
    assert [row["id"] for row in both["harm_evidence"]] == ["negative_qol_annual"]
