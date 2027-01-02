"""Exercise baseline, declared routine and sourced mortality legs.

Everything here runs on synthetic data: the conftest health DB (its
``workouts`` table is a synthetic weekly pattern), rows built in the test and
synthetic declared routines. No person's routine appears here.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import os
import shutil
import sqlite3
import tempfile
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import optiqal.analyzer as analyzer_module
import optiqal.protocol_ground_up as pg
from optiqal import exercise as ex
from optiqal import self_report as sr
from optiqal import sleep_stack
from optiqal.analyzer import AnalysisConfig, Decision, analyze
from optiqal.catalog import (
    CATALOG,
    EXERCISE_ITEM_IDS,
    GENERIC_STRENGTH_HR,
    STUDY_IDS_BY_ID,
)
from optiqal.confounding import CATEGORY_PRIORS
from optiqal.evidence import load_studies
from optiqal.profile import Profile, get_intervention_modifier
from optiqal.qol_annotations import GENERAL_QOL_EVIDENCE

PROPERTY = settings(max_examples=150, deadline=None, derandomize=True, database=None)
SLOW_PROPERTY = settings(
    max_examples=20, deadline=None, derandomize=True, database=None
)

EXERCISE_IDS = EXERCISE_ITEM_IDS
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


def _taking(tmp_path, *item_ids: str, **changes) -> pg.ProtocolContext:
    """A context whose protocol file has these items in the stack."""
    path = tmp_path / "protocol.json"
    listed = [{"id": item_id, "status": "taking"} for item_id in item_ids]
    path.write_text(json.dumps({"supplements": listed}))
    return _context(protocol_json=path, **changes)


def _specs(context: pg.ProtocolContext) -> dict:
    return pg.build_exercise_specs(pg.load_baseline(context), context)


def _aerobic_only(minutes_per_week: float, sessions: int = 13) -> ex.ExerciseBaseline:
    if minutes_per_week == 0.0:
        # A log of other work: a walk of no length would be a missing length.
        return ex.summarize_workouts([("yoga", 30.0)] * sessions, anchor_date=ANCHOR)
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
    for label in ("weightlifting", "Weight Lifting", "yoga"):
        assert ex.aerobic_intensity(label) is None, label
    for label in ("rowing", "walking", "hiking_rucking"):
        assert ex.aerobic_intensity(label) == "moderate", label
    for label in ("activity", "kayaking", None):
        assert ex.aerobic_intensity(label) == "maybe", label
    labels = {}
    for label, how in ex.WORKOUT_LABELS.items():
        labels.setdefault(how, set()).add(label)
    assert labels == {
        "vigorous": {"running"},
        "maybe": {"activity"},
        None: {*ex.LIFTING_LABELS, "yoga", "stretching"},
        "moderate": {
            *("basketball", "commuting", "cycling", "elliptical", "functional-fitness"),
            *("hiit", "hiking-rucking", "mountain-biking", "pickleball", "rowing"),
            *("soccer", "spin", "swimming", "tennis", "walking"),
        },
    }


def test_unknown_label_is_carried_as_untyped_range():
    baseline = ex.summarize_workouts([("kayaking", 60.0)], anchor_date=ANCHOR)
    assert baseline.known
    assert baseline.unmapped_labels == ("kayaking",)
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
    assert baseline.workout_sessions_per_week == pytest.approx(2 / WEEKS)


@pytest.mark.parametrize("days", [28, 55, 90, 200])
def test_a_log_that_began_lately_counts_only_the_weeks_it_covers(days, tmp_path):
    """Two sessions a week are two a week, however long the log has run."""
    anchor = date.fromisoformat(ANCHOR)
    rows = [
        ((anchor - timedelta(days=back)).isoformat(), "running", 30.0)
        for back in range(days + 1)
        if back % 7 in (0, 3) or back == days
    ]
    conn = _workouts_db(tmp_path / "w.sqlite", rows)
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert baseline.window_days == min(days, 90)
    assert baseline.workout_sessions_per_week == pytest.approx(2.0, abs=0.35)


def test_a_log_of_less_than_four_weeks_is_unknown(tmp_path):
    first = date.fromisoformat(ANCHOR) - timedelta(days=27)
    rows = [(first.isoformat(), "running", 30.0), (ANCHOR, "running", 30.0)]
    conn = _workouts_db(tmp_path / "w.sqlite", rows)
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert not baseline.known
    text = ex.exercise_routine_summary(baseline)
    assert "not used (it starts 27 days before the anchor date" in text
    assert "a weekly rate takes at least 28" in text


def test_fixture_baseline_reads_the_window_ending_at_the_sleep_anchor():
    baseline = _fixture_baseline()
    payload = baseline["exercise_90d"]
    assert payload["known"] is True
    conn = sqlite3.connect(os.environ["OPTIQAL_HEALTH_DB"])
    latest = conn.execute("SELECT MAX(date) FROM sleep_nights").fetchone()[0]
    assert payload["anchor_date"] == latest
    dates = [
        date.fromisoformat(row[0]) for row in conn.execute("SELECT date FROM workouts")
    ]
    conn.close()
    anchor = date.fromisoformat(payload["anchor_date"])
    in_window = [d for d in dates if anchor - timedelta(days=90) <= d <= anchor]
    assert 0 < len(in_window) < len(dates)
    assert payload["total_sessions"] == len(in_window)


def test_empty_window_is_unknown_not_zero(tmp_path):
    conn = _workouts_db(tmp_path / "w.sqlite", [("2020-01-01", "running", 30.0)])
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert not baseline.known
    assert "no workouts logged in the 91-day window" in baseline.reason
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
        rows, anchor_date=ANCHOR, unlogged_lifting_minutes_per_week=lift
    )
    if not rows:
        assert not baseline.known
        return
    low, high = baseline.aerobic_equivalent_minutes_range
    assert 0.0 <= low <= high
    assert baseline.total_sessions == len(rows)
    payload = baseline.payload()
    read = ex.exercise_baseline_from_payload(payload)
    assert read.payload() == payload
    assert ex.zone2_rest_range(read, in_stack=True) == pytest.approx(
        ex.zone2_rest_range(baseline, in_stack=True), abs=0.01
    )


@PROPERTY
@given(
    rows=st.lists(row_strategy, min_size=1, max_size=30),
    label=st.sampled_from(["activity", "kayaking", None]),
    extra=st.none() | st.floats(1, 400),
    lift=st.floats(0, 120),
)
def test_an_ambiguous_session_never_moves_the_lower_end(rows, label, extra, lift):
    """Not even through the length of a session that has none."""
    before, after = (
        ex.summarize_workouts(
            log, anchor_date=ANCHOR, unlogged_lifting_minutes_per_week=lift
        )
        for log in (rows, [*rows, (label, extra)])
    )
    low_before, high_before = before.aerobic_equivalent_minutes_range
    low_after, high_after = after.aerobic_equivalent_minutes_range
    assert low_after == low_before
    lengths = [ex._duration_minutes(minutes) for _, minutes in rows]
    if extra is not None and None not in lengths:
        assert high_after > high_before


def _weekly(*sessions, weeks: int = 13):
    return [*sessions] * weeks


@pytest.mark.parametrize(
    "extra, high",
    [
        ((), 60.0),
        # A session that may be aerobic adds its own minutes to the high end only.
        ((("activity", 90.0),), 150.0),
        ((("activity", None),), 80.0),
        ((("activity", 90.0), ("kayaking", None)), 205.0),
        # One without a length goes by its own label first.
        ((("activity", 90.0), ("activity", None)), 240.0),
    ],
)
def test_a_run_without_a_length_takes_it_from_work_that_is_aerobic(extra, high):
    """A weekly walk of 20 minutes, and a run that is taken to be as long."""
    rows = _weekly(("walking", 20.0), ("running", None), *extra)
    log = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    assert log.volume_known
    assert log.aerobic_equivalent_minutes_range == pytest.approx((60.0, high))


@pytest.mark.parametrize("label", ["running", "walking"])
def test_an_ambiguous_length_says_nothing_about_an_aerobic_session(label):
    rows = _weekly((label, None), ("activity", 90.0))
    log = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    assert log.known and not log.volume_known
    assert log.reason == "none of its sessions that are sure to be aerobic has a length"
    assert log.aerobic_equivalent_minutes_range == (0.0, 0.0)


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
        rows, anchor_date=ANCHOR, unlogged_lifting_minutes_per_week=small
    )
    more = ex.summarize_workouts(
        rows, anchor_date=ANCHOR, unlogged_lifting_minutes_per_week=large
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


@pytest.mark.parametrize("log_days", [90, 28])
def test_every_workout_lifting_removes_its_minutes_from_running_credit(
    log_days, tmp_path
):
    anchor = date.fromisoformat(ANCHOR)
    weeks = (log_days + 1) / 7.0
    rows = [
        ((anchor - timedelta(days=d)).isoformat(), "running", 60.0)
        for d in (*range(12), log_days)
    ]
    conn = _workouts_db(tmp_path / "w.sqlite", rows)
    plain = ex.load_exercise_baseline(conn, ANCHOR)
    lifted = ex.load_exercise_baseline(conn, ANCHOR, EVERY_WORKOUT_LIFTING)
    conn.close()
    lift = ex.STRENGTH_DEFAULT_MINUTES_PER_SESSION
    assert lifted.unlogged_lifting_minutes_per_week == pytest.approx(lift * 13 / weeks)
    assert plain.aerobic_equivalent_minutes_range == pytest.approx(
        (2 * 60 * 13 / weeks, 2 * 60 * 13 / weeks)
    )
    assert lifted.aerobic_equivalent_minutes_range == pytest.approx(
        (2 * (60 - lift) * 13 / weeks, 2 * 60 * 13 / weeks)
    )


def _aerobic_range(rows, dose, window_days=90):
    """The range that ``load_exercise_baseline`` works out from these workouts."""
    routine = sr.SelfReportedRoutine(strength=dose)
    log = ex.summarize_workouts(rows, anchor_date=ANCHOR, window_days=window_days)
    return ex.summarize_workouts(
        rows,
        anchor_date=ANCHOR,
        window_days=window_days,
        unlogged_lifting_minutes_per_week=ex.unlogged_lifting_minutes_per_week(
            routine, log
        ),
    ).aerobic_equivalent_minutes_range


@pytest.mark.parametrize(
    "runs, lifts, minutes, low",
    [
        ((60.0,), 1, 40.0, 40.0),
        ((60.0, 10.0), 1, 40.0, 60.0),  # all of it in the long run
        ((60.0, 10.0), 2, 30.0, 20.0),  # both in the long run
        ((30.0, 30.0), 1, 60.0, 0.0),  # as long as both runs
        ((60.0, 10.0), 3, 30.0, 0.0),  # more lifting than running
        ((60.0, 10.0), 0, 40.0, 140.0),
    ],
)
def test_the_low_end_takes_all_the_lifting_out_of_runs_of_any_length(
    runs, lifts, minutes, low
):
    dose = sr.DeclaredDose(sessions_per_week=lifts, minutes_per_session=minutes)
    rows = _weekly(*(("running", length) for length in runs))
    both = (pytest.approx(low), 2 * sum(runs))
    assert _aerobic_range(rows, dose) == both
    # A walk adds its own minutes, and yoga none.
    assert _aerobic_range([*rows, *_weekly(("yoga", 50.0))], dose) == both
    walked = _aerobic_range([*rows, *_weekly(("walking", 50.0))], dose)
    assert walked == pytest.approx((low + 50.0, 2 * sum(runs) + 50.0))


@PROPERTY
@given(
    runs=st.lists(st.floats(1, 120), min_size=1, max_size=4),
    lifts=st.integers(0, 3),
    minutes=st.floats(1, 90),
)
def test_no_way_to_place_the_lifts_leaves_less_running(runs, lifts, minutes):
    """Each lift in any run or in none, for as many minutes as the run has left."""
    weeks = 4
    dose = sr.DeclaredDose(sessions_per_week=lifts / weeks, minutes_per_session=minutes)
    rows = [("running", length) for length in runs]
    low, high = _aerobic_range(rows, dose, window_days=7 * weeks - 1)
    assert 0.0 <= low <= high == pytest.approx(2 * sum(runs) / weeks)
    for places in itertools.product([None, *range(len(runs))], repeat=lifts):
        left = list(runs)
        for place in places:
            if place is not None:
                left[place] = max(0.0, left[place] - minutes)
        assert low <= 2 * sum(left) / weeks + 1e-9


@pytest.mark.parametrize(
    "label, sessions, minutes",
    [
        *(("yoga", 24, 60.0), ("walking", 24, 60.0), ("activity", 24, 60.0)),
        # Two lifts a week for four weeks, less those that the log shows.
        *(("weightlifting", 2, 45.0), ("Strength_Training", 20, 0.0)),
    ],
)
def test_only_lifting_the_log_shows_leaves_the_runs(label, sessions, minutes):
    runs = [("running", 60.0)] * 12
    routine = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=2, minutes_per_session=30.0)
    )

    def lifting(rows):
        log = ex.summarize_workouts(rows, anchor_date=ANCHOR, window_days=27)
        return ex.unlogged_lifting_minutes_per_week(routine, log)

    assert lifting(runs) == 60.0
    assert lifting([*runs, *[(label, 30.0)] * sessions]) == minutes
    # Without a run there is nothing to take it out of.
    assert lifting([(label, 30.0)] * sessions) == 0.0


@pytest.mark.parametrize(
    "label",
    [
        *("weightlifting", "weight-lifting", "powerlifting"),
        *("strength-training", "resistance-training"),
    ],
)
def test_every_lifting_label_counts_as_a_logged_lift(label):
    log = ex.summarize_workouts(
        [("running", 60.0), (label, 30.0)], anchor_date=ANCHOR, window_days=27
    )
    assert (log.running_sessions, log.lifting_sessions) == (1, 1)
    # It is known work without aerobic minutes.
    assert log.aerobic_equivalent_minutes_range == pytest.approx((30.0, 30.0))
    assert log.unmapped_labels == ()


def test_a_share_of_workouts_with_lifting_leaves_the_logged_lifts_out():
    rows = [("running", 60.0)] * 12 + [("weightlifting", 30.0)] * 12
    log = ex.summarize_workouts(rows, anchor_date=ANCHOR, window_days=27)
    for share, minutes in ((1.0, 60.0), (0.75, 30.0), (0.5, 0.0)):
        dose = sr.DeclaredDose(share_of_workouts=share, minutes_per_session=20.0)
        routine = sr.SelfReportedRoutine(strength=dose)
        assert ex.unlogged_lifting_minutes_per_week(routine, log) == minutes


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
    assert ex.strength_guideline_gain(before) == ex.strength_guideline_gain(after)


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
    assert ex.strength_guideline_gain(dose) == pytest.approx(
        1.0 - min(1.0, sessions / WEEKS / 2.0)
    )


def test_strength_default_minutes_is_the_items_own_session():
    assert ex.STRENGTH_DEFAULT_MINUTES_PER_SESSION == 20.0
    declared = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=2.0, minutes_per_session=45.0)
    )
    dose = ex.resolve_strength_dose(declared, _log(13))
    assert dose.minutes_per_session == 45.0 and not dose.minutes_per_session_is_default
    assert dose.minutes_per_week == 90.0


@PROPERTY
@given(a=st.floats(0, 400), b=st.floats(0, 400))
def test_more_strength_work_never_raises_the_risk(a, b):
    low, high = sorted((a, b))
    assert ex.msa_log_rr(high) <= ex.msa_log_rr(low) <= 0.0


@PROPERTY
@given(a=st.floats(0.1, 7), b=st.floats(0.1, 7), length=st.floats(1, 120))
def test_more_strength_sessions_never_raise_the_items_gain(a, b, length):
    fewer, more = (
        ex.strength_observed_hr(_declared_strength(sessions * length, sessions))[0]
        for sessions in sorted((a, b))
    )
    assert fewer <= more + 1e-12


@PROPERTY
@given(minutes=st.floats(ex.MSA_NADIR_MIN_PER_WEEK, 1000))
def test_strength_hr_is_exactly_null_past_the_flat_end(minutes):
    hr, sd = ex.strength_observed_hr(_declared_strength(minutes))
    assert hr == 1.0
    assert sd == 0.0


@PROPERTY
@given(minutes=st.just(0.0) | st.floats(0.1, ex.MSA_NADIR_MIN_PER_WEEK * 0.999))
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
    # The mean of the two possible ratios: the engine reads it as a mean.
    assert hr == pytest.approx(p + (1 - p) * 0.83)
    assert sd == pytest.approx(math.sqrt(p * (1 - p)) * -math.log(0.83))
    assert ex.strength_guideline_gain(dose) == pytest.approx(1 - p)
    assert dose.payload()["status"] == "unknown"
    # The stack says nothing about the rest of the routine.
    assert ex.strength_observed_hr(dose, in_stack=True) == (hr, sd)
    assert ex.strength_guideline_gain(dose, in_stack=True) == pytest.approx(1 - p)


def test_a_published_run_does_not_say_that_no_routine_is_declared():
    log = ex.unknown_exercise_baseline(sr.NOT_READ)
    strength, intervals = (
        ex.resolve_strength_dose(None, log),
        ex.resolve_interval_dose(None, log),
    )
    assert strength.reason == intervals.reason == sr.NOT_READ
    for text in (
        ex.strength_personalization(log, strength, 0.9),
        ex.cardio_personalization(log, intervals, (0.0, 2.0), 1.0, 0.9),
    ):
        assert sr.NOT_READ in text and "Declare your" not in text


def test_share_of_workouts_without_a_log_is_unknown():
    log = ex.unknown_exercise_baseline("the health database has no workouts table")
    dose = ex.resolve_strength_dose(EVERY_WORKOUT_LIFTING, log)
    assert not dose.known
    assert "no workouts table" in dose.reason
    per_week = sr.SelfReportedRoutine(strength=sr.DeclaredDose(sessions_per_week=3))
    assert ex.resolve_strength_dose(per_week, log).known


@pytest.mark.parametrize(
    "length, observed_hr", [(10.0, 0.938620), (20.0, 0.8827), (45.0, 0.8827)]
)
def test_a_session_length_counts_when_the_number_of_sessions_is_unknown(
    length, observed_hr
):
    declared = sr.DeclaredDose(share_of_workouts=1.0, minutes_per_session=length)
    log = ex.unknown_exercise_baseline("no log")
    dose = ex.resolve_strength_dose(sr.SelfReportedRoutine(strength=declared), log)
    assert not dose.known and dose.minutes_per_week is None
    payload = dose.payload()
    assert payload["minutes_per_session"] == length
    assert payload["minutes_per_session_is_default"] is False
    hr, _ = ex.strength_observed_hr(dose)
    assert hr == pytest.approx(observed_hr, abs=1e-6)
    text = ex.strength_personalization(log, dose, hr)
    assert f"Two weekly sessions of {length:.0f} minutes" in text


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
    # The rest of the routine is half the guideline, or one and a half times it.
    below, above = (
        ex.aerobic_log_rr(rest + 150.0) - ex.aerobic_log_rr(rest)
        for rest in (75.0, 225.0)
    )
    assert zone2_hr == pytest.approx(
        p_aer * math.exp(above) + (1 - p_aer) * math.exp(below)
    )
    # The stack says nothing about the rest of the routine.
    assert ex.zone2_observed_hr(baseline, in_stack=True)[0] == zone2_hr
    assert ex.zone2_guideline_gain(baseline) == pytest.approx((1 - p_aer) * 0.5)
    summary = ex.exercise_routine_summary(baseline)
    # The other items print this too, and none of them reads the aerobic minutes.
    assert f"is not used ({reason}), so zone 2's value uses a population" in summary
    text = ex.zone2_personalization(baseline, 0.2655, zone2_hr)
    assert "adds 27% of the guideline to the rest of your routine, averaged" in text


def test_missing_workouts_table_flows_to_flagged_specs(tmp_path):
    context = _context(health_db=_db_without_workouts(tmp_path))
    baseline = pg.load_baseline(context)
    assert "workout_log" in pg.needs_input_flags(baseline)
    assert baseline["exercise_90d"]["population_prior"] is not None
    assert baseline["exercise_doses"]["needs_input"] == ["strength", "interval"]
    specs = pg.build_exercise_specs(baseline, context)
    for item_id in EXERCISE_IDS:
        text = specs[item_id].personalization
        assert "is not used" in text or "unknown" in text, item_id
        assert specs[item_id].observed_hr < 1.0, item_id
    assert "population prior" in specs["strength_maintenance"].personalization
    assert "usually its highest value" in specs["hiit_2x_week"].personalization
    assert "Declare your weekly" in specs["hiit_2x_week"].personalization


def test_every_missing_exercise_input_has_a_line_in_the_report(tmp_path):
    """A share of workouts is no number of sessions without a log to count them."""
    no_log = _db_without_workouts(tmp_path)
    counted = replace(EVERY_WORKOUT_LIFTING, intervals=LOW_ROUTINE.intervals)
    for routine, missing in (
        (None, ["Strength routine", "Interval routine", "Workout log"]),
        (
            EVERY_WORKOUT_LIFTING,
            ["Strength routine", "Interval routine", "Workout log"],
        ),
        (counted, ["Strength routine", "Workout log"]),
    ):
        context = _context(health_db=no_log, self_reported_routine=routine)
        baseline = pg.load_baseline(context)
        lines = pg.render_exercise_input_lines(baseline)
        assert [line[2:].split(":")[0] for line in lines] == missing
        flags = pg.needs_input_flags(baseline)
        assert [f for f in flags if "routine" in f or "log" in f] == [
            name.lower().replace(" ", "_") for name in missing
        ]
        assert all("**needs input**" in line for line in lines)
        shares = [line.split("of whom ")[1] for line in lines if "of whom" in line]
        assert shares == ["31% meet the guideline", "47% meet the aerobic guideline"]
    context = _context(self_reported_routine=LOW_ROUTINE)
    assert pg.render_exercise_input_lines(pg.load_baseline(context)) == []


# ---------------------------------------------------------------------------
# Zone 2 volume dose-response
# ---------------------------------------------------------------------------
@PROPERTY
@given(a=st.floats(0, 2000), b=st.floats(0, 2000))
def test_zone2_hr_is_monotone_in_current_volume(a, b):
    low, high = (ex.zone2_change(ex.aerobic_log_rr, x) for x in sorted((a, b)))
    assert low <= high <= 0.0


@PROPERTY
@given(minutes=st.floats(600, 3000))
def test_zone2_hr_is_exactly_null_past_the_end_of_the_curve(minutes):
    assert ex.zone2_change(ex.aerobic_log_rr, minutes) == 0.0


@PROPERTY
@given(minutes=st.floats(0, 599))
def test_zone2_leg_is_nonzero_up_to_four_times_the_guideline(minutes):
    baseline = _aerobic_only(minutes)
    hr, _ = ex.zone2_observed_hr(baseline)
    assert hr < 1.0
    assert (ex.zone2_guideline_gain(baseline) > 0.0) == (
        baseline.aerobic_equivalent_minutes_range[0] < 150.0
    )


def test_zone2_counts_all_aerobic_work_not_only_easy_work():
    """A runner gets the value of 150 minutes on top of the running."""
    for minutes, gain in ((0.0, 1.0), (37.5, 0.5), (75.0, 0.0), (200.0, 0.0)):
        # A vigorous minute counts as two.
        log = _log(13, "running", minutes * WEEKS / 13) if minutes else _aerobic_only(0)
        assert ex.zone2_guideline_gain(log) == pytest.approx(gain, abs=1e-12)
        hr, _ = ex.zone2_observed_hr(log)
        assert math.log(hr) == pytest.approx(
            ex.aerobic_log_rr(2 * minutes + 150.0) - ex.aerobic_log_rr(2 * minutes)
        )


def test_zone2_quality_of_life_does_not_follow_strain():
    assert ex.zone2_guideline_gain(_aerobic_only(0.0)) == pytest.approx(1.0)
    assert ex.zone2_guideline_gain(_aerobic_only(75.0)) == pytest.approx(0.5)
    assert ex.zone2_guideline_gain(_aerobic_only(300.0)) == 0.0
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


def test_zone2_text_states_the_lift_and_run_caveat():
    plain = pg.build_exercise_specs(_fixture_baseline())
    assert "can include lifting" in plain["zone2_cardio_2x_week"].personalization
    baseline = _baseline_for(EVERY_WORKOUT_LIFTING)
    lifted = pg.build_exercise_specs(baseline)
    text = lifted["zone2_cardio_2x_week"].personalization
    minutes = baseline["exercise_90d"]["unlogged_lifting_minutes_per_week"]
    assert minutes > 0
    assert f"doesn't show {minutes:.0f} minutes a week of your routine's" in text
    assert "a session counts as 20 minutes if you gave no length" in text
    for item_id in EXERCISE_IDS:
        summary = lifted[item_id].personalization
        assert "less the lifting that the runs may hold" in summary, item_id
        assert "that the runs may hold" not in plain[item_id].personalization
    walks = ex.zone2_personalization(_log(39, "walking"), 0.0, 0.95)
    assert "Running-labelled" not in walks
    log = _log(39, minutes=30.0)
    text = ex.zone2_personalization(log, 0.0, 0.95)
    assert "Aerobic volume is 180 moderate-equivalent min/week" in text
    assert "adds 0% of the guideline to the rest of your routine. Its" in text


def test_strength_and_zone2_in_one_stack_add_up():
    """Nothing they share is counted down, so the stack is worth both."""
    both = ("strength_maintenance", "zone2_cardio_2x_week")
    items, estimates, specs, context = _protocol(dict.fromkeys(both, "considering"))
    assert {item["id"] for item in items} == set(both)
    alone, together = (
        [pg.evaluate_protocol_state(ids, estimates, specs, context) for ids in states]
        for states in ([[both[0]], [both[1]]], [list(both)])
    )
    assert all(state["total_qaly"] > 0.0 for state in alone)
    assert together[0]["_draws"] == pytest.approx(sum(s["_draws"] for s in alone))


# ---------------------------------------------------------------------------
# Interval and tempo: CRF route, net of the declared interval dose
# ---------------------------------------------------------------------------
def _interval_gain(item_id: str, sessions: float, stack=()) -> float:
    """The fitness the item adds for someone who declares these sessions."""
    routine = sr.SelfReportedRoutine(
        intervals=sr.DeclaredDose(sessions_per_week=sessions)
    )
    dose = ex.resolve_interval_dose(routine, _log(13))
    without, with_item = ex.interval_item_doses(item_id, dose, stack)
    return ex.interval_vo2_gain(with_item) - ex.interval_vo2_gain(without)


@PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), extra=st.floats(0, 20))
def test_interval_leg_is_null_past_two_sessions(item_id, extra):
    gain = _interval_gain(item_id, 2.0 + extra)
    assert gain == 0.0
    assert ex.crf_observed_hr(gain) == 1.0
    assert ex.crf_log_sd_extra(gain) == 0.0


@PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), a=st.floats(0, 20), b=st.floats(0, 20))
def test_interval_hr_is_monotone_in_the_declared_dose(item_id, a, b):
    low, high = sorted((a, b))
    hr_low = ex.crf_observed_hr(_interval_gain(item_id, low))
    hr_high = ex.crf_observed_hr(_interval_gain(item_id, high))
    assert hr_low <= hr_high <= 1.0


@PROPERTY
@given(item_id=st.sampled_from(CARDIO_IDS), sessions=st.floats(0, 1.999))
def test_interval_leg_is_nonzero_below_two_sessions(item_id, sessions):
    gain = _interval_gain(item_id, sessions)
    assert gain > 0.0
    assert ex.crf_observed_hr(gain) < 1.0
    assert ex.crf_log_sd_extra(gain) > 0.0


def test_interval_gain_is_the_plain_milanovic_contrast():
    assert _interval_gain("hiit_2x_week", 0.0) == pytest.approx(1.2)
    assert _interval_gain("hiit_1x_week", 0.0) == pytest.approx(0.6)
    assert _interval_gain("tempo_run_1x_week", 0.0) == pytest.approx(0.3)
    assert _interval_gain("hiit_1x_week", 1.0) == pytest.approx(0.6)
    assert _interval_gain("hiit_2x_week", 1.0) == pytest.approx(0.6)
    assert _interval_gain("tempo_run_1x_week", 1.0) == pytest.approx(0.3)
    assert ex.HIT_GAIN_SD == pytest.approx(
        math.sqrt((0.9 / 1.959963984540054) ** 2 + 0.9**2 + 0.4**2)
    )


def test_third_hiit_session_adds_no_vo2max_over_two():
    for current in (0.0, 0.5, 1.0, 1.5):
        two = _interval_gain("hiit_2x_week", current)
        assert _interval_gain("hiit_3x_week", current) == two


def test_undeclared_intervals_are_priced_as_none_and_flagged():
    dose = ex.resolve_interval_dose(None, _log(13))
    assert not dose.known
    baseline = _fixture_baseline()
    assert "interval" in baseline["exercise_doses"]["needs_input"]
    specs = pg.build_exercise_specs(baseline)
    for item_id in CARDIO_IDS:
        assert ex.interval_item_doses(item_id, dose) == (
            0.0,
            ex.INTERVAL_ITEM_SESSIONS[item_id],
        )
        assert specs[item_id].observed_hr == pytest.approx(
            ex.crf_observed_hr(_interval_gain(item_id, 0.0))
        )
        assert "usually its highest value" in specs[item_id].personalization


@pytest.mark.parametrize(
    "item_id, sessions, gain, loss",
    [
        ("hiit_1x_week", 0.0, 0.0028, 0.0),
        ("hiit_2x_week", 0.0, 0.0045, 0.0),
        ("hiit_3x_week", 0.0, 0.0045, 0.0007),
        ("tempo_run_1x_week", 0.0, 0.0034, 0.0),
        ("hiit_1x_week", 1.0, 0.0017, 0.0),
        # One session and two more make three.
        ("hiit_2x_week", 1.0, 0.0017, 0.0007),
        ("hiit_3x_week", 1.0, 0.0017, 0.0007),
        ("hiit_1x_week", 2.0, 0.0, 0.0007),
        ("hiit_1x_week", 2.5, 0.0, 0.00035),
        ("hiit_3x_week", 3.0, 0.0, 0.0),
        ("tempo_run_1x_week", 1.0, 0.00285, 0.0),
        ("tempo_run_1x_week", 3.0, 0.0020, 0.0),
    ],
)
def test_interval_qol_is_the_dose_with_the_item_minus_the_dose_without(
    item_id, sessions, gain, loss
):
    routine = sr.SelfReportedRoutine(
        intervals=sr.DeclaredDose(sessions_per_week=sessions)
    )
    baseline = {**_baseline_for(routine)}
    # Without a sleep need there is no recovery loss.
    baseline["derived"] = {**baseline["derived"], "sleep_need": 0.0}
    spec = pg.build_exercise_specs(baseline)[item_id]
    headroom = float(baseline["derived"]["hiit_headroom"])
    # A full training load leaves less to gain, and no less to lose.
    assert 0.0 < headroom < 1.0
    assert spec.qol_annual == pytest.approx(headroom * gain)
    assert spec.qol_penalty_annual == pytest.approx(loss)


# ---------------------------------------------------------------------------
# An item is worth the same whether or not the person does it now
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("item_id", CARDIO_IDS)
def test_a_declared_dose_does_not_erase_the_item_that_gives_it(item_id, tmp_path):
    """Declaring what the item already does leaves the item's value as it was."""
    sessions = ex.INTERVAL_ITEM_SESSIONS[item_id]
    routine = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=2.0, minutes_per_session=20.0),
        intervals=sr.DeclaredDose(sessions_per_week=sessions),
    )
    none = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=0.0),
        intervals=sr.DeclaredDose(sessions_per_week=0.0),
    )
    stack = (item_id, "strength_maintenance")
    taking = _specs(_taking(tmp_path, *stack, self_reported_routine=routine))
    starting = _specs(_context(self_reported_routine=none))
    # Declared lifting time comes off the running minutes that zone 2 reads.
    for name in {*EXERCISE_IDS} - {"zone2_cardio_2x_week"}:
        for field in ("observed_hr", "log_sd", "qol_annual", "qol_penalty_annual"):
            assert getattr(taking[name], field) == pytest.approx(
                getattr(starting[name], field)
            ), (name, field)
    assert taking[item_id].observed_hr < 1.0
    assert taking["strength_maintenance"].observed_hr == pytest.approx(0.83)
    assert "in your stack" in taking[item_id].personalization
    assert "in your stack" in taking["strength_maintenance"].personalization


@PROPERTY
@given(
    item_id=st.sampled_from(CARDIO_IDS),
    current=st.floats(0, 14),
    stack=st.sets(st.sampled_from(CARDIO_IDS), max_size=1),
)
def test_an_item_adds_its_sessions_to_the_rest_of_the_routine(item_id, current, stack):
    routine = sr.SelfReportedRoutine(
        intervals=sr.DeclaredDose(sessions_per_week=current)
    )
    dose = ex.resolve_interval_dose(routine, _log(13))
    without, with_item = ex.interval_item_doses(item_id, dose, stack)
    # What the stack gives comes off first: the item itself, or the one it replaces.
    from_stack = sum(ex.INTERVAL_ITEM_SESSIONS[i] for i in stack)
    assert without == max(0.0, current - from_stack)
    assert with_item == without + ex.INTERVAL_ITEM_SESSIONS[item_id]


@SLOW_PROPERTY
@given(
    item_id=st.sampled_from(CARDIO_IDS),
    intervals=st.floats(0, 4),
    strength=st.just(0.0) | st.floats(0, 4),
    length=st.floats(5, 60),
)
def test_dropping_an_item_and_adding_it_back_changes_nothing(
    item_id, intervals, strength, length
):
    """Its value depends on the rest of the routine, not on the stack."""

    def specs(stack, own_intervals, own_strength):
        routine = sr.SelfReportedRoutine(
            strength=sr.DeclaredDose(
                sessions_per_week=strength + own_strength, minutes_per_session=length
            ),
            intervals=sr.DeclaredDose(sessions_per_week=intervals + own_intervals),
        )
        with tempfile.TemporaryDirectory() as folder:
            context = _taking(Path(folder), *stack, self_reported_routine=routine)
            return pg.build_exercise_specs(_baseline_for(routine), context)

    now = specs(
        (item_id, "strength_maintenance"), ex.INTERVAL_ITEM_SESSIONS[item_id], 2.0
    )
    after_the_drop = specs((), 0.0, 0.0)
    for name in (*CARDIO_IDS, "strength_maintenance"):
        for field in ("observed_hr", "log_sd", "qol_annual", "qol_penalty_annual"):
            assert getattr(now[name], field) == pytest.approx(
                getattr(after_the_drop[name], field), abs=1e-12
            ), (name, field)


@PROPERTY
@given(
    rest=st.just(0.0) | st.floats(0.01, 900),
    label=st.sampled_from(["walking", "running", "activity"]),
    lift=st.just(0.0) | st.floats(0, 300),
)
def test_dropping_zone2_and_adding_it_back_changes_nothing(rest, label, lift):
    """Also for a person who runs it, though the log counts those minutes double, and
    when the log can't say how much of it is aerobic."""
    now, after_the_drop = (
        ex.summarize_workouts(
            [(label, minutes * WEEKS / 39)] * 39,
            anchor_date=ANCHOR,
            unlogged_lifting_minutes_per_week=lift,
        )
        if minutes
        else _aerobic_only(0.0)
        for minutes in (rest + 150.0, rest)
    )
    for value in (
        ex.zone2_guideline_gain,
        lambda *a, **k: ex.zone2_observed_hr(*a, **k)[0],
    ):
        assert value(now, in_stack=True) == pytest.approx(
            value(after_the_drop), abs=1e-9
        )


def test_a_stack_holds_one_interval_item(tmp_path):
    """As in the public analyzer."""
    context = _taking(tmp_path, "hiit_2x_week", "tempo_run_1x_week")
    with pytest.raises(ValueError, match="more than one interval item"):
        _specs(context)


@PROPERTY
@given(sessions=st.floats(0.1, 7), length=st.floats(1, 120))
def test_strength_in_the_stack_is_worth_what_it_adds_to_the_rest(sessions, length):
    """The curve at what the person does, less the curve two sessions lower."""
    declared = sr.DeclaredDose(sessions_per_week=sessions, minutes_per_session=length)
    dose = ex.resolve_strength_dose(sr.SelfReportedRoutine(strength=declared), _log(13))
    now, rest = max(sessions, 2.0), max(0.0, sessions - 2.0)
    hr, spread = ex.strength_observed_hr(dose, in_stack=True)
    assert spread == 0.0
    assert math.log(hr) == pytest.approx(
        ex.msa_log_rr(now * length) - ex.msa_log_rr(rest * length), abs=1e-12
    )
    assert ex.strength_guideline_gain(dose, in_stack=True) == pytest.approx(
        ex.msa_guideline_share(now) - ex.msa_guideline_share(rest)
    )


@pytest.mark.parametrize(
    "sessions, length, hr, gain",
    [
        (2.0, 20.0, 0.83, 1.0),
        (2.0, 45.0, 0.83, 1.0),
        (1.0, 60.0, 0.83, 1.0),
        (2.0, 10.0, 0.83**0.5, 1.0),
        (3.0, 20.0, 0.83**0.5, 0.5),
        (3.0, 45.0, 1.0, 0.5),
        (4.0, 20.0, 1.0, 0.0),
    ],
)
def test_strength_in_the_stack_counts_two_sessions_of_their_own_length(
    sessions, length, hr, gain
):
    dose = _declared_strength(sessions * length, sessions)
    assert ex.strength_observed_hr(dose, in_stack=True)[0] == pytest.approx(hr)
    assert ex.strength_guideline_gain(dose, in_stack=True) == pytest.approx(gain)


@pytest.mark.parametrize(
    "minutes, gain",
    [(0.0, 1.0), (75.0, 1.0), (150.0, 1.0), (225.0, 0.5), (300.0, 0.0), (450.0, 0.0)],
)
def test_zone2_in_the_stack_is_worth_the_last_150_minutes(minutes, gain):
    """Past the guideline it adds no quality of life, and still lowers the risk."""
    log = _aerobic_only(minutes)
    assert ex.zone2_guideline_gain(log, in_stack=True) == pytest.approx(gain, abs=1e-12)
    now, rest = max(minutes, 150.0), max(0.0, minutes - 150.0)
    hr, _ = ex.zone2_observed_hr(log, in_stack=True)
    assert math.log(hr) == pytest.approx(
        ex.aerobic_log_rr(now) - ex.aerobic_log_rr(rest)
    )
    assert hr < 1.0


@pytest.mark.parametrize(
    "running, walking, activity, lifting, rests",
    [
        (150, 0, 0, 0, (0, 0)),
        (0, 150, 0, 0, (0, 0)),
        (210, 0, 0, 0, (120, 120)),
        (75, 0, 0, 0, (0, 0)),  # less than the item, so none is left
        # Ten minutes are left, of walking or of running.
        (60, 100, 0, 0, (10, 20)),
        (150, 150, 0, 0, (150, 300)),
        # The activity is no aerobic work, or it holds the item.
        (100, 0, 200, 0, (0, 250)),
        # Some of the running is lifting, or none of it is.
        (200, 0, 0, 40, (20, 100)),
        (200, 0, 0, 500, (0, 100)),
        # With 60 minutes of the run lifting, only 40 can be the item.
        (100, 300, 0, 60, (190, 350)),
    ],
)
def test_the_stacks_zone2_comes_off_the_log_at_its_weight_there(
    running, walking, activity, lifting, rests
):
    minutes = {"running": running, "walking": walking, "activity": activity}
    log = ex.summarize_workouts(
        _weekly(*((label, float(m)) for label, m in minutes.items() if m)),
        anchor_date=ANCHOR,
        unlogged_lifting_minutes_per_week=lifting,
    )
    assert ex.zone2_rest_range(log, in_stack=True) == pytest.approx(rests)
    assert ex.zone2_rest_range(log) == log.aerobic_equivalent_minutes_range
    text = ex.zone2_personalization(log, 0.0, 1.0, in_stack=True)
    assert ("that you run counts double" in text) == (running > 0)


@PROPERTY
@given(
    running=st.floats(0, 600),
    walking=st.floats(0, 600),
    share=st.just(0.0) | st.just(1.0) | st.floats(0, 1),
)
def test_every_way_to_take_zone2_off_the_log_is_in_the_range(running, walking, share):
    least, most = max(0.0, 150.0 - walking), min(150.0, running)
    assume(least <= most)
    run = least + share * (most - least)
    rest = 2 * (running - run) + walking - (150.0 - run)
    rows = [("running", running * WEEKS), ("walking", walking * WEEKS)]
    log = ex.summarize_workouts([r for r in rows if r[1] > 0], anchor_date=ANCHOR)
    low, high = ex.zone2_rest_range(log, in_stack=True)
    assert low - 1e-6 <= rest <= high + 1e-6
    if share in (0.0, 1.0):
        assert rest == pytest.approx(low if share else high, abs=1e-6)


@PROPERTY
@given(
    rows=st.lists(
        st.tuples(label_strategy, st.floats(1, 400)), min_size=1, max_size=20
    ),
    extra=st.tuples(label_strategy, st.floats(1, 400)),
    lift=st.floats(0, 120),
    in_stack=st.booleans(),
)
def test_more_work_never_leaves_less_beside_zone2(rows, extra, lift, in_stack):
    before, after = (
        ex.zone2_rest_range(
            ex.summarize_workouts(
                log, anchor_date=ANCHOR, unlogged_lifting_minutes_per_week=lift
            ),
            in_stack=in_stack,
        )
        for log in (rows, [*rows, extra])
    )
    assert before[0] <= before[1] + 1e-9
    assert before[0] <= after[0] + 1e-9 and before[1] <= after[1] + 1e-9


def _exercise_table(tmp_path, sessions, *stack):
    """The decision table for these items, by id, and its printed text."""
    routine = sr.SelfReportedRoutine(
        intervals=sr.DeclaredDose(sessions_per_week=sessions)
    )
    context = _taking(tmp_path, *stack, self_reported_routine=routine)
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
    specs = pg.build_exercise_specs(baseline, context)
    items = [
        {**item, "status": "taking" if item["id"] in stack else "considering"}
        for item in pg.load_protocol_items(context)
        if item["id"] in EXERCISE_IDS
    ]
    estimates = {
        item["id"]: pg.estimate_item(
            item, specs[item["id"]], baseline, context, include_draws=True
        )
        for item in items
    }
    table = pg.build_state_marginal_decision_table(items, estimates, specs, context)
    text = "\n".join(pg.render_state_marginal_decision_table(table))
    return {row["id"]: row for row in table}, text


def test_an_added_interval_item_takes_the_place_of_the_one_in_the_stack(tmp_path):
    """Swapping two sessions for three is a small loss, not a second gain."""
    rows, text = _exercise_table(tmp_path, 2.0, "hiit_2x_week", "strength_maintenance")
    swap = rows["hiit_3x_week"]
    assert (swap["action"], swap["replaces"]) == ("swap", ["hiit_2x_week"])
    assert swap["delta_qaly"] < 0.0
    assert "HIIT 3x/week (replaces HIIT 2x/week)" in text
    strength = rows["strength_maintenance"]
    assert (strength["action"], strength["replaces"]) == ("drop", [])


def test_a_swap_keeps_the_sessions_the_person_does_apart_from_the_item(tmp_path):
    """Three sessions with two from the item: one a week instead leaves two."""
    rows, _ = _exercise_table(tmp_path, 3.0, "hiit_2x_week")
    assert rows["hiit_2x_week"]["delta_qaly"] < 0.0
    # Two sessions a week lose no fitness and save the third session's cost.
    assert rows["hiit_1x_week"]["action"] == "swap"
    assert rows["hiit_1x_week"]["delta_qaly"] > 0.0


def test_zone2_and_an_interval_item_go_together(tmp_path):
    """Volume and intensity: neither takes the other's place."""
    rows, _ = _exercise_table(tmp_path, 0.0, "zone2_cardio_2x_week")
    assert rows["zone2_cardio_2x_week"]["action"] == "drop"
    assert rows["zone2_cardio_2x_week"]["delta_qaly"] < 0.0
    for item_id in CARDIO_IDS:
        assert (rows[item_id]["action"], rows[item_id]["replaces"]) == ("add", [])
        assert rows[item_id]["delta_qaly"] > 0.0
    ids = ["zone2_cardio_2x_week", "hiit_2x_week"]
    assert pg.state_transition_actions(ids[:1], ids[1:])["swap"] == []


def test_every_personal_path_lets_zone2_and_an_interval_item_go_together():
    context = _context()
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
    specs = pg.build_exercise_specs(baseline, context)
    ids = ["zone2_cardio_2x_week", "hiit_2x_week", "hiit_3x_week"]
    items = [
        {**item, "status": "considering"}
        for item in pg.load_protocol_items(context)
        if item["id"] in ids
    ]
    estimates = {
        item["id"]: pg.estimate_item(
            item, specs[item["id"]], baseline, context, include_draws=True
        )
        for item in items
    }
    best = pg.build_protocol_optimizers(items, estimates, specs, context)["qaly"]
    assert best["actions_from_current"]["add"] == sorted(ids[:2])
    overlay = {
        item_id: pg.apply_spec_to_catalog_entry(CATALOG[item_id], specs[item_id])
        for item_id in ids
    }
    config = AnalysisConfig(profile=pg.declared_profile(context), n_simulations=64)
    analyze(config, current_stack=ids[:2], catalog_entries=overlay)
    with pytest.raises(ValueError, match="mutually exclusive"):
        analyze(config, current_stack=ids[1:], catalog_entries=overlay)
    universe, excluded = sleep_stack.select_sleep_stack_universe(
        [{**item, "status": "taking"} for item in items if item["id"] in ids[:2]],
        estimates,
        universe_ids=["hiit_2x_week"],
    )
    assert (universe, excluded) == (["hiit_2x_week"], [])


@pytest.mark.parametrize("routine", [None, EVERY_WORKOUT_LIFTING])
@pytest.mark.parametrize("with_log", [True, False])
def test_the_text_says_which_items_are_in_the_stack(routine, with_log, tmp_path):
    changes = {"self_reported_routine": routine}
    if not with_log:
        changes["health_db"] = _db_without_workouts(tmp_path)
    held = ("zone2_cardio_2x_week", "hiit_2x_week", "strength_maintenance")
    idle, taking = (
        _specs(_context(**changes)),
        _specs(_taking(tmp_path, *held, **changes)),
    )
    for item_id in held:
        assert "in your stack" not in idle[item_id].personalization, item_id
        assert "The item is in your stack" in taking[item_id].personalization, item_id


def test_the_texts_give_the_amounts_beside_the_stack(tmp_path):
    routine = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=4.0, minutes_per_session=10.0),
        intervals=sr.DeclaredDose(sessions_per_week=1.0),
    )
    held = ("strength_maintenance", "hiit_1x_week")
    idle = _specs(_context(self_reported_routine=routine))
    taking = _specs(_taking(tmp_path, *held, self_reported_routine=routine))
    change = "comes to {} {} a week, and the item brings that to {}."
    fitness = "work is {} mL/kg/min (observed HR {} before"
    for specs, minutes, sessions, gain in (
        (idle, (40, 60), (1, 3), ("0.60", "0.980")),
        (taking, (20, 40), (0, 2), ("1.20", "0.961")),
    ):
        text = specs["strength_maintenance"].personalization
        assert change.format(minutes[0], "minutes", minutes[1]) in text
        text = specs["hiit_2x_week"].personalization
        assert change.format(sessions[0], "interval sessions", sessions[1]) in text
        assert fitness.format(*gain) in text


@pytest.mark.parametrize(
    "declared, clause",
    [
        (
            sr.DeclaredDose(share_of_workouts=0.5),
            "you report strength work at 50% of workouts, which at the logged 3.0 "
            "sessions a week is 1.5 sessions a week at 20 min per session (a default; "
            "none declared), ~30 min a week",
        ),
        (
            sr.DeclaredDose(sessions_per_week=2.0, minutes_per_session=45.0),
            "you report 2.0 strength sessions a week at 45 min per session, "
            "~90 min a week",
        ),
    ],
)
def test_the_text_repeats_the_declared_routine(declared, clause):
    routine = sr.SelfReportedRoutine(strength=declared)
    assert ex.describe_dose(ex.resolve_strength_dose(routine, _log(39))) == clause


def test_the_text_gives_both_ends_of_the_aerobic_range():
    """An hour of running a week, and half an hour that may be aerobic."""
    rows = [("running", 60.0), ("activity", 30.0)] * 13
    log = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    # The whole volume, also when the item is part of it.
    for in_stack, item in ((False, "150 minutes a week."), (True, "in your stack, ")):
        text = ex.zone2_personalization(log, 0.0, 0.95, in_stack=in_stack)
        assert "with 120-150 moderate-equivalent aerobic minutes a week" in text
        assert (
            "Aerobic volume is 120-150 moderate-equivalent min/week against the "
            f"150-minute guideline. The item is {item}"
        ) in text


def test_a_long_week_is_written_out():
    text = ex.describe_change((1000.0, 1040.04), "minutes a week")
    assert "comes to 1000 minutes a week" in text and text.endswith("to 1040.")


@pytest.mark.parametrize("sessions", [None, 2.0])
def test_the_run_reads_the_stack_for_zone2_and_says_what_a_swap_replaces(
    sessions, tmp_path
):
    routine = (
        None
        if sessions is None
        else sr.SelfReportedRoutine(
            intervals=sr.DeclaredDose(sessions_per_week=sessions)
        )
    )
    idle = _specs(_context(self_reported_routine=routine))
    taking = _specs(
        _taking(
            tmp_path,
            "zone2_cardio_2x_week",
            "hiit_2x_week",
            self_reported_routine=routine,
        )
    )
    log = ex.exercise_baseline_from_payload(_fixture_baseline()["exercise_90d"])
    assert log.volume_known
    hrs = [ex.zone2_observed_hr(log, in_stack=held)[0] for held in (False, True)]
    zone2 = "zone2_cardio_2x_week"
    assert [idle[zone2].observed_hr, taking[zone2].observed_hr] == hrs
    assert hrs[0] != hrs[1]
    gains = [ex.zone2_guideline_gain(log, in_stack=held) for held in (False, True)]
    assert gains[0] < gains[1]
    for specs, gain in zip((idle, taking), gains):
        assert specs[zone2].qol_annual == pytest.approx(0.0018 * gain)
        assert f"It adds {gain:.0%} of the guideline" in specs[zone2].personalization
    for item_id in CARDIO_IDS:
        text = taking[item_id].personalization
        replaces = item_id != "hiit_2x_week"
        assert ("would replace one in your stack" in text) == replaces
        assert ("The item is in your stack" in text) == (not replaces)


def _protocol(statuses):
    """The protocol items with these statuses, their estimates and their specs."""
    context = _context()
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
    specs = {
        **pg.build_specs(baseline, context),
        **pg.build_additional_specs(baseline, context),
    }
    items = [
        {**item, "status": statuses[item["id"]]}
        for item in pg.load_protocol_items(context)
        if item["id"] in statuses
    ]
    estimates = {
        item["id"]: pg.estimate_item(
            item, specs[item["id"]], baseline, context, include_draws=True
        )
        for item in items
    }
    return items, estimates, specs, context


@pytest.mark.parametrize(
    "new_id, taken",
    [
        ("doxepin_3mg", ("trazodone_50mg",)),
        ("doxepin_3mg", ("trazodone_50mg", "suvorexant_10mg")),
        ("oral_appliance_custom", ("apap_nightly",)),
    ],
)
def test_a_new_item_takes_the_place_of_any_of_its_group_in_the_stack(new_id, taken):
    """A swap also saves what the replaced items cost."""
    statuses = {**dict.fromkeys(taken, "taking"), new_id: "considering"}
    items, estimates, specs, context = _protocol(statuses)
    table = pg.build_state_marginal_decision_table(items, estimates, specs, context)
    swap = next(row for row in table if row["id"] == new_id)
    assert (swap["action"], sorted(swap["replaces"])) == ("swap", sorted(taken))
    new, old = (
        pg.evaluate_protocol_state(ids, estimates, specs, context)
        for ids in ([new_id], swap["replaces"])
    )
    assert old["modeled_total_cost"] > 0.0
    assert swap["delta_cost"] == pytest.approx(
        new["modeled_total_cost"] - old["modeled_total_cost"], abs=0.01
    )
    assert swap["delta_qaly"] == round(float(np.mean(new["_draws"] - old["_draws"])), 4)


def test_the_best_stack_is_compared_with_everything_the_person_takes():
    """Two sleeping pills can be in the stack, and the best stack has one at most."""
    pills = {"trazodone_50mg": "taking", "doxepin_3mg": "testing"}
    items, estimates, specs, context = _protocol(pills)
    best = pg.optimize_protocol_state(
        items, estimates, specs, context, objective="qaly"
    )
    assert set(best["initial_state"]["item_ids"]) == set(pills)
    kept = set(best["recommended_state"]["item_ids"])
    assert len(kept) <= 1
    actions = best["actions_from_current"]
    assert (actions["add"], set(actions["drop"])) == ([], set(pills) - kept)
    now, then = (
        pg.evaluate_protocol_state(ids, estimates, specs, context)
        for ids in (list(pills), sorted(kept))
    )
    gain = float(np.mean(then["_draws"] - now["_draws"]))
    assert gain > 0.0
    assert best["delta_qaly"] == round(gain, 4)


@pytest.mark.parametrize("objective", ["qaly", "net_benefit"])
def test_the_steps_lead_from_the_start_of_the_search_to_the_best_stack(objective):
    """The start leaves out the second sleeping pill, and the result says so."""
    pills = {"trazodone_50mg": "taking", "doxepin_3mg": "testing"}
    items, estimates, specs, context = _protocol(pills)
    best = pg.optimize_protocol_state(
        items, estimates, specs, context, objective=objective
    )
    (left_out,) = best["search_starts_without"]
    held = set(pills) - {left_out}
    for step in best["path"]:
        held = (held | set(step["actions"]["add"])) - set(step["actions"]["drop"])
    assert held == set(best["recommended_state"]["item_ids"])
    whole, start = (
        pg.evaluate_protocol_state(ids, estimates, specs, context)
        for ids in (list(pills), [i for i in pills if i != left_out])
    )
    for key, rounding, read in (
        ("delta_qaly", 1e-4, lambda state: float(np.mean(state["_draws"]))),
        ("delta_cost", 0.01, pg.protocol_state_cost),
    ):
        steps = sum(step[key] for step in best["path"])
        assert best[key] == pytest.approx(
            read(start) - read(whole) + steps, abs=rounding * (len(best["path"]) + 1)
        )
    # The net benefit counts from the whole stack too, not from that start.
    end = pg.evaluate_protocol_state(
        best["recommended_state"]["item_ids"], estimates, specs, context
    )
    gain = pg.protocol_state_qaly(end) - pg.protocol_state_qaly(whole)
    spent = pg.protocol_state_cost(end) - pg.protocol_state_cost(whole)
    assert best["delta_net_benefit"] == pytest.approx(
        gain * best["wtp"] - spent, abs=0.01
    )
    table = "\n".join(pg.render_protocol_optimizer_table({objective: best}))
    assert f"starts without {pg.CATALOG[left_out].name}, and" in table


def test_a_stack_without_a_clash_starts_the_search_whole():
    items, estimates, specs, context = _protocol({"trazodone_50mg": "taking"})
    best = pg.optimize_protocol_state(items, estimates, specs, context)
    assert best["search_starts_without"] == []
    table = pg.render_protocol_optimizer_table({"net_benefit": best})
    assert len(table) == 3


def test_the_report_shows_every_swap():
    """The decision lists send the reader to the swap rows for the difference."""

    def row(action, name):
        numbers = dict.fromkeys(
            ("delta_qaly", "delta_days", "p_positive", "delta_cost"), 0.0
        )
        return {
            **numbers,
            "action": action,
            "name": name,
            "replaces": ["hiit_1x_week", "hiit_2x_week"] if action == "swap" else [],
            "cost_per_qaly": None,
            "cost_label": "flat",
            "state_interaction_delta_qaly": 0.0,
        }

    rows = [row("add", f"Added {n}") for n in range(40)]
    rows[35] = row("swap", "Swapped")
    shown = pg.marginal_rows_shown(rows)
    assert shown == [*rows[:30], rows[35]]
    table = "\n".join(pg.render_state_marginal_decision_table(shown))
    assert "Swapped (replaces HIIT 1x/week and HIIT 2x/week)" in table


# ---------------------------------------------------------------------------
# The loss of a third interval session
# ---------------------------------------------------------------------------
@PROPERTY
@given(a=st.floats(0, 1), b=st.floats(0, 1), u=st.floats(0, 7), v=st.floats(0, 7))
def test_the_loss_grows_with_sleep_need_and_the_third_session(a, b, u, v):
    low, high = sorted((a, b))
    fewer, more = sorted((u, v))
    loss = ex.interval_loss
    assert 0.0 <= loss(more, low) <= loss(more, high)
    assert loss(fewer, high) <= loss(more, high) <= loss(3.0, 1.0)
    assert loss(min(more, 2.0), high) == 0.0
    assert loss(3.0, 0.0) == 0.0007
    assert loss(3.0, 1.0) == pytest.approx(0.0015)


@pytest.mark.parametrize(
    "sessions, added", [(0.0, 1.0), (2.0, 1.0), (2.5, 0.5), (3.0, 0.0)]
)
def test_the_loss_is_for_the_part_of_the_third_session_added(sessions, added):
    baseline = {**_fixture_baseline()}
    baseline["derived"] = {**baseline["derived"], "sleep_need": 1.0}
    routine = sr.SelfReportedRoutine(
        intervals=sr.DeclaredDose(sessions_per_week=sessions)
    )
    context = _context(self_reported_routine=routine)
    spec = pg.build_exercise_specs(baseline, context)["hiit_3x_week"]
    assert spec.qol_penalty_annual == pytest.approx(0.0015 * added)


@SLOW_PROPERTY
@given(a=st.floats(0, 1), b=st.floats(0, 1))
def test_hiit_3x_spec_penalty_grows_with_sleep_need(a, b):
    low, high = sorted((a, b))
    baseline = _fixture_baseline()

    def qol(sleep_need):
        derived = {**baseline["derived"], "sleep_need": sleep_need}
        specs = pg.build_exercise_specs({**baseline, "derived": derived})
        spec = specs["hiit_3x_week"]
        return spec.qol_annual - spec.qol_penalty_annual

    assert qol(low) >= qol(high)


# ---------------------------------------------------------------------------
# Spec level: mortality legs reach the simulation, null stays exact
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case", ["declared_low", "declared_full", "undeclared", "no_log"]
)
def test_specs_carry_mortality_legs_through_the_engine(case, tmp_path):
    if case == "declared_low":
        context = _context(self_reported_routine=LOW_ROUTINE)
    elif case == "declared_full":
        context = _context(self_reported_routine=EVERY_WORKOUT_LIFTING)
    elif case == "undeclared":
        context = _context()
    else:
        context = _context(health_db=_db_without_workouts(tmp_path))
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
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
            spec, item_id, sleep_estimate=sleep_estimate, person=context.person
        )
        if spec.observed_hr < 1.0:
            assert entry.has_direct_mortality_effect, item_id
            assert result["mortality_qaly"] > 0.0, item_id
        else:
            assert spec.observed_hr == 1.0
            assert not entry.has_direct_mortality_effect, item_id
            assert result["mortality_qaly"] == 0.0, item_id
    for item_id in ("strength_maintenance", *CARDIO_IDS):
        flat = case == "declared_full"
        assert (specs[item_id].observed_hr == 1.0) == flat, item_id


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
        assert (specs[item_id].qol_annual > 0.0) == (item_id == "tempo_run_1x_week")


def test_apply_spec_flag_overrides_only_when_set_and_non_null():
    base = CATALOG["zone2_cardio_2x_week"]
    assert not base.has_direct_mortality_effect
    claim = pg.StackSpec(
        base.id,
        person=pg.RiskFactorPerson(100, pg.PROFILE),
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


# ---------------------------------------------------------------------------
# Generated text
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("routine", [None, EVERY_WORKOUT_LIFTING, LOW_ROUTINE])
def test_no_exercise_text_claims_a_daily_routine(routine):
    """No routine claim the inputs do not support; none of them says "daily"."""
    context = _context(self_reported_routine=routine)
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


@pytest.mark.parametrize("item_id", EXERCISE_IDS)
def test_a_public_note_says_what_the_item_does_in_plain_words(item_id):
    """The public site shows these notes."""
    entry = CATALOG[item_id]
    for word in ("CRF", "mortality leg", "generic entry", "personal run", "per-MET"):
        assert word not in entry.notes, word
    assert ("no effect on mortality" in entry.notes) != (entry.hr_observed < 1.0)
    assert "mortality" in entry.notes


def test_text_is_generated_from_the_declared_routine():
    specs = pg.build_exercise_specs(_baseline_for(EVERY_WORKOUT_LIFTING))
    strength = specs["strength_maintenance"].personalization
    assert "you report strength work at every workout" in strength
    assert "a default; none declared" in strength
    assert "The item's observed HR is 1.000" in strength
    hiit = specs["hiit_2x_week"].personalization
    assert "you report interval work at every workout" in hiit
    assert "The rest of your routine comes to" in hiit
    undeclared = pg.build_exercise_specs(_fixture_baseline())
    assert (
        "strength routine is unknown"
        in undeclared["strength_maintenance"].personalization
    )
    assert "interval routine is unknown" in undeclared["hiit_2x_week"].personalization


# ---------------------------------------------------------------------------
# Generic catalog entries
# ---------------------------------------------------------------------------
# The items' own spread, before the fitness gain's uncertainty is added.
BASE_LOG_SD = {
    "hiit_1x_week": 0.06,
    "hiit_2x_week": 0.07,
    "hiit_3x_week": 0.08,
    "tempo_run_1x_week": 0.06,
}


def test_generic_catalog_entries_carry_sourced_mortality_legs():
    for item_id in CARDIO_IDS:
        entry = CATALOG[item_id]
        gain = _interval_gain(item_id, 0.0)
        assert entry.has_direct_mortality_effect
        assert entry.hr_observed == pytest.approx(ex.crf_observed_hr(gain))
        assert entry.hr_observed < 1.0
        assert entry.log_sd == pytest.approx(
            ex.combine_log_sd(BASE_LOG_SD[item_id], ex.crf_log_sd_extra(gain))
        )
    two, three = CATALOG["hiit_2x_week"], CATALOG["hiit_3x_week"]
    assert "same observed mortality ratio, with more uncertainty" in three.notes
    assert three.hr_observed == two.hr_observed and three.log_sd > two.log_sd
    strength = CATALOG["strength_maintenance"]
    assert strength.has_direct_mortality_effect
    # Shailendra 2022: 0.85 (95% CI 0.77 to 0.93).
    assert strength.hr_observed == GENERIC_STRENGTH_HR == 0.85
    assert strength.log_sd == pytest.approx(0.0482, abs=1e-4)
    # One strength QoL value serves the generic entry and the protocol path.
    assert strength.qol_annual == ex.STRENGTH_QOL_AT_GUIDELINE == 0.0003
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


def test_public_exercise_mortality_effects_are_graded_as_cohort_studies():
    """So the 30% cut for publication bias applies, not the 20% of a trial."""
    for item_id in (*CARDIO_IDS, "strength_maintenance"):
        # The fallback is for an item with no grade of its own.
        shrinkage = CATALOG[item_id].effective_pub_bias_shrinkage(fallback=0.0)
        assert shrinkage == 0.30, item_id


def test_only_exercise_items_take_the_exercise_adjustments():
    """An active person gains less from exercise, and no less from a supplement."""
    for item_id, entry in CATALOG.items():
        category = "exercise" if item_id in EXERCISE_IDS else "diet"
        assert entry.to_intervention().category == category, item_id


def test_an_item_at_the_persons_own_dose_takes_no_activity_adjustment(monkeypatch):
    """The overlay already compares the item with what the person does."""
    context = _context(self_reported_routine=LOW_ROUTINE)
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
    specs = pg.build_exercise_specs(baseline, context)
    simulated = []
    simulate = pg.simulate_qaly_profile_vectorized

    def seen(intervention, *args, **kwargs):
        simulated.append(intervention.category)
        return simulate(intervention, *args, **kwargs)

    monkeypatch.setattr(pg, "simulate_qaly_profile_vectorized", seen)
    for item_id in EXERCISE_IDS:
        entry = pg.apply_spec_to_catalog_entry(CATALOG[item_id], specs[item_id])
        category = entry.to_intervention().category
        pg.simulate_structured_qaly(
            specs[item_id],
            item_id,
            sleep_estimate=pg.protocol_sleep_estimate_from_baseline_dict(baseline),
            person=context.person,
        )
        assert simulated.pop() == category
        for level in ("sedentary", "light", "moderate", "active"):
            profile = Profile(40, "male", "obese", "never", False, activity_level=level)
            assert get_intervention_modifier(profile, category) == 1.0, item_id


def test_the_personal_spread_adds_the_dose_and_fitness_uncertainty():
    base = {**BASE_LOG_SD, "strength_maintenance": 0.04, "zone2_cardio_2x_week": 0.05}
    none = sr.SelfReportedRoutine(
        strength=sr.DeclaredDose(sessions_per_week=0.0),
        intervals=sr.DeclaredDose(sessions_per_week=0.0),
    )
    declared, undeclared = (
        _specs(_context(self_reported_routine=none)),
        _specs(_context()),
    )
    for item_id in CARDIO_IDS:
        extra = ex.crf_log_sd_extra(_interval_gain(item_id, 0.0))
        for specs in (declared, undeclared):
            assert specs[item_id].log_sd == pytest.approx(
                math.hypot(base[item_id], extra)
            )
    # A declared strength dose adds no spread. An unknown one does.
    assert declared["strength_maintenance"].log_sd == pytest.approx(0.04)
    p = ex.POPULATION_SHARE_MEETING_MSA
    spread = math.sqrt(p * (1 - p)) * math.log(0.83)
    assert undeclared["strength_maintenance"].log_sd == pytest.approx(
        math.hypot(0.04, spread)
    )
    log = pg.exercise_inputs_from_baseline(_fixture_baseline(), _context())[0]
    assert declared["zone2_cardio_2x_week"].log_sd == pytest.approx(
        math.hypot(0.05, ex.zone2_observed_hr(log)[1])
    )


def test_the_published_figures_are_the_ones_in_the_papers():
    # Momma 2022: 0.83 at 40 minutes a week, and no more gain past it.
    for minutes, rr in ((0, 1.0), (40, 0.83), (90, 0.83)):
        assert math.exp(ex.msa_log_rr(minutes)) == pytest.approx(rr)
    # Lang 2024: 0.89 per MET, and Jette 1990: 3.5 mL/kg/min to a MET.
    assert ex.crf_observed_hr(3.5) == pytest.approx(0.89)
    # Arem 2015, by multiple of the 150-minute guideline.
    for multiple, hr in (
        (0, 1.0),
        (0.5, 0.80),
        (1.5, 0.69),
        (2.5, 0.63),
        (4, 0.61),
        (12, 0.61),
    ):
        assert math.exp(ex.aerobic_log_rr(150 * multiple)) == pytest.approx(hr)
    # NCHS Data Brief 443.
    assert ex.POPULATION_SHARE_MEETING_AEROBIC == 0.469
    assert ex.POPULATION_SHARE_MEETING_MSA == 0.310


def test_strength_and_aerobic_work_together_match_the_joint_estimate():
    """Momma 2022: 0.60 (95% CI 0.54 to 0.67) for both against neither."""
    both = ex.msa_log_rr(40) + ex.aerobic_log_rr(225)
    assert 0.54 <= math.exp(both) <= 0.67


def test_protocol_strength_qol_with_no_lifting_equals_the_generic_entry():
    routine = sr.SelfReportedRoutine(strength=sr.DeclaredDose(sessions_per_week=0.0))
    spec = pg.build_exercise_specs(_baseline_for(routine))["strength_maintenance"]
    assert spec.qol_annual == CATALOG["strength_maintenance"].qol_annual


@pytest.mark.parametrize("item_id", ["strength_maintenance", "hiit_2x_week"])
def test_drop_is_negated_add_for_exercise_mortality_legs(item_id):
    config = AnalysisConfig(
        profile=Profile(40, "male", "normal", "never", False, False),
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
    sliced = ex.range_values(response, low, high)
    assert sliced.mean() == pytest.approx(values.mean(), abs=1e-6)
    assert sliced.std() == pytest.approx(values.std(), abs=1e-5)


@pytest.mark.parametrize("low, high", [(0.0, 300.0), (50.0, 500.0), (140.0, 160.0)])
def test_zone2_is_averaged_over_the_whole_range_of_the_log(low, high):
    """Not worked out at one end: the low end alone overstates the item."""
    log = replace(_aerobic_only(low), aerobic_equivalent_minutes_range=(low, high))
    doses = [low + (high - low) * (i + 0.5) / 500 for i in range(500)]
    ratios = [
        math.exp(ex.aerobic_log_rr(dose + 150.0) - ex.aerobic_log_rr(dose))
        for dose in doses
    ]
    hr, spread = ex.zone2_observed_hr(log)
    assert hr == pytest.approx(sum(ratios) / len(ratios), abs=1e-4)
    assert spread > 0.0
    at_the_ends = [ex.zone2_observed_hr(_aerobic_only(end))[0] for end in (low, high)]
    assert at_the_ends[0] < hr < at_the_ends[1]
    gains = [max(0.0, min(150.0, dose + 150.0) - dose) / 150.0 for dose in doses]
    assert ex.zone2_guideline_gain(log) == pytest.approx(
        sum(gains) / len(gains), abs=1e-3
    )


def test_a_routine_in_the_context_wins_over_the_baselines():
    baseline = _baseline_for(LOW_ROUTINE)
    routine = sr.SelfReportedRoutine(intervals=sr.DeclaredDose(sessions_per_week=5.0))
    declared = pg.build_exercise_specs(
        baseline, _context(self_reported_routine=routine)
    )
    for item_id in CARDIO_IDS:
        assert declared[item_id].observed_hr == 1.0, item_id
        assert pg.build_exercise_specs(baseline)[item_id].observed_hr < 1.0, item_id


def test_a_routine_with_other_lifting_needs_its_own_baseline():
    """The baseline's aerobic range has the lifting taken out of the runs already."""
    longer = replace(
        EVERY_WORKOUT_LIFTING,
        strength=sr.DeclaredDose(share_of_workouts=1.0, minutes_per_session=30.0),
    )
    for routine in (None, EVERY_WORKOUT_LIFTING, longer):
        context = _context(self_reported_routine=routine)
        assert pg.build_exercise_specs(_baseline_for(routine), context)
        for other in (EVERY_WORKOUT_LIFTING, longer):
            if other is not routine:
                with pytest.raises(ValueError, match="load the baseline with this"):
                    pg.build_exercise_specs(
                        _baseline_for(routine), _context(self_reported_routine=other)
                    )
    # The log shows more lifts than this routine has, so no run holds one.
    context = _context(self_reported_routine=LOW_ROUTINE)
    assert pg.build_exercise_specs(_baseline_for(None), context)
    # A log that gives no aerobic volume has no lifting to take out.
    context = _context(self_reported_routine=longer)
    for log in (ex.unknown_exercise_baseline("no log"), _log(39, minutes=None)):
        baseline = {**_baseline_for(None), "exercise_90d": log.payload()}
        assert pg.build_exercise_specs(baseline, context)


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


# ---------------------------------------------------------------------------
# A session with no length is not zero minutes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("missing", [None, "", "unknown", math.nan, -5.0, 0, 0.0])
def test_a_log_with_no_lengths_uses_the_population_prior(missing):
    baseline = _log(39, minutes=missing)
    unknown = ex.unknown_exercise_baseline("no log")
    assert baseline.known and not baseline.volume_known
    assert baseline.workout_sessions_per_week == pytest.approx(39 / WEEKS)
    assert ex.zone2_observed_hr(baseline) == ex.zone2_observed_hr(unknown)
    assert ex.zone2_guideline_gain(baseline) == ex.zone2_guideline_gain(unknown)
    text = ex.zone2_personalization(baseline, 0.5, 0.96)
    assert "none of its sessions has a length" in text and "prior" in text
    read = ex.exercise_baseline_from_payload(baseline.payload())
    assert read.payload() == baseline.payload() and not read.volume_known


def test_a_log_with_no_lengths_is_listed_as_a_missing_input(tmp_path):
    path = tmp_path / "no-lengths.sqlite"
    shutil.copyfile(os.environ["OPTIQAL_HEALTH_DB"], path)
    assert "workout_log" not in pg.needs_input_flags(_fixture_baseline())
    conn = sqlite3.connect(path)
    conn.execute("UPDATE workouts SET duration_min = NULL")
    conn.commit()
    conn.close()
    baseline = pg.load_baseline(_context(health_db=path))
    assert baseline["exercise_90d"]["known"] is True
    assert "workout_log" in pg.needs_input_flags(baseline)


@pytest.mark.parametrize("days", [0, 5, 90])
def test_a_log_too_short_to_read_keeps_its_window(days):
    unknown = ex.unknown_exercise_baseline("it is too short", ANCHOR, days)
    assert ex.exercise_baseline_from_payload(unknown.payload()) == unknown


@pytest.mark.parametrize("minutes", [30.0, None])
def test_the_text_counts_the_anchor_date_in_the_window(minutes):
    text = ex.exercise_routine_summary(_log(39, minutes=minutes))
    assert f"for the 91 days to {ANCHOR} has 3.0 sessions a week" in text


def test_a_missing_length_is_the_mean_of_the_same_label():
    runs = [("running", 10.0), ("running", 20.0), ("running", 60.0)]
    rows = [*runs, ("walking", 90.0)]
    some = ex.summarize_workouts([*rows, ("Running", None)], anchor_date=ANCHOR)
    full = ex.summarize_workouts([*rows, ("running", 30.0)], anchor_date=ANCHOR)
    assert some.volume_known and some == full


@pytest.mark.parametrize("label", ["kayaking", "cycling"])
def test_one_new_label_with_no_length_does_not_discard_the_log(label):
    """With no session of its own label to go by, it is the mean of the others."""
    rows = [("walking", 20.0), ("running", 40.0), ("weightlifting", 90.0)]
    some = ex.summarize_workouts([*rows, (label, None)], anchor_date=ANCHOR)
    full = ex.summarize_workouts([*rows, (label, 30.0)], anchor_date=ANCHOR)
    assert some.volume_known and some == full
    only_lifting = ex.summarize_workouts(
        [("weightlifting", 90.0), (label, None)], anchor_date=ANCHOR
    )
    assert not only_lifting.volume_known
    assert (
        only_lifting.reason == "none of its sessions that can be aerobic has a length"
    )


@pytest.mark.parametrize("label", ["yoga", "weightlifting"])
def test_a_log_of_other_work_shows_no_aerobic_work_only_if_it_gives_lengths(label):
    none, some = _log(39, label, None), _log(39, label, 45.0)
    unknown = ex.unknown_exercise_baseline("no log")
    assert none.known and not none.volume_known and some.volume_known
    assert ex.zone2_observed_hr(none) == ex.zone2_observed_hr(unknown)
    assert ex.zone2_guideline_gain(none) == ex.zone2_guideline_gain(unknown)
    assert some.aerobic_equivalent_minutes_range == (0.0, 0.0)
    assert ex.zone2_guideline_gain(some) == 1.0
    # One length is enough: the sessions that can't be aerobic need none.
    mixed = ex.summarize_workouts(
        [(label, None)] * 38 + [(label, 45.0)], anchor_date=ANCHOR
    )
    assert mixed == some


def test_a_missing_length_that_carries_no_aerobic_minutes_changes_nothing():
    rows = [("running", 30.0), ("weightlifting", None), ("yoga", None)]
    baseline = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    alone = ex.summarize_workouts(rows[:1], anchor_date=ANCHOR)
    assert baseline.volume_known and baseline.reason is None
    assert (
        baseline.aerobic_equivalent_minutes_range
        == alone.aerobic_equivalent_minutes_range
    )
