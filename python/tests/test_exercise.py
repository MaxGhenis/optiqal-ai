"""Measured exercise baseline, sourced mortality legs and the model switch.

Everything here runs on synthetic data: the conftest health DB (its
``workouts`` table is a synthetic weekly pattern) or rows built in the test.
"""

from __future__ import annotations

import functools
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
    max_examples=25, deadline=None, derandomize=True, database=None
)

EXERCISE_IDS = pg.EXERCISE_ITEM_IDS
CARDIO_IDS = ("hiit_1x_week", "hiit_2x_week", "hiit_3x_week", "tempo_run_1x_week")
ANCHOR = "2026-06-30"
WEEKS = (ex.WORKOUT_WINDOW_DAYS + 1) / 7.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _context(**changes) -> pg.ProtocolContext:
    return replace(pg.resolve_protocol_context(None), **changes)


@functools.lru_cache(maxsize=None)
def _fixture_baseline() -> dict:
    return pg.load_baseline(_context())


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


def _strength_only(minutes_per_week: float, sessions: int = 13) -> ex.ExerciseBaseline:
    """A known log with only weightlifting, totalling the given weekly minutes."""
    per_session = minutes_per_week * WEEKS / sessions
    return ex.summarize_workouts(
        [("weightlifting", per_session)] * sessions, anchor_date=ANCHOR
    )


def _aerobic_only(minutes_per_week: float, sessions: int = 13) -> ex.ExerciseBaseline:
    per_session = minutes_per_week * WEEKS / sessions
    return ex.summarize_workouts(
        [("walking", per_session)] * sessions, anchor_date=ANCHOR
    )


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


# ---------------------------------------------------------------------------
# Label table and window
# ---------------------------------------------------------------------------
def test_label_table_covers_every_fixture_label():
    """Every label in the synthetic log is mapped explicitly, none by fallback."""
    conn = sqlite3.connect(os.environ["OPTIQAL_HEALTH_DB"])
    labels = {row[0] for row in conn.execute("SELECT DISTINCT activity FROM workouts")}
    conn.close()
    assert labels
    assert {ex.normalize_label(label) for label in labels} <= set(ex.WORKOUT_LABELS)


def test_label_table_examples():
    assert ex.label_for("weightlifting") == ex.WorkoutLabel("strength", "yes", None)
    assert ex.label_for("Weight Lifting").kind == "strength"
    assert ex.label_for("running") == ex.WorkoutLabel(
        "interval_capable", "no", "vigorous"
    )
    assert ex.label_for("rowing").aerobic == "moderate"
    assert ex.label_for("walking").kind == "easy_aerobic"
    assert ex.label_for("hiking_rucking").kind == "easy_aerobic"
    assert ex.label_for("yoga") == ex.WorkoutLabel("mobility", "maybe", None)
    assert ex.label_for("activity") == ex.UNTYPED_LABEL
    assert ex.label_for("kayaking") == ex.UNTYPED_LABEL


def test_unknown_label_is_carried_as_untyped_range():
    baseline = ex.summarize_workouts([("kayaking", 60.0)], anchor_date=ANCHOR)
    assert baseline.known
    assert baseline.unmapped_labels == ("kayaking",)
    assert baseline.msa_minutes_range == pytest.approx((0.0, 60.0 / WEEKS))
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
    assert baseline.sessions_per_week["strength"] == 0.0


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


def test_missing_table_is_unknown(tmp_path):
    conn = _workouts_db(tmp_path / "w.sqlite", [], with_table=False)
    baseline = ex.load_exercise_baseline(conn, ANCHOR)
    conn.close()
    assert not baseline.known
    assert "no workouts table" in baseline.reason


@PROPERTY
@given(rows=st.lists(row_strategy, max_size=40))
def test_summary_ranges_are_ordered_and_roundtrip(rows):
    baseline = ex.summarize_workouts(rows, anchor_date=ANCHOR)
    if not rows:
        assert not baseline.known
        return
    for low, high in (
        baseline.msa_sessions_range,
        baseline.msa_minutes_range,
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
    for name in (
        "msa_minutes_range",
        "easy_minutes_range",
        "aerobic_equivalent_minutes_range",
    ):
        low_before, high_before = getattr(before, name)
        low_after, high_after = getattr(after, name)
        assert low_after == pytest.approx(low_before)
        assert high_after >= high_before - 1e-12


# ---------------------------------------------------------------------------
# Unknown baseline: flagged population prior
# ---------------------------------------------------------------------------
@PROPERTY
@given(
    reason=st.text(min_size=1, max_size=40),
    anchor=st.none() | st.just(ANCHOR),
)
def test_unknown_baseline_uses_the_flagged_population_prior(reason, anchor):
    baseline = ex.unknown_exercise_baseline(reason, anchor)
    payload = baseline.payload()
    assert payload["known"] is False
    assert payload["population_prior"] == {
        "share_meeting_aerobic_guideline": ex.POPULATION_SHARE_MEETING_AEROBIC,
        "share_meeting_msa_guideline": ex.POPULATION_SHARE_MEETING_MSA,
        "source": "NCHS Data Brief 443 (NHIS 2020)",
    }
    assert not ex.exercise_baseline_from_payload(payload).known

    p_msa = ex.POPULATION_SHARE_MEETING_MSA
    hr, sd = ex.strength_observed_hr(baseline)
    assert hr == pytest.approx(math.exp((1 - p_msa) * math.log(ex.MSA_NADIR_RR)))
    assert sd > 0
    p_aer = ex.POPULATION_SHARE_MEETING_AEROBIC
    zone2_hr, _ = ex.zone2_observed_hr(baseline)
    assert zone2_hr == pytest.approx(
        math.exp(
            (1 - p_aer)
            * ex.zone2_log_hr_at_multiple(ex.POPULATION_NONMEETER_GUIDELINE_MULTIPLE)
        )
    )
    assert ex.strength_headroom(baseline) == pytest.approx(1 - p_msa)
    assert ex.zone2_headroom(baseline) == pytest.approx(1 - p_aer)
    summary = ex.exercise_routine_summary(baseline)
    assert "unknown" in summary and "population prior" in summary


def test_missing_workouts_table_flows_to_flagged_specs(tmp_path):
    context = _context(health_db=_db_without_workouts(tmp_path))
    baseline = pg.load_baseline(context)
    assert baseline["derived"]["exercise_baseline_known"] is False
    assert baseline["exercise_90d"]["population_prior"] is not None
    assert baseline["derived"]["strength_headroom"] == round(
        1 - ex.POPULATION_SHARE_MEETING_MSA, 3
    )
    specs = pg.build_exercise_specs(baseline, context)
    for item_id in EXERCISE_IDS:
        text = specs[item_id].personalization
        assert "unknown" in text and "population prior" in text, item_id
        assert specs[item_id].observed_hr < 1.0, item_id


# ---------------------------------------------------------------------------
# Strength dose-response
# ---------------------------------------------------------------------------
@PROPERTY
@given(a=st.floats(0, 400), b=st.floats(0, 400))
def test_strength_hr_is_monotone_in_current_minutes(a, b):
    low, high = sorted((a, b))
    assert ex.strength_log_hr_at(low) <= ex.strength_log_hr_at(high) <= 0.0


@PROPERTY
@given(minutes=st.floats(ex.MSA_NADIR_MIN_PER_WEEK, 1000))
def test_strength_hr_is_exactly_null_past_the_flat_end(minutes):
    assert math.exp(ex.strength_log_hr_at(minutes)) == 1.0
    hr, sd = ex.strength_observed_hr(_strength_only(minutes))
    assert hr == pytest.approx(1.0, abs=1e-12)
    assert sd == pytest.approx(0.0, abs=1e-12)


@PROPERTY
@given(a=st.floats(0, 200), b=st.floats(0, 200))
def test_strength_observed_hr_is_monotone_over_logged_minutes(a, b):
    low, high = sorted((a, b))
    hr_low, _ = ex.strength_observed_hr(_strength_only(low))
    hr_high, _ = ex.strength_observed_hr(_strength_only(high))
    assert hr_low <= hr_high + 1e-12


@PROPERTY
@given(
    lo=st.floats(0, 100),
    width=st.floats(0, 100),
    lo_shift=st.floats(0, 50),
    hi_shift=st.floats(0, 50),
)
def test_strength_range_mean_is_monotone_in_both_ends(lo, width, lo_shift, hi_shift):
    hi = lo + width
    lo2, hi2 = lo + lo_shift, max(hi + hi_shift, lo + lo_shift)
    mean1, _ = ex.range_mean_and_sd(ex.strength_log_hr_at, lo, hi)
    mean2, _ = ex.range_mean_and_sd(ex.strength_log_hr_at, lo2, hi2)
    assert mean1 <= mean2 + 1e-12


@PROPERTY
@given(minutes=st.floats(0, ex.MSA_NADIR_MIN_PER_WEEK * 0.999))
def test_strength_leg_is_nonzero_below_the_flat_end(minutes):
    hr, _ = ex.strength_observed_hr(_strength_only(minutes))
    assert hr < 1.0
    assert hr >= ex.MSA_NADIR_RR - 1e-12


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


# ---------------------------------------------------------------------------
# Interval and tempo: CRF route
# ---------------------------------------------------------------------------
@PROPERTY
@given(
    item_id=st.sampled_from(CARDIO_IDS),
    vo2max=st.none() | st.floats(10, 95),
)
def test_cardio_legs_are_nonzero_and_shrink_with_fitness(item_id, vo2max):
    gain = ex.cardio_item_vo2_gain(item_id, vo2max)
    assert gain > 0
    assert ex.crf_observed_hr(gain) < 1.0
    fitter = None if vo2max is None else vo2max + 5.0
    assert ex.cardio_item_vo2_gain(item_id, fitter) <= gain + 1e-12


def test_third_hiit_session_adds_no_vo2max_over_two():
    for vo2max in (None, 30.0, 45.0, 60.0):
        two = ex.cardio_item_vo2_gain("hiit_2x_week", vo2max)
        assert ex.cardio_item_vo2_gain("hiit_3x_week", vo2max) == two
        assert ex.cardio_item_vo2_gain("hiit_1x_week", vo2max) == pytest.approx(two / 2)


def test_vo2max_estimate_handles_missing_resting_hr():
    assert ex.estimated_vo2max(None, 40) is None
    assert ex.estimated_vo2max(0, 40) is None
    assert ex.estimated_vo2max("x", 40) is None
    assert ex.estimated_vo2max(60.0, 40) == pytest.approx(15.3 * (208 - 28) / 60)
    assert ex.fitness_z(None) == 0.0
    assert ex.fitness_z(200.0) == ex.FITNESS_Z_CLAMP
    assert ex.fitness_z(1.0) == -ex.FITNESS_Z_CLAMP


# ---------------------------------------------------------------------------
# HIIT 3x recovery penalty
# ---------------------------------------------------------------------------
@PROPERTY
@given(
    headroom=st.floats(0, 1),
    a=st.floats(0, 1),
    b=st.floats(0, 1),
)
def test_hiit_3x_penalty_grows_with_sleep_need(headroom, a, b):
    low, high = sorted((a, b))
    assert pg.hiit_3x_qol_annual(headroom, low) >= pg.hiit_3x_qol_annual(headroom, high)
    penalty = pg.hiit_3x_qol_annual(headroom, 0.0) - pg.hiit_3x_qol_annual(
        headroom, high
    )
    assert penalty == pytest.approx(
        pg.HIIT_3X_RECOVERY_PENALTY_PER_SLEEP_NEED * high, abs=1e-15
    )
    assert pg.hiit_3x_qol_annual(headroom, low) <= (
        pg.HIIT_QOL_PER_HEADROOM["hiit_2x_week"] * headroom + 1e-15
    )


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
        return specs["hiit_3x_week"].qol_annual

    assert qol(low) >= qol(high)


# ---------------------------------------------------------------------------
# Spec level: mortality legs reach the simulation, null stays exact
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("known", [True, False])
def test_measured_specs_carry_mortality_legs_through_the_engine(known, tmp_path):
    context = (
        _context() if known else _context(health_db=_db_without_workouts(tmp_path))
    )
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
    if not known:
        assert all(specs[item_id].observed_hr < 1.0 for item_id in EXERCISE_IDS)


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


# ---------------------------------------------------------------------------
# Generated text
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["measured", "legacy"])
@pytest.mark.parametrize("known", [True, False])
def test_no_exercise_text_claims_a_daily_routine(model, known, tmp_path):
    """No routine claim the log does not support; the log never says "daily"."""
    context = _context(exercise_model=model)
    if not known:
        context = replace(context, health_db=_db_without_workouts(tmp_path))
    baseline = pg.load_baseline(context)
    specs = pg.build_additional_specs(baseline, context)
    for text in _all_text(specs):
        assert "daily" not in text.lower(), text
        assert "already train" not in text.lower(), text
    for item_id in EXERCISE_IDS:
        assert "daily" not in CATALOG[item_id].notes.lower(), item_id
        annotation = GENERAL_QOL_EVIDENCE.get(item_id)
        if annotation is not None:
            assert "daily" not in annotation.note.lower(), item_id


def test_strength_text_reports_the_untyped_range():
    baseline = _fixture_baseline()
    text = pg.build_exercise_specs(baseline)["strength_maintenance"].personalization
    assert "untyped" in text
    low, high = baseline["exercise_90d"]["msa_minutes_per_week_range"]
    assert low < high
    assert f"{low:.0f}-{high:.0f} min" in text


# ---------------------------------------------------------------------------
# Legacy model reproduces the earlier numbers
# ---------------------------------------------------------------------------
def test_legacy_protocol_specs_reproduce_the_qol_only_model():
    baseline = _fixture_baseline()
    derived = baseline["derived"]
    h = float(derived["hiit_headroom"])
    s = float(derived["sleep_need"])
    specs = pg.build_additional_specs(baseline, _context(exercise_model="legacy"))
    expected = {
        "hiit_1x_week": (0.06, 0.0028 * h, 0.0, 0.04),
        "hiit_2x_week": (0.07, 0.0045 * h, 0.0, 0.06),
        # Same as before except the corrected recovery-penalty sign.
        "hiit_3x_week": (0.08, 0.0038 * h - 0.0008 * s, -0.005, 0.05),
        "zone2_cardio_2x_week": (0.05, 0.0018 * h, 0.0, 0.025),
        "tempo_run_1x_week": (0.06, 0.0034 * h, 0.0, 0.045),
        "strength_maintenance": (0.04, 0.0003, 0.0, 0.01),
    }
    for item_id, (log_sd, qol, low, high) in expected.items():
        spec = specs[item_id]
        assert spec.observed_hr == 1.0, item_id
        assert spec.log_sd == log_sd, item_id
        assert spec.qol_annual == pytest.approx(qol, rel=1e-15, abs=1e-18), item_id
        assert (spec.low_qaly, spec.high_qaly) == (low, high), item_id
        assert spec.qol_years == 12
        assert spec.has_direct_mortality_effect is None
        assert (
            spec.conf_alpha,
            spec.conf_beta,
        ) == pg._protocol_confounding_prior_values(item_id)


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


def test_legacy_catalog_entries_reproduce_the_pre_change_numbers():
    entries = legacy_exercise_catalog_entries()
    assert set(entries) == set(EXERCISE_IDS)
    for item_id, entry in entries.items():
        assert entry.hr_observed == 1.0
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
        assert entry.has_direct_mortality_effect
        assert entry.hr_observed == pytest.approx(
            ex.crf_observed_hr(ex.cardio_item_vo2_gain(item_id, None))
        )
        assert entry.hr_observed < 1.0
    strength = CATALOG["strength_maintenance"]
    assert strength.has_direct_mortality_effect
    assert strength.hr_observed == GENERIC_STRENGTH_HR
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
