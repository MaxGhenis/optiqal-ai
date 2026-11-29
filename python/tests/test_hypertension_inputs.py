"""Hypertension status on the ground-up path: readings, medication, prior.

Covers the branches of the blood-pressure input: the unit filter, the
365-day window, per-day averaging, days with only one component, a declared
probability, declared BP medication (treated means hypertensive; untreated
conditions the NCHS prior), and the publish switch for readings. Every row
is synthetic.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    BP_WINDOW_DAYS,
    NCHS_DB511_HYPERTENSION_PREVALENCE,
    NCHS_DB511_HYPERTENSION_TREATMENT,
    classify_blood_pressure,
    hypertension_prevalence_prior,
    read_alcohol_intake,
    read_blood_pressure,
    render_profile_input_lines,
    resolve_hypertension_input,
    resolve_protocol_context,
)

START = date(2026, 1, 1)


def _profile(**changes) -> Profile:
    base = Profile(
        age=45,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="active",
    )
    return replace(base, **changes)


def _conn(bp_rows=(), alcohol_rows=()) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE metrics (date TEXT, source TEXT, key TEXT, value REAL, unit TEXT)"
    )
    conn.execute("CREATE TABLE nutrition (date TEXT, alcohol_drinks REAL)")
    conn.executemany(
        "INSERT INTO metrics (date, source, key, value, unit) VALUES (?, ?, ?, ?, ?)",
        bp_rows,
    )
    conn.executemany(
        "INSERT INTO nutrition (date, alcohol_drinks) VALUES (?, ?)", alcohol_rows
    )
    return conn


def _day(offset: int) -> str:
    return (START + timedelta(days=offset)).isoformat()


def _pairs(pairs, offset=0, unit="mmHg"):
    rows = []
    for i, (sbp, dbp) in enumerate(pairs):
        rows.append((_day(offset + i), "synthetic", "bp_systolic", float(sbp), unit))
        rows.append((_day(offset + i), "synthetic", "bp_diastolic", float(dbp), unit))
    return rows


def _status(rows, profile=None, mode="prior"):
    bp = read_blood_pressure(_conn(rows))
    return resolve_hypertension_input(profile or _profile(), bp, mode)


# --- the treated share and the conditioned prior ---------------------------


def test_treatment_bands_match_nchs_data_brief_511():
    """Data Brief 511, Data table for Figure 3: treated share among adults
    with hypertension, by sex and age (Aug 2021-Aug 2023)."""
    assert NCHS_DB511_HYPERTENSION_TREATMENT["male"] == (
        (18, 39, 0.101),
        (40, 59, 0.463),
        (60, None, 0.674),
    )
    assert NCHS_DB511_HYPERTENSION_TREATMENT["female"] == (
        (18, 39, 0.214),
        (40, 59, 0.480),
        (60, None, 0.705),
    )
    for sex, bands in NCHS_DB511_HYPERTENSION_TREATMENT.items():
        assert [band[:2] for band in bands] == [
            band[:2] for band in NCHS_DB511_HYPERTENSION_PREVALENCE[sex]
        ]


def test_untreated_prior_is_the_bayes_conditional():
    p, t = 0.559, 0.463
    prior = hypertension_prevalence_prior(45, "male", untreated=True)
    assert prior["probability"] == pytest.approx(p * (1 - t) / (1 - p * t))
    assert prior["probability"] == pytest.approx(0.405, abs=5e-4)
    assert prior["population_probability"] == p
    assert prior["treated_share"] == t
    assert prior["conditioned_on"] == "taking no BP medication"
    assert hypertension_prevalence_prior(45, "male")["probability"] == p


@settings(max_examples=300, deadline=None)
@given(
    age=st.integers(min_value=0, max_value=110),
    sex=st.sampled_from(["male", "female"]),
)
def test_untreated_prior_never_exceeds_the_population_prior(age, sex):
    population = hypertension_prevalence_prior(age, sex)["probability"]
    untreated = hypertension_prevalence_prior(age, sex, untreated=True)["probability"]
    assert 0.0 <= untreated <= population <= 1.0


def test_declared_bp_medication_is_hypertensive_whatever_the_readings():
    controlled = _pairs([(118, 74), (120, 76), (117, 75)])
    htn = _status(controlled, _profile(taking_bp_medication=True))
    assert htn["status"] == "treated_hypertensive"
    assert htn["has_hypertension"] is True
    assert htn["needs_input"] is False
    # The same readings without the medication declaration are normotensive.
    assert _status(controlled)["status"] == "measured_normotensive"


def test_declared_untreated_conditions_the_prior_only_when_status_unknown():
    unknown = _status((), _profile(taking_bp_medication=False))
    assert unknown["status"] == "unknown"
    assert unknown["probability"] == pytest.approx(
        hypertension_prevalence_prior(45, "male", untreated=True)["probability"]
    )
    undeclared = _status(())
    assert undeclared["probability"] == 0.559
    # Under assume_false the unknown status still reads as normotensive.
    assert (
        _status((), _profile(taking_bp_medication=False), mode="assume_false")[
            "probability"
        ]
        is None
    )
    # Readings still decide a known status.
    measured = _status(
        _pairs([(140, 90), (142, 88)]), _profile(taking_bp_medication=False)
    )
    assert measured["status"] == "measured_hypertensive"


def test_profile_rejects_a_non_boolean_medication_flag():
    with pytest.raises(ValueError):
        _profile(taking_bp_medication="no")


# --- reading the rows -------------------------------------------------------


def test_rows_in_other_units_are_ignored():
    kpa = _pairs([(18.7, 12.0), (19.0, 12.1)], unit="kPa")
    assert read_blood_pressure(_conn(kpa))["n_days"] == 0
    assert _status(kpa)["status"] == "unknown"
    mixed = kpa + _pairs([(150, 95), (152, 96)], offset=5)
    bp = read_blood_pressure(_conn(mixed))
    assert bp["n_days"] == 2
    assert bp["mean_systolic"] == pytest.approx(151.0)
    # A blank unit is read as mmHg.
    blank = [(d, s, k, v, None) for d, s, k, v, _ in _pairs([(150, 95), (150, 95)])]
    assert _status(blank)["status"] == "measured_hypertensive"


def test_only_the_year_ending_at_the_latest_reading_counts():
    old_high = _pairs([(160, 100), (162, 101)], offset=0)
    recent_normal = _pairs([(118, 74), (119, 75)], offset=BP_WINDOW_DAYS + 10)
    bp = read_blood_pressure(_conn(old_high + recent_normal))
    assert bp["n_days"] == 2
    assert _status(old_high + recent_normal)["status"] == "measured_normotensive"
    # The latest day is offset BP_WINDOW_DAYS + 11, so the window opens at
    # offset 12: days 12 and 13 count, day 11 does not.
    inside = _pairs([(160, 100), (162, 101)], offset=12)
    assert read_blood_pressure(_conn(inside + recent_normal))["n_days"] == 4
    just_outside = _pairs([(160, 100)], offset=11)
    assert read_blood_pressure(_conn(just_outside + recent_normal))["n_days"] == 2


def test_days_are_averaged_before_readings():
    # One day with five high readings and two normal days: per-day means give
    # 123.3/76.7 (normotensive); a per-reading mean would give 138.6/82.9.
    rows = [(_day(0), "synthetic", "bp_systolic", 150.0, "mmHg")] * 5
    rows += [(_day(0), "synthetic", "bp_diastolic", 90.0, "mmHg")] * 5
    rows += _pairs([(110, 70), (110, 70)], offset=1)
    bp = read_blood_pressure(_conn(rows))
    assert bp["mean_systolic"] == pytest.approx((150 + 110 + 110) / 3)
    assert bp["mean_diastolic"] == pytest.approx((90 + 70 + 70) / 3)
    assert classify_blood_pressure(bp) is False


def test_one_component_alone_can_show_hypertension_but_not_its_absence():
    systolic_high = [
        (_day(i), "synthetic", "bp_systolic", 140.0, "mmHg") for i in range(3)
    ]
    assert _status(systolic_high)["status"] == "measured_hypertensive"
    systolic_normal = [
        (_day(i), "synthetic", "bp_systolic", 118.0, "mmHg") for i in range(3)
    ]
    htn = _status(systolic_normal)
    assert htn["status"] == "unknown"
    assert htn["readings"]["n_systolic_days"] == 3
    assert htn["readings"]["n_diastolic_days"] == 0
    # A diastolic reading on one day only leaves diastolic unusable.
    one_dbp = systolic_normal + [(_day(0), "synthetic", "bp_diastolic", 70.0, "mmHg")]
    assert _status(one_dbp)["status"] == "unknown"
    two_dbp = one_dbp + [(_day(1), "synthetic", "bp_diastolic", 72.0, "mmHg")]
    assert _status(two_dbp)["status"] == "measured_normotensive"


def test_declared_probability_beats_readings_and_stays_flagged():
    rows = _pairs([(150, 95), (151, 96)])
    htn = _status(rows, _profile(hypertension_probability=0.3))
    assert htn["status"] == "declared_probability"
    assert htn["probability"] == 0.3
    assert htn["has_hypertension"] is False
    assert htn["needs_input"] is True


def test_alcohol_reads_only_the_90_days_ending_at_the_latest_log():
    old_heavy = [(_day(i), 6.0) for i in range(5)]
    recent = [(_day(200 + i), 1.0) for i in range(7)]
    intake = read_alcohol_intake(_conn(alcohol_rows=old_heavy + recent))
    assert intake["n_days"] == 7
    assert intake["drinks_per_week"] == pytest.approx(7.0)
    edge = [(_day(200 + 6 - 89), 8.0)]
    intake = read_alcohol_intake(_conn(alcohol_rows=old_heavy + recent + edge))
    assert intake["n_days"] == 8


# --- properties of the classifier --------------------------------------------

reading_strategy = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=60),  # day offset
        st.sampled_from(["bp_systolic", "bp_diastolic"]),
        st.floats(min_value=60.0, max_value=200.0),
    ),
    min_size=1,
    max_size=25,
)


def _rows(readings):
    return [
        (_day(day), "synthetic", key, value, "mmHg") for day, key, value in readings
    ]


@settings(max_examples=300, deadline=None)
@given(
    readings=reading_strategy,
    index=st.integers(min_value=0, max_value=24),
    delta=st.floats(min_value=0.0, max_value=80.0),
)
def test_raising_a_reading_never_removes_hypertension(readings, index, delta):
    index %= len(readings)
    raised = list(readings)
    day, key, value = raised[index]
    raised[index] = (day, key, value + delta)
    before = classify_blood_pressure(read_blood_pressure(_conn(_rows(readings))))
    after = classify_blood_pressure(read_blood_pressure(_conn(_rows(raised))))
    if before is True:
        assert after is True
    if after is False:
        assert before is False


@settings(max_examples=200, deadline=None)
@given(
    readings=reading_strategy,
    old=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=400),  # days before the window
            st.sampled_from(["bp_systolic", "bp_diastolic"]),
            st.floats(min_value=60.0, max_value=200.0),
        ),
        max_size=10,
    ),
)
def test_status_depends_only_on_readings_inside_the_window(readings, old):
    latest = max(day for day, _, _ in readings)
    window_start = latest - BP_WINDOW_DAYS + 1
    outside = [(window_start - back, key, value) for back, key, value in old]
    base = read_blood_pressure(_conn(_rows(readings)))
    with_old = read_blood_pressure(_conn(_rows(readings) + _rows(outside)))
    assert with_old == base


# --- the publish switch -------------------------------------------------------


def test_readings_means_are_withheld_unless_published():
    bp = read_blood_pressure(_conn(_pairs([(128, 82), (126, 81)])))
    private = resolve_hypertension_input(_profile(), bp, "prior")
    assert private["status"] == "measured_hypertensive"
    assert private["readings"]["n_days"] == 2
    assert private["readings"]["published"] is False
    for key in ("mean_systolic", "mean_diastolic", "first_date", "last_date"):
        assert key not in private["readings"]
    lines = render_profile_input_lines({"hypertension": private, "alcohol": _alcohol()})
    assert "means not published" in lines[0]

    public = resolve_hypertension_input(_profile(), bp, "prior", publish_readings=True)
    assert public["readings"]["mean_systolic"] == 127.0
    assert public["readings"]["mean_diastolic"] == 81.5
    assert public["readings"]["last_date"] == _day(1)
    lines = render_profile_input_lines({"hypertension": public, "alcohol": _alcohol()})
    assert "mean 127.0/81.5 mmHg" in lines[0]
    assert resolve_protocol_context(None).publish_bp_readings is False


def _alcohol():
    return {"needs_input": True, "source": "synthetic", "logged_n_days": 0}
