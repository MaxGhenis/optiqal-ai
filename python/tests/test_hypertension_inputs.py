"""Hypertension status on the ground-up path: readings, medication, prior.

Covers the branches of the blood-pressure input: units and range, the
365-day window, per-day averaging, days with only one component, a declared
probability, declared BP medication (treated means hypertensive; untreated
conditions the NCHS prior and lets normal readings settle the status), and the
publish switch for readings. Every row is synthetic.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    BP_WINDOW_DAYS,
    NCHS_DB511_HYPERTENSION_CONTROL,
    NCHS_DB511_HYPERTENSION_PREVALENCE,
    NCHS_DB511_HYPERTENSION_TREATMENT,
    classify_blood_pressure,
    hypertension_prevalence_prior,
    read_alcohol_intake,
    read_blood_pressure,
    render_profile_input_lines,
    resolve_alcohol_input,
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


TODAY = _day(BP_WINDOW_DAYS - 1)
UNTREATED = _profile(taking_bp_medication=False)


def _read(rows, as_of=TODAY):
    return read_blood_pressure(_conn(rows), as_of)


def _status(rows, profile=None, as_of=TODAY):
    return resolve_hypertension_input(profile or _profile(), _read(rows, as_of))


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
    # Figure 4: the share of adults with hypertension whose readings are normal.
    assert NCHS_DB511_HYPERTENSION_CONTROL == {
        "male": ((18, 39, 0.031), (40, 59, 0.136), (60, None, 0.324)),
        "female": ((18, 39, 0.072), (40, 59, 0.232), (60, None, 0.264)),
    }
    for sex, prevalence in NCHS_DB511_HYPERTENSION_PREVALENCE.items():
        treated = NCHS_DB511_HYPERTENSION_TREATMENT[sex]
        controlled = NCHS_DB511_HYPERTENSION_CONTROL[sex]
        ages = [band[:2] for band in prevalence]
        assert [band[:2] for band in treated] == ages
        assert [band[:2] for band in controlled] == ages
        # Normal readings with hypertension take medication, by definition.
        assert all(c[2] <= t[2] for c, t in zip(controlled, treated))


def test_untreated_prior_is_the_bayes_conditional():
    p, t = 0.559, 0.463
    prior = hypertension_prevalence_prior(45, "male", untreated=True)
    assert prior["probability"] == pytest.approx(p * (1 - t) / (1 - p * t))
    assert prior["probability"] == pytest.approx(0.405, abs=5e-4)
    assert prior["population_probability"] == p
    assert prior["share_of_hypertensives"] == 1 - t
    assert prior["conditioned_on"] == "taking no BP medication"
    assert hypertension_prevalence_prior(45, "male")["probability"] == p


def test_the_prior_among_people_with_normal_readings():
    p, controlled = 0.559, 0.136
    prior = hypertension_prevalence_prior(45, "male", normal_readings=True)
    assert prior["probability"] == pytest.approx(
        p * controlled / (p * controlled + 1 - p)
    )
    assert prior["probability"] == pytest.approx(0.147, abs=5e-4)
    assert prior["conditioned_on"] == "normal readings"
    with pytest.raises(ValueError):
        hypertension_prevalence_prior(45, "male", untreated=True, normal_readings=True)


@pytest.mark.parametrize("known", ["untreated", "normal_readings"])
@pytest.mark.parametrize("sex", ["male", "female"])
@pytest.mark.parametrize("age", [0, 18, 39, 40, 59, 60, 110])
def test_knowing_more_only_lowers_the_prior(age, sex, known):
    population = hypertension_prevalence_prior(age, sex)["probability"]
    informed = hypertension_prevalence_prior(age, sex, **{known: True})["probability"]
    assert 0.0 < informed < population < 1.0


def test_declared_bp_medication_is_hypertensive_whatever_the_readings():
    controlled = _pairs([(118, 74), (120, 76), (117, 75)])
    htn = _status(controlled, _profile(taking_bp_medication=True))
    assert htn["status"] == "treated_hypertensive"
    assert htn["has_hypertension"] is True
    assert htn["needs_input"] is False
    # The same readings of a person who takes none say that they don't have it.
    assert _status(controlled, UNTREATED)["status"] == "measured_normotensive"


def test_normal_readings_settle_nothing_until_medication_is_known():
    """Medication may be what makes them normal, and it counts as hypertension."""
    rows = _pairs([(118, 74), (120, 76), (117, 75)])
    open_question = _status(rows)
    assert open_question["status"] == "unknown"
    assert open_question["needs_input"] is True
    assert open_question["has_hypertension"] is None
    assert open_question["answers"]["measured"] is False
    prior = hypertension_prevalence_prior(45, "male", normal_readings=True)
    assert open_question["probability"] == prior["probability"]
    [line, _] = render_profile_input_lines(
        {"hypertension": open_question, "alcohol": _alcohol()}
    )
    assert "**needs input**" in line and "medication can also explain" in line
    assert "14.7% prevalence prior" in line and "normal readings)" in line
    settled = _status(rows, UNTREATED)
    assert settled["needs_input"] is False and settled["probability"] is None


def test_declared_untreated_conditions_the_prior_only_when_status_unknown():
    unknown = _status((), _profile(taking_bp_medication=False))
    assert unknown["status"] == "unknown"
    assert unknown["probability"] == pytest.approx(
        hypertension_prevalence_prior(45, "male", untreated=True)["probability"]
    )
    undeclared = _status(())
    assert undeclared["probability"] == 0.559
    # Readings still decide a known status.
    measured = _status(
        _pairs([(140, 90), (142, 88)]), _profile(taking_bp_medication=False)
    )
    assert measured["status"] == "measured_hypertensive"


@pytest.mark.parametrize("answer", ["no", "false", 0, 0.3])
@pytest.mark.parametrize("field", ["taking_bp_medication", "has_hypertension"])
def test_profile_rejects_an_answer_that_is_not_yes_or_no(field, answer):
    """``"no"`` would count as a yes."""
    with pytest.raises(ValueError, match=f"^{field} must be true"):
        _profile(**{field: answer})


# --- reading the rows -------------------------------------------------------


KPA = [(18.7, 12.0), (19.0, 12.1)]


@pytest.mark.parametrize(
    "unit", ["mmHg", "mm Hg", "mm[Hg]", "mm\u00a0Hg", "mm-Hg", "MMHG", "", "  ", None]
)
def test_a_reading_in_mmhg_or_with_no_unit_counts(unit):
    bp = _read(_pairs([(150, 95), (152, 96)], unit=unit))
    assert (bp["n_days"], bp["n_unusable"]) == (2, 0)
    assert bp["mean_systolic"] == pytest.approx(151.0)


@pytest.mark.parametrize(
    "pairs, unit",
    [(KPA, "kPa"), (KPA, None), (KPA, "mmHg"), ([(0, 0), (0, 0)], "mmHg")],
)
def test_other_units_and_impossible_values_are_counted_and_left_out(pairs, unit):
    other = _pairs(pairs, unit=unit)
    bp = _read(other)
    assert (bp["n_days"], bp["n_unusable"]) == (0, 4)
    unknown = _status(other)
    assert unknown["status"] == "unknown"
    [line, _] = render_profile_input_lines(
        {"hypertension": unknown, "alcohol": _alcohol()}
    )
    nothing = (
        "0 days of systolic and 0 of diastolic readings (4 entries could not be used)"
    )
    assert f"{nothing} in health.db don't settle it" in line
    bp = _read(other + _pairs([(150, 95), (152, 96)], offset=5))
    assert (bp["n_days"], bp["n_unusable"]) == (2, 4)
    assert bp["mean_systolic"] == pytest.approx(151.0)


@pytest.mark.parametrize(
    "unit", ["kPa", "cmHg", "%", "unknown", "1", "/", "-", "[]", " . "]
)
def test_a_reading_in_another_unit_is_left_out_whatever_its_value(unit):
    bp = _read(_pairs([(150, 95), (152, 96)], unit=unit))
    assert (bp["n_days"], bp["n_unusable"]) == (0, 4)


@pytest.mark.parametrize(
    "key, value, counts",
    [
        ("bp_systolic", 60, True),
        ("bp_systolic", 59, False),
        ("bp_systolic", 300, True),
        ("bp_systolic", 301, False),
        ("bp_diastolic", 30, True),
        ("bp_diastolic", 29, False),
        ("bp_diastolic", 200, True),
        ("bp_diastolic", 201, False),
    ],
)
def test_each_pressure_has_its_own_range(key, value, counts):
    bp = _read([(_day(0), "synthetic", key, value, "mmHg")])
    assert (bp["n_days"], bp["n_unusable"]) == ((1, 0) if counts else (0, 1))


@pytest.mark.parametrize("text", ["149/93", "", "high", b"high", "nan", "inf"])
def test_a_reading_that_is_not_a_number_is_counted_and_left_out(text):
    """SQLite keeps text in a REAL column. A run goes on, and never repeats it."""
    rows = _pairs([(150, 95), (152, 96)])
    rows.append((_day(5), "synthetic", "bp_systolic", text, "mmHg"))
    htn = _status(rows)
    assert htn["status"] == "measured_hypertensive"
    assert (htn["readings"]["n_days"], htn["readings"]["n_unusable"]) == (2, 1)
    [line, _] = render_profile_input_lines({"hypertension": htn, "alcohol": _alcohol()})
    # What was left out is said for every status that rests on the readings.
    assert "from 2 days of systolic and 2 of diastolic readings (1 entry could" in line
    drinks = [(_day(i), 1.0) for i in range(14)] + [(_day(20), text)]
    intake = read_alcohol_intake(_conn(alcohol_rows=drinks), _day(20))
    assert intake["n_days"] == 14 and intake["n_unusable"] == 1
    assert intake["drinks_per_week"] == pytest.approx(7.0)


def test_a_reading_without_a_value_is_counted_and_a_day_without_drinks_is_not():
    """A row of ``nutrition`` holds a day's food, so it may say nothing of drinks."""
    bp = _read([*_pairs([(150, 95)]), (_day(1), "synthetic", "bp_systolic", None, "")])
    assert (bp["n_days"], bp["n_unusable"]) == (1, 1)
    intake = read_alcohol_intake(
        _conn(alcohol_rows=[(_day(0), 3.0), (_day(1), None)]), _day(1)
    )
    assert (intake["n_days"], intake["n_unusable"]) == (1, 0)


@pytest.mark.parametrize("day", [None, "", "Jan 5 2026", "2026/01/05", "12/20/2026"])
def test_a_date_that_cannot_be_read_is_counted_and_left_out(day):
    """Compared as text, some of these would fall in every window, and some in none."""
    rows = [(day, "synthetic", "bp_systolic", 150.0, "mmHg")]
    bp = _read(rows)
    assert (bp["n_days"], bp["n_unusable"]) == (0, 1)
    intake = read_alcohol_intake(_conn(alcohol_rows=[(day, 3.0)]), TODAY)
    assert (intake["n_days"], intake["n_unusable"]) == (0, 1)


def test_only_the_year_up_to_the_run_counts():
    high = _pairs([(160, 100), (162, 101)], offset=0)
    assert _status(high, as_of=_day(BP_WINDOW_DAYS - 1))["readings"]["n_days"] == 2
    assert _status(high, as_of=_day(BP_WINDOW_DAYS))["readings"]["n_days"] == 1
    # Old readings say nothing about now, even when they are the latest ones.
    # Those that could not be used are not counted either.
    high += _pairs([(1600, 1000)], offset=0)
    old = _status(high, as_of=_day(BP_WINDOW_DAYS + 1))
    assert old["readings"]["n_unusable"] == 0
    assert old["status"] == "unknown" and old["readings"]["n_days"] == 0
    # Newer readings than the run's last sleep night count, and so do all of them
    # in a file with no sleep night.
    assert _status(high, as_of=_day(-5))["status"] == "measured_hypertensive"
    assert _status(high, as_of=None)["status"] == "measured_hypertensive"


def test_days_are_averaged_before_readings():
    # One day with five high readings and two normal days: per-day means give
    # 123.3/76.7 (normotensive); a per-reading mean would give 138.6/82.9.
    rows = [(_day(0), "synthetic", "bp_systolic", 150.0, "mmHg")] * 5
    rows += [(_day(0), "synthetic", "bp_diastolic", 90.0, "mmHg")] * 5
    rows += _pairs([(110, 70), (110, 70)], offset=1)
    bp = _read(rows)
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
    assert _status(one_dbp, UNTREATED)["status"] == "unknown"
    two_dbp = one_dbp + [(_day(1), "synthetic", "bp_diastolic", 72.0, "mmHg")]
    assert _status(two_dbp, UNTREATED)["status"] == "measured_normotensive"


def test_declared_probability_beats_readings_and_stays_flagged():
    rows = _pairs([(150, 95), (151, 96)])
    htn = _status(rows, _profile(hypertension_probability=0.3))
    assert htn["status"] == "declared_probability"
    assert htn["probability"] == 0.3
    assert htn["has_hypertension"] is None
    assert htn["needs_input"] is True
    [line, _] = render_profile_input_lines({"hypertension": htn, "alcohol": _alcohol()})
    assert "**needs input**" in line and "declared 30.0% chance" in line


def test_the_profile_in_the_json_does_not_call_an_open_question_a_no():
    for probability, stated in ((None, None), (0.3, None), (0, False), (1, True)):
        payload = pgu.profile_payload(_profile(hypertension_probability=probability))
        assert payload["has_hypertension"] is stated
        assert payload["hypertension_probability"] == (
            probability if stated is None else None
        )


def test_alcohol_reads_only_the_90_days_up_to_the_run():
    old_heavy = [(_day(i), 6.0) for i in range(5)]
    recent = [(_day(200 + i), 1.0) for i in range(7)]
    conn = _conn(alcohol_rows=old_heavy + recent)
    intake = read_alcohol_intake(conn, _day(206))
    assert intake["n_days"] == 7
    assert intake["drinks_per_week"] == pytest.approx(7.0)
    assert read_alcohol_intake(conn, _day(200 + 89))["n_days"] == 7
    assert read_alcohol_intake(conn, _day(200 + 90))["n_days"] == 6
    # Newer days than the run's last sleep night count too.
    assert read_alcohol_intake(conn, _day(203))["n_days"] == 7
    long_ago_and_unusable = _conn(alcohol_rows=[(_day(0), "high")])
    assert read_alcohol_intake(long_ago_and_unusable, _day(90))["n_unusable"] == 0
    long_ago = read_alcohol_intake(conn, _day(400))
    assert (long_ago["n_days"], long_ago["drinks_per_week"]) == (0, None)


def test_alcohol_counts_days_and_not_entries():
    """Fourteen drinks noted on two evenings are not two weeks of logging."""
    rows = [(_day(i % 2), 1.0) for i in range(14)]
    intake = read_alcohol_intake(_conn(alcohol_rows=rows), _day(1))
    assert (intake["n_days"], intake["drinks_per_week"]) == (2, 49.0)
    impossible = read_alcohol_intake(
        _conn(alcohol_rows=[(_day(0), -1.0), (_day(1), 101.0)]), _day(1)
    )
    most = read_alcohol_intake(_conn(alcohol_rows=[(_day(0), 100.0)]), _day(1))
    assert (most["n_days"], most["n_unusable"]) == (1, 0)
    assert (impossible["n_days"], impossible["n_unusable"]) == (0, 2)
    alcohol = resolve_alcohol_input(_profile(), impossible)
    lines = render_profile_input_lines(
        {"hypertension": _status(()), "alcohol": alcohol}
    )
    assert "0 logged days (2 entries could not be used) in the 90" in lines[1]
    enough = {"n_days": 14, "n_unusable": 1, "drinks_per_week": 7.0}
    alcohol = resolve_alcohol_input(_profile(), enough)
    lines = render_profile_input_lines(
        {"hypertension": _status(()), "alcohol": alcohol}
    )
    assert "7.0 drinks/week, logged on 14 days (1 entry could not be used)" in lines[1]


# --- properties of the classifier --------------------------------------------

reading_strategy = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=60),  # day offset
        st.sampled_from(["bp_systolic", "bp_diastolic"]),
        st.floats(min_value=60.0, max_value=120.0),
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
    before = classify_blood_pressure(_read(_rows(readings)))
    after = classify_blood_pressure(_read(_rows(raised)))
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
    # TODAY's window opens on day 0.
    outside = [(-back, key, value) for back, key, value in old]
    assert _read(_rows(readings) + _rows(outside)) == _read(_rows(readings))


# --- the publish switch -------------------------------------------------------


def test_readings_means_are_withheld_unless_published():
    bp = _read(_pairs([(128, 82), (126, 81)]))
    private = resolve_hypertension_input(_profile(), bp)
    assert private["status"] == "measured_hypertensive"
    assert private["readings"]["n_days"] == 2
    assert private["readings"]["published"] is False
    for key in ("mean_systolic", "mean_diastolic", "first_date", "last_date"):
        assert key not in private["readings"]
    lines = render_profile_input_lines({"hypertension": private, "alcohol": _alcohol()})
    assert "means not published" in lines[0]

    public = resolve_hypertension_input(_profile(), bp, publish_readings=True)
    assert public["readings"]["mean_systolic"] == 127.0
    assert public["readings"]["mean_diastolic"] == 81.5
    assert public["readings"]["last_date"] == _day(1)
    lines = render_profile_input_lines({"hypertension": public, "alcohol": _alcohol()})
    assert "mean 127.0/81.5 mmHg" in lines[0]
    for key, name in (("bp_systolic", "systolic"), ("bp_diastolic", "diastolic")):
        rows = [(_day(i), "synthetic", key, 150.0, "mmHg") for i in range(2)]
        alone = resolve_hypertension_input(
            _profile(), _read(rows), publish_readings=True
        )
        lines = render_profile_input_lines(
            {"hypertension": alone, "alcohol": _alcohol()}
        )
        assert f"mean {name} pressure 150.0 mmHg" in lines[0] and "None" not in lines[0]
    assert resolve_protocol_context(None).publish_bp_readings is False


def _alcohol():
    return resolve_alcohol_input(_profile(), {"source": "synthetic"})


@pytest.mark.parametrize(
    "taking, chance", [(True, None), (False, 1), (False, 0.4), (False, 0)]
)
def test_two_pressures_cannot_reverse_a_medication_answer(taking, chance):
    from optiqal.profile import PressureByStatus

    with pytest.raises(ValueError, match="medication"):
        _profile(
            taking_bp_medication=taking,
            hypertension_probability=chance,
            systolic_bp=PressureByStatus(120, 135, not taking),
        )
