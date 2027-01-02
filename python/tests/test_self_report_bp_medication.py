"""Declared BP medication through the self-report.

Whether a person takes prescribed blood-pressure medication cannot be read
from the health database, so it comes in the declared self-report
(``optiqal.self_report``) like alcohol intake. A value set on the profile
itself wins; otherwise the self-report's; otherwise it is unknown, never
"no". Every reader on the ground-up path (the hypertension input block, the
resolved profile and its payload, the markdown and the personalization text)
sees the one resolved value, and the block names where it came from.

All data here is synthetic.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    NCHS_DB511_HYPERTENSION_PREVALENCE,
    apply_profile_inputs,
    build_specs,
    hypertension_prevalence_prior,
    load_baseline,
    needs_input_flags,
    profile_payload,
    render_profile_input_lines,
    resolve_bp_medication,
    resolve_hypertension_input,
    resolve_protocol_context,
)
from optiqal.self_report import (
    DeclaredDose,
    SelfReportedRoutine,
    load_person,
    self_reported_routine_from_payload,
)

TRI_STATE = st.sampled_from([None, True, False])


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


def _routine(taking: bool | None) -> SelfReportedRoutine:
    return SelfReportedRoutine(taking_bp_medication=taking)


NO_READINGS = {"n_days": 0, "n_systolic_days": 0, "n_diastolic_days": 0}


def _bp(sbp: float, dbp: float, days: int = 3) -> dict:
    return {
        "n_days": days,
        "n_systolic_days": days,
        "n_diastolic_days": days,
        "mean_systolic": sbp,
        "mean_diastolic": dbp,
        "source": "synthetic",
    }


# --- parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"taking_bp_medication": true}', True),
        ('{"taking_bp_medication": false}', False),
        ('{"taking_bp_medication": null}', None),
        ('{"alcohol_drinks_per_week": 0}', None),
    ],
)
def test_parse_accepts_true_false_null_and_absent(raw, expected):
    routine = SelfReportedRoutine.from_mapping(json.loads(raw))
    assert routine.taking_bp_medication is expected
    assert routine.source == "self_report"


@pytest.mark.parametrize(
    "value",
    [0, 1, 1.0, 0.0, "true", "false", "no", "", [], {}, [True]],
)
def test_parse_rejects_other_types_and_names_the_key(value):
    raw = json.dumps({"taking_bp_medication": value})
    with pytest.raises(ValueError, match="taking_bp_medication"):
        SelfReportedRoutine.from_mapping(json.loads(raw))
    with pytest.raises(ValueError, match="taking_bp_medication"):
        SelfReportedRoutine(taking_bp_medication=value)


def test_parse_reads_the_key_from_a_file(person_file):
    path = person_file(
        self_reported_routine={
            "strength": {"sessions_per_week": 2},
            "alcohol_drinks_per_week": 1,
            "taking_bp_medication": False,
        }
    )
    routine = load_person(path).self_reported_routine
    assert routine.taking_bp_medication is False
    assert routine.strength == DeclaredDose(sessions_per_week=2)
    assert routine.alcohol_drinks_per_week == 1.0


def test_routine_with_the_flag_is_frozen_and_hashable():
    routine = _routine(True)
    hash(routine)
    with pytest.raises(FrozenInstanceError):
        routine.taking_bp_medication = False  # type: ignore[misc]


@pytest.mark.parametrize("taking", [None, True, False])
def test_payload_round_trips(taking):
    routine = SelfReportedRoutine(
        strength=DeclaredDose(share_of_workouts=0.5),
        alcohol_drinks_per_week=2,
        taking_bp_medication=taking,
        hypertension_probability=0.25,
    )
    payload = routine.payload()
    assert payload["taking_bp_medication"] is taking
    assert payload["hypertension_probability"] == 0.25
    assert self_reported_routine_from_payload(payload) == routine
    assert SelfReportedRoutine.from_mapping(json.loads(json.dumps(payload))) == routine


# --- precedence ---------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(on_profile=TRI_STATE, declared=TRI_STATE)
def test_profile_value_wins_then_self_report_then_unknown(on_profile, declared):
    expected = on_profile if on_profile is not None else declared
    expected_source = (
        "profile"
        if on_profile is not None
        else ("self_report" if declared is not None else None)
    )
    profile = _profile(taking_bp_medication=on_profile)
    routine = _routine(declared)
    assert resolve_bp_medication(profile, routine) == (expected, expected_source)

    htn = resolve_hypertension_input(profile, NO_READINGS, routine=routine)
    assert htn["taking_bp_medication"] is expected
    assert htn["taking_bp_medication_source"] == expected_source

    # The context profile apply_profile_inputs builds carries the same value,
    # so profile_payload and every later reader agree with the block.
    context = replace(
        resolve_protocol_context(None), profile=profile, self_reported_routine=routine
    )
    baseline = {
        "profile_inputs": {"hypertension": htn, "alcohol": {"drinks_per_week": None}}
    }
    resolved = apply_profile_inputs(context, baseline).profile
    assert resolved.taking_bp_medication is expected
    assert profile_payload(resolved)["taking_bp_medication"] is expected


def test_no_routine_is_the_same_as_an_undeclared_flag():
    profile = _profile()
    assert resolve_bp_medication(profile, None) == (None, None)
    assert resolve_bp_medication(profile, _routine(None)) == (None, None)
    assert resolve_bp_medication(_profile(taking_bp_medication=False), None) == (
        False,
        "profile",
    )


# 0 and 1 compare equal to False and True, and numpy booleans compare equal to
# both, so an ``in (None, True, False)`` check let them through: a profile 0
# then beat a self-reported answer yet read as neither "no" nor "unknown", and
# a numpy boolean broke the JSON output.
@pytest.mark.parametrize(
    "value",
    [0, 1, 0.0, 1.0, np.False_, np.True_, "false", "yes"],
    ids=["0", "1", "0.0", "1.0", "np.False_", "np.True_", "str-false", "str-yes"],
)
def test_profile_rejects_numbers_numpy_booleans_and_strings(value):
    with pytest.raises(ValueError, match="taking_bp_medication"):
        _profile(taking_bp_medication=value)


@settings(max_examples=200, deadline=None)
@given(
    value=st.one_of(
        st.integers(),
        st.floats(allow_nan=True),
        st.text(max_size=8),
        st.sampled_from([np.False_, np.True_]),
        st.lists(st.booleans(), max_size=2),
    )
)
def test_profile_accepts_only_true_false_or_none(value):
    with pytest.raises(ValueError, match="taking_bp_medication"):
        _profile(taking_bp_medication=value)


@settings(max_examples=50, deadline=None)
@given(on_profile=TRI_STATE, declared=TRI_STATE)
def test_resolved_medication_is_a_real_bool_or_none_and_serializes(
    on_profile, declared
):
    taking, source = resolve_bp_medication(
        _profile(taking_bp_medication=on_profile), _routine(declared)
    )
    assert taking is None or type(taking) is bool
    htn = resolve_hypertension_input(
        _profile(taking_bp_medication=on_profile),
        NO_READINGS,
        routine=_routine(declared),
    )
    # main() writes the block with json.dumps; a numpy boolean would raise here.
    assert json.loads(json.dumps(htn))["taking_bp_medication"] is taking
    assert source in (None, "profile", "self_report")


readings_strategy = st.one_of(
    st.just(NO_READINGS),
    st.builds(
        _bp,
        st.floats(min_value=90.0, max_value=180.0),
        st.floats(min_value=50.0, max_value=110.0),
        st.integers(min_value=0, max_value=5),
    ),
)


@settings(max_examples=300, deadline=None)
@given(
    on_profile=TRI_STATE,
    declared=TRI_STATE,
    has_hypertension=st.booleans(),
    readings=readings_strategy,
    age=st.integers(min_value=18, max_value=100),
    sex=st.sampled_from(["male", "female"]),
)
def test_a_self_reported_answer_models_like_the_same_answer_on_the_profile(
    on_profile, declared, has_hypertension, readings, age, sex
):
    """Only the source label differs between the two ways of declaring."""
    if not has_hypertension and (on_profile if on_profile is not None else declared):
        with pytest.raises(ValueError, match="medication"):
            resolve_hypertension_input(
                _profile(has_hypertension=False, taking_bp_medication=on_profile),
                readings,
                routine=_routine(declared),
            )
        return
    profile = _profile(
        age=age,
        sex=sex,
        has_hypertension=has_hypertension,
        taking_bp_medication=on_profile,
    )
    via_report = resolve_hypertension_input(
        profile, readings, routine=_routine(declared)
    )
    resolved, _ = resolve_bp_medication(profile, _routine(declared))
    via_profile = resolve_hypertension_input(
        replace(profile, taking_bp_medication=resolved), readings
    )
    via_report.pop("taking_bp_medication_source")
    via_profile.pop("taking_bp_medication_source")
    assert via_report == via_profile


def test_a_declared_diagnosis_agrees_with_treatment():
    for declared in (True, False):
        htn = resolve_hypertension_input(
            _profile(has_hypertension=True),
            _bp(118, 75),
            routine=_routine(declared),
        )
        assert htn["status"] == (
            "treated_hypertensive" if declared else "declared_hypertensive"
        )
        assert htn["needs_input"] is False
        assert htn["taking_bp_medication"] is declared
        assert htn["taking_bp_medication_source"] == "self_report"


def test_declared_true_overrides_normal_readings_and_false_lets_readings_decide():
    treated = resolve_hypertension_input(
        _profile(), _bp(118, 75), routine=_routine(True)
    )
    assert treated["status"] == "treated_hypertensive"
    assert treated["has_hypertension"] is True
    assert treated["needs_input"] is False
    measured = resolve_hypertension_input(
        _profile(), _bp(142, 88), routine=_routine(False)
    )
    assert measured["status"] == "measured_hypertensive"
    # A profile False beats a self-reported True.
    profile_wins = resolve_hypertension_input(
        _profile(taking_bp_medication=False),
        NO_READINGS,
        routine=_routine(True),
    )
    assert profile_wins["status"] == "unknown"
    assert profile_wins["taking_bp_medication_source"] == "profile"


# --- the untreated-conditioned prior ------------------------------------------


@pytest.mark.parametrize("sex", ["male", "female"])
@pytest.mark.parametrize("age", [18, 25, 39, 40, 52, 59, 60, 75, 95])
def test_declared_false_takes_the_untreated_conditioned_prior(age, sex):
    htn = resolve_hypertension_input(
        _profile(age=age, sex=sex), NO_READINGS, routine=_routine(False)
    )
    expected = hypertension_prevalence_prior(age, sex, untreated=True)
    assert htn["status"] == "unknown"
    assert htn["needs_input"] is True
    assert htn["prior"] == expected
    assert htn["probability"] == expected["probability"]
    # P(HTN | untreated) = p (1 - t) / (1 - p t) is below p exactly when
    # t (1 - p) > 0; every NCHS 511 band has 0 < t and p < 1, so the declared
    # "no medication" lowers the prior in every band.
    population = hypertension_prevalence_prior(age, sex)["probability"]
    assert expected["population_probability"] == population
    assert 0.0 < expected["probability"] < population
    undeclared = resolve_hypertension_input(
        _profile(age=age, sex=sex), NO_READINGS, routine=_routine(None)
    )
    assert undeclared["probability"] == population


def test_every_nchs_band_has_room_to_condition():
    for bands in NCHS_DB511_HYPERTENSION_PREVALENCE.values():
        assert all(0.0 < band[2] < 1.0 for band in bands)


# --- end to end through the path main() uses ---------------------------------


def _copy_db(src, dst) -> None:
    with sqlite3.connect(src) as source, sqlite3.connect(dst) as target:
        source.backup(target)


@pytest.fixture
def context_with(tmp_path):
    """The synthetic session DB, optionally with synthetic BP rows."""

    def build(routine=None, bp_pairs=(), **profile_changes):
        path = tmp_path / "health.sqlite"
        _copy_db(resolve_protocol_context(None).health_db, path)
        with sqlite3.connect(path) as conn:
            conn.execute("DROP TABLE IF EXISTS metrics")
            conn.execute(
                "CREATE TABLE metrics (date TEXT, source TEXT, "
                "key TEXT, value REAL, unit TEXT, PRIMARY KEY (date, source, key))"
            )
            start = date.today() - timedelta(days=len(bp_pairs))
            for offset, (sbp, dbp) in enumerate(bp_pairs):
                day = (start + timedelta(days=offset)).isoformat()
                conn.execute(
                    "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
                    (day, "synthetic_cuff", "bp_systolic", float(sbp), "mmHg"),
                )
                conn.execute(
                    "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
                    (day, "synthetic_cuff", "bp_diastolic", float(dbp), "mmHg"),
                )
        context = replace(
            resolve_protocol_context(None),
            health_db=path,
            self_reported_routine=routine,
        )
        if profile_changes:
            context = replace(
                context, profile=replace(context.profile, **profile_changes)
            )
        return context

    return build


def _run(context):
    baseline = load_baseline(context)
    return baseline, apply_profile_inputs(context, baseline)


def _bp_line(baseline) -> str:
    lines = render_profile_input_lines(baseline["profile_inputs"])
    return next(line for line in lines if line.startswith("- Blood pressure"))


def test_declared_false_end_to_end(context_with):
    context = context_with(_routine(False))
    baseline, applied = _run(context)
    htn = baseline["profile_inputs"]["hypertension"]
    age, sex = context.profile.age, context.profile.sex
    untreated = hypertension_prevalence_prior(age, sex, untreated=True)
    assert htn["status"] == "unknown"
    assert htn["needs_input"] is True
    assert htn["probability"] == untreated["probability"]
    assert htn["prior"]["conditioned_on"] == "taking no BP medication"
    assert htn["taking_bp_medication"] is False
    assert htn["taking_bp_medication_source"] == "self_report"
    assert "blood_pressure" in needs_input_flags(baseline)
    assert baseline["self_reported_routine"]["taking_bp_medication"] is False

    profile = applied.profile
    assert profile.taking_bp_medication is False
    assert profile.has_hypertension is None
    assert profile.hypertension_probability == untreated["probability"]
    assert profile_payload(profile)["taking_bp_medication"] is False
    line = _bp_line(baseline)
    assert "**needs input**" in line
    assert "taking no BP medication, per the self-report)" in line


def test_declared_true_end_to_end(context_with):
    # Normal synthetic readings: the declared medication still decides.
    context = context_with(_routine(True), bp_pairs=[(118, 75), (120, 76), (117, 74)])
    baseline, applied = _run(context)
    htn = baseline["profile_inputs"]["hypertension"]
    assert htn["status"] == "treated_hypertensive"
    assert htn["has_hypertension"] is True
    assert htn["probability"] is None
    assert htn["needs_input"] is False
    assert htn["taking_bp_medication_source"] == "self_report"
    assert "blood_pressure" not in needs_input_flags(baseline)

    profile = applied.profile
    assert profile.has_hypertension is True
    assert profile.hypertension_probability is None
    assert profile.taking_bp_medication is True
    assert profile_payload(profile)["taking_bp_medication"] is True
    assert _bp_line(baseline) == (
        "- Blood pressure: hypertensive, on BP medication (self-report)"
    )
    garlic = build_specs(baseline, applied)["garlic_1200"].personalization
    assert "your BP status: hypertensive, on BP medication." in garlic


def test_absent_end_to_end_matches_no_self_report(context_with):
    no_report = context_with(None)
    without_key = context_with(SelfReportedRoutine(alcohol_drinks_per_week=0))
    base_none, applied_none = _run(no_report)
    base_key, applied_key = _run(without_key)
    htn = base_none["profile_inputs"]["hypertension"]
    age, sex = no_report.profile.age, no_report.profile.sex
    assert htn["status"] == "unknown"
    assert htn["needs_input"] is True
    assert htn["probability"] == hypertension_prevalence_prior(age, sex)["probability"]
    assert htn["prior"]["conditioned_on"] is None
    assert htn["taking_bp_medication"] is None
    assert htn["taking_bp_medication_source"] is None
    assert base_key["profile_inputs"]["hypertension"] == htn
    assert base_key["self_reported_routine"]["taking_bp_medication"] is None
    assert applied_none.profile.taking_bp_medication is None
    assert applied_key.profile.taking_bp_medication is None
    assert applied_none.profile.hypertension_probability == htn["probability"]
    assert _bp_line(base_key) == _bp_line(base_none)
    assert "self-report" not in _bp_line(base_none)


def test_profile_value_beats_the_self_report_end_to_end(context_with):
    context = context_with(_routine(True), taking_bp_medication=False)
    baseline, applied = _run(context)
    htn = baseline["profile_inputs"]["hypertension"]
    assert htn["status"] == "unknown"
    assert htn["taking_bp_medication"] is False
    assert htn["taking_bp_medication_source"] == "profile"
    assert applied.profile.taking_bp_medication is False
    assert "self-report" not in _bp_line(baseline)
