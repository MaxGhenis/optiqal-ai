"""Unknown profile inputs are not negatives.

health.db can hold no blood-pressure readings and no alcohol log. The
ground-up profile used to read that as "normotensive" and simply had no
alcohol input. Hypertension is now tri-state on the ground-up path: measured
from BP rows when present, otherwise unknown, and an unknown status takes the
expectation over a sourced age/sex prevalence prior in every hypertension-
dependent branch. Alcohol intake is an explicit optional input, read from
``nutrition.alcohol_drinks`` when rows exist and flagged "needs input" when not.

All data here is synthetic.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import replace
from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal.catalog import CATALOG
from optiqal.profile import (
    ALCOHOL_MODIFIER_REFERENCE_RR,
    STANDARD_DRINK_GRAMS_ETHANOL,
    Profile,
    alcohol_intake_modifier,
    alcohol_mortality_rr,
    get_intervention_modifier,
    get_intervention_modifier_breakdown,
)
from optiqal.protocol_ground_up import (
    NCHS_DB511_HYPERTENSION_PREVALENCE,
    apply_profile_inputs,
    build_glp1_phenotype_model,
    build_specs,
    hypertension_prevalence_prior,
    load_baseline,
    resolve_hypertension_input,
    resolve_protocol_context,
)

CATEGORIES = ("exercise", "diet", "sleep", "stress", "smoking", "supplement", "alcohol")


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


def _copy_db(src: str, dst) -> None:
    with sqlite3.connect(src) as source, sqlite3.connect(dst) as target:
        source.backup(target)


@pytest.fixture
def db_with(tmp_path):
    """Copy the synthetic session DB and add synthetic metrics/nutrition rows."""

    def build(bp_rows=(), alcohol_rows=(), tables=True):
        path = tmp_path / "health.sqlite"
        _copy_db(resolve_protocol_context(None).health_db, path)
        with sqlite3.connect(path) as conn:
            conn.execute("DROP TABLE IF EXISTS metrics")
            conn.execute("DROP TABLE IF EXISTS nutrition")
            if tables:
                conn.execute(
                    "CREATE TABLE metrics (date TEXT, source TEXT, "
                    "key TEXT, value REAL, unit TEXT, PRIMARY KEY (date, source, key))"
                )
                conn.execute(
                    "CREATE TABLE nutrition (date TEXT PRIMARY KEY, "
                    "calories REAL, alcohol_drinks REAL)"
                )
                conn.executemany(
                    "INSERT INTO metrics (date, source, key, value, unit) "
                    "VALUES (?, ?, ?, ?, ?)",
                    bp_rows,
                )
                conn.executemany(
                    "INSERT INTO nutrition (date, alcohol_drinks) VALUES (?, ?)",
                    alcohol_rows,
                )
        # Nothing declared unless a test says so, whatever the developer's
        # OPTIQAL_SELF_REPORT holds.
        return replace(
            resolve_protocol_context(None), health_db=path, self_reported_routine=None
        )

    return build


def _bp_rows(pairs, start=date(2026, 1, 1), keys=("bp_systolic", "bp_diastolic")):
    rows = []
    for offset, (sbp, dbp) in enumerate(pairs):
        day = (start + timedelta(days=offset)).isoformat()
        rows.append((day, "synthetic_cuff", keys[0], float(sbp), "mmHg"))
        rows.append((day, "synthetic_cuff", keys[1], float(dbp), "mmHg"))
    return rows


# --- the prevalence prior -------------------------------------------------


def test_prior_bands_match_nchs_data_brief_511():
    """NCHS Data Brief 511 (Aug 2021-Aug 2023), SBP>=130 or DBP>=80 or on meds."""
    assert hypertension_prevalence_prior(40, "male")["probability"] == 0.559
    assert hypertension_prevalence_prior(59, "male")["probability"] == 0.559
    assert hypertension_prevalence_prior(39, "male")["probability"] == 0.300
    assert hypertension_prevalence_prior(60, "male")["probability"] == 0.727
    assert hypertension_prevalence_prior(45, "female")["probability"] == 0.490
    assert hypertension_prevalence_prior(25, "female")["probability"] == 0.164
    assert hypertension_prevalence_prior(80, "female")["probability"] == 0.706
    for bands in NCHS_DB511_HYPERTENSION_PREVALENCE.values():
        probabilities = [band[2] for band in bands]
        assert probabilities == sorted(probabilities)


# --- resolving status from the DB -----------------------------------------


def test_no_bp_rows_is_unknown_and_takes_the_prior(db_with):
    context = db_with()
    inputs = load_baseline(context)["profile_inputs"]
    htn = inputs["hypertension"]
    assert htn["status"] == "unknown"
    assert htn["needs_input"] is True
    assert (
        htn["probability"]
        == hypertension_prevalence_prior(context.profile.age, context.profile.sex)[
            "probability"
        ]
    )
    resolved = apply_profile_inputs(context, load_baseline(context)).profile
    assert resolved.hypertension_probability == htn["probability"]
    assert resolved.has_hypertension is False


def test_missing_tables_are_unknown_not_errors(db_with):
    context = db_with(tables=False)
    inputs = load_baseline(context)["profile_inputs"]
    assert inputs["hypertension"]["status"] == "unknown"
    assert inputs["alcohol"]["status"] == "needs_input"


def test_assume_false_reproduces_the_old_profile_exactly(db_with):
    context = replace(db_with(), unknown_hypertension="assume_false")
    baseline = load_baseline(context)
    assert baseline["profile_inputs"]["hypertension"]["status"] == "unknown"
    assert baseline["profile_inputs"]["hypertension"]["probability"] is None
    assert apply_profile_inputs(context, baseline).profile == context.profile


def test_measured_normotensive_and_hypertensive(db_with):
    normal = db_with(bp_rows=_bp_rows([(118, 76), (121, 74), (116, 78)]))
    htn = load_baseline(normal)["profile_inputs"]["hypertension"]
    assert htn["status"] == "measured_normotensive"
    assert htn["probability"] is None and htn["has_hypertension"] is False
    assert htn["needs_input"] is False

    high = db_with(bp_rows=_bp_rows([(128, 82), (126, 81)]))
    htn = load_baseline(high)["profile_inputs"]["hypertension"]
    assert htn["status"] == "measured_hypertensive"
    assert htn["has_hypertension"] is True
    resolved = apply_profile_inputs(high, load_baseline(high)).profile
    assert resolved.has_hypertension is True
    assert resolved.hypertension_probability is None


def test_alternate_bp_key_spellings_are_read(db_with):
    context = db_with(
        bp_rows=_bp_rows([(135, 70), (137, 72)], keys=("systolic", "diastolic"))
    )
    assert (
        load_baseline(context)["profile_inputs"]["hypertension"]["status"]
        == "measured_hypertensive"
    )


def test_one_reading_day_is_not_enough(db_with):
    context = db_with(bp_rows=_bp_rows([(150, 95)]))
    htn = load_baseline(context)["profile_inputs"]["hypertension"]
    assert htn["status"] == "unknown"
    assert htn["readings"]["n_days"] == 1


def test_declared_hypertension_wins_over_readings():
    bp = {"n_days": 3, "mean_systolic": 118.0, "mean_diastolic": 75.0}
    htn = resolve_hypertension_input(_profile(has_hypertension=True), bp, "prior")
    assert htn["status"] == "declared_hypertensive"
    assert htn["has_hypertension"] is True


# --- alcohol --------------------------------------------------------------


def test_alcohol_without_rows_needs_input(db_with):
    context = db_with()
    alcohol = load_baseline(context)["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "needs_input"
    assert alcohol["drinks_per_week"] is None
    profile = apply_profile_inputs(context, load_baseline(context)).profile
    assert profile.alcohol_drinks_per_week is None
    assert profile.alcohol_intake_status == "needs_input"


def test_alcohol_rows_give_drinks_per_week(db_with):
    rows = [
        ((date(2026, 3, 1) + timedelta(days=offset)).isoformat(), value)
        for offset, value in enumerate([0, 2, 0, 1, 0, 0, 4])
    ]
    context = db_with(alcohol_rows=rows)
    alcohol = load_baseline(context)["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "logged"
    assert alcohol["drinks_per_week"] == pytest.approx(7.0)
    assert alcohol["logged_n_days"] == 7
    profile = apply_profile_inputs(context, load_baseline(context)).profile
    assert profile.alcohol_drinks_per_week == pytest.approx(7.0)


def test_alcohol_rr_bands_match_zhao_2023():
    """Zhao 2023 (PMID 37000449), fully adjusted, vs lifetime nondrinkers."""
    assert alcohol_mortality_rr(0.0) == 1.0
    assert alcohol_mortality_rr(1.0) == 0.96
    assert alcohol_mortality_rr(10.0) == 0.93
    assert alcohol_mortality_rr(30.0) == 1.05
    assert alcohol_mortality_rr(50.0) == 1.19
    assert alcohol_mortality_rr(80.0) == 1.35
    assert STANDARD_DRINK_GRAMS_ETHANOL == 14.0


def test_alcohol_modifier_unknown_is_not_zero_drinking():
    unknown = _profile()
    assert unknown.alcohol_intake_status == "needs_input"
    assert alcohol_intake_modifier(None) is None
    # Unknown intake leaves the item's own effect alone; zero drinking zeroes it.
    assert get_intervention_modifier(unknown, "alcohol") == 1.0
    assert (
        get_intervention_modifier(_profile(alcohol_drinks_per_week=0.0), "alcohol")
        == 0.0
    )


def test_alcohol_modifier_reference_band_is_one():
    # 24 drinks/week x 14 g / 7 days = 48 g/day, the 45-64 g/day band.
    assert alcohol_intake_modifier(24.0) == pytest.approx(1.0)
    heavy = alcohol_intake_modifier(40.0)  # 80 g/day
    assert heavy == pytest.approx(
        math.log(1.35) / math.log(ALCOHOL_MODIFIER_REFERENCE_RR)
    )


@settings(max_examples=200, deadline=None)
@given(
    low=st.floats(min_value=0.0, max_value=80.0),
    high=st.floats(min_value=0.0, max_value=80.0),
)
def test_alcohol_modifier_is_non_negative_and_non_decreasing(low, high):
    low, high = sorted((low, high))
    a, b = alcohol_intake_modifier(low), alcohol_intake_modifier(high)
    assert 0.0 <= a <= b


# --- every hypertension branch takes the expectation ----------------------


@settings(max_examples=200, deadline=None)
@given(
    p=st.floats(min_value=0.0, max_value=1.0),
    category=st.sampled_from(CATEGORIES),
    age=st.integers(min_value=18, max_value=90),
    bmi=st.sampled_from(["normal", "overweight", "obese", "severely_obese"]),
    activity=st.sampled_from(["sedentary", "light", "moderate", "active"]),
    diabetes=st.booleans(),
)
def test_intervention_modifier_is_the_expectation_over_status(
    p, category, age, bmi, activity, diabetes
):
    base = _profile(
        age=age, bmi_category=bmi, activity_level=activity, has_diabetes=diabetes
    )
    yes = get_intervention_modifier(replace(base, has_hypertension=True), category)
    no = get_intervention_modifier(replace(base, has_hypertension=False), category)
    mixed = get_intervention_modifier(
        replace(base, hypertension_probability=p), category
    )
    assert mixed == pytest.approx(p * yes + (1 - p) * no, rel=1e-12, abs=1e-15)
    breakdown = get_intervention_modifier_breakdown(
        replace(base, hypertension_probability=p), category
    )
    if category in ("exercise", "diet", "smoking"):
        assert breakdown["combined"] == pytest.approx(mixed, rel=1e-12)


@settings(max_examples=200, deadline=None)
@given(
    item_id=st.sampled_from(sorted(CATALOG)),
    p=st.floats(min_value=0.0, max_value=1.0),
    diabetes=st.booleans(),
    bmi=st.sampled_from(["normal", "overweight", "obese", "severely_obese"]),
)
def test_profile_effect_multiplier_is_the_expectation_over_status(
    item_id, p, diabetes, bmi
):
    entry = CATALOG[item_id]
    base = _profile(has_diabetes=diabetes, bmi_category=bmi)
    yes = entry.profile_effect_multiplier(replace(base, has_hypertension=True))
    no = entry.profile_effect_multiplier(replace(base, has_hypertension=False))
    mixed = entry.profile_effect_multiplier(replace(base, hypertension_probability=p))
    assert mixed == pytest.approx(p * yes + (1 - p) * no, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_degenerate_probabilities_equal_the_known_status_exactly(p):
    for entry in CATALOG.values():
        known = entry.profile_effect_multiplier(_profile(has_hypertension=bool(p)))
        assert (
            entry.profile_effect_multiplier(_profile(hypertension_probability=p))
            == known
        )
    for category in CATEGORIES:
        known = get_intervention_modifier(_profile(has_hypertension=bool(p)), category)
        assert (
            get_intervention_modifier(_profile(hypertension_probability=p), category)
            == known
        )


def test_statin_transport_rises_under_the_prior():
    """The statin's 0.45 'healthy, normotensive' shrinkage no longer fires in full."""
    statin = CATALOG["statin_5mg"]
    p = hypertension_prevalence_prior(40, "male")["probability"]
    no = statin.profile_effect_multiplier(_profile())
    yes = statin.profile_effect_multiplier(_profile(has_hypertension=True))
    mixed = statin.profile_effect_multiplier(_profile(hypertension_probability=p))
    assert no < mixed < yes
    assert mixed == pytest.approx(p * yes + (1 - p) * no)


def test_glp1_need_score_uses_the_expectation():
    baseline = load_baseline()
    no = build_glp1_phenotype_model(baseline, _profile())
    yes = build_glp1_phenotype_model(baseline, _profile(has_hypertension=True))
    half = build_glp1_phenotype_model(baseline, _profile(hypertension_probability=0.5))
    assert (
        no["cardiometabolic_signal"]
        <= half["cardiometabolic_signal"]
        <= yes["cardiometabolic_signal"]
    )


def test_garlic_text_says_the_estimate_ignores_bp(db_with):
    texts = {}
    for name, pairs in (("unknown", []), ("measured", [(150, 95)] * 7)):
        context = db_with(bp_rows=_bp_rows(pairs))
        baseline = load_baseline(context)
        for read in (context, apply_profile_inputs(context, baseline)):
            text = build_specs(baseline, read)["garlic_1200"].personalization
            assert "lipid need (LDL/TG) only" in text
            assert "not a term in this estimate" in text
            assert "needs a BP input" not in text
            assert texts.setdefault(name, text) == text
    assert "not known" in texts["unknown"]
    assert "measured hypertensive" in texts["measured"]


_NO_MEDS = pgu.SelfReportedRoutine(taking_bp_medication=False)
_ON_MEDS = pgu.SelfReportedRoutine(taking_bp_medication=True, alcohol_drinks_per_week=3)


@pytest.mark.parametrize(
    "declared, routine, stored, readings, status, medication",
    [
        # Nothing is said anywhere.
        ({}, None, None, [], "unknown", None),
        # One source each.
        ({}, _NO_MEDS, None, [], "unknown", False),
        ({}, None, _NO_MEDS, [], "unknown", False),
        ({}, _ON_MEDS, None, [], "treated_hypertensive", True),
        ({}, None, _ON_MEDS, [], "treated_hypertensive", True),
        ({}, None, None, [(114, 72)] * 7, "measured_normotensive", None),
        (
            {"hypertension_probability": 0.0},
            None,
            None,
            [],
            "declared_normotensive",
            None,
        ),
        # The context's answer beats what the baseline recorded.
        ({}, _NO_MEDS, _ON_MEDS, [], "unknown", False),
        ({}, _ON_MEDS, _NO_MEDS, [], "treated_hypertensive", True),
        (
            {"has_hypertension": True},
            None,
            _NO_MEDS,
            [],
            "declared_hypertensive",
            False,
        ),
        ({}, _ON_MEDS, None, [(114, 72)] * 7, "treated_hypertensive", True),
        # What only the baseline knows still counts, answer by answer.
        ({"has_hypertension": True}, None, _ON_MEDS, [], "declared_hypertensive", True),
        (
            {"hypertension_probability": 0.0},
            None,
            _ON_MEDS,
            [],
            "treated_hypertensive",
            True,
        ),
        ({}, _NO_MEDS, None, [(150, 95)] * 7, "measured_hypertensive", False),
        ({}, None, _NO_MEDS, [(150, 95)] * 7, "measured_hypertensive", False),
    ],
)
def test_every_reader_sees_the_same_answers(
    db_with, declared, routine, stored, readings, status, medication
):
    """Context x baseline routine x readings: one status, one medication answer.

    A baseline holding only the recorded routine (no resolved inputs) must give
    the same answers as one that ``load_baseline`` resolved.
    """
    loading = replace(db_with(bp_rows=_bp_rows(readings)), self_reported_routine=stored)
    context = replace(
        loading, self_reported_routine=routine, profile=_profile(**declared)
    )
    loaded = load_baseline(loading)
    baselines = [loaded]
    if not readings:
        baselines.append({**loaded, "profile_inputs": {}})
    for baseline in baselines:
        for read in (context, apply_profile_inputs(context, baseline)):
            bp = pgu.hypertension_input_for(baseline, read)
            assert (bp["status"], bp["taking_bp_medication"]) == (status, medication)
        applied = apply_profile_inputs(context, baseline).profile
        assert applied.has_hypertension is (status in pgu.BP_STATUSES_HYPERTENSIVE)
        assert applied.taking_bp_medication is medication
        drinks = pgu.alcohol_input_for(baseline, context)
        # Each answer is read on its own: one the context leaves open is still
        # the baseline's.
        said = [r.alcohol_drinks_per_week for r in (routine, stored) if r is not None]
        expected = next((d for d in said if d is not None), None)
        assert drinks.get("drinks_per_week") == expected
        if status == "unknown":
            prior = hypertension_prevalence_prior(
                40, "male", untreated=medication is False
            )
            assert bp["probability"] == prior["probability"]


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_no_cuff_is_priced_for_a_settled_status(db_with, probability):
    context = replace(db_with(), profile=_profile(hypertension_probability=probability))
    baseline = load_baseline(context)
    spec = pgu.build_preventive_specs(baseline, context)[pgu.BP_CUFF_ID]
    assert spec.input_status == "not_applicable"
    assert "not known" not in spec.personalization
    item = {
        "id": pgu.BP_CUFF_ID,
        "name": "cuff",
        "category": "device",
        "annual_cost": 40,
    }
    estimate = pgu.estimate_item(item, spec, baseline, context)
    assert estimate["modeled_total_cost"] == estimate["total_qaly"] == 0.0


def test_profile_rejects_out_of_range_inputs():
    with pytest.raises(ValueError):
        _profile(hypertension_probability=1.5)
    with pytest.raises(ValueError):
        _profile(alcohol_drinks_per_week=-1.0)


def test_default_protocol_context_uses_the_prior():
    assert pgu.DEFAULT_PROTOCOL_CONTEXT.unknown_hypertension == "prior"
    # The public/web Profile default is unchanged.
    assert _profile().hypertension_probability is None
    assert (
        Profile(
            age=40,
            sex="male",
            bmi_category="normal",
            smoking_status="never",
            has_diabetes=False,
        ).has_hypertension
        is False
    )


# --- a declaration is never confused with a resolved value ------------------


def test_a_new_declaration_wins_over_an_older_baseline(db_with):
    """The reader used to take whatever the baseline had resolved first."""
    context = db_with()
    baseline = load_baseline(context)
    declared = replace(
        context,
        profile=replace(
            context.profile, has_hypertension=True, alcohol_drinks_per_week=9.0
        ),
    )
    hypertension = pgu.hypertension_input_for(baseline, declared)
    assert hypertension["status"] == "declared_hypertensive"
    alcohol = pgu.alcohol_input_for(baseline, declared)
    assert alcohol["drinks_per_week"] == 9.0 and not alcohol["needs_input"]
    specs = build_specs(baseline, declared)
    specs.update(pgu.build_additional_specs(baseline, declared))
    assert specs["home_bp_cuff_yearly"].input_status == "not_applicable"
    assert specs["alcohol_stop"].input_status is None


def test_resolving_twice_does_not_turn_a_prior_into_a_declaration(db_with):
    context = db_with()
    baseline = load_baseline(context)
    once = apply_profile_inputs(context, baseline)
    assert once.profile.hypertension_probability is not None
    assert pgu.declared_profile(once) == context.profile
    assert pgu.hypertension_input_for(baseline, once)["status"] == "unknown"
    assert apply_profile_inputs(once, baseline).profile == once.profile
    # Reloading with the resolved context must not declare the prior either.
    assert load_baseline(once)["profile_inputs"] == baseline["profile_inputs"]


def test_a_profile_changed_after_resolving_is_a_new_declaration(db_with):
    context = db_with()
    baseline = load_baseline(context)
    once = apply_profile_inputs(context, baseline)
    changed = replace(
        once, profile=replace(once.profile, has_hypertension=True, age=61)
    )
    declared = pgu.declared_profile(changed)
    assert declared.has_hypertension is True and declared.age == 61
    assert declared.hypertension_probability is None
    assert (
        pgu.hypertension_input_for(baseline, changed)["status"]
        == "declared_hypertensive"
    )


def test_readings_still_decide_when_nothing_is_declared(db_with):
    context = db_with(bp_rows=_bp_rows([(128, 82), (126, 81)]))
    baseline = load_baseline(context)
    assert (
        pgu.hypertension_input_for(baseline, context)["status"]
        == "measured_hypertensive"
    )
    # A bare False says "no diagnosis declared"; it does not outrank readings.
    assert context.profile.has_hypertension is False


@pytest.mark.parametrize(
    "probability, status",
    [
        (0.0, "declared_normotensive"),
        (0.4, "declared_probability"),
        (1.0, "declared_hypertensive"),
    ],
)
def test_a_certain_probability_is_an_answer(probability, status):
    result = resolve_hypertension_input(
        _profile(hypertension_probability=probability), {}, "prior"
    )
    assert result["status"] == status
    assert result["needs_input"] is (probability == 0.4)
    assert result["has_hypertension"] is (probability == 1.0)
    assert result["probability"] == (0.4 if probability == 0.4 else None)
    # It outranks readings, so 0.0 is how a caller says "no hypertension".
    readings = {"n_days": 5, "mean_systolic": 150.0, "mean_diastolic": 95.0}
    assert (
        resolve_hypertension_input(
            _profile(hypertension_probability=probability), readings, "prior"
        )["status"]
        == status
    )


@pytest.mark.parametrize(
    "changes, glycemic",
    [({"has_diabetes": True}, True), ({"has_hypertension": True}, False)],
)
def test_the_semaglutide_note_matches_the_person(db_with, changes, glycemic):
    """A diabetic was told that no diabetes signal is present."""
    context = db_with()
    context = replace(context, profile=_profile(**changes))
    baseline = load_baseline(context)
    spec = pgu.build_semaglutide_spec(baseline, context.profile)
    assert "benefits are zeroed" not in spec.personalization
    assert "is present" not in spec.personalization
    assert ("glycemic gain of" in spec.personalization) is glycemic
    assert (spec.qol_annual > 0.0) is glycemic
    assert spec.qol_penalty_annual > 0.0


# --- a baseline and a later context read like one fresh load ----------------


def _in_each_place(field, *values):
    """Answers to one question: none, one on the profile or routine, or both."""
    on_profile, on_routine = ("profile", field), ("routine", field)
    return [
        {},
        *({place: v} for place in (on_profile, on_routine) for v in values),
        *({on_profile: v, on_routine: w} for v in values for w in values if v != w),
    ]


_BP_ANSWERS = [
    {**status, **medication}
    for status in (
        {},
        {("profile", "has_hypertension"): True},
        {("profile", "hypertension_probability"): 0.0},
        {("profile", "hypertension_probability"): 0.3},
    )
    for medication in _in_each_place("taking_bp_medication", True, False)
]
_ALCOHOL_ANSWERS = _in_each_place("alcohol_drinks_per_week", 0.0, 5.0)
# The diagnosis and its probability answer one question.
_QUESTION = {"hypertension_probability": "has_hypertension"}


def _answered(file, answers):
    said = {"profile": {}, "routine": {}}
    for (place, field), value in answers.items():
        said[place][field] = value
    return replace(
        file,
        profile=_profile(**said["profile"]),
        self_reported_routine=(
            pgu.SelfReportedRoutine(**said["routine"]) if said["routine"] else None
        ),
    )


def _then(first, later):
    """``later`` over ``first``: a question answered again takes the new answer."""

    def question(key):
        return _QUESTION.get(key[1], key[1])

    again = {question(key) for key in later}
    return {**{k: v for k, v in first.items() if question(k) not in again}, **later}


@pytest.mark.parametrize(
    "answers, read, bp, drinks",
    [
        (_BP_ANSWERS, pgu.hypertension_input_for, None, None),
        (_BP_ANSWERS, pgu.hypertension_input_for, (151, 96), None),
        (_BP_ANSWERS, pgu.hypertension_input_for, (114, 72), None),
        (_ALCOHOL_ANSWERS, pgu.alcohol_input_for, None, None),
        (_ALCOHOL_ANSWERS, pgu.alcohol_input_for, None, 2.0),
    ],
)
def test_a_later_answer_reads_as_if_it_had_been_the_first(
    db_with, answers, read, bp, drinks
):
    """Every pair of answers, with and without a log on file.

    The stored status used to stand in for the answers behind it, so "treated"
    hid a week of high readings from every later reader.
    """
    days = [(date(2026, 1, 1) + timedelta(days=n)).isoformat() for n in range(28)]
    file = db_with(
        bp_rows=_bp_rows([bp] * 7 if bp else []),
        alcohol_rows=[(day, drinks) for day in days] if drinks else [],
    )
    loaded = [load_baseline(_answered(file, first)) for first in answers]
    for first, older in zip(answers, loaded):
        for later in answers:
            together = _then(first, later)
            fresh = loaded[answers.index(together)]
            assert read(older, _answered(file, later)) == read(
                fresh, _answered(file, together)
            ), (first, later)


def test_high_readings_rule_out_the_cuff_after_medication_stops(db_with):
    file = db_with(bp_rows=_bp_rows([(151, 96)] * 7))
    older = load_baseline(replace(file, self_reported_routine=_ON_MEDS))
    assert older["profile_inputs"]["hypertension"]["status"] == "treated_hypertensive"
    context = replace(file, self_reported_routine=_NO_MEDS)
    bp = pgu.hypertension_input_for(older, context)
    assert bp["status"] == "measured_hypertensive"
    spec = pgu.build_preventive_specs(older, context)[pgu.BP_CUFF_ID]
    assert spec.input_status == "not_applicable"
