"""Unknown profile inputs are not negatives.

health.db can hold no blood-pressure readings and no alcohol log. On the ground-up
path hypertension is declared, measured or unknown, and an unknown status averages
each item's effects over a sourced age/sex prevalence prior. A probability needs separate
catalog runs for each status. Alcohol intake is declared, read from ``nutrition.alcohol_drinks`` when
enough days are logged, or flagged "needs input".

All data here is synthetic.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal.analyzer import AnalysisConfig, Decision, evaluate_decisions
from optiqal.catalog import (
    CATALOG,
    PUBLIC_CONDITION_SPECS,
    evaluate_public_condition,
    simulate_catalog,
    simulate_catalog_entry,
)
from optiqal.combination import combine_intervention_effects, simulate_combined_qaly
from optiqal.intervention import Distribution, MortalityEffect, PairedDraws
from optiqal.precompute import _simulate_single_profile
from optiqal.profile import (
    Profile,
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
from optiqal.simulate import population_average_profile
from optiqal.sleep import (
    SleepMetrics,
    estimate_sleep_burden,
    sleep_baseline_mortality_multiplier,
)

CATEGORIES = ("exercise", "diet", "sleep", "stress", "smoking", "supplement")


# ---------------------------------------------------------------------------
# Weight, smoking and activity
# ---------------------------------------------------------------------------


def test_nothing_known_changes_no_effect():
    """Every reading of such a person works, and none changes an item's effect."""
    unknown = population_average_profile(40, "male")
    assert unknown.bmi_midpoint is None
    for category in ("exercise", "diet", "sleep", "stress", "supplement"):
        assert get_intervention_modifier(unknown, category) == 1.0
        breakdown = get_intervention_modifier_breakdown(unknown, category)
        assert breakdown["combined"] == 1.0


def test_an_item_that_needs_the_weight_is_left_out_without_it():
    """The other items have a value."""
    known = resolve_protocol_context(None)
    unknown = replace(known, profile=population_average_profile(40, "male"))
    names = {}
    for context in (known, unknown):
        baseline = load_baseline(context)
        context = apply_profile_inputs(context, baseline)
        specs = {
            **build_specs(baseline, context),
            **pgu.build_additional_specs(baseline, context),
        }
        items = {item["id"]: item for item in pgu.load_protocol_items(context)}
        assert set(items) <= set(specs)
        names[context.profile.bmi_category] = set(items)
        if context.profile.bmi_category is None:
            assert "semaglutide" not in specs
            for item_id in ("statin_5mg", "hiit_1x_week", "finasteride_1.25mg"):
                value = pgu.estimate_item(
                    items[item_id], specs[item_id], baseline, context
                )
                assert value["total_qaly"] > 0.0
    assert names.pop(None) == set().union(*names.values()) - {"semaglutide"}


def _profile(**changes) -> Profile:
    base = Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False if "hypertension_probability" not in changes else None,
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
        # person file contains.
        return replace(
            resolve_protocol_context(None), health_db=path, self_reported_routine=None
        )

    return build


def _bp_rows(pairs, keys=("bp_systolic", "bp_diastolic")):
    """One pair of readings a day, up to today."""
    rows = []
    for offset, (sbp, dbp) in enumerate(pairs):
        day = (date.today() - timedelta(days=offset)).isoformat()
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
    assert resolved.has_hypertension is None


def test_missing_tables_are_unknown_not_errors(db_with):
    context = db_with(tables=False)
    inputs = load_baseline(context)["profile_inputs"]
    assert inputs["hypertension"]["status"] == "unknown"
    assert inputs["alcohol"]["status"] == "needs_input"


def test_measured_normotensive_and_hypertensive(db_with):
    normal = db_with(bp_rows=_bp_rows([(118, 76), (121, 74), (116, 78)]))
    normal = pgu.update_profile(normal, taking_bp_medication=False)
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
    htn = resolve_hypertension_input(_profile(has_hypertension=True), bp)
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


def test_alcohol_rows_give_drinks_per_week(db_with):
    rows = [
        ((date.today() - timedelta(days=offset)).isoformat(), value)
        for offset, value in enumerate([0, 2, 0, 1, 0, 0, 4] * 2)
    ]
    context = db_with(alcohol_rows=rows)
    alcohol = load_baseline(context)["profile_inputs"]["alcohol"]
    assert alcohol["status"] == "logged"
    assert alcohol["drinks_per_week"] == pytest.approx(7.0)
    assert alcohol["logged_n_days"] == 14
    profile = apply_profile_inputs(context, load_baseline(context)).profile
    assert profile.alcohol_drinks_per_week == pytest.approx(7.0)


# --- an unknown status is an average, or an error --------------------------


# Everything on the public path that depends on the status, as a value of a profile.
_STATIN, _ASPIRIN, _GLP1 = (
    CATALOG[name] for name in ("statin_5mg", "aspirin_81mg", "semaglutide")
)


def _built(profile, *entries):
    return [entry.to_intervention(profile=profile) for entry in entries]


def _strong_stack(profile):
    """Five items that together reach the lowest hazard ratio a stack may have."""
    return [
        replace(item, id=f"made_up_{i}", mortality=_point_hazard(0.64))
        for i, item in enumerate(_built(profile, *[_STATIN] * 5))
    ]


def _point_hazard(value):
    return MortalityEffect(
        hazard_ratio=Distribution(type="point", params={"value": value})
    )


PUBLIC_READERS = {
    **{
        f"modifier for {category}": (
            lambda p, category=category: get_intervention_modifier(p, category)
        )
        for category in ("exercise", "diet")
    },
    **{
        f"breakdown for {category}": (
            lambda p, category=category: get_intervention_modifier_breakdown(
                p, category
            )
        )
        for category in ("exercise", "diet")
    },
    **{
        f"hazard of {entry.id}": (
            lambda p, entry=entry: (
                combine_intervention_effects(_built(p, entry), p).combined_hr
            )
        )
        for entry in (_STATIN, _ASPIRIN, _GLP1)
    },
    **{
        f"multiplier of {entry.id}": entry.profile_effect_multiplier
        for entry in (_STATIN,)
    },
    "hazard corrected for bias": lambda p: _STATIN.corrected_hr_observed(0.3, p),
    # An item built for a known status, and then used for an unknown one.
    "hazard of an item from elsewhere": lambda p: (
        combine_intervention_effects(_built(_profile(), _STATIN), p).combined_hr
    ),
    "hazard of a strong stack": lambda p: (
        combine_intervention_effects(_strong_stack(p), p).combined_hr
    ),
    "simulated stack": lambda p: (
        simulate_combined_qaly(
            _built(p, _STATIN, _ASPIRIN), p, n_simulations=16, random_state=1
        ).mean
    ),
    "catalog entry": lambda p: simulate_catalog_entry(_STATIN, p, n_simulations=16)[0][
        "total_qaly"
    ],
    "catalog": lambda p: [
        (row["id"], row["total_qaly"])
        for row in simulate_catalog(
            p, n_simulations=16, catalog_entries={"statin_5mg": _STATIN}
        )
    ],
    "decision": lambda p: str(
        evaluate_decisions(
            [Decision("add", "statin_5mg", "Add a statin")],
            AnalysisConfig(profile=p, n_simulations=16),
        )
    ),
    # Also from elsewhere, and "medical", which no profile modifier applies to. So the
    # worker's own reading of the status is what stops it.
    "stored result": lambda p: _simulate_single_profile(
        (replace(_built(_profile(), _STATIN)[0], category="medical"), p, 16, 0.03, 1)
    ),
    **{
        f"public condition {name}": (
            lambda p, spec=spec: evaluate_public_condition(
                spec, profile=p, sleep_estimate=None
            )
        )
        for name, spec in PUBLIC_CONDITION_SPECS.items()
        if any(rule.field == "has_hypertension" for rule in spec.profile_rules)
    },
}


@pytest.mark.parametrize("reader", PUBLIC_READERS)
def test_the_public_path_needs_a_known_status(reader):
    """More than one factor, a limit or a threshold may depend on it, so an average made
    before the last of them is another number than the average of the results."""
    read = PUBLIC_READERS[reader]
    person = {"age": 50, "activity_level": "light"}
    if reader != "stored result":
        # A missing answer earns no status-specific adjustment.
        read(_profile(**person, has_hypertension=None))
    for p in (0.001, 0.5, 0.999):
        with pytest.raises(ValueError, match="status is unknown.*run it once for each"):
            read(_profile(**person, hypertension_probability=p))
    no, yes = (
        read(_profile(**person, has_hypertension=status)) for status in (False, True)
    )
    if not reader.startswith("public condition"):
        assert no != yes
    # A probability of 0 or 1 is an answer.
    assert read(_profile(**person, hypertension_probability=0)) == no
    assert read(_profile(**person, hypertension_probability=1)) == yes


@pytest.mark.parametrize(
    "field, wrong, kind",
    [
        ("taking_bp_medication", "sometimes", "true or false"),
        ("alcohol_drinks_per_week", "sometimes", "a number"),
        ("hypertension_probability", True, "a number"),
    ],
)
@pytest.mark.parametrize("holder", ["report", "profile"])
def test_a_wrong_answer_is_told_how_to_say_unknown(field, wrong, kind, holder):
    with pytest.raises(ValueError) as error:
        if holder == "report":
            pgu.SelfReportedRoutine(**{field: wrong})
        else:
            replace(pgu.resolve_protocol_context(None).profile, **{field: wrong})
    assert str(error.value) == f"{field} must be {kind}, or null if unknown"


def test_the_message_does_not_repeat_the_probability():
    with pytest.raises(ValueError) as error:
        _profile(hypertension_probability=0.123).known_hypertension
    assert "123" not in str(error.value)


@pytest.mark.parametrize("category", ["sleep", "stress", "smoking", "supplement"])
def test_a_modifier_without_the_status_takes_an_unknown_one(category):
    unknown = _profile(hypertension_probability=0.5)
    for profile in (_profile(), _profile(has_hypertension=True)):
        assert get_intervention_modifier(unknown, category) == (
            get_intervention_modifier(profile, category)
        )


@settings(max_examples=200, deadline=None)
@given(
    item_id=st.sampled_from(sorted(CATALOG)),
    p=st.floats(min_value=0.0, max_value=1.0),
    diabetes=st.booleans(),
    bmi=st.sampled_from(["normal", "overweight", "obese", "severely_obese"]),
)
def test_the_ground_up_effect_is_the_expectation_over_status(item_id, p, diabetes, bmi):
    entry = CATALOG[item_id]
    base = _profile(has_diabetes=diabetes, bmi_category=bmi, has_hypertension=None)
    yes = entry.profile_effect_multiplier(replace(base, has_hypertension=True))
    no = entry.profile_effect_multiplier(replace(base, has_hypertension=False))
    mixed = pgu.expected_profile_effect(
        entry, replace(base, hypertension_probability=p)
    )
    assert mixed == pytest.approx(p * yes + (1 - p) * no, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_degenerate_probabilities_equal_the_known_status_exactly(p):
    for entry in CATALOG.values():
        known = entry.profile_effect_multiplier(_profile(has_hypertension=bool(p)))
        stated = _profile(hypertension_probability=p)
        assert entry.profile_effect_multiplier(stated) == known
        assert pgu.expected_profile_effect(entry, stated) == known
    for category in CATEGORIES:
        known = get_intervention_modifier(_profile(has_hypertension=bool(p)), category)
        assert (
            get_intervention_modifier(_profile(hypertension_probability=p), category)
            == known
        )


def test_an_unknown_status_has_its_own_key():
    """Stored results are looked up by key, and the "no" ones aren't for it."""
    no, yes = _profile(), _profile(has_hypertension=True)
    unknown = _profile(hypertension_probability=0.3)
    assert len({no.key, yes.key, unknown.key}) == 3
    assert len({no.key_v2, yes.key_v2, unknown.key_v2}) == 3
    for known, p in ((no, 0.0), (yes, 1.0)):
        assert _profile(hypertension_probability=p).key == known.key
    # Nor is one probability's result another's.
    likelier = _profile(hypertension_probability=0.9)
    assert likelier.key != unknown.key and likelier.key_v2 != unknown.key_v2


@pytest.mark.parametrize(
    "field", ["hypertension_probability", "alcohol_drinks_per_week"]
)
@pytest.mark.parametrize(
    "value",
    [
        "0",
        "1",
        "private",
        True,
        -1,
        float("inf"),
        float("nan"),
        pytest.param(10**400, id="huge"),
    ],
)
def test_a_number_on_the_profile_is_a_finite_one(field, value):
    """And so is one in the self-report, which has the same check."""
    with pytest.raises(ValueError) as error:
        _profile(**{field: value})
    assert str(error.value).startswith(f"{field} must be a")
    assert "private" not in str(error.value)
    assert error.value.__cause__ is error.value.__context__ is None
    # A whole number becomes a float, so the output is the same for 1 and 1.0.
    profile = _profile(**{field: 1})
    if field == "hypertension_probability":
        assert (
            profile.has_hypertension is True
            and profile.hypertension_probability is None
        )
    else:
        assert type(getattr(profile, field)) is float


def test_statin_transport_rises_under_the_prior():
    """The statin's 0.45 'healthy, normotensive' shrinkage no longer fires in full."""
    statin = CATALOG["statin_5mg"]
    p = hypertension_prevalence_prior(40, "male")["probability"]
    no = statin.profile_effect_multiplier(_profile())
    yes = statin.profile_effect_multiplier(_profile(has_hypertension=True))
    mixed = pgu.expected_profile_effect(statin, _profile(hypertension_probability=p))
    assert no < mixed < yes
    assert mixed == pytest.approx(p * yes + (1 - p) * no)
    omitted = _profile(has_hypertension=None)
    assert pgu.expected_profile_effect(statin, omitted) == pytest.approx(
        0.559 + 0.441 * 0.45
    )


def _glp1(baseline, profile):
    context = replace(resolve_protocol_context(None), profile=profile)
    return build_glp1_phenotype_model(
        baseline, apply_profile_inputs(context, baseline).person
    )


def test_glp1_need_score_uses_the_expectation():
    baseline = load_baseline()
    no = _glp1(baseline, _profile())
    yes = _glp1(baseline, _profile(has_hypertension=True))
    half = _glp1(baseline, _profile(hypertension_probability=0.5))
    low, high = no["cardiometabolic_signal"], yes["cardiometabolic_signal"]
    assert 0 < low < high < 1  # neither end is cut off
    assert half["cardiometabolic_signal"] == pytest.approx((low + high) / 2, abs=1e-4)


# People whose results differ with hypertension in different ways: changes to the
# profile, labs and lipid need. With hypertension the semaglutide need score of the
# one "at the cap" is cut off at 1, and without it the score is under 1.
PEOPLE = {
    "lean": ({}, {}),
    "overweight": ({"bmi_category": "overweight"}, {"LDL": 42.0}),
    "at the cap": (
        {"age": 50, "bmi_category": "overweight", "has_diabetes": True},
        {"HbA1c": 6.6, "LDL": 120.0, "Triglycerides": 250.0},
    ),
    "obese": (
        {"age": 62, "bmi_category": "obese"},
        {"HbA1c": 6.1, "LDL": 130, "Triglycerides": 175},
    ),
    "severely obese": (
        {"age": 71, "bmi_category": "severely_obese"},
        {"HbA1c": 6.1, "LDL": 103},
    ),
}


@pytest.mark.parametrize("p", [0.1, 0.559, 0.9])
@pytest.mark.parametrize("person", PEOPLE)
def test_every_item_takes_the_average_over_the_two_statuses(person, p):
    """The average of the two results, and not the result of an average input."""
    changes, labs = PEOPLE[person]
    baseline = load_baseline()
    baseline = {
        **baseline,
        "labs": {**baseline.get("labs", {}), **labs},
    }

    def effects(**status):
        profile = _profile(**changes, **status)
        context = replace(resolve_protocol_context(None), profile=profile)
        specs = {
            **build_specs(baseline, context),
            **pgu.build_additional_specs(baseline, context),
        }
        return {
            (item_id, name): value
            for item_id, spec in specs.items()
            for name, value in {
                "log_hr": math.log(spec.observed_hr or 1.0),
                "qol": spec.qol_annual or 0.0,
                "qol_penalty": spec.qol_penalty_annual,
                **(spec.sleep_component_relief or {}),
            }.items()
        }

    yes, no = effects(has_hypertension=True), effects(has_hypertension=False)
    mixed = effects(hypertension_probability=p)
    assert yes.keys() == no.keys() == mixed.keys()
    moved = {key for key, value in yes.items() if value != no[key]}
    assert {item_id for item_id, _ in moved} == (
        set() if person == "lean" else {"semaglutide"}
    )
    if person == "overweight":
        relief = {"breathing", "daytime", "quality"}
        assert {name for _, name in moved} == {"log_hr", "qol", "qol_penalty", *relief}
    for key, value in mixed.items():
        # The sleep relief is rounded to 4 decimals, and the rest to 6.
        rounding = 1e-4 if key[1] in ("breathing", "daytime", "quality") else 2e-6
        average = p * yes[key] + (1 - p) * no[key]
        assert value == pytest.approx(average, abs=rounding), key


@pytest.mark.parametrize("p", [0.1, 0.559, 0.9])
@pytest.mark.parametrize("person", PEOPLE)
def test_the_hazard_that_a_personal_run_simulates_is_the_average(
    person, p, monkeypatch
):
    """Of every item, for someone who sleeps badly, with every later factor applied."""
    changes, labs = PEOPLE[person]
    baseline = load_baseline()
    baseline = {
        **baseline,
        "labs": {**baseline.get("labs", {}), **labs},
    }

    # Breathing trouble that a sleep study confirmed lowers survival, and the drug
    # relieves some of it.
    sleep = replace(
        estimate_sleep_burden(SleepMetrics(duration_hours=5.5, spo2=91.0)),
        breathing_mortality_gate=1.0,
    )
    assert sleep_baseline_mortality_multiplier(sleep) > 1.0

    class SimulatedError(Exception):
        pass

    def simulate(intervention, profile, **settings):
        ratio = intervention.mortality.hazard_ratio
        modifier = get_intervention_modifier(profile, intervention.category)
        # An item valued by its risk factors has a ratio per simulation.
        own = (
            tuple(ratio.draws)
            if isinstance(ratio, PairedDraws)
            else math.log(ratio.mean) * modifier
        )
        raise SimulatedError(
            own, math.log(settings["global_intervention_hr_multiplier"])
        )

    monkeypatch.setattr(pgu, "simulate_qaly_profile_vectorized", simulate)

    def log_hazards(**status):
        profile = _profile(**changes, **status)
        context = replace(resolve_protocol_context(None), profile=profile)
        specs = {
            **build_specs(baseline, context),
            **pgu.build_additional_specs(baseline, context),
        }
        resolved = apply_profile_inputs(context, baseline)
        hazards = {}
        for item_id, spec in specs.items():
            with pytest.raises(SimulatedError) as simulated:
                pgu.simulate_structured_qaly(spec, item_id, sleep, resolved.person)
            for part, value in zip(("own", "sleep"), simulated.value.args):
                hazards[item_id, part] = value
        return hazards

    # An open answer is no "no", so this says it.
    yes = log_hazards(has_hypertension=True)
    no = log_hazards(hypertension_probability=0.0)
    mixed = log_hazards(hypertension_probability=p)
    assert yes.keys() == no.keys() == mixed.keys()
    moved = {key for key in yes if yes[key] != no[key]}
    if person == "lean":
        # Its trials are of people without vascular disease, whatever their status.
        assert ("aspirin_81mg", "own") not in moved
        by_pressure = {"garlic_1200", "cocoa_flavanols_500", "magnesium_200"}
        by_pressure.add("magnesium_citrate_150")
        assert {(item_id, "own") for item_id in by_pressure} <= moved
        # These two change LDL alone.
        assert not {("statin_5mg", "own"), ("egcg_400", "own")} & moved
    else:
        assert ("semaglutide", "own") in moved
    if person == "overweight":
        assert ("semaglutide", "sleep") in moved
    for key, value in mixed.items():
        if isinstance(value, tuple):
            # Each simulation has hypertension or not, and this share of them has it.
            has_it = np.array(value) == yes[key]
            np.testing.assert_array_equal(value, np.where(has_it, yes[key], no[key]))
            if key in moved:
                assert has_it.mean() == pytest.approx(p, abs=1e-3), key
            continue
        # Semaglutide's own hazard ratio is rounded to 6 decimals, and its sleep
        # relief to 4.
        rounding = 1e-5 if key[0] == "semaglutide" else 1e-12
        average = p * yes[key] + (1 - p) * no[key]
        assert value == pytest.approx(average, abs=rounding), key


def test_semaglutides_model_refuses_an_unknown_weight():
    with pytest.raises(ValueError, match="known weight"):
        _glp1({}, population_average_profile(40, "male"))


def test_a_need_score_at_its_cap_is_not_read_as_a_diagnosis():
    changes, labs = PEOPLE["at the cap"]
    baseline = {"labs": labs}
    no, unknown, yes = (
        _glp1(baseline, _profile(**changes, **status))
        for status in (
            {},
            {"hypertension_probability": 0.559},
            {"has_hypertension": True},
        )
    )
    assert no["cardiometabolic_signal"] == 0.925
    assert unknown["cardiometabolic_signal"] == 0.9669
    assert yes["cardiometabolic_signal"] == 1.0
    for name in ("annual_weight_qol_gain", "annual_lean_mass_penalty", "cv_transport"):
        assert no[name] < unknown[name] < yes[name]
    assert no["observed_hr"] > unknown["observed_hr"] > yes["observed_hr"]


def test_garlic_text_says_how_bp_counts(db_with):
    """In the same words whether or not the answer is in the profile yet."""
    texts = {}
    readings = {"unknown": [], "high": [(150, 95)] * 7, "normal": [(114, 72)] * 7}
    for name, pairs in readings.items():
        context = replace(
            db_with(bp_rows=_bp_rows(pairs)),
            self_reported_routine=pgu.SelfReportedRoutine(taking_bp_medication=False),
        )
        baseline = load_baseline(context)
        for read in (context, apply_profile_inputs(context, baseline)):
            text = build_specs(baseline, read)["garlic_1200"].personalization
            assert "depends on your BP status" in text
            assert texts.setdefault(name, text) == text
    assert "not known" in texts["unknown"]
    assert "% chance of hypertension" in texts["unknown"]
    assert "measured hypertensive" in texts["high"]
    assert "systolic pressure by 8.7 mm Hg" in texts["high"]
    assert "what trials found in people without hypertension" in texts["normal"]
    assert "systolic pressure by 1.5 mm Hg" in texts["normal"]


_NO_MEDS = pgu.SelfReportedRoutine(taking_bp_medication=False)
_DIAGNOSED = pgu.SelfReportedRoutine(hypertension_probability=1)
_HAS_NONE = pgu.SelfReportedRoutine(hypertension_probability=0)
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
        ({}, _DIAGNOSED, None, [], "declared_hypertensive", None),
        ({}, None, _DIAGNOSED, [], "declared_hypertensive", None),
        ({}, _HAS_NONE, None, [], "declared_normotensive", None),
        # Medication could be what makes the readings normal.
        ({}, None, None, [(114, 72)] * 7, "unknown", None),
        ({}, _NO_MEDS, None, [(114, 72)] * 7, "measured_normotensive", False),
        ({}, None, _NO_MEDS, [(114, 72)] * 7, "measured_normotensive", False),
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
        ({}, _HAS_NONE, _DIAGNOSED, [], "declared_normotensive", None),
        (
            {"has_hypertension": True},
            _HAS_NONE,
            None,
            [],
            "declared_hypertensive",
            None,
        ),
        ({}, _HAS_NONE, None, [(150, 95)] * 7, "declared_normotensive", None),
        # What only the baseline knows still counts, answer by answer.
        ({"has_hypertension": True}, None, _ON_MEDS, [], "treated_hypertensive", True),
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
        loading,
        self_reported_routine=routine,
        profile=_profile(**{"has_hypertension": None, **declared}),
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
        assert applied.has_hypertension is bp["has_hypertension"]
        assert applied.taking_bp_medication is medication
        drinks = pgu.alcohol_input_for(baseline, context)
        # Each answer is read on its own: one the context leaves open is still
        # the baseline's.
        said = [r.alcohol_drinks_per_week for r in (routine, stored) if r is not None]
        expected = next((d for d in said if d is not None), None)
        assert drinks.get("drinks_per_week") == expected
        if status == "unknown":
            prior = hypertension_prevalence_prior(
                40,
                "male",
                untreated=medication is False,
                normal_readings=bool(readings),
            )
            assert bp["probability"] == prior["probability"]


def test_profile_rejects_out_of_range_inputs():
    with pytest.raises(ValueError):
        _profile(hypertension_probability=1.5)
    with pytest.raises(ValueError):
        _profile(alcohol_drinks_per_week=-1.0)


def test_a_plain_profile_declares_no_probability():
    assert _profile().hypertension_probability is None
    assert (
        Profile(
            age=40,
            sex="male",
            bmi_category="normal",
            smoking_status="never",
            has_diabetes=False,
        ).has_hypertension
        is None
    )


# --- a declaration is never confused with a resolved value ------------------


def test_a_new_declaration_wins_over_an_older_baseline(db_with):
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
    changed = pgu.update_profile(once, has_hypertension=True, age=61)
    declared = pgu.declared_profile(changed)
    assert declared.has_hypertension is True and declared.age == 61
    assert declared.hypertension_probability is None
    assert (
        pgu.hypertension_input_for(baseline, changed)["status"]
        == "declared_hypertensive"
    )


def test_the_later_of_a_diagnosis_and_a_probability_is_the_answer(db_with):
    """They answer one question, so each takes the other back."""
    context = db_with()
    baseline = load_baseline(context)
    said = {}
    for answer, status in (
        ({"has_hypertension": True}, "declared_hypertensive"),
        ({"hypertension_probability": 0.0}, "declared_normotensive"),
        ({"has_hypertension": True}, "declared_hypertensive"),
        ({"hypertension_probability": 0.3}, "declared_probability"),
        ({"hypertension_probability": None}, "unknown"),
        ({"has_hypertension": True}, "declared_hypertensive"),
        ({"has_hypertension": False}, "declared_normotensive"),
        ({"has_hypertension": None}, "unknown"),
        ({"hypertension_probability": 0.0}, "declared_normotensive"),
        # An answer to another question leaves this one alone.
        ({"alcohol_drinks_per_week": 2.0}, "declared_normotensive"),
    ):
        said.update(answer)
        resolved = apply_profile_inputs(context, baseline)
        context = pgu.update_profile(resolved, **answer)
        assert pgu.hypertension_input_for(baseline, context)["status"] == status, said


def test_a_baseline_with_nothing_on_record_leaves_every_answer_unknown(db_with):
    context = db_with()
    bare = {**load_baseline(context), "profile_inputs": None}
    applied = apply_profile_inputs(context, bare).profile
    prior = hypertension_prevalence_prior(applied.age, applied.sex)["probability"]
    assert applied.hypertension_probability == prior
    assert applied.alcohol_drinks_per_week is None


def test_rounding_a_display_does_not_change_a_decision(db_with, monkeypatch):
    monkeypatch.setattr(pgu, "N_SIMULATIONS", 200)
    rows = _bp_rows([(130, 75)] * 24 + [(129, 75)])
    context = db_with(bp_rows=[row for row in rows if row[2] == "bp_systolic"])
    context = pgu.update_profile(context, age=55, sex="male")
    draws = []
    for show in (False, True):
        run = replace(context, publish_bp_readings=show)
        baseline = load_baseline(run)
        assert baseline["_systolic"] == pytest.approx(129.96)
        htn = baseline["profile_inputs"]["hypertension"]
        assert htn["answers"]["measured"] is None
        assert htn["readings"].get("mean_systolic") == (130.0 if show else None)
        run = apply_profile_inputs(run, baseline)
        assert run.profile.expected_hypertension == 0.559
        spec = build_specs(baseline, run)["garlic_1200"]
        item = next(i for i in pgu.load_protocol_items(run) if i["id"] == spec.item_id)
        estimate = pgu.estimate_item(item, spec, baseline, run, include_draws=True)
        assert estimate["risk_factors"]["sbp_fall_mm_hg"] == pytest.approx(
            5.52, abs=0.005
        )
        draws.append(estimate["_total_draws"])
    np.testing.assert_array_equal(*draws)


def test_readings_still_decide_when_nothing_is_declared(db_with):
    context = db_with(bp_rows=_bp_rows([(128, 82), (126, 81)]))
    baseline = load_baseline(context)
    assert (
        pgu.hypertension_input_for(baseline, context)["status"]
        == "measured_hypertensive"
    )
    assert context.profile.has_hypertension is None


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
        _profile(hypertension_probability=probability), {}
    )
    assert result["status"] == status
    assert result["needs_input"] is (probability == 0.4)
    known = None if probability == 0.4 else probability == 1.0
    assert result["has_hypertension"] is known
    assert result["probability"] == (0.4 if probability == 0.4 else None)
    # It outranks readings, so 0.0 is how a caller says "no hypertension".
    readings = {"n_days": 5, "mean_systolic": 150.0, "mean_diastolic": 95.0}
    assert (
        resolve_hypertension_input(
            _profile(hypertension_probability=probability), readings
        )["status"]
        == status
    )


@pytest.mark.parametrize(
    "changes, glycemic",
    [({"has_diabetes": True}, True), ({"has_hypertension": True}, False)],
)
def test_the_semaglutide_note_matches_the_person(db_with, changes, glycemic):
    context = db_with()
    context = replace(context, profile=_profile(**changes))
    baseline = load_baseline(context)
    spec = pgu.build_semaglutide_spec(
        baseline, apply_profile_inputs(context, baseline).person
    )
    assert "benefits are zeroed" not in spec.personalization
    assert "is present" not in spec.personalization
    assert ("glycemic gain of" in spec.personalization) is glycemic
    reason = "Diabetes or raised blood sugar gives" if glycemic else "No diabetes or"
    assert reason in spec.personalization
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
        {("routine", "hypertension_probability"): 1.0},
        {("routine", "hypertension_probability"): 0.0},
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
        profile=_profile(**{"has_hypertension": None, **said["profile"]}),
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
    """Every pair of answers, with and without a log on file."""
    days = [(date.today() - timedelta(days=n)).isoformat() for n in range(28)]
    file = db_with(
        bp_rows=_bp_rows([bp] * 7 if bp else []),
        alcohol_rows=[(day, drinks) for day in days] if drinks else [],
    )

    def contradicts(answers):
        medication = answers.get(
            ("profile", "taking_bp_medication"),
            answers.get(("routine", "taking_bp_medication")),
        )
        probability = answers.get(
            ("profile", "hypertension_probability"),
            answers.get(("routine", "hypertension_probability")),
        )
        return medication and probability is not None and probability < 1

    def settled(answers):
        # A profile that says it takes medication now supplies a diagnosis too.
        if (
            answers.get(("profile", "taking_bp_medication"))
            and ("profile", "hypertension_probability") not in answers
        ):
            return _then(answers, {("profile", "has_hypertension"): True})
        return answers

    loaded = []
    for supplied in answers:
        first = settled(supplied)
        if contradicts(first):
            with pytest.raises(ValueError, match="medication"):
                load_baseline(_answered(file, first))
            continue
        loaded.append((first, load_baseline(_answered(file, supplied))))
    for first, older in loaded:
        for later, _ in loaded:
            together = _then(first, later)
            if contradicts(together):
                with pytest.raises(ValueError, match="medication"):
                    read(older, _answered(file, later))
                continue
            fresh = next(data for answer, data in loaded if answer == settled(together))
            assert read(older, _answered(file, later)) == read(
                fresh, _answered(file, together)
            ), (first, later)


def test_an_answer_that_repeats_a_resolved_value_is_kept(db_with):
    """Medication "yes" resolves to hypertension; a diagnosis then says so too."""
    context = db_with()
    context = pgu.update_profile(context, taking_bp_medication=True)
    baseline = load_baseline(context)
    resolved = apply_profile_inputs(context, baseline)
    assert resolved.profile.has_hypertension is True
    answers = {"has_hypertension": True, "taking_bp_medication": False}
    updated = pgu.update_profile(resolved, **answers)
    fresh = pgu.update_profile(db_with(), **answers)
    assert pgu.declared_profile(updated) == pgu.declared_profile(fresh)
    for read in (updated, fresh):
        found = pgu.hypertension_input_for(baseline, read)
        assert found["status"] == "declared_hypertensive"


def test_editing_a_resolved_profile_directly_is_refused(db_with):
    context = db_with()
    baseline = load_baseline(context)
    resolved = apply_profile_inputs(context, baseline)
    edited = replace(resolved, profile=replace(resolved.profile, age=61))
    with pytest.raises(ValueError, match="update_profile"):
        apply_profile_inputs(edited, baseline)
