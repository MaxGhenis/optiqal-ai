"""Check both causes independently, reweighting by a single survival curve."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from population_reference import donors, reference, smoking_shares

from optiqal import lifecycle, population, profile, simulate, stack_interactions
from optiqal import protocol_ground_up as pgu
from optiqal.profile import Profile, ProtocolProfile

SEXES = ("male", "female")


def person(age=40, sex="male"):
    return Profile(age, sex, "normal", "never", False, False, "moderate")


AGES_ON_THE_FORM = range(20, 96)


def rates(p, **kwargs):
    return lifecycle.annual_death_rates(p.age, p.sex, p, **kwargs)


@pytest.mark.parametrize("sex", SEXES)
def test_both_causes_average_the_table_among_survivors(sex):
    largest = 0.0
    capped = False
    for age in range(25, 96):
        table = rates(simulate.population_average_profile(age, sex), last_age=110)
        assert np.array_equal(
            table.total,
            [lifecycle.CDC_LIFE_TABLE[sex][min(a, 100)] for a in table.ages],
        )
        w = population.weights(age, sex)[0].copy()
        scores = population.scores(population.REFERENCE[sex], population.lifestyle())
        a, b = population.scales(
            age,
            sex,
            tuple(table.table),
            tuple(table.vascular_share),
            population.lifestyle(),
            0.99,
        )
        for t, now in enumerate(table.ages):
            y, x = scores.at(now)
            vascular, other = population.capped(y * a[t], x * b[t], 0.99)
            total = vascular + other
            assert total.max() <= 0.99 + 1e-15
            capped |= total.max() >= 0.99
            for part, expected in (
                (vascular, table.vascular[t]),
                (other, table.other[t]),
            ):
                largest = max(largest, abs(np.average(part, weights=w) - expected))
            w *= 1 - total
    print(sex, "largest absolute gap", largest)
    assert capped and largest < 2e-14


def test_form_approximation():
    # Compare with the same people, excluding those the form excludes.
    for sex in SEXES:
        p = population.REFERENCE[sex]
        for age in (25, 40, 60, 80):
            initial, squared = population.weights(age, sex)
            w = initial * (p.known == 0)
            w = w / w.sum()
            widened = np.zeros(4)
            # With history alone settled, all the survey measurements remain.
            expected, _ = reference(
                replace(
                    simulate.population_average_profile(age, sex),
                    has_vascular_disease=False,
                ),
                last=110,
            )
            ages = np.arange(age, 111)
            deaths = np.zeros_like(expected)
            alive = np.zeros(len(ages))
            small = 0.0
            for i, j, k, d, h in product(
                range(4), range(4), [False, True], [False, True], [False, True]
            ):
                group = (
                    (p.bmi == i)
                    & (p.activity == j)
                    & ((p.smoke == 2) == k)
                    & (p.diabetes == d)
                    & (p.high == h)
                )
                mass = w[group].sum()
                if not mass:
                    continue
                form = Profile(
                    age,
                    sex,
                    population.WEIGHTS[i],
                    "current" if k else "not_current",
                    d,
                    h,
                    population.ACTIVITIES[j],
                    has_vascular_disease=False,
                )
                for share, answered in population._smoking_groups(form):
                    mask, _, dropped = population.match(answered)
                    widened[dropped] += share * mass
                    if initial[mask].sum() ** 2 < 100 * squared[mask].sum():
                        small += share * mass
                        assert dropped == 3
                own = rates(form, last_age=110)
                left = mass * np.r_[1.0, np.cumprod(1 - own.total[:-1])]
                deaths += left * np.array([own.vascular, own.other])
                alive += left
            ratio = deaths / alive / expected
            print(sex, age, "widening", widened, "under 100", small)
            print("first", ratio[:, 0], "range", ratio.min(axis=1), ratio.max(axis=1))
            print("worst ages", ages[abs(ratio - 1).argmax(axis=1)])
            assert np.isclose(widened.sum(), 1.0)
            assert abs(ratio[0, 0] - 1) < 0.02
            assert abs(ratio[1, 0] - 1) < 0.004
            assert max(abs(ratio[0] - 1)) < 0.032
            assert max(abs(ratio[1] - 1)) < 0.030


@pytest.mark.parametrize("sex", SEXES)
def test_order_in_each_year_and_effect_of_sleep(sex):
    base = replace(
        person(25, sex),
        has_vascular_disease=False,
        systolic_bp=110,
        non_hdl=130,
        egfr=75,
    )
    healthy = rates(base)
    for change in (
        dict(smoking_status="current"),
        dict(has_diabetes=True),
        dict(has_vascular_disease=True),
        dict(systolic_bp=150),
    ):
        own = rates(replace(base, **change))
        assert (own.vascular > healthy.vascular).all()
        assert (own.total > healthy.total).all()
    poor = rates(base, hazard_multiplier=1.2)
    for part in ("vascular", "other"):
        np.testing.assert_allclose(getattr(poor, part), 1.2 * getattr(healthy, part))


@pytest.mark.parametrize("sex", SEXES)
def test_each_worse_answer_on_the_form_raises_the_chance_of_dying(sex):
    wrong = []
    for age in AGES_ON_THE_FORM:
        for weight, activity in product(population.WEIGHTS, population.ACTIVITIES):
            first_year = {
                answers: rates(
                    Profile(
                        age,
                        sex,
                        weight,
                        "current" if answers[0] else "not_current",
                        answers[1],
                        answers[2],
                        activity,
                        has_vascular_disease=False,
                    ),
                    last_age=age,
                ).total[0]
                for answers in product([False, True], repeat=3)
            }
            for answers, rate in first_year.items():
                for i, question in enumerate(("smoking", "diabetes", "pressure")):
                    if not answers[i]:
                        worse = answers[:i] + (True,) + answers[i + 1 :]
                        if not first_year[worse] > rate:
                            wrong.append((age, weight, activity, answers, question))
    assert not wrong, (len(wrong), wrong[:5])


@pytest.mark.parametrize(
    "person",
    [
        # Each was in the wrong order under an earlier rule for former smokers. The
        # first is measured just below and just above the limit for high pressure.
        ProtocolProfile(
            58,
            "male",
            "normal",
            "not_current",
            True,
            activity_level="sedentary",
            has_vascular_disease=False,
            taking_bp_medication=False,
            non_hdl=130,
            egfr=75,
        ),
        Profile(
            27,
            "male",
            "severely_obese",
            "not_current",
            True,
            has_vascular_disease=False,
        ),
        Profile(
            90,
            "female",
            "severely_obese",
            "not_current",
            True,
            activity_level="moderate",
            has_vascular_disease=False,
        ),
    ],
)
def test_high_pressure_raises_the_rate_of_a_possible_former_smoker(person):
    measured = isinstance(person, ProtocolProfile)
    low, high = (
        rates(
            replace(
                person, has_hypertension=status, systolic_bp=sbp if measured else None
            )
        ).total[0]
        for status, sbp in ((False, 129), (True, 130))
    )
    assert high > low


@pytest.mark.parametrize(
    "answers, dropped",
    [
        ((40, "female", "normal", "active"), 0),
        ((50, "female", "severely_obese", "light"), 1),
        ((80, "female", "severely_obese", "moderate"), 2),
    ],
)
def test_share_of_former_smokers(answers, dropped):
    """Also where few people match and weight, then activity, leave the match."""
    age, sex, weight, activity = answers
    for diabetes, pressure in product([False, True], repeat=2):
        who = Profile(
            age,
            sex,
            weight,
            "not_current",
            diabetes,
            pressure,
            activity,
            has_vascular_disease=False,
        )
        assert population.match(who, always=("has_vascular_disease",))[2] == dropped
        expected = {status: share for share, status in smoking_shares(who)}
        assert population.share_that_stopped(who) == pytest.approx(expected["former"])


def test_two_scores_by_hand():
    # At 45 the fade is 1.45. The known-disease term still uses 45.
    first = replace(
        person(45),
        smoking_status="current",
        has_diabetes=True,
        has_vascular_disease=True,
        systolic_bp=150,
        non_hdl=180,
        egfr=45,
    )
    # At 95 the fade is .25. Pressure and kidney function add nothing.
    second = replace(
        person(95, "female"),
        bmi_category="overweight",
        smoking_status="former",
        activity_level="active",
        has_vascular_disease=False,
        systolic_bp=105,
        non_hdl=100,
        egfr=85,
    )
    for who, v, o in (
        (
            first,
            np.exp(
                1.45
                * (0.833 + 0.850 + 2 * 0.328 + 0.044 * (180 * 0.02586 - 3.5) + 0.629)
                + 1.027
                + 0.183 * 2.5
            ),
            2.8 * 1.33 * 1.48 * 0.91**-2.5,
        ),
        (
            second,
            0.9 * np.exp(0.25 * (0.089 + 0.044 * (100 * 0.02586 - 3.5))),
            1.11 * 1.34 * 0.9,
        ),
    ):
        mask, _, _ = population.match(who)
        y, x = population.scores(
            population.REFERENCE[who.sex], population.lifestyle(), who, mask
        ).at(who.age)
        np.testing.assert_allclose(y, v)
        np.testing.assert_allclose(x, o)


@pytest.mark.parametrize(
    "field,column",
    [
        ("has_diabetes", "diabetes"),
        ("has_hypertension", "high"),
        ("has_vascular_disease", "known"),
    ],
)
def test_missing_answer_uses_the_proportions_of_those_who_match(field, column):
    person = replace(
        simulate.population_average_profile(55, "female"),
        has_diabetes=False,
        has_hypertension=True,
        has_vascular_disease=False,
    )
    partial = replace(person, **{field: None})
    rows, weights = donors(partial)
    answers = rows[:, {"diabetes": 5, "high": 6, "known": 7}[column]]
    fraction = np.average(answers, weights=weights)
    assert 0 < fraction < 1
    own = rates(partial, last_age=55)
    low, high = (
        reference(replace(partial, **{field: answer}), last=55)[0]
        for answer in (False, True)
    )
    expected = (1 - fraction) * low + fraction * high
    np.testing.assert_allclose([own.vascular, own.other], expected, rtol=1e-12)


def test_unknown_history_and_a_pressure_probability():
    p = replace(
        simulate.population_average_profile(60, "male"), has_vascular_disease=None
    )
    rows, w = donors(p)
    chance = np.average(rows[:, 7], weights=w)
    for field, mixed, fraction in [
        ("has_vascular_disease", p, chance),
        (
            "has_hypertension",
            replace(person(60), has_hypertension=None, hypertension_probability=0.3),
            0.3,
        ),
    ]:
        low, high = (
            reference(replace(mixed, hypertension_probability=None, **{field: status}))[
                0
            ]
            for status in (False, True)
        )
        combined = rates(mixed)
        for t in range(len(combined.total)):
            expected = (1 - fraction) * low[:, t] + fraction * high[:, t]
            assert [combined.vascular[t], combined.other[t]] == pytest.approx(
                expected, abs=1e-12
            )
            fraction *= (1 - high[:, t].sum()) / (1 - expected.sum())


def test_a_stacks_exposure_follows_a_changed_ratio(monkeypatch):
    before = stack_interactions._baseline_survival(person())
    monkeypatch.setitem(profile.SMOKING_MORTALITY_RR, "current", 4.0)
    after = stack_interactions._baseline_survival(person())
    assert after[1] > before[1]


@pytest.mark.parametrize(
    "sex,chance,heart,stroke,every",
    [("male", 0.002855, 7958, 1218, 64093), ("female", 0.001512, 3649, 868, 33337)],
)
def test_the_vascular_chance_at_40_is_that_of_the_published_tables(
    sex, chance, heart, stroke, every
):
    today = lifecycle.annual_death_rates(40, sex, last_age=40)
    assert today.total[0] == chance
    assert today.vascular[0] == pytest.approx(chance * (heart + stroke) / every)


def test_an_unknown_answer_is_never_read_as_a_no():
    unknown = simulate.population_average_profile(40, "male")
    healthy = replace(unknown, has_diabetes=False, has_hypertension=False)
    assert unknown.expected_hypertension is None
    with pytest.raises(ValueError, match="unknown"):
        unknown.known_hypertension
    for key in ("key", "key_v1", "key_v2"):
        assert getattr(unknown, key) != getattr(healthy, key)


@pytest.mark.parametrize("answer", [None, False, True])
def test_a_report_asks_for_a_missing_history_of_heart_disease(answer):
    baseline = {"labs": {"LDL": 100.0, "Triglycerides": 90.0}}
    flags = pgu.needs_input_flags(
        baseline, replace(person(), has_vascular_disease=answer)
    )
    assert flags == (["heart_disease_history"] if answer is None else [])


@pytest.mark.parametrize("off", [-1, 0, 1])
def test_a_rate_at_the_limit_is_exactly_the_limit(monkeypatch, off):
    """Whatever way the two parts are rounded, on any machine."""
    limit = lifecycle.MAX_ANNUAL_MORTALITY
    vascular = 0.25
    other = limit - vascular + off * np.spacing(limit)

    def at_the_limit(profile, table, *_):
        return np.full(len(table), vascular), np.full(len(table), other), 1.0

    monkeypatch.setattr(lifecycle, "personal", at_the_limit)
    assert (rates(person(96)).total == limit).all()


def test_an_effect_that_grows_with_hypertension_needs_a_known_one():
    known = person()
    unknown = replace(known, has_hypertension=None)
    high = replace(known, has_hypertension=True)
    unsettled = replace(unknown, hypertension_probability=0.3)
    for category in ("exercise", "diet"):
        plain = profile.get_intervention_modifier(known, category)
        assert profile.get_intervention_modifier(unknown, category) == plain
        assert profile.get_intervention_modifier(high, category) > plain
        with pytest.raises(ValueError, match="unknown"):
            profile.get_intervention_modifier(unsettled, category)


def test_person_b_keeps_the_history_share_before_smoking_is_dropped():
    b = Profile(55, "male", "overweight", "current", False, True, "moderate")
    rows, w = donors(b)
    prevalence = w[rows[:, 7] == 1].sum()
    assert prevalence == pytest.approx(0.15096, abs=0.000005)
    for history, expected in [(False, 200.869), (True, 736.076), (None, 281.66)]:
        p = replace(b, has_vascular_disease=history)
        actual = rates(p)
        assert actual.vascular[0] * 100000 == pytest.approx(expected, abs=0.01)
        np.testing.assert_allclose(
            [actual.vascular, actual.other], reference(p)[0], rtol=1e-11
        )


@pytest.mark.parametrize(
    "answer", ["has_diabetes", "has_hypertension", "has_vascular_disease"]
)
def test_missing_answer_with_all_optional_restrictions(answer):
    person = Profile(
        55,
        "male",
        "overweight",
        "current",
        False,
        True,
        "moderate",
        has_vascular_disease=False,
    )
    partial = replace(person, **{answer: None})
    actual = rates(partial)
    np.testing.assert_allclose(
        [actual.vascular, actual.other], reference(partial)[0], rtol=1e-11
    )


def test_age_and_sex_alone_need_no_pressure_answer():
    man = Profile(55, "male", None, None, None, activity_level=None)
    assert rates(man).total[0] == 0.007039
    np.testing.assert_array_equal(rates(man).total, rates(man).table)


def test_lookup_uses_only_the_grid():
    from optiqal.precompute import (
        ProfilePrecomputedIntervention,
        ProfilePrecomputedResult,
    )

    p = person()
    row = ProfilePrecomputedResult(
        40, "male", "normal", "never", False, False, "moderate"
    )
    table = ProfilePrecomputedIntervention(
        "id", "example", "medical", None, {p.key: row}, {}, {}
    )
    assert table.get_result(p) is row
    for field, value in [
        ("egfr", 30),
        ("systolic_bp", 180),
        ("non_hdl", 150),
        ("has_vascular_disease", True),
        ("has_vascular_disease", False),
        ("taking_bp_medication", False),
    ]:
        outside = replace(p, **{field: value})
        assert outside.key == p.key
        assert table.get_result(outside) is None


def test_other_deaths_can_displace_vascular_deaths_at_the_cap():
    person = Profile(
        95,
        "male",
        "severely_obese",
        "never",
        True,
        True,
        "sedentary",
        has_vascular_disease=True,
        systolic_bp=200,
        non_hdl=220,
        egfr=15,
    )
    for smoking, vascular, other in [
        ("never", 0.3602, 0.3415),
        ("current", 0.3137, 0.6763),
    ]:
        actual = rates(replace(person, smoking_status=smoking))
        assert actual.vascular[0] == pytest.approx(vascular, abs=0.0001)
        assert actual.other[0] == pytest.approx(other, abs=0.0001)
