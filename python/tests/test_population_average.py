"""The life table is the average of everybody, so a person's rate must average it back."""

from dataclasses import replace

import numpy as np
import pytest

from optiqal import lifecycle, population, profile, simulate, stack_interactions
from optiqal.population import LIFESTYLE_GROUPS, lifestyle_shares
from optiqal.profile import Profile, get_baseline_mortality_multiplier

SEXES = ("male", "female")


def person(age, sex, weight="normal", smoking="never", activity="moderate"):
    return Profile(
        age=age,
        sex=sex,
        bmi_category=weight,
        smoking_status=smoking,
        has_diabetes=False,
        activity_level=activity,
    )


def rates(someone, **kwargs):
    return lifecycle.annual_death_rates(
        someone.age,
        someone.sex,
        get_baseline_mortality_multiplier(someone),
        **kwargs,
    )


def life_table(age, sex, last_age=99):
    return np.array(
        [lifecycle.CDC_LIFE_TABLE[sex][min(a, 100)] for a in range(age, last_age + 1)]
    )


def average_over_the_living(parts, shares):
    """The groups' rates, weighted in each year by how many of each are still alive."""
    total = np.array([part.total for part in parts])
    survivors = np.cumprod(1.0 - total, axis=1)
    alive = shares[:, None] * np.hstack([np.ones((len(parts), 1)), survivors[:, :-1]])
    return {
        cause: (alive * np.array([getattr(part, cause) for part in parts])).sum(axis=0)
        / alive.sum(axis=0)
        for cause in ("total", "vascular", "other")
    }


@pytest.mark.parametrize("sex", SEXES)
def test_the_rates_of_all_groups_average_the_life_table(sex):
    """From every starting age and in every later year, for each cause of death."""
    for age in range(25, 96):
        everybody = [rates(person(age, sex, *group)) for group in LIFESTYLE_GROUPS]
        average = average_over_the_living(everybody, lifestyle_shares(age, sex))
        table = life_table(age, sex)
        vascular = table * everybody[0].vascular_share
        np.testing.assert_allclose(average["total"], table, rtol=1e-9)
        np.testing.assert_allclose(average["vascular"], vascular, rtol=1e-9)
        np.testing.assert_allclose(average["other"], table - vascular, rtol=1e-9)


@pytest.mark.parametrize("sex", SEXES)
def test_the_average_holds_where_rates_reach_their_limit(sex):
    """The heaviest smokers reach it in their nineties, and the others make up for it."""
    everybody = [
        rates(person(90, sex, *group), last_age=110) for group in LIFESTYLE_GROUPS
    ]
    assert max(part.total.max() for part in everybody) == (
        lifecycle.MAX_ANNUAL_MORTALITY
    )
    average = average_over_the_living(everybody, lifestyle_shares(90, sex))
    np.testing.assert_allclose(average["total"], life_table(90, sex, 110), rtol=1e-9)


def test_the_average_by_hand(monkeypatch):
    """Three made-up groups of men, told apart by their names and not by their order.

    Half never smoked (1), three in ten stopped (1.34) and two in ten smoke (2.80). The
    average is 0.5 + 0.402 + 0.56 = 1.462. With a chance of dying of 10% in the table,
    0.0684, 0.0917 and 0.1915 of them die, which leaves 0.4658, 0.2725 and 0.1617. Their
    average is (0.4658 + 0.3652 + 0.4527) / 0.9 = 1.4263.
    """
    share = {"never": 0.5, "former": 0.3, "current": 0.2}
    made_up = np.array(
        [
            share[smoking] if (weight, activity) == ("normal", "moderate") else 0.0
            for weight, smoking, activity in LIFESTYLE_GROUPS
        ]
    )
    monkeypatch.setattr(population, "lifestyle_shares", lambda age, sex: made_up)
    average = population.average_ratio(
        profile.lifestyle_ratios(), 40, "male", np.array([0.1, 0.1]), 0.99
    )
    assert average == pytest.approx([1.462, 1.4263], abs=5e-5)


@pytest.mark.parametrize(
    "sex, chance, never, current",
    [
        ("male", 0.00126622, 0.010736, 0.007255),
        ("female", 0.00068542, 0.034662, 0.009097),
    ],
)
def test_a_healthy_persons_chance_at_40_by_hand(sex, chance, never, current):
    """Worked out outside the code, from the shares by name and the table's chance.

    It fails if shares and names are mixed up. So do the shares of two groups that are
    alike but for smoking.
    """
    assert rates(person(40, sex)).total[0] == pytest.approx(chance, abs=5e-9)
    shares = dict(zip(LIFESTYLE_GROUPS, lifestyle_shares(40, sex)))
    assert shares["normal", "never", "moderate"] == never
    assert shares["normal", "current", "moderate"] == current


@pytest.mark.parametrize(
    "sex, chance, heart, stroke, every",
    [("male", 0.002855, 7958, 1218, 64093), ("female", 0.001512, 3649, 868, 33337)],
)
def test_the_vascular_chance_at_40_is_that_of_the_published_tables(
    sex, chance, heart, stroke, every
):
    """Typed from NVSR 75-5, tables 2 and 3, and from NVSR 75-7, table 1 (35 to 44)."""
    today = lifecycle.annual_death_rates(40, sex, last_age=40)
    assert today.total[0] == chance
    assert today.vascular[0] == pytest.approx(chance * (heart + stroke) / every)


def test_the_average_follows_a_changed_ratio(monkeypatch):
    """The shares are the data. No average is written down anywhere."""
    before = rates(person(50, "male"))
    monkeypatch.setitem(profile.SMOKING_MORTALITY_RR, "current", 4.0)
    after = rates(person(50, "male"))
    assert after.average_ratio[0] > before.average_ratio[0] + 0.2
    assert after.total[0] < before.total[0]
    test_the_rates_of_all_groups_average_the_life_table("male")


def test_a_stacks_exposure_follows_a_changed_ratio_too(monkeypatch):
    """A kept curve belongs to its yearly chances. Those of a healthy man fall here."""
    before = stack_interactions._baseline_survival(person(40, "male"))
    monkeypatch.setitem(profile.SMOKING_MORTALITY_RR, "current", 4.0)
    after = stack_interactions._baseline_survival(person(40, "male"))
    assert 1 - before[1] == pytest.approx(0.00126622, abs=5e-9)
    assert 1 - after[1] == pytest.approx(0.00106528, abs=5e-9)


@pytest.mark.parametrize("sex", SEXES)
def test_a_person_of_whom_nothing_is_known_gets_the_life_table(sex):
    for age in (25, 60, 95):
        average = simulate.population_average_profile(age, sex)
        assert get_baseline_mortality_multiplier(average) is None
        assert np.array_equal(rates(average).total, life_table(age, sex))


@pytest.mark.parametrize("field", ["bmi_category", "smoking_status", "activity_level"])
def test_a_half_known_person_is_refused(field):
    with pytest.raises(ValueError, match="all three or none"):
        replace(person(40, "male"), **{field: None})


@pytest.mark.parametrize("sex", SEXES)
def test_a_smoker_is_above_everybody_like_him(sex):
    """In each year both are alive, and so are the heavy and the inactive."""
    healthy = person(45, sex)
    for change in (
        {"smoking_status": "current"},
        {"bmi_category": "severely_obese"},
        {"activity_level": "sedentary"},
    ):
        assert (rates(replace(healthy, **change)).total > rates(healthy).total).all()
    order = [
        rates(replace(healthy, smoking_status=status)).total[0]
        for status in ("never", "not_current", "former", "current")
    ]
    assert order == sorted(order) and len(set(order)) == 4
    # A healthy person is below the average, and a smoker above it.
    assert order[0] < life_table(45, sex)[0] < order[-1]


@pytest.mark.parametrize(
    "someone,deaths,vascular,years_left",
    [
        (person(40, "male"), 15.8, 3.0, 45.2),
        (person(55, "male", "overweight", "current"), 138.7, 38.4, 22.2),
        (person(60, "female", "overweight"), 47.6, 10.3, 29.0),
        (simulate.population_average_profile(40, "male"), 35.0, None, None),
        (simulate.population_average_profile(55, "male"), 100.7, None, None),
        (simulate.population_average_profile(60, "female"), 94.1, None, None),
    ],
)
def test_made_up_people(someone, deaths, vascular, years_left):
    """Worked out apart from this code: deaths in ten years among 1,000 like them."""
    own = rates(someone)
    alive = np.cumprod(np.concatenate([[1.0], 1.0 - own.total]))
    assert 1000 * (1 - alive[10]) == pytest.approx(deaths, abs=0.06)
    if vascular is not None:
        died = 1000 * np.sum(alive[:10] * own.vascular[:10])
        assert died == pytest.approx(vascular, abs=0.06)
        assert alive[:-1].sum() - 0.5 == pytest.approx(years_left, abs=0.06)


@pytest.mark.parametrize("sex", SEXES)
def test_a_person_who_does_not_smoke_may_have_stopped(sex):
    """His ratio lies between those of both, by how many there are of his age."""
    stopped = [population.share_that_stopped(age, sex) for age in (30, 50, 70)]
    assert stopped == sorted(stopped)
    assert 0.1 < stopped[0] and stopped[-1] < 0.6
    ratio = get_baseline_mortality_multiplier(person(50, sex, smoking="not_current"))
    assert ratio == pytest.approx(1 + 0.34 * stopped[1])


@pytest.mark.parametrize("sex", SEXES)
def test_the_people_of_the_web_form_average_the_life_table_too(sex):
    """Closely: the form's no to smoking has one share of former smokers for all."""
    for age in (25, 40, 60, 80):
        shares = lifestyle_shares(age, sex).reshape(4, 3, 4)
        total = 0.0
        for w, weight in enumerate(population.WEIGHTS):
            for a, activity in enumerate(population.ACTIVITIES):
                never, former, current = shares[w, :, a]
                for status, share in (
                    ("not_current", never + former),
                    ("current", current),
                ):
                    own = rates(person(age, sex, weight, status, activity))
                    total += share * own.total[0]
        assert total == pytest.approx(life_table(age, sex)[0], rel=0.01)


def test_the_shares_are_people():
    """Every group is there, and the shares of a sex and age add up."""
    assert len(LIFESTYLE_GROUPS) == 48
    for sex in SEXES:
        for age in (0, 20, 43, 85, 100):
            shares = lifestyle_shares(age, sex)
            assert (shares >= 0).all()
            assert shares.sum() == pytest.approx(1.0, abs=1e-4)
