"""Items valued by what they do to LDL cholesterol and blood pressure."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import fields, replace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from optiqal import cardiometabolic as cm
from optiqal import simulate
from optiqal.intervention import (
    Distribution,
    HeartAttackEffect,
    Intervention,
    MortalityEffect,
)
from optiqal.simulate import (
    population_average_profile,
    simulate_qaly_profile_vectorized,
)

DAYS = 365.25
EFFECTS = cm.RISK_FACTOR_EFFECTS
# A made-up man of 40 with average US death rates.
MAN = cm.RiskSetting(
    ldl=100.0,
    hypertension=0.0,
    age=40,
    sex="male",
    mortality_multiplier=1.0,
    hazard_multiplier=1.0,
    discount_rate=0.03,
    n_draws=4000,
)
FEW = replace(MAN, n_draws=200)


def member(item_id, years=20.0):
    return cm.Member(item_id, EFFECTS[item_id], years)


def draws_of(*item_ids, setting=MAN, years=20.0):
    return cm.risk_draws([member(i, years) for i in item_ids], setting)


def value(*item_ids, **settings_):
    return draws_of(*item_ids, **settings_).mean()


# ---------------------------------------------------------------------------
# By hand
# ---------------------------------------------------------------------------


def test_a_hand_calculated_example(monkeypatch):
    """Rosuvastatin 5 mg for a man of 40 with LDL 100 mg/dL, taken for two years.

    The model follows him for three years. Every number is the middle one.
    """
    # 38% of 100 mg/dL is 38 mg/dL, and 38.67 mg/dL is 1 mmol/L.
    steps = 0.38 * 100 / 38.67
    assert steps == pytest.approx(0.982674, abs=1e-6)
    # Vascular deaths: 0.85 times as many for each mmol/L.
    death_ratio = 0.85**steps
    assert death_ratio == pytest.approx(0.852397, abs=1e-6)
    # Heart attacks: 0.60, because fewer than 0.3% of such men a year die of a
    # vascular cause.
    attack_ratio = 0.60**steps
    assert attack_ratio == pytest.approx(0.605334, abs=1e-6)

    # The life table gives 0.00261 at 40 and 0.00369 at 45. Between them the logarithm
    # runs straight.
    death_rates = [0.00261 * (0.00369 / 0.00261) ** (year / 5) for year in range(3)]
    assert death_rates == pytest.approx([0.002610, 0.002797, 0.002998], abs=1e-6)
    # Heart disease and stroke: 12,330 of 83,470 deaths at 35-44, which stands at 40,
    # and 36,489 of 161,210 at 45-54, which stands at 50.
    at_40, at_50 = 12330 / 83470, 36489 / 161210
    shares = [at_40 + year / 10 * (at_50 - at_40) for year in range(3)]
    assert shares == pytest.approx([0.147718, 0.155580, 0.163443], abs=1e-6)
    # 1.33 non-fatal heart attacks for every 1.47 vascular deaths.
    vascular = [rate * share for rate, share in zip(death_rates, shares)]
    attack_rates = [1.33 / 1.47 * rate for rate in vascular]
    assert attack_rates == pytest.approx([0.000349, 0.000394, 0.000443], abs=1e-6)
    # Quality of life runs straight from 0.922 at 35 to 0.904 at 45.
    quality = [0.922 + (5 + year) / 10 * (0.904 - 0.922) for year in range(3)]
    assert quality == pytest.approx([0.9130, 0.9112, 0.9094])
    discount = [1.0, 1 / 1.03, 1 / 1.03**2]

    # Deaths. Two years on the statin change who is alive in the second and third year.
    alive_without = [1.0, 1 - death_rates[0]]
    alive_without.append(alive_without[1] * (1 - death_rates[1]))
    with_item = [
        rate * (1 + s * (death_ratio - 1)) for rate, s in zip(death_rates, shares)
    ]
    alive_with = [1.0, 1 - with_item[0]]
    alive_with.append(alive_with[1] * (1 - with_item[1]))
    deaths = sum(
        (alive_with[t] - alive_without[t]) * quality[t] * discount[t] for t in range(3)
    )
    assert deaths == pytest.approx(1.5390916e-04, rel=1e-6)

    # Heart attacks. Someone who had one loses 0.108 a year from then on.
    free_without = np.cumprod([1 - rate for rate in attack_rates])
    free_with = np.cumprod(
        [
            1 - rate * ratio
            for rate, ratio in zip(attack_rates, [attack_ratio] * 2 + [1])
        ]
    )
    attacks = sum(
        alive_with[t] * (free_with[t] - free_without[t]) * 0.108 * discount[t]
        for t in range(3)
    )
    assert attacks == pytest.approx(7.5164385e-05, rel=1e-6)

    # Harms, with an HbA1c of 5.3%. Below 5.7% the rate of new diabetes is 0.51 times 6
    # in 1,000 a year, and the statin makes it 1.10 times that. Each case loses half of
    # the 0.092 a year between people with and without diabetes.
    rate = 0.0060 * 0.51
    healthy_without = np.cumprod([1 - rate] * 3)
    healthy_with = np.cumprod([1 - 1.10 * rate, 1 - 1.10 * rate, 1 - rate])
    diabetes = sum(
        alive_with[t] * (healthy_without[t] - healthy_with[t]) * 0.046 * discount[t]
        for t in range(3)
    )
    assert diabetes == pytest.approx(6.7481218e-05, rel=1e-6)
    # Muscle symptoms: 1.8 in 100, once, for 0.005 QALYs.
    muscle = 0.018 * 0.005
    # In days: 0.084 before harms, and 0.026 after them.
    assert (deaths + attacks) * DAYS == pytest.approx(0.0837, abs=1e-4)
    net = deaths + attacks - diabetes - muscle
    assert net * DAYS == pytest.approx(0.0261, abs=1e-4)

    # The model, with no spread anywhere.
    monkeypatch.setattr(simulate, "MAX_MODELED_AGE", 43)
    monkeypatch.setattr(simulate, "QUALITY_WEIGHT_STD", 0.0)
    exact = cm.RiskSlopes(
        **{
            field.name: replace(getattr(cm.SLOPES, field.name), log_sd=0.0)
            for field in fields(cm.SLOPES)
        }
    )
    statin = replace(EFFECTS["statin_5mg"], ldl_share=cm.Fall(0.38, 0.0))
    setting = replace(MAN, slopes=exact, n_draws=1)
    stack = cm.risk_draws([cm.Member("statin_5mg", statin, 2.0)], setting)
    assert stack == pytest.approx([deaths + attacks], rel=1e-12)
    result = simulate_qaly_profile_vectorized(
        Intervention(
            id="made_up",
            name="Made up",
            category="medical",
            mortality=on_vascular_deaths(death_ratio),
            heart_attacks=HeartAttackEffect(
                point(attack_ratio), point(0.73**steps), point(0.108)
            ),
            harm_model=[
                replace(
                    harm,
                    incidence_multiplier=point(1.0),
                    relative_risk=point(1.10),
                    chronic_annual_qaly_loss=point(0.046),
                )
                if harm.relative_risk
                else replace(harm, event_qaly_loss=point(0.005))
                for harm in harms(hba1c=5.3).values()
            ],
        ),
        population_average_profile(40, "male"),
        n_simulations=3,
        discount_rate=0.03,
        active_years=2.0,
        random_state=1,
    )
    assert result.expected_heart_attack_qalys == pytest.approx(attacks, rel=1e-12)
    assert result.expected_harm_qalys == pytest.approx(-diabetes - muscle, rel=1e-12)
    assert result.mean == pytest.approx(net, rel=1e-12)


def point(at):
    return Distribution("point", {"value": at})


def on_vascular_deaths(ratio):
    return MortalityEffect(point(ratio), applies_to="vascular")


# ---------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------


def test_the_spreads_give_back_the_published_intervals():
    def interval(centre, sd, z):
        return centre - z * sd, centre + z * sd

    def ratios(slope, z):
        return [math.exp(x) for x in interval(math.log(slope.ratio), slope.log_sd, z)]

    slopes = cm.SLOPES
    assert ratios(slopes.ldl_death, 1.96) == pytest.approx([0.77, 0.95], abs=0.01)
    low, higher = slopes.ldl_attack_low_risk, slopes.ldl_attack_higher_risk
    assert ratios(low, 2.576) == pytest.approx([0.49, 0.74], abs=0.01)
    assert ratios(higher, 2.576) == pytest.approx([0.65, 0.83], abs=0.01)
    assert ratios(slopes.sbp_death, 1.96) == pytest.approx([0.92, 0.99], abs=0.01)
    assert ratios(slopes.sbp_attack, 1.96) == pytest.approx([0.89, 0.95], abs=0.01)
    cocoa, tea = EFFECTS["cocoa_flavanols_500"], EFFECTS["egcg_400"]
    garlic, pill = EFFECTS["garlic_1200"], EFFECTS["magnesium_200"]
    for fall, published in (
        (cocoa.ldl_mg_dl, (1.32, 10.47)),
        (cocoa.sbp_with_hypertension, (1.30, 6.71)),
        (cocoa.sbp_without_hypertension, (-0.84, 2.13)),
        (tea.ldl_mg_dl, (2.80, 6.31)),
        (garlic.sbp_without_hypertension, (-0.05, 4.61)),
        (pill.sbp_with_hypertension, (0.38, 5.53)),
        (pill.sbp_without_hypertension, (-0.37, 1.54)),
    ):
        assert interval(fall.centre, fall.sd, 1.96) == pytest.approx(
            published, abs=0.02
        )


def test_magnesium_counts_by_its_dose_up_to_that_of_the_trials():
    """400 mg gets the whole fall and no more, 150 mg its part of 365 mg."""
    whole, part = EFFECTS["magnesium_200"], EFFECTS["magnesium_citrate_150"]

    def falls(*effects, hypertension=1.0):
        return cm.sbp_fall_draws(hypertension, effects, 50)

    assert cm.central_falls(100.0, 1.0, [whole]) == (0.0, 2.96)
    assert cm.central_falls(100.0, 0.0, [whole]) == (0.0, 0.59)
    for hypertension in (0.0, 0.4, 1.0):
        # One estimate, so one set of draws.
        np.testing.assert_allclose(
            falls(part, hypertension=hypertension),
            falls(whole, hypertension=hypertension) * 150 / 365,
        )
    # Together they hold more than the trials gave, and get the whole fall once.
    np.testing.assert_array_equal(falls(whole, part), falls(whole))
    # Doses add up until then.
    np.testing.assert_allclose(falls(part, part), falls(whole) * 300 / 365)
    both = [
        cm.Member(i, EFFECTS[i], 20.0)
        for i in ("magnesium_200", "magnesium_citrate_150")
    ]
    pressure = replace(MAN, hypertension=1.0)
    np.testing.assert_array_equal(
        cm.risk_draws(both, pressure), cm.risk_draws(both[:1], pressure)
    )
    with pytest.raises(ValueError, match="needs the full dose beside it"):
        cm.RiskFactorEffect("made_up", dose_mg=100.0)


@pytest.mark.parametrize("item_id", sorted(EFFECTS))
def test_an_effect_survives_a_json_file(item_id):
    effect = EFFECTS[item_id]
    again = cm.RiskFactorEffect.from_payload(json.loads(json.dumps(effect.payload())))
    assert again == effect and hash(again) == hash(effect)


def test_an_effect_is_a_share_of_ldl_or_an_amount():
    with pytest.raises(ValueError, match="by a share or by an amount"):
        cm.RiskFactorEffect(
            "made_up", ldl_share=cm.Fall(0.1, 0), ldl_mg_dl=cm.Fall(5, 1)
        )


def test_items_on_one_slope_share_its_draw():
    """With a known fall for both, the ratios are powers of each other."""
    small = cm.RiskFactorEffect("small", ldl_mg_dl=cm.Fall(10.0, 0.0))
    large = cm.RiskFactorEffect("large", ldl_mg_dl=cm.Fall(30.0, 0.0))
    one, three = (cm.ratio_draws(100.0, 0.0, [e], 300) for e in (small, large))
    np.testing.assert_allclose(one.death**3, three.death)
    np.testing.assert_allclose(one.attack_low_risk**3, three.attack_low_risk)
    assert np.std(one.death) > 0


def test_falls_have_their_own_draws_on_their_own_scale():
    garlic = EFFECTS["garlic_1200"]
    fall = cm.sbp_fall_draws(0.0, [garlic], 20_000)
    assert fall.mean() == pytest.approx(2.28, abs=0.03)
    assert fall.std() == pytest.approx(1.19, rel=0.02)
    cocoa = cm.sbp_fall_draws(1.0, [EFFECTS["cocoa_flavanols_500"]], 20_000)
    garlic_with = cm.sbp_fall_draws(1.0, [garlic], 20_000)
    assert abs(np.corrcoef(cocoa, garlic_with)[0, 1]) < 0.03


def test_an_unknown_status_is_drawn_once_for_all_items():
    """Each simulation has hypertension or not. An average of both would hide the doubt."""
    items = [EFFECTS["garlic_1200"], EFFECTS["cocoa_flavanols_500"]]
    n, chance = 20_000, 0.559

    def falls(hypertension, effects=items):
        return cm.sbp_fall_draws(hypertension, effects, n)

    yes, no, unknown = falls(1.0), falls(0.0), falls(chance)
    has_it = unknown == yes
    np.testing.assert_array_equal(unknown, np.where(has_it, yes, no))
    assert has_it.mean() == pytest.approx(chance, abs=1e-4)
    for item in items:
        # The same simulations for every item.
        np.testing.assert_array_equal(
            falls(chance, [item]),
            np.where(has_it, falls(1.0, [item]), falls(0.0, [item])),
        )
    garlic = falls(chance, items[:1])
    assert garlic.mean() == pytest.approx(chance * 8.7 + (1 - chance) * 2.28, abs=0.05)
    # Far from the 1.3 mm Hg of the average of both.
    assert garlic.std() > 3.5
    # More chance only adds to those who have it.
    more = falls(0.7) == yes
    assert (more | ~has_it).all()


# ---------------------------------------------------------------------------
# LDL without the items in use
# ---------------------------------------------------------------------------


def test_a_statin_user_starts_from_the_ldl_without_it():
    statin, cocoa = EFFECTS["statin_5mg"], EFFECTS["cocoa_flavanols_500"]
    assert cm.ldl_without_items(70.0, [statin]) == pytest.approx(70 / 0.62)
    assert cm.ldl_without_items(70.0, []) == 70.0
    assert cm.ldl_without_items(94.1, [cocoa]) == pytest.approx(100.0)
    assert cm.ldl_without_items(70.0, [EFFECTS["magnesium_200"]]) == 70.0
    assert cm.ldl_without_items(0.0, [statin]) == 0.0


def test_a_level_below_zero_is_refused_everywhere():
    """It would turn a fall into a rise. The error doesn't repeat it."""
    statin = EFFECTS["statin_5mg"]
    readers = [
        lambda ldl: cm.ldl_with_items(ldl, [statin]),
        lambda ldl: cm.ldl_without_items(ldl, [statin]),
        lambda ldl: cm.ldl_fall_draws(ldl, [statin], 10),
        lambda ldl: cm.central_falls(ldl, 0.0, [statin]),
        lambda ldl: cm.ratio_draws(ldl, 0.0, [statin], 10),
        lambda ldl: replace(MAN, ldl=ldl),
        lambda ldl: cm.RiskFactorPerson(ldl, 0.0),
        lambda ldl: cm.RiskFactorPerson(100.0, 0.0, ldl_measured=ldl),
    ]
    for reader in readers:
        for level in (-17.25, math.nan, math.inf):
            with pytest.raises(ValueError, match="from zero up") as error:
                reader(level)
            assert "17.25" not in str(error.value)
        reader(0.0)


def test_garlic_counts_from_its_level_up():
    garlic, statin = EFFECTS["garlic_1200"], EFFECTS["statin_5mg"]
    assert cm.ldl_with_items(129.9, [garlic]) == 129.9
    assert cm.ldl_with_items(130.0, [garlic]) == pytest.approx(121.0)
    # The level is the one without any item, so a statin doesn't switch garlic off. The
    # 9 mg/dL are a share of the 150, and that share comes off what the statin leaves.
    assert cm.ldl_with_items(150.0, [garlic, statin]) == pytest.approx(
        150 * 0.62 * (1 - 9 / 150)
    )
    assert cm.ldl_with_items(129.0, [garlic, statin]) == pytest.approx(129 * 0.62)
    # 125 measured can be 125 with no effect or 134 less 9. The lower one counts.
    assert cm.ldl_without_items(125.0, [garlic]) == 125.0
    assert cm.ldl_without_items(135.0, [garlic]) == pytest.approx(144.0)
    # 90 with both in use has to be more than 130 without them.
    assert cm.ldl_without_items(90.0, [garlic, statin]) == pytest.approx(90 / 0.62 + 9)


@settings(max_examples=300, deadline=None)
@given(
    st.floats(0, 400),
    st.floats(0, 1),
    st.permutations(sorted(EFFECTS)).flatmap(
        lambda order: st.integers(1, len(order)).map(lambda n: order[:n])
    ),
)
@example(130.0, 0.0, ["garlic_1200", "cocoa_flavanols_500"])
def test_one_more_item_never_raises_ldl_or_pressure(ldl, hypertension, items):
    """At the centre of every effect, whatever else is in the stack."""
    *others, added = (EFFECTS[item_id] for item_id in items)
    before = cm.central_falls(ldl, hypertension, others)
    after = cm.central_falls(ldl, hypertension, [*others, added])
    assert after[0] >= before[0] - 1e-12 and after[1] >= before[1] - 1e-12


def test_no_pair_of_items_raises_ldl_or_pressure():
    for first, added in itertools.permutations(EFFECTS.values(), 2):
        for ldl, hypertension in itertools.product(range(0, 401, 5), (0.0, 0.5, 1.0)):
            before = cm.central_falls(float(ldl), hypertension, [first])
            after = cm.central_falls(float(ldl), hypertension, [first, added])
            assert after[0] >= before[0] - 1e-12 and after[1] >= before[1] - 1e-12


in_use = st.sets(st.sampled_from(sorted(EFFECTS))).map(sorted)


@settings(max_examples=200, deadline=None)
@given(st.floats(20, 400), in_use)
def test_the_items_in_use_bring_the_level_back_to_the_measured_one(measured, items):
    effects = [EFFECTS[item_id] for item_id in items]
    ldl = cm.ldl_without_items(measured, effects)
    assert ldl >= measured
    assert cm.ldl_with_items(ldl, effects) == pytest.approx(measured, rel=1e-9)


@settings(max_examples=100, deadline=None)
@given(st.just(0.0) | st.floats(1, 400), in_use, st.floats(0, 1))
def test_ldl_never_falls_below_zero(ldl, items, hypertension):
    effects = [EFFECTS[item_id] for item_id in items]
    assert (cm.ldl_fall_draws(ldl, effects, 200) <= ldl).all()
    fall, _ = cm.central_falls(ldl, hypertension, effects)
    assert 0 <= fall <= ldl


# ---------------------------------------------------------------------------
# What a fall is worth
# ---------------------------------------------------------------------------


def test_the_statin_averts_more_deaths_the_higher_ldl_is():
    deaths_only = replace(MAN, heart_attack_annual_loss=0.0)
    levels = [0, 30, 70, 100, 130, 160, 190]
    values = [value("statin_5mg", setting=replace(deaths_only, ldl=x)) for x in levels]
    assert values[0] == 0.0
    assert all(a < b for a, b in itertools.pairwise(values))


def test_garlic_is_worth_more_from_its_ldl_level_up():
    values = [value("garlic_1200", setting=replace(MAN, ldl=x)) for x in (70, 100, 129)]
    # Below it, what counts is the fall in pressure alone.
    assert max(values) - min(values) < 0.05 * values[0] and values[0] > 0
    assert value("garlic_1200", setting=replace(MAN, ldl=130.0)) > 1.5 * values[-1]


@pytest.mark.parametrize("item_id", ["garlic_1200", "cocoa_flavanols_500"])
def test_hypertension_makes_garlic_and_cocoa_worth_more(item_id):
    values = [
        value(item_id, setting=replace(MAN, hypertension=p)) for p in (0.0, 0.3, 1.0)
    ]
    assert values[0] < values[1] < values[2]


@pytest.mark.parametrize("ldl", range(70, 191, 20))
def test_the_statin_beats_garlic_and_cocoa_with_normal_pressure(ldl):
    setting = replace(MAN, ldl=float(ldl))
    statin = value("statin_5mg", setting=setting)
    assert statin > value("cocoa_flavanols_500", setting=setting)
    assert statin > value("garlic_1200", setting=setting)


def test_one_item_gives_the_same_draws_in_a_stack_as_alone():
    """Those of the engine, simulation by simulation."""
    person = population_average_profile(40, "male")
    for item_id, years in (("statin_5mg", 20.0), ("cocoa_flavanols_500", 7.5)):
        plan = cm.RiskFactorPlan(EFFECTS[item_id], cm.RiskFactorPerson(100.0, 0.3))
        _, draws = simulate_qaly_profile_vectorized(
            Intervention(
                id=item_id,
                name=item_id,
                category="medical",
                mortality=plan.mortality(FEW.n_draws),
                heart_attacks=plan.heart_attacks(FEW.n_draws),
            ),
            person,
            n_simulations=FEW.n_draws,
            discount_rate=0.03,
            baseline_hazard_multiplier=1.1,
            active_years=years,
            random_state=cm.RISK_FACTOR_SEED,
            return_qaly_gains=True,
        )
        setting = replace(
            FEW,
            hypertension=0.3,
            hazard_multiplier=1.1,
            mortality_multiplier=simulate.get_baseline_mortality_multiplier(person),
        )
        in_a_stack = draws_of(item_id, setting=setting, years=years)
        np.testing.assert_allclose(in_a_stack, draws.net(), atol=1e-14)
        assert not cm.shared_risk_draws([member(item_id, years)], setting).any()


stacks = st.lists(
    st.tuples(
        st.sampled_from(sorted(EFFECTS)),
        st.sampled_from([0.0, 0.5, 5.0, 10.0, 15.0, 20.0, None]),
    ),
    min_size=2,
    max_size=len(EFFECTS),
    unique_by=lambda chosen: chosen[0],
)


@settings(max_examples=25, deadline=None)
@given(stacks.flatmap(st.permutations), st.sampled_from([70.0, 150.0, 220.0]))
def test_the_order_of_a_stack_makes_no_difference(chosen, ldl):
    setting = replace(FEW, ldl=ldl, hypertension=0.4)
    members = [member(item_id, years) for item_id, years in chosen]
    ordered = [member(item_id, years) for item_id, years in sorted(chosen, key=str)]
    np.testing.assert_array_equal(
        cm.risk_draws(members, setting), cm.risk_draws(ordered, setting)
    )
    np.testing.assert_array_equal(
        cm.shared_risk_draws(members, setting), cm.shared_risk_draws(ordered, setting)
    )
    # Each part of the time belongs to the items that are taken then.
    lasts = cm._active_sets(members, 60)
    for _, effect, years in members:
        curve = sum(part for active, part in lasts.items() if effect in active)
        expected = simulate.active_years_curve(60, years)
        np.testing.assert_allclose(curve + np.zeros(60), expected, atol=1e-15)


def test_falls_through_one_risk_factor_compose_by_themselves():
    """LDL shares multiply, so a fall after a statin is a smaller one."""
    statin, tea = EFFECTS["statin_5mg"], EFFECTS["egcg_400"]
    after = cm.ldl_with_items(100.0, [statin, tea])
    assert after == pytest.approx(100 * 0.62 * (1 - 0.0455))
    # Pressure falls add up.
    pills = [
        EFFECTS[i] for i in ("garlic_1200", "cocoa_flavanols_500", "magnesium_200")
    ]
    assert cm.central_falls(100.0, 1.0, pills)[1] == pytest.approx(8.7 + 4.0 + 2.96)
    # Two lowerings of one risk are worth less than their sum, and more than one.
    pressure = replace(MAN, hypertension=1.0)
    both = value("garlic_1200", "cocoa_flavanols_500", setting=pressure)
    apart = [value(i, setting=pressure) for i in ("garlic_1200", "cocoa_flavanols_500")]
    assert max(apart) < both < sum(apart)
    shared = cm.shared_risk_draws(
        [member("garlic_1200"), member("cocoa_flavanols_500")], pressure
    )
    assert shared.mean() == pytest.approx(both - sum(apart))


def test_the_spread_of_a_stack_shows_the_slope_that_its_items_share():
    """Two items with a known fall each: all that is uncertain is the slope."""
    known = {
        name: cm.RiskFactorEffect(name, ldl_mg_dl=cm.Fall(fall, 0.0))
        for name, fall in (("one", 15.0), ("other", 15.0), ("both", 27.75))
    }
    setting = replace(MAN, heart_attack_annual_loss=0.0)
    one, other, both = (
        cm.risk_draws([cm.Member(name, effect, 20.0)], setting)
        for name, effect in known.items()
    )
    members = [cm.Member(name, known[name], 20.0) for name in ("one", "other")]
    # From 100, each takes 15% of what the other leaves: 100 - 0.85 x 0.85 x 100.
    together = one + other + cm.shared_risk_draws(members, setting)
    np.testing.assert_allclose(together, both, atol=1e-14)
    # A steep slope helps both, so the stack is more uncertain than two items with a
    # slope each would be.
    assert together.std() > 1.2 * math.hypot(one.std(), other.std())


def test_an_item_that_is_named_twice_counts_once():
    statin, garlic = member("statin_5mg"), member("garlic_1200")
    for count in (cm.risk_draws, cm.shared_risk_draws):
        np.testing.assert_array_equal(
            count([statin, garlic, statin], FEW), count([garlic, statin], FEW)
        )
    with pytest.raises(ValueError, match="statin_5mg is in the stack in two versions"):
        cm.risk_draws([statin, member("statin_5mg", 5.0)], FEW)


def test_no_kept_answer_serves_another_setting(monkeypatch):
    """Each thing that a stack's value depends on changes the answer."""
    base = replace(FEW, hypertension=0.5)
    pair = [member("statin_5mg"), member("cocoa_flavanols_500")]
    steeper = replace(cm.SLOPES, ldl_death=cm.RiskSlope("ldl_death", 0.80, 0.05))
    settings_ = {
        "ldl": 140.0,
        "hypertension": 0.2,
        "age": 45,
        "sex": "female",
        "mortality_multiplier": 1.2,
        "hazard_multiplier": 1.3,
        "discount_rate": 0.0,
        "n_draws": 300,
        "slopes": steeper,
        "heart_attack_annual_loss": 0.05,
    }
    assert settings_.keys() == {field.name for field in fields(base)}
    first = cm.risk_draws(pair, base)
    answers = [first]
    answers += [
        cm.risk_draws(pair, replace(base, **{name: new}))
        for name, new in settings_.items()
    ]
    answers.append(cm.risk_draws([pair[0], pair[1]._replace(years=10.0)], base))
    stronger = replace(pair[0].effect, ldl_share=cm.Fall(0.45, 0.03))
    answers.append(cm.risk_draws([pair[0]._replace(effect=stronger), pair[1]], base))
    # What the model's tables say, and its constants.
    for name, new in {
        "get_vascular_share": lambda age: 0.1,
        "get_quality_weight": lambda age: 0.5,
        "get_mortality_rate": lambda age, sex: 0.01,
        "nonfatal_heart_attack_rate": lambda rate: rate,
        "LOW_VASCULAR_DEATH_RATE": 0.0,
        "QUALITY_WEIGHT_STD": 0.0,
        "MAX_MODELED_AGE": 80,
    }.items():
        with monkeypatch.context() as patch:
            patch.setattr(simulate, name, new)
            answers.append(cm.risk_draws(pair, base))
    monkeypatch.setattr(cm, "RISK_FACTOR_SEED", cm.RISK_FACTOR_SEED + 1)
    answers.append(cm.risk_draws(pair, base))
    monkeypatch.undo()
    assert len({draws.tobytes() for draws in answers}) == len(answers)
    np.testing.assert_array_equal(cm.risk_draws(pair, base), first)
    # A kept answer can't be changed from outside.
    with pytest.raises(ValueError, match="read-only"):
        first[0] = 0.0


def test_an_empty_stack_and_an_old_person_give_nothing():
    assert not cm.risk_draws([], MAN).any()
    assert value("statin_5mg", setting=replace(MAN, age=100)) == 0.0


# ---------------------------------------------------------------------------
# The statin's harms
# ---------------------------------------------------------------------------


def harms(**person):
    return {
        harm.id: harm
        for harm in cm.statin_harms(cm.RiskFactorPerson(100.0, 0.0, 100.0, **person))
    }


def test_new_diabetes_depends_on_hba1c():
    # 62% of cases in a quarter of the people.
    assert cm.diabetes_incidence_multiplier(5.7) == pytest.approx(0.62 / 0.25)
    assert cm.diabetes_incidence_multiplier(5.69) == pytest.approx(
        0.38 / 0.75, abs=0.004
    )
    assert cm.diabetes_incidence_multiplier(None) == 1.0

    def rate(**person):
        bands = harms(**person)["new_diabetes"].baseline_incidence
        assert bands.male == bands.female
        ((_, at_all_ages),) = bands.male
        return at_all_ages

    assert rate(hba1c=5.3) == pytest.approx(0.0060 * 0.51)
    assert rate(hba1c=6.0) == pytest.approx(0.0060 * 2.48)
    assert rate() == 0.0060


@pytest.mark.parametrize("person", [{"has_diabetes": True}, {"hba1c": 6.5}])
def test_diabetes_can_not_start_twice(person):
    assert harms(**person).keys() == {"muscle_symptoms"}


def test_the_harms_have_the_sizes_of_their_sources():
    both = harms(hba1c=5.3)
    diabetes, muscle = both["new_diabetes"], both["muscle_symptoms"]
    assert muscle.event_probability.mean == pytest.approx(0.031 - 0.013)
    assert muscle.event_qaly_loss.params == {"min": 0.0, "max": 0.01}
    assert muscle.only_when_starting
    risk = diabetes.relative_risk.sample(100_000, 1)
    assert np.percentile(risk, [2.5, 50, 97.5]) == pytest.approx(
        [1.04, 1.10, 1.16], abs=0.01
    )
    rate = 6.0 * diabetes.incidence_multiplier.sample(100_000, 1)
    assert np.percentile(rate, [2.5, 50, 97.5]) == pytest.approx(
        [4.9, 6.0, 7.3], abs=0.1
    )
    assert diabetes.chronic_annual_qaly_loss.params == {
        "min": 0.0,
        "max": cm.CONDITION_DECREMENTS["diabetes"],
    }
