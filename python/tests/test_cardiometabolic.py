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
from optiqal import lifecycle, simulate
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


def man(p):
    return simulate.Profile(
        40, "male", "normal", "never", False, hypertension_probability=p
    )


MAN = cm.RiskSetting(
    ldl=100.0,
    profile=man(0),
    hazard_multiplier=1.0,
    discount_rate=0.03,
    n_draws=4000,
)
FEW = replace(MAN, n_draws=200)
# What rosuvastatin 5 mg leaves of LDL: it takes off 39.12%.
LEFT = 0.6088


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
    # 39.12% of 100 mg/dL is 39.12 mg/dL, and 38.67 mg/dL is 1 mmol/L.
    steps = 0.3912 * 100 / 38.67
    assert steps == pytest.approx(1.011637, abs=1e-6)
    # Vascular deaths: 0.85 times as many for each mmol/L.
    death_ratio = 0.85**steps
    assert death_ratio == pytest.approx(0.848394, abs=1e-6)
    # Heart attacks: 0.60, because fewer than 0.3% of such men a year die of a
    # vascular cause.
    attack_ratio = 0.60**steps
    assert attack_ratio == pytest.approx(0.596444, abs=1e-6)

    # Out of a million men of 40, 2,855 die within a year. Then 3,010 and 3,152.
    death_rates = [0.002855, 0.003010, 0.003152]
    # Heart disease and stroke: 9,176 of 64,093 men's deaths at 35-44, which stands at
    # 40, and 23,931 of 98,643 at 45-54, which stands at 50.
    at_40, at_50 = 9176 / 64093, 23931 / 98643
    shares = [at_40 + year / 10 * (at_50 - at_40) for year in range(3)]
    assert shares == pytest.approx([0.143167, 0.153110, 0.163054], abs=1e-6)
    # 1.33 non-fatal heart attacks for every 1.47 vascular deaths.
    vascular = [rate * share for rate, share in zip(death_rates, shares)]
    attack_rates = [1.33 / 1.47 * rate for rate in vascular]
    assert attack_rates == pytest.approx([0.000370, 0.000417, 0.000465], abs=1e-6)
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
    assert deaths == pytest.approx(1.6750363e-04, rel=1e-6)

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
    assert attacks == pytest.approx(8.1419883e-05, rel=1e-6)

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
    assert diabetes == pytest.approx(6.7462922e-05, rel=1e-6)
    # Muscle symptoms: 1.8 in 100, once, for 0.005 QALYs.
    muscle = 0.018 * 0.005
    # In days: 0.091 before harms, and 0.033 after them.
    assert (deaths + attacks) * DAYS == pytest.approx(0.0909, abs=1e-4)
    net = deaths + attacks - diabetes - muscle
    assert net * DAYS == pytest.approx(0.0334, abs=1e-4)

    # The model, with no spread anywhere.
    monkeypatch.setattr(lifecycle, "LAST_SIMULATION_AGE", 42)
    monkeypatch.setattr(simulate, "QUALITY_WEIGHT_STD", 0.0)
    exact = cm.RiskSlopes(
        **{
            field.name: replace(getattr(cm.SLOPES, field.name), log_sd=0.0)
            for field in fields(cm.SLOPES)
        }
    )
    statin = replace(EFFECTS["statin_5mg"], ldl_share=cm.Fall(0.3912, 0.0))
    setting = replace(
        MAN, profile=population_average_profile(40, "male"), slopes=exact, n_draws=1
    )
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
        # Ried 2016: 8.7 ± 2.2 and 1.5 ± 1.9, half of each interval.
        (garlic.sbp_with_hypertension, (6.5, 10.9)),
        (garlic.sbp_without_hypertension, (-0.4, 3.4)),
        (garlic.ldl_mg_dl, (-8.79, 7.83)),
        (garlic.ldl_mg_dl_above, (1.88, 14.29)),
        (pill.sbp_with_hypertension, (0.38, 5.53)),
        (pill.sbp_without_hypertension, (-0.37, 1.54)),
    ):
        assert interval(fall.centre, fall.sd, 1.96) == pytest.approx(
            published, abs=0.02
        )


# Ried 2013, figure 4: the change in LDL (mg/dL) and its 95% interval in each trial. The
# two lists are the groups of table 4A, by the average LDL that a trial started from. The
# table counts 17 trials above 130 and the figure has 18. Of all sets of 8 trials only the
# second list gives what the table prints for the lower group.
GARLIC_TRIALS_ABOVE_130 = {
    "Bordia 1981": (-13.40, -25.69, -1.11),
    "Jain 1993": (-14.00, -35.54, 7.54),
    "De Santos 1993": (-5.40, -22.24, 11.44),
    "Simons 1995": (1.60, -8.16, 11.36),
    "Neil 1996": (-0.40, -10.30, 9.50),
    "Adler 1997": (-21.68, -51.39, 8.03),
    "Yeh 1997": (-19.00, -37.07, -0.93),
    "Berthold 1998": (0.04, -9.23, 9.31),
    "Isaacsohn 1998": (4.00, -8.88, 16.88),
    "Rahmani 1999": (-14.90, -32.03, 2.23),
    "Superko 2000": (1.50, -10.57, 13.57),
    "Kannar 2001": (-24.00, -47.46, -0.54),
    "Peleg 2003": (2.90, -15.62, 21.42),
    "Satitvipawee 2003": (-0.80, -10.84, 9.24),
    "Tanamai 2004": (0.80, -10.90, 12.50),
    "Ashraf 2005": (-27.50, -38.51, -16.49),
    "Sobenin 2008": (-29.80, -49.22, -10.38),
    "Sobenin 2010": (-21.90, -26.02, -17.78),
}
GARLIC_TRIALS_UP_TO_130 = {
    "Phelps 1993": (-1.00, -27.22, 25.22),
    "Zhang 2000": (2.70, -16.29, 21.69),
    "Zhang 2001": (-5.90, -24.42, 12.62),
    "Budoff 2004": (-25.10, -120.98, 70.78),
    "Williams 2005": (4.60, -15.29, 24.49),
    "Macan 2006": (4.20, -15.60, 24.00),
    "Gardner 2007": (7.00, -1.92, 15.92),
    "Han 2011": (-0.70, -22.22, 20.82),
}


def pooled(trials):
    """The random-effects average of DerSimonian and Laird, and its standard error."""
    change, low, high = np.array(list(trials.values())).T
    variance = ((high - low) / (2 * 1.96)) ** 2
    weight = 1 / variance
    average = np.sum(weight * change) / weight.sum()
    excess = np.sum(weight * (change - average) ** 2) - (len(change) - 1)
    between = max(0.0, excess / (weight.sum() - np.sum(weight**2) / weight.sum()))
    weight = 1 / (variance + between)
    return np.sum(weight * change) / weight.sum(), weight.sum() ** -0.5


def test_garlics_fall_in_ldl_is_the_papers_with_one_trial_in_its_right_group():
    """Gardner 2007 took people with an LDL of 130 to 190, and is in the lower group."""
    above, up_to = GARLIC_TRIALS_ABOVE_130, GARLIC_TRIALS_UP_TO_130
    # The method gives what the paper prints for its own groups.
    for trials, printed, low, high in (
        ({**above, **up_to}, -6.41, -11.77, -1.05),
        (above, -9.05, -15.19, -2.91),
        (up_to, 3.51, -2.57, 9.59),
    ):
        change, error = pooled(trials)
        assert change == pytest.approx(printed, abs=0.006)
        assert (change - 1.96 * error, change + 1.96 * error) == pytest.approx(
            (low, high), abs=0.012
        )
    gardner = {"Gardner 2007": up_to["Gardner 2007"]}
    rest = {name: trial for name, trial in up_to.items() if name not in gardner}
    garlic = EFFECTS["garlic_1200"]
    assert garlic.ldl_split == 130.0
    for trials, fall in (
        (rest, garlic.ldl_mg_dl),
        ({**above, **gardner}, garlic.ldl_mg_dl_above),
    ):
        change, error = pooled(trials)
        assert fall.centre == pytest.approx(-change, abs=0.006)
        assert fall.sd == pytest.approx(error, abs=0.006)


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
    pressure = replace(MAN, profile=man(1))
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


def test_a_second_fall_needs_its_level_and_is_the_larger_one():
    more, less = cm.Fall(5.0, 1.0), cm.Fall(4.0, 1.0)
    for fields_ in ({"ldl_mg_dl_above": more}, {"ldl_split": 130.0}):
        with pytest.raises(ValueError, match="a second fall needs the LDL"):
            cm.RiskFactorEffect("made_up", ldl_mg_dl=less, **fields_)
    with pytest.raises(ValueError, match="larger above the split"):
        cm.RiskFactorEffect(
            "made_up", ldl_mg_dl=more, ldl_mg_dl_above=less, ldl_split=130.0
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
    assert fall.mean() == pytest.approx(1.5, abs=0.03)
    assert fall.std() == pytest.approx(1.9 / 1.96, rel=0.02)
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
    assert garlic.mean() == pytest.approx(chance * 8.7 + (1 - chance) * 1.5, abs=0.05)
    # Far from the 0.8 mm Hg of the average of both.
    assert garlic.std() > 3.5
    # More chance only adds to those who have it.
    more = falls(0.7) == yes
    assert (more | ~has_it).all()


# ---------------------------------------------------------------------------
# LDL without the items in use
# ---------------------------------------------------------------------------


def test_a_statin_user_starts_from_the_ldl_without_it():
    statin, cocoa = EFFECTS["statin_5mg"], EFFECTS["cocoa_flavanols_500"]
    assert cm.ldl_without_items(70.0, [statin]) == pytest.approx(70 / LEFT)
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
        lambda ldl: cm.RiskFactorPerson(ldl, MAN.profile),
        lambda ldl: cm.RiskFactorPerson(100.0, MAN.profile, ldl_measured=ldl),
    ]
    for reader in readers:
        for level in (-17.25, math.nan, math.inf):
            with pytest.raises(ValueError, match="from zero up") as error:
                reader(level)
            assert "17.25" not in str(error.value)
        reader(0.0)


def test_garlic_lowers_ldl_above_130_only():
    garlic, statin = EFFECTS["garlic_1200"], EFFECTS["statin_5mg"]
    assert cm.ldl_with_items(100.0, [garlic]) == pytest.approx(100.48)
    assert cm.ldl_with_items(130.0, [garlic]) == pytest.approx(130.48)
    assert cm.ldl_with_items(130.1, [garlic]) == pytest.approx(130.1 - 8.09)
    # The level is the one without any item, so a statin doesn't switch garlic off. The
    # 8.09 mg/dL are a share of the 150, and that share comes off what the statin leaves.
    assert cm.ldl_with_items(150.0, [garlic, statin]) == pytest.approx(
        150 * LEFT * (1 - 8.09 / 150)
    )
    assert cm.ldl_with_items(129.0, [garlic, statin]) == pytest.approx(129.48 * LEFT)
    # 125 measured can be 124.52 and a small rise, or 133.09 and a fall. The lower counts.
    assert cm.ldl_without_items(125.0, [garlic]) == pytest.approx(124.52)
    assert cm.ldl_without_items(135.0, [garlic]) == pytest.approx(143.09)
    # 90 with both in use has to be more than 130 without them.
    assert cm.ldl_without_items(90.0, [garlic, statin]) == pytest.approx(
        90 / LEFT + 8.09
    )


@settings(max_examples=300, deadline=None)
@given(
    st.just(0.0) | st.floats(0.001, 2.0) | st.floats(1, 400),
    st.lists(st.sampled_from(sorted(EFFECTS)), unique=True),
)
@example(0.3, ["garlic_1200"])
@example(1e-7, ["garlic_1200"])
@example(1e-10, ["cocoa_flavanols_500"])
@example(0.48, ["garlic_1200"])
@example(0.49, ["garlic_1200"])
@example(0.3, ["garlic_1200", "statin_5mg"])
def test_a_measured_level_comes_back_or_is_refused(measured, in_use):
    """Garlic adds 0.48 mg/dL to a low LDL, so nobody on garlic alone has less."""
    effects = [EFFECTS[item_id] for item_id in in_use]
    after_shares = measured / (LEFT if "statin_5mg" in in_use else 1.0)
    # Cocoa and green tea can take a low LDL down to any level.
    lowers = {"cocoa_flavanols_500", "egcg_400"} & set(in_use)
    if "garlic_1200" in in_use and not lowers and 0 < after_shares <= 0.48:
        with pytest.raises(ValueError, match="no LDL level .* fits") as error:
            cm.ldl_without_items(measured, effects)
        assert not any(character.isdigit() for character in str(error.value))
        return
    start = cm.ldl_without_items(measured, effects)
    assert cm.ldl_with_items(start, effects) == pytest.approx(measured, abs=1e-6)


@settings(max_examples=300, deadline=None)
@given(
    st.just(0.0) | st.floats(1, 400),
    st.floats(0, 1),
    st.permutations(sorted(EFFECTS)).flatmap(
        lambda order: st.integers(1, len(order)).map(lambda n: order[:n])
    ),
)
@example(130.0, 0.0, ["garlic_1200", "cocoa_flavanols_500"])
def test_an_item_changes_ldl_by_the_same_share_beside_any_others(
    ldl, hypertension, items
):
    """So no item turns another one's fall into a rise. At the centre of every effect."""
    *others, added = (EFFECTS[item_id] for item_id in items)
    alone = cm.ldl_with_items(ldl, [added])
    beside = cm.ldl_with_items(ldl, [*others, added])
    assert beside * ldl == pytest.approx(
        cm.ldl_with_items(ldl, others) * alone, rel=1e-9, abs=1e-9
    )
    if added is EFFECTS["garlic_1200"] and ldl <= 130.0:
        assert alone - ldl == pytest.approx(0.48 if ldl else 0.0, abs=1e-9)
    else:
        assert alone <= ldl
    # Pressure only falls, whatever else is in the stack.
    before = cm.central_falls(ldl, hypertension, others)[1]
    assert cm.central_falls(ldl, hypertension, [*others, added])[1] >= before - 1e-12


def test_a_single_simulation_can_go_either_way():
    """The intervals of these falls reach across zero, and their draws do too."""
    garlic, pill = EFFECTS["garlic_1200"], EFFECTS["magnesium_200"]
    assert 0.4 < (cm.ldl_fall_draws(100.0, [garlic], 4000) < 0).mean() < 0.6
    assert 0.05 < (cm.sbp_fall_draws(0.0, [pill], 4000) < 0).mean() < 0.2


in_use = st.sets(st.sampled_from(sorted(EFFECTS))).map(sorted)


@settings(max_examples=200, deadline=None)
@given(st.floats(20, 400), in_use)
def test_the_items_in_use_bring_the_level_back_to_the_measured_one(measured, items):
    effects = [EFFECTS[item_id] for item_id in items]
    ldl = cm.ldl_without_items(measured, effects)
    # Only garlic can have raised it, and by no more than this.
    assert ldl >= measured - (0.48 / LEFT if "garlic_1200" in items else 0.0) - 1e-9
    assert cm.ldl_with_items(ldl, effects) == pytest.approx(measured, rel=1e-9)


@settings(max_examples=100, deadline=None)
@given(st.just(0.0) | st.floats(1, 400), in_use, st.floats(0, 1))
def test_ldl_never_falls_below_zero(ldl, items, hypertension):
    effects = [EFFECTS[item_id] for item_id in items]
    assert (cm.ldl_fall_draws(ldl, effects, 200) <= ldl).all()
    fall, _ = cm.central_falls(ldl, hypertension, effects)
    assert -0.48 - 1e-9 <= fall <= ldl


# ---------------------------------------------------------------------------
# What a fall is worth
# ---------------------------------------------------------------------------


def test_the_statin_averts_more_deaths_the_higher_ldl_is():
    deaths_only = replace(MAN, heart_attack_annual_loss=0.0)
    levels = [0, 30, 70, 100, 130, 160, 190]
    values = [value("statin_5mg", setting=replace(deaths_only, ldl=x)) for x in levels]
    assert values[0] == 0.0
    assert all(a < b for a, b in itertools.pairwise(values))


def test_garlic_is_worth_more_above_its_ldl_level():
    values = [value("garlic_1200", setting=replace(MAN, ldl=x)) for x in (70, 100, 130)]
    # Up to it, what counts is the fall in pressure less a small rise in LDL.
    assert max(values) - min(values) < 0.05 * values[0] and values[0] > 0
    assert value("garlic_1200", setting=replace(MAN, ldl=130.1)) > 1.5 * values[-1]


@pytest.mark.parametrize("item_id", ["garlic_1200", "cocoa_flavanols_500"])
def test_hypertension_makes_garlic_and_cocoa_worth_more(item_id):
    values = [
        value(item_id, setting=replace(MAN, profile=man(p))) for p in (0.0, 0.3, 1.0)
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
    person = simulate.Profile(
        40, "male", "normal", "never", False, hypertension_probability=0.3
    )
    for item_id, years in (("statin_5mg", 20.0), ("cocoa_flavanols_500", 7.5)):
        plan = cm.RiskFactorPlan(EFFECTS[item_id], cm.RiskFactorPerson(100.0, person))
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
            hazard_multiplier=1.1,
            profile=person,
        )
        in_a_stack = draws_of(item_id, setting=setting, years=years)
        np.testing.assert_allclose(
            in_a_stack, draws.risk_factor_gain, rtol=0, atol=1e-14
        )
        # It is all there is to an item without harms.
        assert not draws.own().net().any()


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
    setting = replace(FEW, ldl=ldl, profile=man(0.4))
    members = [member(item_id, years) for item_id, years in chosen]
    ordered = [member(item_id, years) for item_id, years in sorted(chosen, key=str)]
    np.testing.assert_array_equal(
        cm.risk_draws(members, setting), cm.risk_draws(ordered, setting)
    )
    # Each part of the time belongs to the items that are taken then.
    lasts = cm._active_sets(members, 60)
    for _, effect, years in members:
        curve = sum(part for active, part in lasts.items() if effect in active)
        expected = simulate.active_years_curve(60, years)
        np.testing.assert_allclose(curve + np.zeros(60), expected, rtol=0, atol=1e-15)


def test_falls_through_one_risk_factor_compose_by_themselves():
    """LDL shares multiply, so a fall after a statin is a smaller one."""
    statin, tea = EFFECTS["statin_5mg"], EFFECTS["egcg_400"]
    after = cm.ldl_with_items(100.0, [statin, tea])
    assert after == pytest.approx(100 * LEFT * (1 - 0.0455))
    # Pressure falls add up.
    pills = [
        EFFECTS[i] for i in ("garlic_1200", "cocoa_flavanols_500", "magnesium_200")
    ]
    assert cm.central_falls(100.0, 1.0, pills)[1] == pytest.approx(8.7 + 4.0 + 2.96)
    # Two lowerings of one risk are worth less than their sum, and more than one.
    pressure = replace(MAN, profile=man(1))
    both = value("garlic_1200", "cocoa_flavanols_500", setting=pressure)
    apart = [value(i, setting=pressure) for i in ("garlic_1200", "cocoa_flavanols_500")]
    assert max(apart) < both < sum(apart)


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
    together = cm.risk_draws(members, setting)
    np.testing.assert_allclose(together, both, rtol=0, atol=1e-14)
    # A steep slope helps both, so the stack is more uncertain than two items with a
    # slope each would be.
    assert together.std() > 1.2 * math.hypot(one.std(), other.std())


def test_an_item_that_is_named_twice_counts_once():
    statin, garlic = member("statin_5mg"), member("garlic_1200")
    np.testing.assert_array_equal(
        cm.risk_draws([statin, garlic, statin], FEW),
        cm.risk_draws([garlic, statin], FEW),
    )
    with pytest.raises(ValueError, match="statin_5mg is in the stack in two versions"):
        cm.risk_draws([statin, member("statin_5mg", 5.0)], FEW)


def test_no_kept_answer_serves_another_setting(monkeypatch):
    """Each thing that a stack's value depends on changes the answer."""
    base = replace(FEW, profile=man(0.5))
    pair = [member("statin_5mg"), member("cocoa_flavanols_500")]
    steeper = replace(cm.SLOPES, ldl_death=cm.RiskSlope("ldl_death", 0.80, 0.05))
    settings_ = {
        "ldl": 140.0,
        "profile": man(0.2),
        "hazard_multiplier": 1.3,
        "discount_rate": 0.0,
        "n_draws": 300,
        "slopes": steeper,
        "heart_attack_annual_loss": 0.05,
    }
    assert settings_.keys() == {field.name for field in fields(base)}
    first = cm.risk_draws(pair, base)
    answers = [
        first,
        *(
            cm.risk_draws(pair, replace(base, profile=replace(base.profile, **change)))
            for change in ({"age": 45}, {"sex": "female"})
        ),
    ]
    answers += [
        cm.risk_draws(pair, replace(base, **{name: new}))
        for name, new in settings_.items()
    ]
    answers.append(cm.risk_draws([pair[0], pair[1]._replace(years=10.0)], base))
    stronger = replace(pair[0].effect, ldl_share=cm.Fall(0.45, 0.03))
    answers.append(cm.risk_draws([pair[0]._replace(effect=stronger), pair[1]], base))
    # What the model's tables say, and its constants.
    for module, name, new in (
        (lifecycle, "get_vascular_share", lambda age, sex: 0.1),
        (lifecycle, "get_mortality_rate", lambda age, sex: 0.01),
        (lifecycle, "LAST_SIMULATION_AGE", 79),
        (simulate, "get_quality_weight", lambda age: 0.5),
        (simulate, "nonfatal_heart_attack_rate", lambda rate: rate),
        (simulate, "LOW_VASCULAR_DEATH_RATE", 0.0),
        (simulate, "QUALITY_WEIGHT_STD", 0.0),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, new)
            answers.append(cm.risk_draws(pair, base))
    monkeypatch.setattr(cm, "RISK_FACTOR_SEED", cm.RISK_FACTOR_SEED + 1)
    answers.append(cm.risk_draws(pair, base))
    monkeypatch.undo()
    assert len({draws.tobytes() for draws in answers}) == len(answers)
    np.testing.assert_array_equal(cm.risk_draws(pair, base), first)
    # A kept answer can't be changed from outside.
    with pytest.raises(ValueError, match="read-only"):
        first[0] = 0.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        first.setflags(write=True)


@pytest.mark.parametrize(
    "read",
    [
        lambda: cm.risk_draws(
            [cm.Member("made_up", EFFECTS["cocoa_flavanols_500"], 5)], MAN
        ),
        lambda: cm._normal_draws("made up", 40),
        lambda: cm._hypertension_draws(0.4, 40),
    ],
)
def test_a_caller_can_not_reshape_what_the_next_one_gets(read):
    first = read()
    before, kind, size = first.copy(), first.dtype, first.size
    first.shape = (1, size)
    first.dtype = np.int8
    again = read()
    assert (again.shape, again.dtype) == ((size,), kind)
    np.testing.assert_array_equal(again, before)


def test_an_empty_stack_and_an_old_person_give_nothing():
    assert not cm.risk_draws([], MAN).any()
    assert (
        value("statin_5mg", setting=replace(MAN, profile=replace(MAN.profile, age=100)))
        == 0.0
    )


# ---------------------------------------------------------------------------
# The statin's harms
# ---------------------------------------------------------------------------


def harms(has_diabetes=False, **person):
    return {
        harm.id: harm
        for harm in cm.statin_harms(
            cm.RiskFactorPerson(
                100.0, replace(MAN.profile, has_diabetes=has_diabetes), 100.0, **person
            )
        )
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


def test_cocoa_draws_use_the_profiles_probability():
    def cocoa(profile):
        return draws_of("cocoa_flavanols_500", setting=replace(FEW, profile=profile))

    with pytest.raises(ValueError, match="pressure effect"):
        cocoa(man(None))
    high = cm._hypertension_draws(0.5, 200)
    assert high.sum() == 100
    for status, expected in ((True, 23.90), (False, 14.70)):
        rate = lifecycle.annual_death_rates(40, "male", man(float(status)))
        assert rate.vascular[0] * 100000 == pytest.approx(expected, abs=0.01)
    np.testing.assert_allclose(
        cocoa(man(0.5)),
        np.where(high, cocoa(man(1)), cocoa(man(0))),
        rtol=0,
        atol=1e-14,
    )


def test_the_pressure_draw_also_picks_the_persons_rates():
    def both(p):
        person = simulate.Profile(
            55, "male", "overweight", "never", False, hypertension_probability=p
        )
        setting = replace(FEW, profile=person)
        return draws_of("garlic_1200", "statin_5mg", setting=setting)

    np.testing.assert_allclose(
        both(0.3),
        np.where(cm._hypertension_draws(0.3, FEW.n_draws), both(1.0), both(0.0)),
        rtol=0,
        atol=1e-14,
    )
