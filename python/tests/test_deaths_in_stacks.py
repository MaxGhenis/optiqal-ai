"""An item's effect on deaths when it is taken together with others.

It ends when the item does, it doesn't depend on the order of the items, and one effect
that two products share counts once.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import optiqal.protocol_ground_up as pg
from optiqal.analyzer import AnalysisConfig, Decision, analyze
from optiqal.catalog import CATALOG, simulate_catalog_entry
from optiqal.combination import (
    _StackHazard,
    combined_harm_model,
    find_optimal_portfolio_with_costs,
    rank_interventions_by_marginal_cost_per_qaly,
    simulate_combined_qaly,
    stack_mortality_hr,
)
from optiqal.intervention import (
    Distribution,
    HarmEffect,
    InteractionRule,
    Intervention,
    MortalityEffect,
    covered_deaths,
)
from optiqal.lifecycle import get_mortality_rate
from optiqal.profile import Profile
from optiqal.simulate import (
    population_average_profile,
    simulate_qaly_profile_vectorized,
)

FINASTERIDE = "finasteride_1.25mg"
VITAMIN_D = "vitamin_d_2000"
STATIN = "statin_5mg"
OMEGA3 = ("omega3_clo", "omega3_epa_2g")
N = 4_000


def _man(age: int = 60) -> Profile:
    return Profile(age, "male", "normal", "never", False)


# Nothing is known of him, so he has the life table's own death rates.
AVERAGE = population_average_profile(60, "male")


def _built(item_id: str, **changes) -> Intervention:
    return replace(CATALOG[item_id], **changes).to_intervention(profile=_man())


def _mean(*members: Intervention) -> float:
    return simulate_combined_qaly(
        list(members), _man(), n_simulations=N, random_state=4
    ).mean


# ---------------------------------------------------------------------------
# How long each one is taken
# ---------------------------------------------------------------------------


def test_finasteride_costs_the_same_beside_an_item_that_does_nothing():
    """Its deaths and its harms end after its 15 years, alone or not."""
    drug, nothing = _built(FINASTERIDE), Intervention("x", "x", "medical")
    row, _ = simulate_catalog_entry(CATALOG[FINASTERIDE], _man(), n_simulations=N)
    single = row["mort_qaly"] + row["harm_qaly"]
    for_life = _mean(_built(FINASTERIDE, stops_after_qol_years=False))
    assert for_life < 1.3 * single < 0.0
    assert _mean(drug) == pytest.approx(single, rel=0.05)
    for members in ([drug, nothing], [nothing, drug]):
        assert _mean(*members) == pytest.approx(single, rel=0.05)


def test_finasteride_costs_the_same_beside_an_item_taken_for_life():
    drug, statin = _built(FINASTERIDE), _built(STATIN)
    alone, beside = _mean(drug), _mean(statin)
    for members in ([drug, statin], [statin, drug]):
        added = _mean(*members) - _mean(statin, Intervention("x", "x", "medical"))
        assert added == pytest.approx(alone, rel=0.1)
        # And the statin goes on after the finasteride.
        assert _mean(*members) == pytest.approx(beside + alone, rel=0.05)


def _point(value: float) -> Distribution:
    return Distribution("point", {"value": value})


def _drug(item_id: str, ratio: float = 1.0, years=None, **more) -> Intervention:
    effect = None if ratio == 1.0 else MortalityEffect(_point(ratio))
    return Intervention(
        item_id, item_id, "medical", mortality=effect, taken_years=years, **more
    )


def _alive(ratio_in_year) -> np.ndarray:
    """The chance to be alive at the start of each year."""
    chances = [
        get_mortality_rate(60 + year, "male") * ratio_in_year(year)
        for year in range(40)
    ]
    return np.concatenate([[1.0], np.cumprod(1.0 - np.array(chances))[:-1]])


def test_each_members_deaths_and_harms_end_in_its_own_year_by_hand():
    """One is taken for 10.5 years and one for life; their losses are 0.01 and 0.002."""
    loss = {"short": 0.01, "long": 0.002}
    short, long = (
        _drug(
            item_id,
            ratio,
            years,
            harm_model=[HarmEffect("x", annual_qaly_loss=_point(loss[item_id]))],
        )
        for item_id, ratio, years in (("short", 1.4, 10.5), ("long", 0.8, None))
    )
    taken = np.array([1.0] * 10 + [0.5] + [0.0] * 29)
    alive = _alive(lambda year: 0.8 * (1.0 + 0.4 * taken[year]))
    discounted = alive * 1.03 ** -np.arange(40)
    lost = loss["short"] * np.sum(discounted * taken) + loss["long"] * discounted.sum()
    for members in ([short, long], [long, short]):
        result = simulate_combined_qaly(members, AVERAGE, n_simulations=50)
        assert result.expected_harm_qalys == pytest.approx(-lost, rel=1e-9)
        baseline = _alive(lambda _: 1.0)
        assert result.life_years_gained == pytest.approx(
            alive.sum() - baseline.sum(), rel=1e-9
        )


def test_a_rule_lasts_as_long_as_the_members_set_it_off():
    rule = InteractionRule(
        "both", ["a", "b"], annual_qaly_loss=_point(0.01), allocation="per_item"
    )
    members = [
        _drug("x", interaction_tags=["a"], interaction_rules=[rule]),
        _drug("y", years=7, interaction_tags=["b"], interaction_rules=[rule]),
    ]
    result = simulate_combined_qaly(members, AVERAGE, n_simulations=20)
    seven = np.sum(_alive(lambda _: 1.0)[:7] * 1.03 ** -np.arange(7))
    assert result.expected_interaction_harm_qalys == pytest.approx(-0.01 * seven)


@pytest.mark.parametrize(
    "high_years, low_years, low_charged",
    [
        (None, None, None),
        (10, 10, None),
        (10, 7, None),
        (10, 15, (10, 15)),
        (10, None, (10, None)),
    ],
)
def test_a_lower_dose_band_counts_after_the_higher_one_stops(
    high_years, low_years, low_charged
):
    (low_band,), (high_band,) = (CATALOG[item_id].harm_effects for item_id in OMEGA3)
    low = _drug("low", years=low_years, harm_model=[low_band])
    high = _drug("high", years=high_years, harm_model=[high_band])
    for members in ([low, high], [high, low]):
        charged = {
            harm.relative_risk.mean: harm.charged_years
            for harm in combined_harm_model(members)
        }
        expected = {
            high_band.relative_risk.mean: high_years and (0.0, high_years),
        }
        if low_charged:
            expected[low_band.relative_risk.mean] = low_charged
        assert charged == expected


def test_the_order_of_two_items_with_a_share_does_not_matter():
    first, second = _built(FINASTERIDE), _built(VITAMIN_D)
    assert _mean(first, second) == pytest.approx(_mean(second, first), rel=1e-12)


def test_two_members_with_a_share_draw_it_apart():
    share = Distribution("uniform", {"min": 0.0, "max": 1.0})

    def spread(first, second):
        members = [
            replace(
                _drug(item_id, ratio),
                mortality=MortalityEffect(_point(ratio), carry_over=share),
            )
            for item_id, ratio in ((first, 0.8), (second, 0.8))
        ]
        return simulate_combined_qaly(
            members, _man(), n_simulations=20_000, random_state=2
        ).std

    alone = simulate_combined_qaly(
        [
            replace(
                _drug("a", 0.8**2),
                mortality=MortalityEffect(_point(0.8**2), carry_over=share),
            ),
            _drug("x"),
        ],
        _man(),
        n_simulations=20_000,
        random_state=2,
    ).std
    # Two independent halves spread less than one whole, by the square root of two.
    assert spread("a", "b") == pytest.approx(alone / 2**0.5, rel=0.05)


def test_a_members_share_does_not_depend_on_who_else_is_in_the_stack():
    """In each draw, the stack's ratio is the product of what each has alone."""
    share = Distribution("uniform", {"min": 0.0, "max": 1.0})
    ratios = {"a": 0.8, "b": 0.7, "c": 1.1}
    members = [
        replace(
            _drug(item_id), mortality=MortalityEffect(_point(ratio), carry_over=share)
        )
        for item_id, ratio in ratios.items()
    ]
    logs = {item_id: float(np.log(ratio)) for item_id, ratio in ratios.items()}

    def drawn(held):
        return _StackHazard(held, logs).sample(200, np.random.default_rng(3))

    alone = [drawn([member]) for member in members]
    assert drawn(members) == pytest.approx(np.prod(alone, axis=0), rel=1e-12)
    assert abs(np.corrcoef(alone[0], alone[1])[0, 1]) < 0.3


def test_the_share_moves_no_other_draw():
    """An item with a share has the same harm and the same life in each draw."""
    entry = replace(CATALOG[STATIN], harm_effects=CATALOG[OMEGA3[0]].harm_effects)

    def draws(**changes):
        return simulate_qaly_profile_vectorized(
            replace(entry, **changes).to_intervention(profile=_man()),
            _man(),
            n_simulations=500,
            random_state=3,
            return_qaly_gains=True,
        )[1]

    whole, shared = draws(hr_observed=1.0), draws(study_of_others="Made up.")
    effect = draws()
    for group, charge in whole.dose_band_charges.items():
        # The harm's own draws are the same. It weighs a little more in a longer life.
        assert np.corrcoef(charge, shared.dose_band_charges[group])[0, 1] > 0.99
    # And in each draw, a share of the effect is the smaller part of the same effect.
    assert np.all(np.sign(shared.rest) == np.sign(effect.rest))
    assert np.all(np.abs(shared.rest) <= np.abs(effect.rest) + 1e-12)


# ---------------------------------------------------------------------------
# Two omega-3 products: one effect on deaths
# ---------------------------------------------------------------------------


def test_items_with_one_effect_on_deaths_have_one_ratio_and_one_prior():
    groups: dict[str, list] = {}
    for entry in CATALOG.values():
        if entry.deaths_group is not None:
            groups.setdefault(entry.deaths_group, []).append(entry)
    assert {group: tuple(e.id for e in held) for group, held in groups.items()} == {
        "omega3_deaths": OMEGA3
    }
    for held in groups.values():
        built = [entry.to_intervention(profile=_man()) for entry in held]
        assert len({(repr(i.mortality), repr(i.confounding_prior)) for i in built}) == 1
        assert len({entry.taken_years for entry in held}) == 1
        for entry in held:
            # A loss, or deaths through better sleep, would need more than one ratio.
            assert entry.hr_observed < 1.0 and not entry.sleep_component_relief
            assert "A higher dose hasn't been shown to prevent more" in entry.notes


def test_the_one_who_takes_it_longest_brings_the_shared_effect():
    assert covered_deaths([("a", "g", 10), ("b", "g", None), ("c", None, 5)]) == {"a"}
    assert covered_deaths([("b", "g", 10), ("a", "g", 10), ("c", "h", 5)]) == {"b"}
    assert covered_deaths([("b", None, 10), ("a", None, 10)]) == set()


def test_a_shared_effect_lasts_as_long_as_the_longest_member():
    def member(item_id, years):
        effect = MortalityEffect(_point(0.8), group="g")
        return replace(_drug(item_id, years=years), mortality=effect)

    nothing = _drug("x")
    longest = _mean(member("a", 20), nothing)
    for members in (
        [member("a", 20), member("b", 5)],
        [member("a", 5), member("b", 20)],
        [member("b", 20), member("a", 20)],
    ):
        assert _mean(*members) == pytest.approx(longest, rel=1e-12)


def test_an_item_can_not_share_a_vascular_effect():
    """A stack counts that through cholesterol and blood pressure already."""
    effect = MortalityEffect(_point(0.8), group="g", applies_to="vascular")
    member = replace(_drug("a"), mortality=effect)
    with pytest.raises(ValueError, match="and not both"):
        simulate_qaly_profile_vectorized(member, _man(), n_simulations=10)


def test_both_searches_count_a_shared_effect_once():
    ratios = {"a": 0.9, "b": 0.9, "c": 0.8}
    assert stack_mortality_hr("abc", ratios) == pytest.approx(0.9 * 0.9 * 0.8)
    groups = {"a": "g", "b": "g"}
    assert stack_mortality_hr("abc", ratios, groups) == pytest.approx(0.9 * 0.8)
    common = {
        "single_qalys": {"a": 0.1, "b": 0.1, "c": 0.2},
        "annual_costs": dict.fromkeys("abc", 1.0),
        "item_mortality_hrs": ratios,
        "item_qol_qalys": dict.fromkeys("abc", 0.0),
        "mortality_qaly_fn": lambda ratio: 1.0 - ratio,
    }
    for search in (
        lambda **more: find_optimal_portfolio_with_costs(wtp=1e6, **common, **more),
        lambda **more: rank_interventions_by_marginal_cost_per_qaly(**common, **more),
    ):
        assert len(search()) == 3
        assert [
            step["added_intervention"] for step in search(mortality_groups=groups)
        ] == [
            "c",
            "a",
        ]


def _deaths_only(item_id: str):
    """The catalog's item with nothing but its effect on deaths, and free."""
    return replace(
        CATALOG[item_id],
        harm_effects=[],
        interaction_rules=[],
        qol_annual=0.0,
        qol_effects=[],
        annual_cost=0,
    )


def test_a_combination_counts_the_omega3_deaths_once():
    alone = [_deaths_only(i).to_intervention(profile=_man()) for i in OMEGA3]
    nothing = Intervention("x", "x", "medical")
    one = [_mean(member, nothing) for member in alone]
    assert one[0] == pytest.approx(one[1], rel=1e-12) and one[0] > 0.0
    assert _mean(*alone) == pytest.approx(one[0], rel=1e-12)
    assert _mean(*reversed(alone)) == pytest.approx(one[0], rel=1e-12)


def test_a_portfolio_counts_the_omega3_deaths_once():
    entries = {item_id: _deaths_only(item_id) for item_id in OMEGA3}
    config = AnalysisConfig(
        profile=_man(), n_simulations=N, portfolio_qaly_ceiling=None
    )

    def held(*stack):
        return analyze(
            config, list(stack), catalog_entries=entries
        ).current_stack_total_qaly

    assert held(OMEGA3[0]) == pytest.approx(held(OMEGA3[1]), rel=1e-9)
    for stack in (OMEGA3, OMEGA3[::-1]):
        assert held(*stack) == pytest.approx(held(OMEGA3[0]), rel=1e-9)
    # So the search adds one of the two, and not the other.
    found = analyze(config, [], catalog_entries=entries)
    assert len(found.portfolio) == 1
    assert found.total_qaly == pytest.approx(held(OMEGA3[0]), rel=1e-9)


@pytest.mark.parametrize("held, added", [OMEGA3, OMEGA3[::-1]])
def test_the_second_omega3_product_adds_no_deaths_to_a_known_stack(held, added):
    config = AnalysisConfig(profile=_man(), n_simulations=N)

    def row(kind, stack):
        decision = Decision(kind, added, "x")
        return analyze(config, stack, decisions=[decision]).decisions[0]

    alone, beside = row("add", []), row("add", [held])
    assert alone["mort_qaly"] > 0.0
    assert beside["mort_qaly"] == pytest.approx(0.0, abs=1e-12)
    # What is left is its quality of life and its harms.
    assert beside["total_qaly"] == pytest.approx(
        beside["qol_qaly"] + beside["harm_qaly"], abs=1e-9
    )
    assert beside["qol_qaly"] == pytest.approx(alone["qol_qaly"])
    dropped = row("drop", [held, added])
    assert dropped["total_qaly"] == pytest.approx(-beside["total_qaly"], abs=1e-12)


@pytest.fixture(scope="module")
def personal():
    context = replace(pg.resolve_protocol_context(None), profile=_man(50))
    baseline = pg.load_baseline(context)
    specs = dict(pg.build_specs(baseline, context))
    specs.update(pg.build_additional_specs(baseline, context))
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    estimates = {
        item_id: pg.estimate_item(
            {**items[OMEGA3[0]], "id": item_id},
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in OMEGA3
    }
    return context, specs, estimates


@pytest.mark.parametrize("mode", ["component", "legacy_rank_retention"])
def test_a_personal_state_counts_the_omega3_deaths_once(mode, personal):
    context, specs, estimates = personal
    context = replace(context, overlap_mode=mode)

    def state(*ids):
        return pg.evaluate_protocol_state(list(ids), estimates, specs, context)

    both, reverse = state(*OMEGA3), state(*OMEGA3[::-1])
    np.testing.assert_allclose(both["_draws"], reverse["_draws"], atol=1e-15)
    # Neither product has a gain in quality of life here, and the higher dose has the
    # larger harm. So the stack is worth what the higher dose is alone.
    assert [estimates[i]["qol_qaly"] for i in OMEGA3] == [0.0, 0.0]
    assert [estimates[i]["mortality_qaly"] > 0.0 for i in OMEGA3] == [True, True]
    low, high = (state(item_id)["_total_qaly_raw"] for item_id in OMEGA3)
    total = both["_total_qaly_raw"]
    assert total == pytest.approx(high, abs=1e-12)
    # So cod liver oil adds nothing next to the higher dose, and the higher dose adds its
    # larger harm next to cod liver oil.
    harms = [
        sum(np.mean(c) for c in estimates[i]["_qaly_draws"].dose_band_charges.values())
        for i in OMEGA3
    ]
    assert total - low == pytest.approx(harms[1] - harms[0], abs=1e-12)
    assert harms[1] < harms[0] < 0.0
    # The parts still make up the total, and the details name what came off.
    parts = both["additive_qaly"] + both["stack_interaction_qaly"]
    assert parts == pytest.approx(both["total_qaly"], abs=2.1e-4)
    (row,) = (
        row
        for row in both["interaction_details"]
        if row["id"] == "shared_deaths:omega3_deaths"
    )
    deaths = estimates[OMEGA3[0]]["_qaly_draws"].shared_deaths["omega3_deaths"]
    assert row["penalty_qaly"] == pytest.approx(-np.mean(deaths))
