"""An item's effect on deaths when it is taken together with others.

It ends when the item does, it doesn't depend on the order of the items, and one effect
that two products share counts once.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import optiqal.protocol_ground_up as pg
from optiqal.analyzer import AnalysisConfig, Decision, analyze, stack_search_inputs
from optiqal.catalog import CATALOG, check_shared_parts, simulate_catalog_entry
from optiqal.combination import (
    _StackHazard,
    combined_harm_model,
    find_optimal_portfolio_with_costs,
    get_overlap_factor,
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
    shared_part_holders,
)
from optiqal.lifecycle import get_mortality_rate
from optiqal.profile import Profile
from optiqal.simulate import (
    QalyDraws,
    chance_of_gain,
    chance_of_loss,
    population_average_profile,
    simulate_qaly_profile_vectorized,
)
from optiqal.sleep_stack import SleepStackEvaluator, optimize_sleep_stack
from optiqal.stack_interactions import expected_stack_interaction_qaly

FINASTERIDE = "finasteride_1.25mg"
VITAMIN_D = "vitamin_d_2000"
STATIN = "statin_5mg"
SEMAGLUTIDE = "semaglutide"
OMEGA3 = ("omega3_clo", "omega3_epa_2g")
WALKING, EXERCISE = "walking_30min_daily", "daily_exercise_moderate"
N = 4_000


def _man(age: int = 60) -> Profile:
    return Profile(age, "male", "normal", "never", False, False)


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


@pytest.mark.parametrize(
    "years, later",
    [({WALKING: 1}, 0.6), ({EXERCISE: 1}, 0.8), ({WALKING: 1, EXERCISE: 1}, 1.0)],
)
def test_after_a_stop_the_others_count_as_if_they_were_alone(years, later):
    """The weaker of two that overlap counts for less, and whole once it is alone."""
    kept = get_overlap_factor(WALKING, EXERCISE)
    assert kept < 1.0
    ratios = {WALKING: 0.8, EXERCISE: 0.6}
    members = [_drug(i, ratio, years.get(i)) for i, ratio in ratios.items()]
    alive = _alive(lambda year: later if year else 0.6 * 0.8**kept)
    for order in (members, members[::-1]):
        result = simulate_combined_qaly(order, AVERAGE, n_simulations=20)
        assert result.life_years_gained == pytest.approx(
            alive.sum() - _alive(lambda _: 1.0).sum(), rel=1e-9
        )


def test_after_a_stop_the_limit_is_that_of_the_others():
    """Five of 0.5 come to 0.03, and the limit is 0.10. Two of them come to 0.25."""
    members = [_drug(f"m{i}", 0.5, 3 if i < 3 else None) for i in range(5)]
    alive = _alive(lambda year: 0.10 if year < 3 else 0.25)
    for order in (members, members[::-1]):
        result = simulate_combined_qaly(order, AVERAGE, n_simulations=20)
        assert result.life_years_gained == pytest.approx(
            alive.sum() - _alive(lambda _: 1.0).sum(), rel=1e-9
        )


def test_the_searches_and_decisions_end_a_rule_and_a_pool_with_the_item():
    """An entry's own years count in a portfolio and in a decision too.

    Three items that thin the blood set off a rule. Two of them, aspirin and garlic, are
    in one pool of gains. Made up: aspirin is taken for 7 years.
    """
    aspirin, garlic, ginger = ids = ["aspirin_81mg", "garlic_1200", "ginger_400"]
    short = replace(CATALOG[aspirin], qol_years=7, stops_after_qol_years=True)
    entries = {**{i: CATALOG[i] for i in ids}, aspirin: short}
    config = AnalysisConfig(
        profile=_man(), n_simulations=2_000, portfolio_qaly_ceiling=None
    )

    def loss(entries, **more):
        return expected_stack_interaction_qaly(ids, entries, _man(), **more)[0]

    seven_years = loss(CATALOG, item_active_years={aspirin: 7})
    assert 1.5 * seven_years > loss(CATALOG) and seven_years < 0.0
    assert loss(entries) == seven_years

    # The penalty in both searches is that of the seven years, with the pool.
    rows = analyze(config, ids, catalog_entries=entries).item_results
    gains = {row["id"]: row["benefit_qaly"] for row in rows}
    assert min(gains[aspirin], gains[garlic]) > 0.0
    inputs = stack_search_inputs(rows, entries, config, ids)
    penalty = inputs["stack_interaction_penalty_fn"](ids)
    assert penalty == loss(entries, item_qalys=gains) < seven_years
    assert penalty > loss(CATALOG, item_qalys=gains)
    # And a decision charges the rule for the seven years, whichever item it adds.
    for added in ids:
        (row,) = analyze(
            config,
            [item_id for item_id in ids if item_id != added],
            decisions=[Decision("add", added, "x")],
            catalog_entries=entries,
        ).decisions
        assert row["interaction_harm_qaly"] == pytest.approx(seven_years, rel=0.03)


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


def test_an_exposure_counts_once_at_its_highest_dose():
    """In any order, and for the years in which both doses are taken."""
    (low_band,), (high_band,) = (CATALOG[item_id].harm_effects for item_id in OMEGA3)
    for years in (None, 10):
        low = _drug("low", years=years, harm_model=[low_band])
        high = _drug("high", years=years, harm_model=[high_band])
        for members in ([low, high], [high, low]):
            (harm,) = combined_harm_model(members)
            assert harm == replace(high_band, charged_years=years)


@pytest.mark.parametrize("years", [(10, None), (None, 10), (10, 10.5)])
@pytest.mark.parametrize("what", ["dose", "deaths"])
def test_items_that_share_something_are_taken_for_the_same_years(what, years):
    """Two doses for different years, or two effects on deaths, are refused."""
    bands = [CATALOG[item_id].harm_effects for item_id in OMEGA3]
    members = [
        _drug(item_id, years=last, harm_model=bands[i] if what == "dose" else [])
        for i, (item_id, last) in enumerate(zip("ab", years))
    ]
    if what == "deaths":
        effect = MortalityEffect(_point(0.8), group="g")
        members = [replace(member, mortality=effect) for member in members]
    for order in (members, members[::-1]):
        with pytest.raises(ValueError, match="a, b share .* the same years"):
            _mean(*order)
        with pytest.raises(ValueError, match="the same years"):
            combined_harm_model(order)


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
        return _StackHazard(held, [(None, logs)]).sample(200, np.random.default_rng(3))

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


def test_one_item_holds_what_several_share():
    """The highest relative risk, and among equals the first id, in any order."""
    parts = [
        ("b", "deaths", 1.0, 10),
        ("a", "deaths", 1.0, 10),
        ("a", "rhythm", 1.1, None),
        ("b", "rhythm", 1.5, None),
        ("c", "other", 1.0, 5),
    ]
    expected = {"deaths": "a", "rhythm": "b", "other": "c"}
    assert shared_part_holders(parts) == shared_part_holders(parts[::-1]) == expected
    with pytest.raises(ValueError, match="a, b share deaths"):
        shared_part_holders([*parts[1:], ("b", "deaths", 1.0, 11)])


@pytest.mark.parametrize("ratio", [0.8, 1.25])
def test_a_combination_counts_a_shared_effect_once_on_either_side_of_one(ratio):
    def member(item_id):
        effect = MortalityEffect(_point(ratio), group="g")
        return replace(_drug(item_id, years=20), mortality=effect)

    once = _mean(member("a"), _drug("x"))
    assert (once > 0.0) is (ratio < 1.0)
    for members in (("a", "b"), ("b", "a")):
        assert _mean(*map(member, members)) == pytest.approx(once, rel=1e-12)


def test_the_catalog_refuses_other_years_for_items_that_share_something():
    check_shared_parts(CATALOG)
    for item_id in OMEGA3:
        shorter = replace(CATALOG[item_id], qol_years=5, stops_after_qol_years=True)
        with pytest.raises(ValueError, match="omega3_clo, omega3_epa_2g share"):
            check_shared_parts({**CATALOG, item_id: shorter})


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


SIGNS = pytest.mark.parametrize("ratio", [0.97, 1.05], ids=["gain", "loss"])


@SIGNS
@pytest.mark.parametrize("ceiling", [None, 0.5])
def test_a_portfolio_counts_the_omega3_deaths_once(ceiling, ratio):
    entries = {
        item_id: replace(_deaths_only(item_id), hr_observed=ratio) for item_id in OMEGA3
    }
    config = AnalysisConfig(
        profile=_man(), n_simulations=N, portfolio_qaly_ceiling=ceiling
    )

    def held(*stack):
        return analyze(
            config, list(stack), catalog_entries=entries
        ).current_stack_total_qaly

    assert held(OMEGA3[0]) == pytest.approx(held(OMEGA3[1]), rel=1e-9)
    for stack in (OMEGA3, OMEGA3[::-1]):
        assert held(*stack) == pytest.approx(held(OMEGA3[0]), rel=1e-9)
    # So the search adds one of the two if it is a gain, and never the other.
    assert (held(OMEGA3[0]) > 0.0) is (ratio < 1.0)
    found = analyze(config, [], catalog_entries=entries)
    assert len(found.portfolio) == (ratio < 1.0)
    assert found.total_qaly == pytest.approx(max(held(OMEGA3[0]), 0.0), rel=1e-9)


@SIGNS
@pytest.mark.parametrize("held, added", [OMEGA3, OMEGA3[::-1]])
def test_the_second_omega3_product_adds_no_deaths_to_a_known_stack(held, added, ratio):
    config = AnalysisConfig(profile=_man(), n_simulations=N)
    entries = {
        item_id: replace(CATALOG[item_id], hr_observed=ratio) for item_id in OMEGA3
    }

    def row(kind, stack, entries=entries):
        decision = Decision(kind, added, "x")
        return analyze(
            config, stack, decisions=[decision], catalog_entries=entries
        ).decisions[0]

    alone, beside = row("add", []), row("add", [held])
    assert (alone["mort_qaly"] > 0.0) is (ratio < 1.0)
    assert beside["mort_qaly"] == pytest.approx(0.0, abs=1e-12)
    # With nothing else to it, it changes no simulation.
    bare = {i: replace(_deaths_only(i), hr_observed=ratio) for i in OMEGA3}
    for kind, stack in (("add", [held]), ("drop", [held, added])):
        nothing = row(kind, stack, bare)
        assert nothing["p_benefit"] == nothing["p_harm"] == 0.0
        assert nothing["total_qaly"] == 0.0
    # What is left is its quality of life and its harms.
    assert beside["total_qaly"] == pytest.approx(
        beside["qol_qaly"] + beside["harm_qaly"], abs=1e-9
    )
    assert beside["qol_qaly"] == pytest.approx(alone["qol_qaly"])
    dropped = row("drop", [held, added])
    assert dropped["total_qaly"] == pytest.approx(-beside["total_qaly"], abs=1e-12)


# ---------------------------------------------------------------------------
# The personal run: the same in each simulation, and not only on average
# ---------------------------------------------------------------------------

LOW, HIGH = OMEGA3
# Neither thins the blood. With a third item that does, cod liver oil sets off a rule.
OTHERS = (STATIN, VITAMIN_D)
MODES = pytest.mark.parametrize("mode", ["component", "legacy_rank_retention"])
BESIDE = pytest.mark.parametrize("others", [(), OTHERS], ids=["alone", "beside"])


def _personal(profile, others, **labs):
    context = replace(pg.resolve_protocol_context(None), profile=profile)
    baseline = pg.load_baseline(context)
    labs = {**baseline["labs"], **labs}
    baseline = {**baseline, "labs": labs}
    context = pg.apply_profile_inputs(context, baseline)
    specs = dict(pg.build_specs(baseline, context))
    specs.update(pg.build_additional_specs(baseline, context))
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    estimates = {
        item_id: pg.estimate_item(
            {**items[LOW], "id": item_id},
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in (*OMEGA3, *others)
    }
    return context, specs, estimates


@pytest.fixture(scope="module")
def personal():
    return _personal(_man(50), OTHERS)


def _part(personal, item_id, name):
    (part,) = getattr(personal[2][item_id]["_qaly_draws"], name).values()
    return part


def test_both_omega3_products_have_the_same_deaths_in_each_simulation(personal):
    """And neither has any other effect here, but for the rhythm risk of its dose."""
    deaths = [_part(personal, item_id, "shared_deaths") for item_id in OMEGA3]
    np.testing.assert_array_equal(*deaths)
    for item_id in OMEGA3:
        estimate = personal[2][item_id]
        assert not estimate["_qaly_draws"].rest.any()
        rhythm = _part(personal, item_id, "dose_band_charges")
        assert np.mean(rhythm) < 0.0 < np.mean(deaths[0])
        np.testing.assert_array_equal(estimate["_total_draws"], rhythm + deaths[0])
        # And nothing orders them again.
        np.testing.assert_array_equal(
            pg.latent_protocol_item_draws(item_id, estimate), estimate["_total_draws"]
        )


@MODES
@BESIDE
def test_cod_liver_oil_changes_no_simulation_beside_the_higher_dose(
    others, mode, personal
):
    context, specs, estimates = personal
    context = replace(context, overlap_mode=mode)

    def state(*ids):
        return pg.evaluate_protocol_state([*others, *ids], estimates, specs, context)

    low, high, both, reverse = (
        state(*ids) for ids in ([LOW], [HIGH], [LOW, HIGH], [HIGH, LOW])
    )
    assert np.std(high["_draws"]) > 0.0
    for stack in (both, reverse):
        np.testing.assert_array_equal(stack["_draws"], high["_draws"])
        assert stack["_total_qaly_raw"] == high["_total_qaly_raw"]
    if not others:
        for item_id, one in zip(OMEGA3, (low, high)):
            np.testing.assert_array_equal(
                one["_draws"], estimates[item_id]["_total_draws"]
            )
    # The higher dose adds its larger charge to the lower one's, and nothing else.
    charges = [_part(personal, item_id, "dose_band_charges") for item_id in OMEGA3]
    np.testing.assert_allclose(
        both["_draws"] - low["_draws"], charges[1] - charges[0], atol=1e-15
    )
    # The parts still make up the total, and the details name what came off.
    parts = both["additive_qaly"] + both["stack_interaction_qaly"]
    assert parts == pytest.approx(both["total_qaly"], abs=2.1e-4)
    off = {
        row["id"]: row["penalty_qaly"]
        for row in both["interaction_details"]
        if row["id"].startswith("shared:")
    }
    assert off == pytest.approx(
        {
            "shared:omega3_deaths": -np.mean(_part(personal, LOW, "shared_deaths")),
            "shared:omega3_atrial_fibrillation": -np.mean(charges[0]),
        }
    )


@MODES
@BESIDE
def test_the_add_and_drop_table_gives_cod_liver_oil_no_chance_of_benefit(
    others, mode, personal
):
    """Adding it beside the higher dose changes nothing, and so does dropping it."""
    context, specs, estimates = personal
    context = replace(context, overlap_mode=mode)
    for status in ("taking", "considering"):
        items = [
            {"id": LOW, "status": status},
            *({"id": item_id, "status": "taking"} for item_id in (HIGH, *others)),
        ]
        rows = pg.build_state_marginal_decision_table(items, estimates, specs, context)
        (row,) = (row for row in rows if row["id"] == LOW)
        assert row["p_positive"] == 0.0
        assert row["delta_sd"] == 0.0
        assert row["delta_ci80"] == [0.0, 0.0]
        assert row["delta_qaly"] == 0.0


@MODES
@BESIDE
def test_the_sleep_search_gives_each_stack_the_same_simulations(others, mode, personal):
    context, specs, estimates = personal
    context = replace(context, overlap_mode=mode)
    search = SleepStackEvaluator([HIGH, *others], [LOW], estimates, specs, context)
    np.testing.assert_array_equal(search.state_draws([0]), search.state_draws([]))
    assert search.mean_qaly([0]) == search.mean_qaly([])
    # And they are those of the state itself, both ways round.
    search = SleepStackEvaluator(others, OMEGA3, estimates, specs, context)
    for chosen in ([], [0], [1], [0, 1]):
        ids = [*others, *(OMEGA3[i] for i in chosen)]
        if ids:
            state = pg.evaluate_protocol_state(ids, estimates, specs, context)
            np.testing.assert_allclose(
                search.state_draws(chosen), state["_draws"], atol=1e-15
            )


def _beside_semaglutide(age, ldl):
    """A made-up man with diabetes who takes semaglutide and the higher dose.

    Semaglutide takes part of what omega-3 brings, whichever product holds that. What it
    takes is worked out from a mean, which can differ in its last digit. So can each draw.
    """
    man = replace(_man(age), activity_level="moderate", has_diabetes=True)
    return _personal(man, [SEMAGLUTIDE], HbA1c=6.5, LDL=ldl, Triglycerides=100)


@pytest.mark.parametrize(
    # With garlic and cocoa in use, LDL before the items is 121.44, 104.45
    # and 110.45. The first reaches the cap on the LDL part of the need.
    "age, ldl, scale",
    [(40, 116, 0.68), (40, 99, 0.5736), (45, 105, 0.6144)],
)
def test_rounding_is_no_chance_of_benefit(age, ldl, scale):
    context, specs, estimates = _beside_semaglutide(age, ldl)
    for item_id in OMEGA3:
        ratio = specs[item_id].observed_hr
        assert ratio == pytest.approx(CATALOG[item_id].hr_observed ** scale, abs=6e-5)
    beside = [SEMAGLUTIDE, HIGH]
    for mode in ("component", "legacy_rank_retention"):
        context = replace(context, overlap_mode=mode)
        one = pg.evaluate_protocol_state(beside, estimates, specs, context)
        pools = [row["id"] for row in one["interaction_details"]]
        assert any("cardiometabolic_support" in pool for pool in pools), pools
        two = pg.evaluate_protocol_state([*beside, LOW], estimates, specs, context)
        change = two["_draws"] - one["_draws"]
        assert abs(change).max() < 1e-12
        assert chance_of_gain(change) == chance_of_loss(change) == 0.0
        for status in ("taking", "considering"):
            items = [{"id": item_id, "status": "taking"} for item_id in beside]
            rows = pg.build_state_marginal_decision_table(
                [*items, {"id": LOW, "status": status}], estimates, specs, context
            )
            (row,) = (row for row in rows if row["id"] == LOW)
            assert row["p_positive"] == 0.0
        search = SleepStackEvaluator(beside, [LOW], estimates, specs, context)
        change = search.state_draws([0]) - search.state_draws([])
        assert chance_of_gain(change) == chance_of_loss(change) == 0.0


@MODES
@pytest.mark.parametrize("age, ldl", [(40, 96), (45, 105)])
def test_the_sleep_search_never_buys_what_changes_nothing(age, ldl, mode):
    """Both stacks are worth the same, so the cheaper one is best, in every simulation."""
    context, specs, estimates = _beside_semaglutide(age, ldl)
    context = replace(context, overlap_mode=mode)
    for status in ("taking", "considering"):
        items = [
            {"id": SEMAGLUTIDE, "status": "taking"},
            {"id": HIGH, "status": "taking"},
            {"id": LOW, "status": status},
        ]
        found = optimize_sleep_stack(
            items, estimates, specs, context, universe_ids=[LOW], wtps=(100_000,)
        )
        for block in (found["qaly"], *found["net_benefit"].values()):
            assert block["optimum"]["item_ids"] == []
            assert block["p_best"]["states"][0]["item_ids"] == []
            assert block["p_best"]["optimum_p_best"] == 1.0
        assert found["qaly"]["states_beating_current"] == 0
        (row,) = found["qaly"]["single_flip_neighbours"]
        assert row["marginal_cost"] > 0.0
        assert row["p_marginal_positive"] == row["marginal_qaly"] == 0.0


def test_a_draw_counts_beyond_a_billionth_of_a_year():
    draws = np.array([-1.0, -2e-9, -1e-17, 0.0, 1e-17, 2e-9, 1.0, 1.0])
    assert chance_of_gain(draws) == 3 / 8
    assert chance_of_loss(draws) == 2 / 8


def test_a_shared_loss_counts_once_in_a_personal_run_too(personal):
    """Made up: both products raise deaths by one tenth."""
    context, specs, _ = personal
    baseline = pg.load_baseline(context)
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    specs = {i: replace(specs[i], observed_hr=1.1, log_sd=0.01) for i in OMEGA3}
    estimates = {
        item_id: pg.estimate_item(
            {**items[LOW], "id": item_id}, spec, baseline, context, include_draws=True
        )
        for item_id, spec in specs.items()
    }
    deaths = _part((context, specs, estimates), LOW, "shared_deaths")
    assert np.mean(deaths) < 0.0

    def state(*ids):
        return pg.evaluate_protocol_state(list(ids), estimates, specs, context)

    np.testing.assert_array_equal(state(LOW, HIGH)["_draws"], state(HIGH)["_draws"])
    rows = pg.build_state_marginal_decision_table(
        [{"id": item_id, "status": "taking"} for item_id in OMEGA3],
        estimates,
        specs,
        context,
    )
    (row,) = (row for row in rows if row["id"] == LOW)
    assert row["p_positive"] == row["delta_sd"] == row["delta_qaly"] == 0.0


def test_an_items_score_orders_what_it_does_not_share():
    """What it shares stays in the order of its simulations, in any item."""
    rng = np.random.default_rng(5)
    n = pg.N_SIMULATIONS
    rest, start, charge, deaths = rng.normal(size=(4, n))
    drawn = QalyDraws(
        rest, {"band": charge}, starting_charge=start, shared_deaths={"g": deaths}
    )
    for item_id in OMEGA3:
        paired = pg.in_latent_order_beside_shared_parts(item_id, drawn)
        np.testing.assert_array_equal(paired.dose_band_charges["band"], charge)
        np.testing.assert_array_equal(paired.shared_deaths["g"], deaths)
        # One order for all of the rest, the largest where the score is the highest.
        own = paired.rest + paired.starting_charge
        score = pg.latent_protocol_item_score(item_id)
        assert (np.diff(own[np.argsort(score)]) >= 0.0).all()
        assert sorted(zip(rest, start)) == sorted(
            zip(paired.rest, paired.starting_charge)
        )


@pytest.mark.parametrize("ask", ["state", "table", "search"])
def test_a_personal_run_refuses_two_doses_for_different_years(ask, personal):
    context, specs, estimates = personal
    specs = {**specs, LOW: replace(specs[LOW], qol_years=specs[HIGH].qol_years + 1)}
    with pytest.raises(ValueError, match="the same years"):
        if ask == "state":
            pg.evaluate_protocol_state([LOW, HIGH], estimates, specs, context)
        elif ask == "table":
            items = [{"id": item_id, "status": "taking"} for item_id in OMEGA3]
            pg.build_state_marginal_decision_table(items, estimates, specs, context)
        else:
            SleepStackEvaluator([HIGH], [LOW], estimates, specs, context).state_draws(
                [0]
            )
