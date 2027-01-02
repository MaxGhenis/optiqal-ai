"""One capsule, one price: ingredients that come in the same product.

Nine tracked items arrive in one Blueprint capsule. The item rows cannot each
carry its price, and they cannot all be free either: a state pays for a product
once, for as long as any of its items is taken.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from itertools import chain, combinations

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from optiqal import protocol_ground_up as pgu
from optiqal.analyzer import AnalysisConfig, Decision, analyze, evaluate_decisions
from optiqal.bundles import BUNDLES, marginal_purchase_cost, purchase_cost
from optiqal.catalog import (
    BUNDLE_ALLOCATIONS,
    CATALOG,
    AccessProfile,
    InsuranceContext,
    load_public_policy_override,
    simulate_catalog,
    simulate_catalog_entry,
)
from optiqal.profile import Profile
from optiqal.report import (
    format_bundle_recommendations,
    format_full_report,
    format_item_table,
    serialize_ranked_steps,
)
from optiqal.sleep_stack import (
    SleepStackEvaluator,
    optimize_sleep_stack,
    render_sleep_stack_markdown,
)
from optiqal.web_api import build_frontier_response_with_policy

CAPSULE = "Blueprint Essential Capsules"
CAPSULE_IDS = [
    item_id
    for item_id, (bundle_id, _) in BUNDLE_ALLOCATIONS.items()
    if bundle_id == "blueprint_essential_capsules"
]


@pytest.fixture(scope="module")
def ground_up():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pgu, "N_SIMULATIONS", 256)
        context = pgu.resolve_protocol_context(None)
        baseline = {**pgu.load_baseline(context), "supplying_products": {}}
        context = pgu.apply_profile_inputs(context, baseline)
        specs = pgu.build_specs(baseline, context)
        specs.update(pgu.build_additional_specs(baseline, context))
        items = {item["id"]: item for item in pgu.load_protocol_items(context)}
        yield context, baseline, specs, items


def _estimates(ground_up, item_ids, **baseline_changes):
    context, baseline, specs, items = ground_up
    return {
        item_id: pgu.estimate_item(
            items[item_id],
            specs[item_id],
            {**baseline, **baseline_changes},
            context,
            include_draws=True,
        )
        for item_id in item_ids
    }


def _cost(ground_up, item_ids, estimates):
    context, _, specs, _ = ground_up
    state = pgu.evaluate_protocol_state(item_ids, estimates, specs, context)
    return state["_modeled_total_cost_raw"]


def test_each_product_has_one_price_wherever_it_is_written():
    shares = defaultdict(float)
    for bundle_id, share in BUNDLE_ALLOCATIONS.values():
        shares[bundle_id] += share
    assert set(shares) == set(BUNDLES)
    for bundle_id, total in shares.items():
        assert total == pytest.approx(BUNDLES[bundle_id].annual_cost, abs=1e-9)


def test_a_product_lists_the_ingredients_its_price_is_split_over():
    members = defaultdict(set)
    for item_id, (bundle_id, _) in BUNDLE_ALLOCATIONS.items():
        members[bundle_id].add(item_id)
    assert members == {b.id: set(b.item_ids) for b in BUNDLES.values()}


def test_a_state_pays_for_a_shared_product_once(ground_up):
    estimates = _estimates(ground_up, CAPSULE_IDS)
    for item_id, estimate in estimates.items():
        assert estimate["modeled_total_cost"] == 0.0, item_id
        assert estimate["shared_product"]["name"] == CAPSULE
    longest = max(
        pgu.resolve_stack_spec(ground_up[2][i], CATALOG[i]).qol_years
        for i in CAPSULE_IDS
    )
    price = BUNDLES["blueprint_essential_capsules"].annual_cost
    whole = _cost(ground_up, CAPSULE_IDS, estimates)
    assert whole == pytest.approx(
        price * pgu.discount_factor(longest, pgu.COST_DISCOUNT_RATE)
    )
    # Any one ingredient needs the whole capsule; none needs no capsule.
    for item_id in CAPSULE_IDS:
        assert _cost(ground_up, [item_id], estimates) > 0.0
    assert _cost(ground_up, [], estimates) == 0.0


def test_dropping_an_ingredient_saves_the_product_only_with_the_last_one(ground_up):
    context, baseline, specs, items = ground_up
    by_years = sorted(
        CAPSULE_IDS,
        key=lambda i: pgu.resolve_stack_spec(specs[i], CATALOG[i]).qol_years,
    )
    pair = [by_years[0], by_years[-1]]
    estimates = _estimates(ground_up, pair)

    def rows(ids):
        chosen = [{**items[i], "status": "taking"} for i in ids]
        return {
            row["id"]: row
            for row in pgu.build_state_marginal_decision_table(
                chosen, estimates, specs, context
            )
        }

    together = rows(pair)
    # The longest-running ingredient still needs the capsule.
    assert together[pair[0]]["delta_cost"] == 0.0
    assert together[pair[0]]["supplying_product"] == CAPSULE
    alone = rows([pair[1]])
    product = estimates[pair[1]]["shared_product"]["modeled_total_cost"]
    assert alone[pair[1]]["delta_cost"] == pytest.approx(-product, abs=0.01)


def test_an_item_bought_on_its_own_pays_its_own_price_and_no_capsule(ground_up):
    """creatine_5g is in the Longevity Mix and is also sold by itself."""
    assert CATALOG["creatine_5g"].annual_cost > 0
    for mapping in ({}, {"creatine_5g": "Standalone creatine"}):
        estimate = _estimates(ground_up, ["creatine_5g"], supplying_products=mapping)[
            "creatine_5g"
        ]
        assert estimate["shared_product"] is None
        assert estimate["_supplying_product"] == mapping.get("creatine_5g")
        assert estimate["sticker_annual_cost"] == CATALOG["creatine_5g"].annual_cost
    # Mapped to the mix, it is an ingredient and pays through the mix.
    mapped = _estimates(
        ground_up,
        ["creatine_5g"],
        supplying_products={"creatine_5g": "Blueprint Longevity Mix"},
    )["creatine_5g"]
    assert mapped["sticker_annual_cost"] == 0.0
    assert mapped["shared_product"]["name"] == "Blueprint Longevity Mix"


def test_a_price_on_the_protocol_row_comes_before_the_catalogs_capsule(ground_up):
    """Say the person buys NR alone, for $25 a year. Their own list still wins."""
    context, baseline, specs, items = ground_up
    row = {**items["nr_300"], "annual_cost": 25.0}

    def estimate(mapping):
        changed = {**baseline, "supplying_products": mapping}
        return pgu.estimate_item(
            row, specs["nr_300"], changed, context, include_draws=True
        )

    alone = estimate({})
    assert (alone["annual_cost"], alone["shared_product"]) == (25.0, None)
    assert alone["_supplying_product"] is None and not alone["price_is_estimate"]
    assert estimate({"nr_300": "My NR bottle"})["annual_cost"] == 25.0
    listed = estimate({"nr_300": CAPSULE})
    assert (listed["annual_cost"], listed["shared_product"]["name"]) == (0.0, CAPSULE)
    # A row without a price takes the catalog's, and there NR comes in the capsule.
    row["annual_cost"] = None
    assert estimate({})["shared_product"]["name"] == CAPSULE
    assert estimate({"nr_300": "My NR bottle"})["price_is_estimate"]


@pytest.mark.parametrize("price, charged", [(None, 120.0), (0, 0), (25.0, 25.0)])
def test_the_price_on_a_row_is_the_price_charged(ground_up, price, charged):
    context, baseline, specs, items = ground_up
    assert CATALOG["creatine_5g"].annual_cost == 120
    row = {**items["creatine_5g"], "annual_cost": price}
    estimate = pgu.estimate_item(row, specs["creatine_5g"], baseline, context)
    assert (estimate["annual_cost"], estimate["shared_product"]) == (charged, None)


@pytest.mark.parametrize(
    "ids, prices, expected",
    [
        # Without prices of their own, each costs its share of the capsule.
        (["nr_300", "ubiquinol_50"], [None, None], 2 * 596 / 9),
        (["nr_300", "ubiquinol_50"], [25.0, None], 25 + 596 / 9),
        (["nr_300", "ubiquinol_50"], [None, 25.0], 25 + 596 / 9),
        (["nr_300", "ubiquinol_50"], [25.0, 25.0], 50),
        # Creatine is sold on its own, and its row may have that same price.
        (["creatine_5g", "nr_300"], [None, 25.0], 120 + 25),
        (["creatine_5g", "nr_300"], [120.0, 25.0], 120 + 25),
    ],
)
def test_no_item_of_an_unpriced_product_is_counted_twice(
    ground_up, ids, prices, expected
):
    context, baseline, specs, items = ground_up
    listed = {**baseline, "supplying_products": dict.fromkeys(ids, "My combo")}
    estimates = {
        i: pgu.estimate_item(
            {**items[i], "annual_cost": price},
            specs[i],
            listed,
            context,
            include_draws=True,
        )
        for i, price in zip(ids, prices)
    }
    assert sum(e["annual_cost"] for e in estimates.values()) == pytest.approx(expected)
    both = _cost(ground_up, ids, estimates)
    for order in (ids, ids[::-1]):
        first = _cost(ground_up, order[:1], estimates)
        rows = pgu.build_state_marginal_decision_table(
            [
                {**items[order[0]], "status": "taking"},
                {**items[order[1]], "status": "considering"},
            ],
            estimates,
            specs,
            context,
        )
        (add,) = [row for row in rows if row["action"] == "add"]
        assert first + add["delta_cost"] == pytest.approx(both, abs=0.01)


def test_a_row_of_a_table_cannot_change_a_products_price(ground_up):
    context, _, specs, items = ground_up
    estimates = _estimates(ground_up, ["nr_300"])
    before = _cost(ground_up, ["nr_300"], estimates)
    (row,) = pgu.build_state_marginal_decision_table(
        [{**items["nr_300"], "status": "taking"}], estimates, specs, context
    )
    row["shared_product"]["modeled_total_cost"] = 1.0
    assert _cost(ground_up, ["nr_300"], estimates) == before > 1.0


def test_the_id_of_a_known_product_is_as_good_as_its_name(ground_up):
    ids = ["nr_300", "vitamin_d_2000"]
    by_id, by_name = (
        _estimates(ground_up, ids, supplying_products=dict.fromkeys(ids, name))
        for name in ("blueprint_essential_capsules", CAPSULE)
    )
    for item_id in ids:
        assert not by_id[item_id]["price_is_estimate"]
        for key in ("shared_product", "_supplying_product"):
            assert by_id[item_id][key] == by_name[item_id][key]


def test_the_prices_of_a_personal_stack_add_up_as_shown(ground_up):
    """The K2 product and the NR capsule both rounded down, and their sum up."""
    context, _, specs, _ = ground_up
    ids = ["vitamin_k2", "nr_300", "caakg_2000", "trazodone_50mg"]
    estimates = _estimates(ground_up, ids, supplying_products={})

    def shown(item_ids):
        state = pgu.evaluate_protocol_state(item_ids, estimates, specs, context)
        return state["modeled_total_cost"]

    assert shown(ids) == round(sum(shown([item_id]) for item_id in ids), 2)
    assert shown(ids[:2]) == round(shown(ids[:1]) + shown(ids[1:2]), 2)


def test_a_blank_or_padded_product_name_changes_no_price(ground_up):
    ids = ["creatine_5g", "magnesium_200", "nr_300", "vitamin_d_2000"]

    def priced(mapping):
        estimates = _estimates(ground_up, ids, supplying_products=mapping)
        return {
            item_id: (e["sticker_annual_cost"], e["shared_product"])
            for item_id, e in estimates.items()
        }

    assert priced(dict.fromkeys(ids, "")) == priced({})
    assert priced(dict.fromkeys(ids, " ")) == priced({})
    assert priced({"nr_300": f" {CAPSULE} "}) == priced({"nr_300": CAPSULE})
    assert priced({"creatine_5g": "Mix", "magnesium_200": "Mix "}) == priced(
        {"creatine_5g": "Mix", "magnesium_200": "Mix"}
    )


def test_an_ingredient_bought_as_an_unpriced_product_is_not_free(ground_up):
    estimate = _estimates(
        ground_up,
        ["vitamin_d_2000"],
        supplying_products={"vitamin_d_2000": "Some other vitamin D"},
    )["vitamin_d_2000"]
    assert estimate["shared_product"] is None
    assert (
        estimate["sticker_annual_cost"] == CATALOG["vitamin_d_2000"].bundle_cost_share
    )
    # The row and the ranking say that this price is an estimate.
    assert estimate["price_is_estimate"]
    assert _printed(ground_up, {"vitamin_d_2000": estimate}).count("about $") >= 3
    for item_id in ("nr_300", "creatine_5g", "zone2_cardio_2x_week"):
        known = _estimates(ground_up, [item_id])
        assert not known[item_id]["price_is_estimate"], item_id
        assert "about" not in _printed(ground_up, known)


def _printed(ground_up, estimates):
    """An item as a candidate in the ranking tables, and in the stack."""
    context, _, specs, items = ground_up
    # A made-up gain: a table prints no price for a loss.
    gaining = {
        item_id: {
            **estimate,
            "status": "considering",
            "total_qaly": 0.01,
            "cost_per_qaly": round(estimate["modeled_total_cost"] / 0.01),
        }
        for item_id, estimate in estimates.items()
    }
    rankings = pgu.build_decision_rankings(list(gaining.values()))
    lines = [
        line for rows in rankings.values() for line in pgu.render_ranking_table(rows)
    ]
    for status in ("considering", "taking"):
        table = pgu.build_state_marginal_decision_table(
            [{**items[item_id], "status": status} for item_id in estimates],
            estimates,
            specs,
            context,
        )
        lines += pgu.render_state_marginal_decision_table(table)
        lines += pgu.render_current_stack_drop_table(
            [row for row in table if row["action"] == "drop"]
        )
    return "\n".join(lines)


def test_an_ingredients_row_names_its_product_and_no_price(ground_up):
    printed = _printed(ground_up, _estimates(ground_up, ["nr_300"]))
    assert f"| in {CAPSULE} | — |" in printed


def test_insurance_reaches_a_product_and_the_ranking(ground_up):
    """A plan that covers all of the capsule cuts its price and the total."""
    context, _, specs, items = ground_up
    plan = InsuranceContext(
        name="made-up plan", cost_share=0.25, denial_rate={"likely": 0.2}
    )
    access = AccessProfile(tier="generic_rx", coverage_outlook="likely")
    ratio = 0.8 * 0.25 + 0.2
    ids = ["nr_300", "boron_3"]
    cash = _estimates(ground_up, ids)

    def with_covered(item_ids):
        with pytest.MonkeyPatch.context() as patch:
            for i in item_ids:
                patch.setitem(CATALOG, i, replace(CATALOG[i], access_profile=access))
            return _estimates((replace(context, insurance=plan), *ground_up[1:]), ids)

    everything = BUNDLES["blueprint_essential_capsules"].item_ids
    paid = with_covered(everything)
    for item_id in ids:
        for key in ("annual_cost", "modeled_total_cost"):
            assert paid[item_id]["shared_product"][key] == pytest.approx(
                ratio * cash[item_id]["shared_product"][key], abs=0.01
            )
        assert pgu.format_item_cost(paid[item_id]) == f"in {CAPSULE}"
    assert _cost(ground_up, ids, paid) == pytest.approx(
        ratio * _cost(ground_up, ids, cash), abs=0.01
    )
    # One ingredient that the plan doesn't cover leaves the capsule at its price.
    partly = with_covered([i for i in everything if i != "vitamin_d_2000"])
    assert _cost(ground_up, ids, partly) == _cost(ground_up, ids, cash)


def test_an_item_the_person_does_not_take_ties_no_drop(ground_up):
    context, _, specs, items = ground_up
    ids = ["nr_300", "boron_3"]
    estimates = _estimates(ground_up, ids)
    for status, tied in (("considering", []), ("taking", ["boron_3"])):
        chosen = [{**items[i], "status": s} for i, s in zip(ids, ("taking", status))]
        rows = pgu.build_state_marginal_decision_table(
            chosen, estimates, specs, context
        )
        (drop,) = [row for row in rows if row["id"] == "nr_300"]
        assert drop["co_packaged_with"] == tied
        assert drop["separably_droppable"] is (not tied)


def test_the_items_of_an_unpriced_product_have_estimated_prices(ground_up):
    """Nobody knows how its price splits, and none of them can go on its own."""
    context, _, specs, items = ground_up
    ids = ["vitamin_d_2000", "nr_300", "creatine_5g"]
    estimates = _estimates(
        ground_up, ids, supplying_products=dict.fromkeys(ids, "Some other blend")
    )
    for item_id, estimate in estimates.items():
        assert estimate["price_is_estimate"]
        (_, line) = pgu.estimated_price_lines([estimate, {"name": "Priced"}])
        assert estimate["name"] in line and "Priced" not in line
        assert estimate["shared_product"] is None
        assert estimate["annual_cost"] == CATALOG[item_id].effective_annual_cost()
    rows = pgu.build_state_marginal_decision_table(
        [{**items[i], "status": "taking"} for i in ids], estimates, specs, context
    )
    for row in rows:
        assert row["price_is_estimate"]
        assert row["separably_droppable"] is False
        assert set(row["co_packaged_with"]) == set(ids) - {row["id"]}
        assert "only with Some other blend (2 others)" in pgu.format_drop_granularity(
            row
        )
    # Alone in it, an item with a price of its own keeps that price.
    alone = _estimates(
        ground_up, ["creatine_5g"], supplying_products={"creatine_5g": "My creatine"}
    )
    assert not alone["creatine_5g"]["price_is_estimate"]


def test_a_swap_away_from_an_estimated_price_is_an_estimate(ground_up):
    """What it saves is estimated even when the new item's price is known."""
    context, _, specs, items = ground_up
    ids = ["trazodone_50mg", "doxepin_3mg"]
    estimates = _estimates(ground_up, ids)
    old, new = ids
    for estimated in (None, old, new):
        priced = {i: {**estimates[i], "price_is_estimate": i == estimated} for i in ids}
        rows = pgu.build_state_marginal_decision_table(
            [
                {**items[old], "status": "taking"},
                {**items[new], "status": "considering"},
            ],
            priced,
            specs,
            context,
        )
        (swap,) = [row for row in rows if row["action"] == "swap"]
        assert swap["replaces"] == [old]
        assert swap["price_is_estimate"] is (estimated is not None)
        (line,) = pgu.render_state_marginal_decision_table([swap])[2:]
        cost = line.split("|")[6].strip()
        assert cost.startswith("about $") is (estimated is not None)


def test_a_ranking_by_price_puts_ingredients_last(ground_up):
    """They have no price of their own, which isn't the same as being free."""
    ids = ["nr_300", "boron_3", "creatine_5g", "trazodone_50mg"]
    rows = [
        {**estimate, "total_qaly": qaly, "cost_per_qaly": 1000 * place}
        for place, (estimate, qaly) in enumerate(
            zip(_estimates(ground_up, ids).values(), (0.01, 0.02, 0.03, 0.04))
        )
    ]
    ranked = sorted(rows, key=pgu.cost_effectiveness_sort_key)
    assert [row["id"] for row in ranked] == [
        "creatine_5g",
        "trazodone_50mg",
        "boron_3",
        "nr_300",
    ]


def test_an_item_tied_to_a_product_never_saves_its_price_alone(ground_up):
    """What the labels say and what the state charges are one record."""
    context, _, specs, items = ground_up
    ids = [*CAPSULE_IDS, "caakg_2000", "creatine_5g", "trazodone_50mg"]
    estimates = _estimates(ground_up, ids)
    rows = pgu.build_state_marginal_decision_table(
        [{**items[i], "status": "taking"} for i in ids], estimates, specs, context
    )
    by_id = {row["id"]: row for row in rows}
    assert not by_id["nr_300"]["separably_droppable"]
    assert by_id["nr_300"]["supplying_product"] == CAPSULE
    # A free ingredient's row still has the price of what has to be bought.
    assert by_id["nr_300"]["sticker_annual_cost"] == 0.0
    assert by_id["nr_300"]["shared_product"]["annual_cost"] == 596
    assert by_id["creatine_5g"]["separably_droppable"]
    whole = _cost(ground_up, ids, estimates)
    for item_id, row in by_id.items():
        rest = [i for i in ids if i != item_id]
        assert -row["delta_cost"] == pytest.approx(
            whole - _cost(ground_up, rest, estimates), abs=0.01
        )


def test_the_standalone_column_is_the_item_on_its_own(ground_up):
    """It pays for the whole capsule and reads the unrounded gain."""
    context, _, specs, items = ground_up
    ids = ["nr_300", "vitamin_d_2000", "glycine_2g"]
    estimates = _estimates(ground_up, ids)
    for row in pgu.build_state_marginal_decision_table(
        [{**items[i], "status": "taking"} for i in ids], estimates, specs, context
    ):
        alone = pgu.evaluate_protocol_state([row["id"]], estimates, specs, context)
        qaly = float(alone["_draws"].mean())
        cost = _cost(ground_up, [row["id"]], estimates)
        assert cost > 0.0
        assert (
            row["standalone_cost_per_qaly"],
            row["standalone_cost_label"],
        ) == pgu.value_of_keeping(qaly, cost)


def test_both_cost_columns_show_the_same_price_for_the_same_purchase(ground_up):
    """One column was a difference of rounded totals, so they could be $1 apart."""
    context, _, specs, items = ground_up
    ids = [i for i in items if i in specs][:40]
    estimates = _estimates(ground_up, ids)
    shared = pgu.co_packaged_item_ids(ids, estimates)
    rows = pgu.build_state_marginal_decision_table(
        [{**items[i], "status": "taking"} for i in ids], estimates, specs, context
    )
    bought_alone = [row for row in rows if row["id"] not in shared]
    assert len(bought_alone) > 10
    for row in bought_alone:
        assert row["continue_in_stack_cost"] == row["standalone_total_cost"], row["id"]


def test_the_optimizer_moves_a_whole_product_at_once(ground_up):
    """No single ingredient pays for the capsule, or saves it by going."""
    context, _, specs, items = ground_up
    # Two of the capsule's ingredients, each given a small sure benefit here, and
    # a third given a harm, so the test is about the moves and not about what the
    # data say they are worth.
    pair, harmful = ["boron_3", "nr_300"], "luteolin_100"
    hazards = {**dict.fromkeys(pair, 0.98), harmful: 1.05}
    specs = {
        **specs,
        **{
            i: replace(specs[i], observed_hr=hazard, log_sd=0.01, qol_annual=0.0)
            for i, hazard in hazards.items()
        },
    }
    ground_up = (context, ground_up[1], specs, items)
    everything = _estimates(ground_up, hazards)

    def value(ids):
        state = pgu.evaluate_protocol_state(list(ids), everything, specs, context)
        return pgu.protocol_state_qaly(state)

    alone = max(value([i]) for i in pair)
    together = value(pair)
    assert 0 < alone < together
    cost = _cost(ground_up, pair, everything)
    for estimate in everything.values():
        # One price however long each is taken, so only the capsule matters.
        product = {**estimate["shared_product"], "modeled_total_cost": cost}
        estimate["shared_product"] = product

    def states(ids, status, wtp):
        chosen = [{**items[i], "status": status} for i in ids]
        estimates = {i: everything[i] for i in ids}
        result = pgu.optimize_protocol_state(chosen, estimates, specs, context, wtp=wtp)
        return set(result["recommended_state"]["item_ids"])

    # At this price per QALY neither ingredient is worth the capsule alone.
    between = cost / ((alone + together) / 2)
    assert alone * between < cost < together * between
    for status in ("considering", "taking"):
        assert states(pair, status, between) == set(pair)
        assert states(pair, status, 1.0) == set()
    # With the harmful one too, the capsule isn't worth its price. It is left out.
    assert value(hazards) * between < cost
    assert states(hazards, "considering", between) == set(pair)


def test_the_optimizer_buys_part_of_a_product_for_fewer_years(ground_up):
    """Two items are worth ten years of the capsule. Two more aren't worth fifteen."""
    context, _, specs, items = ground_up
    short, longer = ["nr_300", "fisetin_100"], ["boron_3", "vitamin_d_2000"]
    hazards = {**dict.fromkeys(short, 0.98), **dict.fromkeys(longer, 0.998)}
    specs = {
        **specs,
        **{
            i: replace(specs[i], observed_hr=hazard, log_sd=0.001, qol_annual=0.0)
            for i, hazard in hazards.items()
        },
    }
    ground_up = (context, ground_up[1], specs, items)
    estimates = _estimates(ground_up, hazards)
    assert all(estimate["total_qaly"] > 0 for estimate in estimates.values())

    def value(ids):
        state = pgu.evaluate_protocol_state(list(ids), estimates, specs, context)
        return pgu.protocol_state_qaly(state)

    ten, fifteen = (
        _cost(ground_up, ids, estimates) for ids in (short, [*short, *longer])
    )
    wtp = 1.05 * ten / value(short)
    assert max(value([i]) for i in hazards) * wtp < ten < fifteen
    assert value(hazards) * wtp < fifteen
    for status in ("considering", "taking"):
        chosen = [{**items[i], "status": status} for i in hazards]
        best = pgu.optimize_protocol_state(chosen, estimates, specs, context, wtp=wtp)
        assert set(best["recommended_state"]["item_ids"]) == set(short), status


@given(
    items=st.dictionaries(
        st.sampled_from("abcdef"),
        st.tuples(st.integers(-3, 9), st.sampled_from([5, 10, 12])),
        min_size=1,
    ),
    held=st.sets(st.sampled_from("abcdef")),
)
# The product gets cheaper only when both b and c go.
@example(items={"a": (9, 5), "b": (3, 12), "c": (3, 12)}, held={"a", "b", "c"})
@settings(max_examples=300, deadline=None)
def test_no_better_part_of_a_product_is_left(items, held):
    """Each item has a gain, and a price of the product for the years it's taken."""
    costs = {i: cost for i, (_, cost) in items.items()}
    worth_adding = {i for i, (gain, _) in items.items() if gain > 0}

    def net(ids):
        paid = max((costs[i] for i in ids), default=0)
        return sum(items[i][0] for i in ids) - paid

    state = sorted(held & set(items))
    while True:
        best = max(
            pgu.protocol_optimizer_neighbors(
                state, sorted(items), {}, {"Capsule": costs}, worth_adding
            ),
            key=net,
        )
        if net(best) <= net(state):
            break
        state = best
    every_set = chain.from_iterable(
        combinations(items, size) for size in range(len(items) + 1)
    )
    assert net(state) == max(map(net, every_set))


def test_whole_product_moves_keep_one_item_per_group():
    neighbors = pgu.protocol_optimizer_neighbors(
        ["a", "x"],
        ["a", "b", "c", "d", "e", "x"],
        {"x": "group", "d": "group"},
        products={"Capsule": dict.fromkeys("abcde", 5.0), "Bottle": {"x": 1.0}},
        worth_adding={"b", "d", "e"},
    )
    assert ["x"] in neighbors
    # The capsule's items come together, beside x or in its place.
    assert ["a", "x", "b", "e"] in neighbors
    assert ["a", "b", "d", "e"] in neighbors
    assert not any({"b", "c"} <= set(state) for state in neighbors)
    assert not any({"x", "d"} <= set(state) for state in neighbors)


def test_a_product_trade_brings_one_item_and_makes_room_for_it():
    groups = {"x": "group", "c": "group"}
    products = {"Capsule": {"a": 5.0, "b": 5.0}, "Bottle": {"d": 1.0}}
    trades = pgu.protocol_product_trades(
        ["a", "x"], ["a", "b", "c", "d", "e", "x"], groups, products, set("abcd")
    )
    # Not b, which needs the capsule too, nor e, which isn't worth adding.
    assert sorted(map(sorted, trades)) == [["c"], ["d", "x"]]


def _made_up(gain, price, product=None):
    """An estimate with a sure gain, and a price of its own or of its product."""
    return {
        "name": "made up",
        "total_qaly": gain,
        "modeled_total_cost": 0.0 if product else price,
        "shared_product": product and {"name": product, "modeled_total_cost": price},
        "_risk_person": pgu.resolved_context(None, {}).person,
        "_latent_total_draws": np.full(pgu.N_SIMULATIONS, gain),
    }


@pytest.mark.parametrize(
    "taking, considering, best",
    [
        # NR in a capsule, or in a cheaper bottle of its own. The two overlap.
        (
            {"nr_300": (8.0, 7.0, "Capsule")},
            {"nr_300_unbundled": (8.0, 3.0)},
            {"nr_300_unbundled"},
        ),
        # Trazodone and doxepin exclude each other. Melatonin needs the capsule too.
        (
            {
                "trazodone_50mg": (8.0, 7.0, "Capsule"),
                "melatonin_300mcg": (1.0, 7.0, "Capsule"),
            },
            {"doxepin_3mg": (8.0, 2.0)},
            {"doxepin_3mg"},
        ),
        (
            {"doxepin_3mg": (5.0, 2.0)},
            {
                "trazodone_50mg": (8.0, 7.0, "Capsule"),
                "melatonin_300mcg": (4.0, 7.0, "Capsule"),
            },
            {"trazodone_50mg", "melatonin_300mcg"},
        ),
    ],
)
def test_the_optimizer_trades_a_product_in_one_step(taking, considering, best):
    """At $1 per QALY. Half of each trade pays for both, or loses what it gives up."""
    result = pgu.optimize_protocol_state(
        [{"id": i, "status": "taking"} for i in taking]
        + [{"id": i, "status": "considering"} for i in considering],
        {i: _made_up(*values) for i, values in {**taking, **considering}.items()},
        {},
        pgu.resolved_context(None, {}),
        wtp=1.0,
    )
    assert set(result["recommended_state"]["item_ids"]) == best


def test_the_optimizer_counts_a_gain_too_small_to_print():
    """Two ingredients are worth the $100 capsule together, and neither is alone."""
    gains = {"nr_300": 0.00048, "vitamin_d_2000": 0.00004}
    result = pgu.optimize_protocol_state(
        [{"id": i, "status": "considering"} for i in gains],
        {
            i: {**_made_up(gain, 100.0, "Capsule"), "total_qaly": round(gain, 4)}
            for i, gain in gains.items()
        },
        {},
        pgu.resolved_context(None, {}),
        wtp=200_000,
    )
    assert set(result["recommended_state"]["item_ids"]) == set(gains)


def test_the_optimizer_takes_as_many_steps_as_it_needs():
    """Fifty items without an effect, each with a price of its own."""
    ids = [
        item_id
        for item_id, entry in CATALOG.items()
        if not entry.exclusive_group and not entry.harm_effects
    ][:50]
    result = pgu.optimize_protocol_state(
        [{"id": i, "status": "taking"} for i in ids],
        {i: _made_up(0.0, 1.0) for i in ids},
        {},
        pgu.resolved_context(None, {}),
        wtp=1.0,
    )
    assert result["recommended_state"]["item_ids"] == []
    assert [step["step"] for step in result["path"]] == list(range(1, 51))


def test_the_optimizer_takes_unrelated_changes_in_steps_of_their_own():
    """A capsule that isn't worth its price, and a bottle of something else that is."""
    result = pgu.optimize_protocol_state(
        [
            {"id": "nr_300", "status": "taking"},
            {"id": "magnesium_200", "status": "considering"},
        ],
        {
            "nr_300": _made_up(1.0, 7.0, "Capsule"),
            "magnesium_200": _made_up(8.0, 3.0),
        },
        {},
        pgu.resolved_context(None, {}),
        wtp=1.0,
    )
    actions = [step["actions"] for step in result["path"]]
    assert [(taken["add"], taken["drop"]) for taken in actions] == [
        ([], ["nr_300"]),
        (["magnesium_200"], []),
    ]


def test_a_price_on_the_overlay_replaces_the_product(ground_up):
    """A bundled item given a price of its own is bought on its own."""
    spec = ground_up[2]["nr_300"]
    for price in (0.0, 25.0):
        entry = pgu.apply_spec_to_catalog_entry(
            CATALOG["nr_300"], spec, annual_cost=price
        )
        assert entry.effective_annual_cost() == price
        assert entry.shared_product() is None


def test_no_item_is_bought_for_the_catalogs_default_of_40_years(ground_up):
    """A product is paid for as long as its longest item, effect or no effect."""
    _, _, specs, items = ground_up
    years = {i: pgu.resolve_stack_spec(specs[i], CATALOG[i]).qol_years for i in items}
    assert max(years.values()) == 20
    # Creatine and three others are in the mix too, but they are bought on their own.
    product = BUNDLES["blueprint_longevity_mix"]
    mix = [i for i in years if CATALOG[i].shared_product() == product]
    assert len(mix) == 7
    assert {years[i] for i in mix} == {10}


def test_a_plan_pays_for_the_part_it_covers_of_an_unpriced_product(ground_up):
    context, baseline, specs, items = ground_up
    pair = ["trazodone_50mg", "melatonin_300mcg"]
    plan = InsuranceContext(name="made-up", cost_share=0.0, denial_rate={"likely": 0.0})
    estimates = _estimates(
        (replace(context, insurance=plan), baseline, specs, items),
        pair,
        supplying_products=dict.fromkeys(pair, "Compounded capsule"),
    )
    assert [estimates[i]["annual_cost"] for i in pair] == [
        0.0,
        CATALOG["melatonin_300mcg"].annual_cost,
    ]


def test_the_report_gives_each_shared_products_price_once(ground_up):
    context, _, specs, _ = ground_up
    ids = [*CAPSULE_IDS[:3], "vitamin_k2"]
    state = pgu.evaluate_protocol_state(ids, _estimates(ground_up, ids), specs, context)
    (_, line) = pgu.shared_product_lines(state)
    assert len(state["shared_product_costs"]) == 2
    for name, cost in state["shared_product_costs"].items():
        assert line.count(name) == 1
        assert f"{name} ${cost:,.0f}" in line
    alone = pgu.evaluate_protocol_state(
        ["creatine_5g"], _estimates(ground_up, ["creatine_5g"]), specs, context
    )
    assert pgu.shared_product_lines(alone) == []


def test_gains_too_small_to_print_still_count(ground_up):
    """Each prints as 0.0000. Together they can be worth the capsule."""
    context, baseline, specs, items = ground_up
    pair = ["boron_3", "nr_300"]
    tiny = {
        i: replace(specs[i], observed_hr=0.9999, log_sd=1e-6, qol_annual=0.0)
        for i in pair
    }
    specs = {**specs, **tiny}
    estimates = _estimates((context, baseline, specs, items), pair)
    assert [estimates[i]["total_qaly"] for i in pair] == [0.0, 0.0]
    chosen = [{**items[i], "status": "considering"} for i in pair]
    for row in pgu.build_state_marginal_decision_table(
        chosen, estimates, specs, context
    ):
        assert (row["delta_qaly"], row["cost_label"]) == (0.0, "priced")
    # At this price per QALY the smallest gain is worth the capsule.
    best = pgu.optimize_protocol_state(chosen, estimates, specs, context, wtp=1e12)
    assert sorted(best["recommended_state"]["item_ids"]) == pair


def test_the_optimizer_table_marks_an_estimated_price(ground_up):
    context, _, specs, items = ground_up
    ids = ["trazodone_50mg", "creatine_5g"]
    estimates = _estimates(ground_up, ids)
    chosen = [{**items[i], "status": "taking"} for i in ids]
    for estimated in (None, *ids):
        priced = {i: {**estimates[i], "price_is_estimate": i == estimated} for i in ids}
        # At $1 a QALY nothing is worth its price, so both go.
        best = pgu.optimize_protocol_state(chosen, priced, specs, context, wtp=1.0)
        assert best["recommended_state"]["item_ids"] == []
        assert best["price_is_estimate"] is (estimated is not None)
        table = "\n".join(pgu.render_protocol_optimizer_table({"net_benefit": best}))
        assert table.count("about $") == (2 if estimated else 0)


def test_the_optimizer_marks_what_it_adds_at_an_estimated_price(ground_up):
    context, _, specs, items = ground_up
    ids = ["strength_maintenance", "zone2_cardio_2x_week"]
    estimates = _estimates(ground_up, ids)
    chosen = [{**items[i], "status": "considering"} for i in ids]
    for estimated in (None, *ids):
        priced = {i: {**estimates[i], "price_is_estimate": i == estimated} for i in ids}
        best = pgu.optimize_protocol_state(
            chosen, priced, specs, context, objective="qaly"
        )
        assert sorted(best["actions_from_current"]["add"]) == ids
        assert best["price_is_estimate"] is (estimated is not None)


def test_the_sleep_search_names_products_and_marks_estimates(ground_up):
    """Its own row has no price for an item that comes in a product."""
    context, _, specs, items = ground_up
    mixed, estimated = ids = ["l_theanine_200", "trazodone_50mg"]
    estimates = _estimates(ground_up, ids)
    estimates[estimated]["price_is_estimate"] = True
    chosen = [{**items[i], "status": "taking", "time_of_day": "bedtime"} for i in ids]

    def search(**options):
        return optimize_sleep_stack(chosen, estimates, specs, context, **options)

    result = search()
    rows = {row["id"]: row for row in result["universe"]}
    assert rows.keys() == set(ids)
    assert rows[mixed]["modeled_total_cost"] == 0.0
    assert rows[mixed]["shared_product"]["name"] == "Blueprint Longevity Mix"
    assert rows[estimated]["shared_product"] is None
    assert result["current_state"]["state_cost"] == pytest.approx(
        rows[mixed]["shared_product"]["modeled_total_cost"]
        + rows[estimated]["modeled_total_cost"],
        abs=0.01,
    )
    # A row of the result is a copy.
    rows[mixed]["shared_product"]["modeled_total_cost"] = 1.0
    assert estimates[mixed]["shared_product"]["modeled_total_cost"] > 1.0
    best = next(iter(result["net_benefit"].values()))
    for row in best["single_flip_neighbours"]:
        assert row["price_is_estimate"] is (row["id"] == estimated)
    for row in best["top"]:
        assert row["price_is_estimate"] is (estimated not in row["item_ids"])
    # At $1 a QALY neither is worth its price, and one of the two is an estimate.
    cheap = search(wtps=(1,))
    (block,) = cheap["net_benefit"].values()
    delta = block["delta_vs_current"]
    assert set(delta["actions"]["drop"]) == set(ids) and delta["price_is_estimate"]
    (line,) = [
        line
        for line in render_sleep_stack_markdown(cheap)
        if line.startswith("| $1/QALY |")
    ]
    assert "| about -$" in line and "| about $" in line
    # A price from the caller is the whole price, and no estimate.
    own = search(cost_overrides=dict.fromkeys(ids, 50.0))
    for row in own["universe"]:
        assert (row["modeled_total_cost"], row["shared_product"]) == (50.0, None)
    assert "about " not in "\n".join(render_sleep_stack_markdown(own))


# --- the public path --------------------------------------------------------


def _public(stack, **options):
    profile = Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
    )
    config = AnalysisConfig(profile=profile, n_simulations=200, random_state=3)
    return analyze(config, current_stack=stack, **options)


def test_the_public_stack_pays_for_a_product_once():
    price = BUNDLES["blueprint_essential_capsules"].annual_cost
    own = CATALOG["creatine_5g"].annual_cost
    for stack, expected in (
        (["nr_300"], price),
        (CAPSULE_IDS, price),
        ([*CAPSULE_IDS, "creatine_5g"], price + own),
        (["creatine_5g"], own),
        ([], 0.0),
    ):
        entries = {item_id: CATALOG[item_id] for item_id in stack}
        result = _public(stack, catalog_entries=entries)
        assert result.total_annual_cost == pytest.approx(expected), stack


def test_public_rows_show_a_share_or_a_price_never_both():
    rows = _public([]).item_results_by_id
    for item_id, row in rows.items():
        entry = CATALOG[item_id]
        own, share = entry.annual_cost, entry.bundle_cost_share
        assert row["effective_annual_cost"] == pytest.approx(own or share), item_id
        assert (row["shared_product"] is None) == (own > 0 or not share), item_id


def _config(**changes):
    profile = Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
    )
    options = {"n_simulations": 200, "random_state": 3, **changes}
    return AnalysisConfig(profile=profile, **options)


@pytest.mark.parametrize(
    "stack, buys_the_capsule",
    [
        ([], True),
        (["vitamin_k2", "creatine_5g"], True),
        (["nr_300"], True),
        (["boron_3"], False),
        (["nr_300", "boron_3"], False),
    ],
)
def test_a_decision_costs_what_it_adds_to_the_stack(stack, buys_the_capsule):
    """ADD NR was DO IT at an eleventh of the price anyone could buy it for."""
    config = _config()
    add, drop = (
        analyze(
            config,
            current_stack=stack,
            decisions=[Decision(kind, "nr_300", "NR")],
            catalog_entries={i: CATALOG[i] for i in {*stack, "nr_300"}},
        ).decisions[0]
        for kind in ("add", "drop")
    )
    if not stack:
        alone = evaluate_decisions([Decision("add", "nr_300", "NR")], config)
        assert alone == [add]
    capsule = BUNDLES["blueprint_essential_capsules"].annual_cost
    assert add["annual_cost"] == (capsule if buys_the_capsule else 0.0)
    if buys_the_capsule:
        assert add["total_cost"] > 10 * capsule
        assert add["verdict"] == "SKIP"
        assert drop["verdict"] == "DO IT"
    else:
        # The capsule is bought for a slightly longer life, and no more a year.
        assert 0.0 <= add["total_cost"] < capsule / 10
        assert drop["verdict"] != "DO IT"
    assert add["net_value"] == pytest.approx(
        add["total_qaly"] * config.wtp - add["total_cost"]
    )
    assert add["total_cost"] > 0.0 and add["total_qaly"] > 0.0
    assert add["cost_per_qaly"] == add["total_cost"] / add["total_qaly"]
    for key in ("annual_cost", "total_cost", "net_value", "total_qaly"):
        assert drop[key] == -add[key]


def test_a_decision_and_a_stack_pay_the_same_for_the_same_change():
    """Over every item: ADD costs C(stack with it) - C(stack without it)."""
    config = _config(n_simulations=16)
    stack = ["boron_3", "vitamin_k2", "creatine_5g"]
    ids = sorted({i for b in BUNDLES.values() for i in b.item_ids} | {"trazodone_50mg"})
    rows = {
        row["id"]: row
        for row in simulate_catalog(
            config.profile,
            n_simulations=16,
            random_state=3,
            catalog_entries={i: CATALOG[i] for i in ids},
        )
    }
    priced = analyze(
        config,
        current_stack=stack,
        decisions=[Decision("add", i, i) for i in ids],
        catalog_entries={i: CATALOG[i] for i in stack},
    ).decisions
    assert len(priced) == len(ids)
    for row in priced:
        rest = [i for i in stack if i != row["item_id"]]
        for key, column in (
            ("annual_cost", "effective_annual_cost"),
            ("total_cost", "total_cost"),
        ):
            whole = purchase_cost([*rest, row["item_id"]], rows, column)
            assert row[key] == pytest.approx(
                whole - purchase_cost(rest, rows, column), abs=1e-6
            ), row["item_id"]


def test_a_decision_uses_the_prices_the_stack_was_analyzed_at():
    """Boron bought on its own does not pay for the capsule NR comes in."""
    capsule = BUNDLES["blueprint_essential_capsules"].annual_cost
    for boron, nr_costs in (
        (CATALOG["boron_3"], 0.0),
        (replace(CATALOG["boron_3"], annual_cost=20.0), capsule),
    ):
        result = analyze(
            _config(n_simulations=16),
            current_stack=["boron_3"],
            decisions=[Decision("add", "nr_300", "NR")],
            catalog_entries={"boron_3": boron},
        )
        assert result.decisions[0]["annual_cost"] == nr_costs


def test_a_drop_saves_what_the_stack_was_analyzed_at():
    """Not the shipped price, which this stack never paid."""
    entries = {"nr_300": replace(CATALOG["nr_300"], annual_cost=25.0)}
    result = analyze(
        _config(n_simulations=16),
        current_stack=["nr_300"],
        decisions=[Decision("drop", "nr_300", "NR")],
        catalog_entries=entries,
    )
    (drop,) = result.decisions
    assert drop["annual_cost"] == -25.0 == -result.current_stack_annual_cost
    assert drop["total_cost"] == -result.item_results_by_id["nr_300"]["total_cost"]


def test_a_decision_uses_the_callers_own_prices():
    """And an override of the item's price wins over both."""
    ids = ["creatine_5g", "glycine_2g"]

    def decide(stack=ids[:1], kind="add", **override):
        (row,) = analyze(
            _config(n_simulations=16),
            current_stack=stack,
            decisions=[Decision(kind, ids[1], "Glycine", **override)],
            catalog_entries={i: CATALOG[i] for i in ids},
            marginal_cost_value_fn=lambda selected, item: 100.0 * (1 + len(selected)),
            total_annual_cost_fn=lambda items: 7.0 * len(items) ** 2,
        ).decisions
        return row

    row = decide()
    assert (row["annual_cost"], row["total_cost"]) == (21.0, 200.0)
    assert decide(override_cost=3.0)["annual_cost"] == 3.0
    held = decide(ids, "drop")
    assert (held["annual_cost"], held["total_cost"]) == (-21.0, -200.0)


def _each_worth_two_thirds_of_the_capsule(pair):
    """Items with a made-up value: about 0.045 QALYs, where the capsule costs 0.067."""
    return {
        item_id: replace(
            CATALOG[item_id],
            hr_observed=1.0,
            has_direct_mortality_effect=False,
            qol_annual=0.0031,
            evidence_quality="moderate",
        )
        for item_id in pair
    }


def test_the_portfolio_buys_a_product_no_single_item_pays_for():
    """Vitamin D and NR each lose alone at the capsule's price."""
    pair = ["vitamin_d_2000", "nr_300"]
    entries = _each_worth_two_thirds_of_the_capsule(pair)
    for item_id in pair:
        alone = analyze(_config(), catalog_entries={item_id: entries[item_id]})
        assert alone.selected_ids == []
    result = analyze(_config(), catalog_entries=entries)
    (step,) = result.portfolio
    assert sorted(step["added_interventions"]) == sorted(pair)
    assert step["marginal_net_value"] > 0
    assert (
        result.total_annual_cost == BUNDLES["blueprint_essential_capsules"].annual_cost
    )
    (advice,) = result.bundle_recommendations
    assert advice["worth_it"] and advice["n_selected"] == 2
    assert advice["net_value"] == pytest.approx(step["marginal_net_value"])
    report = format_full_report(result)
    assert "STOPPED at 2 items" in report
    # The cost and the days beside it are those of the whole stack.
    more = analyze(
        _config(),
        current_stack=["creatine_5g"],
        catalog_entries={**entries, "creatine_5g": CATALOG["creatine_5g"]},
    )
    assert sorted(more.selected_ids) == sorted(["creatine_5g", *pair])
    assert "STOPPED at 3 items" in format_full_report(more)
    (line,) = [line for line in report.splitlines() if line.startswith("   1. ")]
    assert " + ".join(step["added_interventions"]) in line
    names = {item_id: CATALOG[item_id].name for item_id in pair}
    (row,) = serialize_ranked_steps(result.portfolio, item_name_by_id=names)
    assert row["ids"] == step["added_interventions"]
    assert row["name"] == " + ".join(names[i] for i in row["ids"])


def test_the_portfolio_leaves_a_product_that_its_items_do_not_pay_for():
    """Today's vitamin D and NR are worth less than the capsule, together too."""
    entries = {item_id: CATALOG[item_id] for item_id in ("vitamin_d_2000", "nr_300")}
    result = analyze(_config(), catalog_entries=entries)
    rows = result.item_results_by_id
    assert all(rows[item_id]["total_qaly"] > 0 for item_id in entries)
    assert result.selected_ids == [] and result.total_annual_cost == 0
    assert result.bundle_recommendations == []


def test_a_decision_counts_no_purchase_that_is_only_advised():
    """The portfolio advises the capsule, and the person doesn't have it yet."""
    pair = ["vitamin_d_2000", "nr_300"]
    result = analyze(
        _config(),
        decisions=[Decision("add", "nr_300", "NR")],
        catalog_entries=_each_worth_two_thirds_of_the_capsule(pair),
    )
    assert sorted(result.selected_ids) == sorted(pair)
    (add,) = result.decisions
    capsule = BUNDLES["blueprint_essential_capsules"].annual_cost
    assert (add["annual_cost"], add["verdict"]) == (capsule, "SKIP")


@pytest.mark.parametrize("wtp", [50_000, 250_000])
@pytest.mark.parametrize("stack", [[], ["vitamin_d_2000", "creatine_5g"]])
def test_bundle_advice_is_the_value_the_stack_gives_the_product(wtp, stack):
    """It used 40 undiscounted years of price, so it disagreed with the portfolio."""
    ids = [*CAPSULE_IDS, "vitamin_k2", "creatine_5g", "glycine_2g"]
    entries = {item_id: CATALOG[item_id] for item_id in ids}
    result = analyze(_config(wtp=wtp), current_stack=stack, catalog_entries=entries)
    rows = result.item_results_by_id
    supplied = defaultdict(list)
    for item_id in result.selected_ids:
        if product := rows[item_id]["shared_product"]:
            supplied[product["name"]].append(item_id)
    advice = {row["bundle_name"]: row for row in result.bundle_recommendations}
    assert advice.keys() == supplied.keys()
    for name, row in advice.items():
        # creatine and glycine have prices of their own: no product supplies them.
        assert sorted(row["selected_items"]) == sorted(supplied[name])
        rest = [i for i in result.selected_ids if i not in supplied[name]]
        without = analyze(
            _config(wtp=wtp),
            current_stack=rest,
            catalog_entries={i: entries[i] for i in rest},
        )
        assert row["combined_value"] == pytest.approx(
            (result.total_qaly - without.current_stack_total_qaly) * wtp
        )
        assert row["total_cost"] == pytest.approx(
            purchase_cost(result.selected_ids, rows, "total_cost")
            - purchase_cost(rest, rows, "total_cost")
        )
        assert row["worth_it"] is (row["net_value"] > 0)
        assert row["annual_cost"] == pytest.approx(
            purchase_cost(result.selected_ids, rows, "effective_annual_cost")
            - purchase_cost(rest, rows, "effective_annual_cost")
        )


def test_bundle_advice_uses_the_callers_yearly_price():
    result = analyze(
        _config(n_simulations=16),
        current_stack=["nr_300"],
        catalog_entries={"nr_300": CATALOG["nr_300"]},
        marginal_cost_value_fn=lambda held, i: 0.0 if held else 7000.0,
        total_annual_cost_fn=lambda held: 300.0 if held else 0.0,
    )
    (advice,) = result.bundle_recommendations
    assert (advice["annual_cost"], advice["total_cost"]) == (300.0, 7000.0)


@pytest.mark.parametrize("name", ["marginal_cost_value_fn", "total_annual_cost_fn"])
def test_one_price_function_needs_the_other(name):
    """One alone would set a yearly and a lifetime cost at different prices."""
    with pytest.raises(ValueError, match="go together"):
        analyze(_config(n_simulations=16), **{name: lambda *_: 0.0})


def test_bundle_advice_names_what_the_product_supplies():
    """Creatine is also in the mix, but this stack buys it on its own."""
    ids = ["creatine_5g", "caakg_2000"]
    result = analyze(
        _config(n_simulations=16),
        current_stack=ids,
        catalog_entries={i: CATALOG[i] for i in ids},
    )
    report = format_full_report(result)
    assert "    Supplies caakg_2000\n" in report
    assert "Not weighed: its other 10 ingredients in the catalog" in report
    (row,) = result.bundle_recommendations
    mix = result.item_results_by_id["caakg_2000"]["shared_product"]
    assert row["bundle_name"] == mix["name"]
    assert row["annual_cost"] == pytest.approx(BUNDLES[row["bundle_id"]].annual_cost)
    assert row["total_cost"] == pytest.approx(mix["total_cost"])
    text = format_bundle_recommendations([{**row, "n_selected": row["n_total"] - 1}])
    assert "its other 1 ingredient in the catalog" in text
    # A custom list can have more items in a product than the catalog knows.
    text = format_bundle_recommendations([{**row, "n_selected": row["n_total"] + 2}])
    assert "Not weighed" not in text


def test_only_a_row_priced_at_its_share_carries_the_star():
    ids = ["nr_300", "creatine_5g"]  # creatine is in a mix and is sold on its own
    result = analyze(
        _config(n_simulations=16), catalog_entries={i: CATALOG[i] for i in ids}
    )
    lines = format_item_table(result.item_results).splitlines()
    for item_id, starred in zip(ids, (True, False)):
        (line,) = [line for line in lines if CATALOG[item_id].name in line]
        assert line.endswith(" *") is starred


def test_an_item_priced_by_a_product_nobody_lists_shows_that_price():
    entry = replace(CATALOG["nr_300"], bundle_id="my_capsule", bundle_cost_share=100.0)
    result = analyze(_config(n_simulations=16), catalog_entries={"nr_300": entry})
    (line,) = [
        line
        for line in format_item_table(result.item_results).splitlines()
        if entry.name in line
    ]
    assert "$   100 " in line


def test_the_item_table_shows_the_price_the_gross_value_counts():
    row, _ = simulate_catalog_entry(
        CATALOG["creatine_5g"],
        _config().profile,
        n_simulations=16,
        annual_cost_override=25.0,
    )
    (line,) = [i for i in format_item_table([row]).splitlines() if row["name"] in i]
    assert "$    25 " in line


@given(
    ids=st.lists(
        st.sampled_from([*CAPSULE_IDS, "creatine_5g", "caakg_2000"]), unique=True
    ),
    seed=st.randoms(use_true_random=False),
)
@settings(max_examples=60, deadline=None)
def test_marginal_costs_add_up_to_the_purchase_in_any_order(ids, seed):
    rows = {
        item_id: {
            "total_cost": float(CATALOG[item_id].annual_cost),
            "shared_product": product
            and {"name": product.name, "total_cost": product.annual_cost * years},
        }
        for years, item_id in enumerate(ids, start=1)
        for product in [CATALOG[item_id].shared_product()]
    }
    seed.shuffle(ids)
    steps = [
        marginal_purchase_cost(ids[:n], item_id, rows, "total_cost")
        for n, item_id in enumerate(ids)
    ]
    assert all(step >= 0.0 for step in steps)
    assert sum(steps) == pytest.approx(purchase_cost(ids, rows, "total_cost"))


def test_the_sleep_search_prices_products_like_the_full_state(ground_up):
    context, _, specs, _ = ground_up
    # The capsule is needed for longer for vitamin D than for NR.
    ids = ["nr_300", "vitamin_d_2000", "caakg_2000", "trazodone_50mg"]
    estimates = _estimates(ground_up, ids)
    assert _cost(ground_up, ids[:1], estimates) < _cost(ground_up, ids[1:2], estimates)
    for base in ([], ids[:1], ids[1:2], ids[:2], ids[1::-1]):
        universe = [i for i in ids if i not in base]
        evaluator = SleepStackEvaluator(base, universe, estimates, specs, context)
        places = range(len(universe))
        for subset in chain.from_iterable(
            combinations(places, n) for n in range(len(universe) + 1)
        ):
            assert evaluator.total_cost(subset) == pytest.approx(
                _cost(ground_up, evaluator.state_ids(subset), estimates)
            )


def _public_list_with(pair, tmp_path, held=()):
    """The site's answer if its public list also had these items.

    The ranking works a step's price out apart from the prices shown, so check that
    the two agree.
    """
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps(
            {
                "items": {i: {"public_lane": "consumer_public"} for i in pair},
                # The shipped list leaves vitamin D out.
                "excluded_reasons": dict.fromkeys(pair),
            }
        )
    )
    response = build_frontier_response_with_policy(
        {
            "profile": {
                "age": 40,
                "sex": "male",
                "weight_kg": 80,
                "height_cm": 178,
                "smoker": False,
                "has_diabetes": False,
                "has_hypertension": False,
                "activity_level": "light",
            },
            "current_stack_ids": list(held),
            "n_simulations": 64,
        },
        public_policy=load_public_policy_override(path),
    )
    for step in response["frontier"]:
        gain, ratio = step["marginal_qaly"], step["marginal_cost_per_qaly"]
        # The gain has four decimals, the ratio none, and the price two.
        rounding = 0.00005 * ratio + 0.5 * (gain + 0.00005) + 0.02
        assert abs(ratio * gain - step["marginal_cost_value"]) <= rounding
    return response


def test_a_public_list_counts_a_capsule_the_person_has_as_paid(tmp_path):
    pair = {"nr_300", "vitamin_d_2000"}
    response = _public_list_with(pair, tmp_path, held=["nr_300"])
    (share,) = [i["total_cost"] for i in response["items"] if i["id"] == "nr_300"]
    capsule = share * 596 / CATALOG["nr_300"].bundle_cost_share
    first, *_ = response["frontier"]
    # A free item comes first. It adds nothing to a stack that costs the capsule.
    assert CATALOG[first["added_intervention"]].annual_cost == 0
    assert first["marginal_cost_value"] == 0.0
    assert first["total_cost_value"] == pytest.approx(capsule, abs=1.0)
    steps = {step["added_intervention"]: step for step in response["frontier"]}
    assert 0.0 <= steps["vitamin_d_2000"]["marginal_cost_value"] < 596 / 10


def test_a_public_list_pays_for_a_product_once(tmp_path):
    """No shipped public item comes only in a product. Another list could have some."""
    pair = {"nr_300", "vitamin_d_2000"}
    response = _public_list_with(pair, tmp_path)
    last = response["frontier"][-1]
    chosen = set(last["selected_interventions"])
    assert pair <= chosen
    own = sum(CATALOG[i].annual_cost for i in chosen - pair)
    assert last["total_annual_cost"] == pytest.approx(own + 596, abs=0.01)
    steps = {step["added_intervention"]: step for step in response["frontier"]}
    first, second = sorted(steps[i]["marginal_cost_value"] for i in pair)[::-1]
    # The second one pays at most for the few days longer that the person lives.
    assert first > 596 * 10 and second < 596 / 10


def test_an_ingredient_is_never_ranked_as_free(ground_up):
    estimates = _estimates(ground_up, ["nr_300", "vitamin_d_2000"])
    rows = [
        {**estimate, "status": "considering", "total_qaly": 0.01}
        for estimate in estimates.values()
    ]
    rankings = pgu.build_decision_rankings(rows)
    assert rankings["free_positive_actions"] == []
    ranked = rankings["actionable_by_total_qaly"]
    assert len(ranked) == 2
    table = "\n".join(pgu.render_ranking_table(ranked))
    assert f"in {CAPSULE}" in table
    assert "dominant" not in table and "$0" not in table


# --- labels ----------------------------------------------------------------


@pytest.mark.parametrize(
    "qaly, cost, label",
    [
        (4e-5, 10.0, "priced"),  # prints as 0.0000 and is still a gain
        (4e-5, 0.0, "free/bundled"),
        (-4e-5, 10.0, "net negative"),
        (0.0, 10.0, "cost, no gain"),
        (0.0, 0.0, "flat"),
        (0.0, -10.0, "dominant"),
        (4e-5, -10.0, "dominant"),
        (-4e-5, -10.0, "net negative"),
    ],
)
def test_the_cost_labels_read_unrounded_values(qaly, cost, label):
    ratio, shown = pgu.value_of_keeping(qaly, cost)
    assert shown == label
    assert ratio == (250_000 if label == "priced" else None)
    for view in ("in_stack", "standalone"):
        row = {f"{view}_cost_label": shown, f"{view}_cost_per_qaly": ratio}
        text = pgu.format_drop_cost_per_qaly(row, view)
        assert text == ("$250,000" if label == "priced" else label)
    row = {"cost_label": pgu.cost_label(qaly, cost), "cost_per_qaly": ratio}
    assert pgu.format_marginal_cost_per_qaly(row) == text
    assert pgu.marginal_cost_per_qaly(cost, qaly) == ratio
