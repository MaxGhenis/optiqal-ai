"""One capsule, one price: ingredients that come in the same product.

Nine tracked items arrive in one Blueprint capsule. The item rows cannot each
carry its price, and they cannot all be free either: a state pays for a product
once, for as long as any of its items is taken.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import fields, replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal import protocol_ground_up as pgu
from optiqal.analyzer import AnalysisConfig, Decision, analyze, evaluate_decisions
from optiqal.bundles import BUNDLES, marginal_purchase_cost, purchase_cost
from optiqal.catalog import (
    BUNDLE_ALLOCATIONS,
    CATALOG,
    CatalogEntry,
    blank_entry,
    simulate_catalog,
)
from optiqal.profile import Profile
from optiqal.protocol_overlap import ProtocolInteractionEvaluator
from optiqal.report import format_full_report
from optiqal.sleep_stack import SleepStackEvaluator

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


def test_an_unpriced_product_with_several_items_is_one_purchase(ground_up):
    """The model sees one bottle, so dropping one ingredient saves nothing."""
    context, _, specs, items = ground_up
    ids = ["vitamin_d_2000", "nr_300", "creatine_5g"]
    estimates = _estimates(
        ground_up, ids, supplying_products=dict.fromkeys(ids, "Some other blend")
    )
    price = sum(CATALOG[i].effective_annual_cost() for i in ids)
    for estimate in estimates.values():
        assert estimate["shared_product"]["name"] == "Some other blend"
        assert estimate["shared_product"]["annual_cost"] == pytest.approx(price)
        assert estimate["modeled_total_cost"] == 0.0
    longest = max(e["shared_product"]["modeled_total_cost"] for e in estimates.values())
    assert _cost(ground_up, ids, estimates) == pytest.approx(longest)
    rows = pgu.build_state_marginal_decision_table(
        [{**items[i], "status": "taking"} for i in ids], estimates, specs, context
    )
    for row in rows:
        assert row["separably_droppable"] is False
        assert set(row["co_packaged_with"]) == set(ids) - {row["id"]}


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
    ids = [i for i in items if i in specs and not specs[i].input_status][:40]
    estimates = _estimates(ground_up, ids)
    shared = pgu.co_packaged_item_ids(ids, estimates)
    rows = pgu.build_state_marginal_decision_table(
        [{**items[i], "status": "taking"} for i in ids], estimates, specs, context
    )
    bought_alone = [row for row in rows if row["id"] not in shared]
    assert len(bought_alone) > 10
    for row in bought_alone:
        assert row["continue_in_stack_cost"] == row["modeled_total_cost"], row["id"]


def test_the_optimizer_moves_a_whole_product_at_once(ground_up):
    """No single ingredient pays for the capsule, or saves it by going."""
    context, _, specs, items = ground_up
    # Two of the capsule's ingredients, each given a small sure benefit here, so
    # the test is about the moves and not about what the data say they are worth.
    pair = ["boron_3", "nr_300"]
    specs = {
        **specs,
        **{
            i: replace(specs[i], observed_hr=0.98, log_sd=0.01, qol_annual=0.0)
            for i in pair
        },
    }
    ground_up = (context, ground_up[1], specs, items)
    everything = _estimates(ground_up, pair)

    def value(ids):
        state = pgu.evaluate_protocol_state(list(ids), everything, specs, context)
        return pgu.protocol_state_qaly(state)

    alone = max(value([i]) for i in pair)
    together = value(pair)
    assert 0 < alone < together
    estimates = {i: everything[i] for i in pair}
    cost = _cost(ground_up, pair, estimates)
    for estimate in estimates.values():
        # One price however long each is taken, so only the capsule matters.
        estimate["shared_product"]["modeled_total_cost"] = cost

    def states(status, wtp):
        chosen = [{**items[i], "status": status} for i in pair]
        result = pgu.optimize_protocol_state(chosen, estimates, specs, context, wtp=wtp)
        return set(result["recommended_state"]["item_ids"])

    # At this price per QALY neither ingredient is worth the capsule alone.
    between = cost / ((alone + together) / 2)
    assert alone * between < cost < together * between
    for status in ("considering", "taking"):
        assert states(status, between) == set(pair)
        assert states(status, 1.0) == set()


def test_whole_product_moves_keep_held_items_and_one_per_group():
    neighbors = pgu.protocol_optimizer_neighbors(
        ["a", "held", "x"],
        ["a", "b", "c", "d", "x"],
        {"x": "group", "d": "group"},
        products={"Capsule": ["a", "held", "b", "c", "d"], "Bottle": ["x"]},
        worth_adding={"b", "d"},
    )
    assert ["held", "x"] in neighbors
    assert ["a", "held", "x", "b"] in neighbors
    assert all("held" in state for state in neighbors)
    assert not any({"b", "c"} <= set(state) for state in neighbors)
    assert not any({"x", "d"} <= set(state) for state in neighbors)


@pytest.mark.parametrize("price", [0.0, 25.0])
def test_a_price_on_the_overlay_replaces_the_product(ground_up, price):
    """A bundled item priced by its spec is bought on its own at that price."""
    context, baseline, specs, items = ground_up
    spec = replace(specs["nr_300"], annual_cost=price)
    estimate = pgu.estimate_item(items["nr_300"], spec, baseline, context)
    assert estimate["shared_product"] is None
    assert estimate["_supplying_product"] is None
    assert estimate["sticker_annual_cost"] == price
    entry = pgu.apply_spec_to_catalog_entry(CATALOG["nr_300"], spec)
    assert entry.effective_annual_cost() == price
    assert entry.shared_product() is None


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
    """ADD NR was DO IT at a ninth of the price anyone could buy it for."""
    config = _config()
    add, drop = (
        evaluate_decisions([Decision(kind, "nr_300", "NR")], config, stack)[0]
        for kind in ("add", "drop")
    )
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
    decisions = [Decision("add", i, i) for i in ids]
    priced = evaluate_decisions(decisions, config, stack)
    result = analyze(
        config,
        current_stack=stack,
        decisions=decisions,
        catalog_entries={i: CATALOG[i] for i in stack},
    )
    assert result.decisions == priced and len(priced) == len(ids)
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


def test_the_portfolio_buys_a_product_no_single_item_pays_for():
    """Vitamin D and NR each lose alone at the capsule's price."""
    pair = ["vitamin_d_2000", "nr_300"]
    entries = {item_id: CATALOG[item_id] for item_id in pair}
    for item_id in pair:
        alone = analyze(_config(), catalog_entries={item_id: CATALOG[item_id]})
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
    base, universe = (
        CAPSULE_IDS[:1],
        [*CAPSULE_IDS[1:3], "caakg_2000", "trazodone_50mg"],
    )
    estimates = _estimates(ground_up, base + universe)
    for base_ids in (base, []):
        evaluator = SleepStackEvaluator(base_ids, universe, estimates, specs, context)
        for subset in ((), (0,), (0, 1), (2,), (0, 2, 3), (0, 1, 2, 3)):
            assert evaluator.total_cost(subset) == pytest.approx(
                _cost(ground_up, evaluator.state_ids(subset), estimates)
            )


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


# --- items their inputs hold back -------------------------------------------


@pytest.mark.parametrize("item_id", ["trazodone_50mg", "omega3_epa_2g"])
def test_a_held_item_adds_exactly_nothing(ground_up, item_id):
    """No harm, no interaction, no price: the stack is the one without it."""
    context, baseline, specs, items, estimates = _held(ground_up, item_id)
    ids = [item["id"] for item in items]
    held = estimates[item_id]
    assert held["total_qaly"] == 0.0 and not held["_total_draws"].any()
    assert held["harm_evidence"] == []
    for mode in ("component", "legacy_rank_retention"):
        read = replace(context, overlap_mode=mode)
        whole = pgu.evaluate_protocol_state(ids, estimates, specs, read)
        without = pgu.evaluate_protocol_state(["glycine_2g"], estimates, specs, read)
        assert (whole["_draws"] == without["_draws"]).all()
        assert whole["modeled_total_cost"] == without["modeled_total_cost"]


KEPT_WHEN_HELD = {
    "id",
    "name",
    "category",
    "log_sd",
    "conf_alpha",
    "conf_beta",
    "exclusive_group",
    "study_ids",
    "evidence_quality",
    "study_quality",
    "public_lane",
    "public_condition",
    "public_display_category_override",
    "ground_up_only",
}


@pytest.mark.parametrize("item_id", sorted(CATALOG))
def test_a_held_item_is_a_blank_entry_with_its_name(ground_up, item_id):
    """Clearing fields one by one missed ``qol_effects``: held creatine kept a gain.

    Every field is either listed above, with the reason that it only identifies
    the item, or is what an entry with no effect and no price has.
    """
    base = CATALOG[item_id]
    spec = pgu.StackSpec(
        item_id,
        observed_hr=0.7,
        qol_annual=0.02,
        qol_penalty_annual=0.01,
        low_qaly=-1.0,
        high_qaly=1.0,
        rationale="why",
        sources=("https://example.org",),
        sleep_component_relief={"duration": 0.5},
        airway_target_weights={"airway": 1.0},
        annual_cost=99.0,
        input_status="needs_input",
    )
    held = pgu.apply_spec_to_catalog_entry(base, spec)
    empty = CatalogEntry(
        "empty",
        "Empty",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.1,
        conf_alpha=1.0,
        conf_beta=1.0,
        annual_cost=0.0,
        has_direct_mortality_effect=False,
        notes="why",
        sources=["https://example.org"],
    )
    for field in fields(CatalogEntry):
        kept_from = base if field.name in KEPT_WHEN_HELD else empty
        assert getattr(held, field.name) == getattr(kept_from, field.name), field.name


def test_blank_entries_are_worth_and_cost_nothing():
    entries = {item_id: blank_entry(entry) for item_id, entry in CATALOG.items()}
    rows = simulate_catalog(
        _config().profile, n_simulations=16, catalog_entries=entries
    )
    assert len(rows) == len(entries)
    for row in rows:
        for key in ("total_qaly", "harm_qaly", "benefit_qaly", "total_cost"):
            assert row[key] == 0.0, (row["id"], key)
        assert row["shared_product"] is None and row["effective_annual_cost"] == 0.0


def test_the_evaluator_keeps_its_own_copy_of_the_durations(ground_up):
    estimates = _estimates(ground_up, ["glycine_2g"])
    years = {"glycine_2g": 10.0}
    evaluator = ProtocolInteractionEvaluator(
        estimates, years, ground_up[0].profile, 0.03, "component"
    )
    years["glycine_2g"] = 1.0
    assert evaluator.active_years == {"glycine_2g": 10.0}


def _held(ground_up, item_id="trazodone_50mg"):
    """A current item whose value its inputs hold back, beside a normal one."""
    context, baseline, specs, items = ground_up
    ids = [item_id, "glycine_2g"]
    specs = {
        **specs,
        item_id: replace(
            specs[item_id],
            observed_hr=1.0,
            qol_annual=0.0,
            sleep_component_relief={},
            input_status="needs_input",
            missing_inputs=("something",),
        ),
    }
    protocol_items = pgu.apply_spec_input_statuses(
        [{**items[i], "status": "taking"} for i in ids], specs
    )
    estimates = {
        item["id"]: pgu.estimate_item(
            item, specs[item["id"]], baseline, context, include_draws=True
        )
        for item in protocol_items
    }
    return context, baseline, specs, protocol_items, estimates


def test_a_held_current_item_stays_in_the_state_without_a_drop_verdict(ground_up):
    context, baseline, specs, items, estimates = _held(ground_up)
    assert pgu.active_state_item_ids(items) == ["trazodone_50mg", "glycine_2g"]
    assert items[0]["status"] == "taking"
    assert items[0]["input_status"] == "needs_input"
    assert estimates["trazodone_50mg"]["modeled_total_cost"] == 0.0
    table = pgu.build_state_marginal_decision_table(items, estimates, specs, context)
    assert [row["id"] for row in table] == ["glycine_2g"]
    assert pgu.optimizable_protocol_item_ids(items) == ["glycine_2g"]


def test_the_optimizer_never_drops_or_swaps_out_a_held_item(ground_up):
    groups = {"trazodone_50mg": "insomnia_rx", "doxepin_3mg": "insomnia_rx"}
    neighbors = pgu.protocol_optimizer_neighbors(
        ["trazodone_50mg", "glycine_2g"], ["glycine_2g", "doxepin_3mg"], groups
    )
    assert neighbors == [["trazodone_50mg"]]
    # Two current items of one group, one held: both are taken, so both stay.
    both = pgu.protocol_optimizer_neighbors(
        ["doxepin_3mg", "trazodone_50mg"], ["doxepin_3mg", "glycine_2g"], groups
    )
    assert all("trazodone_50mg" in state for state in both)


@pytest.mark.parametrize(
    "qaly, cost, label",
    [
        (4e-5, 10.0, "priced"),  # prints as 0.0000 and is still a gain
        (4e-5, 0.0, "free/bundled"),
        (-4e-5, 10.0, "net negative"),
        (0.0, 10.0, "cost, no gain"),
        (0.0, 0.0, "flat"),
    ],
)
def test_the_drop_label_reads_unrounded_values(qaly, cost, label):
    ratio, shown = pgu.value_of_keeping(qaly, cost)
    assert shown == label
    assert ratio == (250_000 if label == "priced" else None)
    for view in ("in_stack", "standalone"):
        row = {f"{view}_cost_label": shown, f"{view}_cost_per_qaly": ratio}
        text = pgu.format_drop_cost_per_qaly(row, view)
        assert text == ("$250,000" if label == "priced" else label)
