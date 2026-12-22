"""One capsule, one price: ingredients that come in the same product.

Nine tracked items arrive in one Blueprint capsule. The item rows cannot each
carry its price, and they cannot all be free either: a state pays for a product
once, for as long as any of its items is taken.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import pytest

from optiqal import protocol_ground_up as pgu
from optiqal.bundles import BUNDLES
from optiqal.catalog import BUNDLE_ALLOCATIONS, CATALOG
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
        assert total == pytest.approx(BUNDLES[bundle_id].annual_cost, abs=1.0)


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
                chosen, estimates, specs, context, baseline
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
    table = pgu.build_state_marginal_decision_table(
        items, estimates, specs, context, baseline
    )
    assert [row["id"] for row in table] == ["glycine_2g"]
    standalone = pgu.build_current_stack_drop_table(list(estimates.values()))
    assert [row["id"] for row in standalone] == ["glycine_2g"]
    assert pgu.optimizable_protocol_item_ids(items) == ["glycine_2g"]


def test_the_optimizer_never_drops_or_swaps_out_a_held_item(ground_up):
    groups = {"trazodone_50mg": "insomnia_rx", "doxepin_3mg": "insomnia_rx"}
    neighbors = pgu.protocol_optimizer_neighbors(
        ["trazodone_50mg", "glycine_2g"], ["glycine_2g", "doxepin_3mg"], groups
    )
    assert neighbors == [["trazodone_50mg"]]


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
    assert pgu.in_stack_cost_label(qaly, cost) == label
    row = {
        "continue_in_stack_qaly": round(qaly, 4),
        "continue_in_stack_cost": round(cost, 2),
        "in_stack_cost_label": label,
        "in_stack_cost_per_qaly": 250_000,
    }
    shown = pgu.format_in_stack_cost_per_qaly_for_drop(row)
    assert shown == ("$250,000" if label == "priced" else label)
