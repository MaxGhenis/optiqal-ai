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
from optiqal.combination import simulate_combined_qaly
from optiqal.intervention import Intervention
from optiqal.profile import Profile

FINASTERIDE = "finasteride_1.25mg"
VITAMIN_D = "vitamin_d_2000"
STATIN = "statin_5mg"
OMEGA3 = ("omega3_clo", "omega3_epa_2g")
N = 4_000


def _man(age: int = 60) -> Profile:
    return Profile(age, "male", "normal", "never", False)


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


def test_the_order_of_two_items_with_a_share_does_not_matter():
    first, second = _built(FINASTERIDE), _built(VITAMIN_D)
    assert _mean(first, second) == pytest.approx(_mean(second, first), rel=1e-12)


# ---------------------------------------------------------------------------
# Two omega-3 products: one effect on deaths
# ---------------------------------------------------------------------------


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
    high = state(OMEGA3[1])
    assert both["_total_qaly_raw"] == pytest.approx(high["_total_qaly_raw"], abs=2e-5)
