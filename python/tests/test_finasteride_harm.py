"""Finasteride's side effects, from its label, for a new user and a current one."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

import optiqal.protocol_ground_up as pg
from optiqal import AnalysisConfig, Decision, analyze
from optiqal.analyzer import evaluate_decisions
from optiqal.catalog import CATALOG, FINASTERIDE_NOTE, simulate_catalog_entry
from optiqal.combination import simulate_combined_qaly
from optiqal.harm_annotations import DIRECT_HARM_EVIDENCE
from optiqal.intervention import Distribution, HarmEffect, Intervention
from optiqal.lifecycle import get_mortality_rate
from optiqal.profile import Profile
from optiqal.simulate import simulate_qaly_profile_vectorized
from optiqal.sleep_stack import optimize_sleep_stack

FINASTERIDE = "finasteride_1.25mg"
FIRST_YEAR, PERSISTENT = CATALOG[FINASTERIDE].harm_effects
# Made up. These answers leave the life table's death rates as they are.
PROFILE = Profile(
    age=40,
    sex="male",
    bmi_category="normal",
    smoking_status="never",
    has_diabetes=False,
    has_hypertension=False,
    activity_level="moderate",
)
N = 2_000

# By hand. The label, section 6.1: 3.8% of men on finasteride 1 mg had a sexual side
# effect in the first year, and 2.1% on placebo.
CHANCE = 0.017
WEIGHT = 0.11  # QALYs a year with erectile dysfunction, from Stolk 2000.
SHARE = 0.675  # What counts of a harm that has no source for its whole size.
# A new user: 0.017 x half a year x 0.11 x 0.675 = 0.000631125 QALYs, about 5.5 hours.
STARTING = CHANCE * 0.5 * WEIGHT * SHARE
# Everyone, each year: half of 0.003, x 0.11 x 0.675 = 0.000111375 QALYs.
YEARLY = 0.0015 * WEIGHT * SHARE


def _years(n_years, rate=0.03):
    """Years lived from 40, each counted at its start and at 3% less a year."""
    alive, total = 1.0, 0.0
    for year in range(n_years):
        total += alive / (1.0 + rate) ** year
        alive *= 1.0 - get_mortality_rate(40 + year, "male")
    return total


def _drug(harms, item_id="x"):
    return Intervention(id=item_id, name="x", category="medical", harm_model=harms)


def _guarded():
    return CATALOG[FINASTERIDE].to_intervention().harm_model


def test_the_hand_calculation_in_numbers():
    assert STARTING == pytest.approx(0.000631125)
    assert YEARLY == pytest.approx(0.000111375)
    assert _years(1) == 1.0
    # 15 years at 3% count as 12.30, and as a little less with the risk of death.
    assert 12.0 < _years(15) < 12.30


@pytest.mark.parametrize("already_taken", [False, True])
@pytest.mark.parametrize("years, counted", [(1, 1), (15, 15), (None, 60)])
def test_both_parts_for_a_new_user_and_the_second_for_a_current_one(
    already_taken, years, counted
):
    result, draws = simulate_qaly_profile_vectorized(
        _drug(_guarded()),
        PROFILE,
        n_simulations=N,
        active_years=years,
        random_state=1,
        return_qaly_gains=True,
        already_taken=already_taken,
    )
    lasting = YEARLY * _years(counted)
    start = 0.0 if already_taken else STARTING
    assert result.mean == pytest.approx(-(start + lasting))
    assert result.expected_harm_qalys == pytest.approx(-(start + lasting))
    assert np.mean(draws.once_started().net()) == pytest.approx(-lasting)
    if already_taken:
        assert draws.starting_charge is None
    else:
        # Evenly from nothing to a year of it, whatever the years taken.
        assert np.mean(draws.starting_charge) == pytest.approx(-STARTING)
        assert np.min(draws.starting_charge) == pytest.approx(-2 * STARTING, rel=1e-3)
        assert np.max(draws.starting_charge) == pytest.approx(0.0, abs=1e-6)
    # Never a gain.
    assert np.all(draws.net() < 0.0)


@pytest.mark.parametrize("years", [0.25, 1, 2, 40, None])
def test_the_first_part_goes_by_the_start_alone(years):
    """Not by how long the item is taken, nor by whether it is renewed."""

    def run(harms, **changes):
        return simulate_qaly_profile_vectorized(
            _drug(harms),
            PROFILE,
            n_simulations=N,
            random_state=1,
            **{"active_years": years, **changes},
        )

    first = _guarded()[:1]
    for result in (run(first), run(first, annual_persistence=0.3)):
        assert result.mean == pytest.approx(-STARTING)
        assert result.continuation_adjusted_mean == pytest.approx(-STARTING)
        assert result.one_year_mean == pytest.approx(-STARTING)
    assert run(first, active_years=0).mean == 0.0


@pytest.mark.parametrize("part", [0, 1])
def test_a_chance_of_zero_costs_nothing(part):
    nothing = Distribution("point", {"value": 0.0})
    harm = _guarded()[part]
    field = "event_probability" if part == 0 else "annual_qaly_loss"
    result = simulate_qaly_profile_vectorized(
        _drug([replace(harm, **{field: nothing})]), PROFILE, n_simulations=N
    )
    assert result.mean == 0.0
    assert result.prob_negative == 0.0


def test_the_figures_come_from_the_label():
    assert FIRST_YEAR.event_probability.mean == CHANCE
    assert FIRST_YEAR.event_qaly_loss.params == {"min": 0.0, "max": WEIGHT}
    assert FIRST_YEAR.only_when_starting and not PERSISTENT.only_when_starting
    assert PERSISTENT.annual_qaly_loss.params["min"] == 0.0
    assert PERSISTENT.annual_qaly_loss.params["max"] == pytest.approx(0.003 * WEIGHT)
    for harm in (FIRST_YEAR, PERSISTENT):
        evidence = DIRECT_HARM_EVIDENCE[FINASTERIDE, harm.id]
        # The length of the first and the chance of the second are judgments, so
        # not every figure has a source.
        assert evidence.basis == "cited_not_quantified"
        assert "Judgment" in evidence.note
        assert any("dailymed" in url for url in evidence.sources)


@pytest.mark.parametrize(
    "changes",
    [
        {"event_probability": None},
        {"event_qaly_loss": None},
        {"annual_qaly_loss": Distribution("point", {"value": 0.1})},
    ],
)
def test_only_an_event_can_come_with_a_start(changes):
    point = Distribution("point", {"value": 0.1})
    fields = {"event_probability": point, "event_qaly_loss": point, **changes}
    with pytest.raises(ValueError, match="only_when_starting"):
        HarmEffect(id="x", only_when_starting=True, **fields)


# ---------------------------------------------------------------------------
# Public path
# ---------------------------------------------------------------------------


def _row(**changes):
    return simulate_catalog_entry(
        CATALOG[FINASTERIDE], PROFILE, n_simulations=N, **changes
    )[0]


def test_an_item_alone_has_the_value_of_a_new_user():
    row, current = _row(), _row(already_taken=True)
    assert row["starting_harm_qaly"] == pytest.approx(-STARTING)
    assert current["starting_harm_qaly"] == 0.0
    for field in ("total_qaly", "harm_qaly", "direct_harm_qaly"):
        assert current[field] - row[field] == pytest.approx(STARTING), field
    assert [r["id"] for r in row["harm_evidence"]] == [FIRST_YEAR.id, PERSISTENT.id]
    assert [r["id"] for r in current["harm_evidence"]] == [PERSISTENT.id]
    other = simulate_catalog_entry(
        CATALOG["tadalafil_2.5mg"], PROFILE, n_simulations=50
    )
    assert other[0]["starting_harm_qaly"] == 0.0


CONFIG = AnalysisConfig(profile=PROFILE, n_simulations=N)


@pytest.mark.parametrize("known_stack", [False, True])
def test_a_drop_gives_back_only_what_the_stack_is_charged(known_stack):
    new, current = _row(), _row(already_taken=True)

    def value(kind, stack):
        decision = Decision(kind, FINASTERIDE, "x")
        if not known_stack:
            return evaluate_decisions([decision], CONFIG)[0]["total_qaly"]
        result = analyze(CONFIG, current_stack=stack, decisions=[decision])
        return result.decisions[0]["total_qaly"]

    others = ["tadalafil_2.5mg"]
    dropped = value("drop", [FINASTERIDE, *others])
    added = value("add", others)
    assert dropped == pytest.approx(-current["total_qaly"])
    assert added == pytest.approx(new["total_qaly"])
    # So starting again costs what the drop didn't give back.
    assert added + dropped == pytest.approx(-STARTING)
    if known_stack:
        assert value("add", [FINASTERIDE]) == pytest.approx(current["total_qaly"])


def test_a_current_stack_is_charged_the_second_part_alone():
    # Free, so that the search takes it.
    entries = {FINASTERIDE: replace(CATALOG[FINASTERIDE], annual_cost=0)}
    config = replace(CONFIG, portfolio_qaly_ceiling=None)
    held = analyze(config, [FINASTERIDE], catalog_entries=entries)
    started = analyze(config, [], catalog_entries=entries)
    current, new = _row(already_taken=True), _row()
    assert held.current_stack_total_qaly == pytest.approx(
        current["total_qaly"], rel=1e-4
    )
    assert started.total_qaly == pytest.approx(new["total_qaly"], rel=1e-4)
    assert held.total_qaly - started.total_qaly == pytest.approx(STARTING, rel=1e-4)


def test_a_stack_that_starts_everything_is_charged_both_parts():
    drugs = [_drug(_guarded()), _drug([], "y")]
    result = simulate_combined_qaly(drugs, PROFILE, n_simulations=N, random_state=1)
    assert result.mean == pytest.approx(-(STARTING + YEARLY * _years(60)))


# ---------------------------------------------------------------------------
# Personal path
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def personal():
    context = replace(pg.resolve_protocol_context(None), profile=PROFILE)
    baseline = pg.load_baseline(context)
    specs = pg.build_specs(baseline, context)
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    ids = [FINASTERIDE, "tadalafil_2.5mg", "trazodone_50mg"]
    estimates = {
        item_id: pg.estimate_item(
            items[item_id], specs[item_id], baseline, context, include_draws=True
        )
        for item_id in ids
    }
    return context, {i: items[i] for i in ids}, specs, estimates


def _listed(items, taking):
    return [
        {**item, "status": "taking" if i in taking else "considering"}
        for i, item in items.items()
    ]


def test_a_personal_estimate_is_a_new_users(personal):
    context, _, specs, estimates = personal
    estimate = estimates[FINASTERIDE]
    years = pg.resolve_stack_spec(specs[FINASTERIDE]).qol_years
    assert years == 15
    assert estimate["starting_harm_qaly"] == pytest.approx(-STARTING, abs=1e-6)
    # Rounded to four places.
    expected = -(STARTING + YEARLY * _years(15))
    assert estimate["direct_harm_qaly"] == pytest.approx(expected, abs=5.1e-5)
    assert estimates["tadalafil_2.5mg"]["starting_harm_qaly"] == 0.0
    text = estimate["personalization"]
    assert (
        "If you have sexual or mood side effects now, this value is too high." in text
    )
    assert "starting it again later costs them again" in text
    assert "too high if you started lately" in text
    assert text.endswith(FINASTERIDE_NOTE)
    assert CATALOG[FINASTERIDE].notes.endswith(FINASTERIDE_NOTE)


def test_the_sum_of_the_items_is_that_of_their_own_values(personal):
    """And what the stack isn't charged again makes up the difference."""
    context, _, specs, estimates = personal
    ids = [FINASTERIDE, "tadalafil_2.5mg"]
    own = sum(estimates[i]["total_qaly"] for i in ids)

    def state(estimates):
        return pg.evaluate_protocol_state(ids, estimates, specs, context)

    held, started = state(pg.estimates_in_stack(estimates, ids)), state(estimates)
    assert held["additive_qaly"] == started["additive_qaly"] == pytest.approx(own)
    assert held["uncharged_start_qaly"] == pytest.approx(STARTING, abs=5.1e-5)
    assert started["uncharged_start_qaly"] == 0.0
    for row in (held, started):
        parts = ("additive_qaly", "uncharged_start_qaly", "stack_interaction_qaly")
        assert sum(row[part] for part in parts) == pytest.approx(
            row["total_qaly"], abs=2.1e-4
        )


def test_what_isnt_charged_again_does_not_depend_on_the_rest_of_the_value(personal):
    """It is a mean of its own, and not the difference of two rounded values."""
    context, _, specs, estimates = personal
    own = estimates[FINASTERIDE]
    expected = round(-float(np.mean(own["_qaly_draws"].starting_charge)), 4)
    for more in np.arange(0.0, 1e-4, 2e-5):
        draws = own["_qaly_draws"].plus(more)
        shifted = {
            **{k: v for k, v in own.items() if "_latent_" not in k},
            "_qaly_draws": draws,
            "_total_draws": draws.net(),
            "total_qaly": round(float(np.mean(draws.net())), 4),
        }
        in_stack = pg.estimates_in_stack({FINASTERIDE: shifted}, [FINASTERIDE])
        state = pg.evaluate_protocol_state([FINASTERIDE], in_stack, specs, context)
        assert state["uncharged_start_qaly"] == expected


@pytest.mark.parametrize(
    "caller",
    [
        pg.build_state_marginal_decision_table,
        pg.optimize_protocol_state,
        partial(optimize_sleep_stack, universe_ids=[FINASTERIDE]),
    ],
    ids=["table", "greedy search", "sleep search"],
)
@pytest.mark.parametrize("taking", [[FINASTERIDE], []], ids=["takes it", "doesn't"])
def test_the_estimates_of_a_stack_are_refused(personal, caller, taking):
    """Whether the person takes the item or not: each caller makes them itself."""
    context, items, specs, estimates = personal
    in_stack = pg.estimates_in_stack(estimates, [FINASTERIDE])
    with pytest.raises(ValueError, match="Pass the estimates of a person who starts"):
        caller(_listed(items, taking), in_stack, specs, context)


def test_a_personal_drop_and_a_later_add_differ_by_the_start(personal):
    context, items, specs, estimates = personal
    others = ["tadalafil_2.5mg"]

    def row(taking):
        rows = pg.build_state_marginal_decision_table(
            _listed(items, taking), estimates, specs, context
        )
        return next(row for row in rows if row["id"] == FINASTERIDE)

    drop, add = row([FINASTERIDE, *others]), row(others)
    assert (drop["action"], add["action"]) == ("drop", "add")
    total = float(np.mean(estimates[FINASTERIDE]["_total_draws"]))
    assert add["delta_qaly"] == pytest.approx(total, abs=5.1e-5)
    assert drop["delta_qaly"] == pytest.approx(-(total + STARTING), abs=5.1e-5)
    # The value alone is a new user's in both rows.
    alone = estimates[FINASTERIDE]["total_qaly"]
    assert drop["standalone_total_qaly"] == add["standalone_total_qaly"] == alone
    # And the estimate itself is as it was.
    assert estimates[FINASTERIDE]["_qaly_draws"].starting_charge is not None


def test_the_searches_do_not_charge_a_start_twice(personal):
    """The greedy search and the exhaustive one start from the same stack value."""
    context, items, specs, estimates = personal
    listed = _listed(items, [FINASTERIDE, "tadalafil_2.5mg"])
    in_stack = pg.estimates_in_stack(estimates, [FINASTERIDE, "tadalafil_2.5mg"])
    state = pg.evaluate_protocol_state(
        [FINASTERIDE, "tadalafil_2.5mg"], in_stack, specs, context
    )
    new = pg.evaluate_protocol_state(
        [FINASTERIDE, "tadalafil_2.5mg"], estimates, specs, context
    )
    held = state["_total_qaly_raw"]
    assert held - new["_total_qaly_raw"] == pytest.approx(STARTING)
    greedy = pg.optimize_protocol_state(listed, estimates, specs, context)
    assert greedy["initial_state"]["total_qaly"] == state["total_qaly"]
    sleep = optimize_sleep_stack(listed, estimates, specs, context)
    assert sleep["current_state"]["state_qaly"] == pytest.approx(held, abs=5.1e-6)
    started = optimize_sleep_stack(
        listed, estimates, specs, context, universe_ids=[FINASTERIDE]
    )
    assert started["current_state"]["state_qaly"] == pytest.approx(held, abs=5.1e-6)
    adding = optimize_sleep_stack(
        _listed(items, ["tadalafil_2.5mg"]),
        estimates,
        specs,
        context,
        universe_ids=[FINASTERIDE],
    )
    with_it = next(
        row for row in adding["qaly"]["top"] if row["item_ids"] == [FINASTERIDE]
    )
    assert with_it["state_qaly"] == pytest.approx(new["_total_qaly_raw"], abs=5.1e-6)


def test_estimates_in_stack_leaves_the_rest_as_it_is(personal):
    estimates = personal[3]
    in_stack = pg.estimates_in_stack(estimates, [FINASTERIDE, "trazodone_50mg", "none"])
    assert in_stack["trazodone_50mg"] is estimates["trazodone_50mg"]
    changed = in_stack[FINASTERIDE]
    assert changed["_total_draws"].mean() - estimates[FINASTERIDE][
        "_total_draws"
    ].mean() == pytest.approx(STARTING)
    assert pg.estimates_in_stack(in_stack, [FINASTERIDE])[FINASTERIDE] is changed
