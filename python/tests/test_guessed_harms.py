"""A harm without a source is drawn as the guess it is, and nothing else moves."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import optiqal.protocol_ground_up as pg
from optiqal import AnalysisConfig, Decision, analyze
from optiqal.catalog import (
    CATALOG,
    QolEffect,
    _entry_qol_rng,
    _simulate_qol_effect_draws,
    simulate_catalog_entry,
)
from optiqal.harm_annotations import (
    DIRECT_HARM_EVIDENCE,
    INTERACTION_RULE_EVIDENCE,
    NEGATIVE_QOL_EVIDENCE,
    guard_harm_effect,
    guard_interaction_rule,
    guess_multipliers,
)
from optiqal.intervention import (
    AgeBandedIncidence,
    Distribution,
    HarmEffect,
    InteractionRule,
)
from optiqal.profile import Profile
from optiqal.simulate import _sample_harm_parameters
from optiqal.stack_interactions import expected_stack_interaction_qaly

PROFILE = Profile(
    age=40,
    sex="male",
    bmi_category="normal",
    smoking_status="never",
    has_diabetes=False,
    has_hypertension=False,
    activity_level="moderate",
)
AGES = np.arange(40, 100)
SHARE = 0.675
N = 1_000
LOSSES = ("annual_qaly_loss", "event_qaly_loss", "chronic_annual_qaly_loss")

DIRECT = [
    (item_id, harm) for item_id, entry in CATALOG.items() for harm in entry.harm_effects
]
RULES = {
    rule.id: rule for entry in CATALOG.values() for rule in entry.interaction_rules
}
# Every harm of the catalog that is a guess, as written and as the model takes it.
GUESSES = {
    **{
        f"{item_id}:{harm.id}": (harm, guard_harm_effect(item_id, harm))
        for item_id, harm in DIRECT
        if not DIRECT_HARM_EVIDENCE[item_id, harm.id].sourced
    },
    **{
        rule_id: (rule, guard_interaction_rule(rule))
        for rule_id, rule in RULES.items()
        if not INTERACTION_RULE_EVIDENCE[rule_id].sourced
    },
}
LOSING_IDS = [i for i, entry in CATALOG.items() if entry.claims_qol_loss]


def _sampled(harms, seed=0, n=N):
    return _sample_harm_parameters(harms, np.random.default_rng(seed), n, AGES, "male")


def _assert_an_even_guess(draws, mean):
    """From nothing to twice a loss of ``mean`` (above zero), each part as likely."""
    assert np.mean(draws) == pytest.approx(mean, rel=1e-9)
    assert draws.min() >= 0.0
    assert draws.max() <= 2.0 * mean * (1.0 + 1e-12)
    shares = np.histogram(draws, bins=10, range=(0.0, 2.0 * mean))[0] / draws.size
    assert shares == pytest.approx(np.full(10, 0.1), abs=0.011)


# ---------------------------------------------------------------------------
# Every guess
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(GUESSES))
def test_a_guessed_loss_is_drawn_evenly_from_nothing_to_twice_its_mean(name):
    authored, guarded = GUESSES[name]
    (sampled,) = _sampled([guarded])
    drawn = [loss for loss in LOSSES if getattr(authored, loss, None) is not None]
    assert drawn
    for loss in drawn:
        _assert_an_even_guess(
            getattr(sampled, loss), getattr(authored, loss).mean * SHARE
        )


@pytest.mark.parametrize("item_id", LOSING_IDS)
def test_a_guessed_quality_of_life_loss_is_drawn_evenly(item_id):
    """Public path, with only the item's losses."""
    assert not NEGATIVE_QOL_EVIDENCE[item_id].sourced
    entry = CATALOG[item_id]
    losses = replace(
        entry,
        qol_annual=min(entry.qol_annual, 0.0),
        qol_effects=[e for e in entry.qol_effects if e.annual_qaly.mean < 0],
    )
    draws = _qol_draws(losses)
    _assert_an_even_guess(-draws, -losses.raw_qol_annual("authored") * 20.0 * SHARE)


def _qol_draws(entry, n=N, years=20.0):
    return _simulate_qol_effect_draws(
        entry,
        qol_factor=years,
        evidence_multiplier=entry.evidence_effect_multiplier(),
        n_simulations=n,
        rng=_entry_qol_rng(entry.id, 42),
        residual_mode="authored",
    )[1]


@pytest.fixture(scope="module")
def personal():
    """The personal path's inputs, all made up."""
    context = replace(pg.resolve_protocol_context(None), profile=PROFILE)
    baseline = pg.load_baseline(context)
    context = pg.apply_profile_inputs(context, baseline)
    specs = dict(pg.build_specs(baseline, context))
    specs.update(pg.build_additional_specs(baseline, context))
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    return context, baseline, items, specs


def _estimate(personal, item_id, **changes):
    context, baseline, items, specs = personal
    spec = replace(specs[item_id], **changes)
    return pg.estimate_item(items[item_id], spec, baseline, context, include_draws=True)


def test_an_item_without_effect_has_no_chance_of_benefit_or_harm(personal):
    """As on the public path. It isn't as likely to help as to harm."""
    nothing = _estimate(
        personal,
        "glycine_2g",
        observed_hr=1.0,
        qol_annual=0.0,
        qol_penalty_annual=0.0,
        sleep_component_relief={},
    )
    assert np.all(nothing["_total_draws"] == 0.0)
    assert (nothing["p_benefit"], nothing["p_harm"]) == (0.0, 0.0)


@pytest.mark.parametrize(
    "changes, mean_per_year",
    [
        ({"qol_annual": -0.004}, 0.004),
        ({"qol_annual": 0.01, "qol_penalty_annual": 0.004}, 0.004),
        ({"qol_annual": -0.001, "qol_penalty_annual": 0.003}, 0.004),
        # An effect with a name, which the public path reads too.
        ({"qol_annual": 0.0, "named": -0.004}, 0.004),
        ({"qol_annual": 0.01, "qol_penalty_annual": 0.001, "named": -0.003}, 0.004),
        # So near zero that a normal spread would leave gains.
        ({"qol_annual": -1e-9}, 1e-9),
        ({"qol_annual": -1e-14}, 1e-14),
    ],
    ids=[
        "net",
        "beside a gain",
        "both kinds",
        "named",
        "named beside a gain",
        "near zero",
        "nearer",
    ],
)
def test_a_personal_quality_of_life_loss_is_drawn_evenly(
    changes, mean_per_year, personal, monkeypatch
):
    monkeypatch.setattr(pg, "N_SIMULATIONS", N)
    item_id = "semaglutide"
    quiet = {"observed_hr": 1.0, "qol_annual": 0.0, "qol_penalty_annual": 0.0}
    gain = max(changes["qol_annual"], 0.0)
    monkeypatch.setitem(
        CATALOG, item_id, replace(CATALOG[item_id], harm_effects=[], qol_effects=[])
    )
    changes = dict(changes)
    if named := changes.pop("named", None):
        effect = QolEffect(
            id="x",
            label="x",
            annual_qaly=Distribution("normal", {"mean": named, "sd": 0.01}),
        )
        entry = replace(CATALOG[item_id], qol_effects=[effect])
        monkeypatch.setitem(CATALOG, item_id, entry)
    with_loss = _estimate(personal, item_id, **{**quiet, **changes})
    if named:
        assert with_loss["harm_evidence"][-1]["kind"] == "negative_qol"
        monkeypatch.setitem(CATALOG, item_id, replace(entry, qol_effects=[]))
    without = _estimate(personal, item_id, **{**quiet, "qol_annual": gain})
    loss = without["_total_draws"] - with_loss["_total_draws"]
    years = pg.discount_factor(personal[3][item_id].qol_years)
    mean = mean_per_year * years * SHARE
    if gain == 0.0:
        assert np.all(without["_total_draws"] == 0.0)
        _assert_an_even_guess(loss, mean)
        assert with_loss["p_benefit"] == 0.0
        # A loss of less than a billionth of a year counts as no change.
        counted = np.mean(loss > 1e-9)
        assert with_loss["p_harm"] == pytest.approx(counted, abs=1e-4)
        assert (counted == 1.0) == (mean_per_year == 0.004)
    else:
        assert np.mean(loss) == pytest.approx(mean)
        assert loss.min() > -1e-15
        assert loss.max() < 2.0 * mean + 1e-15


@pytest.mark.parametrize(
    "mean, n", [(-1e-3, 8), (-1e-6, 8), (-1e-6, 200), (-1e-12, 200)]
)
def test_a_small_named_loss_with_a_wide_spread_is_never_a_gain(mean, n):
    """Public path. Its authored draws even average a gain here."""
    effect = QolEffect(
        id="x",
        label="x",
        annual_qaly=Distribution("normal", {"mean": mean, "sd": 0.002}),
    )
    entry = replace(
        CATALOG["statin_5mg"], qol_annual=0.0, qol_effects=[effect], harm_effects=[]
    )

    def drawn(seed):
        return _simulate_qol_effect_draws(
            entry,
            qol_factor=20.0,
            evidence_multiplier=1.0,
            n_simulations=n,
            rng=np.random.default_rng(seed),
            residual_mode="authored",
        )

    authored, draws, gain, _ = next(
        run for run in map(drawn, range(200)) if np.mean(run[0]) > 0
    )
    assert np.mean(authored) > 0.0
    assert np.all(draws < 0.0) and gain == 0.0
    assert np.mean(draws) == pytest.approx(mean * 20.0 * SHARE)


@pytest.mark.parametrize("n", [1, 2, 7, 50_000])
def test_the_guess_averages_its_mean_whatever_the_number_of_draws(n):
    multipliers = guess_multipliers("rule:x", n)
    assert np.mean(multipliers) == pytest.approx(1.0, rel=1e-12)
    assert 0.0 < multipliers.min() <= multipliers.max() < 2.0
    assert guess_multipliers("rule:x", 0).size == 0


def test_no_caller_can_change_the_numbers_of_a_guess():
    multipliers = guess_multipliers("rule:x", 6)
    before = multipliers.copy()
    with pytest.raises(ValueError):
        multipliers[0] = 0.0
    with pytest.raises(ValueError):
        multipliers.setflags(write=True)
    guess_multipliers("rule:x", 6).shape = (2, 3)
    assert np.array_equal(guess_multipliers("rule:x", 6), before)


def test_two_guesses_do_not_move_together():
    names = [guarded.guess for _, guarded in GUESSES.values()]
    assert len(set(names)) == len(names)
    drawn = np.corrcoef([guess_multipliers(name, 50_000) for name in names])
    assert np.abs(drawn - np.eye(len(names))).max() < 0.02


# ---------------------------------------------------------------------------
# Nothing else moves
# ---------------------------------------------------------------------------

# Harms and gains as they were written in the last commit in which a guessed loss had
# no random numbers of its own, with the draws of that commit's model. So the catalog
# may change without moving this. If the way of sampling changes on purpose, these
# tests have done their work and can go.
BEFORE = json.loads(
    (Path(__file__).parent / "fixtures" / "draws_before_guesses.json").read_text()
)


def _as_written(row):
    """The harm or stack rule of a stored row, and the harm as the model takes it."""
    losses = {
        name: Distribution(**authored) for name, authored in row["authored"].items()
    }
    if row["item"] is None:
        rule = InteractionRule(
            id=row["id"],
            requires_tags=["x"],
            max_events=row["max_events"],
            **losses,
        )
        return guard_interaction_rule(rule)
    if "relative_risk" in losses:
        flat = ((0, 0.001),)
        losses["baseline_incidence"] = AgeBandedIncidence(flat, flat, source="x")
    harm = HarmEffect(id=row["id"], max_events=row["max_events"], **losses)
    return guard_harm_effect(row["item"], harm)


def _few(draws):
    return [*draws[:3], np.mean(draws)]


@pytest.mark.parametrize("how", ["alone", "together"])
def test_only_the_losses_of_guesses_move(how):
    """Harm by harm, and all in one stack, where they share a stream."""
    rows = BEFORE["harms"]
    harms = [_as_written(row) for row in rows]
    if how == "together":
        sampled = _sampled(harms, BEFORE["seed"], BEFORE["n"])
    else:
        sampled = [_sampled([h], BEFORE["seed"], BEFORE["n"])[0] for h in harms]
    # A harm that the model no longer has isn't known as a guess.
    gone = {("finasteride_1.25mg", "sexual_or_mood_side_effects")}
    compared = {True: 0, False: 0}
    for row, harm, new in zip(rows, harms, sampled):
        if (row["item"], row["id"]) in gone:
            continue
        assert (harm.guess is None) == row["sourced"], row["id"]
        for name, old in row[how].items():
            same = _few(getattr(new, name)) == pytest.approx(old, rel=1e-12)
            stays = row["sourced"] or name not in LOSSES
            assert same == stays, (row["id"], name)
            compared[stays] += 1
    assert min(compared.values()) > 5


@pytest.mark.parametrize(
    "row", BEFORE["gains"], ids=lambda row: f"{row['item']}-{row['n']}"
)
def test_no_gain_moves(row):
    """Also not where a few draws of a gain average a loss (the last two rows)."""
    entry = replace(
        CATALOG[row["item"]],
        qol_annual=row["qol_annual"],
        qol_penalty_annual=0.0,
        qol_effects=[
            QolEffect(id=name, label=name, annual_qaly=Distribution(**authored))
            for name, authored in row["effects"].items()
        ],
    )
    _, draws, gain, _ = _simulate_qol_effect_draws(
        entry,
        qol_factor=BEFORE["years"],
        evidence_multiplier=entry.evidence_effect_multiplier(),
        n_simulations=row["n"],
        rng=_entry_qol_rng(row["item"], row["seed"]),
        residual_mode="authored",
    )
    assert _few(draws) == pytest.approx(row["draws"], rel=1e-12)
    assert gain == pytest.approx(row["gain"], rel=1e-12)


# ---------------------------------------------------------------------------
# One rule, one draw, one charge
# ---------------------------------------------------------------------------

SEDATIVES = ["trazodone_50mg", "doxepin_3mg"]


def test_a_rule_has_the_same_draws_on_each_item_that_carries_it():
    """Also on the personal path, where every item has a seed of its own."""

    def rule_draws(item_id):
        rule = next(
            rule
            for rule in CATALOG[item_id].interaction_rules
            if rule.id == "sedation_stack"
        )
        seed = pg.stable_random_seed(item_id, "structured_qaly")
        return _sampled([guard_interaction_rule(rule)], seed)[0].annual_qaly_loss

    first, second = map(rule_draws, SEDATIVES)
    assert np.array_equal(first, second)


def _fake_estimate(item_id, person):
    """An item worth exactly nothing by itself, so a stack's draws are the rules'."""
    nothing = np.zeros(pg.N_SIMULATIONS)
    return {
        "name": item_id,
        "total_qaly": 0.0,
        "_risk_person": person,
        "_total_draws": nothing,
        "_latent_total_draws": nothing,
        "_benefit_overlap_qaly": 0.0,
        "_non_sleep_benefit_overlap_qaly": 0.0,
    }


def test_a_personal_stack_is_charged_a_guessed_rule_once(personal, monkeypatch):
    monkeypatch.setattr(pg, "N_SIMULATIONS", N)
    context, _, _, specs = personal
    context = replace(context, overlap_mode="legacy_rank_retention")
    estimates = {
        item_id: _fake_estimate(item_id, context.person) for item_id in SEDATIVES
    }

    def draws(ids):
        return pg.evaluate_protocol_state(ids, estimates, specs, context)["_draws"]

    years = {
        i: pg.resolve_stack_spec(specs[i], CATALOG[i]).qol_years for i in SEDATIVES
    }
    charge = expected_stack_interaction_qaly(
        SEDATIVES,
        CATALOG,
        context.profile,
        pg.QALY_DISCOUNT_RATE,
        item_active_years=years,
    )[0]
    assert charge < 0.0
    _assert_an_even_guess(-draws(SEDATIVES), -charge)
    assert np.array_equal(draws(SEDATIVES), draws(SEDATIVES[::-1]))
    assert not np.any(draws(SEDATIVES[:1]))


def test_an_estimate_that_holds_a_share_of_a_rule_is_refused(personal, monkeypatch):
    """A state charges the whole rule, so the shares would come on top."""
    monkeypatch.setattr(pg, "N_SIMULATIONS", 64)
    context, baseline, items, specs = personal

    def estimates(tags):
        rows = {i: items.get(i, {"id": i, "name": i}) for i in SEDATIVES}
        return {
            i: pg.estimate_item(row, specs[i], baseline, context, tags, True)
            for i, row in rows.items()
        }

    pg.evaluate_protocol_state(SEDATIVES, estimates(()), specs, context)
    with pytest.raises(ValueError, match="doxepin_3mg, trazodone_50mg already hold"):
        pg.evaluate_protocol_state(SEDATIVES, estimates(("sedating",)), specs, context)


def test_a_decision_shows_how_uncertain_a_stack_rule_is():
    """Public path: the second sedative brings the whole rule, drawn as a guess."""
    entries = {
        item_id: replace(
            CATALOG[item_id],
            qol_annual=0.0,
            harm_effects=[],
            has_direct_mortality_effect=False,
        )
        for item_id in SEDATIVES
    }
    config = AnalysisConfig(profile=PROFILE, n_simulations=N)
    (add,) = analyze(
        config,
        current_stack=SEDATIVES[:1],
        decisions=[Decision("add", SEDATIVES[1], "x")],
        catalog_entries=entries,
    ).decisions
    charge = expected_stack_interaction_qaly(SEDATIVES, CATALOG, PROFILE)[0]
    assert add["total_qaly"] == pytest.approx(charge)
    assert add["p_harm"] == 1.0
    assert add["net_qaly_ci"] == pytest.approx([1.8 * charge, 0.2 * charge], rel=0.01)
    # On an item alone, its share of the rule has the same spread.
    row, _ = simulate_catalog_entry(
        entries[SEDATIVES[1]],
        PROFILE,
        n_simulations=N,
        active_interaction_tags=["sedating"],
    )
    assert row["net_qaly_ci"] == pytest.approx([0.9 * charge, 0.1 * charge], rel=0.01)
