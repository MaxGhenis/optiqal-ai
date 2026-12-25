"""A harm without a source is drawn as the guess it is, and nothing else moves."""

from __future__ import annotations

from dataclasses import replace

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
from optiqal.intervention import Distribution
from optiqal.profile import Profile
from optiqal.qol_annotations import general_qol_evidence_for
from optiqal.qol_evidence import stable_seed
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
    specs = dict(pg.build_specs(baseline, context))
    specs.update(pg.build_additional_specs(baseline, context))
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    return context, baseline, items, specs


def _estimate(personal, item_id, **changes):
    context, baseline, items, specs = personal
    spec = replace(specs[item_id], **changes)
    return pg.estimate_item(items[item_id], spec, baseline, context, include_draws=True)


@pytest.mark.parametrize(
    "changes, mean_per_year",
    [
        ({"qol_annual": -0.004}, 0.004),
        ({"qol_annual": 0.01, "qol_penalty_annual": 0.004}, 0.004),
        ({"qol_annual": -0.001, "qol_penalty_annual": 0.003}, 0.004),
        # So near zero that a normal spread would leave gains.
        ({"qol_annual": -1e-9}, 1e-9),
        ({"qol_annual": -1e-14}, 1e-14),
    ],
    ids=["net", "beside a gain", "both kinds", "near zero", "nearer"],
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
    with_loss = _estimate(personal, item_id, **{**quiet, **changes})
    without = _estimate(personal, item_id, **{**quiet, "qol_annual": gain})
    loss = without["_total_draws"] - with_loss["_total_draws"]
    years = pg.discount_factor(personal[3][item_id].qol_years)
    mean = mean_per_year * years * SHARE
    if gain == 0.0:
        assert np.all(without["_total_draws"] == 0.0)
        _assert_an_even_guess(loss, mean)
        assert with_loss["p_benefit"] == 0.0 and with_loss["p_harm"] == 1.0
    else:
        assert np.mean(loss) == pytest.approx(mean)
        assert loss.min() > -1e-15
        assert loss.max() < 2.0 * mean + 1e-15


@pytest.mark.parametrize("mean", [-1e-3, -1e-6, -1e-12])
@pytest.mark.parametrize("n", [8, 200])
def test_a_small_named_loss_with_a_wide_spread_is_never_a_gain(mean, n):
    """Public path. Its authored draws are gains almost as often as losses."""
    effect = QolEffect(
        id="x",
        label="x",
        annual_qaly=Distribution("normal", {"mean": mean, "sd": 0.002}),
    )
    entry = replace(
        CATALOG["statin_5mg"], qol_annual=0.0, qol_effects=[effect], harm_effects=[]
    )
    draws = _qol_draws(entry, n)
    assert np.all(draws < 0.0)
    assert np.mean(draws) == pytest.approx(mean * 20.0 * SHARE)


@pytest.mark.parametrize("n", [1, 2, 7, 50_000])
def test_the_guess_averages_its_mean_whatever_the_number_of_draws(n):
    multipliers = guess_multipliers("rule:x", n)
    assert np.mean(multipliers) == pytest.approx(1.0, rel=1e-12)
    assert 0.0 < multipliers.min() <= multipliers.max() < 2.0
    assert guess_multipliers("rule:x", 0).size == 0


def test_two_guesses_do_not_move_together():
    names = [guarded.guess for _, guarded in GUESSES.values()]
    assert len(set(names)) == len(names)
    drawn = np.corrcoef([guess_multipliers(name, 50_000) for name in names])
    assert np.abs(drawn - np.eye(len(names))).max() < 0.02


# ---------------------------------------------------------------------------
# Nothing else moves
# ---------------------------------------------------------------------------


def _sampled_before(harms, seed):
    """How harms were drawn before a guess had numbers of its own: a frozen copy.

    Every loss, chance and relative risk came from one stream, in this order.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for harm in harms:
        row = {}
        names = ["annual_qaly_loss"]
        if harm.event_probability is not None and harm.event_qaly_loss is not None:
            names += ["event_probability", "event_qaly_loss"]
        if getattr(harm, "baseline_incidence", None) is not None:
            names += ["relative_risk", "chronic_annual_qaly_loss"]
        for name in names:
            distribution = getattr(harm, name)
            if distribution is None:
                continue
            draws = distribution.sample(N, random_state=rng)
            row[name] = np.clip(draws, 0, 1 if name == "event_probability" else None)
        rows.append(row)
    return rows


def test_only_the_losses_of_guesses_move():
    """All harms and rules in one stack, the hardest case: they share a stream."""
    authored = [harm for _, harm in DIRECT] + list(RULES.values())
    guarded = [guard_harm_effect(i, harm) for i, harm in DIRECT] + [
        guard_interaction_rule(rule) for rule in RULES.values()
    ]
    # A chance that is itself uncertain has to stay too. No guess has one yet.
    uncertain = Distribution("uniform", {"min": 0.0, "max": 0.01})
    chance = [h.event_probability and uncertain for h in authored]
    authored = [replace(h, event_probability=c) for h, c in zip(authored, chance)]
    guarded = [replace(h, event_probability=c) for h, c in zip(guarded, chance)]
    assert any(harm.guess is None for harm in guarded)
    for harm, old, new in zip(
        guarded, _sampled_before(authored, 5), _sampled(guarded, 5)
    ):
        for name, draws in old.items():
            same = np.array_equal(draws, getattr(new, name))
            assert same == (harm.guess is None or name not in LOSSES), (harm.id, name)


@pytest.mark.parametrize(
    "item_id",
    [
        item_id
        for item_id, entry in CATALOG.items()
        if entry.qol_annual > 0 or entry.qol_effects
    ],
)
def test_no_gain_moves(item_id):
    """Against a frozen copy of the formula, for the item's gains alone."""
    entry = CATALOG[item_id]
    entry = replace(
        entry,
        qol_annual=max(entry.qol_annual, 0.0),
        qol_penalty_annual=0.0,
        qol_effects=[e for e in entry.qol_effects if e.annual_qaly.mean > 0],
    )
    evidence = general_qol_evidence_for(
        item_id,
        residual_mode="authored",
        sleep_component_relief=entry.sleep_component_relief,
    )

    def shrunk(raw, name):
        if evidence is None or np.mean(raw) <= 0:
            return raw * entry.evidence_effect_multiplier()
        theta = evidence.transport_prior.sample(
            N, stable_seed(item_id, name, "transport")
        )
        return raw * (1.0 - evidence.shrinkage) * theta

    expected = np.zeros(N)
    if entry.qol_annual > 0:
        expected += shrunk(np.full(N, entry.qol_annual * 20.0), "qol_annual")
    rng = _entry_qol_rng(item_id, 42)
    for effect in entry.qol_effects:
        seed = int(rng.integers(0, np.iinfo(np.uint32).max))
        raw = effect.annual_qaly.sample(N, random_state=seed) * 20.0
        expected += shrunk(raw, effect.id)
    assert np.array_equal(_qol_draws(entry), expected)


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


def _fake_estimate(item_id):
    """An item worth exactly nothing by itself, so a stack's draws are the rules'."""
    nothing = np.zeros(pg.N_SIMULATIONS)
    return {
        "name": item_id,
        "total_qaly": 0.0,
        "_total_draws": nothing,
        "_latent_total_draws": nothing,
        "_benefit_overlap_qaly": 0.0,
        "_non_sleep_benefit_overlap_qaly": 0.0,
    }


def test_a_personal_stack_is_charged_a_guessed_rule_once(personal, monkeypatch):
    monkeypatch.setattr(pg, "N_SIMULATIONS", N)
    context, _, _, specs = personal
    context = replace(context, overlap_mode="legacy_rank_retention")
    estimates = {item_id: _fake_estimate(item_id) for item_id in SEDATIVES}

    def draws(ids):
        return pg.evaluate_protocol_state(ids, estimates, specs, context)["_draws"]

    years = {
        i: pg.resolve_stack_spec(specs[i], CATALOG[i]).qol_years for i in SEDATIVES
    }
    charge = expected_stack_interaction_qaly(
        SEDATIVES, CATALOG, PROFILE, pg.QALY_DISCOUNT_RATE, item_active_years=years
    )[0]
    assert charge < 0.0
    _assert_an_even_guess(-draws(SEDATIVES), -charge)
    assert np.array_equal(draws(SEDATIVES), draws(SEDATIVES[::-1]))
    assert not np.any(draws(SEDATIVES[:1]))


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
