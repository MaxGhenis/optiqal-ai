"""Omega-3 atrial-fibrillation harm and the incident-condition harm path."""

from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as ground_up
from optiqal.analyzer import AnalysisConfig, Decision, analyze
from optiqal.catalog import (
    AF_BASELINE_INCIDENCE_NORWAY_2014,
    AF_CHRONIC_ANNUAL_QALY_LOSS,
    CATALOG,
    OMEGA3_AF_DOSE_BAND_GROUP,
    OMEGA3_AF_RR_OVER_1G,
    OMEGA3_AF_RR_UP_TO_1G,
    simulate_catalog_entry,
)
from optiqal.combination import combined_harm_model
from optiqal.harm_annotations import (
    DIRECT_HARM_EVIDENCE,
    guard_harm_effect,
    item_harm_evidence_payload,
)
from optiqal.intervention import AgeBandedIncidence, Distribution, HarmEffect
from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    HARM_UTILITY_WEIGHT_IDS,
    build_additional_specs,
    build_specs,
    direct_harm_utility_lineage,
    estimate_item,
    load_baseline,
    load_protocol_items,
    resolve_protocol_context,
    simulate_structured_qaly,
)
from optiqal.protocol_overlap import ProtocolInteractionEvaluator
from optiqal.reference_case import PUBLIC_HEALTH_UTILITY_WEIGHTS
from optiqal.simulate import QalyDraws, expected_incident_condition_loss
from optiqal.sleep_stack import SleepStackEvaluator
from optiqal.stack_interactions import (
    _baseline_survival,
    covered_dose_shares,
    dose_band_refund_qaly,
    expected_stack_interaction_qaly,
    shared_dose_bands,
    stack_exposure,
    stack_harm_qaly,
)

OMEGA3_IDS = sorted(item_id for item_id in CATALOG if item_id.startswith("omega3"))


def _profile(age: int = 40, sex: str = "male") -> Profile:
    return Profile(
        age=age,
        sex=sex,
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="active",
    )


def _af_harm(item_id: str) -> HarmEffect:
    return next(
        h for h in CATALOG[item_id].harm_effects if h.id == "atrial_fibrillation"
    )


# ---------------------------------------------------------------------------
# Inputs carry their sourced values
# ---------------------------------------------------------------------------


def test_every_omega3_item_carries_its_dose_band_against_no_omega3():
    assert OMEGA3_IDS == ["omega3_clo", "omega3_epa_2g"]
    clo, epa = _af_harm("omega3_clo"), _af_harm("omega3_epa_2g")
    assert clo.relative_risk is OMEGA3_AF_RR_UP_TO_1G
    assert epa.relative_risk is OMEGA3_AF_RR_OVER_1G
    for harm in (clo, epa):
        assert harm.baseline_incidence is AF_BASELINE_INCIDENCE_NORWAY_2014
        assert harm.dose_band_group == OMEGA3_AF_DOSE_BAND_GROUP


def _af_loss(relative_risk: float, years: float, n: int = 60) -> float:
    """Independent loss at a constant dose band for the first ``years`` years."""
    survival = 0.985 ** np.arange(n)
    exposure = np.clip(years - np.arange(n), 0.0, 1.0)
    return expected_incident_condition_loss(
        survival[None, :],
        exposure,
        0.97 ** np.arange(n),
        AF_BASELINE_INCIDENCE_NORWAY_2014.rates(40 + np.arange(n), "male"),
        np.array([relative_risk]),
        np.array([0.0159]),
    )[0]


def _refund(item_ids, years=None, n: int = 60) -> float:
    value, _ = dose_band_refund_qaly(
        item_ids,
        CATALOG,
        _profile(40),
        0.985 ** np.arange(n),
        0.97 ** np.arange(n),
        item_active_years=years,
    )
    return value


def test_a_stack_pays_for_its_highest_omega3_dose_band_once():
    """Own harms less the refund equal the band the stack is in, in any state."""
    low, high = (_af_harm(i).relative_risk.mean for i in OMEGA3_IDS)
    assert high > low > 1.0
    assert _refund(["omega3_clo"]) == _refund(["omega3_epa_2g"]) == 0.0
    both = _af_loss(low, 60) + _af_loss(high, 60) - _refund(OMEGA3_IDS)
    assert both == pytest.approx(_af_loss(high, 60), rel=1e-12)
    # High-EPA alone carries the whole >1 g/d band, not the step from CLO's.
    assert _af_loss(high, 60) > 1.2 * (_af_loss(high, 60) - _af_loss(low, 60))


def test_the_dose_band_follows_who_is_still_taking_what():
    """High-EPA for 10 years beside CLO for 60: high band, then low band."""
    low, high = (_af_harm(i).relative_risk.mean for i in OMEGA3_IDS)
    years = {"omega3_clo": 60.0, "omega3_epa_2g": 10.0}
    net = _af_loss(low, 60) + _af_loss(high, 10) - _refund(OMEGA3_IDS, years)
    # More than ten years of the high band alone, less than sixty.
    assert _af_loss(high, 10) < net < _af_loss(high, 60)
    # Where the longer course is also the higher band, the shorter adds nothing.
    years = {"omega3_clo": 10.0, "omega3_epa_2g": 60.0}
    net = _af_loss(low, 10) + _af_loss(high, 60) - _refund(OMEGA3_IDS, years)
    assert net == pytest.approx(_af_loss(high, 60), rel=1e-12)


@pytest.mark.parametrize("clo_years", [3.0, 2.5])
@pytest.mark.parametrize("part", [0.25, 0.5, 0.9])
def test_the_dose_band_is_exact_within_a_year(clo_years, part):
    """Stopping high-EPA partway through a year leaves the low band for the rest.

    Within one year the stack's charge moves in a straight line from CLO alone
    to the high band, for as long as CLO is still being taken.
    """
    low, high = (_af_harm(i).relative_risk.mean for i in OMEGA3_IDS)

    def net(epa_years):
        years = {"omega3_clo": clo_years, "omega3_epa_2g": epa_years}
        own = _af_loss(low, clo_years) + _af_loss(high, epa_years)
        return own - _refund(OMEGA3_IDS, years)

    end = min(clo_years, 1.0)
    straight = (1 - part) * net(1e-12) + part * net(end)
    assert net(part * end) == pytest.approx(straight, rel=1e-5)
    # Both stopping on the same day is the high band until then.
    years = dict.fromkeys(OMEGA3_IDS, part)
    both = _af_loss(low, part) + _af_loss(high, part) - _refund(OMEGA3_IDS, years)
    assert both == pytest.approx(_af_loss(high, part), rel=1e-12)


@pytest.mark.parametrize(
    "charges",
    [
        {},
        {"omega3_clo": {}, "omega3_epa_2g": {OMEGA3_AF_DOSE_BAND_GROUP: -0.01}},
    ],
)
def test_an_item_that_gets_something_back_needs_its_charge(charges):
    """A missing charge can't be replaced by a modeled loss, which can be larger."""
    with pytest.raises(KeyError):
        dose_band_refund_qaly(
            OMEGA3_IDS,
            CATALOG,
            _profile(70),
            np.ones(30),
            np.ones(30),
            item_dose_band_harms=charges,
        )


@settings(max_examples=100, deadline=None)
@given(years=st.lists(st.floats(0.1, 30.0), min_size=2, max_size=2).map(sorted))
@example(years=[0.38887985413408416, 0.946538700428486])
def test_a_dose_the_higher_one_outlasts_is_covered_exactly(years):
    """Not to a rounding error, which would leave a made-up chance of harm."""
    bands = shared_dose_bands(
        OMEGA3_IDS,
        CATALOG,
        _profile(70),
        0.985 ** np.arange(30),
        0.97 ** np.arange(30),
        item_active_years=dict(zip(OMEGA3_IDS, years)),
    )
    shares = {band.item_id: band.covered_share for band in bands}
    assert shares == {"omega3_clo": 1.0, "omega3_epa_2g": 0.0}


@pytest.mark.parametrize("clo_years", [None, 25.0])
def test_the_draws_and_the_means_charge_a_stack_the_same(clo_years):
    """Draws leave out what is covered. Means charge every dose and refund it."""
    years = {"omega3_epa_2g": 10.0}
    if clo_years is not None:
        years["omega3_clo"] = clo_years
    clo, epa = -np.array([0.0, 0.001, 0.005]), -np.array([0.002, 0.003, 0.01])
    group = OMEGA3_AF_DOSE_BAND_GROUP
    charged = stack_harm_qaly(
        OMEGA3_IDS,
        CATALOG,
        _profile(70),
        item_active_years=years,
        item_dose_band_harms={
            "omega3_clo": {group: clo},
            "omega3_epa_2g": {group: epa},
        },
    )
    shares = covered_dose_shares(
        OMEGA3_IDS,
        CATALOG,
        _profile(70),
        *stack_exposure(_profile(70), 0.03),
        item_active_years=years,
    )
    assert list(shares) == ["omega3_clo"]
    share = shares["omega3_clo"][group]
    assert 0.0 < share < 1.0
    np.testing.assert_allclose(charged, (1.0 - share) * clo + epa, atol=1e-18)
    with pytest.raises(KeyError):
        stack_harm_qaly(
            OMEGA3_IDS,
            CATALOG,
            _profile(70),
            item_dose_band_harms={"omega3_clo": {group: clo}},
        )
    means = {"omega3_clo": {group: clo.mean()}, "omega3_epa_2g": {group: epa.mean()}}
    refund = expected_stack_interaction_qaly(
        OMEGA3_IDS,
        CATALOG,
        _profile(70),
        item_active_years=years,
        item_dose_band_harms=means,
    )[0]
    assert charged.mean() == pytest.approx(clo.mean() + epa.mean() + refund)


def test_kept_shares_outlive_a_change_to_the_catalog(monkeypatch):
    """The evaluator answers by the harms it was made with, new questions too."""
    clo, epa = OMEGA3_IDS
    entry = replace(CATALOG[epa], harm_effects=list(CATALOG[epa].harm_effects))
    monkeypatch.setitem(CATALOG, epa, entry)
    evaluator = ProtocolInteractionEvaluator({}, {}, _profile(70), 0.03, "component")
    first = evaluator.covered_dose_shares([clo, epa])
    assert first[clo][OMEGA3_AF_DOSE_BAND_GROUP] == 1.0
    entry.harm_effects.clear()
    assert evaluator.covered_dose_shares([clo, epa]) == first
    # One answer for the set, whatever its order.
    assert evaluator.covered_dose_shares([epa, clo]) is evaluator.covered_dose_shares(
        [clo, epa]
    )
    assert evaluator.covered_dose_shares([epa, clo]) == first
    # What an answer rests on stays as it is, and so does the answer.
    for name in ("profile", "discount_rate", "active_years"):
        with pytest.raises(AttributeError):
            setattr(evaluator, name, None)
    for kept in (evaluator.active_years, first, first[clo]):
        before = dict(kept)
        for change in (dict.update, type(kept).__init__):
            with contextlib.suppress(TypeError):
                change(kept, {OMEGA3_AF_DOSE_BAND_GROUP: 0.5})
        assert dict(kept) == before


def test_the_doses_of_one_exposure_describe_one_condition():
    """The shares price every dose with one incidence and one yearly loss."""
    groups = {}
    for entry in CATALOG.values():
        for harm in entry.harm_effects:
            if harm.dose_band_group is not None:
                groups.setdefault(harm.dose_band_group, []).append(harm)
    assert {group: len(harms) for group, harms in groups.items()} == {
        OMEGA3_AF_DOSE_BAND_GROUP: 2
    }
    first, second = groups[OMEGA3_AF_DOSE_BAND_GROUP]
    assert first.baseline_incidence == second.baseline_incidence
    assert first.chronic_annual_qaly_loss == second.chronic_annual_qaly_loss


def test_an_item_holds_one_dose_of_an_exposure():
    low, high = (CATALOG[item_id].harm_effects[0] for item_id in OMEGA3_IDS)
    entry = replace(CATALOG["omega3_clo"], harm_effects=[low, replace(high, id="b")])
    with pytest.raises(ValueError, match="one dose"):
        entry.to_intervention()


@pytest.mark.parametrize("age", [99, 100, 120])
def test_both_doses_at_the_end_of_the_modeled_ages(age):
    """No modeled year is left at 100, so there is no harm to charge or refund."""
    entries = {item_id: CATALOG[item_id] for item_id in OMEGA3_IDS}
    config = AnalysisConfig(profile=_profile(age), n_simulations=50)
    result = analyze(
        config,
        current_stack=OMEGA3_IDS,
        decisions=[Decision("drop", item_id=OMEGA3_IDS[0], label="x")],
        catalog_entries=entries,
    )
    assert (result.current_stack_total_qaly == 0.0) == (age >= 100)
    assert (result.decisions[0]["total_qaly"] == 0.0) == (age >= 100)


def _refund_of_charges(charges, years=None, age=70):
    return dose_band_refund_qaly(
        OMEGA3_IDS,
        CATALOG,
        _profile(age),
        0.985 ** np.arange(100 - age),
        0.97 ** np.arange(100 - age),
        item_active_years=years,
        item_dose_band_harms={
            item_id: {OMEGA3_AF_DOSE_BAND_GROUP: charge}
            for item_id, charge in zip(OMEGA3_IDS, charges)
        },
    )[0]


@settings(max_examples=60, deadline=None)
@given(
    clo=st.floats(0.0, 0.01),
    epa=st.floats(0.0, 0.04),
    clo_years=st.floats(0.1, 30.0),
    epa_years=st.floats(0.1, 30.0),
)
def test_the_refund_never_exceeds_what_the_lower_band_paid(
    clo, epa, clo_years, epa_years
):
    """Whatever each item was charged, and however long each is taken."""
    years = {"omega3_clo": clo_years, "omega3_epa_2g": epa_years}
    refund = _refund_of_charges((-clo, -epa), years)
    assert 0.0 <= refund <= clo
    if clo_years <= epa_years:
        assert refund == pytest.approx(clo)


@pytest.mark.parametrize("sleep_signal", [0.0, 1.0])
@pytest.mark.parametrize("age", [40, 65])
def test_a_personal_stack_is_charged_for_the_high_band_alone(
    age, sleep_signal, monkeypatch
):
    """Simulated charges less the refund, poor sleep's extra deaths included."""
    monkeypatch.setattr(ground_up, "N_SIMULATIONS", 2_000)
    context = resolve_protocol_context(None)
    context = replace(context, profile=_profile(age))
    baseline = load_baseline(context)
    items = {item["id"]: item for item in load_protocol_items(context)}
    spec = build_specs(baseline, context)["omega3_clo"]
    spec = replace(spec, observed_hr=0.99, log_sd=0.08, qol_years=15)
    sleep = replace(
        ground_up.protocol_sleep_estimate_from_baseline_dict(baseline),
        mortality_signal=sleep_signal,
    )
    monkeypatch.setattr(
        ground_up, "protocol_sleep_estimate_from_baseline_dict", lambda _: sleep
    )
    item = items["omega3_clo"]
    estimates = {
        item_id: estimate_item(
            {**item, "id": item_id}, spec, baseline, context, include_draws=True
        )
        for item_id in OMEGA3_IDS
    }
    evaluator = ProtocolInteractionEvaluator(
        estimates, dict.fromkeys(OMEGA3_IDS, 15.0), _profile(age), 0.03, "component"
    )
    rows = evaluator.evaluate(OMEGA3_IDS)[1]
    refund = sum(
        row["penalty_qaly"] for row in rows if row["id"].startswith("dose_band:")
    )
    draws = {
        item_id: estimates[item_id]["_qaly_draws"].dose_band_charges[
            OMEGA3_AF_DOSE_BAND_GROUP
        ]
        for item_id in OMEGA3_IDS
    }
    low, high = (draws[item_id].mean() for item_id in OMEGA3_IDS)
    assert high < low < 0.0
    assert low + high + refund == pytest.approx(high, abs=1e-12)

    # In every draw of a state, too. A charge that the high band covers doesn't even
    # change which draws of the items go together.
    specs = dict.fromkeys(OMEGA3_IDS, spec)
    estimates, free = (
        {
            item_id: _with_draws(
                estimates[item_id],
                estimates[item_id]["_qaly_draws"].rest,
                (clo_charge if item_id == "omega3_clo" else 1.0) * draws[item_id],
            )
            for item_id in OMEGA3_IDS
        }
        for clo_charge in (1.0, 0.0)
    )
    for mode in ("component", "legacy_rank_retention"):
        in_mode = replace(context, overlap_mode=mode)
        for left_out in ([], ["omega3_clo"]):
            charged, uncharged = (
                _state_draws(rows, left_out, specs, in_mode)
                for rows in (estimates, free)
            )
            assert np.std(charged) > 0.0
            np.testing.assert_array_equal(charged, uncharged)
        evaluator = ProtocolInteractionEvaluator(
            free, dict.fromkeys(OMEGA3_IDS, 15.0), _profile(age), 0.03, mode
        )
        paired = sum(
            ground_up.latent_protocol_item_draws(
                item_id, free[item_id], legacy_entry=evaluator.legacy_entry(item_id)
            )
            for item_id in OMEGA3_IDS
        )
        both = _state_draws(estimates, [], specs, in_mode)
        assert np.std(both - paired) < 1e-12


def _with_draws(estimate, rest, charge):
    """An estimate with these draws, and no gain for another item to overlap."""
    draws = QalyDraws(rest, {OMEGA3_AF_DOSE_BAND_GROUP: charge})
    return {
        **{key: estimate[key] for key in estimate if "latent" not in key},
        "_qaly_draws": draws,
        "_total_draws": draws.net(),
        "_benefit_overlap_qaly": 0.0,
        "_non_sleep_benefit_overlap_qaly": 0.0,
    }


def _state_draws(estimates, left_out, specs, context):
    """A state's draws, the same from the search as from the state itself."""
    ids = [item_id for item_id in OMEGA3_IDS if item_id not in left_out]
    state = ground_up.evaluate_protocol_state(ids, estimates, specs, context)["_draws"]
    search = SleepStackEvaluator([], ids, estimates, specs, context)
    np.testing.assert_allclose(search.state_draws(range(len(ids))), state, atol=1e-15)
    assert search.mean_qaly(range(len(ids))) == pytest.approx(state.mean(), abs=1e-15)
    return state


@pytest.mark.parametrize("mode", ["component", "legacy_rank_retention"])
@pytest.mark.parametrize(
    "sign, sedatives",
    [(0, ()), (0, ("trazodone_50mg", "doxepin_3mg")), (1, ()), (-1, ())],
)
@pytest.mark.parametrize("age", [None, 40, 84])
def test_the_sign_of_a_personal_effect_beside_a_covered_harm(
    mode, sign, sedatives, age, monkeypatch
):
    """No effect is no chance of any, and the smallest effect counts in full.

    How sums round depends on the person. Charging the harm and giving it back shows
    in the default person's draws, and in the averages of a 40-year-old. The two
    sedatives set off a rule that the item has no part in. Its loss is too large for
    the smallest effect to show next to it. At 84, giving the harm back inside that
    loss and taking it off again shows too.
    """
    monkeypatch.setattr(ground_up, "N_SIMULATIONS", 2_000)
    context = replace(resolve_protocol_context(None), overlap_mode=mode)
    if age is not None:
        context = replace(context, profile=_profile(age))
    baseline = load_baseline(context)
    items = {item["id"]: item for item in load_protocol_items(context)}
    clo, epa = OMEGA3_IDS
    spec = replace(build_specs(baseline, context)[clo], observed_hr=1.0, qol_years=15)
    specs = dict.fromkeys((*OMEGA3_IDS, *sedatives), spec)
    estimates, charges = {}, {}
    for item_id in OMEGA3_IDS:
        estimates[item_id] = estimate_item(
            {**items[clo], "id": item_id}, spec, baseline, context, include_draws=True
        )
        charges[item_id] = estimates[item_id]["_qaly_draws"].dose_band_charges[
            OMEGA3_AF_DOSE_BAND_GROUP
        ]
    # The smallest number that a sum of this size can still show.
    effect = sign * np.spacing(np.abs(charges[epa]).max())
    for item_id, rest in ((clo, effect), (epa, 0.0)):
        estimates[item_id] = _with_draws(
            estimates[item_id], np.full(2_000, rest), charges[item_id]
        )
    for item_id in sedatives:
        estimates[item_id] = _with_draws(
            estimates[epa], np.zeros(2_000), np.zeros(2_000)
        )
    if sedatives:
        state = ground_up.evaluate_protocol_state(sedatives, estimates, specs, context)
        assert state["_total_qaly_raw"] < 0.0

    for status, change in (("taking", -sign), ("considering", sign)):
        rows = ground_up.build_state_marginal_decision_table(
            [
                {"id": clo, "status": status},
                *({"id": other, "status": "taking"} for other in (epa, *sedatives)),
            ],
            estimates,
            specs,
            context,
        )
        row = next(row for row in rows if row["id"] == clo)
        assert row["p_positive"] == (change > 0)
        assert row["delta_sd"] == 0.0
    search = SleepStackEvaluator([epa, *sedatives], [clo], estimates, specs, context)
    change = search.state_draws([0]) - search.state_draws([])
    np.testing.assert_array_equal(np.sign(change), sign)
    assert np.sign(search.mean_qaly([0]) - search.mean_qaly([])) == sign


def test_the_personal_path_charges_the_published_risk_in_full():
    """Against the loss worked out here, for an item with no effect on deaths."""
    profile = _profile(65)
    context = resolve_protocol_context(None)
    spec = replace(
        build_specs(load_baseline(context), context)["omega3_clo"],
        observed_hr=1.0,
        qol_years=15,
    )
    simulated = simulate_structured_qaly(spec, "omega3_clo", profile=profile)
    survival = _baseline_survival(profile)
    years = np.arange(len(survival))
    risks = OMEGA3_AF_RR_UP_TO_1G.sample(4_000, random_state=np.random.default_rng(1))
    losses = expected_incident_condition_loss(
        survival[None, :],
        (years < 15).astype(float),
        1.03**-years,
        AF_BASELINE_INCIDENCE_NORWAY_2014.rates(65 + years, "male"),
        risks,
        np.full(len(risks), 0.0159),
    )
    assert simulated["direct_harm_qaly"] == pytest.approx(-losses.mean(), rel=0.05)


def test_the_lineage_describes_the_harm_it_belongs_to():
    condition = direct_harm_utility_lineage("omega3_clo")["atrial_fibrillation"]
    (weight,) = condition["utility_lineage"].values()
    assert weight["reference_case_status"] == "reference_case"
    assert "with the condition" in weight["lineage_note"]
    yearly = direct_harm_utility_lineage("trazodone_50mg")["daytime_sedation"]
    for weight in yearly["utility_lineage"].values():
        assert weight["reference_case_status"] == "fallback"
        assert "anchors the size" in weight["lineage_note"]


def test_a_combined_simulation_charges_the_highest_band_once():
    low, high = (CATALOG[item_id].to_intervention() for item_id in OMEGA3_IDS)
    assert combined_harm_model([low, high]) == high.harm_model
    assert combined_harm_model([high, low]) == high.harm_model


def test_a_dose_band_group_needs_an_incident_condition():
    with pytest.raises(ValueError, match="dose_band_group"):
        HarmEffect(id="x", dose_band_group="g")


def test_af_relative_risks_reproduce_gencer_2021():
    """Median is the published HR; the 95% interval width matches the CI.

    The published CIs are not exactly symmetric on the log scale, so each
    bound is reproduced to within 2%.
    """
    for dist, (point, low, high) in (
        (OMEGA3_AF_RR_UP_TO_1G, (1.12, 1.03, 1.22)),
        (OMEGA3_AF_RR_OVER_1G, (1.49, 1.04, 2.15)),
    ):
        mu, sd = dist.params["log_mean"], dist.params["log_sd"]
        lower, upper = np.exp(mu - 1.959964 * sd), np.exp(mu + 1.959964 * sd)
        assert np.exp(mu) == pytest.approx(point)
        assert upper / lower == pytest.approx(high / low, rel=1e-6)
        assert lower == pytest.approx(low, rel=0.02)
        assert upper == pytest.approx(high, rel=0.02)


def test_af_incidence_table_is_kjerpeseth_2014():
    table = AF_BASELINE_INCIDENCE_NORWAY_2014
    ages = np.array([18, 44, 45, 64, 65, 84, 85, 99])
    np.testing.assert_allclose(
        table.rates(ages, "male") * 1e5, [35, 35, 291, 291, 2125, 2125, 6195, 6195]
    )
    np.testing.assert_allclose(
        table.rates(ages, "female") * 1e5, [9, 9, 105, 105, 1231, 1231, 4066, 4066]
    )
    # Below the first band the first band's rate applies.
    assert table.rates(np.array([10]), "male")[0] == pytest.approx(35e-5)


def test_af_loss_matches_the_registered_utility_weight():
    weight_ids = HARM_UTILITY_WEIGHT_IDS["atrial_fibrillation"]
    weight = PUBLIC_HEALTH_UTILITY_WEIGHTS[weight_ids[0]]
    assert weight.instrument == "eq_5d"
    assert AF_CHRONIC_ANNUAL_QALY_LOSS.params["mean"] == weight.value
    assert weight.lower == pytest.approx(0.0159 - 1.96 * 0.0036, abs=1e-4)
    assert weight.upper == pytest.approx(0.0159 + 1.96 * 0.0036, abs=1e-4)


def test_incident_harm_fields_go_together():
    with pytest.raises(ValueError):
        HarmEffect(id="x", relative_risk=OMEGA3_AF_RR_UP_TO_1G)
    with pytest.raises(ValueError):
        AgeBandedIncidence(male=((40, 0.1), (18, 0.2)), female=((18, 0.1),), source="s")
    with pytest.raises(ValueError):
        AgeBandedIncidence(male=((18, 1.5),), female=((18, 0.1),), source="s")


# ---------------------------------------------------------------------------
# The guard never shrinks a sourced harm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item_id", OMEGA3_IDS)
def test_af_harm_is_sourced_and_never_shrunk(item_id):
    evidence = DIRECT_HARM_EVIDENCE[(item_id, "atrial_fibrillation")]
    assert evidence.sourced
    harm = _af_harm(item_id)
    assert guard_harm_effect(item_id, harm) is harm
    payload = item_harm_evidence_payload(item_id, CATALOG[item_id].harm_effects)
    assert payload[0]["classification"] == "sourced"
    assert payload[0]["multiplier"] == 1.0


def test_higher_dose_band_charges_more_af_harm():
    rows = {
        item_id: simulate_catalog_entry(
            CATALOG[item_id], _profile(), n_simulations=2000, random_state=3
        )[0]
        for item_id in OMEGA3_IDS
    }
    assert (
        rows["omega3_epa_2g"]["direct_harm_qaly"]
        < rows["omega3_clo"]["direct_harm_qaly"]
        < 0
    )


def test_af_harm_grows_with_age_and_is_larger_in_men():
    entry = CATALOG["omega3_epa_2g"]
    young = simulate_catalog_entry(
        entry, _profile(30), n_simulations=1000, random_state=4
    )
    old = simulate_catalog_entry(
        entry, _profile(60), n_simulations=1000, random_state=4
    )
    woman = simulate_catalog_entry(
        entry, _profile(60, "female"), n_simulations=1000, random_state=4
    )
    # Per remaining year of exposure the older profile carries more excess AF.
    assert old[0]["direct_harm_qaly"] / 40 < young[0]["direct_harm_qaly"] / 70
    assert woman[0]["direct_harm_qaly"] > old[0]["direct_harm_qaly"]


def test_ground_up_omega3_items_carry_the_sourced_af_harm():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    items = {item["id"]: item for item in load_protocol_items(context)}
    specs = dict(build_specs(baseline, context))
    specs.update(build_additional_specs(baseline, context))
    present = [item_id for item_id in OMEGA3_IDS if item_id in items]
    if not present:
        pytest.skip("no omega-3 item in the fixture protocol")
    for item_id in present:
        estimate = estimate_item(items[item_id], specs[item_id], baseline, context)
        assert estimate["direct_harm_qaly"] < 0
        row = estimate["harm_evidence"][0]
        assert (row["id"], row["classification"]) == ("atrial_fibrillation", "sourced")
        assert row["multiplier"] == 1.0
        assert "atrial_fibrillation" in str(estimate["qaly_lineage"])


# ---------------------------------------------------------------------------
# The incident-condition loss
# ---------------------------------------------------------------------------


def test_incident_condition_loss_closed_form():
    survival = np.array([[1.0, 0.9, 0.8]])
    exposure = np.array([1.0, 1.0, 0.0])
    discount = np.array([1.0, 0.5, 0.25])
    incidence = np.array([0.1, 0.2, 0.4])
    loss = expected_incident_condition_loss(
        survival, exposure, discount, incidence, np.array([1.5]), np.array([0.02])
    )
    # Condition-free shares without and with the intervention (RR 1.5 on the
    # yearly hazard while exposed; baseline onset continues in year 3).
    free_without = np.array([0.9, 0.9 * 0.8, 0.9 * 0.8 * 0.6])
    free_with = np.array([0.85, 0.85 * 0.7, 0.85 * 0.7 * 0.6])
    excess = free_without - free_with
    np.testing.assert_allclose(excess, [0.05, 0.125, 0.075])
    expected = 0.02 * np.sum(discount * survival[0] * excess)
    assert loss[0] == pytest.approx(expected)
    # Onset stops with exposure; the excess cases keep costing QALYs, and
    # shrink only as people who would have got the condition anyway do.
    assert excess[2] == pytest.approx(excess[1] * 0.6)
    # The pre-fix formula charged everyone, including people who get the
    # condition anyway: 1 - prod(1 - q) with q = [0.05, 0.10, 0].
    uncorrected = 0.02 * np.sum(
        discount * survival[0] * (1 - np.cumprod(1 - np.array([0.05, 0.10, 0.0])))
    )
    assert loss[0] < uncorrected


def test_incident_condition_loss_matches_a_microsimulation():
    """People who develop the condition anyway gain no excess case."""
    rng = np.random.default_rng(11)
    n_people, n_years = 200_000, 30
    incidence = np.linspace(0.005, 0.08, n_years)
    rr = 1.8
    exposure = (np.arange(n_years) < 20).astype(float)
    u = rng.random((n_people, n_years))
    hazard_with = incidence * (1 + exposure * (rr - 1))
    onset_without = np.cumsum(u < incidence, axis=1) > 0
    onset_with = np.cumsum(u < hazard_with, axis=1) > 0
    simulated_excess = onset_with.mean(axis=0) - onset_without.mean(axis=0)
    survival = np.ones((1, n_years))
    discount = np.ones(n_years)
    loss = expected_incident_condition_loss(
        survival, exposure, discount, incidence, np.array([rr]), np.array([1.0])
    )[0]
    assert loss == pytest.approx(simulated_excess.sum(), rel=0.02)
    # Charging the excess hazard to everyone would overstate it here.
    q = incidence * (rr - 1) * exposure
    assert np.sum(1 - np.cumprod(1 - q)) > 1.15 * loss


positive_vectors = st.lists(st.floats(0.0, 0.2), min_size=1, max_size=12)


@settings(max_examples=80, deadline=None, derandomize=True, database=None)
@given(
    incidence=positive_vectors,
    rr_low=st.floats(0.5, 3.0),
    rr_step=st.floats(0.0, 1.0),
    loss=st.floats(0.0, 0.05),
    scale=st.floats(0.0, 1.0),
    exposure_years=st.integers(0, 12),
)
def test_incident_condition_loss_properties(
    incidence, rr_low, rr_step, loss, scale, exposure_years
):
    n = len(incidence)
    incidence = np.array(incidence)
    survival = np.cumprod(np.full(n, 0.97))[None, :]
    discount = 0.97 ** np.arange(n)
    exposure = (np.arange(n) < exposure_years).astype(float)

    def value(rr, chronic):
        return expected_incident_condition_loss(
            survival, exposure, discount, incidence, np.array([rr]), np.array([chronic])
        )[0]

    low = value(rr_low, loss)
    high = value(rr_low + rr_step, loss)
    assert low >= 0
    assert high >= low - 1e-15  # monotone in the relative risk
    if rr_low <= 1.0:
        assert low == 0.0  # no excess onset, never a benefit
    if exposure_years == 0:
        assert low == 0.0
    assert value(rr_low, loss * scale) == pytest.approx(scale * low, abs=1e-15)
    # The excess never exceeds the baseline condition-free share S0: only
    # people who would stay free of the condition can gain an excess case.
    free_without = np.cumprod(1 - incidence)
    ceiling = loss * np.sum(discount * survival[0] * free_without)
    assert high <= ceiling + 1e-15
    # With an overwhelming relative risk everyone still free in the first
    # exposed year with nonzero incidence gets the condition then: the excess
    # is S0 from there on, never 1. (Incidence below 1e-4 is zeroed so a
    # finite relative risk saturates the first such year.)
    coarse = np.where(incidence < 1e-4, 0.0, incidence)
    exposed_onset = np.flatnonzero((exposure > 0) & (coarse > 0))
    if exposed_onset.size:
        first = exposed_onset[0]
        saturated = expected_incident_condition_loss(
            survival,
            exposure,
            discount,
            coarse,
            np.array([2.0 / coarse[first]]),
            np.array([loss]),
        )[0]
        coarse_free = np.cumprod(1 - coarse)
        limit = loss * np.sum((discount * survival[0] * coarse_free)[first:])
        assert saturated == pytest.approx(limit, rel=1e-9, abs=1e-15)


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(
    incidence=st.lists(st.floats(0.0, 0.2), min_size=1, max_size=15),
    rr_first=st.floats(1.0, 2.0),
    rr_step=st.floats(1.0, 2.0),
)
def test_incident_condition_increments_telescope(incidence, rr_first, rr_step):
    """RR a, then RR b/a on the incidence a*h, charges RR b on h exactly.

    With lifelong exposure to the first intervention its background hazard
    really is a*h in every year, so the two increments must add up to the
    single step from h to b*h (the CLO plus high-EPA case).
    """
    n = len(incidence)
    incidence = np.array(incidence)
    survival = np.cumprod(np.full(n, 0.98))[None, :]
    discount = 0.97 ** np.arange(n)
    exposure = np.ones(n)

    def charge(rates, rr):
        return expected_incident_condition_loss(
            survival, exposure, discount, rates, np.array([rr]), np.array([0.02])
        )[0]

    first = charge(incidence, rr_first)
    second = charge(incidence * rr_first, rr_step)
    assert first + second == pytest.approx(
        charge(incidence, rr_first * rr_step), rel=1e-9, abs=1e-15
    )


def test_other_harms_keep_their_draws_when_an_incident_harm_is_added():
    """Incident parameters are drawn after, and only for, incident harms."""
    entry = CATALOG["trazodone_50mg"]
    extra = replace(
        entry,
        harm_effects=[
            *entry.harm_effects,
            HarmEffect(
                id="zero_risk_condition",
                baseline_incidence=AF_BASELINE_INCIDENCE_NORWAY_2014,
                relative_risk=Distribution("point", {"value": 1.0}),
                chronic_annual_qaly_loss=AF_CHRONIC_ANNUAL_QALY_LOSS,
            ),
        ],
    )
    base, with_extra = (
        simulate_catalog_entry(item, _profile(), n_simulations=300, random_state=6)
        for item in (entry, extra)
    )
    np.testing.assert_array_equal(with_extra[1].net(), base[1].net())
    assert base[0]["direct_harm_qaly"] != 0
