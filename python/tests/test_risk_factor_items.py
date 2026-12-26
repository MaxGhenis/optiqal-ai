"""The cholesterol and blood-pressure items of the personal protocol, end to end."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from population_reference import person_rate

from optiqal import cardiometabolic, harm_annotations, lifecycle, simulate
from optiqal import protocol_ground_up as pgu
from optiqal.cardiometabolic import RISK_FACTOR_EFFECTS, RISK_FACTOR_SEED
from optiqal.catalog import CATALOG
from optiqal.harm_annotations import (
    NEGATIVE_QOL_EVIDENCE,
    HarmEvidence,
    guess_multipliers,
)
from optiqal.intervention import Distribution, HarmEffect, Intervention
from optiqal.profile import Profile
from optiqal.protocol_overlap import RISK_FACTOR_POOL, ProtocolInteractionEvaluator
from optiqal.protocol_personalization import protocol_metadata_from_specs
from optiqal.sleep_stack import SleepStackEvaluator, optimize_sleep_stack

ITEMS = sorted(RISK_FACTOR_EFFECTS)
STATIN, GARLIC, COCOA = "statin_5mg", "garlic_1200", "cocoa_flavanols_500"
MAGNESIUM, CITRATE = "magnesium_200", "magnesium_citrate_150"
DAYS = 365.25
# What rosuvastatin 5 mg leaves of LDL: it takes off 39.12%.
LEFT = 0.6088


@pytest.fixture(autouse=True)
def few_simulations(monkeypatch):
    monkeypatch.setattr(pgu, "N_SIMULATIONS", 2000)


HEALTHY = Profile(
    age=40,
    sex="male",
    bmi_category="normal",
    smoking_status="never",
    has_diabetes=False,
    activity_level="moderate",
)


@pytest.fixture
def person(tmp_path):
    """A made-up healthy man of 40, and what he takes."""

    def build(hypertension=0.0, taking=(), considering=ITEMS, **labs):
        path = tmp_path / f"protocol-{len(list(tmp_path.iterdir()))}.json"
        statuses = dict.fromkeys(considering, "considering")
        statuses |= dict.fromkeys(taking, "taking")
        path.write_text(
            json.dumps(
                {"supplements": [{"id": i, "status": s} for i, s in statuses.items()]}
            )
        )
        context = replace(
            pgu.resolve_protocol_context(None),
            protocol_json=path,
            home_sleep_study=None,
            profile=replace(
                HEALTHY,
                hypertension_probability=hypertension,
                alcohol_drinks_per_week=0,
            ),
        )
        baseline = pgu.load_baseline(context)
        labs = {"LDL": 100.0, "HbA1c": 5.3, **labs}
        baseline = {**baseline, "labs": {**dict.fromkeys(baseline["labs"]), **labs}}
        return pgu.apply_profile_inputs(context, baseline), baseline

    return build


def specs_of(context, baseline):
    return {
        **pgu.build_specs(baseline, context),
        **pgu.build_additional_specs(baseline, context),
    }


def estimates_of(context, baseline, ids=ITEMS):
    specs = specs_of(context, baseline)
    items = {item["id"]: item for item in pgu.load_protocol_items(context)}
    return {
        i: pgu.estimate_item(items[i], specs[i], baseline, context, include_draws=True)
        for i in ids
    }


def risk_part(estimate):
    return estimate["mortality_qaly"] + estimate["heart_attack_qaly"]


# ---------------------------------------------------------------------------
# Where the items start from
# ---------------------------------------------------------------------------


def test_a_statin_user_gets_the_same_value_as_a_non_user_with_the_ldl_behind_it(person):
    user = estimates_of(*person(taking=[STATIN], LDL=70.0), [STATIN, COCOA])
    other = estimates_of(*person(LDL=70.0 / LEFT), [STATIN, COCOA])
    for item_id in (STATIN, COCOA):
        np.testing.assert_allclose(
            user[item_id]["_total_draws"], other[item_id]["_total_draws"], atol=1e-13
        )
    assert user[STATIN]["risk_factors"]["ldl_without_items"] == pytest.approx(70 / LEFT)
    assert user[STATIN]["risk_factors"]["items_in_use"] == [STATIN]
    # An item that isn't taken leaves the level as it is.
    at_70 = estimates_of(*person(LDL=70.0), [STATIN])[STATIN]
    assert at_70["risk_factors"]["ldl_without_items"] == 70.0
    assert at_70["mortality_qaly"] < user[STATIN]["mortality_qaly"]


@pytest.mark.parametrize("taking", [[], [STATIN]])
def test_a_missing_ldl_takes_the_us_average_and_says_so(person, taking):
    context, baseline = person(taking=taking, LDL=None)
    missing = estimates_of(context, baseline, [STATIN, GARLIC])
    average = estimates_of(*person(LDL=pgu.REFERENCE_LABS["LDL"]), [STATIN, GARLIC])
    for item_id in (STATIN, GARLIC):
        np.testing.assert_array_equal(
            missing[item_id]["_total_draws"], average[item_id]["_total_draws"]
        )
        assert missing[item_id]["risk_factors"]["ldl_assumed"] is True
        assert average[item_id]["risk_factors"]["ldl_assumed"] is False
        text = missing[item_id]["personalization"]
        assert "Your LDL cholesterol is not measured" in text
        assert "116 mg/dL, the average of US adults" in text
    assert "lipid_labs" in pgu.needs_input_flags(baseline)


def test_the_texts_follow_the_profile_and_the_labs(person):
    def texts(*args, **kwargs):
        context, baseline = person(*args, **kwargs)
        specs = specs_of(context, baseline)
        return {i: specs[i].personalization for i in ITEMS}

    now = texts(taking=[STATIN, GARLIC], LDL=61.0)
    assert "was measured as 61 mg/dL. The model assumes that you took" in now[COCOA]
    assert f"{CATALOG[GARLIC].name} and {CATALOG[STATIN].name} then" in now[COCOA] or (
        f"{CATALOG[STATIN].name} and {CATALOG[GARLIC].name} then" in now[COCOA]
    )
    assert "about 100 mg/dL, where the model starts" in now[COCOA]
    # Magnesium does nothing to LDL.
    assert "The model assumes" not in texts(taking=[MAGNESIUM])[COCOA]
    alone = "By itself the item then lowers LDL by {} mg/dL"
    assert f"{alone.format(39)} on average. That is from the LDL without" in now[STATIN]
    assert (
        "By itself the item then raises LDL by 0.5 mg/dL and lowers systolic pressure "
        "by 1.5 mm Hg on average. That is from the LDL without" in now[GARLIC]
    )
    assert "BP status" not in now[STATIN] + now["egcg_400"]
    # What garlic takes off by itself is not what is left of it beside the statin.
    high = texts(taking=[STATIN], LDL=93.0)[GARLIC]
    assert (
        f"{alone.format(8.1)} and lowers systolic pressure by 1.5 mm Hg on average"
        in high
    )
    assert "Beside another one that lowers LDL it changes LDL by less." in high
    # The model's own rules read as such, and not as a diagnosis or a measured risk.
    for hba1c, phrase in (
        (None, "Your HbA1c is not measured, so the model takes the average US rate"),
        (5.3, "Below 5.7% the model takes about half the average US rate"),
        (6.0, "From 5.7% up the model takes about 2.5 times the average US rate"),
        (6.6, "The model counts a reading from 6.5% up as diabetes"),
    ):
        assert phrase in texts(HbA1c=hba1c)[STATIN]
    specs = specs_of(*person())
    # What of garlic's figures is thin, what is the model's own, and what speaks against it.
    for phrase in (
        "the fall was 1.5 mm Hg and not significant",
        "moves one that the review has in the wrong group",
        "The review itself prints a fall of 9.1 and a rise of 3.5",
        "192 people whose LDL was between 130 and 190 mg/dL",
        "started at 136 mg/dL on average and those on placebo at 139",
    ):
        assert phrase in specs[GARLIC].rationale
    assert "COSMOS" in specs[COCOA].rationale
    assert "a hazard ratio of 0.90 (0.78 to 1.02)" in specs[COCOA].rationale
    assert "a secondary outcome, it was 0.73 (0.54 to 0.98)" in specs[COCOA].rationale


# ---------------------------------------------------------------------------
# What they are worth
# ---------------------------------------------------------------------------


def test_with_normal_pressure_the_statin_beats_garlic_and_cocoa(person):
    for ldl in (70.0, 100.0, 125.0, 130.0, 160.0, 190.0):
        values = estimates_of(*person(LDL=ldl), [STATIN, GARLIC, COCOA])
        statin = values[STATIN]["total_qaly"]
        assert statin > values[COCOA]["total_qaly"], ldl
        assert statin > values[GARLIC]["total_qaly"], ldl


def test_garlic_with_normal_pressure_and_ldl_may_do_nothing(person):
    """1.5 mm Hg (-0.4 to 3.4), and a small rise in LDL (-7.83 to 8.79) up to 130."""
    garlic = estimates_of(*person(LDL=100.0), [GARLIC])[GARLIC]
    assert garlic["total_qaly"] > 0
    assert 0.65 < garlic["p_benefit"] < 0.95


@pytest.mark.parametrize(
    "item_id", [GARLIC, COCOA, "magnesium_200", "magnesium_citrate_150"]
)
def test_hypertension_adds_to_the_blood_pressure_items(person, item_id):
    no, unknown, yes = (
        estimates_of(*person(chance), [item_id])[item_id] for chance in (0.0, 0.3, 1.0)
    )
    assert risk_part(no) < risk_part(unknown) < risk_part(yes)
    assert yes["heart_attack_qaly"] > 0


def test_only_the_statins_harms_and_no_shrinkage_are_on_top(person):
    context, baseline = person()
    specs = specs_of(context, baseline)
    estimates = estimates_of(context, baseline)
    for item_id, estimate in estimates.items():
        assumptions = estimate["assumptions"]
        for name in (
            "observed_hr",
            "effective_observed_hr",
            "log_sd",
            "confounding_prior",
        ):
            assert assumptions[name] is None, (item_id, name)
        assert assumptions["apply_profile_effect_rules"] is False
    # Lipid need plays no part any more.
    other = {**baseline, "derived": {**baseline["derived"], "cardio_need": 0.9}}
    again = pgu.estimate_item(
        {**CATALOG_ITEM, "id": GARLIC}, specs_of(context, other)[GARLIC], other, context
    )
    assert again["total_qaly"] == estimates[GARLIC]["total_qaly"]
    assert specs[STATIN].qol_annual == 0.0
    rows = {row["id"]: row for row in estimates[STATIN]["harm_evidence"]}
    assert {row["classification"] for row in rows.values()} == {"registered"}
    assert rows.keys() == {"new_diabetes", "muscle_symptoms"}
    # In full: with no guard the same.
    assert estimates[STATIN]["direct_harm_qaly"] * DAYS == pytest.approx(-1.4, abs=0.4)
    # The public path keeps its own loss.
    assert CATALOG[STATIN].claims_qol_loss and STATIN in NEGATIVE_QOL_EVIDENCE


CATALOG_ITEM = {
    "name": "Made up",
    "status": "considering",
    "category": "supplement",
    "display_category": "supplement",
    "annual_cost": 100.0,
}


def test_diabetes_raises_the_statins_harm_with_hba1c_and_ends_it(person):
    harm = {
        hba1c: estimates_of(*person(HbA1c=hba1c), [STATIN])[STATIN]["direct_harm_qaly"]
        for hba1c in (5.3, None, 6.0, 7.0)
    }
    assert harm[6.0] < harm[None] < harm[5.3] < harm[7.0] < 0


@pytest.mark.parametrize("hba1c", [5.3, 6.5])
def test_each_harm_of_the_statin_needs_a_source_of_its_own(person, hba1c):
    """With diabetes the muscle symptoms are the only harm, and both ways they lack one."""
    estimate = estimates_of(*person(HbA1c=hba1c), [STATIN])[STATIN]
    harms = estimate["qaly_lineage"]["components"]["direct_harm"]
    assert harms["utility_lineage"]["muscle_symptoms"]["utility_lineage"] == {}
    assert ("new_diabetes" in harms["utility_lineage"]) == (hba1c < 6.5)
    assert harms["reference_case_status"] == "needs_utility_lineage"
    assert estimate["reference_case_status"] == "needs_utility_lineage"
    assert estimate["qaly_lineage"]["issues"] == [
        "direct_harm_needs_event_probability_and_utility_lineage"
    ]


@pytest.mark.parametrize(
    "basis, share, classification",
    [
        ("registered_judgment", 1.0, "registered"),
        ("authored_guess", 0.675, "unsourced"),
        # As in the catalog: the tests keep the set of harms without an entry empty.
        (None, 1.0, "unclassified"),
    ],
)
def test_a_harm_of_the_spec_is_guarded_as_the_catalogs_are(
    person, monkeypatch, basis, share, classification
):
    context, baseline = person()
    specs = specs_of(context, baseline)
    harm = HarmEffect(
        id="made_up",
        description="A made-up loss of 0.01 QALYs for half of the people.",
        event_probability=Distribution("point", {"value": 0.5}),
        event_qaly_loss=Distribution("point", {"value": 0.01}),
        max_events=1,
    )
    if basis:
        monkeypatch.setitem(
            harm_annotations.SPEC_HARM_EVIDENCE,
            (COCOA, harm.id),
            HarmEvidence(basis=basis, note="Made up.", sources=("made up",)),
        )
    item = {**CATALOG_ITEM, "id": COCOA}
    spec = replace(specs[COCOA], harm_effects=(harm,), qol_years=1)
    without = replace(spec, harm_effects=())
    with_harm, plain = (
        pgu.estimate_item(item, each, baseline, context, include_draws=True)
        for each in (spec, without)
    )
    loss = with_harm["_total_draws"] - plain["_total_draws"]
    (row,) = [row for row in with_harm["harm_evidence"] if row["id"] == harm.id]
    assert row["classification"] == classification
    assert row["multiplier"] == pytest.approx(share)
    assert loss.mean() == pytest.approx(-0.005 * share)
    assert loss.max() <= 0
    # A guess is drawn from nothing up to twice its size.
    assert (loss.std() > 0.001) == (share < 1)


@pytest.mark.parametrize("marker", ["LDL", "HbA1c", "ApoB"])
def test_a_lab_below_zero_is_refused(marker):
    with pytest.raises(ValueError, match=f"{marker} .* below zero") as error:
        pgu.lab_number(marker, "-17.25")
    assert "17.25" not in str(error.value)
    assert pgu.lab_number(marker, 0) == 0.0


def test_a_value_adds_up_from_its_parts(person):
    for item_id, estimate in estimates_of(*person(0.3)).items():
        parts = ("mortality_qaly", "heart_attack_qaly", "direct_harm_qaly", "qol_qaly")
        assert estimate["total_qaly"] == pytest.approx(
            sum(estimate[name] for name in parts), abs=3e-4
        ), item_id
        lineage = estimate["qaly_lineage"]["components"]["heart_attacks"]
        assert lineage["qaly"] == pytest.approx(estimate["heart_attack_qaly"], abs=1e-4)


def test_a_statin_users_ldl_can_cross_garlics_step(person):
    """Garlic lowers an LDL above 130 mg/dL, and up to there it raises it a little.

    80 on the statin is 131.4 without it, and 79 is 129.8. By hand, garlic is worth 1.97
    days alone and 1.05 beside the statin above the step, and 0.44 and 0.39 below it.
    """
    for measured, untreated, alone, beside in (
        (80.0, 131.4, 1.97, 1.05),
        (79.0, 129.8, 0.44, 0.39),
    ):
        context, baseline = person(taking=[STATIN], LDL=measured)
        specs = specs_of(context, baseline)
        estimates = estimates_of(context, baseline, [STATIN, GARLIC])
        known = estimates[GARLIC]["risk_factors"]
        assert known["ldl_without_items"] == pytest.approx(untreated, abs=0.05)
        both, statin, garlic = (
            pgu.evaluate_protocol_state(ids, estimates, specs, context)[
                "_total_qaly_raw"
            ]
            * DAYS
            for ids in ([STATIN, GARLIC], [STATIN], [GARLIC])
        )
        assert garlic == pytest.approx(alone, rel=0.1)
        assert both - statin == pytest.approx(beside, rel=0.1)


# ---------------------------------------------------------------------------
# Several of them
# ---------------------------------------------------------------------------


@pytest.fixture
def stack(person):
    context, baseline = person(1.0, LDL=150.0)
    ids = [*ITEMS, "omega3_epa_2g"]
    context = replace(context, protocol_json=_with_items(context, ids))
    return context, specs_of(context, baseline), estimates_of(context, baseline, ids)


def _with_items(context, ids):
    path = context.protocol_json.with_name("stack.json")
    path.write_text(
        json.dumps({"supplements": [{"id": i, "status": "considering"} for i in ids]})
    )
    return path


def test_a_state_counts_one_fall_once_in_any_order(stack):
    context, specs, estimates = stack

    @settings(max_examples=15, deadline=None)
    @given(
        st.permutations(ITEMS).flatmap(
            lambda x: st.integers(2, len(ITEMS)).map(lambda n: x[:n])
        )
    )
    def check(ids):
        state = pgu.evaluate_protocol_state(ids, estimates, specs, context)
        back = pgu.evaluate_protocol_state(ids[::-1], estimates, specs, context)
        np.testing.assert_array_equal(state["_draws"], back["_draws"])
        assert state["_total_qaly_raw"] < sum(
            float(np.mean(estimates[i]["_total_draws"])) for i in ids
        )

    check()


def test_a_state_is_its_items_and_the_combined_change(stack):
    """The state's risk-factor part is that of one item with both effects."""
    context, specs, estimates = stack
    ids = [GARLIC, "magnesium_citrate_150"]
    state = pgu.evaluate_protocol_state(ids, estimates, specs, context)
    assert [row["id"] for row in state["interaction_details"]] == [
        "risk_factors:ldl_and_blood_pressure"
    ]
    evaluator = _evaluator(ids, estimates, specs, context)
    own = sum(float(np.mean(estimates[i]["_total_draws"])) for i in ids)
    assert state["_total_qaly_raw"] == pytest.approx(
        own + evaluator.risk_factor_overlap_qaly(ids), abs=1e-12
    )
    overlap = evaluator.risk_factor_overlap_qaly(ids)
    assert -0.3 * own < overlap < 0
    assert state["interaction_details"][0]["penalty_qaly"] == overlap


def draws_of(stack, *ids):
    context, specs, estimates = stack
    return pgu.evaluate_protocol_state(list(ids), estimates, specs, context)["_draws"]


def by_hand(ids, stack, ldl, hypertension):
    """QALYs by simulation of these items together, through a life table of its own.

    The years, the falls and the slopes are the model's own.
    """
    _, specs, estimates = stack
    years = pgu._state_item_active_years(ids, specs)
    assert all(last == int(last) for last in years.values())
    # Without a sleep study the model takes average sleep, a little worse than the best.
    sleep = estimates[STATIN]["risk_factors"]["hazard_multiplier"]
    n = len(estimates[STATIN]["_total_draws"])
    generator = simulate._spawn_generators(RISK_FACTOR_SEED, 1)[0]
    offsets = generator.normal(0, simulate.QUALITY_WEIGHT_STD, n)
    alive, alive_without = np.ones(n), 1.0
    # Free of a heart attack so far.
    free, free_without = np.ones(n), 1.0
    gain = np.zeros(n)
    for year in range(60):
        rate = person_rate(40, "male", year, ratio=1.0, sleep=sleep)
        share = lifecycle.get_vascular_share(40 + year, "male")
        taken = [RISK_FACTOR_EFFECTS[i] for i, last in years.items() if year < last]
        ratios = cardiometabolic.ratio_draws(ldl, hypertension, taken, n)
        vascular = rate * share
        attacks = vascular * 1.33 / 1.47
        low = vascular <= 0.003
        attack_ratio = ratios.attack_low_risk if low else ratios.attack_higher_risk
        free, free_without = (
            free * (1 - attacks * attack_ratio),
            free_without * (1 - attacks),
        )
        quality = np.clip(lifecycle.get_quality_weight(40 + year) + offsets, 0.1, 1.0)
        gain += (
            (alive - alive_without) * quality + alive * (free - free_without) * 0.108
        ) / 1.03**year
        alive = alive * (1 - rate * (1 + share * (ratios.death - 1)))
        alive_without *= 1 - rate
    return gain


def test_what_an_item_adds_has_the_spread_of_what_is_left_of_it(person):
    """LDL 150 and a statin, garlic added: its fall in LDL starts from less.

    So it adds less than garlic alone is worth, and that is less uncertain.
    """
    context, baseline = person(0.0, LDL=150.0)
    specs = specs_of(context, baseline)
    stack = context, specs, estimates_of(context, baseline)
    alone = draws_of(stack, GARLIC)
    added = draws_of(stack, STATIN, GARLIC) - draws_of(stack, STATIN)
    assert 0 < added.mean() < 0.8 * alone.mean()
    assert added.std() < 0.8 * alone.std()
    both, statin = (by_hand(i, stack, 150.0, 0.0) for i in ([STATIN, GARLIC], [STATIN]))
    np.testing.assert_allclose(added, both - statin, rtol=0, atol=1e-13)


def in_order(draws, item_id):
    """The draws by size, the largest where the item's score is the highest."""
    ordered = np.empty(len(draws))
    ordered[np.argsort(pgu.latent_protocol_item_score(item_id))] = np.sort(draws)
    return ordered


def statin_harm_draws(estimates, hba1c=5.3):
    """The harms as the engine draws them, before the personal run orders them.

    New diabetes with the muscle symptoms of the start, and the latter alone.
    """
    known = estimates[STATIN]["risk_factors"]
    person = cardiometabolic.RiskFactorPerson(
        known["ldl_without_items"], 0.0, hba1c=hba1c
    )
    n = pgu.N_SIMULATIONS
    plan = cardiometabolic.RiskFactorPlan(RISK_FACTOR_EFFECTS[STATIN], person)
    _, draws = simulate.simulate_qaly_profile_vectorized(
        Intervention(
            id=STATIN,
            name=STATIN,
            category="medical",
            mortality=plan.mortality(n),
            heart_attacks=plan.heart_attacks(n),
            harm_model=list(cardiometabolic.statin_harms(person)),
        ),
        HEALTHY,
        n_simulations=n,
        discount_rate=0.03,
        baseline_hazard_multiplier=known["hazard_multiplier"],
        active_years=20.0,
        random_state=RISK_FACTOR_SEED,
        return_qaly_gains=True,
    )
    return draws.rest + draws.starting_charge, draws.starting_charge


@pytest.mark.parametrize("hba1c", [5.3, 6.5])
def test_a_harm_is_a_loss_in_every_simulation_of_every_state(person, hba1c):
    """What the statin brings besides LDL is its harms, in the order of its score."""
    context, baseline = person(LDL=150.0, HbA1c=hba1c)
    specs = specs_of(context, baseline)
    stack = context, specs, estimates_of(context, baseline, [STATIN, GARLIC])
    harms, start = statin_harm_draws(stack[2], hba1c)
    ordered = in_order(harms, STATIN)
    for ids in ([STATIN], [STATIN, GARLIC]):
        left = draws_of(stack, *ids) - by_hand(ids, stack, 150.0, 0.0)
        np.testing.assert_allclose(left, ordered, rtol=0, atol=1e-13)
    assert ordered.max() <= 0
    # A person who takes it already is charged for all but the start. The start never gains
    # anything, and it costs at most 1.8% of 0.01 QALYs.
    held = pgu.estimates_in_stack(stack[2], [STATIN])
    for ids in ([STATIN], [STATIN, GARLIC]):
        gap = draws_of(stack, *ids) - draws_of((context, specs, held), *ids)
        assert -0.018 * 0.01 - 1e-15 <= gap.min() < gap.max() <= 1e-15
        np.testing.assert_allclose(np.sort(gap), np.sort(start), rtol=0, atol=1e-15)
    if hba1c == 6.5:
        # Then the start is the only harm.
        np.testing.assert_array_equal(harms, start)


def test_what_the_statin_adds_is_as_uncertain_as_its_slope(stack):
    """Added to garlic it keeps its harms, and a steep slope helps both items."""
    both, garlic, statin = (
        by_hand(ids, stack, 150.0, 1.0)
        for ids in ([STATIN, GARLIC], [GARLIC], [STATIN])
    )
    harms = in_order(statin_harm_draws(stack[2])[0], STATIN)
    assert harms.mean() * DAYS == pytest.approx(
        stack[2][STATIN]["direct_harm_qaly"] * DAYS, abs=0.05
    )
    state = draws_of(stack, STATIN, GARLIC)
    np.testing.assert_allclose(state, both + harms, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        state - draws_of(stack, GARLIC), both - garlic + harms, rtol=0, atol=1e-13
    )
    # The two gains go together.
    assert np.corrcoef(statin, garlic)[0, 1] > 0.2


@pytest.mark.parametrize("mode", ["component", "legacy_rank_retention"])
def test_an_item_alone_has_the_draws_of_its_estimate(stack, mode):
    """Simulation by simulation, because nothing puts them in another order later."""
    context, specs, estimates = stack
    stack = replace(context, overlap_mode=mode), specs, estimates
    for item_id in ITEMS:
        own = estimates[item_id]["_total_draws"]
        np.testing.assert_array_equal(draws_of(stack, item_id), own)
        assert estimates[item_id]["p_benefit"] == round(np.mean(own > 0), 4)


def rows_of(stack, statuses):
    """The add and drop table for a person who takes some of these items."""
    context, specs, estimates = stack
    items = [
        {**item, "status": statuses[item["id"]]}
        for item in pgu.load_protocol_items(context)
        if item["id"] in statuses
    ]
    table = pgu.build_state_marginal_decision_table(items, estimates, specs, context)
    return {row["id"]: row for row in table}


def test_a_drop_undoes_its_add_in_the_table(stack):
    others = dict.fromkeys([STATIN, MAGNESIUM], "taking")
    add = rows_of(stack, {**others, COCOA: "considering"})[COCOA]
    drop = rows_of(stack, {**others, COCOA: "taking"})[COCOA]
    assert (add["action"], drop["action"]) == ("add", "drop")
    assert drop["delta_qaly"] == -add["delta_qaly"] < 0
    assert drop["delta_ci80"] == [-end for end in add["delta_ci80"][::-1]]
    assert drop["delta_sd"] == add["delta_sd"] > 0
    # It lowers risk in most simulations and raises it in the others.
    assert 0 < drop["p_drop_benefit"] < 0.5 < add["p_positive"]
    assert drop["p_drop_benefit"] + add["p_positive"] == pytest.approx(1.0, abs=2e-4)


@pytest.mark.parametrize("hypertension", [0.0, 0.559, 1.0])
def test_an_item_that_another_covers_changes_no_simulation(person, hypertension):
    """400 mg of magnesium gets the whole fall, for longer than the 150 mg last."""
    ids = [MAGNESIUM, CITRATE, STATIN, "omega3_epa_2g"]
    context, baseline = person(hypertension, considering=[*ITEMS, ids[-1]])
    stack = context, specs_of(context, baseline), estimates_of(context, baseline, ids)
    assert stack[2][CITRATE]["_total_draws"].std() > 0
    for others in ([MAGNESIUM], [MAGNESIUM, STATIN, "omega3_epa_2g"]):
        np.testing.assert_array_equal(
            draws_of(stack, *others, CITRATE), draws_of(stack, *others)
        )
        taking = dict.fromkeys(others, "taking")
        add = rows_of(stack, {**taking, CITRATE: "considering"})[CITRATE]
        drop = rows_of(stack, {**taking, CITRATE: "taking"})[CITRATE]
        for row in (add, drop):
            assert row["p_positive"] == row["delta_qaly"] == row["delta_sd"] == 0.0
    items = [
        {**item, "status": "taking" if item["id"] == MAGNESIUM else "considering"}
        for item in pgu.load_protocol_items(context)
        if item["id"] in (MAGNESIUM, CITRATE)
    ]
    search = optimize_sleep_stack(
        items,
        stack[2],
        stack[1],
        context,
        universe_ids=[MAGNESIUM, CITRATE],
        wtps=(100_000_000,),
    )
    for found in (search["net_benefit"]["100000000"], search["qaly"]):
        # The better stack is the cheaper one, and not one that rounding picks.
        assert found["optimum"]["item_ids"] == [MAGNESIUM]
        (row,) = [
            row for row in found["single_flip_neighbours"] if row["id"] == CITRATE
        ]
        assert row["p_marginal_positive"] == row["marginal_qaly"] == 0.0
        assert row["marginal_ci80"] == [0.0, 0.0]
    # The rows are rounded, so here are the search's own numbers. With every simulation
    # the same, there is no chance of a gain and none of a loss.
    evaluator = SleepStackEvaluator(
        [STATIN], [MAGNESIUM, CITRATE], stack[2], stack[1], context
    )
    with_it, without = evaluator.state_draws([0, 1]), evaluator.state_draws([0])
    np.testing.assert_array_equal(with_it, without)
    assert evaluator.mean_qaly([0, 1]) == evaluator.mean_qaly([0])
    assert evaluator.state_draws([1]).mean() != without.mean()


def test_a_current_statin_user_is_not_charged_for_the_start_again(person):
    """Muscle symptoms come with the start: 1.8% for half of 0.01 QALYs."""
    context, baseline = person(LDL=130.0)
    specs = specs_of(context, baseline)
    estimates = estimates_of(context, baseline, [STATIN, GARLIC])
    starting = estimates[STATIN]["starting_harm_qaly"]
    assert starting == pytest.approx(-0.018 * 0.005, rel=0.05)
    held = pgu.estimates_in_stack(estimates, [STATIN])
    ids = [STATIN, GARLIC]
    new, current = (
        pgu.evaluate_protocol_state(ids, each, specs, context)
        for each in (estimates, held)
    )
    gained = current["_draws"].mean() - new["_draws"].mean()
    assert gained == pytest.approx(-starting, rel=0.01)
    assert current["uncharged_start_qaly"] == pytest.approx(-starting, abs=5.1e-5)
    # What garlic adds is the same for both, simulation by simulation.
    alone = (
        pgu.evaluate_protocol_state([STATIN], each, specs, context)["_draws"]
        for each in (estimates, held)
    )
    added = [state["_draws"] - own for state, own in zip((new, current), alone)]
    np.testing.assert_allclose(*added, rtol=0, atol=1e-15)


def test_a_guessed_rule_keeps_its_spread_beside_the_shared_slopes(person):
    """Three blood thinners set off a rule, and garlic and the statin share a slope."""
    ids = [STATIN, GARLIC, "aspirin_81mg", "omega3_epa_2g"]
    context, baseline = person(LDL=130.0, considering=[*ITEMS, *ids[2:]])
    specs = specs_of(context, baseline)
    estimates = estimates_of(context, baseline, ids)
    evaluator = _evaluator(ids, estimates, specs, context)
    value, rows = evaluator.evaluate(ids)
    (rule,) = [row for row in rows if row["id"] == "bleeding_stack"]
    guess = guess_multipliers("rule:bleeding_stack", pgu.N_SIMULATIONS)
    # All that has a spread: the two items' combined change, the statin's harms, aspirin
    # in the order of its score, EPA, and the rule.
    uncertain = (
        by_hand([STATIN, GARLIC], (context, specs, estimates), 130.0, 0.0)
        + in_order(statin_harm_draws(estimates)[0], STATIN)
        + in_order(estimates[ids[2]]["_total_draws"], ids[2])
        # The deaths and the rhythm risk that omega-3 products share have an order of
        # their own, and nothing else in EPA has a spread.
        + estimates[ids[3]]["_total_draws"]
        + rule["penalty_qaly"] * guess
    )
    state = pgu.evaluate_protocol_state(ids, estimates, specs, context)["_draws"]
    np.testing.assert_allclose(
        state - state.mean(), uncertain - uncertain.mean(), rtol=0, atol=1e-13
    )
    own = sum(float(np.mean(estimates[i]["_total_draws"])) for i in ids)
    assert state.mean() == pytest.approx(own + value, abs=1e-12)
    # The rule by hand: once for all of them, 0.08% a year for 12 years, and a loss of 0.05
    # that counts 67.5% because it has no source. A few in 100 die in that time.
    whole = 0.0008 * 0.05 * 0.675 * sum(1.03**-year for year in range(12))
    assert 0.96 * whole < -rule["penalty_qaly"] < whole


def test_each_shared_part_counts_once_in_one_stack(person):
    """Both omega-3 products, the statin and garlic, simulation by simulation.

    Four things are shared: the change in LDL, which the statin and garlic make; the
    deaths that either omega-3 product prevents; the rhythm risk of the lower dose, which
    the higher one brings; and the bleeding rule.
    """
    low, high = "omega3_clo", "omega3_epa_2g"
    ids = [STATIN, GARLIC, low, high]
    context, baseline = person(LDL=150.0, considering=[*ITEMS, low, high])
    specs = specs_of(context, baseline)
    estimates = estimates_of(context, baseline, ids)
    parts = {item_id: estimates[item_id]["_qaly_draws"] for item_id in ids}
    for item_id in ids:
        has_ldl_part = parts[item_id].risk_factor_gain is not None
        assert has_ldl_part is (item_id in (STATIN, GARLIC))
        assert bool(parts[item_id].shared_deaths) is not has_ldl_part
    (deaths,) = parts[high].shared_deaths.values()
    np.testing.assert_array_equal(deaths, *parts[low].shared_deaths.values())
    (rhythm,) = parts[high].dose_band_charges.values()
    assert deaths.mean() > 0 > rhythm.mean()

    evaluator = _evaluator(ids, estimates, specs, context)
    _, rows = evaluator.evaluate(ids)
    rows = {row["id"]: row["penalty_qaly"] for row in rows}
    guess = guess_multipliers("rule:bleeding_stack", pgu.N_SIMULATIONS)
    expected = (
        by_hand([STATIN, GARLIC], (context, specs, estimates), 150.0, 0.0)
        + in_order(statin_harm_draws(estimates)[0], STATIN)
        + deaths
        + rhythm
        + parts[low].rest
        + parts[high].rest
        + rows["bleeding_stack"] * guess
    )
    for order in (ids, ids[::-1]):
        state = pgu.evaluate_protocol_state(order, estimates, specs, context)
        draws = state["_draws"]
        np.testing.assert_allclose(
            draws - draws.mean(), expected - expected.mean(), rtol=0, atol=1e-13
        )
        # The overlap pools have the two omega-3 products alone, and what they bring
        # besides those deaths.
        _, pair = evaluator.evaluate([low, high])
        pools = sum(
            row["penalty_qaly"] for row in pair if not row["id"].startswith("shared:")
        )
        means = expected.mean() + rows["bleeding_stack"] * (1.0 - guess.mean())
        assert draws.mean() == pytest.approx(means + pools, abs=1e-12)
        assert state["_total_qaly_raw"] == pytest.approx(draws.mean(), abs=1e-12)
        # The sleep plan adds up what each item has for itself, and then what they share.
        by_parts = sum(np.mean(parts[i].own().net()) for i in order)
        assert by_parts + evaluator.charged_qaly(order) == pytest.approx(
            draws.mean(), abs=1e-12
        )


def test_the_statins_ratio_for_all_deaths_is_not_on_top(person, monkeypatch):
    """The public catalog has one, and this path values its fall in LDL instead."""
    context, baseline = person()

    def draws():
        return estimates_of(context, baseline, [STATIN])[STATIN]["_total_draws"]

    before = draws()
    assert CATALOG[STATIN].hr_observed < 1.0 and CATALOG[STATIN].deaths_study
    other = replace(
        CATALOG[STATIN], hr_observed=0.5, log_sd=0.4, study_of_others="Made up."
    )
    monkeypatch.setitem(CATALOG, STATIN, other)
    np.testing.assert_array_equal(draws(), before)
    # Nor could an item with an effect on deaths that it shares be one of these.
    assert not [i for i in ITEMS if CATALOG[i].deaths_group]


def test_kept_draws_can_not_be_changed_from_outside(stack):
    """Others are made from them and kept. So a change would show in some and not all."""
    estimates = stack[2]
    held = pgu.estimates_in_stack(estimates, [STATIN, GARLIC])
    assert "_uncharged_start_qaly" in held[STATIN]
    for item_id in (STATIN, GARLIC, "omega3_epa_2g"):
        for estimate in (estimates[item_id], held[item_id]):
            kept = pgu.latent_protocol_item_draws(item_id, estimate)
            again = pgu.latent_protocol_item_draws(item_id, estimate)
            assert np.shares_memory(again, kept)
            # Another shape or type of what one caller got is not the next one's.
            before = kept.copy()
            again.shape, again.dtype = (1, again.size), np.int64
            np.testing.assert_array_equal(
                pgu.latent_protocol_item_draws(item_id, estimate), before, strict=True
            )
            parts = estimate["_qaly_draws"]
            in_parts = [parts.rest, parts.starting_charge, parts.risk_factor_gain]
            in_parts += parts.dose_band_charges.values()
            in_parts += parts.shared_deaths.values()
            there = [draws for draws in in_parts if draws is not None]
            # What isn't LDL or pressure, and that part or a dose band. The start of the
            # statin comes on top, and so do the deaths that EPA shares.
            more = estimate is estimates[STATIN] or item_id == "omega3_epa_2g"
            assert len(there) == (3 if more else 2)
            for draws in (kept, estimate["_total_draws"], *there):
                with pytest.raises(ValueError, match="read-only"):
                    draws[0] = 0.0
                with pytest.raises(ValueError, match="WRITEABLE"):
                    draws.setflags(write=True)
    # Another set of draws in the same estimate gets an order of its own.
    draws = np.random.default_rng(1).normal(size=pgu.N_SIMULATIONS)
    other = {"_total_draws": draws}
    pgu.latent_protocol_item_draws("aspirin_81mg", other)
    changed = {**other, "_total_draws": 2 * draws}
    np.testing.assert_allclose(
        pgu.latent_protocol_item_draws("aspirin_81mg", changed),
        in_order(2 * draws, "aspirin_81mg"),
    )


def _evaluator(ids, estimates, specs, context, mode="component"):
    return ProtocolInteractionEvaluator(
        {i: estimates[i] for i in ids},
        pgu._state_item_active_years(ids, specs),
        context.profile,
        pgu.QALY_DISCOUNT_RATE,
        mode,
    )


@pytest.mark.parametrize("mode", ["component", "legacy_rank_retention"])
def test_the_overlap_pool_is_left_to_the_other_items(stack, mode):
    """Magnesium's better sleep takes nothing from omega-3, and gives nothing to it."""
    context, specs, estimates = stack
    ids = ["magnesium_200", "omega3_epa_2g", "metformin_500mg"]
    assert all(RISK_FACTOR_POOL in CATALOG[i].benefit_tags for i in ids)
    gain = {"_benefit_overlap_qaly": 0.02, "_non_sleep_benefit_overlap_qaly": 0.02}
    gaining = {i: {**estimates.get(i, estimates[ids[1]]), "id": i, **gain} for i in ids}

    def pooled(*ids):
        _, rows = _evaluator(ids, gaining, specs, context, mode).evaluate(list(ids))
        return [row for row in rows if RISK_FACTOR_POOL in row["id"]]

    # The two others overlap, and magnesium's gain has no part in that.
    (row,) = pooled(*ids)
    assert row == pooled(*ids[1:])[0]
    assert "magnesium_200" not in row["item_ids"]
    assert not pooled(*ids[:2])


def test_every_caller_sees_the_combined_change(stack):
    """The add and drop tables, the optimizer and the sleep search."""
    context, specs, estimates = stack
    ids = [STATIN, GARLIC, COCOA]
    items = [
        {**item, "status": "considering" if item["id"] == COCOA else "taking"}
        for item in pgu.load_protocol_items(context)
        if item["id"] in ids
    ]

    # He takes the first two, so no state is charged for starting them.
    held = pgu.estimates_in_stack(estimates, ids[:2])

    def total(*state):
        found = pgu.evaluate_protocol_state(list(state), held, specs, context)
        return found["_total_qaly_raw"]

    rows = {
        row["id"]: row
        for row in pgu.build_state_marginal_decision_table(
            items, estimates, specs, context
        )
    }
    for item_id, action, counts in (
        (COCOA, "add", total(*ids) - total(STATIN, GARLIC)),
        (GARLIC, "drop", total(STATIN, GARLIC) - total(STATIN)),
    ):
        # Beside the others it counts for clearly less than alone.
        assert 0 < counts < 0.95 * total(item_id)
        assert rows[item_id]["action"] == action
        assert abs(rows[item_id]["delta_qaly"]) == pytest.approx(counts, abs=1e-4)
    best = pgu.optimize_protocol_state(
        items, estimates, specs, context, objective="qaly"
    )["recommended_state"]
    assert set(best["item_ids"]) == set(ids)
    assert best["total_qaly"] == pytest.approx(total(*ids), abs=1e-4)
    search = SleepStackEvaluator([STATIN], [GARLIC, COCOA], held, specs, context)
    assert search.mean_qaly((0, 1)) == pytest.approx(total(*ids), abs=1e-12)
    assert np.mean(search.state_draws((0, 1))) == pytest.approx(total(*ids), abs=1e-12)
    np.testing.assert_allclose(
        search.state_draws((0, 1)), draws_of((context, specs, held), *ids), atol=1e-14
    )
    # An item that is named twice counts once in every search.
    twice = SleepStackEvaluator(
        [STATIN, STATIN], [GARLIC, COCOA, GARLIC], held, specs, context
    )
    for subset in ((0, 1, 2), (0, 1, 0)):
        assert twice.mean_qaly(subset) == search.mean_qaly((0, 1))
        assert twice.total_cost(subset) == search.total_cost((0, 1))
        np.testing.assert_array_equal(
            twice.state_draws(subset), search.state_draws((0, 1))
        )


def test_a_person_past_the_modeled_years_gains_and_loses_nothing(person):
    context, baseline = person()
    old = pgu.apply_profile_inputs(pgu.update_profile(context, age=100), baseline)
    ids = [STATIN, MAGNESIUM, CITRATE]
    stack = old, specs_of(old, baseline), estimates_of(old, baseline, ids)
    for item_id in ids:
        parts = stack[2][item_id]["_qaly_draws"]
        assert not parts.risk_factor_gain.any()
        assert stack[2][item_id]["mortality_qaly"] == 0.0
    assert not draws_of(stack, STATIN).any()


def test_estimates_of_different_people_make_no_stack(person):
    context, baseline = person()
    specs = specs_of(context, baseline)
    here = estimates_of(context, baseline)
    ids = [STATIN, GARLIC]
    _evaluator(ids, here, specs, context)
    older, smoker = (
        pgu.apply_profile_inputs(pgu.update_profile(context, **answer), baseline)
        for answer in ({"age": 85}, {"smoking_status": "current"})
    )
    for estimates in (
        estimates_of(*person(LDL=130.0), [GARLIC]),
        estimates_of(*person(hypertension=1.0), [GARLIC]),
        estimates_of(older, baseline, [GARLIC]),
        estimates_of(smoker, baseline, [GARLIC]),
    ):
        with pytest.raises(ValueError, match="different people or settings"):
            _evaluator(ids, {**here, **estimates}, specs, context)
    # Even one of them alone doesn't fit another person's stack.
    for other in (older, smoker):
        with pytest.raises(ValueError, match="different people or settings"):
            _evaluator([GARLIC], here, specs, other)
    shorter = {**specs, GARLIC: replace(specs[GARLIC], qol_years=3.0)}
    with pytest.raises(ValueError, match="garlic_1200 is in the stack for other years"):
        _evaluator(ids, here, shorter, context)


# ---------------------------------------------------------------------------
# Nothing reads such an item as one with a hazard ratio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item_id", ITEMS)
def test_a_catalog_entry_can_not_stand_in_for_such_an_item(person, item_id):
    specs = specs_of(*person())
    with pytest.raises(ValueError, match="a catalog entry can't hold"):
        pgu.apply_spec_to_catalog_entry(CATALOG[item_id], specs[item_id])
    with pytest.raises(ValueError, match="can't have a hazard ratio of its own"):
        pgu.resolve_stack_spec(
            replace(specs[item_id], observed_hr=0.95), CATALOG[item_id]
        )


def test_all_these_items_run_with_one_seed(person, monkeypatch):
    seeds = []
    simulate = pgu.simulate_qaly_profile_vectorized

    def spy(*args, random_state, **settings_):
        seeds.append(random_state)
        return simulate(*args, random_state=random_state, **settings_)

    monkeypatch.setattr(pgu, "simulate_qaly_profile_vectorized", spy)
    estimates_of(*person())
    # Magnesium runs twice, with its sleep effect and without.
    assert set(seeds) == {RISK_FACTOR_SEED} and len(seeds) == len(ITEMS) + 1


def test_the_protocol_metadata_show_the_risk_factors(person):
    context, baseline = person()
    metadata = protocol_metadata_from_specs(specs_of(context, baseline))
    text = json.dumps(metadata)
    assert text.count('"ldl_without_items"') == len(ITEMS)
