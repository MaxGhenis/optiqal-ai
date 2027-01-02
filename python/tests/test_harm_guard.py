"""Unsourced harms count at one fixed share of their size; sourced ones in full."""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.harm_annotations as harm_annotations
import optiqal.protocol_ground_up as ground_up
from optiqal.catalog import (
    CATALOG,
    EVIDENCE_EFFECT_MULTIPLIERS,
    QolEffect,
    simulate_catalog_entry,
)
from optiqal.harm_annotations import (
    DIRECT_HARM_EVIDENCE,
    INTERACTION_RULE_EVIDENCE,
    NEGATIVE_QOL_EVIDENCE,
    SPEC_HARM_EVIDENCE,
    UNSOURCED_HARM_GUARD,
    HarmEvidence,
    guard_harm_effect,
    guard_interaction_rule,
    harm_multiplier,
    item_harm_evidence_payload,
)
from optiqal.intervention import Distribution, HarmEffect, item_interaction_rules
from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    _unsourced_harm_marks,
    build_additional_specs,
    build_specs,
    estimate_item,
    load_baseline,
    load_protocol_items,
    resolve_protocol_context,
    resolve_stack_spec,
    simulate_structured_qaly,
    unsourced_harm_summary,
)
from optiqal.protocol_overlap import ProtocolInteractionEvaluator
from optiqal.qol_evidence import QOL_STUDY_QUALITY_SHRINKAGE
from optiqal.ratchets import (
    DEFAULT_RATCHET_DIRECTORY,
    HARM_RATCHET_FILENAME,
    generate_known_unsourced_harms,
    read_ratchet,
)
from optiqal.sleep import SleepBurdenEstimate
from optiqal.stack_interactions import (
    build_stack_interaction_penalty_fn,
    expected_stack_interaction_qaly,
)

PROFILE = Profile(
    age=40,
    sex="male",
    bmi_category="normal",
    smoking_status="never",
    has_diabetes=False,
    has_hypertension=False,
    activity_level="active",
)
SHARE = 0.675
# Enough of each tag to trigger every rule, whatever tags the item itself has.
ALL_RULE_TAGS = ["sedating"] * 2 + ["bleeding_stack"] * 3 + ["vitamin_d"] * 2
HARMED_IDS = sorted(
    item_id
    for item_id, entry in CATALOG.items()
    if entry.harm_effects
    or item_interaction_rules(
        entry.interaction_rules, entry.interaction_tags, ALL_RULE_TAGS
    )
)
NEGATIVE_QOL_IDS = sorted(
    item_id for item_id, entry in CATALOG.items() if entry.claims_qol_loss
)


def unguarded():
    """Every path reads the share in one place, so this makes all harms whole."""
    return mock.patch.object(harm_annotations, "UNSOURCED_HARM_GUARD", None)


def whole_and_certain(item_ids):
    """Makes these items' harms whole, and each loss certain at its authored mean.

    A guess is drawn around the share of that mean whatever spread its author gave
    it, so this is what the share is a share of.
    """

    def certain(harm):
        losses = ("annual_qaly_loss", "event_qaly_loss", "chronic_annual_qaly_loss")
        return replace(
            harm,
            **{
                name: Distribution("point", {"value": getattr(harm, name).mean})
                for name in losses
                if getattr(harm, name, None) is not None
            },
        )

    entries = {
        item_id: replace(
            CATALOG[item_id],
            harm_effects=[certain(harm) for harm in CATALOG[item_id].harm_effects],
        )
        for item_id in item_ids
    }
    return mock.patch.dict(CATALOG, entries), unguarded()


def _sourced() -> HarmEvidence:
    return HarmEvidence(
        basis="primary_source_figure",
        note="test row",
        sources=("https://pubmed.ncbi.nlm.nih.gov/1/",),
    )


# ---------------------------------------------------------------------------
# Classification is explicit, complete, and exact
# ---------------------------------------------------------------------------


def test_every_catalog_harm_effect_is_classified():
    missing = [
        (item_id, harm.id)
        for item_id, entry in CATALOG.items()
        for harm in entry.harm_effects
        if (item_id, harm.id) not in DIRECT_HARM_EVIDENCE
    ]
    assert missing == []


def test_every_interaction_rule_is_classified():
    rule_ids = {
        rule.id for entry in CATALOG.values() for rule in entry.interaction_rules
    }
    assert sorted(rule_ids - set(INTERACTION_RULE_EVIDENCE)) == []
    assert sorted(set(INTERACTION_RULE_EVIDENCE) - rule_ids) == []


def test_every_negative_qol_claim_is_classified():
    """Catalog negatives and every ground-up spec with a loss, net or carried."""
    missing = [
        item_id
        for item_id, entry in CATALOG.items()
        if entry.claims_qol_loss and item_id not in NEGATIVE_QOL_EVIDENCE
    ]
    baseline = load_baseline()
    specs = dict(build_specs(baseline))
    specs.update(build_additional_specs(baseline))
    for item_id, spec in specs.items():
        resolved = resolve_stack_spec(spec, CATALOG.get(item_id))
        claims_loss = resolved.qol_annual < 0 or resolved.qol_penalty_annual > 0
        if claims_loss and item_id not in NEGATIVE_QOL_EVIDENCE:
            missing.append(f"{item_id} (spec)")
    assert missing == []


def test_classification_tables_have_no_stale_rows():
    live = {
        (item_id, harm.id)
        for item_id, entry in CATALOG.items()
        for harm in entry.harm_effects
    }
    assert sorted(set(DIRECT_HARM_EVIDENCE) - live) == []
    assert sorted(set(NEGATIVE_QOL_EVIDENCE) - set(CATALOG)) == []


def test_every_harm_that_only_a_spec_charges_is_classified():
    """For someone without diabetes, who can get it."""
    baseline = load_baseline()
    baseline = {**baseline, "labs": {**baseline["labs"], "HbA1c": 5.3}}
    specs = {**build_specs(baseline), **build_additional_specs(baseline)}
    live = {(i, harm.id) for i, spec in specs.items() for harm in spec.harm_effects}
    assert live == set(SPEC_HARM_EVIDENCE)
    assert not live & set(DIRECT_HARM_EVIDENCE)


def test_a_registered_harm_counts_in_full_and_stays_on_the_list():
    for (item_id, harm_id), evidence in SPEC_HARM_EVIDENCE.items():
        assert evidence.classification == "registered" and not evidence.sourced
        assert harm_multiplier(evidence) == 1.0
        reasons = {row.id: row.reason for row in generate_known_unsourced_harms()}
        assert reasons[f"harm:{item_id}:{harm_id}"].startswith("registered_judgment")
    with pytest.raises(ValueError, match="primary sources"):
        HarmEvidence(basis="registered_judgment", note="x")


def test_unsourced_harm_ratchet_exactly_matches_live_set():
    """The count of unsourced harms cannot grow (or shrink) silently."""
    committed = {
        entry.id
        for entry in read_ratchet(DEFAULT_RATCHET_DIRECTORY / HARM_RATCHET_FILENAME)
    }
    live = {entry.id for entry in generate_known_unsourced_harms()}
    assert sorted(live - committed) == [], "new unsourced harm: classify or source it"
    assert sorted(committed - live) == [], "fixed harm: regenerate the snapshot"


def test_unclassified_harm_enters_the_ratchet():
    entry = CATALOG["trazodone_50mg"]
    catalog = {
        "trazodone_50mg": replace(
            entry, harm_effects=[*entry.harm_effects, HarmEffect(id="new_harm")]
        )
    }
    reasons = {row.id: row.reason for row in generate_known_unsourced_harms(catalog)}
    assert reasons["harm:trazodone_50mg:new_harm"].startswith("unclassified")


@pytest.mark.parametrize(
    "loss",
    [
        {"qol_annual": -0.004},
        {"qol_annual": 0.01, "qol_penalty_annual": 0.004},
        {
            "qol_annual": 0.01,
            "qol_effects": [
                QolEffect(
                    id="x",
                    label="x",
                    annual_qaly=Distribution("point", {"value": -0.004}),
                )
            ],
        },
    ],
    ids=["net", "beside a gain", "named effect"],
)
def test_an_unclassified_loss_enters_the_ratchet(loss):
    """In whichever part of the entry it sits, and whatever the item gains."""
    entry = replace(CATALOG["garlic_1200"], qol_effects=[], qol_penalty_annual=0.0)
    quiet = {"garlic_1200": replace(entry, qol_annual=0.01)}
    harmed = {"garlic_1200": replace(entry, **loss)}
    ids = [
        {row.id for row in generate_known_unsourced_harms(catalog)}
        for catalog in (quiet, harmed)
    ]
    assert ids[1] - ids[0] == {"negative_qol:garlic_1200"}


def test_better_sleep_does_not_hide_the_deaths_an_item_causes(monkeypatch):
    """Personal path: overlap shrinks gains, so it must see all of them."""
    context = replace(resolve_protocol_context(None), profile=PROFILE)
    baseline = load_baseline(context)
    sleep = SleepBurdenEstimate(
        component_burdens={"duration": 1.0},
        component_losses={"duration": 0.0},
        annual_qaly_loss=0.0,
        mortality_signal=1.0,
    )
    monkeypatch.setattr(
        ground_up, "protocol_sleep_estimate_from_baseline_dict", lambda _: sleep
    )
    monkeypatch.setattr(ground_up, "N_SIMULATIONS", 1_000)
    item_id = "trazodone_50mg"
    items = {item["id"]: item for item in load_protocol_items(context)}

    def estimated(hazard_ratio):
        spec = replace(
            build_specs(baseline, context)[item_id],
            observed_hr=hazard_ratio,
            log_sd=0.001,
            qol_annual=0.0,
            sleep_component_relief={"duration": 1.0},
        )
        return estimate_item(
            items[item_id], spec, baseline, context, include_draws=True
        )

    neutral, harmful = estimated(1.0), estimated(1.02)
    gain = neutral["_benefit_overlap_qaly"]
    assert 0.0 < harmful["mortality_qaly"] < 0.9 * neutral["mortality_qaly"]
    assert harmful["_benefit_overlap_qaly"] == pytest.approx(gain, rel=0.03)


def test_harm_evidence_is_validated():
    with pytest.raises(ValueError, match="primary sources"):
        HarmEvidence(basis="primary_source_figure", note="x")
    with pytest.raises(ValueError, match="basis"):
        HarmEvidence(basis="made_up", note="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="note"):
        HarmEvidence(basis="authored_guess", note=" ")


# ---------------------------------------------------------------------------
# One share for every unsourced harm
# ---------------------------------------------------------------------------


def test_the_share_is_what_a_benefit_with_the_best_evidence_keeps():
    assert UNSOURCED_HARM_GUARD.multiplier_mean == pytest.approx(SHARE)
    assert UNSOURCED_HARM_GUARD.shrinkage == min(QOL_STUDY_QUALITY_SHRINKAGE.values())
    assert UNSOURCED_HARM_GUARD.anchor == "authored_shaded"


def test_every_harm_keeps_the_share_or_all_of_its_size():
    for evidence in (
        *DIRECT_HARM_EVIDENCE.values(),
        *INTERACTION_RULE_EVIDENCE.values(),
        *NEGATIVE_QOL_EVIDENCE.values(),
    ):
        expected = 1.0 if evidence.sourced else SHARE
        assert harm_multiplier(evidence) == pytest.approx(expected)
    assert harm_multiplier(None) == 1.0


loss_distributions = st.one_of(
    st.floats(0.0, 0.05).map(lambda v: Distribution("point", {"value": v})),
    st.tuples(st.floats(0.0, 0.05), st.floats(0.0, 0.02)).map(
        lambda t: Distribution("normal", {"mean": t[0], "sd": t[1]})
    ),
    st.tuples(st.floats(0.0, 0.03), st.floats(0.0, 0.03)).map(
        lambda t: Distribution("uniform", {"min": t[0], "max": t[0] + t[1]})
    ),
)


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(
    key=st.sampled_from(sorted(DIRECT_HARM_EVIDENCE)),
    annual=loss_distributions,
    event=loss_distributions,
    probability=st.floats(0.0, 0.2),
    seed=st.integers(0, 2**31 - 1),
)
def test_the_guard_scales_losses_and_nothing_else(
    key, annual, event, probability, seed
):
    item_id, harm_id = key
    harm = HarmEffect(
        id=harm_id,
        annual_qaly_loss=annual,
        event_probability=Distribution("point", {"value": probability}),
        event_qaly_loss=event,
    )
    guarded = guard_harm_effect(item_id, harm)
    if DIRECT_HARM_EVIDENCE[key].sourced:
        assert guarded is harm
        return
    assert guarded.event_probability is harm.event_probability
    assert guarded.max_events == harm.max_events
    for name in ("annual_qaly_loss", "event_qaly_loss"):
        raw, shrunk = (
            np.clip(
                getattr(h, name).sample(50, random_state=np.random.default_rng(seed)),
                0,
                None,
            )
            for h in (harm, guarded)
        )
        np.testing.assert_allclose(shrunk, SHARE * raw, rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------
# Every path charges the share exactly once
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item_id", HARMED_IDS)
def test_catalog_harms_are_charged_at_the_share(item_id):
    """Direct harms and stack rules, against the same run with every harm whole."""
    entry = CATALOG[item_id]

    def row():
        return simulate_catalog_entry(
            CATALOG[item_id],
            PROFILE,
            n_simulations=4000,
            random_state=7,
            active_interaction_tags=ALL_RULE_TAGS,
        )[0]

    guarded = row()
    certain, whole_harms = whole_and_certain([item_id])
    sourced = {
        DIRECT_HARM_EVIDENCE[item_id, harm.id].sourced for harm in entry.harm_effects
    }
    assert len(sourced) <= 1, "split the direct harms by source in this test"
    if sourced == {True}:
        # The sourced harm keeps its draws, and so its value to the last digit.
        with whole_harms:
            whole = row()
        assert guarded["direct_harm_qaly"] == whole["direct_harm_qaly"]
    else:
        with certain, whole_harms:
            whole = row()
        # Survival differs a little by draw, so the two means aren't quite equal.
        assert guarded["direct_harm_qaly"] == pytest.approx(
            whole["direct_harm_qaly"] * SHARE, rel=1e-3
        )
    assert whole["harm_qaly"] < 0
    assert guarded["interaction_harm_qaly"] == pytest.approx(
        whole["interaction_harm_qaly"] * SHARE, rel=1e-3
    )
    assert guarded["mort_qaly"] == pytest.approx(whole["mort_qaly"], abs=1e-12)
    assert guarded["harm_evidence"]


@pytest.mark.parametrize("grade", sorted(EVIDENCE_EFFECT_MULTIPLIERS))
@pytest.mark.parametrize("item_id", NEGATIVE_QOL_IDS)
def test_a_negative_qol_claim_keeps_its_share_whatever_the_grade(item_id, grade):
    """The item's evidence grade is about its benefit, so it moves no loss."""
    entry = replace(CATALOG[item_id], evidence_quality=grade)

    def check(share):
        assert entry.effective_qol_annual() == pytest.approx(
            entry.raw_qol_annual() * share
        )
        row = simulate_catalog_entry(entry, PROFILE, n_simulations=4000)[0]
        # A guess is drawn so that it averages its share; a sourced loss isn't shrunk.
        assert row["qol_qaly"] == pytest.approx(row["raw_qol_qaly"] * share)
        claim = row["harm_evidence"][-1]
        assert claim["kind"] == "negative_qol"
        assert claim["multiplier"] == pytest.approx(share)

    check(SHARE)
    with mock.patch.dict(NEGATIVE_QOL_EVIDENCE, {item_id: _sourced()}):
        check(1.0)


def test_a_component_reports_one_value_by_the_year_and_for_life():
    """Both come from the discounted draws, so their ratio is the years."""
    ratios = set()
    for sign in (1, -1):
        effects = [
            replace(
                effect,
                annual_qaly=Distribution(type="point", params={"value": sign * size}),
            )
            for effect, size in zip(CATALOG["creatine_5g"].qol_effects, (0.002, 0.005))
        ]
        entry = replace(CATALOG["creatine_5g"], qol_effects=effects)
        row = simulate_catalog_entry(entry, PROFILE, n_simulations=200)[0]
        for component in row["qol_effects"]:
            assert component["mean_qaly"] * sign > 0.0
            ratios.add(round(component["mean_qaly"] / component["annual_mean_qaly"], 9))
    assert len(ratios) == 1


def test_a_catalog_penalty_is_guarded_apart_from_the_gain():
    """The draws charge a penalty its share, beside a gain that has its own."""

    def value(gain, penalty):
        entry = replace(
            CATALOG["semaglutide"],
            qol_annual=gain,
            qol_penalty_annual=penalty,
            qol_effects=[],
        )
        return simulate_catalog_entry(entry, PROFILE, n_simulations=4000)[0]

    both, gain, loss = value(0.01, 0.004), value(0.01, 0.0), value(0.0, 0.004)
    assert loss["qol_qaly"] == pytest.approx(loss["raw_qol_qaly"] * SHARE)
    assert loss["raw_qol_qaly"] < 0.0
    assert both["qol_qaly"] == pytest.approx(gain["qol_qaly"] + loss["qol_qaly"])
    assert both["benefit_qaly"] == gain["benefit_qaly"]


@pytest.mark.parametrize(
    "item_ids",
    [
        ["trazodone_50mg", "doxepin_3mg"],
        ["omega3_clo", "garlic_1200", "ginger_400"],
    ],
)
def test_stack_rules_are_charged_at_the_share_by_every_caller(item_ids):
    def penalties():
        return [
            expected_stack_interaction_qaly(item_ids, CATALOG, PROFILE)[0],
            build_stack_interaction_penalty_fn(CATALOG, PROFILE)(item_ids),
            ProtocolInteractionEvaluator(
                {item_id: {"total_qaly": 0.0} for item_id in item_ids},
                {},
                ground_up.RiskFactorPerson(100, PROFILE),
                0.03,
                "component",
            ).evaluate(item_ids)[0],
        ]

    guarded = penalties()
    with unguarded():
        whole = penalties()
    assert whole[0] < 0
    assert whole == pytest.approx([whole[0]] * 3)
    assert guarded == pytest.approx([whole[0] * SHARE] * 3)


def test_a_stack_rule_is_the_same_whichever_item_carries_it():
    for rule_id in INTERACTION_RULE_EVIDENCE:
        rules = [
            guard_interaction_rule(rule)
            for entry in CATALOG.values()
            for rule in entry.interaction_rules
            if rule.id == rule_id
        ]
        assert all(rule == rules[0] for rule in rules)


# ---------------------------------------------------------------------------
# The personal path
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ground_up_inputs():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    context = ground_up.apply_profile_inputs(context, baseline)
    items = {item["id"]: item for item in load_protocol_items(context)}
    specs = dict(build_specs(baseline, context))
    specs.update(build_additional_specs(baseline, context))
    return context, baseline, items, specs


@pytest.mark.parametrize(
    "item_id",
    [
        "trazodone_50mg",
        "finasteride_1.25mg",
        "semaglutide",
        "berberine_500",
        "hiit_3x_week",
    ],
)
@pytest.mark.parametrize("tags", [(), tuple(ALL_RULE_TAGS)])
def test_ground_up_harms_are_charged_at_the_share(item_id, tags, ground_up_inputs):
    """Direct harms, quality-of-life losses and, with ``tags``, stack rules."""
    context, baseline, items, specs = ground_up_inputs

    def run():
        simulated = simulate_structured_qaly(
            specs[item_id],
            item_id,
            person=context.person,
            active_interaction_tags=tags,
        )
        return simulated, estimate_item(
            items[item_id], specs[item_id], baseline, context, tags
        )

    simulated, estimate = run()
    certain, whole_harms = whole_and_certain([item_id])
    with certain, whole_harms:
        whole_simulated, whole = run()
    # Survival differs a little by draw, so the two means aren't quite equal.
    assert simulated["direct_harm_qaly"] == pytest.approx(
        whole_simulated["direct_harm_qaly"] * SHARE, rel=1e-3
    )
    # Estimates are rounded to four places.
    assert estimate["direct_harm_qaly"] == pytest.approx(
        whole["direct_harm_qaly"] * SHARE, abs=1e-4
    )
    assert estimate["general_qol_loss_qaly"] == pytest.approx(
        whole["general_qol_loss_qaly"] * SHARE, abs=1e-4
    )
    assert whole["direct_harm_qaly"] + whole["general_qol_loss_qaly"] < 0
    rows = estimate["harm_evidence"]
    assert rows and all(row["classification"] == "unsourced" for row in rows)
    assert {row["harm_id"] for row in unsourced_harm_summary([estimate])} == {
        row["id"] for row in rows
    }


def test_payload_rows_and_markdown_marks():
    entry = CATALOG["semaglutide"]
    rows = item_harm_evidence_payload(
        "semaglutide", entry.harm_effects, negative_qol_claimed=True
    )
    assert [row["kind"] for row in rows] == ["direct", "direct", "negative_qol"]
    assert _unsourced_harm_marks({"harm_evidence": rows}) == ("†", "†")
    assert _unsourced_harm_marks({"harm_evidence": []}) == ("", "")


def test_a_ground_up_item_charges_its_loss_apart_from_its_gain(ground_up_inputs):
    """Netting first would shrink the loss with the gain's guard."""
    context, baseline, items, specs = ground_up_inputs
    spec = replace(specs["semaglutide"], qol_annual=0.01, qol_penalty_annual=0.004)

    def value(**changes):
        return estimate_item(
            items["semaglutide"], replace(spec, **changes), baseline, context
        )

    both = value()
    gain, loss = value(qol_penalty_annual=0.0), value(qol_annual=0.0)
    assert loss["general_qol_qaly"] < 0.0 < gain["general_qol_qaly"]
    assert both["general_qol_qaly"] == pytest.approx(
        gain["general_qol_qaly"] + loss["general_qol_qaly"], abs=2e-4
    )
    # Overlap may shrink the gain only.
    for field in ("non_sleep_benefit_qaly", "legacy_benefit_qaly"):
        assert both[field] == pytest.approx(gain[field], abs=1e-12)
    general = both["qaly_lineage"]["components"]["general_qol"]
    assert general["annual_utility"] == pytest.approx(0.006)
    assert general["annual_utility_penalty"] == pytest.approx(0.004)
    assert "negative_qol_annual" in {row["id"] for row in both["harm_evidence"]}
