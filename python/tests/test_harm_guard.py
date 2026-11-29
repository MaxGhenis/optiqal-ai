"""The symmetric harm guard: unsourced harms are shrunk like benefits."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.harm_annotations as harm_annotations
from optiqal.analyzer import AnalysisConfig, Decision
from optiqal.analyzer import _evaluate_decision as evaluate_decision
from optiqal.catalog import CATALOG, simulate_catalog_entry
from optiqal.harm_annotations import (
    DIRECT_HARM_EVIDENCE,
    HARM_GUARD_MODES,
    INTERACTION_RULE_EVIDENCE,
    NEGATIVE_QOL_EVIDENCE,
    HarmEvidence,
    guard_catalog_entries,
    guard_catalog_entry,
    guard_harm_effect,
    guard_interaction_rule,
    harm_guard_multiplier,
    harm_qol_evidence,
    item_harm_evidence_payload,
    validate_harm_guard,
)
from optiqal.intervention import Distribution, HarmEffect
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
    unsourced_harm_summary,
)
from optiqal.qol_evidence import QOL_STUDY_QUALITY_SHRINKAGE
from optiqal.ratchets import (
    DEFAULT_RATCHET_DIRECTORY,
    HARM_RATCHET_FILENAME,
    generate_known_unsourced_harms,
    read_ratchet,
)
from optiqal.simulate import simulate_qaly_profile_vectorized

PROFILE = Profile(
    age=40,
    sex="male",
    bmi_category="normal",
    smoking_status="never",
    has_diabetes=False,
    has_hypertension=False,
    activity_level="active",
)
HARMED_IDS = sorted(
    item_id
    for item_id, entry in CATALOG.items()
    if entry.harm_effects or entry.interaction_rules or entry.qol_annual < 0
)
UNHARMED_IDS = sorted(
    item_id
    for item_id, entry in CATALOG.items()
    if not entry.harm_effects
    and not entry.interaction_rules
    and entry.qol_annual >= 0
    and all(effect.annual_qaly.mean >= 0 for effect in entry.qol_effects)
)
TIERS = sorted(QOL_STUDY_QUALITY_SHRINKAGE)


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
    """Catalog negatives and every ground-up spec whose net QoL is negative."""
    missing = [
        item_id
        for item_id, entry in CATALOG.items()
        if entry.qol_annual < 0 and item_id not in NEGATIVE_QOL_EVIDENCE
    ]
    baseline = load_baseline()
    specs = dict(build_specs(baseline))
    specs.update(build_additional_specs(baseline))
    for item_id, spec in specs.items():
        resolved = resolve_stack_spec(spec, CATALOG.get(item_id))
        if resolved.qol_annual < 0 and item_id not in NEGATIVE_QOL_EVIDENCE:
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


def test_sourced_harm_requires_sources():
    with pytest.raises(ValueError):
        HarmEvidence(basis="primary_source_figure", note="x")
    with pytest.raises(ValueError):
        HarmEvidence(basis="made_up", note="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_harm_guard("both")


# ---------------------------------------------------------------------------
# benefits_only reproduces the old path exactly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item_id", HARMED_IDS)
def test_benefits_only_returns_the_catalog_harm_objects(item_id):
    entry = CATALOG[item_id]
    assert guard_catalog_entry(entry, "benefits_only") is entry
    intervention = entry.to_intervention(harm_guard="benefits_only")
    assert len(intervention.harm_model) == len(entry.harm_effects)
    for guarded, original in zip(intervention.harm_model, entry.harm_effects):
        assert guarded is original
    for guarded, original in zip(
        intervention.interaction_rules, entry.interaction_rules
    ):
        assert guarded is original
    entries = {item_id: entry}
    assert guard_catalog_entries(entries, "benefits_only") is entries


def _old_path_row(entry, tags, random_state):
    """The pre-guard catalog row: raw harm lists, legacy negative-QoL multiplier."""
    intervention = entry.to_intervention(profile=PROFILE, harm_guard="benefits_only")
    intervention = replace(
        intervention,
        harm_model=list(entry.harm_effects),
        interaction_rules=list(entry.interaction_rules),
    )
    return simulate_catalog_entry(
        entry,
        PROFILE,
        n_simulations=400,
        random_state=random_state,
        active_interaction_tags=tags,
        intervention=intervention,
        harm_guard="benefits_only",
    )


@pytest.mark.parametrize("item_id", HARMED_IDS)
def test_benefits_only_reproduces_old_catalog_rows_item_by_item(item_id):
    entry = CATALOG[item_id]
    tags = ["sedation_stack", "bleeding_stack", "vitamin_d"]
    old_row, old_draws = _old_path_row(entry, tags, 11)
    row, draws = simulate_catalog_entry(
        entry,
        PROFILE,
        n_simulations=400,
        random_state=11,
        active_interaction_tags=tags,
        harm_guard="benefits_only",
    )
    np.testing.assert_array_equal(draws, old_draws)
    for field in ("total_qaly", "harm_qaly", "interaction_harm_qaly", "qol_qaly"):
        assert row[field] == old_row[field], field
    if entry.raw_qol_annual() < 0:
        # Legacy rule: a negative QoL claim takes the flat evidence multiplier.
        assert entry.effective_qol_annual(harm_guard="benefits_only") == (
            entry.raw_qol_annual() * entry.evidence_effect_multiplier()
        )


def _ground_up_inputs():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    items = {item["id"]: item for item in load_protocol_items(context)}
    specs = dict(build_specs(baseline, context))
    specs.update(build_additional_specs(baseline, context))
    return context, baseline, items, specs


GROUND_UP_HARMED = [
    "trazodone_50mg",
    "finasteride_1.25mg",
    "semaglutide",
    "berberine_500",
    "aspirin_81mg",
    "melatonin_300mcg",
]


@pytest.fixture(scope="module")
def ground_up_inputs():
    return _ground_up_inputs()


@pytest.mark.parametrize("item_id", GROUND_UP_HARMED)
def test_benefits_only_ground_up_keeps_raw_harms(item_id, ground_up_inputs):
    from optiqal.protocol_ground_up import simulate_structured_qaly

    context, baseline, items, specs = ground_up_inputs
    if item_id not in items:
        pytest.skip(f"{item_id} is not in the fixture protocol")
    old = estimate_item(
        items[item_id],
        specs[item_id],
        baseline,
        replace(context, harm_guard="benefits_only"),
    )
    claimed = old["qol_evidence"]["general_qol_claimed_qaly"]
    if claimed < 0:
        assert old["general_qol_qaly"] == pytest.approx(claimed, abs=1e-4)
        assert old["qol_evidence"]["negative_general_qol"] is None
    raw_simulated = simulate_structured_qaly(
        specs[item_id], item_id, profile=context.profile, harm_guard="benefits_only"
    )
    assert all(row["multiplier"] == 1.0 for row in old["harm_evidence"])
    assert old["direct_harm_qaly"] == round(raw_simulated["direct_harm_qaly"], 4)


# ---------------------------------------------------------------------------
# symmetric: unsourced harms shrink, sourced harms do not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item_id", GROUND_UP_HARMED)
def test_symmetric_ground_up_shrinks_unsourced_harms(item_id, ground_up_inputs):
    context, baseline, items, specs = ground_up_inputs
    if item_id not in items:
        pytest.skip(f"{item_id} is not in the fixture protocol")
    old = estimate_item(
        items[item_id],
        specs[item_id],
        baseline,
        replace(context, harm_guard="benefits_only"),
    )
    new = estimate_item(
        items[item_id],
        specs[item_id],
        baseline,
        replace(context, harm_guard="symmetric"),
    )
    assert new["harm_guard"] == "symmetric"
    assert 0 >= new["direct_harm_qaly"] >= old["direct_harm_qaly"]
    claimed = new["qol_evidence"]["general_qol_claimed_qaly"]
    if claimed < 0:
        lineage = new["qol_evidence"]["negative_general_qol"]
        assert lineage is not None
        assert new["general_qol_qaly"] == pytest.approx(
            claimed * lineage["multiplier_mean"], abs=1e-4
        )
        assert claimed <= new["general_qol_qaly"] <= 0
    rows = new["harm_evidence"]
    assert rows and all(row["classification"] == "unsourced" for row in rows)
    assert all(0 < row["multiplier"] < 1 for row in rows)
    summary = unsourced_harm_summary([new])
    assert {row["harm_id"] for row in summary} == {row["id"] for row in rows}


def test_trazodone_harm_takes_its_own_qol_tier():
    """Trazodone's general-QoL tier is placebo-controlled patient-reported."""
    evidence = DIRECT_HARM_EVIDENCE[("trazodone_50mg", "daytime_sedation")]
    guard = harm_qol_evidence("trazodone_50mg", evidence)
    assert guard.study_quality == "rct_placebo_patient_reported"
    assert guard.anchor == "authored_shaded"
    assert harm_guard_multiplier("trazodone_50mg", evidence) == pytest.approx(
        0.80 * 0.75
    )


def test_item_without_qol_tier_uses_the_mildest_tier():
    evidence = DIRECT_HARM_EVIDENCE[("egcg_400", "liver_injury")]
    guard = harm_qol_evidence("egcg_400", evidence)
    assert guard.study_quality == "rct_objective_endpoint"
    assert QOL_STUDY_QUALITY_SHRINKAGE[guard.study_quality] == min(
        QOL_STUDY_QUALITY_SHRINKAGE.values()
    )


def test_sourced_harm_is_invariant_to_the_switch(monkeypatch):
    sourced = HarmEvidence(
        basis="primary_source_figure",
        note="test row",
        sources=("https://pubmed.ncbi.nlm.nih.gov/1/",),
    )
    monkeypatch.setitem(
        DIRECT_HARM_EVIDENCE, ("trazodone_50mg", "daytime_sedation"), sourced
    )
    entry = CATALOG["trazodone_50mg"]
    rows = {
        mode: simulate_catalog_entry(
            entry, PROFILE, n_simulations=300, random_state=3, harm_guard=mode
        )
        for mode in HARM_GUARD_MODES
    }
    assert (
        rows["symmetric"][0]["direct_harm_qaly"]
        == (rows["benefits_only"][0]["direct_harm_qaly"])
    )
    harm = entry.harm_effects[0]
    assert guard_harm_effect("trazodone_50mg", harm, "symmetric") is harm


def test_modes_agree_when_the_multiplier_is_one(monkeypatch):
    monkeypatch.setattr(
        harm_annotations, "harm_guard_multiplier", lambda *args, **kwargs: 1.0
    )
    for item_id in ("trazodone_50mg", "semaglutide", "aspirin_81mg"):
        entry = CATALOG[item_id]
        draws = {
            mode: simulate_qaly_profile_vectorized(
                entry.to_intervention(harm_guard=mode),
                PROFILE,
                n_simulations=300,
                active_interaction_tags=["bleeding_stack", "sedation_stack"],
                random_state=5,
                return_qaly_gains=True,
            )[1]
            for mode in HARM_GUARD_MODES
        }
        np.testing.assert_array_equal(draws["symmetric"], draws["benefits_only"])


@pytest.mark.parametrize("item_id", UNHARMED_IDS[:12])
def test_items_without_harms_are_untouched(item_id):
    """Null harm: an item with no harm terms is identical under both modes."""
    entry = CATALOG[item_id]
    rows = [
        simulate_catalog_entry(
            entry, PROFILE, n_simulations=200, random_state=9, harm_guard=mode
        )
        for mode in HARM_GUARD_MODES
    ]
    np.testing.assert_array_equal(rows[0][1], rows[1][1])
    assert rows[0][0]["harm_evidence"] == []


@pytest.mark.parametrize("item_id", ["trazodone_50mg", "semaglutide", "berberine_500"])
@pytest.mark.parametrize("mode", HARM_GUARD_MODES)
def test_drop_is_negated_add_under_each_mode(item_id, mode):
    config = AnalysisConfig(
        profile=PROFILE, n_simulations=64, random_state=4, harm_guard=mode
    )
    add, add_draws = evaluate_decision(Decision("add", item_id, "x"), config)
    drop, drop_draws = evaluate_decision(Decision("drop", item_id, "x"), config)
    np.testing.assert_array_equal(drop_draws, -add_draws)
    assert drop["total_qaly"] == -add["total_qaly"]


@pytest.mark.parametrize("item_id", ["trazodone_50mg", "semaglutide"])
def test_symmetric_guard_is_deterministic(item_id):
    entry = CATALOG[item_id]
    first = simulate_catalog_entry(entry, PROFILE, n_simulations=200, random_state=8)
    second = simulate_catalog_entry(entry, PROFILE, n_simulations=200, random_state=8)
    np.testing.assert_array_equal(first[1], second[1])


def test_symmetric_catalog_shrinks_negative_qol_by_the_harm_guard():
    entry = CATALOG["berberine_500"]
    guard = harm_qol_evidence("berberine_500", NEGATIVE_QOL_EVIDENCE["berberine_500"])
    assert entry.effective_qol_annual() == pytest.approx(
        entry.raw_qol_annual() * guard.multiplier_mean
    )
    assert entry.raw_qol_annual() < entry.effective_qol_annual() < 0


def test_stack_rules_take_the_guard_in_protocol_states():
    from optiqal.protocol_overlap import ProtocolInteractionEvaluator

    ids = ["trazodone_50mg", "doxepin_3mg"]
    estimates = {item_id: {"total_qaly": 0.0} for item_id in ids}
    values = {}
    for mode in HARM_GUARD_MODES:
        evaluator = ProtocolInteractionEvaluator(
            estimates,
            {item_id: 10.0 for item_id in ids},
            PROFILE,
            0.03,
            "component",
            mode,
        )
        values[mode] = evaluator.evaluate(ids)[0]
    multiplier = harm_guard_multiplier(
        None, INTERACTION_RULE_EVIDENCE["sedation_stack"]
    )
    assert values["benefits_only"] < 0
    assert values["symmetric"] == pytest.approx(values["benefits_only"] * multiplier)


def test_payload_rows_and_markdown_marks():
    entry = CATALOG["semaglutide"]
    rows = item_harm_evidence_payload(
        "semaglutide", entry.harm_effects, negative_qol_claimed=True
    )
    assert [row["kind"] for row in rows] == ["direct", "direct", "negative_qol"]
    assert _unsourced_harm_marks({"harm_evidence": rows}) == ("†", "†")
    assert _unsourced_harm_marks({"harm_evidence": []}) == ("", "")


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

loss_distributions = st.one_of(
    st.floats(0.0, 0.05).map(lambda v: Distribution("point", {"value": v})),
    st.tuples(st.floats(0.0, 0.05), st.floats(0.0, 0.02)).map(
        lambda t: Distribution("normal", {"mean": t[0], "sd": t[1]})
    ),
)


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(
    item_id=st.sampled_from(sorted({key[0] for key in DIRECT_HARM_EVIDENCE})),
    annual=loss_distributions,
    event=loss_distributions,
    probability=st.floats(0.0, 0.2),
    mode=st.sampled_from(HARM_GUARD_MODES),
    seed=st.integers(0, 2**31 - 1),
)
def test_guard_never_flips_a_harm_sign(item_id, annual, event, probability, mode, seed):
    harm_id = next(key[1] for key in DIRECT_HARM_EVIDENCE if key[0] == item_id)
    harm = HarmEffect(
        id=harm_id,
        annual_qaly_loss=annual,
        event_probability=Distribution("point", {"value": probability}),
        event_qaly_loss=event,
    )
    guarded = guard_harm_effect(item_id, harm, mode)
    multiplier = harm_guard_multiplier(
        item_id, DIRECT_HARM_EVIDENCE[(item_id, harm_id)], mode
    )
    assert 0.0 <= multiplier <= 1.0
    assert guarded.event_probability is harm.event_probability
    rng_a = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed)
    raw = np.clip(harm.annual_qaly_loss.sample(50, random_state=rng_a), 0, None)
    shrunk = np.clip(guarded.annual_qaly_loss.sample(50, random_state=rng_b), 0, None)
    assert np.all(shrunk >= 0)
    np.testing.assert_allclose(shrunk, multiplier * raw, rtol=1e-12, atol=1e-15)


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(
    tier_a=st.sampled_from(TIERS),
    tier_b=st.sampled_from(TIERS),
    loss=st.floats(1e-6, 0.05),
)
def test_shrinkage_is_monotone_in_tier(tier_a, tier_b, loss):
    """A better-evidenced tier never shrinks a harm more than a worse one."""

    def retained(tier):
        evidence = HarmEvidence(
            basis="authored_guess", note="x", fallback_study_quality=tier
        )
        return loss * harm_guard_multiplier(None, evidence)

    retention_a = 1.0 - QOL_STUDY_QUALITY_SHRINKAGE[tier_a]
    retention_b = 1.0 - QOL_STUDY_QUALITY_SHRINKAGE[tier_b]
    if retention_a >= retention_b:
        assert retained(tier_a) >= retained(tier_b)
    else:
        assert retained(tier_a) < retained(tier_b)
    assert 0 < retained(tier_a) <= loss


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    rule_id=st.sampled_from(sorted(INTERACTION_RULE_EVIDENCE)),
    mode=st.sampled_from(HARM_GUARD_MODES),
)
def test_rule_guard_is_item_independent(rule_id, mode):
    rule = next(
        rule
        for entry in CATALOG.values()
        for rule in entry.interaction_rules
        if rule.id == rule_id
    )
    guarded = guard_interaction_rule(rule, mode)
    carriers = [
        item_id
        for item_id, entry in CATALOG.items()
        if any(r.id == rule_id for r in entry.interaction_rules)
    ]
    for item_id in carriers:
        entry_rule = next(
            r
            for r in guard_catalog_entry(CATALOG[item_id], mode).interaction_rules
            if r.id == rule_id
        )
        assert entry_rule == guarded
