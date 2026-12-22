"""The harm guard: unsourced harms are shrunk like benefits, with a floor."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.harm_annotations as harm_annotations
from optiqal.analyzer import AnalysisConfig, Decision
from optiqal.analyzer import _evaluate_decision as evaluate_decision
from optiqal.catalog import (
    CATALOG,
    EVIDENCE_EFFECT_MULTIPLIERS,
    simulate_catalog_entry,
)
from optiqal.harm_annotations import (
    DEFAULT_HARM_GUARD,
    DIRECT_HARM_EVIDENCE,
    HARM_GUARD_MODES,
    INTERACTION_RULE_EVIDENCE,
    NEGATIVE_QOL_EVIDENCE,
    HarmEvidence,
    catalog_negative_qol_guard,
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


BENEFITS_ONLY_FIXTURE = json.loads(
    (
        Path(__file__).parent / "fixtures" / "harm_guard_benefits_only_rows.json"
    ).read_text()
)


def _rebaseline_script():
    import importlib.util

    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "rebaseline_harm_guard_benefits_only.py"
    )
    spec = importlib.util.spec_from_file_location("rebaseline_harm_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benefits_only_fixture_was_recorded_before_the_harm_guard():
    assert BENEFITS_ONLY_FIXTURE["generated_from"].startswith("base commit 2ddb81e9")
    script = _rebaseline_script()
    expected_keys = {
        f"{tag_name}::{item_id}"
        for tag_name in script.TAG_SETS
        for item_id in script.harmed_item_ids()
    }
    assert set(BENEFITS_ONLY_FIXTURE["rows"]) == expected_keys
    # Items added after the base commit are declared in the script; every
    # other harmed item must be in the fixture.
    assert set(script.POST_BASE_ITEM_IDS) <= set(CATALOG)
    assert set(HARMED_IDS) - set(script.POST_BASE_ITEM_IDS) <= set(
        script.harmed_item_ids()
    )
    triggered = {
        key.split("::")[1]
        for key, row in BENEFITS_ONLY_FIXTURE["rows"].items()
        if row["interaction_harm_qaly"] != 0
    }
    # The tagged rows exercise every stack rule.
    for rule_id in INTERACTION_RULE_EVIDENCE:
        carriers = {
            item_id
            for item_id, entry in CATALOG.items()
            if any(rule.id == rule_id for rule in entry.interaction_rules)
        }
        assert carriers & triggered, rule_id


@pytest.fixture(scope="module")
def benefits_only_rows_now():
    return _rebaseline_script().benefits_only_rows()


@pytest.mark.parametrize("key", sorted(BENEFITS_ONLY_FIXTURE["rows"]))
def test_benefits_only_reproduces_the_pre_guard_catalog_rows(
    key, benefits_only_rows_now
):
    """Old code (fixture, base commit) vs new code under benefits_only.

    The fixture holds rows the base commit produced before the harm guard
    existed; the omega-3 AF harm, added later with no switch, is removed on
    both sides.
    """
    old = BENEFITS_ONLY_FIXTURE["rows"][key]
    new = benefits_only_rows_now[key]
    for field, value in old.items():
        assert new[field] == pytest.approx(value, rel=1e-9, abs=1e-12), field


@pytest.mark.parametrize(
    "item_id", [item_id for item_id in HARMED_IDS if CATALOG[item_id].qol_annual < 0]
)
def test_benefits_only_negative_qol_keeps_the_legacy_multiplier(item_id):
    entry = CATALOG[item_id]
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
    guard = harm_qol_evidence("trazodone_50mg", evidence, "symmetric")
    assert guard.study_quality == "rct_placebo_patient_reported"
    assert guard.anchor == "authored_shaded"
    assert harm_guard_multiplier(
        "trazodone_50mg", evidence, "symmetric"
    ) == pytest.approx(0.80 * 0.75)
    # The default floor lifts that to what the mildest tier retains.
    assert harm_guard_multiplier("trazodone_50mg", evidence) == pytest.approx(
        0.90 * 0.75
    )


def test_item_without_qol_tier_uses_the_mildest_tier():
    evidence = DIRECT_HARM_EVIDENCE[("egcg_400", "liver_injury")]
    guard = harm_qol_evidence("egcg_400", evidence)
    assert guard.study_quality == "rct_objective_endpoint"
    assert QOL_STUDY_QUALITY_SHRINKAGE[guard.study_quality] == min(
        QOL_STUDY_QUALITY_SHRINKAGE.values()
    )


def test_catalog_negative_qol_never_charges_more_than_benefits_only():
    """The harm guard adds skepticism to the legacy grade multiplier, never less.

    A very-low item with no QoL tier: the mildest-tier harm guard (0.675)
    retains more than the legacy grade multiplier (0.5), so the legacy
    multiplier applies in both modes.
    """
    entry = replace(CATALOG["egcg_400"], qol_annual=-0.004, evidence_quality="very-low")
    with mock.patch.dict(
        NEGATIVE_QOL_EVIDENCE,
        {"egcg_400": HarmEvidence(basis="authored_guess", note="test row")},
    ):
        guard = harm_qol_evidence("egcg_400", NEGATIVE_QOL_EVIDENCE["egcg_400"])
        assert guard.multiplier_mean > EVIDENCE_EFFECT_MULTIPLIERS["very-low"]
        assert catalog_negative_qol_guard("egcg_400", 0.5, "symmetric") is None
        values = {
            mode: entry.effective_qol_annual(harm_guard=mode)
            for mode in HARM_GUARD_MODES
        }
        assert values["symmetric"] == values["benefits_only"] == -0.004 * 0.5
        row = item_harm_evidence_payload(
            "egcg_400",
            [],
            negative_qol_claimed=True,
            negative_qol_legacy_multiplier=0.5,
        )[-1]
        assert (row["multiplier"], row["multiplier_rule"]) == (0.5, "legacy_grade")


def _sourced(note: str = "test row") -> HarmEvidence:
    return HarmEvidence(
        basis="primary_source_figure",
        note=note,
        sources=("https://pubmed.ncbi.nlm.nih.gov/1/",),
    )


loss_distribution = st.one_of(
    st.floats(0.0, 0.05).map(lambda v: Distribution("point", {"value": v})),
    st.tuples(st.floats(0.0, 0.05), st.floats(0.0, 0.02)).map(
        lambda t: Distribution("normal", {"mean": t[0], "sd": t[1]})
    ),
    st.tuples(st.floats(0.0, 0.03), st.floats(0.0, 0.03)).map(
        lambda t: Distribution("uniform", {"min": t[0], "max": t[0] + t[1]})
    ),
)
NEGATIVE_QOL_IDS = sorted(
    item_id for item_id in HARMED_IDS if CATALOG[item_id].qol_annual < 0
)
ALL_RULE_TAGS = ["sedating", "bleeding_stack", "bleeding_stack", "vitamin_d"]


def _with_generated_harms(data, entry):
    """The entry with every harm and rule loss, and its QoL, redrawn."""

    def redraw(harm):
        changes = {}
        for name in ("annual_qaly_loss", "event_qaly_loss", "chronic_annual_qaly_loss"):
            if getattr(harm, name, None) is not None:
                changes[name] = data.draw(loss_distribution, label=f"{harm.id}.{name}")
        return replace(harm, **changes) if changes else harm

    changes = {
        "harm_effects": [redraw(harm) for harm in entry.harm_effects],
        "interaction_rules": [redraw(rule) for rule in entry.interaction_rules],
    }
    if entry.qol_annual < 0:
        changes["qol_annual"] = -data.draw(st.floats(1e-5, 0.01), label="qol")
        changes["evidence_quality"] = data.draw(
            st.sampled_from(sorted(EVIDENCE_EFFECT_MULTIPLIERS)), label="grade"
        )
    return replace(entry, **changes)


def _rows_by_mode(entry, tags, seed):
    return {
        mode: simulate_catalog_entry(
            entry,
            PROFILE,
            n_simulations=64,
            random_state=seed,
            active_interaction_tags=tags,
            harm_guard=mode,
        )
        for mode in HARM_GUARD_MODES
    }


def _assert_modes_agree(entry, rows):
    old_row, old_draws = rows["benefits_only"]
    fields = ("harm_qaly", "direct_harm_qaly", "interaction_harm_qaly", "qol_qaly")
    for mode in HARM_GUARD_MODES:
        row, draws = rows[mode]
        np.testing.assert_array_equal(draws, old_draws)
        for field in fields:
            assert row[field] == old_row[field], (mode, field)
        assert entry.effective_qol_annual(harm_guard=mode) == (
            entry.effective_qol_annual(harm_guard="benefits_only")
        )


@pytest.mark.parametrize("item_id", NEGATIVE_QOL_IDS)
def test_negative_qol_items_agree_across_modes_at_multiplier_one(item_id):
    """Every catalog negative-QoL item, through simulate_catalog_entry."""
    entry = CATALOG[item_id]
    with mock.patch.object(
        harm_annotations, "harm_qol_evidence", lambda *args, **kwargs: None
    ):
        _assert_modes_agree(entry, _rows_by_mode(entry, ALL_RULE_TAGS, 7))
    with mock.patch.dict(NEGATIVE_QOL_EVIDENCE, {item_id: _sourced()}):
        rows = _rows_by_mode(entry, [], 7)
        assert rows["symmetric"][0]["qol_qaly"] == rows["benefits_only"][0]["qol_qaly"]
        row = next(
            r
            for r in rows["symmetric"][0]["harm_evidence"]
            if r["kind"] == "negative_qol"
        )
        assert row["multiplier_rule"] == "legacy_grade"
        assert row["multiplier"] == pytest.approx(entry.evidence_effect_multiplier())
    # Unpatched, the unsourced claim is shrunk by the harm guard, never more
    # than the legacy grade multiplier would keep.
    rows = _rows_by_mode(entry, [], 7)
    assert rows["benefits_only"][0]["qol_qaly"] < rows["symmetric"][0]["qol_qaly"] < 0


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    data=st.data(),
    item_id=st.sampled_from(HARMED_IDS),
    tagged=st.booleans(),
    seed=st.integers(0, 2**31 - 1),
)
def test_sourced_harms_are_invariant_to_the_switch(data, item_id, tagged, seed):
    """Mark every harm term of an item sourced: both modes give the same draws.

    Covers direct harms, stack rules and negative QoL claims, over generated
    loss distributions and evidence grades.
    """
    entry = _with_generated_harms(data, CATALOG[item_id])
    direct = {(item_id, harm.id): _sourced() for harm in entry.harm_effects}
    rules = {rule.id: _sourced() for rule in entry.interaction_rules}
    negative = {item_id: _sourced()} if entry.qol_annual < 0 else {}
    with (
        mock.patch.dict(DIRECT_HARM_EVIDENCE, direct),
        mock.patch.dict(INTERACTION_RULE_EVIDENCE, rules),
        mock.patch.dict(NEGATIVE_QOL_EVIDENCE, negative),
    ):
        for harm in entry.harm_effects:
            assert guard_harm_effect(item_id, harm, "symmetric") is harm
        for rule in entry.interaction_rules:
            assert guard_interaction_rule(rule, "symmetric") is rule
        rows = _rows_by_mode(entry, ALL_RULE_TAGS if tagged else [], seed)
        _assert_modes_agree(entry, rows)
        assert all(
            row["multiplier"] == 1.0 or row.get("multiplier_rule") == "legacy_grade"
            for row in rows["symmetric"][0]["harm_evidence"]
        )


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    data=st.data(),
    item_id=st.sampled_from(HARMED_IDS),
    tagged=st.booleans(),
    seed=st.integers(0, 2**31 - 1),
)
def test_modes_agree_when_the_multiplier_is_one(data, item_id, tagged, seed):
    """With the harm guard's retained fraction at 1, the modes coincide.

    Patches the guard itself (every path reads ``harm_qol_evidence``), so it
    covers direct harms, stack rules and the catalog negative-QoL leg.
    """
    entry = _with_generated_harms(data, CATALOG[item_id])
    with mock.patch.object(
        harm_annotations, "harm_qol_evidence", lambda *args, **kwargs: None
    ):
        rows = _rows_by_mode(entry, ALL_RULE_TAGS if tagged else [], seed)
        _assert_modes_agree(entry, rows)


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    data=st.data(),
    item_id=st.sampled_from(HARMED_IDS),
    tagged=st.booleans(),
    seed=st.integers(0, 2**31 - 1),
)
def test_symmetric_never_charges_more_than_benefits_only(data, item_id, tagged, seed):
    """benefits_only <= symmetric_floor <= symmetric <= 0 on every harm term.

    Harms are negative QALYs: the floor keeps at least as much of each harm
    as plain symmetric does, and neither keeps more than benefits_only.
    """
    entry = _with_generated_harms(data, CATALOG[item_id])
    rows = _rows_by_mode(entry, ALL_RULE_TAGS if tagged else [], seed)
    symmetric = rows["symmetric"][0]
    floor = rows["symmetric_floor"][0]
    old = rows["benefits_only"][0]
    tolerance = 1e-12
    for field in ("direct_harm_qaly", "interaction_harm_qaly"):
        assert old[field] - tolerance <= floor[field], field
        assert floor[field] <= symmetric[field] + tolerance, field
        assert symmetric[field] <= tolerance, field
    if entry.qol_annual < 0:
        legacy = entry.evidence_effect_multiplier()
        values = {
            mode: entry.effective_qol_annual(harm_guard=mode)
            for mode in HARM_GUARD_MODES
        }
        assert entry.raw_qol_annual() * legacy == values["benefits_only"]
        assert (
            values["benefits_only"]
            <= values["symmetric_floor"]
            <= values["symmetric"]
            <= 0
        )


def test_floor_mode_never_retains_less_than_the_mildest_tier():
    mildest = harm_guard_multiplier(
        None,
        HarmEvidence(
            basis="authored_guess",
            note="x",
            fallback_study_quality="rct_objective_endpoint",
        ),
    )
    rows = [
        (item_id, evidence) for (item_id, _), evidence in DIRECT_HARM_EVIDENCE.items()
    ] + [(item_id, evidence) for item_id, evidence in NEGATIVE_QOL_EVIDENCE.items()]
    for item_id, evidence in rows:
        symmetric = harm_guard_multiplier(item_id, evidence, "symmetric")
        floor = harm_guard_multiplier(item_id, evidence, "symmetric_floor")
        if evidence.sourced:
            assert symmetric == floor == 1.0
        else:
            assert floor == pytest.approx(max(symmetric, mildest)), item_id
    # The weak-evidence items' harms are no longer discounted hardest, and the
    # floor is what every caller gets unless it asks for something else.
    assert DEFAULT_HARM_GUARD == "symmetric_floor"
    mouth_tape = DIRECT_HARM_EVIDENCE[
        ("mouth_tape_nightly", "mouth_tape_irritation_or_fragmentation")
    ]
    assert harm_guard_multiplier(
        "mouth_tape_nightly", mouth_tape, "symmetric"
    ) == pytest.approx(0.225)
    assert harm_guard_multiplier("mouth_tape_nightly", mouth_tape) == pytest.approx(
        mildest
    )
    assert mildest == pytest.approx(0.675)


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
        return loss * harm_guard_multiplier(None, evidence, "symmetric")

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
