"""Evidence grades and cited sources agree (Nasacort, omega-3 items)."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optiqal.catalog import CATALOG, simulate_catalog_entry
from optiqal.evidence import load_studies
from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    build_additional_specs,
    build_specs,
    load_baseline,
    resolve_protocol_context,
    resolve_stack_spec,
    sample_qol_component_draws,
)
from optiqal.qol_annotations import general_qol_evidence_for, sleep_relief_evidence_for
from optiqal.ratchets import DEFAULT_RATCHET_DIRECTORY, read_ratchet

ROWS = {row.id: row for row in load_studies()}
RCT_DESIGNS = frozenset(
    {"rct_standard", "rct_preregistered_hard_endpoint", "meta_analysis_rcts"}
)
GRADES = ("high", "moderate", "low", "very-low")
_PUBMED = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)")


def _pmids(sources) -> set[str]:
    return {match.group(1) for source in sources for match in _PUBMED.finditer(source)}


def _linked_rows(item_id: str):
    return [ROWS[study_id] for study_id in CATALOG[item_id].study_ids]


def _profile() -> Profile:
    return Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="active",
    )


# ---------------------------------------------------------------------------
# Nasacort
# ---------------------------------------------------------------------------


def test_nasacort_grade_is_not_high_on_its_cited_evidence():
    """Nasacort's catalog sources are association studies; the RCTs are small.

    No linked study row (and so no direct quality-of-life row) backs a "high"
    grade, so the grade must sit below it.
    """
    entry = CATALOG["nasacort_nightly"]
    assert entry.evidence_quality == "low"
    assert entry.study_ids == []
    assert "rhinitis" in entry.notes
    # The cited ground-up spec carries both treatment RCTs.
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    spec = dict(build_specs(baseline, context))["nasacort_nightly"]
    assert {"14694248", "12635578"} <= _pmids(resolve_stack_spec(spec).sources)


def test_nasacort_annotations_cite_both_trials_with_a_transport_note():
    entry = CATALOG["nasacort_nightly"]
    general = general_qol_evidence_for(
        "nasacort_nightly", sleep_component_relief=entry.sleep_component_relief
    )
    sleep = sleep_relief_evidence_for("nasacort_nightly")
    for evidence in (general, sleep):
        assert evidence is not None
        assert evidence.study_quality == "rct_placebo_patient_reported"
        cited = " ".join(evidence.sources)
        assert "14694248" in cited and "12635578" in cited
        assert "rhinitis" in evidence.note


def test_high_grade_with_linked_rows_needs_a_direct_rct_row():
    """Where an item links study rows, a "high" grade needs direct RCT support.

    Most catalog sources are bare URLs with no design metadata, so this check
    covers only items with linked rows.
    """
    for item_id, entry in CATALOG.items():
        rows = _linked_rows(item_id)
        if entry.evidence_quality != "high" or not rows:
            continue
        assert any(
            row.role == "direct" and row.design in RCT_DESIGNS for row in rows
        ), item_id


@settings(max_examples=8, deadline=None, derandomize=True, database=None)
@given(grade=st.sampled_from(GRADES))
def test_grade_never_moves_an_annotated_item_catalog_mean(grade):
    """The per-claim guard replaces the grade multiplier; it never stacks."""
    entry = CATALOG["nasacort_nightly"]
    base, base_draws = simulate_catalog_entry(
        entry, _profile(), n_simulations=300, random_state=5
    )
    graded, graded_draws = simulate_catalog_entry(
        replace(entry, evidence_quality=grade),
        _profile(),
        n_simulations=300,
        random_state=5,
    )
    assert graded["total_qaly"] == base["total_qaly"]
    np.testing.assert_array_equal(graded_draws.net(), base_draws.net())


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(
    mean=st.floats(-0.05, 0.05).filter(lambda value: abs(value) > 1e-9),
    grade=st.sampled_from(GRADES),
)
def test_grade_widens_ground_up_qol_draws_but_keeps_the_mean(mean, grade):
    draws = sample_qol_component_draws(
        mean,
        item_id="nasacort_nightly",
        component="general_qol",
        evidence_quality=grade,
        n_simulations=400,
    )
    assert float(np.mean(draws)) == pytest.approx(mean, rel=1e-9, abs=1e-15)
    lower = sample_qol_component_draws(
        mean,
        item_id="nasacort_nightly",
        component="general_qol",
        evidence_quality="high",
        n_simulations=400,
    )
    assert np.std(draws) >= np.std(lower) - 1e-15


# ---------------------------------------------------------------------------
# Omega-3 items
# ---------------------------------------------------------------------------

EPA_TRIAL_PMIDS = {"30415628", "33190147", "30415637", "32114706", "34612056"}
EPA_VERIFIED_PMIDS = {"30415628", "30415637", "32114706"}


def test_high_epa_catalog_cites_trials_only_through_verified_rows():
    entry = CATALOG["omega3_epa_2g"]
    cited = _pmids(entry.sources)
    assert EPA_VERIFIED_PMIDS <= cited
    linked = {pmid for row in _linked_rows("omega3_epa_2g") for pmid in row.identifiers}
    assert cited <= linked
    # Khan 2021, with cod liver oil (``study_differences.POOLS_FROM_PAPERS``).
    assert entry.hr_observed == 0.97


def test_ground_up_high_epa_spec_cites_all_five_trials():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    spec = build_additional_specs(baseline, context)["omega3_epa_2g"]
    assert EPA_TRIAL_PMIDS <= _pmids(resolve_stack_spec(spec).sources)


def test_catalog_pubmed_citations_on_touched_items_are_registered_or_known_debt():
    known = {
        entry.id
        for entry in read_ratchet(
            DEFAULT_RATCHET_DIRECTORY / "known_unverified_atoms.yaml"
        )
    }
    for item_id in ("nasacort_nightly", "omega3_clo", "omega3_epa_2g"):
        linked = {pmid for row in _linked_rows(item_id) for pmid in row.identifiers}
        for pmid in _pmids(CATALOG[item_id].sources):
            assert pmid in linked or f"catalog:{item_id}:pmid:{pmid}" in known, (
                item_id,
                pmid,
            )
