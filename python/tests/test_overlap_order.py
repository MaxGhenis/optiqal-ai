"""Evidence-tier ordering of the benefit-overlap queue.

Members of a benefit cluster (``cardiometabolic_support`` and the rest) keep
100%, 70%, 50%, ... of their value by rank. Ranking by claimed size alone put
the statin, the cluster's only member with large hard-endpoint RCTs, behind
cohort-tier garlic and cocoa, so the stack discarded most of its benefit.
``overlap_order="evidence_tier"`` ranks by study-quality tier first and
claimed value second; ``"claimed_value"`` keeps the old queue. Claimed-value
order is the minimum-penalty order, so the tier order can only raise the
cluster penalty. ``"claimed_value"`` is the default on every path (ground-up,
analyzer, public frontier).
"""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal.protocol_ground_up as pgu
from optiqal import CATALOG, Profile
from optiqal.analyzer import AnalysisConfig
from optiqal.catalog import CatalogEntry
from optiqal.confounding import STUDY_QUALITY_SHRINKAGE
from optiqal.protocol_ground_up import (
    build_state_marginal_decision_table,
    evaluate_protocol_state,
    make_spec,
    resolve_protocol_context,
)
from optiqal.stack_interactions import (
    BENEFIT_OVERLAP_RETENTION,
    DEFAULT_OVERLAP_ORDER,
    evidence_tier,
    expected_stack_interaction_qaly,
)
from optiqal.web_api import build_frontier_response, build_frontier_response_with_policy

TAG = "cardiometabolic_support"
SCHEDULE = BENEFIT_OVERLAP_RETENTION[TAG]
TIERS = sorted(STUDY_QUALITY_SHRINKAGE) + [None]
IDS = ("a", "b", "c", "d", "e", "f")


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


def _entry(item_id: str, study_quality: str | None) -> CatalogEntry:
    return CatalogEntry(
        id=item_id,
        name=item_id.upper(),
        category="supplement_current",
        hr_observed=1.0,
        log_sd=0.05,
        conf_alpha=1.0,
        conf_beta=1.0,
        annual_cost=0,
        benefit_tags=[TAG],
        study_quality=study_quality,
    )


def _penalty(item_ids, catalog, qalys, years=None, order="evidence_tier"):
    return expected_stack_interaction_qaly(
        item_ids=list(item_ids),
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys=qalys,
        item_active_years=years,
        overlap_order=order,
    )


def _oracle_untimed(catalog, qalys, order):
    """Single-tag reference for the untimed queue: sum of value x (1 - retained)."""
    members = [(item_id, q) for item_id, q in qalys.items() if q > 0]
    if len(members) < 2:
        return 0.0
    if order == "claimed_value":
        members.sort(key=lambda m: (-m[1], m[0]))
    else:
        members.sort(key=lambda m: (-evidence_tier(catalog[m[0]]), -m[1], m[0]))
    return -sum(
        q * (1.0 - SCHEDULE[min(rank, len(SCHEDULE) - 1)])
        for rank, (_, q) in enumerate(members)
    )


members_strategy = st.dictionaries(
    keys=st.sampled_from(IDS),
    values=st.tuples(
        st.sampled_from(TIERS),
        st.floats(min_value=1e-5, max_value=0.05),
        st.floats(min_value=0.5, max_value=40.0),
    ),
    min_size=2,
    max_size=len(IDS),
)


def _unpack(members):
    catalog = {
        item_id: _entry(item_id, tier) for item_id, (tier, _, _) in members.items()
    }
    qalys = {item_id: q for item_id, (_, q, _) in members.items()}
    years = {item_id: y for item_id, (_, _, y) in members.items()}
    return catalog, qalys, years


# --- the tier lookup ------------------------------------------------------


def test_evidence_tier_reads_the_engine_shrinkage_tiers():
    """One source of truth: CatalogEntry.study_quality -> priors.yaml retention."""
    for item_id, entry in CATALOG.items():
        assert evidence_tier(entry) == pytest.approx(
            1.0 - entry.effective_pub_bias_shrinkage()
        ), item_id
    statin = evidence_tier(CATALOG["statin_5mg"])
    assert statin > evidence_tier(CATALOG["garlic_1200"])
    assert statin > evidence_tier(CATALOG["cocoa_flavanols_500"])
    assert statin > evidence_tier(CATALOG["omega3_clo"])


def test_unknown_overlap_order_is_rejected():
    catalog, qalys, _ = _unpack(
        {"a": ("rct_standard", 0.01, 10), "b": (None, 0.02, 10)}
    )
    with pytest.raises(ValueError):
        _penalty(["a", "b"], catalog, qalys, order="largest_first")


# --- example: the statin queue --------------------------------------------


@pytest.mark.parametrize("timed", [False, True])
def test_statin_keeps_the_full_slot_ahead_of_bigger_cohort_claims(timed):
    ids = ["statin_5mg", "garlic_1200", "cocoa_flavanols_500"]
    catalog = {
        item_id: replace(CATALOG[item_id], benefit_tags=[TAG]) for item_id in ids
    }
    qalys = {"statin_5mg": 0.004, "garlic_1200": 0.007, "cocoa_flavanols_500": 0.006}
    years = {item_id: 15.0 for item_id in ids} if timed else None

    new, new_rows = _penalty(ids, catalog, qalys, years, "evidence_tier")
    old, old_rows = _penalty(ids, catalog, qalys, years, "claimed_value")

    assert "statin_5mg" not in new_rows[0]["item_ids"]
    assert "garlic_1200" not in old_rows[0]["item_ids"]
    assert "statin_5mg" in old_rows[0]["item_ids"]
    # The statin is the smallest claim, so giving it the 100% slot charges the
    # larger cohort claims more: the stack penalty grows.
    assert new < old < 0
    if not timed:
        assert new == pytest.approx(-(0.007 * 0.30 + 0.006 * 0.50))
        assert old == pytest.approx(-(0.006 * 0.30 + 0.004 * 0.50))


# --- properties -----------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(
    members=members_strategy,
    timed=st.booleans(),
    order=st.sampled_from(["evidence_tier", "claimed_value"]),
)
def test_total_penalty_does_not_depend_on_input_order(members, timed, order):
    catalog, qalys, years = _unpack(members)
    ids = list(members)
    reference = _penalty(ids, catalog, qalys, years if timed else None, order)
    for perm in list(permutations(ids))[:24]:
        assert (
            _penalty(perm, catalog, qalys, years if timed else None, order) == reference
        )


@settings(max_examples=150, deadline=None)
@given(members=members_strategy, timed=st.booleans(), tier=st.sampled_from(TIERS))
def test_equal_tiers_give_the_old_queue_exactly(members, timed, tier):
    catalog, qalys, years = _unpack(members)
    catalog = {item_id: _entry(item_id, tier) for item_id in catalog}
    ids = list(members)
    assert _penalty(ids, catalog, qalys, years if timed else None, "evidence_tier") == (
        _penalty(ids, catalog, qalys, years if timed else None, "claimed_value")
    )


@settings(max_examples=150, deadline=None)
@given(members=members_strategy, timed=st.booleans())
def test_highest_tier_member_keeps_the_full_slot(members, timed):
    catalog, qalys, years = _unpack(members)
    if timed:
        # Shared active window: every member is active in every modeled year.
        years = {item_id: 30.0 for item_id in years}
    tiers = {item_id: evidence_tier(entry) for item_id, entry in catalog.items()}
    best = max(tiers.values())
    leaders = [item_id for item_id, tier in tiers.items() if tier == best]
    if len(leaders) != 1:
        return
    _, rows = _penalty(list(members), catalog, qalys, years if timed else None)
    penalized = set(rows[0]["item_ids"]) if rows else set()
    assert leaders[0] not in penalized


@settings(max_examples=150, deadline=None)
@given(
    members=members_strategy, order=st.sampled_from(["evidence_tier", "claimed_value"])
)
def test_untimed_queue_matches_the_reference_arithmetic(members, order):
    """claimed_value is the pre-fix queue; evidence_tier only reorders it."""
    catalog, qalys, _ = _unpack(members)
    penalty, _ = _penalty(list(members), catalog, qalys, None, order)
    assert penalty == pytest.approx(_oracle_untimed(catalog, qalys, order), abs=1e-15)


@settings(max_examples=100, deadline=None)
@given(members=members_strategy)
def test_reordering_never_lowers_the_penalty(members):
    """Claimed-value order gives the biggest claims the best retention, so it
    is the minimum-penalty queue; any other order can only charge more."""
    catalog, qalys, _ = _unpack(members)
    ids = list(members)
    new, _ = _penalty(ids, catalog, qalys, None, "evidence_tier")
    old, _ = _penalty(ids, catalog, qalys, None, "claimed_value")
    assert new <= old + 1e-15


# --- full-state evaluation ------------------------------------------------

CARDIO_IDS = (
    "statin_5mg",
    "metformin_500mg",
    "garlic_1200",
    "cocoa_flavanols_500",
    "omega3_clo",
    "omega3_epa_2g",
    "magnesium_200",
)


def _fake_estimate(item_id: str, qaly: float, index: int) -> dict:
    rng = np.random.default_rng(500 + index)
    draws = rng.normal(loc=qaly, scale=0.003, size=pgu.N_SIMULATIONS)
    return {
        "id": item_id,
        "name": CATALOG[item_id].name,
        "total_qaly": round(float(np.mean(draws)), 4),
        "modeled_total_cost": 100.0 * (index + 1),
        "cost_per_qaly": round(100.0 * (index + 1) / qaly),
        "reference_case_status": "reference_case",
        "qaly_lineage": {"issues": []},
        "_latent_total_draws": draws,
        "_benefit_overlap_qaly": max(qaly, 0.0),
        "_non_sleep_benefit_overlap_qaly": max(qaly, 0.0),
    }


def _cardio_inputs(qalys, order):
    estimates = {
        item_id: _fake_estimate(item_id, q, i)
        for i, (item_id, q) in enumerate(zip(CARDIO_IDS, qalys))
    }
    specs = {
        item_id: make_spec(item_id, low_qaly=-1.0, high_qaly=1.0)
        for item_id in CARDIO_IDS
    }
    context = replace(resolve_protocol_context(None), overlap_order=order)
    return estimates, specs, context


qalys_strategy = st.lists(
    st.floats(min_value=0.0005, max_value=0.01),
    min_size=len(CARDIO_IDS),
    max_size=len(CARDIO_IDS),
)


@settings(max_examples=25, deadline=None)
@given(
    qalys=qalys_strategy,
    current=st.sets(st.sampled_from(CARDIO_IDS), min_size=2),
    order=st.sampled_from(["evidence_tier", "claimed_value"]),
)
def test_drop_equals_minus_add_in_full_state(qalys, current, order):
    estimates, specs, context = _cardio_inputs(qalys, order)
    with_x = [
        {"id": item_id, "status": "taking" if item_id in current else "considering"}
        for item_id in CARDIO_IDS
    ]
    target = sorted(current)[0]
    without_x = [
        {
            "id": row["id"],
            "status": "considering" if row["id"] == target else row["status"],
        }
        for row in with_x
    ]
    drop = next(
        row
        for row in build_state_marginal_decision_table(
            with_x, estimates, specs, context
        )
        if row["id"] == target
    )
    add = next(
        row
        for row in build_state_marginal_decision_table(
            without_x, estimates, specs, context
        )
        if row["id"] == target
    )
    assert drop["action"] == "drop" and add["action"] == "add"
    assert drop["delta_qaly"] == pytest.approx(-add["delta_qaly"], abs=1.0001e-4)
    assert drop["delta_cost"] == pytest.approx(-add["delta_cost"], abs=1e-9)

    rest = [
        item_id for item_id in CARDIO_IDS if item_id in current and item_id != target
    ]
    full = evaluate_protocol_state(sorted(current), estimates, specs, context)
    added = evaluate_protocol_state(rest + [target], estimates, specs, context)
    without = evaluate_protocol_state(rest, estimates, specs, context)
    drop_raw = float(np.mean(without["_draws"] - full["_draws"]))
    add_raw = float(np.mean(added["_draws"] - without["_draws"]))
    assert drop_raw == pytest.approx(-add_raw, abs=1e-12)
    assert full["overlap_order"] == order
    assert full["stack_interaction_qaly"] == added["stack_interaction_qaly"]


@settings(max_examples=25, deadline=None)
@given(qalys=qalys_strategy, order=st.sampled_from(["evidence_tier", "claimed_value"]))
def test_drop_table_in_stack_cost_per_qaly_identity(qalys, order):
    """In-stack $/QALY = cost dropping saves / QALY the stack loses."""
    estimates, specs, context = _cardio_inputs(qalys, order)
    protocol_items = [{"id": item_id, "status": "taking"} for item_id in CARDIO_IDS]
    full = evaluate_protocol_state(list(CARDIO_IDS), estimates, specs, context)
    for row in build_state_marginal_decision_table(
        protocol_items, estimates, specs, context
    ):
        without = evaluate_protocol_state(
            [item_id for item_id in CARDIO_IDS if item_id != row["id"]],
            estimates,
            specs,
            context,
        )
        lost_qaly = float(np.mean(full["_draws"] - without["_draws"]))
        saved_cost = float(full["modeled_total_cost"]) - float(
            without["modeled_total_cost"]
        )
        assert row["in_stack_cost_per_qaly"] == pgu.marginal_cost_per_qaly(
            saved_cost, lost_qaly
        )
        assert row["action"] == "drop"
        assert row["continue_in_stack_qaly"] == -row["drop_qaly"]
        assert row["continue_in_stack_cost"] == pytest.approx(
            estimates[row["id"]]["modeled_total_cost"], abs=0.01
        )
        alone = evaluate_protocol_state([row["id"]], estimates, specs, context)
        assert row["standalone_cost_per_qaly"] == pgu.marginal_cost_per_qaly(
            float(alone["modeled_total_cost"]), float(np.mean(alone["_draws"]))
        )
        assert row["continue_cost_per_qaly"] == row["in_stack_cost_per_qaly"]
        if lost_qaly <= 0:
            assert row["in_stack_cost_per_qaly"] is None
        else:
            assert row["in_stack_cost_per_qaly"] == round(saved_cost / lost_qaly)
        assert row["continue_in_stack_qaly"] == round(lost_qaly, 4)


def test_drop_table_labels_in_stack_and_standalone_columns():
    rows = [
        {
            "name": "Kept",
            "status": "taking",
            "drop_qaly": -0.002,
            "drop_days": -0.7,
            "p_drop_benefit": 0.2,
            "continue_total_qaly": 0.006,
            "continue_in_stack_qaly": 0.002,
            "continue_in_stack_cost": 1000.0,
            "in_stack_cost_per_qaly": 500_000,
            "in_stack_cost_label": "priced",
            "standalone_cost_per_qaly": 166_667,
            "standalone_cost_label": "priced",
            "continue_cost_per_qaly": 500_000,
            "modeled_total_cost": 1000.0,
            "reference_case_status": "reference_case",
        },
        {
            "name": "Hurts",
            "status": "taking",
            "drop_qaly": 0.001,
            "drop_days": 0.4,
            "p_drop_benefit": 0.7,
            "continue_total_qaly": 0.003,
            "continue_in_stack_qaly": -0.001,
            "continue_in_stack_cost": 400.0,
            "in_stack_cost_per_qaly": None,
            "in_stack_cost_label": "net negative",
            "standalone_cost_per_qaly": 133_333,
            "standalone_cost_label": "priced",
            "continue_cost_per_qaly": None,
            "modeled_total_cost": 400.0,
            "reference_case_status": "reference_case",
        },
    ]
    lines = pgu.render_current_stack_drop_table(rows)
    assert "In-stack $/QALY" in lines[0] and "Standalone $/QALY" in lines[0]
    assert "| $500,000 | $166,667 |" in lines[2]
    assert "| net negative | $133,333 |" in lines[3]


def test_every_path_defaults_to_the_claimed_value_queue():
    assert DEFAULT_OVERLAP_ORDER == "claimed_value"
    assert pgu.DEFAULT_PROTOCOL_CONTEXT.overlap_order == "claimed_value"
    assert AnalysisConfig(profile=_web_profile()).overlap_order == "claimed_value"


def test_analysis_config_rejects_an_unknown_order():
    with pytest.raises(ValueError):
        AnalysisConfig(profile=_web_profile(), overlap_order="by_name")


def _web_profile() -> Profile:
    return Profile(
        age=75,
        sex="male",
        bmi_category="obese",
        smoking_status="current",
        has_diabetes=True,
        has_hypertension=True,
        activity_level="sedentary",
    )


# Synthetic request, the shape of the web contract fixture's current-stack case.
WEB_REQUEST = {
    "n_simulations": 32,
    "profile": {
        "age": 75,
        "sex": "male",
        "weight_kg": 130,
        "height_cm": 175,
        "smoker": True,
        "has_diabetes": True,
        "has_hypertension": True,
        "activity_level": "sedentary",
        "sleep_hours_per_night": 4,
    },
    "sleep_metrics": {
        "duration_hours": 4,
        "spo2": 85,
        "snore_pct": 70,
        "breathing_score": 0.2,
    },
    "current_stack_ids": ["statin_5mg", "hiit_2x_week"],
}


def test_public_frontier_reaches_both_orders():
    """The web path takes the switch; the default is the claimed-value queue."""
    default = build_frontier_response(WEB_REQUEST)
    claimed = build_frontier_response_with_policy(
        WEB_REQUEST, overlap_order="claimed_value"
    )
    tiered = build_frontier_response_with_policy(
        WEB_REQUEST, overlap_order="evidence_tier"
    )
    assert default == claimed
    assert tiered != claimed
