"""Tests for personalized ground-up protocol assumptions."""

import json
import math
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

import optiqal.protocol_ground_up as protocol_ground_up
from optiqal.catalog import CATALOG
from optiqal.genetics import GeneticProfile
from optiqal.profile import Profile
from optiqal.protocol_ground_up import (
    BIRTH_DATE_ENV,
    PROFILE,
    PROFILE_AGE_FALLBACK,
    StackSpec,
    apply_joint_fall_pathway,
    build_additional_specs,
    build_current_stack_drop_table,
    build_decision_rankings,
    build_glp1_phenotype_model,
    build_protocol_optimizers,
    build_specs,
    build_state_marginal_decision_table,
    co_packaged_item_ids,
    cost_per_qaly,
    current_stack_interaction_tags,
    discount_factor,
    estimate_item,
    evaluate_protocol_state,
    format_drop_granularity,
    format_marginal_cost_per_qaly,
    latent_protocol_item_draws,
    latent_protocol_item_score,
    load_baseline,
    load_protocol_items,
    matching_genetic_rule_rationales,
    modeled_total_cost,
    optimize_protocol_state,
    profile_adjusted_observed_hr,
    profile_payload,
    qaly_lineage_payload,
    reference_case_payload,
    resolve_profile_age,
    resolve_stack_spec,
    resolve_supplying_products,
    simulate_structured_qaly,
)
from optiqal.protocol_personalization import (
    apply_protocol_spec,
    build_protocol_specs,
    load_protocol_context,
    load_protocol_profile,
)


def test_protocol_profile_has_single_active_source_of_truth():
    assert PROFILE.activity_level == "active"
    assert load_protocol_profile() == PROFILE


def test_profile_age_falls_back_without_a_birth_date(monkeypatch):
    monkeypatch.delenv(BIRTH_DATE_ENV, raising=False)
    assert resolve_profile_age() == PROFILE_AGE_FALLBACK


def test_profile_age_tracks_the_calendar_when_a_birth_date_is_set(monkeypatch):
    monkeypatch.setenv(BIRTH_DATE_ENV, "1990-03-15")  # synthetic

    assert resolve_profile_age(today=date(2026, 3, 14)) == 35
    assert resolve_profile_age(today=date(2026, 3, 15)) == 36
    assert resolve_profile_age(today=date(2027, 1, 1)) == 36


@pytest.mark.parametrize("raw", ["", "   ", "not-a-date", "1986-13-45", "2999-01-01"])
def test_profile_age_ignores_unusable_birth_dates(monkeypatch, raw):
    monkeypatch.setenv(BIRTH_DATE_ENV, raw)
    assert resolve_profile_age(today=date(2026, 7, 25)) == PROFILE_AGE_FALLBACK


def test_co_packaged_items_are_not_reported_as_separably_droppable():
    """Ingredients sharing one capsule cannot be stopped one at a time."""
    baseline = load_baseline()
    state_ids = ["vitamin_d_2000", "nr_300", "trazodone_50mg"]

    co_packaged = co_packaged_item_ids(baseline, state_ids)

    assert set(co_packaged["vitamin_d_2000"]) == {"nr_300"}
    assert set(co_packaged["nr_300"]) == {"vitamin_d_2000"}
    # Trazodone is its own product, so it is droppable on its own.
    assert co_packaged["trazodone_50mg"] == []

    assert format_drop_granularity({"separably_droppable": True}) == "on its own"
    assert "Blueprint Essential Capsules" in format_drop_granularity(
        {
            "separably_droppable": False,
            "supplying_product": "Blueprint Essential Capsules",
            "co_packaged_with": ["nr_300"],
        }
    )


def test_co_packaging_falls_back_to_catalog_bundle_ids():
    """Longevity Mix actives are bundle-only in the catalog, not in health.db."""
    baseline = load_baseline()
    state_ids = ["caakg_2000", "l_lysine_1000", "hyaluronic_acid_120"]

    supplying = resolve_supplying_products(baseline, state_ids)
    co_packaged = co_packaged_item_ids(baseline, state_ids)

    # hyaluronic_acid_120 is mapped by name in the DB; the other two resolve
    # through their shared catalog bundle id to the same product name.
    assert supplying["caakg_2000"] == "Blueprint Longevity Mix"
    assert supplying["l_lysine_1000"] == "Blueprint Longevity Mix"
    assert set(co_packaged["caakg_2000"]) == {
        "l_lysine_1000",
        "hyaluronic_acid_120",
    }


def test_marginal_cost_label_separates_zero_qaly_cases():
    """A zero-QALY drop that saves money dominates; it is not "net negative"."""
    assert (
        format_marginal_cost_per_qaly({"delta_qaly": -0.01, "delta_cost": -100})
        == "net negative"
    )
    assert (
        format_marginal_cost_per_qaly({"delta_qaly": 0.0, "delta_cost": -383})
        == "dominant"
    )
    assert (
        format_marginal_cost_per_qaly({"delta_qaly": 0.0, "delta_cost": 0.0}) == "flat"
    )
    assert (
        format_marginal_cost_per_qaly({"delta_qaly": 0.0, "delta_cost": 500})
        == "cost, no gain"
    )


def test_bundle_supplied_items_carry_no_standalone_cost():
    """Dropping a bundled ingredient cannot save its standalone bottle price.

    Vitamin D and K2 come inside Blueprint Essential Capsules and Advanced
    Antioxidants respectively, so a standalone annual_cost made "drop it" look
    cost-saving while the bundle stayed in the stack.
    """
    from optiqal.catalog import BUNDLE_ALLOCATIONS

    for item_id, (_bundle_id, share) in BUNDLE_ALLOCATIONS.items():
        entry = CATALOG[item_id]
        assert entry.bundle_cost_share == pytest.approx(share)

    for item_id in ("vitamin_d_2000", "vitamin_k2", "nac_1200", "curcumin_250"):
        entry = CATALOG[item_id]
        assert item_id in BUNDLE_ALLOCATIONS
        assert entry.annual_cost == 0
        assert entry.effective_annual_cost() > 0


def test_hiit_three_times_weekly_does_not_exceed_two_for_current_baseline():
    baseline = load_baseline()
    specs = build_additional_specs(baseline)

    hiit_2 = specs["hiit_2x_week"]
    hiit_3 = specs["hiit_3x_week"]

    assert hiit_3.qol_annual <= hiit_2.qol_annual
    assert hiit_3.high_qaly <= hiit_2.high_qaly


def test_hiit_three_times_weekly_recovery_penalty_grows_with_sleep_need():
    """sleep_need is a burden, so worse sleep makes the third session cost more."""
    baseline = load_baseline()

    def hiit_3_qol(sleep_need: float) -> float:
        derived = {**baseline["derived"], "sleep_need": sleep_need}
        specs = build_additional_specs({**baseline, "derived": derived})
        spec = specs["hiit_3x_week"]
        return spec.qol_annual - spec.qol_penalty_annual

    assert hiit_3_qol(0.0) > hiit_3_qol(0.5) > hiit_3_qol(1.0)
    assert hiit_3_qol(0.0) - hiit_3_qol(1.0) == pytest.approx(0.0008)


def test_joint_fall_pathway_is_age_gated():
    spec = StackSpec(
        item_id="joint_test",
        observed_hr=1.0,
        log_sd=0.05,
        conf_alpha=1.0,
        conf_beta=5.0,
        qol_annual=0.0008,
        qol_years=10,
        low_qaly=0.0,
        high_qaly=0.01,
        personalization="Joint test",
        rationale="Joint test",
        sources=(),
    )

    younger = apply_joint_fall_pathway(
        spec,
        age=30,
        activity_level="active",
        joint_multiplier=0.5,
    )
    older = apply_joint_fall_pathway(
        spec,
        age=70,
        activity_level="light",
        joint_multiplier=0.5,
    )

    assert younger == spec
    assert older.qol_annual > spec.qol_annual
    assert older.observed_hr < spec.observed_hr


def test_fractional_discount_factor_and_cost_per_qaly():
    expected = 1 + 1 / 1.03 + 0.5 / 1.03**2
    assert discount_factor(2.5) == pytest.approx(expected)
    assert modeled_total_cost(100.0, 2.5) == pytest.approx(100 * expected)
    assert cost_per_qaly(250.0, 0.05) == 5000.0
    assert cost_per_qaly(250.0, -0.01) is None


def test_reference_case_payload_uses_current_reference_discounting():
    payload = reference_case_payload()

    assert payload["base"]["health_discount_rate"] == pytest.approx(0.03)
    assert payload["base"]["reporting_standard"] == "CHEERS 2022"
    assert payload["current_protocol_model"]["health_discount_rate"] == pytest.approx(
        0.03
    )
    assert payload["current_protocol_model"]["cost_discount_rate"] == pytest.approx(
        0.03
    )
    assert (
        payload["current_protocol_model"]["discounting_matches_reference_case"] is True
    )
    assert payload["current_protocol_model"]["is_formal_reference_case"] is False
    assert (
        payload["current_protocol_model"]["reference_case_alignment"]
        == "reference_case_discounting_with_fallback_utility_lineage"
    )
    assert 0.03 in payload["discount_sensitivity_rates"]


def test_qaly_lineage_flags_hand_estimated_qol_overlay():
    resolved = resolve_stack_spec(
        StackSpec(
            item_id="test",
            observed_hr=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=5.0,
            qol_annual=0.001,
            qol_years=10,
            low_qaly=0.0,
            high_qaly=0.02,
            personalization="test",
            rationale="test",
            sources=(),
        ),
    )

    lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=0.0,
        direct_harm_qaly=0.0,
        general_qol_qaly=0.01,
        sleep_qol_qaly=0.0,
    )

    assert lineage["overall_reference_case_status"] == "needs_utility_lineage"
    assert "general_qol_needs_preference_based_utility_source" in lineage["issues"]


def test_qaly_lineage_accepts_general_qol_reference_case_source():
    resolved = resolve_stack_spec(
        StackSpec(
            item_id="test",
            observed_hr=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=5.0,
            qol_annual=0.001,
            qol_years=10,
            low_qaly=0.0,
            high_qaly=0.02,
            personalization="test",
            rationale="test",
            sources=(),
            general_qol_utility_weight_ids=(
                "erectile_dysfunction_tto_utility_gain_stolk_2000",
            ),
            general_qol_lineage_note="small modeled fraction of a TTO utility gain",
        ),
    )

    lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=0.0,
        direct_harm_qaly=0.0,
        general_qol_qaly=0.01,
        sleep_qol_qaly=0.0,
    )

    general = lineage["components"]["general_qol"]
    utility_lineage = general["utility_lineage"][
        "erectile_dysfunction_tto_utility_gain_stolk_2000"
    ]

    assert lineage["overall_reference_case_status"] == "reference_case_ready"
    assert lineage["issues"] == []
    assert general["reference_case_status"] == "reference_case"
    assert utility_lineage["overlay_fraction_of_utility_decrement"] == pytest.approx(
        0.001 / 0.11,
        abs=1e-6,
    )
    assert "TTO utility gain" in utility_lineage["lineage_note"]


def test_qaly_lineage_marks_general_qol_disability_weight_as_fallback():
    resolved = resolve_stack_spec(
        StackSpec(
            item_id="test",
            observed_hr=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=5.0,
            qol_annual=0.001,
            qol_years=10,
            low_qaly=0.0,
            high_qaly=0.02,
            personalization="test",
            rationale="test",
            sources=(),
            general_qol_utility_weight_ids=(
                "anxiety_disorders_mild_disability_weight_europe_2015",
            ),
        ),
    )

    lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=0.0,
        direct_harm_qaly=0.0,
        general_qol_qaly=0.01,
        sleep_qol_qaly=0.0,
    )

    assert lineage["overall_reference_case_status"] == "fallback_utility_lineage"
    assert "general_qol_uses_fallback_disability_weights" in lineage["issues"]
    assert lineage["components"]["general_qol"]["reference_case_status"] == "fallback"


def test_qaly_lineage_marks_direct_harm_disability_weight_as_fallback():
    resolved = resolve_stack_spec(
        StackSpec(
            item_id="test",
            observed_hr=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=5.0,
            qol_annual=0.0,
            qol_years=10,
            low_qaly=0.0,
            high_qaly=0.02,
            personalization="test",
            rationale="test",
            sources=(),
        ),
    )

    lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=0.0,
        direct_harm_qaly=-0.002,
        general_qol_qaly=0.0,
        sleep_qol_qaly=0.0,
        direct_harm_lineage={
            "daytime_sedation": {
                "id": "daytime_sedation",
                "annual_qaly_loss": {
                    "type": "normal",
                    "params": {"mean": 0.0012, "sd": 0.0005},
                },
                "utility_lineage": {
                    "motor_impairment_mild_disability_weight_europe_2015": {
                        "reference_case_status": "fallback",
                    },
                },
            },
        },
    )

    assert lineage["overall_reference_case_status"] == "fallback_utility_lineage"
    assert "direct_harm_uses_fallback_disability_weights" in lineage["issues"]
    assert lineage["components"]["direct_harm"]["reference_case_status"] == "fallback"


def test_qaly_lineage_accepts_sleep_disability_weight_fallback():
    resolved = resolve_stack_spec(
        StackSpec(
            item_id="test",
            observed_hr=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=5.0,
            qol_annual=0.0,
            qol_years=10,
            low_qaly=0.0,
            high_qaly=0.02,
            personalization="test",
            rationale="test",
            sources=(),
        ),
    )

    lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=0.0,
        direct_harm_qaly=0.0,
        general_qol_qaly=0.0,
        sleep_qol_qaly=0.01,
        sleep_lineage={
            "breathing": {
                "utility_weight_id": "sleep_apnoea_disability_weight_europe_2015",
                "reference_case_status": "fallback",
            },
        },
    )

    assert lineage["overall_reference_case_status"] == "fallback_utility_lineage"
    assert "sleep_qol_uses_fallback_disability_weights" in lineage["issues"]
    assert lineage["components"]["sleep_qol"]["reference_case_status"] == "fallback"


def test_profile_adjusted_observed_hr_applies_log_multiplier():
    assert profile_adjusted_observed_hr(0.8, 0.5) == pytest.approx(
        math.exp(math.log(0.8) * 0.5),
    )
    assert profile_adjusted_observed_hr(0.8, 1.0) == 0.8
    with pytest.raises(ValueError):
        profile_adjusted_observed_hr(0.0, 1.0)


def test_structured_simulation_uses_mean_centered_hr_lognormal(monkeypatch):
    captured = {}

    def fake_simulate(intervention, *args, **kwargs):
        captured["hazard_ratio"] = intervention.mortality.hazard_ratio
        return SimpleNamespace(
            mean=0.0,
            expected_harm_qalys=0.0,
            expected_interaction_harm_qalys=0.0,
            prob_positive=0.5,
            prob_negative=0.5,
        ), [0.0]

    monkeypatch.setattr(
        protocol_ground_up,
        "simulate_qaly_profile_vectorized",
        fake_simulate,
    )

    simulate_structured_qaly(
        StackSpec(
            item_id="omega3_epa_2g",
            observed_hr=0.98,
            log_sd=0.09,
            conf_alpha=2.5,
            conf_beta=4.5,
            qol_annual=0.0,
            qol_years=15,
            low_qaly=-0.002,
            high_qaly=0.02,
            personalization="test",
            rationale="test",
            sources=(),
        ),
        "omega3_epa_2g",
    )

    assert captured["hazard_ratio"].params == {"hr": 0.98, "log_sd": 0.09}


def test_profile_payload_redacts_genetic_profile_details():
    profile = replace(
        PROFILE,
        genetic_profile=GeneticProfile(
            phenotypes={"CYP2D6": "ultrarapid_metabolizer"},
            chip_version="23andMe v3",
        ),
    )

    payload = profile_payload(profile)

    assert payload["genetic_profile"] == {
        "available": True,
        "phenotype_count": 1,
        "actionable_finding_count": 0,
        "chip_version": "23andMe v3",
    }
    assert "phenotypes" not in payload["genetic_profile"]


def test_matching_genetic_rule_rationales_reports_fired_rules():
    profile = replace(
        PROFILE,
        genetic_profile=GeneticProfile(
            phenotypes={"CYP2D6": "ultrarapid_metabolizer"},
        ),
    )

    rationales = matching_genetic_rule_rationales(
        CATALOG["trazodone_50mg"],
        profile,
    )

    assert rationales == [
        "CYP2D6 UM clears trazodone too quickly; reduced benefit at standard dose.",
    ]


def test_estimate_item_applies_catalog_profile_effect_rules_to_hr():
    baseline = load_baseline()
    spec = StackSpec(
        item_id="statin_5mg",
        observed_hr=0.8,
        log_sd=0.05,
        conf_alpha=2.0,
        conf_beta=5.0,
        qol_annual=0.0,
        qol_years=1,
        low_qaly=-0.01,
        high_qaly=0.03,
        personalization="Profile-rule test",
        rationale="Profile-rule test",
        sources=(),
    )
    item = {
        "id": "statin_5mg",
        "name": "Statin test",
        "status": "considering",
        "category": "rx_candidate",
        "display_category": "rx",
        "annual_cost": 120,
    }

    estimate = estimate_item(item, spec, baseline)
    multiplier = CATALOG["statin_5mg"].profile_effect_multiplier(PROFILE)

    assert multiplier < 1.0
    assert estimate["assumptions"]["profile_effect_multiplier"] == pytest.approx(
        multiplier,
    )
    assert estimate["assumptions"]["effective_observed_hr"] == pytest.approx(
        profile_adjusted_observed_hr(0.8, multiplier),
    )


def test_glp1_model_keeps_lean_low_risk_profile_harm_dominated():
    baseline = load_baseline()
    model = build_glp1_phenotype_model(baseline, PROFILE)
    specs = build_additional_specs(baseline)
    item = {
        "id": "semaglutide",
        "name": "Semaglutide test",
        "status": "considering",
        "category": "rx_candidate",
        "display_category": "rx",
        "annual_cost": CATALOG["semaglutide"].annual_cost,
    }

    estimate = estimate_item(item, specs["semaglutide"], baseline)

    assert model["bmi_category"] == "normal"
    assert model["durable_weight_loss_fraction"] == 0.0
    assert model["observed_hr"] == pytest.approx(1.0)
    assert model["net_qol_annual"] < 0.0
    assert specs["semaglutide"].apply_profile_effect_rules is False
    assert estimate["mortality_qaly"] == pytest.approx(0.0, abs=1e-4)
    assert estimate["total_qaly"] < estimate["direct_harm_qaly"]
    assert estimate["assumptions"]["model_details"]["annual_off_label_penalty"] > 0.0


def test_glp1_model_upweights_obesity_metabolic_profile():
    baseline = load_baseline()
    baseline = {
        **baseline,
        "labs": {
            **baseline["labs"],
            "HbA1c": 5.8,
            "Glucose": 104,
        },
        "derived": {
            **baseline["derived"],
            "cardio_need": 0.6,
        },
    }
    context = replace(
        load_protocol_context(),
        profile=Profile(
            age=58,
            sex="male",
            bmi_category="obese",
            smoking_status="never",
            has_diabetes=False,
            has_hypertension=True,
            activity_level="light",
        ),
    )

    spec = build_additional_specs(baseline, context)["semaglutide"]
    model = spec.model_details

    assert model is not None
    assert model["durable_weight_loss_fraction"] > 0.07
    assert model["excess_bmi_reversal_fraction"] > 0.3
    assert spec.observed_hr < 1.0
    assert spec.qol_annual > 0.0
    assert spec.sleep_component_relief["breathing"] > 0.0


def test_glp1_model_can_be_positive_in_severe_obesity_diabetes_profile():
    baseline = load_baseline()
    baseline = {
        **baseline,
        "labs": {
            **baseline["labs"],
            "HbA1c": 7.1,
            "Glucose": 132,
        },
        "derived": {
            **baseline["derived"],
            "cardio_need": 0.7,
        },
    }
    context = replace(
        load_protocol_context(),
        profile=Profile(
            age=52,
            sex="female",
            bmi_category="severely_obese",
            smoking_status="never",
            has_diabetes=True,
            has_hypertension=True,
            activity_level="light",
        ),
    )
    item = {
        "id": "semaglutide",
        "name": "Semaglutide test",
        "status": "considering",
        "category": "rx_candidate",
        "display_category": "rx",
        "annual_cost": CATALOG["semaglutide"].annual_cost,
    }

    spec = build_additional_specs(baseline, context)["semaglutide"]
    estimate = estimate_item(item, spec, baseline, context)

    assert estimate["total_qaly"] > 0.0
    assert estimate["assumptions"]["effective_observed_hr"] < 1.0
    assert estimate["assumptions"]["model_details"]["diabetes_signal"] == 1.0


def test_protocol_items_include_decision_display_category():
    items = {item["id"]: item for item in load_protocol_items()}

    assert items["hiit_2x_week"]["display_category"] == "exercise"
    assert items["traditional_sauna_4x_week"]["display_category"] == "service"
    assert items["glycine_2g"]["display_category"] == "supplement"


def test_current_stack_interaction_tags_excludes_target_item():
    protocol_items = [
        {"id": "glycine_2g", "status": "testing"},
        {"id": "melatonin_300mcg", "status": "taking"},
        {"id": "trazodone_50mg", "status": "taking"},
        {"id": "doxepin_3mg", "status": "testing"},
        {"id": "daridorexant_25mg", "status": "considering"},
    ]

    assert current_stack_interaction_tags(protocol_items) == ("sedating", "sedating")
    assert current_stack_interaction_tags(
        protocol_items,
        exclude_item_id="trazodone_50mg",
    ) == ("sedating",)


def test_estimate_item_applies_active_stack_interaction_harms():
    baseline = load_baseline()
    spec = build_additional_specs(baseline)["doxepin_3mg"]
    item = {
        "id": "doxepin_3mg",
        "name": "Doxepin test",
        "status": "testing",
        "category": "rx_candidate",
        "display_category": "rx",
        "annual_cost": CATALOG["doxepin_3mg"].annual_cost,
    }

    alone = estimate_item(item, spec, baseline)
    stacked = estimate_item(
        item,
        spec,
        baseline,
        active_interaction_tags=("sedating",),
    )

    assert stacked["direct_harm_qaly"] < alone["direct_harm_qaly"]
    assert (
        "sedation_stack"
        in stacked["qaly_lineage"]["components"]["direct_harm"]["utility_lineage"]
    )


def test_stack_interaction_harm_is_allocated_across_matching_tags():
    baseline = load_baseline()
    spec = build_additional_specs(baseline)["doxepin_3mg"]
    item = {
        "id": "doxepin_3mg",
        "name": "Doxepin test",
        "status": "testing",
        "category": "rx_candidate",
        "display_category": "rx",
        "annual_cost": CATALOG["doxepin_3mg"].annual_cost,
    }

    one_other_sedative = estimate_item(
        item,
        spec,
        baseline,
        active_interaction_tags=("sedating",),
    )
    several_other_sedatives = estimate_item(
        item,
        spec,
        baseline,
        active_interaction_tags=("sedating", "sedating", "sedating", "sedating"),
    )

    assert one_other_sedative["direct_harm_qaly"] < 0
    assert several_other_sedatives["direct_harm_qaly"] < 0
    assert (
        several_other_sedatives["direct_harm_qaly"]
        > one_other_sedative["direct_harm_qaly"]
    )


def test_protocol_state_counts_shared_stack_effects_once():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    protocol_items = {
        item["id"]: item
        for item in load_protocol_items()
        if item["id"] in {"glycine_2g", "apigenin_50"}
    }
    estimates_by_id = {
        item_id: estimate_item(
            protocol_items[item_id],
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in protocol_items
    }

    state = evaluate_protocol_state(
        ["glycine_2g", "apigenin_50"],
        estimates_by_id,
        specs,
        context,
    )
    additive = (
        estimates_by_id["glycine_2g"]["total_qaly"]
        + estimates_by_id["apigenin_50"]["total_qaly"]
    )
    first = estimates_by_id["glycine_2g"]["sleep_overlap"]
    second = estimates_by_id["apigenin_50"]["sleep_overlap"]
    overlap_years = min(first["qol_years"], second["qol_years"])
    expected_overlap = -discount_factor(overlap_years) * sum(
        loss
        * first["relief"].get(component, 0.0)
        * second["relief"].get(component, 0.0)
        for component, loss in first["annual_losses"].items()
    )
    additive_draws = sum(
        latent_protocol_item_draws(item_id, estimate)
        for item_id, estimate in estimates_by_id.items()
    )

    assert state["additive_qaly"] == pytest.approx(additive, abs=0.0001)
    # The overlap is smaller than the display precision in this neutral
    # baseline. Check the actual component effect and paired state draws.
    assert expected_overlap < 0
    np.testing.assert_allclose(
        state["_draws"] - additive_draws, expected_overlap, atol=1e-12, rtol=0
    )
    assert state["_total_qaly_raw"] < float(np.mean(additive_draws))


def test_protocol_state_value_is_order_and_duplicate_invariant():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    item_ids = ["glycine_2g", "apigenin_50", "ashwagandha_600"]
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        item_id: estimate_item(
            loaded_items[item_id],
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in item_ids
    }

    state_a = evaluate_protocol_state(
        ["glycine_2g", "apigenin_50", "glycine_2g", "ashwagandha_600"],
        estimates_by_id,
        specs,
        context,
    )
    state_b = evaluate_protocol_state(
        ["ashwagandha_600", "apigenin_50", "glycine_2g"],
        estimates_by_id,
        specs,
        context,
    )

    assert state_a["n_items"] == 3
    assert set(state_a["item_ids"]) == set(item_ids)
    assert state_a["total_qaly"] == pytest.approx(state_b["total_qaly"], abs=0.0001)
    assert state_a["stack_interaction_qaly"] == pytest.approx(
        state_b["stack_interaction_qaly"],
        abs=0.0001,
    )
    assert state_a["modeled_total_cost"] == state_b["modeled_total_cost"]


def test_state_marginal_delta_matches_direct_value_difference():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    item_ids = ["glycine_2g", "apigenin_50"]
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        item_id: estimate_item(
            loaded_items[item_id],
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in item_ids
    }
    glycine_state = evaluate_protocol_state(
        ["glycine_2g"],
        estimates_by_id,
        specs,
        context,
    )
    pair_state = evaluate_protocol_state(
        item_ids,
        estimates_by_id,
        specs,
        context,
    )
    add_delta = float(np.mean(pair_state["_draws"] - glycine_state["_draws"]))
    drop_delta = float(np.mean(glycine_state["_draws"] - pair_state["_draws"]))

    assert add_delta == pytest.approx(-drop_delta)

    add_rows = build_state_marginal_decision_table(
        [
            {"id": "glycine_2g", "status": "testing"},
            {"id": "apigenin_50", "status": "considering"},
        ],
        estimates_by_id,
        specs,
        context,
    )
    drop_rows = build_state_marginal_decision_table(
        [
            {"id": "glycine_2g", "status": "testing"},
            {"id": "apigenin_50", "status": "testing"},
        ],
        estimates_by_id,
        specs,
        context,
    )

    add_row = next(row for row in add_rows if row["id"] == "apigenin_50")
    drop_row = next(row for row in drop_rows if row["id"] == "apigenin_50")
    assert add_row["delta_qaly"] == round(add_delta, 4)
    assert drop_row["delta_qaly"] == round(drop_delta, 4)
    assert add_row["paired_state_correlation"] > 0
    assert add_row["delta_sd"] < add_row["independent_delta_sd"]


def test_latent_protocol_draws_preserve_item_marginal_distribution():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    item = next(item for item in load_protocol_items() if item["id"] == "glycine_2g")
    estimate = estimate_item(
        item,
        specs["glycine_2g"],
        baseline,
        context,
        include_draws=True,
    )

    latent_draws = latent_protocol_item_draws("glycine_2g", estimate)

    assert np.mean(latent_draws) == pytest.approx(np.mean(estimate["_total_draws"]))
    assert np.std(latent_draws) == pytest.approx(np.std(estimate["_total_draws"]))
    assert np.sort(latent_draws) == pytest.approx(np.sort(estimate["_total_draws"]))


def test_latent_protocol_scores_correlate_related_items_more_than_unrelated():
    glycine_score = latent_protocol_item_score("glycine_2g")
    apigenin_score = latent_protocol_item_score("apigenin_50")
    vitamin_d_score = latent_protocol_item_score("vitamin_d_2000")

    related_corr = float(np.corrcoef(glycine_score, apigenin_score)[0, 1])
    unrelated_corr = float(np.corrcoef(glycine_score, vitamin_d_score)[0, 1])

    assert related_corr > 0.10
    assert related_corr > unrelated_corr + 0.06


def test_state_marginal_decisions_use_full_state_delta():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    protocol_items = [
        {"id": "glycine_2g", "status": "testing"},
        {"id": "apigenin_50", "status": "testing"},
    ]
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        item["id"]: estimate_item(
            loaded_items[item["id"]],
            specs[item["id"]],
            baseline,
            context,
            include_draws=True,
        )
        for item in protocol_items
    }

    rows = build_state_marginal_decision_table(
        protocol_items,
        estimates_by_id,
        specs,
        context,
    )
    glycine_drop = next(row for row in rows if row["id"] == "glycine_2g")
    current_state = evaluate_protocol_state(
        ["glycine_2g", "apigenin_50"], estimates_by_id, specs, context
    )
    dropped_state = evaluate_protocol_state(
        ["apigenin_50"], estimates_by_id, specs, context
    )
    delta_draws = dropped_state["_draws"] - current_state["_draws"]
    standalone_draws = latent_protocol_item_draws(
        "glycine_2g", estimates_by_id["glycine_2g"]
    )
    raw_interaction_delta = -sum(
        detail["penalty_qaly"] for detail in current_state["interaction_details"]
    )

    assert glycine_drop["action"] == "drop"
    # Removing glycine also releases its component overlap, even when this
    # small gain rounds to zero in the display-oriented marginal table.
    assert raw_interaction_delta > 0
    np.testing.assert_allclose(
        delta_draws + standalone_draws, raw_interaction_delta, atol=1e-12, rtol=0
    )
    assert glycine_drop["state_interaction_delta_qaly"] == round(
        raw_interaction_delta, 4
    )
    assert glycine_drop["delta_qaly"] == round(float(np.mean(delta_draws)), 4)
    assert glycine_drop["drop_qaly"] == glycine_drop["delta_qaly"]


def test_protocol_optimizer_enforces_exclusive_cardio_group():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    item_ids = ["hiit_1x_week", "hiit_2x_week", "tempo_run_1x_week"]
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        item_id: estimate_item(
            loaded_items[item_id],
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in item_ids
    }
    protocol_items = [{"id": item_id, "status": "watching"} for item_id in item_ids]

    result = optimize_protocol_state(
        protocol_items,
        estimates_by_id,
        specs,
        context,
        objective="qaly",
    )
    selected = set(result["recommended_state"]["item_ids"])

    assert "hiit_2x_week" in selected
    assert len(selected & set(item_ids)) == 1
    assert result["delta_qaly"] > 0


def test_protocol_optimizer_can_swap_exclusive_current_item():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    item_ids = ["hiit_1x_week", "hiit_2x_week"]
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        item_id: estimate_item(
            loaded_items[item_id],
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in item_ids
    }
    protocol_items = [
        {"id": "hiit_1x_week", "status": "testing"},
        {"id": "hiit_2x_week", "status": "watching"},
    ]

    result = optimize_protocol_state(
        protocol_items,
        estimates_by_id,
        specs,
        context,
        objective="qaly",
    )

    assert result["actions_from_current"]["add"] == ["hiit_2x_week"]
    assert result["actions_from_current"]["drop"] == ["hiit_1x_week"]
    assert result["actions_from_current"]["swap"] == ["hiit_1x_week->hiit_2x_week"]
    assert result["recommended_state"]["item_ids"] == ["hiit_2x_week"]


def test_protocol_optimizer_drops_negative_current_item():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        "aspirin_81mg": estimate_item(
            loaded_items["aspirin_81mg"],
            specs["aspirin_81mg"],
            baseline,
            context,
            include_draws=True,
        )
    }

    result = optimize_protocol_state(
        [{"id": "aspirin_81mg", "status": "testing"}],
        estimates_by_id,
        specs,
        context,
        objective="qaly",
    )

    assert result["recommended_state"]["item_ids"] == []
    assert result["actions_from_current"]["drop"] == ["aspirin_81mg"]
    assert result["delta_qaly"] > 0


def test_protocol_optimizer_keeps_positive_current_item():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        "vitamin_d_2000": estimate_item(
            loaded_items["vitamin_d_2000"],
            specs["vitamin_d_2000"],
            baseline,
            context,
            include_draws=True,
        )
    }

    result = optimize_protocol_state(
        [{"id": "vitamin_d_2000", "status": "testing"}],
        estimates_by_id,
        specs,
        context,
        objective="qaly",
    )

    assert estimates_by_id["vitamin_d_2000"]["total_qaly"] > 0
    assert result["recommended_state"]["item_ids"] == ["vitamin_d_2000"]
    assert result["actions_from_current"]["drop"] == []
    assert result["delta_qaly"] == 0


def test_protocol_optimizer_payload_has_net_and_qaly_views():
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    context = protocol_ground_up.resolve_protocol_context(None)
    item_ids = ["hiit_2x_week", "apap_nightly"]
    loaded_items = {item["id"]: item for item in load_protocol_items()}
    estimates_by_id = {
        item_id: estimate_item(
            loaded_items[item_id],
            specs[item_id],
            baseline,
            context,
            include_draws=True,
        )
        for item_id in item_ids
    }

    result = build_protocol_optimizers(
        [{"id": item_id, "status": "watching"} for item_id in item_ids],
        estimates_by_id,
        specs,
        context,
    )

    assert set(result) == {"net_benefit", "qaly"}
    assert (
        result["qaly"]["recommended_state"]["total_qaly"]
        >= result["net_benefit"]["recommended_state"]["total_qaly"]
    )


def test_estimate_item_samples_qol_overlay_uncertainty(monkeypatch):
    def fake_simulate(*args, **kwargs):
        return {
            "mortality_qaly": 0.0,
            "direct_harm_qaly": 0.0,
            "simulated_qaly": 0.0,
            "p_benefit": 0.5,
            "p_harm": 0.5,
            "qaly_draws": np.zeros(protocol_ground_up.N_SIMULATIONS),
            "profile_effect_multiplier": 1.0,
            "effective_observed_hr": 1.0,
        }

    monkeypatch.setattr(protocol_ground_up, "simulate_structured_qaly", fake_simulate)

    baseline = load_baseline()
    spec = StackSpec(
        item_id="vitamin_k2",
        observed_hr=1.0,
        log_sd=0.05,
        conf_alpha=1.0,
        conf_beta=5.0,
        qol_annual=0.001,
        qol_years=10,
        low_qaly=-0.01,
        high_qaly=0.02,
        personalization="test",
        rationale="test",
        sources=(),
    )
    item = {
        "id": "vitamin_k2",
        "name": "Vitamin K2 test",
        "status": "testing",
        "category": "supplement_bought",
        "display_category": "supplement",
        "annual_cost": 10,
    }

    estimate = estimate_item(item, spec, baseline)

    # Fixture-derived (synthetic health DB in conftest); value is deterministic
    # for random_state=123. Tolerance widened slightly for cross-platform floats.
    assert estimate["total_qaly"] == pytest.approx(0.0090, abs=0.0004)
    assert 0.0 < estimate["p_harm"] < 0.1
    assert 0.9 < estimate["p_benefit"] < 1.0
    assert estimate["assumptions"]["qol_uncertainty_relative_sd"] == pytest.approx(0.6)


def test_decision_rankings_split_actionable_items():
    estimates = [
        {
            "id": "free_exercise",
            "name": "Free exercise",
            "status": "watching",
            "category": "supplement_candidate",
            "display_category": "exercise",
            "annual_cost": 0,
            "modeled_total_cost": 0,
            "cost_per_qaly": None,
            "total_qaly": 0.02,
            "days": 7.3,
            "p_benefit": 0.9,
            "p_harm": 0.1,
        },
        {
            "id": "cheap_supplement",
            "name": "Cheap supplement",
            "status": "testing",
            "category": "supplement_bought",
            "display_category": "supplement",
            "annual_cost": 100,
            "modeled_total_cost": 100,
            "cost_per_qaly": 5000,
            "total_qaly": 0.02,
            "days": 7.3,
            "p_benefit": 0.9,
            "p_harm": 0.1,
        },
        {
            "id": "better_supplement",
            "name": "Better supplement",
            "status": "watching",
            "category": "supplement_candidate",
            "display_category": "supplement",
            "annual_cost": 120,
            "modeled_total_cost": 120,
            "cost_per_qaly": 3000,
            "total_qaly": 0.04,
            "days": 14.6,
            "p_benefit": 0.95,
            "p_harm": 0.05,
        },
        {
            "id": "current",
            "name": "Current",
            "status": "taking",
            "category": "supplement_current",
            "display_category": "supplement",
            "annual_cost": 50,
            "modeled_total_cost": 50,
            "cost_per_qaly": 1000,
            "total_qaly": 0.05,
            "days": 18.3,
            "p_benefit": 0.95,
            "p_harm": 0.05,
        },
        {
            "id": "bad_candidate",
            "name": "Bad candidate",
            "status": "considering",
            "category": "rx_candidate",
            "display_category": "rx",
            "annual_cost": 200,
            "modeled_total_cost": 200,
            "cost_per_qaly": None,
            "total_qaly": -0.01,
            "days": -3.7,
            "p_benefit": 0.2,
            "p_harm": 0.8,
        },
    ]

    rankings = build_decision_rankings(estimates)

    assert rankings["free_positive_actions"][0]["id"] == "free_exercise"
    assert rankings["actionable_by_cost_per_qaly"][0]["id"] == "better_supplement"
    assert (
        rankings["supplement_candidates_by_cost_per_qaly"][0]["id"]
        == "better_supplement"
    )
    assert rankings["negative_actionable"][0]["id"] == "bad_candidate"
    assert "current" not in {
        item["id"] for item in rankings["actionable_by_total_qaly"]
    }


def test_current_stack_drop_table_uses_drop_sign_convention():
    estimates = [
        {
            "id": "bad_current",
            "name": "Bad current",
            "status": "taking",
            "display_category": "supplement",
            "annual_cost": 10,
            "modeled_total_cost": 100,
            "total_qaly": -0.01,
            "p_harm": 0.8,
            "cost_per_qaly": None,
            "reference_case_status": "fallback_utility_lineage",
            "qaly_lineage": {
                "issues": ["direct_harm_uses_fallback_disability_weights"]
            },
        },
        {
            "id": "good_current",
            "name": "Good current",
            "status": "testing",
            "display_category": "supplement",
            "annual_cost": 10,
            "modeled_total_cost": 100,
            "total_qaly": 0.02,
            "p_harm": 0.1,
            "cost_per_qaly": 5000,
            "reference_case_status": "reference_case_ready",
            "qaly_lineage": {"issues": []},
        },
        {
            "id": "candidate",
            "name": "Candidate",
            "status": "watching",
            "display_category": "supplement",
            "annual_cost": 10,
            "modeled_total_cost": 100,
            "total_qaly": -0.03,
            "p_harm": 0.9,
            "cost_per_qaly": None,
            "reference_case_status": "needs_utility_lineage",
            "qaly_lineage": {"issues": []},
        },
    ]

    rows = build_current_stack_drop_table(estimates)

    assert [row["id"] for row in rows] == ["bad_current", "good_current"]
    assert rows[0]["drop_qaly"] == pytest.approx(0.01)
    assert rows[0]["p_drop_benefit"] == pytest.approx(0.8)
    assert rows[1]["drop_qaly"] == pytest.approx(-0.02)
    assert rows[1]["continue_cost_per_qaly"] == 5000


def test_joint_support_specs_gain_small_indirect_fall_pathway():
    baseline = load_baseline()
    specs = build_specs(baseline)

    assert specs["collagen_22g"].qol_annual > 0.0008 * 0.30
    assert specs["collagen_22g"].observed_hr == 1.0
    assert specs["hyaluronic_acid_120"].observed_hr == 1.0
    assert specs["ginger_400"].observed_hr == 1.0


def test_humidifier_stays_positive_but_below_stronger_airway_aids():
    baseline = load_baseline()
    specs = build_specs(baseline)

    assert specs["humidifier_nightly"].qol_annual > 0.0
    assert (
        specs["humidifier_nightly"].qol_annual
        < specs["nasal_strips_nightly"].qol_annual
    )
    assert specs["humidifier_nightly"].qol_annual < specs["nasacort_nightly"].qol_annual


def test_mouth_tape_lands_between_humidifier_and_nasal_strips():
    baseline = load_baseline()
    specs = build_specs(baseline)

    assert (
        specs["mouth_tape_nightly"].qol_annual > specs["humidifier_nightly"].qol_annual
    )
    assert (
        specs["mouth_tape_nightly"].qol_annual
        < specs["nasal_strips_nightly"].qol_annual
    )


def test_sleep_specs_reuse_catalog_sleep_and_airway_fields():
    baseline = load_baseline()
    specs = build_specs(baseline)

    for item_id in [
        "trazodone_50mg",
        "melatonin_300mcg",
        "nasacort_nightly",
        "nasal_strips_nightly",
        "humidifier_nightly",
        "mouth_tape_nightly",
        "head_elevation_nightly",
    ]:
        resolved = resolve_stack_spec(specs[item_id], CATALOG[item_id])
        assert (
            resolved.sleep_component_relief == CATALOG[item_id].sleep_component_relief
        )
        assert resolved.airway_target_weights == CATALOG[item_id].airway_target_weights

    additional_specs = build_additional_specs(baseline)
    for item_id in [
        "apap_nightly",
        "oral_appliance_custom",
        "doxepin_3mg",
        "daridorexant_25mg",
        "lemborexant_5mg",
        "suvorexant_10mg",
    ]:
        resolved = resolve_stack_spec(additional_specs[item_id], CATALOG[item_id])
        assert (
            resolved.sleep_component_relief == CATALOG[item_id].sleep_component_relief
        )
        assert resolved.airway_target_weights == CATALOG[item_id].airway_target_weights


def test_sleep_specs_can_stay_sparse_and_inherit_catalog_defaults():
    baseline = load_baseline()
    specs = build_protocol_specs(baseline)

    nasacort = specs["nasacort_nightly"]
    assert nasacort.observed_hr is None
    assert nasacort.log_sd is None
    assert nasacort.sleep_component_relief is None
    assert nasacort.airway_target_weights is None

    resolved = resolve_stack_spec(nasacort, CATALOG["nasacort_nightly"])
    assert resolved.observed_hr == CATALOG["nasacort_nightly"].hr_observed
    assert resolved.log_sd == CATALOG["nasacort_nightly"].log_sd
    assert resolved.conf_alpha == CATALOG["nasacort_nightly"].conf_alpha
    assert resolved.conf_beta == CATALOG["nasacort_nightly"].conf_beta
    assert (
        resolved.sleep_component_relief
        == CATALOG["nasacort_nightly"].sleep_component_relief
    )
    assert (
        resolved.airway_target_weights
        == CATALOG["nasacort_nightly"].airway_target_weights
    )


def test_apply_protocol_spec_uses_specs_directly_without_metadata_roundtrip():
    context = load_protocol_context()
    baseline = load_baseline(context)
    specs = build_protocol_specs(baseline, context)

    personalized = apply_protocol_spec(
        item_id="nasacort_nightly",
        base_entry=CATALOG["nasacort_nightly"],
        specs=specs,
        annual_cost=123.0,
    )

    resolved = resolve_stack_spec(
        specs["nasacort_nightly"], CATALOG["nasacort_nightly"]
    )

    assert personalized.hr_observed == resolved.observed_hr
    assert personalized.qol_annual == resolved.qol_annual
    assert personalized.annual_cost == 123.0
    assert personalized.notes == resolved.rationale


# ----------------------------------------------------------------------
# Blueprint Longevity Mix ingredient specs.
#
# Commit 4bf5a610 added the eleven Longevity Mix actives to the catalog as
# ``supplement_current`` entries, so load_protocol_items() returns them and
# main() requires a StackSpec for each. Five of them already had specs in
# build_specs (creatine, glycine, taurine, hyaluronic acid, vitamin C); the
# remaining six did not, which broke main(). We add sparse specs that supply
# only the predeclared sanity range and inherit every evidence field (HR,
# uncertainty, QoL, sources, rationale) from the catalog entry, so nothing is
# fabricated. Only glucosamine carries a cohort mortality signal (catalog HR
# 0.92); the other five hold mortality at the 1.0 null, though l-theanine adds
# a small cited QoL term (so the cohort distinction is on mortality_qaly).
# ----------------------------------------------------------------------
LONGEVITY_MIX_MISSING_SPEC_IDS = [
    "caakg_2000",
    "glucosamine_sulfate_750",
    "glutathione_250",
    "l_lysine_1000",
    "l_theanine_200",
    "magnesium_citrate_150",
]


def test_all_longevity_mix_ingredients_have_specs():
    """Every protocol item (incl. the 6 new Mix actives) has a spec."""
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    item_ids = {item["id"] for item in load_protocol_items()}

    missing = [iid for iid in item_ids if iid not in specs]
    assert missing == [], f"protocol items without a spec: {missing}"
    for iid in LONGEVITY_MIX_MISSING_SPEC_IDS:
        assert iid in specs


def test_longevity_mix_specs_inherit_catalog_evidence():
    """Sparse Mix specs inherit HR/sources/rationale from the catalog."""
    baseline = load_baseline()
    specs = build_additional_specs(baseline)

    for iid in LONGEVITY_MIX_MISSING_SPEC_IDS:
        spec = specs[iid]
        resolved = resolve_stack_spec(spec, CATALOG[iid])
        # Sanity range must be explicitly declared (no NaN).
        assert not math.isnan(spec.low_qaly)
        assert not math.isnan(spec.high_qaly)
        # Evidence fields are inherited from the catalog, not fabricated.
        assert resolved.observed_hr == pytest.approx(CATALOG[iid].hr_observed)
        assert resolved.sources == tuple(CATALOG[iid].sources)
        assert resolved.rationale == CATALOG[iid].notes


def test_no_mix_component_carries_a_mortality_signal():
    """No Longevity Mix active has mortality evidence that survives correction.

    Glucosamine used to be the sole exception, entered at a conservative HR of
    0.92 off the UK Biobank cohort. It was moved to the 1.0 null on 2026-08-03:
    the exposure is a yes/no checkbox with no dose recorded, Mendelian
    randomization does not replicate it, and a 685,778-patient osteoarthritis
    cohort found the opposite direction. So every Mix active now holds
    mortality at the null, and whatever value the product has comes from QoL
    terms only.

    That is a substantive claim about the product, not a bookkeeping detail:
    glucosamine carried ~92% of the Mix's modelled in-state value, so zeroing
    it is what decides the Mix's keep/drop verdict.
    """
    baseline = load_baseline()
    specs = build_specs(baseline)
    specs.update(build_additional_specs(baseline))
    loaded = {item["id"]: item for item in load_protocol_items()}

    with_mortality_signal = []
    for iid in LONGEVITY_MIX_MISSING_SPEC_IDS:
        estimate = estimate_item(loaded[iid], specs[iid], baseline)
        # Every component must stay inside its declared sanity range.
        assert estimate["within_range"]
        if estimate["mortality_qaly"] > 1e-6:
            with_mortality_signal.append(iid)
        else:
            # Null-mortality components contribute no mortality QALYs.
            assert estimate["mortality_qaly"] == pytest.approx(0.0, abs=1e-6)

    assert with_mortality_signal == []

    # l-theanine is modeled-null on mortality but carries its cited QoL term,
    # so the Mix is not uniformly worthless — the distinction is on
    # mortality_qaly, not total_qaly.
    theanine = estimate_item(
        loaded["l_theanine_200"], specs["l_theanine_200"], baseline
    )
    assert theanine["mortality_qaly"] == pytest.approx(0.0, abs=1e-6)
    assert theanine["qol_qaly"] > 0.0

    # Glucosamine keeps its cohort citations — the sources are why it is held
    # at the null, not evidence that was discarded.
    gluc = estimate_item(
        loaded["glucosamine_sulfate_750"],
        specs["glucosamine_sulfate_750"],
        baseline,
    )
    assert gluc["within_range"]
    assert gluc["mortality_qaly"] == pytest.approx(0.0, abs=1e-6)
    assert gluc["sources"]


def _assert_main_writes_valid_outputs(tmp_path) -> dict:
    """Run main() into a temp directory and check the shape of what it wrote."""
    out_json = tmp_path / "protocol-ground-up.json"
    out_md = tmp_path / "protocol-ground-up.md"
    context = replace(
        load_protocol_context(),
        output_json=out_json,
        output_md=out_md,
        # Nothing declared, whatever the developer's OPTIQAL_SELF_REPORT holds.
        self_reported_routine=None,
    )

    protocol_ground_up.main(context)

    assert out_json.exists() and out_md.exists()
    payload = json.loads(out_json.read_text())
    assert payload["items"], "no items rendered"
    assert payload["summary"]["total_stack_qaly"] > 0
    item_ids = {item["id"] for item in payload["items"]}
    for iid in LONGEVITY_MIX_MISSING_SPEC_IDS:
        assert iid in item_ids
    assert out_md.read_text().strip()
    assert "Glucosamine" in out_md.read_text()
    sleep_stack = payload["sleep_stack"]
    assert sleep_stack["state_count"] == sleep_stack["expected_state_count"] > 1
    assert sleep_stack["perspective"] == "cash"
    assert payload["cost_perspective"]["insurance_context"] == "uninsured"
    assert payload["cost_perspective"]["perspective"] == "sticker"
    assert "- Cost perspective: sticker (cash retail)" in out_md.read_text()
    for item in payload["items"]:
        assert item["sticker_annual_cost"] == item["patient_annual_cost"]
        assert item["annual_cost"] == item["sticker_annual_cost"]
    # The synthetic DB has no BP or alcohol rows and no declared routine: each
    # missing answer surfaces as needing input.
    assert payload["summary"]["needs_input"] == [
        "blood_pressure",
        "alcohol_intake",
        "strength_routine",
        "interval_routine",
    ]
    assert payload["baseline"]["profile_inputs"]["hypertension"]["status"] == "unknown"
    assert "- Blood pressure: **needs input**" in out_md.read_text()
    assert "- Alcohol intake: **needs input**" in out_md.read_text()
    assert set(sleep_stack["net_benefit"]) == {"50000", "100000", "150000", "200000"}
    assert "## Sleep stack (exhaustive search)" in out_md.read_text()
    # The zolpidem rescue item needs input here (no dose log, and the log is
    # withheld by default). Only main()'s relabel keeps it out of the add/drop
    # table, the protocol optimizers and the sleep-stack universe, so check
    # every section.
    zolpidem = next(
        item for item in payload["items"] if item["id"] == "zolpidem_sl_motn"
    )
    assert zolpidem["input_status"] == "needs_input"
    assert zolpidem["status"] == "needs_input"
    assert {
        "id": "zolpidem_sl_motn",
        "missing_inputs": ["zolpidem_rescue_frequency"],
    } in payload["summary"]["item_input_status"]["needs_input"]
    assert "zolpidem_sl_motn" not in {row["id"] for row in sleep_stack["universe"]}
    for section in (
        "rankings",
        "state_marginal_decisions",
        "protocol_optimizers",
        "sleep_stack",
        "current_stack_drop_table",
        "current_state",
    ):
        assert "zolpidem_sl_motn" not in json.dumps(payload[section]), section
    return payload


def test_main_runs_to_temp_dir_and_writes_valid_outputs(tmp_path, monkeypatch):
    """End-to-end: main() writes parseable JSON + non-empty Markdown.

    Runs at 1,000 draws. Numerical precision is covered by the golden tests; this
    case only checks that the pipeline runs end to end and writes the right shape.
    """
    monkeypatch.setattr(protocol_ground_up, "N_SIMULATIONS", 1_000)
    _assert_main_writes_valid_outputs(tmp_path)


@pytest.mark.slow
def test_main_runs_at_production_draw_count(tmp_path):
    """The same end-to-end run at the production 40,000 draws.

    The fast case above monkeypatches N_SIMULATIONS, so nothing else would exercise
    main() at the draw count the protocol actually ships with. Deselect it with
    ``-m "not slow"``.
    """
    assert protocol_ground_up.N_SIMULATIONS == 40_000
    payload = _assert_main_writes_valid_outputs(tmp_path)
    assert len(payload["items"]) == len(load_protocol_items())
