"""Personalized protocol assumptions and ground-up analysis for one person.

This is the canonical implementation backing the protocol exports. Site scripts
should call into this module rather than owning parallel model logic.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from collections.abc import Collection, Iterable, Mapping
from copy import copy
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import exercise as ex
from . import risk_measurements as limits
from .bundles import BUNDLES, Bundle, purchase_cost, shared_product_costs
from .cardiometabolic import (
    DIABETES_HARM_ID,
    DIABETES_HBA1C,
    PREDIABETES_HBA1C,
    RISK_FACTOR_EFFECTS,
    RISK_FACTOR_SEED,
    Member,
    RiskFactorPerson,
    RiskFactorPlan,
    RiskSetting,
    central_falls,
    estimate_payload,
    has_diabetes,
    ldl_without_items,
    risk_draws,
    statin_harms,
)
from .catalog import (
    CATALOG,
    FINASTERIDE_NOTE,
    UNINSURED,
    CatalogEntry,
    InsuranceContext,
    public_display_category,
)
from .confounding import CATEGORY_PRIORS, SAME_EFFECT_AS, ConfoundingPrior
from .harm_annotations import (
    UNSOURCED_HARM_GUARD,
    guarded_harm_effects,
    guarded_interaction_rules,
    guess_multipliers,
    harm_guard,
    item_harm_evidence_payload,
    negative_qol_evidence,
    negative_qol_guess,
)
from .intervention import (
    Distribution,
    HarmEffect,
    InteractionRule,
    Intervention,
    MortalityEffect,
    immutable_draws,
    item_interaction_rules,
)
from .priors import load_priors
from .profile import (
    PressureByStatus,
    Profile,
    ProtocolProfile,
    pressure_answer,
)
from .protocol_overlap import OverlapMode, ProtocolInteractionEvaluator
from .provisional_params import (
    EIGHT_SLEEP_POD6_SANITY_RANGE,
    EIGHT_SLEEP_POD6_UPGRADE_ID,
    L_THEANINE_BEDTIME_ID,
    L_THEANINE_BEDTIME_SANITY_RANGE,
)
from .publishing import (
    OTHER_PRODUCT,
    PRIVATE_INPUTS_NOTE,
    check_profile,
    check_published,
    only_listed_fields,
    published_fields,
    unknown_fields,
    without_private_inputs,
)
from .qol_annotations import (
    general_qol_evidence_for,
    sleep_relief_evidence_for,
)
from .qol_evidence import QolEvidence, guarded_component_relief
from .reference_case import (
    DEFAULT_REFERENCE_CASE,
    get_public_health_utility_weight,
    utility_reference_case_status,
)
from .self_report import (
    NOT_READ,
    SELF_REPORT_ENV,
    SelfReportedRoutine,
    self_reported_routine_from_env,
    self_reported_routine_from_payload,
)
from .simulate import (
    QalyDraws,
    _hypertension_draws,
    chance_of_gain,
    chance_of_loss,
    simulate_qaly_profile_vectorized,
    stable_random_seed,
)
from .sleep import (
    DURATION_THRESHOLD_SD_H,
    AirwayContributorEstimate,
    SleepBurdenEstimate,
    SleepMetrics,
    SleepStudyResult,
    apply_sleep_study,
    duration_burden,
    effective_sleep_component_relief,
    estimate_sleep_burden,
    estimate_sleep_mortality_relief_fraction,
    estimate_sleep_relief_annual_qaly,
    pool_sleep_studies,
    sleep_baseline_mortality_multiplier,
    sleep_intervention_mortality_hr_multiplier,
    sleep_utility_lineage,
)
from .sleep_baseline import (
    MIN_NIGHTS,
    SLEEP_MONTHS,
    SLEEP_READINGS,
    TRAINING_MONTHS,
    TRAINING_READINGS,
    DurationConstruct,
    MeasuredDuration,
    combine_devices,
    duration_for_construct,
    duration_sd_for_construct,
    last_full_month_end,
    month_averages,
    self_report_offset_hours,
    self_report_offset_sd_hours,
)
from .sleep_overlap import mortality_exposure_weights
from .sleep_residual import ResidualMode, apply_sleep_residual_rule

N_SIMULATIONS = 40_000
SEED = 42
QALY_DISCOUNT_RATE = DEFAULT_REFERENCE_CASE.health_discount_rate
COST_DISCOUNT_RATE = DEFAULT_REFERENCE_CASE.cost_discount_rate
ACTIONABLE_STATUSES = {"considering", "testing", "watching"}
CURRENT_STACK_STATUSES = {"taking", "testing"}
# What a catalog item can take from the protocol file. Both are published, so a
# value from outside these lists stops the run. An item listed twice takes its
# last entry, and one with no time of day has none. A stopped item is neither in
# the stack nor a candidate for it.
PROTOCOL_STATUSES = tuple(
    sorted({"stopped"} | ACTIONABLE_STATUSES | CURRENT_STACK_STATUSES)
)
PROTOCOL_TIMES_OF_DAY = (
    "anytime",
    "bedtime",
    "before_bed",
    "meal_1",
    "meal_2",
    "morning_mix",
)
REFERENCE_CASE_SENSITIVITY_RATES = (0.0, 0.015, 0.03, 0.05)
SEXUAL_FUNCTION_QOL = ("erectile_dysfunction_tto_utility_gain_stolk_2000",)
HAIR_QOL = ("mild_alopecia_areata_tto_proxy_2024",)
STRESS_QOL = ("anxiety_disorders_mild_disability_weight_europe_2015",)
SLEEP_RESIDUAL_QOL = (
    "insomnia_disability_weight_europe_2015",
    "anxiety_disorders_mild_disability_weight_europe_2015",
)
AIRWAY_SLEEP_QOL = (
    "sleep_apnoea_disability_weight_europe_2015",
    "insomnia_disability_weight_europe_2015",
)
GUT_QOL = ("irritable_bowel_syndrome_disability_weight_europe_2015",)
BOWEL_HABIT_QOL = (
    "constipation_disability_weight_europe_2015",
    "irritable_bowel_syndrome_disability_weight_europe_2015",
)
UPPER_GI_QOL = ("gerd_disability_weight_europe_2015",)
JOINT_QOL = ("low_back_pain_mild_disability_weight_europe_2015",)
VISION_QOL = ("distance_vision_mild_impairment_disability_weight_europe_2015",)
FUNCTION_QOL = ("motor_impairment_mild_disability_weight_europe_2015",)
WEIGHT_RELATED_FUNCTION_QOL = FUNCTION_QOL + SLEEP_RESIDUAL_QOL
ACUTE_MILD_QOL = (
    "infectious_disease_acute_episode_mild_disability_weight_europe_2015",
)
ACUTE_MODERATE_QOL = (
    "infectious_disease_acute_episode_moderate_disability_weight_europe_2015",
)
ACUTE_SEVERE_QOL = (
    "infectious_disease_acute_episode_severe_disability_weight_europe_2015",
)
HARM_UTILITY_WEIGHT_IDS: dict[str, tuple[str, ...]] = {
    "first_year_sexual_side_effects": SEXUAL_FUNCTION_QOL,
    "persistent_sexual_side_effects": SEXUAL_FUNCTION_QOL,
    "sedation_stack": FUNCTION_QOL,
    "bleeding_stack": ACUTE_SEVERE_QOL,
    "duplicate_vitamin_d": ACUTE_MILD_QOL,
    "headache_or_hypotension": ACUTE_MILD_QOL + FUNCTION_QOL,
    "daytime_sedation": FUNCTION_QOL,
    "residual_sedation": FUNCTION_QOL,
    "next_day_somnolence": FUNCTION_QOL,
    "antihistamine_hangover": FUNCTION_QOL,
    "sedation_or_emotional_blunting": FUNCTION_QOL + STRESS_QOL,
    "mouth_tape_irritation_or_fragmentation": ACUTE_MILD_QOL,
    "rare_liver_or_thyroid_issue": ACUTE_SEVERE_QOL,
    "rare_liver_injury": ACUTE_SEVERE_QOL,
    "liver_injury": ACUTE_SEVERE_QOL,
    "thyroid_overactivation": ACUTE_MODERATE_QOL + STRESS_QOL,
    "gi_intolerance": GUT_QOL,
    "ongoing_gi_side_effects": GUT_QOL,
    "gallbladder_or_pancreatitis": ACUTE_SEVERE_QOL,
    "bleeding": ACUTE_SEVERE_QOL,
    "barotrauma_or_oxygen_toxicity": ACUTE_MODERATE_QOL,
    "gray_market_peptide_quality_risk": ACUTE_MILD_QOL,
    "gray_market_tb500_quality_risk": ACUTE_MILD_QOL,
    "atrial_fibrillation": ("atrial_fibrillation_eq5d_us_base_hvidberg_2023",),
    DIABETES_HARM_ID: ("diabetes_sf12_mapped_us_meps_2019_2022",),
}
HEART_ATTACK_UTILITY_WEIGHT_ID = "heart_disease_sf12_mapped_us_meps_2019_2022"
QOL_UNCERTAINTY_RELATIVE_SD_BY_EVIDENCE = {
    "high": 0.35,
    "moderate": 0.60,
    "low": 0.90,
    "very-low": 1.25,
}
DEFAULT_QOL_UNCERTAINTY_RELATIVE_SD = 0.75
LATENT_GLOBAL_SCORE_WEIGHT = 0.18
LATENT_MECHANISM_SCORE_WEIGHT = 0.32
LATENT_CATEGORY_SCORE_WEIGHT = 0.12
LATENT_MAX_SHARED_SCORE_WEIGHT = 0.55
PROTOCOL_OPTIMIZER_WTP = 200_000
PROTOCOL_OPTIMIZER_MIN_IMPROVEMENT = 1e-6
GLP1_STEP_WEIGHT_LOSS_FRACTION = 0.124
GLP1_DURABLE_EFFECT_FRACTION = 0.65
GLP1_DIABETES_WEIGHT_LOSS_MULTIPLIER = 0.70
GLP1_ALL_CAUSE_PROXY_HR = 0.92
GLP1_SOURCES = (
    "https://pubmed.ncbi.nlm.nih.gov/37952131/",
    "https://pubmed.ncbi.nlm.nih.gov/33567185/",
    "https://pubmed.ncbi.nlm.nih.gov/35441470/",
    "https://www.ncbi.nlm.nih.gov/books/NBK601688/",
)
PROTOCOL_CONFOUNDING_PRIORS = load_priors()["confounding"]["protocol_interventions"]
SEMAGLUTIDE_WEIGHT_INDICATED_PRIOR_KEY = "semaglutide:weight_indicated"
SEMAGLUTIDE_NOT_WEIGHT_INDICATED_PRIOR_KEY = "semaglutide:not_weight_indicated"


@dataclass(frozen=True)
class ProfileResolution:
    declared: Profile
    person: RiskFactorPerson
    pressure_status: str


@dataclass(frozen=True)
class ProtocolContext:
    """Container for personalized protocol inputs and filesystem locations."""

    root: Path
    protocol_json: Path
    health_db: Path
    output_json: Path
    output_md: Path
    profile: Profile
    home_sleep_study: SleepStudyResult | None
    duration_construct: DurationConstruct = "calibrated_self_report"
    breathing_mortality_gate_override: float | None = None
    overlap_mode: OverlapMode = "component"
    residual_mode: ResidualMode = "evidence_rule"
    # Who pays for each item. ``UNINSURED`` prices everything at the catalog's
    # cash retail price. Any other context prices coverable items (prescriptions,
    # DME, specialist devices) at expected out-of-pocket cost through
    # ``InsuranceContext.patient_cost`` and the item's ``AccessProfile``. The plan
    # is a private input (``publish_personal_inputs``).
    insurance: InsuranceContext = UNINSURED
    # A run that uses the private inputs writes the blood-pressure status and
    # day counts. This adds the mean readings and their dates.
    publish_bp_readings: bool = False
    # The declared routine, alcohol intake, blood pressure, workout log, insurance
    # plan and genetic profile are private. Unless this is set, ``main`` values its
    # output without them, so the output cannot depend on them. See
    # optiqal/publishing.py.
    publish_personal_inputs: bool = False
    # Off: ``load_baseline`` leaves the workout, blood-pressure and alcohol logs
    # closed, and gives products that aren't in ``BUNDLES`` a neutral name.
    # ``publishing.without_private_inputs`` turns it off.
    read_private_logs: bool = True
    # The person's declared routine and inputs (strength, intervals, alcohol,
    # BP medication, chance of hypertension; source "self_report"). One precedence
    # for every answer: a value set on ``profile`` in code wins, then this
    # self-report, then health.db's log. None = nothing declared, so every habit is
    # unknown.
    self_reported_routine: SelfReportedRoutine | None = None
    # Only update_profile goes back to the declarations to change an answer.
    profile_resolution: ProfileResolution | None = None

    @property
    def person(self) -> RiskFactorPerson:
        if self.profile_resolution is None:
            raise ValueError("Resolve the context before combining estimates.")
        declared_profile(self)
        return self.profile_resolution.person


BIRTH_DATE_ENV = "OPTIQAL_BIRTH_DATE"
PROFILE_AGE_FALLBACK = 39


def resolve_profile_age(
    fallback_age: int = PROFILE_AGE_FALLBACK,
    *,
    today: date | None = None,
) -> int:
    """Age for the personalized profile, derived from a private birth date.

    This repository is public, so no birth date is committed here. Set
    ``OPTIQAL_BIRTH_DATE=YYYY-MM-DD`` in the environment and the profile age
    tracks the calendar; otherwise the declared fallback is used. Age feeds the
    CDC life-table lookup, so a hardcoded literal goes silently wrong on the
    next birthday rather than failing.
    """
    raw = os.environ.get(BIRTH_DATE_ENV, "").strip()
    if not raw:
        return fallback_age
    try:
        birth = date.fromisoformat(raw)
    except ValueError:
        return fallback_age
    today = today or date.today()
    if birth >= today:
        return fallback_age
    return (
        today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
    )


# GW Center for Sleep Disorders portable home sleep studies (diagnostic, read
# by the same physician). Values are as the reports state them; total sleep
# time is entered from the reported minutes, not the rounded hours.
HOME_SLEEP_STUDY_2026_03_25 = SleepStudyResult(
    study_type="home",
    rei=7.7,
    mean_spo2=97.0,
    nadir_spo2=94.0,
    total_sleep_hours=423 / 60,
    obstructive_apneas=35,
    hypopneas=19,
    central_apneas=0,
    mixed_apneas=0,
    supine_fraction=0.52,
    supine_rei=5.2,
    used_nasal_steroid=None,
    used_nasal_strips=None,
    study_date="2026-03-25",
)
# Every field the 2026-06-01 report states (it also notes intermittent snoring,
# which SleepStudyResult has no field for). The report does not say whether a
# nasal steroid or nasal strips were used that night. The descriptive flags
# therefore default to None (unknown).
HOME_SLEEP_STUDY_2026_06_01_REPORTED: dict[str, Any] = {
    "study_type": "home",
    "rei": 8.3,
    "mean_spo2": 98.0,
    "nadir_spo2": 95.0,
    "total_sleep_hours": 453.5 / 60,
    "obstructive_apneas": 55,
    "hypopneas": 8,
    "central_apneas": 0,
    "mixed_apneas": 0,
    "supine_fraction": 0.47,
    "supine_rei": 13.4,
    "study_date": "2026-06-01",
}


def home_sleep_study_2026_06_01(
    *,
    used_nasal_steroid: bool | None = None,
    used_nasal_strips: bool | None = None,
) -> SleepStudyResult:
    """The 2026-06-01 home study, with the nasal-treatment flags the report omits."""
    return SleepStudyResult(
        **HOME_SLEEP_STUDY_2026_06_01_REPORTED,
        used_nasal_steroid=used_nasal_steroid,
        used_nasal_strips=used_nasal_strips,
    )


def pooled_home_sleep_study(
    *,
    june_used_nasal_steroid: bool | None = None,
    june_used_nasal_strips: bool | None = None,
    used_nasal_steroid: bool | None = None,
    used_nasal_strips: bool | None = None,
) -> SleepStudyResult:
    """Both home studies pooled by ``pool_sleep_studies``.

    Both reports leave nasal-product use unrecorded, so the descriptive flags
    default to unknown. Explicit values remain available for sensitivity inputs.
    """
    return pool_sleep_studies(
        [
            HOME_SLEEP_STUDY_2026_03_25,
            home_sleep_study_2026_06_01(
                used_nasal_steroid=june_used_nasal_steroid,
                used_nasal_strips=june_used_nasal_strips,
            ),
        ],
        used_nasal_steroid=used_nasal_steroid,
        used_nasal_strips=used_nasal_strips,
    )


DEFAULT_PROTOCOL_CONTEXT = ProtocolContext(
    root=Path.home() / "maxghenis.com",
    protocol_json=Path.home() / "maxghenis.com" / "src" / "data" / "protocol-data.json",
    health_db=Path.home() / "clawd" / "data" / "health.db",
    output_json=Path.home()
    / "maxghenis.com"
    / "src"
    / "data"
    / "protocol-ground-up.json",
    output_md=Path.home() / "maxghenis.com" / "src" / "data" / "protocol-ground-up.md",
    profile=Profile(
        age=resolve_profile_age(),
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        activity_level="active",
    ),
    home_sleep_study=pooled_home_sleep_study(),
)

# Backward-compatible aliases while callers migrate to ProtocolContext.
ROOT = DEFAULT_PROTOCOL_CONTEXT.root
PROTOCOL_JSON = DEFAULT_PROTOCOL_CONTEXT.protocol_json
HEALTH_DB = DEFAULT_PROTOCOL_CONTEXT.health_db
OUTPUT_JSON = DEFAULT_PROTOCOL_CONTEXT.output_json
OUTPUT_MD = DEFAULT_PROTOCOL_CONTEXT.output_md
HOME_SLEEP_STUDY = DEFAULT_PROTOCOL_CONTEXT.home_sleep_study
PROFILE = DEFAULT_PROTOCOL_CONTEXT.profile


@dataclass(frozen=True)
class StackSpec:
    item_id: str
    observed_hr: float | None = None
    log_sd: float | None = None
    conf_alpha: float | None = None
    conf_beta: float | None = None
    qol_annual: float | None = None
    qol_years: float | None = None
    low_qaly: float = math.nan
    high_qaly: float = math.nan
    personalization: str | None = None
    rationale: str | None = None
    sources: tuple[str, ...] | None = None
    general_qol_utility_weight_ids: tuple[str, ...] | None = None
    general_qol_lineage_note: str | None = None
    sleep_component_relief: dict[str, float] | None = None
    airway_target_weights: dict[str, float] | None = None
    apply_profile_effect_rules: bool = True
    model_details: dict[str, Any] | None = None
    # An authored yearly quality-of-life loss (>= 0) that comes with the gain in
    # ``qol_annual``. Kept apart so the gain takes the benefit guard and the
    # loss takes the harm guard; netting them first would hand the loss the
    # gain's multiplier.
    qol_penalty_annual: float = 0.0
    # None keeps the catalog entry's flag; True lets a personalized overlay
    # carry a mortality leg the generic entry lacks (still null at HR 1.0).
    has_direct_mortality_effect: bool | None = None
    # What the item does to LDL cholesterol and blood pressure. Its deaths and heart
    # attacks then come from that alone, and ``observed_hr`` stays 1.
    risk_factors: RiskFactorPlan | None = None
    # Harms of the item on this path, beside the catalog's. They count as given,
    # without the guard for unsourced harms.
    harm_effects: tuple[HarmEffect, ...] = ()
    person: RiskFactorPerson = field(kw_only=True, repr=False)

    def __post_init__(self) -> None:
        if not self.qol_penalty_annual >= 0.0:
            raise ValueError(
                f"qol_penalty_annual is a loss, so it must be >= 0: {self.qol_penalty_annual}"
            )
        if self.risk_factors is not None and self.risk_factors.person != self.person:
            raise ValueError("The item and its risk factors need the same person.")


@dataclass(frozen=True)
class ResolvedStackSpec:
    person: RiskFactorPerson = field(repr=False)
    item_id: str
    observed_hr: float
    log_sd: float
    conf_alpha: float
    conf_beta: float
    qol_annual: float
    qol_years: float
    low_qaly: float
    high_qaly: float
    personalization: str
    rationale: str
    sources: tuple[str, ...]
    general_qol_utility_weight_ids: tuple[str, ...] = ()
    general_qol_lineage_note: str | None = None
    sleep_component_relief: dict[str, float] = field(default_factory=dict)
    airway_target_weights: dict[str, float] = field(default_factory=dict)
    apply_profile_effect_rules: bool = True
    model_details: dict[str, Any] | None = None
    qol_penalty_annual: float = 0.0
    has_direct_mortality_effect: bool | None = None
    risk_factors: RiskFactorPlan | None = None
    harm_effects: tuple[HarmEffect, ...] = ()


def _protocol_confounding_prior_values(prior_key: str) -> tuple[float, float]:
    prior = PROTOCOL_CONFOUNDING_PRIORS[prior_key]
    return float(prior["alpha"]), float(prior["beta"])


def _apply_protocol_confounding_priors(
    specs: dict[str, StackSpec],
) -> dict[str, StackSpec]:
    """Fill shipped protocol priors without overriding explicit caller values."""
    resolved: dict[str, StackSpec] = {}
    for item_id, spec in specs.items():
        prior = PROTOCOL_CONFOUNDING_PRIORS.get(SAME_EFFECT_AS.get(item_id, item_id))
        if prior is None:
            resolved[item_id] = spec
            continue
        resolved[item_id] = replace(
            spec,
            conf_alpha=(
                spec.conf_alpha
                if spec.conf_alpha is not None
                else float(prior["alpha"])
            ),
            conf_beta=(
                spec.conf_beta if spec.conf_beta is not None else float(prior["beta"])
            ),
        )
    return resolved


def resolve_protocol_context(
    context: ProtocolContext | None = None, *, private_answers: bool = True
) -> ProtocolContext:
    """Return the provided protocol context or the default personalized context.

    The default points at the owner's personal files under ``~``. Environment
    overrides let CI and other machines (which lack those files) redirect the
    health DB and protocol JSON to fixtures without code changes:
    ``OPTIQAL_HEALTH_DB`` and ``OPTIQAL_PROTOCOL_JSON``.

    The repository is public, so the declared routine of the default context
    comes from ``OPTIQAL_SELF_REPORT`` (a private JSON file path or inline
    JSON); unset means nothing is declared. It is read here, on each call, and
    not at all with ``private_answers=False``: a published run must not depend
    on it, not even on whether it can be read.
    """
    if context is not None:
        return context

    health_db_override = os.environ.get("OPTIQAL_HEALTH_DB")
    protocol_json_override = os.environ.get("OPTIQAL_PROTOCOL_JSON")
    return replace(
        DEFAULT_PROTOCOL_CONTEXT,
        health_db=(
            Path(health_db_override)
            if health_db_override
            else DEFAULT_PROTOCOL_CONTEXT.health_db
        ),
        protocol_json=(
            Path(protocol_json_override)
            if protocol_json_override
            else DEFAULT_PROTOCOL_CONTEXT.protocol_json
        ),
        self_reported_routine=(
            self_reported_routine_from_env() if private_answers else None
        ),
    )


def _resolve_required_float(
    *,
    item_id: str,
    field_name: str,
    value: float | None,
    fallback: float | None,
) -> float:
    if value is not None:
        return float(value)
    if fallback is not None:
        return float(fallback)
    raise ValueError(f"StackSpec {item_id} is missing required field {field_name}")


def _resolve_required_range(
    *,
    item_id: str,
    field_name: str,
    value: float,
) -> float:
    if math.isnan(value):
        raise ValueError(f"StackSpec {item_id} is missing required field {field_name}")
    return float(value)


def resolve_stack_spec(
    spec: StackSpec,
    base_entry: CatalogEntry | None = None,
) -> ResolvedStackSpec:
    """Resolve a sparse StackSpec against the canonical catalog when available."""
    base_entry = base_entry or CATALOG.get(spec.item_id)
    fallback_notes = base_entry.notes if base_entry is not None else ""
    sources = tuple(base_entry.sources) if base_entry is not None else ()
    if spec.sources is not None:
        # The study behind a ratio of deaths is among the catalog's sources, so they stay.
        # An item valued by its risk factors has no such ratio.
        carried = base_entry is not None and base_entry.deaths_study is not None
        kept = sources if carried and spec.risk_factors is None else ()
        sources = tuple(dict.fromkeys((*kept, *spec.sources)))
    if spec.risk_factors is not None and spec.observed_hr != 1.0:
        raise ValueError(
            f"StackSpec {spec.item_id} is valued by its risk factors, so it can't "
            "have a hazard ratio of its own as well"
        )

    return ResolvedStackSpec(
        person=spec.person,
        item_id=spec.item_id,
        observed_hr=_resolve_required_float(
            item_id=spec.item_id,
            field_name="observed_hr",
            value=spec.observed_hr,
            fallback=base_entry.hr_observed if base_entry is not None else None,
        ),
        log_sd=_resolve_required_float(
            item_id=spec.item_id,
            field_name="log_sd",
            value=spec.log_sd,
            fallback=base_entry.log_sd if base_entry is not None else None,
        ),
        conf_alpha=_resolve_required_float(
            item_id=spec.item_id,
            field_name="conf_alpha",
            value=spec.conf_alpha,
            fallback=base_entry.conf_alpha if base_entry is not None else None,
        ),
        conf_beta=_resolve_required_float(
            item_id=spec.item_id,
            field_name="conf_beta",
            value=spec.conf_beta,
            fallback=base_entry.conf_beta if base_entry is not None else None,
        ),
        qol_annual=_resolve_required_float(
            item_id=spec.item_id,
            field_name="qol_annual",
            value=spec.qol_annual,
            fallback=base_entry.qol_annual if base_entry is not None else None,
        ),
        qol_years=_resolve_required_float(
            item_id=spec.item_id,
            field_name="qol_years",
            value=spec.qol_years,
            fallback=base_entry.qol_years if base_entry is not None else None,
        ),
        low_qaly=_resolve_required_range(
            item_id=spec.item_id,
            field_name="low_qaly",
            value=spec.low_qaly,
        ),
        high_qaly=_resolve_required_range(
            item_id=spec.item_id,
            field_name="high_qaly",
            value=spec.high_qaly,
        ),
        personalization=fallback_notes
        if spec.personalization is None
        else spec.personalization,
        rationale=fallback_notes if spec.rationale is None else spec.rationale,
        sources=sources,
        general_qol_utility_weight_ids=(
            ()
            if spec.general_qol_utility_weight_ids is None
            else tuple(spec.general_qol_utility_weight_ids)
        ),
        general_qol_lineage_note=spec.general_qol_lineage_note,
        sleep_component_relief=(
            dict(spec.sleep_component_relief)
            if spec.sleep_component_relief is not None
            else dict(
                base_entry.sleep_component_relief if base_entry is not None else {}
            )
        ),
        airway_target_weights=(
            dict(spec.airway_target_weights)
            if spec.airway_target_weights is not None
            else dict(
                base_entry.airway_target_weights if base_entry is not None else {}
            )
        ),
        apply_profile_effect_rules=spec.apply_profile_effect_rules,
        model_details=None if spec.model_details is None else dict(spec.model_details),
        qol_penalty_annual=spec.qol_penalty_annual,
        has_direct_mortality_effect=spec.has_direct_mortality_effect,
        risk_factors=spec.risk_factors,
        harm_effects=spec.harm_effects,
    )


def apply_spec_to_catalog_entry(
    base_entry: CatalogEntry,
    spec: StackSpec,
    *,
    annual_cost: float | None = None,
) -> CatalogEntry:
    """Apply a protocol overlay spec onto a canonical catalog entry.

    With ``annual_cost`` the item is bought on its own at that price. Without it
    the entry keeps its price or its share of a product.

    A catalog entry has room for one all-cause hazard ratio. So this refuses an item
    that is valued by its risk factors: without them it would look worthless.
    """
    resolved = resolve_stack_spec(spec, base_entry)
    if resolved.risk_factors is not None or resolved.harm_effects:
        raise ValueError(
            f"{spec.item_id} is valued by its effect on cholesterol and blood pressure, "
            "which a catalog entry can't hold: use estimate_item"
        )
    if annual_cost is not None:
        base_entry = replace(base_entry, bundle_id=None, bundle_cost_share=0.0)
    return replace(
        base_entry,
        hr_observed=resolved.observed_hr,
        log_sd=resolved.log_sd,
        conf_alpha=resolved.conf_alpha,
        conf_beta=resolved.conf_beta,
        annual_cost=float(
            base_entry.annual_cost if annual_cost is None else annual_cost
        ),
        qol_annual=resolved.qol_annual,
        qol_years=resolved.qol_years,
        qol_penalty_annual=resolved.qol_penalty_annual,
        at_own_dose=True,
        study_of_others=(
            base_entry.study_of_others if spec.observed_hr is None else None
        ),
        exclusive_group=exclusive_group(base_entry),
        has_direct_mortality_effect=(
            (
                base_entry.has_direct_mortality_effect
                if resolved.has_direct_mortality_effect is None
                else resolved.has_direct_mortality_effect
            )
            and not math.isclose(resolved.observed_hr, 1.0, rel_tol=0.0, abs_tol=1e-12)
        ),
        profile_effect_rules=[],
        notes=resolved.rationale or base_entry.notes,
        sources=list(resolved.sources or base_entry.sources),
    )


def omega3_deaths_scale(cardio_need: float) -> float:
    """How far the omega-3 trials' ratio of deaths holds at this need, for any product."""
    return 0.20 + 0.80 * cardio_need


def scaled_deaths(item_id: str, scale: float) -> dict[str, float]:
    """The catalog's ratio of deaths and its spread, for a person's own need.

    The scale is the personal run's answer to how far the trials hold for this person,
    so ``CatalogEntry.study_of_others`` doesn't count again.
    """
    entry = CATALOG[item_id]
    return {
        "observed_hr": math.exp(math.log(entry.hr_observed) * scale),
        "log_sd": entry.log_sd * scale,
    }


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed):
        return None
    return parsed


# Stands in for a lab nobody measured. LDL is the mean and triglycerides the
# geometric mean of US adults, 2007-2010 (Carroll et al. 2012, JAMA, PMID
# 23073951). Judgment: the others take the level from which the model sees nothing to
# correct. Nothing stands in for a level of vitamin D (``vitamin_d_need``).
REFERENCE_LABS: dict[str, float] = {
    "LDL": 116.0,
    "Triglycerides": 110.0,
    "eGFR": 80.0,
    "Creatinine": 1.1,
}
# In ng/mL. Judgment: from here up, the item keeps 5% of its effect.
REPLETE_VITAMIN_D = 30.0


def lab_or_reference(value: float | None, name: str) -> float:
    return REFERENCE_LABS[name] if value is None else float(value)


def lipid_need(person: RiskFactorPerson) -> float:
    """Only LDL has a modeled treatment effect. Triglycerides stay as measured."""
    ldl = clamp((person.ldl - 50.0) / 70.0, 0.0, 1.0)
    tg = lab_or_reference(person.triglycerides, "Triglycerides")
    fats = clamp((tg - 100.0) / 150.0, 0.0, 1.0)
    return round(0.6 * ldl + 0.4 * fats, 3)


def kidney_caution(person: RiskFactorPerson) -> float:
    egfr = lab_or_reference(person.profile.egfr, "eGFR")
    creatinine = lab_or_reference(person.creatinine, "Creatinine")
    caution = max((80.0 - egfr) / 30.0, (creatinine - 1.1) / 0.4)
    return round(clamp(caution, 0.0, 1.0), 3)


def render_lab_line(baseline: Mapping[str, Any]) -> str:
    """The latest labs. It names those not on record, and what stands in for them."""
    note = " and ".join(
        f"{name if name == 'LDL' else name.lower()} as {REFERENCE_LABS[name]:.0f} mg/dL"
        for name in missing_lipid_labs(baseline["labs"])
    )
    note = note and f". **needs input**; the model takes {note}, typical for US adults"
    if baseline["latest_lab_date"] is None:
        return f"- Latest labs: none on record{note}"
    shown = []
    for name in (
        "LDL",
        "HDL",
        "Triglycerides",
        "HbA1c",
        "Vitamin D",
        "eGFR",
        "Creatinine",
    ):
        value = baseline["labs"][name]
        shown.append(f"{name} {'not on record' if value is None else value}")
    return f"- Latest labs ({baseline['latest_lab_date']}): {', '.join(shown)}{note}"


def missing_lipid_labs(labs: Mapping[str, Any]) -> list[str]:
    return [name for name in ("LDL", "Triglycerides") if labs.get(name) is None]


def lipid_need_text(person: RiskFactorPerson) -> str:
    if person.ldl_measured is None or person.triglycerides is None:
        return "a lipid need that takes a typical US level for a lab not on record"
    if person.ldl != person.ldl_measured:
        return "your lipid need from LDL before treatment and measured triglycerides"
    return "your lipid need"


def vitamin_d_need(level: float | None) -> float | None:
    """How far a measured level is below replete, from 0 to 1. None without a level.

    A level that nobody measured isn't a level without a need.
    """
    if level is None:
        return None
    return clamp((REPLETE_VITAMIN_D - float(level)) / 20.0, 0.0, 1.0)


def vitamin_d_deaths(need: float | None) -> dict[str, float]:
    """The ratio of deaths by the person's need, or the catalog's own without a level.

    The catalog's counts in part, because the trials' people had all kinds of levels
    (``CatalogEntry.study_of_others``).
    """
    if need is None:
        return {}
    return scaled_deaths("vitamin_d_2000", 0.05 + 0.95 * need)


def vitamin_d_personalization(level: float | None) -> str:
    if level is None:
        return (
            "No 25(OH)D level is on record. So the item keeps the ratio of deaths of 15 "
            "pooled trials, 0.96 (0.92 to 1.00), and only a share of it counts, drawn evenly "
            "from 0 to 1, because the effect may depend on the level. With a measured "
            "level, the estimate goes by that."
        )
    if float(level) >= REPLETE_VITAMIN_D:
        return (
            f"Almost fully downweighted because your latest 25(OH)D is {level} "
            "ng/mL, already in a replete range."
        )
    return (
        f"Your latest 25(OH)D is {level} ng/mL. The further it is below 30 ng/mL, the "
        "more of its effect the item keeps."
    )


def glp1_obesity_qol_disutility(bmi_category: str) -> float:
    """Annual function/QOL decrement available to recover through weight loss."""
    return {
        "normal": 0.0,
        "overweight": 0.006,
        "obese": 0.025,
        "severely_obese": 0.050,
    }.get(bmi_category, 0.0)


def glp1_weight_loss_fraction(
    person: RiskFactorPerson,
    *,
    cardiometabolic_signal: float,
) -> float:
    """Durable placebo-subtracted weight-loss fraction for a phenotype.

    STEP trials show about 12.4 percentage points placebo-subtracted loss at
    68 weeks in obesity/overweight trial populations. This converts that to a
    long-horizon expected fraction after persistence, discontinuation, and
    regain, and zeroes intentional weight loss for normal-BMI profiles.
    """
    profile = person.profile
    if profile.bmi_category == "normal":
        return 0.0
    if profile.bmi_category == "overweight":
        raw = GLP1_STEP_WEIGHT_LOSS_FRACTION * (0.45 + 0.35 * cardiometabolic_signal)
    elif profile.bmi_category == "obese":
        raw = GLP1_STEP_WEIGHT_LOSS_FRACTION
    else:
        raw = GLP1_STEP_WEIGHT_LOSS_FRACTION * 1.10
    if has_diabetes(person):
        raw *= GLP1_DIABETES_WEIGHT_LOSS_MULTIPLIER
    return raw * GLP1_DURABLE_EFFECT_FRACTION


def _glp1_effects(
    person: RiskFactorPerson, *, has_hypertension: bool
) -> dict[str, float]:
    """What semaglutide does for this person, given their hypertension status."""
    profile = person.profile
    bmi = profile.bmi_midpoint
    a1c = person.hba1c
    glucose = person.glucose
    cardio_need = lipid_need(person)
    diabetes_signal = float(has_diabetes(person))
    prediabetes_signal = max(
        clamp(((a1c or 0.0) - 5.6) / 0.8, 0.0, 1.0),
        clamp(((glucose or 0.0) - 100.0) / 25.0, 0.0, 1.0),
    )
    cardiometabolic_signal = clamp(
        0.45 * cardio_need
        + 0.25 * prediabetes_signal
        + 0.20 * float(has_hypertension)
        + 0.20 * diabetes_signal
        + 0.10 * float(profile.smoking_status == "current")
        + 0.10 * clamp((profile.age - 45) / 20.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    durable_weight_loss_fraction = glp1_weight_loss_fraction(
        person,
        cardiometabolic_signal=cardiometabolic_signal,
    )
    excess_bmi_fraction = max(0.0, (bmi - 25.0) / bmi)
    excess_bmi_reversal_fraction = (
        0.0
        if excess_bmi_fraction == 0.0
        else clamp(durable_weight_loss_fraction / excess_bmi_fraction, 0.0, 1.0)
    )
    obesity_qol_disutility = glp1_obesity_qol_disutility(profile.bmi_category)
    annual_weight_qol_gain = obesity_qol_disutility * excess_bmi_reversal_fraction
    annual_glycemic_qol_gain = 0.0015 * diabetes_signal + 0.0007 * prediabetes_signal
    lean_mass_penalty_rate = (
        0.006 if profile.activity_level in {"active", "moderate"} else 0.010
    )
    annual_lean_mass_penalty = durable_weight_loss_fraction * lean_mass_penalty_rate
    annual_off_label_penalty = 0.001 if profile.bmi_category == "normal" else 0.0
    net_qol_annual = (
        annual_weight_qol_gain
        + annual_glycemic_qol_gain
        - annual_lean_mass_penalty
        - annual_off_label_penalty
    )

    if profile.bmi_category == "normal":
        cv_transport = 0.0
    else:
        cv_transport = clamp(
            0.12
            + 0.35 * cardiometabolic_signal
            + 0.15 * diabetes_signal
            + 0.10 * float(profile.bmi_category in {"obese", "severely_obese"})
            + 0.08 * float(profile.age >= 50),
            0.0,
            0.85,
        )
        if profile.age < 45 and diabetes_signal == 0.0:
            cv_transport *= 0.55

    adiposity_signal = clamp((bmi - 25.0) / 10.0, 0.0, 1.0)
    weight_loss_signal = clamp(durable_weight_loss_fraction / 0.10, 0.0, 1.0)
    return {
        "bmi_midpoint": bmi,
        "a1c": a1c,
        "glucose": glucose,
        "cardio_need": cardio_need,
        "diabetes_signal": diabetes_signal,
        "prediabetes_signal": prediabetes_signal,
        "cardiometabolic_signal": cardiometabolic_signal,
        "durable_weight_loss_fraction": durable_weight_loss_fraction,
        "excess_bmi_reversal_fraction": excess_bmi_reversal_fraction,
        "annual_weight_qol_gain": annual_weight_qol_gain,
        "annual_glycemic_qol_gain": annual_glycemic_qol_gain,
        "annual_lean_mass_penalty": annual_lean_mass_penalty,
        "annual_off_label_penalty": annual_off_label_penalty,
        "net_qol_annual": net_qol_annual,
        "cv_transport": cv_transport,
        "sleep_relief_signal": adiposity_signal * weight_loss_signal,
    }


def _effect_probability(profile: Profile) -> float:
    chance = profile.expected_hypertension
    if chance is not None:
        return chance
    return hypertension_prevalence_prior(
        profile.age, profile.sex, untreated=profile.taking_bp_medication is False
    )["probability"]


def build_glp1_phenotype_model(
    baseline: dict[str, Any],
    person: RiskFactorPerson,
) -> dict[str, Any]:
    """Phenotype-conditioned GLP-1 model for chronic semaglutide therapy.

    An unknown hypertension status takes the average of the effects under each
    status. The need score has a cap, so the effects of an average status would be
    other numbers. The hazard is averaged on the log scale, which the transport
    multiplies.
    """
    profile = person.profile
    if profile.bmi_midpoint is None:
        raise ValueError("semaglutide's effects need a known weight")
    p = _effect_probability(profile)
    yes, no = (
        _glp1_effects(person, has_hypertension=status) for status in (True, False)
    )
    effects = {
        key: value if value == no[key] else p * value + (1.0 - p) * no[key]
        for key, value in yes.items()
    }
    observed_hr = profile_adjusted_observed_hr(
        GLP1_ALL_CAUSE_PROXY_HR, effects["cv_transport"]
    )
    sleep_breathing_burden = float(
        baseline.get("derived", {})
        .get("sleep_component_burdens", {})
        .get("breathing", 0.0)
    )
    sleep_relief_signal = effects["sleep_relief_signal"]
    sleep_component_relief = {
        "breathing": round(0.18 * sleep_relief_signal, 4),
        "daytime": round(0.06 * sleep_relief_signal, 4),
        "quality": round(0.04 * sleep_relief_signal, 4),
    }
    if sleep_breathing_burden <= 0:
        sleep_component_relief = {key: 0.0 for key in sleep_component_relief}

    return {
        "bmi_category": profile.bmi_category,
        **{key: effects[key] for key in ("bmi_midpoint", "a1c", "glucose")},
        "cardio_need": round(effects["cardio_need"], 4),
        "diabetes_signal": round(effects["diabetes_signal"], 4),
        "prediabetes_signal": round(effects["prediabetes_signal"], 4),
        "cardiometabolic_signal": round(effects["cardiometabolic_signal"], 4),
        "durable_weight_loss_fraction": round(
            effects["durable_weight_loss_fraction"], 4
        ),
        "excess_bmi_reversal_fraction": round(
            effects["excess_bmi_reversal_fraction"], 4
        ),
        "annual_weight_qol_gain": round(effects["annual_weight_qol_gain"], 6),
        "annual_glycemic_qol_gain": round(effects["annual_glycemic_qol_gain"], 6),
        "annual_lean_mass_penalty": round(effects["annual_lean_mass_penalty"], 6),
        "annual_off_label_penalty": round(effects["annual_off_label_penalty"], 6),
        "net_qol_annual": round(effects["net_qol_annual"], 6),
        "cv_transport": round(effects["cv_transport"], 4),
        "observed_hr": round(observed_hr, 6),
        "all_cause_proxy_hr_source": GLP1_ALL_CAUSE_PROXY_HR,
        "sleep_component_relief": sleep_component_relief,
    }


def build_semaglutide_spec(
    baseline: dict[str, Any],
    person: RiskFactorPerson,
) -> StackSpec:
    model = build_glp1_phenotype_model(baseline, person)
    is_weight_indicated = person.profile.bmi_category != "normal"
    prior_key = (
        SEMAGLUTIDE_WEIGHT_INDICATED_PRIOR_KEY
        if is_weight_indicated
        else SEMAGLUTIDE_NOT_WEIGHT_INDICATED_PRIOR_KEY
    )
    conf_alpha, conf_beta = _protocol_confounding_prior_values(prior_key)
    glycemic_gain = float(model["annual_glycemic_qol_gain"])
    normal_weight_note = (
        "Your BMI is in the normal range, so there is no weight or cardiovascular "
        "benefit to carry over, and a small off-label lean-mass/appetite loss is "
        "charged. "
        + (
            f"Diabetes or raised blood sugar gives a glycemic gain of {glycemic_gain:.4f} "
            "QALY/year before the evidence guard."
            if glycemic_gain > 0
            else "No diabetes or raised blood sugar is on record, so there is no glycemic gain."
        )
    )
    phenotype_note = (
        normal_weight_note
        if not is_weight_indicated
        else (
            f"Modeled durable weight loss of "
            f"{model['durable_weight_loss_fraction']:.1%}, recovering "
            f"{model['excess_bmi_reversal_fraction']:.0%} of excess-BMI function burden."
        )
    )
    return StackSpec(
        "semaglutide",
        person=person,
        observed_hr=float(model["observed_hr"]),
        log_sd=0.10,
        conf_alpha=conf_alpha,
        conf_beta=conf_beta,
        qol_annual=float(model["annual_weight_qol_gain"]) + glycemic_gain,
        qol_penalty_annual=float(model["annual_lean_mass_penalty"])
        + float(model["annual_off_label_penalty"]),
        qol_years=10,
        low_qaly=-0.12,
        high_qaly=0.16 if is_weight_indicated else 0.01,
        personalization=(
            "GLP-1 model now keys off BMI category, glycemia, hypertension, age, "
            f"and lipid/metabolic signal. {phenotype_note}"
        ),
        rationale=(
            "Semaglutide is modeled as chronic obesity/metabolic therapy, not a generic "
            "longevity peptide: STEP weight loss and HRQoL effects feed a function/QOL "
            "overlay, SELECT informs only a transported hard-outcome proxy, and GI plus "
            "biliary/pancreatic harms still apply."
        ),
        sources=GLP1_SOURCES,
        general_qol_utility_weight_ids=WEIGHT_RELATED_FUNCTION_QOL,
        general_qol_lineage_note=(
            "Weight-loss utility is mapped to function and sleep-residual fallback weights; "
            "the model stores explicit phenotype components in assumptions.model_details."
        ),
        sleep_component_relief={
            key: float(value)
            for key, value in model["sleep_component_relief"].items()
            if float(value) > 0.0
        },
        apply_profile_effect_rules=False,
        model_details=model,
    )


def apply_joint_fall_pathway(
    spec: StackSpec,
    *,
    age: int,
    activity_level: str,
    joint_multiplier: float,
) -> StackSpec:
    """Add a small age-gated fall/fracture pathway on top of joint-symptom relief.

    The direct evidence for most joint-support supplements is symptom/QOL-oriented.
    This helper adds a much smaller downstream fall/fracture pathway that grows with
    age and lower mobility reserve rather than pretending joint items directly move
    hard outcomes at all ages.
    """
    resolved = resolve_stack_spec(spec)
    base_qol_annual = max(resolved.qol_annual, 0.0)
    if base_qol_annual <= 0:
        return spec

    # Mobility/fall-related quality spillovers can start to matter modestly from
    # midlife onward, but fracture-mediated mortality should turn on later.
    qol_age_gate = clamp((age - 35.0) / 30.0, 0.0, 1.0)
    mortality_age_gate = clamp((age - 55.0) / 20.0, 0.0, 1.0)
    if qol_age_gate <= 0 and mortality_age_gate <= 0:
        return spec

    activity_modifier = {
        "sedentary": 1.05,
        "light": 1.0,
        "active": 0.85,
    }.get(activity_level, 1.0)
    fall_susceptibility = clamp(
        (0.20 + 0.80 * joint_multiplier) * activity_modifier, 0.0, 1.0
    )
    qol_fall_pathway = qol_age_gate * fall_susceptibility
    mortality_fall_pathway = mortality_age_gate * fall_susceptibility

    # Small indirect QoL effect via mobility confidence / fewer minor falls.
    indirect_qol_annual = base_qol_annual * 0.25 * qol_fall_pathway

    # Tiny mortality signal via fracture prevention; this should stay much smaller
    # than the direct symptom/QOL channel, especially in younger adults.
    mortality_scale = min(base_qol_annual / 0.0008, 2.0)
    fall_mortality_log_reduction = 0.01 * mortality_fall_pathway * mortality_scale
    adjusted_hr = math.exp(
        math.log(resolved.observed_hr) - fall_mortality_log_reduction
    )

    return replace(
        spec,
        observed_hr=adjusted_hr,
        qol_annual=base_qol_annual + indirect_qol_annual,
        rationale=(
            resolved.rationale
            + " A much smaller downstream fall/fracture pathway is included with age gating."
        ),
        personalization=(
            resolved.personalization
            + " Any fall/fracture benefit is modeled as much smaller and grows mainly with age."
        ),
    )


def discount_factor(years: float, rate: float = QALY_DISCOUNT_RATE) -> float:
    """Present-value multiplier for an annual QOL stream.

    ``qol_years`` enters through ``StackSpec`` resolution as a float, even when
    the author wrote integer literals. Handle fractional durations by adding
    the pro-rated final year at the next discount period.
    """
    if years <= 0:
        return 0.0
    full_years = int(math.floor(years))
    remainder = years - full_years
    total = sum((1.0 / ((1.0 + rate) ** t)) for t in range(full_years))
    if remainder:
        total += remainder / ((1.0 + rate) ** full_years)
    return total


def modeled_total_cost(
    annual_cost: float | None,
    years: float,
    rate: float = COST_DISCOUNT_RATE,
) -> float:
    """Discounted cost over the same modeled duration as QOL effects."""
    if annual_cost is None:
        return 0.0
    return float(annual_cost) * discount_factor(years, rate)


def cost_per_qaly(total_cost: float, total_qaly: float) -> float | None:
    if total_cost <= 0 or total_qaly <= 0:
        return None
    return total_cost / total_qaly


def is_sticker_perspective(insurance: InsuranceContext) -> bool:
    """True when the plan leaves the price of every catalog item at sticker.

    That is so when a covered claim costs the full sticker, when every claim is
    denied, and when the plan pays only for what no catalog item is.
    """
    return all(
        insurance.patient_cost(1.0, item.access_profile) == 1.0
        for item in CATALOG.values()
    )


def item_annual_costs(
    item_id: str,
    sticker: float | None,
    insurance: InsuranceContext,
) -> tuple[float | None, float | None]:
    """Return ``(sticker, patient)`` annual cost for one protocol item.

    ``sticker`` is the catalog's cash retail price. ``patient`` is the expected
    out-of-pocket price under ``insurance`` for the item's ``AccessProfile``.
    When coverage changes nothing the authored sticker value is returned as
    the patient cost unchanged, so a run at cash prices prints it as authored.
    """
    if sticker is None:
        return None, None
    patient = insurance.patient_cost(float(sticker), CATALOG[item_id].access_profile)
    if patient == float(sticker):
        return sticker, sticker
    return sticker, patient


def cost_perspective_payload(insurance: InsuranceContext) -> dict[str, Any]:
    """Describe whose costs the $/QALY figures count.

    A plan's rates are listed only when they lower a price.
    """
    sticker = is_sticker_perspective(insurance)
    rates = {
        "cost_share": float(insurance.cost_share),
        "denial_rate": dict(insurance.denial_rate),
    }
    return {
        "insurance_context": insurance.name,
        "perspective": "sticker" if sticker else "patient_out_of_pocket",
        **({} if sticker else rates),
        "note": (
            "Every price is cash retail: no insurance plan lowers one. A price the "
            'tables mark as "about" is an estimate.'
            if sticker
            else (
                "Prescriptions, medical equipment and devices with a coverage estimate in "
                "the catalog are priced at what the person is expected to pay under this "
                "plan. Everything else, some prescriptions included, stays at the cash "
                'price. A price the tables mark as "about" is an estimate. '
                "Insurance moves who pays, not what the item costs: under a health-sector "
                "or societal perspective the cash price is still the cost."
            )
        ),
    }


def reference_case_payload() -> dict[str, Any]:
    """Reference-case assumptions and current-protocol compliance metadata."""
    discounting_matches_reference_case = (
        abs(QALY_DISCOUNT_RATE - DEFAULT_REFERENCE_CASE.health_discount_rate) < 1e-12
        and abs(COST_DISCOUNT_RATE - DEFAULT_REFERENCE_CASE.cost_discount_rate) < 1e-12
    )
    return {
        "base": DEFAULT_REFERENCE_CASE.to_dict(),
        "discount_sensitivity_rates": list(REFERENCE_CASE_SENSITIVITY_RATES),
        "utility_source_priority": [
            {
                "instrument": instrument,
                "status": utility_reference_case_status(instrument),
            }
            for instrument in DEFAULT_REFERENCE_CASE.utility_preference_order
        ],
        "current_protocol_model": {
            "health_discount_rate": QALY_DISCOUNT_RATE,
            "cost_discount_rate": COST_DISCOUNT_RATE,
            "discounting_matches_reference_case": discounting_matches_reference_case,
            "is_formal_reference_case": False,
            "reference_case_alignment": (
                "reference_case_discounting_with_fallback_utility_lineage"
                if discounting_matches_reference_case
                else "fallback_utility_lineage_only"
            ),
            "gap": (
                "The current personal protocol model now uses reference-case discounting. Sleep, "
                "sexual-function, hair, GI, musculoskeletal, vision, stress, and functional QOL "
                "overlays carry explicit utility lineage; rows without a defensible mapped utility "
                "source get no generic QOL overlay. Some symptom overlays and direct harms still "
                "use disability-weight fallback lineage rather than preferred EQ-5D/SF-6D/HUI "
                "sources, so the output is reference-case aligned, not a formal reference-case "
                "cost-utility analysis."
            ),
        },
    }


def profile_adjusted_observed_hr(observed_hr: float, multiplier: float) -> float:
    """Apply catalog profile/genetic transport rules to a resolved HR."""
    if observed_hr <= 0:
        raise ValueError(f"Observed HR must be positive, got {observed_hr}")
    if math.isclose(multiplier, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return observed_hr
    return float(math.exp(math.log(observed_hr) * multiplier))


def expected_profile_effect(entry: CatalogEntry, profile: Profile) -> float:
    """The entry's effect multiplier, averaged when the hypertension status is unknown.

    It multiplies the log of the hazard ratio, so this averages the effect on that
    scale. That is right for an item with no other factor or limit that depends on
    the status. The tests check every item's simulated hazard.
    """
    p = _effect_probability(profile)
    if profile.has_hypertension is not None:
        return entry.profile_effect_multiplier(profile)
    yes, no = (
        entry.profile_effect_multiplier(profile.with_hypertension(status))
        for status in (True, False)
    )
    return p * yes + (1.0 - p) * no


def profile_payload(profile: Profile) -> dict[str, Any]:
    """Serialize profile fields without leaking derived genetic details."""
    payload = asdict(replace(profile, genetic_profile=None))
    for private_key in ("systolic_bp", "non_hdl", "egfr", "has_vascular_disease"):
        payload[private_key] = None
    genetic_profile = getattr(profile, "genetic_profile", None)
    if genetic_profile is None:
        payload["genetic_profile"] = None
    else:
        payload["genetic_profile"] = {
            "available": True,
            "phenotype_count": len(getattr(genetic_profile, "phenotypes", {})),
            "actionable_finding_count": len(
                getattr(genetic_profile, "actionable_findings", []),
            ),
            "chip_version": getattr(genetic_profile, "chip_version", None),
        }
    return payload


def matching_genetic_rule_rationales(
    entry: CatalogEntry,
    profile: Profile,
) -> list[str]:
    genetic_profile = getattr(profile, "genetic_profile", None)
    if genetic_profile is None:
        return []
    rationales = []
    for rule in entry.genetic_effect_rules:
        if rule.matches(genetic_profile):
            rationales.append(rule.rationale)
    return rationales


REFERENCE_CASE_READY_UTILITY_STATUSES = {"reference_case", "acceptable_mapped"}
UTILITY_LINEAGE_STATUSES = REFERENCE_CASE_READY_UTILITY_STATUSES | {
    "fallback",
    "non_reference_case",
}


def utility_weight_lineage_payload(
    weight_ids: tuple[str, ...],
    *,
    note: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Serialize named utility weights with reference-case status attached."""
    lineage: dict[str, dict[str, Any]] = {}
    for weight_id in weight_ids:
        weight = get_public_health_utility_weight(weight_id)
        payload = weight.to_dict()
        if note:
            payload["lineage_note"] = note
        lineage[weight_id] = payload
    return lineage


def general_qol_utility_lineage(
    resolved: ResolvedStackSpec,
) -> dict[str, dict[str, Any]]:
    """Return public-health utility lineage for a hand-estimated general-QOL overlay."""
    lineage = utility_weight_lineage_payload(
        resolved.general_qol_utility_weight_ids,
        note=resolved.general_qol_lineage_note,
    )
    for payload in lineage.values():
        utility_decrement = float(payload["utility_decrement"])
        payload["annual_utility_overlay"] = round(resolved.qol_annual, 6)
        payload["overlay_fraction_of_utility_decrement"] = (
            None
            if utility_decrement <= 0
            else round(abs(resolved.qol_annual) / utility_decrement, 6)
        )
    return lineage


def distribution_payload(distribution: Distribution | None) -> dict[str, Any] | None:
    """Serialize an Optiqal distribution without relying on a dataclass round-trip."""
    if distribution is None:
        return None
    return {
        "type": distribution.type,
        "params": dict(distribution.params),
    }


def direct_harm_utility_lineage(item_id: str) -> dict[str, dict[str, Any]]:
    """Return explicit utility lineage for catalog direct-harm QALY penalties."""
    catalog_entry = CATALOG[item_id]
    return harm_utility_lineage_payload(catalog_entry.harm_effects)


def triggered_interaction_rules(
    item_id: str,
    active_interaction_tags: tuple[str, ...] = (),
) -> list[InteractionRule]:
    """The item's share of each rule it helps to set off beside these tags."""
    entry = CATALOG[item_id]
    return item_interaction_rules(
        entry.interaction_rules, entry.interaction_tags, active_interaction_tags
    )


def harm_utility_lineage_payload(
    harm_sources: list[Any],
) -> dict[str, dict[str, Any]]:
    """Return explicit utility lineage for direct harms or interaction rules."""
    lineage: dict[str, dict[str, Any]] = {}
    for harm in harm_sources:
        weight_ids = HARM_UTILITY_WEIGHT_IDS.get(harm.id, ())
        note = (
            "This weight anchors the size of the loss; the catalog sets that size "
            "and any event probability."
            if getattr(harm, "relative_risk", None) is None
            else "This weight is the most that a year with the condition loses. The loss "
            "is drawn from zero up to it: a registered judgment."
            if harm.chronic_annual_qaly_loss.type == "uniform"
            else "This weight is the yearly loss with the condition; the catalog "
            "sets the extra risk and the baseline incidence."
        )
        lineage[harm.id] = {
            "id": harm.id,
            "description": harm.description,
            "source": harm.source,
            "annual_qaly_loss": distribution_payload(harm.annual_qaly_loss),
            "event_probability": distribution_payload(harm.event_probability),
            "event_qaly_loss": distribution_payload(harm.event_qaly_loss),
            "max_events": harm.max_events,
            "relative_risk": distribution_payload(getattr(harm, "relative_risk", None)),
            "chronic_annual_qaly_loss": distribution_payload(
                getattr(harm, "chronic_annual_qaly_loss", None)
            ),
            "baseline_incidence_source": getattr(
                getattr(harm, "baseline_incidence", None), "source", None
            ),
            "utility_lineage": utility_weight_lineage_payload(weight_ids, note=note),
        }
    return lineage


def item_harm_utility_lineage(
    item_id: str,
    active_interaction_tags: tuple[str, ...] = (),
    own_harms: Iterable[HarmEffect] = (),
) -> dict[str, dict[str, Any]]:
    """Return direct plus triggered interaction harm lineage for an item.

    ``own_harms`` are the harms that only its spec has.
    """
    catalog_entry = CATALOG[item_id]
    harms: list[Any] = [*catalog_entry.harm_effects, *own_harms]
    harms.extend(triggered_interaction_rules(item_id, active_interaction_tags))
    return harm_utility_lineage_payload(harms)


def flatten_direct_harm_utility_lineage(
    direct_harm_lineage: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Flatten nested harm utility sources for component-status summarization."""
    flattened: dict[str, dict[str, Any]] = {}
    for harm_id, harm_payload in direct_harm_lineage.items():
        for weight_id, source in harm_payload.get("utility_lineage", {}).items():
            flattened[f"{harm_id}:{weight_id}"] = source
    return flattened


def utility_lineage_component_status(
    lineage: dict[str, dict[str, Any]],
    *,
    empty_status: str,
) -> str:
    """Summarize reference-case status across one component's utility sources."""
    statuses = {str(source.get("reference_case_status")) for source in lineage.values()}
    if not statuses:
        return empty_status
    if not statuses <= UTILITY_LINEAGE_STATUSES:
        return "needs_preference_based_utility_validation"
    if "non_reference_case" in statuses:
        return "non_reference_case"
    if "fallback" in statuses:
        return "fallback"
    if "acceptable_mapped" in statuses:
        return "acceptable_mapped"
    return "reference_case"


def qaly_lineage_payload(
    *,
    resolved: ResolvedStackSpec,
    mortality_qaly: float,
    direct_harm_qaly: float,
    general_qol_qaly: float,
    sleep_qol_qaly: float,
    heart_attack_qaly: float = 0.0,
    direct_harm_lineage: dict[str, dict[str, Any]] | None = None,
    sleep_lineage: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Describe whether each QALY component is reference-case ready."""
    issues: list[str] = []
    general_lineage = general_qol_utility_lineage(resolved)
    general_status = utility_lineage_component_status(
        general_lineage,
        empty_status="needs_preference_based_utility_source",
    )
    direct_lineage = direct_harm_lineage or {}
    direct_weight_lineage = flatten_direct_harm_utility_lineage(direct_lineage)
    # One harm's source doesn't make up for another harm that has none.
    harm_without_source = any(
        not harm.get("utility_lineage") for harm in direct_lineage.values()
    )
    direct_status = (
        "needs_utility_lineage"
        if harm_without_source
        else utility_lineage_component_status(
            direct_weight_lineage,
            empty_status="needs_utility_lineage",
        )
    )
    if abs(general_qol_qaly) > 1e-12:
        if not general_lineage:
            issues.append("general_qol_needs_preference_based_utility_source")
        elif general_status == "needs_preference_based_utility_validation":
            issues.append("general_qol_needs_preference_based_utility_validation")
        elif general_status == "fallback":
            issues.append("general_qol_uses_fallback_disability_weights")
        elif general_status == "non_reference_case":
            issues.append("general_qol_uses_non_reference_case_utility")
    if abs(sleep_qol_qaly) > 1e-12:
        sleep_status = utility_lineage_component_status(
            sleep_lineage or {},
            empty_status="needs_preference_based_utility_validation",
        )
        if sleep_status == "needs_preference_based_utility_validation":
            issues.append("sleep_qol_needs_mapped_preference_based_utility_validation")
        elif sleep_status == "fallback":
            issues.append("sleep_qol_uses_fallback_disability_weights")
        elif sleep_status == "non_reference_case":
            issues.append("sleep_qol_uses_non_reference_case_utility")
    if abs(direct_harm_qaly) > 1e-12:
        if not direct_lineage or harm_without_source:
            issues.append("direct_harm_needs_event_probability_and_utility_lineage")
        elif direct_status in {
            "needs_utility_lineage",
            "needs_preference_based_utility_validation",
        }:
            issues.append("direct_harm_needs_event_probability_and_utility_validation")
        elif direct_status == "fallback":
            issues.append("direct_harm_uses_fallback_disability_weights")
        elif direct_status == "non_reference_case":
            issues.append("direct_harm_uses_non_reference_case_utility")

    needs_lineage = any("needs_" in issue for issue in issues)
    uses_fallback = any("uses_fallback" in issue for issue in issues)
    uses_non_reference = any("uses_non_reference" in issue for issue in issues)

    return {
        "overall_reference_case_status": (
            "needs_utility_lineage"
            if needs_lineage
            else "non_reference_case_utility_lineage"
            if uses_non_reference
            else "fallback_utility_lineage"
            if uses_fallback
            else "reference_case_ready"
        ),
        "issues": issues,
        "components": {
            "mortality": {
                "qaly": round(mortality_qaly, 6),
                "method": "life_table_simulation",
                "reference_case_status": "reference_case_ready",
            },
            "heart_attacks": {
                "qaly": round(heart_attack_qaly, 6),
                "method": "non_fatal_heart_attacks_from_ldl_and_blood_pressure",
                "reference_case_status": (
                    "not_applicable"
                    if abs(heart_attack_qaly) <= 1e-12
                    else get_public_health_utility_weight(
                        HEART_ATTACK_UTILITY_WEIGHT_ID
                    ).reference_case_status
                ),
            },
            "direct_harm": {
                "qaly": round(direct_harm_qaly, 6),
                "method": "harm_model_expected_loss",
                "reference_case_status": (
                    "not_applicable"
                    if abs(direct_harm_qaly) <= 1e-12
                    else direct_status
                ),
                "utility_lineage": direct_lineage,
            },
            "general_qol": {
                "qaly": round(general_qol_qaly, 6),
                "annual_utility": round(
                    resolved.qol_annual - resolved.qol_penalty_annual, 6
                ),
                "annual_utility_penalty": round(resolved.qol_penalty_annual, 6),
                "method": "annual_utility_overlay",
                "reference_case_status": (
                    "not_applicable"
                    if abs(general_qol_qaly) <= 1e-12
                    else general_status
                ),
                "utility_lineage": general_lineage,
            },
            "sleep_qol": {
                "qaly": round(sleep_qol_qaly, 6),
                "method": "sleep_burden_component_mapping",
                "reference_case_status": (
                    "not_applicable"
                    if abs(sleep_qol_qaly) <= 1e-12
                    else utility_lineage_component_status(
                        sleep_lineage or {},
                        empty_status="needs_preference_based_utility_validation",
                    )
                ),
                "utility_lineage": sleep_lineage or {},
            },
        },
    }


def status_for_category(category: str) -> str:
    return {
        "rx_current": "taking",
        "rx_candidate": "considering",
        "supplement_current": "taking",
        "supplement_bought": "testing",
        "supplement_candidate": "watching",
        "sleep_current": "taking",
        "sleep_candidate": "watching",
    }.get(category, "watching")


def is_actionable_item(item: dict[str, Any]) -> bool:
    return str(item.get("status", "")) in ACTIONABLE_STATUSES


def current_stack_interaction_tags(
    protocol_items: list[dict[str, Any]],
    *,
    exclude_item_id: str | None = None,
) -> tuple[str, ...]:
    """Return active interaction tags from the current stack, optionally excluding one item."""
    tags: list[str] = []
    for item in protocol_items:
        item_id = str(item.get("id", ""))
        if item_id == exclude_item_id:
            continue
        if str(item.get("status", "")) not in CURRENT_STACK_STATUSES:
            continue
        catalog_entry = CATALOG.get(item_id)
        if catalog_entry is None:
            continue
        tags.extend(catalog_entry.interaction_tags)
    return tuple(tags)


def qol_uncertainty_relative_sd(evidence_quality: str | None) -> float:
    return QOL_UNCERTAINTY_RELATIVE_SD_BY_EVIDENCE.get(
        str(evidence_quality or "").lower(),
        DEFAULT_QOL_UNCERTAINTY_RELATIVE_SD,
    )


def sample_qol_component_draws(
    mean_qaly: float,
    *,
    item_id: str,
    component: str,
    evidence_quality: str | None,
    n_simulations: int | None = None,
) -> np.ndarray:
    """Sample QOL overlay uncertainty while preserving the authored mean."""
    n_simulations = N_SIMULATIONS if n_simulations is None else n_simulations
    if abs(mean_qaly) <= 1e-12:
        return np.zeros(n_simulations)
    relative_sd = qol_uncertainty_relative_sd(evidence_quality)
    rng = np.random.default_rng(stable_random_seed(item_id, component, "qol"))
    draws = rng.normal(
        loc=mean_qaly,
        scale=abs(mean_qaly) * relative_sd,
        size=n_simulations,
    )
    return draws + (mean_qaly - float(np.mean(draws)))


def _evidence_scaled_draws(
    mean_qaly: float,
    *,
    item_id: str,
    component: str,
    evidence_quality: str | None,
    evidence: QolEvidence | None,
    n_simulations: int | None = None,
) -> np.ndarray:
    """QoL draws around an evidence-guarded mean, with transport-prior spread.

    ``mean_qaly`` is the already-guarded mean. When an evidence annotation is
    present, the transport prior's Beta draws add the structural (placebo /
    transport) uncertainty on top of the effect-size noise; draws are then
    recentered so the reported mean stays the deterministic guarded value.
    """
    n_simulations = N_SIMULATIONS if n_simulations is None else n_simulations
    base = sample_qol_component_draws(
        mean_qaly,
        item_id=item_id,
        component=component,
        evidence_quality=evidence_quality,
        n_simulations=n_simulations,
    )
    if evidence is None or abs(mean_qaly) <= 1e-12:
        return base
    prior = evidence.transport_prior
    theta = prior.sample(
        n_simulations,
        stable_random_seed(item_id, component, "transport"),
    )
    draws = base * (theta / prior.mean)
    return draws + (mean_qaly - float(np.mean(draws)))


def _standardize_draws(draws: np.ndarray) -> np.ndarray:
    """Return zero-mean, unit-SD draws when possible."""
    standardized = np.asarray(draws, dtype=float)
    sd = float(np.std(standardized))
    if sd <= 1e-12:
        return np.zeros_like(standardized)
    return (standardized - float(np.mean(standardized))) / sd


def latent_protocol_factor(
    name: str,
    n_simulations: int | None = None,
) -> np.ndarray:
    """Stable latent-world factor used to pair protocol-state counterfactuals."""
    n_simulations = N_SIMULATIONS if n_simulations is None else n_simulations
    rng = np.random.default_rng(stable_random_seed("protocol_latent", name))
    return _standardize_draws(rng.normal(size=n_simulations))


def _combined_latent_mechanism_factor(
    item_id: str,
    entry: CatalogEntry,
    n_simulations: int | None = None,
) -> np.ndarray | None:
    n_simulations = N_SIMULATIONS if n_simulations is None else n_simulations
    tags = [f"benefit:{tag}" for tag in sorted(set(entry.benefit_tags))]
    tags.extend(f"interaction:{tag}" for tag in sorted(set(entry.interaction_tags)))
    if not tags:
        return None
    factors = [latent_protocol_factor(tag, n_simulations) for tag in tags]
    return _standardize_draws(np.sum(factors, axis=0) / math.sqrt(len(factors)))


def latent_protocol_item_score(
    item_id: str,
    entry: CatalogEntry | None = None,
    n_simulations: int | None = None,
) -> np.ndarray:
    """Return the latent-world ordering score for one protocol item.

    Higher scores represent worlds where this item is a better personal fit.
    The score is intentionally shared across related items through global,
    mechanism, and category factors, with item-specific residual variation.
    """
    n_simulations = N_SIMULATIONS if n_simulations is None else n_simulations
    entry = entry or CATALOG[item_id]
    weighted_components: list[tuple[float, np.ndarray]] = [
        (
            LATENT_GLOBAL_SCORE_WEIGHT,
            latent_protocol_factor("global_fit", n_simulations),
        ),
        (
            LATENT_CATEGORY_SCORE_WEIGHT,
            latent_protocol_factor(
                f"category:{public_display_category(entry)}",
                n_simulations,
            ),
        ),
    ]
    mechanism_factor = _combined_latent_mechanism_factor(item_id, entry, n_simulations)
    if mechanism_factor is not None:
        weighted_components.append((LATENT_MECHANISM_SCORE_WEIGHT, mechanism_factor))

    shared_weight_sq = sum(weight * weight for weight, _ in weighted_components)
    max_weight_sq = LATENT_MAX_SHARED_SCORE_WEIGHT**2
    if shared_weight_sq > max_weight_sq:
        scale = math.sqrt(max_weight_sq / shared_weight_sq)
        weighted_components = [
            (weight * scale, component) for weight, component in weighted_components
        ]
        shared_weight_sq = max_weight_sq

    residual_weight = math.sqrt(max(0.0, 1.0 - shared_weight_sq))
    residual = latent_protocol_factor(f"item:{item_id}:residual", n_simulations)
    score = residual_weight * residual
    for weight, component in weighted_components:
        score += weight * component
    return _standardize_draws(score)


def rank_preserving_latent_draws(
    draws: np.ndarray,
    score: np.ndarray,
) -> np.ndarray:
    """Reorder item draws by latent-world score without changing the marginal."""
    draws = np.asarray(draws, dtype=float)
    if draws.size != score.size:
        raise ValueError(
            f"draw/score size mismatch: {draws.size} draws vs {score.size} scores",
        )
    if draws.size == 0 or float(np.std(draws)) <= 1e-12:
        return draws.copy()
    order = np.argsort(score, kind="mergesort")
    sorted_draws = np.sort(draws)
    reordered = np.empty_like(draws)
    reordered[order] = sorted_draws
    return reordered


def in_latent_order_beside_shared_parts(
    item_id: str, draws: QalyDraws, hypertension: float | None = None
) -> QalyDraws:
    """The draws of an item that shares parts with others, paired with the other items'.

    A shared part keeps the order of its simulations, whoever takes the item and whatever
    is taken with it: what a gain through LDL or pressure, an effect on deaths or a dose
    band is in a simulation goes by its own random numbers, and not by the item. The
    item's score orders the rest, as it orders all of any other item. One order moves
    everything in the rest, so a harm stays the size it was drawn with. The estimate
    itself is made of these draws, and nothing orders them again.
    """
    own = draws.own()
    score = latent_protocol_item_score(item_id)
    net = own.net()
    simulation = np.empty(len(net), dtype=int)
    groups = [np.arange(len(net))]
    if hypertension is not None and 0 < hypertension < 1:
        # A loss depends on how long this person lives. Keep it beside a
        # gain calculated with the same pressure status.
        high = _hypertension_draws(hypertension, len(net))
        groups = [np.flatnonzero(high), np.flatnonzero(~high)]
    for group in groups:
        position = group[np.argsort(score[group], kind="mergesort")]
        simulation[position] = group[np.argsort(net[group], kind="mergesort")]
    own = own.each(lambda part: part[simulation])
    return replace(draws, rest=own.rest, starting_charge=own.starting_charge)


def _is_in_order(estimate: Mapping[str, Any]) -> bool:
    """Whether the estimate's draws were paired when it was made. No mode changes that."""
    return "_qaly_draws" in estimate and estimate["_qaly_draws"].has_shared_parts


def latent_protocol_item_draws(
    item_id: str,
    estimate: dict[str, Any],
    *,
    legacy_entry: CatalogEntry | None = None,
) -> np.ndarray:
    """Pair draws, keeping the restored legacy tag ordering in its own cache.

    Kept draws can't be changed, and are used again only for the draws and the order they
    were made from. An item that shares parts with others was put in its order when it was
    estimated (``in_latent_order_beside_shared_parts``). That one order holds in either
    mode.
    """
    if _is_in_order(estimate):
        return estimate["_total_draws"].view()
    # Synthetic callers may supply already-paired arrays without standalone
    # draws. Preserve their existing contract in either overlap mode.
    if "_total_draws" not in estimate and "_latent_total_draws" in estimate:
        return estimate["_latent_total_draws"]
    cache_key = (
        "_legacy_latent_total_draws"
        if legacy_entry is not None
        else "_latent_total_draws"
    )
    # A later sensitivity may restore legacy sedation tags after an earlier
    # legacy-overlap evaluation; it needs a new latent ordering.
    order = legacy_entry and (
        public_display_category(legacy_entry),
        tuple(sorted(set(legacy_entry.benefit_tags))),
        tuple(sorted(set(legacy_entry.interaction_tags))),
    )
    source = estimate["_total_draws"]
    kept_source, kept_order = estimate.get(f"{cache_key}_made_from", (None, None))
    if kept_source is not source or kept_order != order:
        score = latent_protocol_item_score(item_id, entry=legacy_entry)
        estimate[cache_key] = immutable_draws(
            rank_preserving_latent_draws(source, score)
        )
        estimate[f"{cache_key}_made_from"] = (source, order)
    return estimate[cache_key].view()


def item_draws_in_state(
    item_id: str,
    estimate: dict[str, Any],
    *,
    legacy_entry: CatalogEntry | None = None,
) -> np.ndarray:
    """What an item brings to a state by itself.

    The parts that it shares with others aren't in that. A state counts those once for all
    its items (``ProtocolInteractionEvaluator.shared_draws``).
    """
    if _is_in_order(estimate):
        return estimate["_qaly_draws"].own().net()
    return latent_protocol_item_draws(item_id, estimate, legacy_entry=legacy_entry)


def _listed_protocol_entries(path: Path) -> dict[str, dict[str, Any]]:
    """The status and times of day the protocol file gives, by item id.

    A JSON parser's error holds a copy of the whole file, so it is not passed on.
    """
    try:
        data = json.loads(path.read_text())
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ValueError("the protocol file must be one JSON object")
    return {
        item["id"]: {k: item[k] for k in ("status", "time_of_day") if k in item}
        for item in data.get("supplements", [])
    }


# What these do hangs on the person's weight. They are left out if it isn't known.
ITEMS_THAT_NEED_THE_WEIGHT = frozenset({"semaglutide"})


def _can_be_valued(item_id: str, profile: Profile) -> bool:
    return profile.bmi_category is not None or (
        item_id not in ITEMS_THAT_NEED_THE_WEIGHT
    )


def listed_item_ids(context: ProtocolContext) -> set[str]:
    """The items that the protocol file names; none if there is no file."""
    path = context.protocol_json
    return set(_listed_protocol_entries(path)) if path.exists() else set()


def _listed_times_of_day(item_id: str, value: Any) -> str | None:
    """``value`` rewritten from the fixed list, so no other character is kept."""
    if value is None:
        return None
    times = (
        [part.strip() for part in value.split(",")] if isinstance(value, str) else []
    )
    if not times or any(part not in PROTOCOL_TIMES_OF_DAY for part in times):
        raise ValueError(
            f"{item_id}: the protocol file's time_of_day must be one or more of "
            + ", ".join(PROTOCOL_TIMES_OF_DAY)
        )
    return ", ".join(times)


def load_protocol_items(context: ProtocolContext | None = None) -> list[dict[str, Any]]:
    """Every catalog item, with the status and times of day the protocol file gives.

    Both are published, so each must be on a fixed list. An item without a status
    takes its category's, and an entry for an item not in the catalog is ignored.
    Nothing else in the file is kept, so no other text in it can reach the output.
    An error about a status or a time names the item but does not repeat the value,
    because errors get logged. An item that needs a weight that isn't known is left out.
    """
    context = resolve_protocol_context(context)
    path = context.protocol_json
    listed = _listed_protocol_entries(path) if path.exists() else {}

    items = []
    for entry in CATALOG.values():
        if not _can_be_valued(entry.id, context.profile):
            continue
        prior = listed.get(entry.id, {})
        status = prior.get("status", status_for_category(entry.category))
        if status not in PROTOCOL_STATUSES:
            raise ValueError(
                f"{entry.id}: the protocol file's status must be one of "
                + ", ".join(PROTOCOL_STATUSES)
            )
        items.append(
            {
                "id": entry.id,
                "name": entry.name,
                "status": status,
                "category": entry.category,
                "display_category": public_display_category(entry),
                "annual_cost": entry.annual_cost,
                "time_of_day": _listed_times_of_day(entry.id, prior.get("time_of_day")),
            }
        )
    return items


def cost_effectiveness_sort_key(item: dict[str, Any]) -> tuple[float, float]:
    """Sort positive-QALY items by practical cost effectiveness.

    Free beneficial behavior changes are treated as dominant and sorted ahead
    of paid items; paid items sort by modeled dollars per QALY.
    """
    if item["total_qaly"] <= 0:
        return (math.inf, math.inf)
    if item.get("shared_product"):
        # Priced with its product, in the add/drop table, not on its own.
        return (math.inf, -item["total_qaly"])
    if item["modeled_total_cost"] <= 0:
        return (-1.0, -item["total_qaly"])
    cost_per = item["cost_per_qaly"]
    if cost_per is None:
        return (math.inf, math.inf)
    return (float(cost_per), -item["total_qaly"])


def ranking_projection(item: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "id",
        "name",
        "status",
        "category",
        "display_category",
        "annual_cost",
        "sticker_annual_cost",
        "patient_annual_cost",
        "modeled_total_cost",
        "shared_product",
        "price_is_estimate",
        "cost_per_qaly",
        "total_qaly",
        "days",
        "p_benefit",
        "p_harm",
    )
    return {field: item.get(field) for field in fields}


def build_decision_rankings(
    estimates: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    actionable = [item for item in estimates if is_actionable_item(item)]
    positive_actionable = [item for item in actionable if item["total_qaly"] > 0]
    paid_positive_actionable = [
        item for item in positive_actionable if item["modeled_total_cost"] > 0
    ]
    supplement_candidates = [
        item for item in positive_actionable if item["display_category"] == "supplement"
    ]
    free_positive_actionable = [
        item
        for item in positive_actionable
        if item["modeled_total_cost"] <= 0 and not item.get("shared_product")
    ]
    negative_actionable = [item for item in actionable if item["total_qaly"] < 0]

    return {
        "actionable_by_total_qaly": [
            ranking_projection(item)
            for item in sorted(
                positive_actionable,
                key=lambda item: item["total_qaly"],
                reverse=True,
            )[:15]
        ],
        "actionable_by_cost_per_qaly": [
            ranking_projection(item)
            for item in sorted(
                paid_positive_actionable, key=cost_effectiveness_sort_key
            )[:15]
        ],
        "supplement_candidates_by_cost_per_qaly": [
            ranking_projection(item)
            for item in sorted(supplement_candidates, key=cost_effectiveness_sort_key)[
                :15
            ]
        ],
        "free_positive_actions": [
            ranking_projection(item)
            for item in sorted(
                free_positive_actionable,
                key=lambda item: item["total_qaly"],
                reverse=True,
            )[:10]
        ],
        "negative_actionable": [
            ranking_projection(item)
            for item in sorted(
                negative_actionable, key=lambda item: item["total_qaly"]
            )[:15]
        ],
    }


def _payload_number(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    return value


def sleep_study_payload(study: SleepStudyResult | None) -> dict[str, Any]:
    """JSON view of the home sleep study the baseline was updated with, if any.

    A pooled record also lists its dates, its per-night records and its total
    sleep hours, so the per-night values stay visible next to the pooled ones.
    """
    if study is None:
        return {}
    payload: dict[str, Any] = {
        "date": study.study_date,
        # The model asks only whether it was a home test.
        "type": "home" if study.study_type.lower() == "home" else "other",
        "rei": _payload_number(study.rei),
        "mean_spo2": _payload_number(study.mean_spo2),
        "nadir_spo2": _payload_number(study.nadir_spo2),
        "obstructive_apneas": study.obstructive_apneas,
        "hypopneas": study.hypopneas,
        "supine_fraction": _payload_number(study.supine_fraction),
        "supine_rei": _payload_number(study.supine_rei),
        "used_nasal_steroid": study.used_nasal_steroid,
        "used_nasal_strips": study.used_nasal_strips,
    }
    if study.nights:
        payload.update(
            {
                "pooled": True,
                "n_nights": len(study.nights),
                "dates": [night.study_date for night in study.nights],
                "total_sleep_hours": _payload_number(study.total_sleep_hours),
                "central_apneas": study.central_apneas,
                "mixed_apneas": study.mixed_apneas,
                "nights": [
                    sleep_study_payload(night)
                    | {"total_sleep_hours": _payload_number(night.total_sleep_hours)}
                    for night in study.nights
                ],
            }
        )
    return payload


def _format_study_date(value: str) -> str:
    parsed = date.fromisoformat(value)
    return f"{parsed:%B} {parsed.day}, {parsed.year}"


def sleep_study_subject(sleep_study: dict[str, Any], *, dated: bool) -> str:
    """Subject phrase such as "Your March 25, 2026 home study" (or pooled)."""
    dates = [value for value in sleep_study.get("dates") or [] if value]
    if len(dates) > 1:
        if not dated:
            return "Your pooled home studies"
        return (
            "Your pooled home studies ("
            + ", ".join(_format_study_date(value) for value in dates[:-1])
            + f" and {_format_study_date(dates[-1])})"
        )
    single = sleep_study.get("date")
    if dated and single:
        return f"Your {_format_study_date(single)} home study"
    return "Your home study"


def _shown_rei(sleep_study: dict[str, Any]) -> float:
    """Respiratory events an hour, as printed, so that the words fit the number."""
    return round(float(sleep_study["rei"]), 1)


def _format_rei(sleep_study: dict[str, Any]) -> str:
    """How severe the study's sleep apnea is, by its respiratory events an hour."""
    rei = _shown_rei(sleep_study)
    severity = next(
        (
            name
            for top, name in ((5, "no"), (15, "mild"), (30, "moderate"))
            if rei < top
        ),
        "severe",
    )
    return f"{severity} OSA (REI {rei:.1f}/hr)"


def _sleep_value_basis(airway_probability: float) -> str:
    """What the value of a sleep apnea treatment goes by when there is a study."""
    return (
        "The modeled value goes by a sleep burden from the study and any wearable "
        f"data, and by an upper-airway probability of {airway_probability}."
    )


def pap_personalization(sleep_study: dict[str, Any], airway_probability: float) -> str:
    if sleep_study.get("rei") is None:
        return (
            "No home sleep study is on record, and the modeled upper-airway "
            f"probability is {airway_probability}."
        )
    return (
        f"{sleep_study_subject(sleep_study, dated=True)} showed {_format_rei(sleep_study)}. "
        f"{_sleep_value_basis(airway_probability)}"
    )


def oral_appliance_personalization(
    sleep_study: dict[str, Any], airway_probability: float
) -> str:
    if sleep_study.get("rei") is None:
        return "No home sleep study is on record, so this is a backup to PAP."
    found = (
        f"{sleep_study_subject(sleep_study, dated=False)} showed "
        f"{_format_rei(sleep_study)}"
    )
    if _shown_rei(sleep_study) < 5:
        return (
            f"{found}, so it shows little for an oral appliance to treat. "
            f"{_sleep_value_basis(airway_probability)}"
        )
    if _shown_rei(sleep_study) >= 30:
        return f"{found}, and in the severe range PAP comes first."
    return f"{found}, so a custom oral appliance is a concrete option without PAP."


# Hypertension prevalence, US adults, NHANES August 2021-August 2023.
# Source: NCHS Data Brief No. 511, https://www.cdc.gov/nchs/products/databriefs/db511.htm
# Hypertension = SBP >= 130 mm Hg or DBP >= 80 mm Hg or taking BP medication.
# Men: 18-39 30.0% (26.2-34.1), 40-59 55.9% (50.6-61.1), 60+ 72.7% (68.8-76.4).
# Women: 18-39 16.4% (12.6-21.0), 40-59 49.0% (45.8-52.3), 60+ 70.6% (67.2-73.8).
# Rows are (min age, max age or None, prevalence). The brief covers adults; a
# profile under 18 takes the 18-39 band.
NCHS_DB511_HYPERTENSION_PREVALENCE: dict[
    str, tuple[tuple[int, int | None, float], ...]
] = {
    "male": ((18, 39, 0.300), (40, 59, 0.559), (60, None, 0.727)),
    "female": ((18, 39, 0.164), (40, 59, 0.490), (60, None, 0.706)),
}
# Hypertension treatment: share of adults WITH hypertension taking prescribed
# BP medication, same brief and survey ("Data table for Figure 3").
# Men: 18-39 10.1% (5.1-17.4), 40-59 46.3% (40.9-51.8), 60+ 67.4% (61.9-72.6).
# Women: 18-39 21.4% (15.2-28.7), 40-59 48.0% (41.7-54.4), 60+ 70.5% (66.7-74.1).
NCHS_DB511_HYPERTENSION_TREATMENT: dict[
    str, tuple[tuple[int, int | None, float], ...]
] = {
    "male": ((18, 39, 0.101), (40, 59, 0.463), (60, None, 0.674)),
    "female": ((18, 39, 0.214), (40, 59, 0.480), (60, None, 0.705)),
}
# Hypertension control: share of adults WITH hypertension whose readings are
# under 130/80, same brief ("Data table for Figure 4"). By the brief's definition
# every one of them takes BP medication.
# Men: 18-39 3.1% (0.9-7.4), 40-59 13.6% (9.7-18.3), 60+ 32.4% (26.6-38.6).
# Women: 18-39 7.2% (2.7-15.1), 40-59 23.2% (18.8-28.0), 60+ 26.4% (22.6-30.5).
# The brief marks both 18-39 figures as below NCHS's standard for reliability.
NCHS_DB511_HYPERTENSION_CONTROL: dict[
    str, tuple[tuple[int, int | None, float], ...]
] = {
    "male": ((18, 39, 0.031), (40, 59, 0.136), (60, None, 0.324)),
    "female": ((18, 39, 0.072), (40, 59, 0.232), (60, None, 0.264)),
}
NCHS_DB511_URL = "https://www.cdc.gov/nchs/products/databriefs/db511.htm"
# Same definition as the prior, so a measured status and the prior agree.
HYPERTENSION_SYSTOLIC_THRESHOLD = 130.0
HYPERTENSION_DIASTOLIC_THRESHOLD = 80.0
# health.db ``metrics`` keys accepted as blood pressure readings (mmHg).
BP_SYSTOLIC_KEYS = (
    "bp_systolic",
    "blood_pressure_systolic",
    "systolic_bp",
    "systolic",
)
BP_DIASTOLIC_KEYS = (
    "bp_diastolic",
    "blood_pressure_diastolic",
    "diastolic_bp",
    "diastolic",
)
# Judgment: a reading outside these is not an adult's blood pressure in mmHg. It
# is a slip, or another unit with the unit left out (120/80 mmHg is 16/11 kPa).
BP_SYSTOLIC_RANGE = (60.0, 300.0)
BP_DIASTOLIC_RANGE = (30.0, 200.0)
# Judgment: classify on the readings of the last year. Each day's readings are
# averaged first, then the days, so a day with many cuff readings counts once. A
# component (systolic or diastolic) is usable only with readings on at least two
# days. Either usable component at or above its threshold is high; normal needs
# both usable and below; anything else leaves the readings undecided.
BP_WINDOW_DAYS = 365
BP_MIN_READING_DAYS = 2
# Judgment: usual alcohol intake is the mean over the logged days of the last 90,
# if there are at least two weeks of them. Unlogged days are unknown, not zero, so
# a few entries, which are likely to be the days with drinks, say little.
ALCOHOL_WINDOW_DAYS = 90
ALCOHOL_MIN_LOGGED_DAYS = 14
# Judgment: more drinks than this in one entry are a typing error.
ALCOHOL_MAX_DRINKS_PER_ENTRY = 100.0


def _age_band(
    bands: tuple[tuple[int, int | None, float], ...], age: int
) -> tuple[int, int | None, float]:
    chosen = bands[0]
    for band in bands:
        if age >= band[0]:
            chosen = band
    return chosen


def hypertension_prevalence_prior(
    age: int, sex: str, *, untreated: bool = False, normal_readings: bool = False
) -> dict[str, Any]:
    """NCHS Data Brief 511 hypertension prevalence for an age and sex.

    Give at most one thing that is known about the person: that they take no BP
    medication (``untreated``), or that their readings are normal. The brief
    defines hypertension as high readings or medication, so everyone without it is
    untreated with normal readings, and with s the share of hypertensive adults who
    look like this person, P(hypertension | looks like this) = p s / (p s + 1 - p).
    Both together leave no hypertension under that definition.
    """
    if untreated and normal_readings:
        raise ValueError("no BP medication and normal readings settle the status")
    low, high, prevalence = _age_band(NCHS_DB511_HYPERTENSION_PREVALENCE[sex], age)
    prior = {
        "probability": prevalence,
        "sex": sex,
        "age_band": f"{low}+" if high is None else f"{low}-{high}",
        "definition": "SBP >= 130 or DBP >= 80 mm Hg, or taking BP medication",
        "conditioned_on": None,
        "source": NCHS_DB511_URL,
    }
    if untreated:
        share = 1.0 - _age_band(NCHS_DB511_HYPERTENSION_TREATMENT[sex], age)[2]
        known = "taking no BP medication"
    elif normal_readings:
        share = _age_band(NCHS_DB511_HYPERTENSION_CONTROL[sex], age)[2]
        known = "normal readings"
    else:
        return prior
    return {
        **prior,
        "probability": prevalence * share / (prevalence * share + 1.0 - prevalence),
        "population_probability": prevalence,
        "share_of_hypertensives": share,
        "conditioned_on": known,
    }


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        is not None
    )


def _window_start(as_of: str | None, days: int) -> str:
    """First ISO date of the ``days`` ending at ``as_of``; no date, no limit."""
    if as_of is None:
        return ""
    return (date.fromisoformat(as_of[:10]) - timedelta(days=days - 1)).isoformat()


def _log_day(value: Any) -> str | None:
    """A log entry's day as an ISO date, or None when its date can't be read."""
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


def _log_number(value: Any, low: float, high: float) -> float | None:
    """A logged number from ``low`` to ``high``, or None. No error repeats it."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if low <= number <= high else None


_UNIT_MARKS = str.maketrans("", "", "[]()/._-")


def _bp_reading(row: sqlite3.Row) -> float | None:
    """A reading in mmHg or with no unit, in the range of an adult's blood pressure."""
    unit = "" if row["unit"] is None else "".join(str(row["unit"]).lower().split())
    if unit and unit.translate(_UNIT_MARKS) != "mmhg":
        return None
    systolic = row["key"] in BP_SYSTOLIC_KEYS
    return _log_number(
        row["value"], *(BP_SYSTOLIC_RANGE if systolic else BP_DIASTOLIC_RANGE)
    )


def read_blood_pressure(conn: sqlite3.Connection, as_of: str | None) -> dict[str, Any]:
    """Mean BP over the year of ``metrics`` readings up to ``as_of``, if any.

    ``as_of`` is the run's last sleep night; newer readings count too. Means are of
    daily means and are not rounded (classification uses them as is).
    ``n_unusable`` counts the readings left out: those whose date can't be read, and
    those of the window that ``_bp_reading`` turns down, one without a value included.
    """
    empty = {
        "n_days": 0,
        "n_systolic_days": 0,
        "n_diastolic_days": 0,
        "n_unusable": 0,
        "mean_systolic": None,
        "mean_diastolic": None,
        "first_date": None,
        "last_date": None,
        "source": "metrics",
    }
    if not _table_exists(conn, "metrics"):
        return {**empty, "source": "no metrics table"}
    keys = BP_SYSTOLIC_KEYS + BP_DIASTOLIC_KEYS
    placeholders = ", ".join("?" for _ in keys)
    rows = conn.execute(
        f"SELECT date, LOWER(key) AS key, value, unit FROM metrics "
        f"WHERE LOWER(key) IN ({placeholders})",
        keys,
    ).fetchall()
    first = _window_start(as_of, BP_WINDOW_DAYS)
    window, unusable = [], 0
    for row in rows:
        day, value = _log_day(row["date"]), _bp_reading(row)
        if day is not None and day < first:
            continue
        if day is None or value is None:
            unusable += 1
        else:
            window.append((day, row["key"], value))
    if not window:
        return {**empty, "n_unusable": unusable}

    def daily_means(keys: tuple[str, ...]) -> list[float]:
        by_day: dict[str, list[float]] = {}
        for day, key, value in window:
            if key in keys:
                by_day.setdefault(day, []).append(value)
        return [sum(values) / len(values) for values in by_day.values()]

    systolic = daily_means(BP_SYSTOLIC_KEYS)
    diastolic = daily_means(BP_DIASTOLIC_KEYS)
    days = {day for day, _, _ in window}
    return {
        "n_days": len(days),
        "n_systolic_days": len(systolic),
        "n_diastolic_days": len(diastolic),
        "n_unusable": unusable,
        "mean_systolic": None if not systolic else sum(systolic) / len(systolic),
        "mean_diastolic": None if not diastolic else sum(diastolic) / len(diastolic),
        "first_date": min(days),
        "last_date": max(days),
        "source": "metrics",
    }


def read_alcohol_intake(conn: sqlite3.Connection, as_of: str | None) -> dict[str, Any]:
    """Mean drinks/week over the logged days of the 90 up to ``as_of``, if any.

    Days after ``as_of`` count too, and ``n_unusable`` counts the entries left out, as
    for blood pressure. A row with the number of drinks left empty is not an entry.
    Entries of one day are added up.
    """
    empty = {
        "n_days": 0,
        "n_unusable": 0,
        "drinks_per_week": None,
        "source": "nutrition.alcohol_drinks",
    }
    if not _table_exists(conn, "nutrition"):
        return {**empty, "source": "no nutrition table"}
    columns = {row[1] for row in conn.execute("PRAGMA table_info(nutrition)")}
    if "alcohol_drinks" not in columns:
        return {**empty, "source": "no nutrition.alcohol_drinks column"}
    first = _window_start(as_of, ALCOHOL_WINDOW_DAYS)
    by_day: dict[str, float] = {}
    unusable = 0
    for row in conn.execute(
        "SELECT date, alcohol_drinks FROM nutrition WHERE alcohol_drinks IS NOT NULL"
    ):
        day = _log_day(row["date"])
        drinks = _log_number(row["alcohol_drinks"], 0.0, ALCOHOL_MAX_DRINKS_PER_ENTRY)
        if day is not None and day < first:
            continue
        if day is None or drinks is None:
            unusable += 1
        else:
            by_day[day] = by_day.get(day, 0.0) + drinks
    if not by_day:
        return {**empty, "n_unusable": unusable}
    return {
        "n_days": len(by_day),
        "n_unusable": unusable,
        "drinks_per_week": sum(by_day.values()) / len(by_day) * 7.0,
        "source": "nutrition.alcohol_drinks",
    }


def _published_bp_readings(
    blood_pressure: dict[str, Any], publish_readings: bool
) -> dict[str, Any]:
    """The readings block for the payload: counts always; means and dates
    only when ``publish_readings`` is set."""
    block = {
        "n_days": int(blood_pressure.get("n_days") or 0),
        "n_systolic_days": int(blood_pressure.get("n_systolic_days") or 0),
        "n_diastolic_days": int(blood_pressure.get("n_diastolic_days") or 0),
        "n_unusable": int(blood_pressure.get("n_unusable") or 0),
        "window_days": BP_WINDOW_DAYS,
        "source": blood_pressure.get("source"),
        "published": bool(publish_readings),
    }
    if publish_readings:
        for key in ("mean_systolic", "mean_diastolic"):
            value = blood_pressure.get(key)
            block[key] = None if value is None else round(float(value), 1)
        block["first_date"] = blood_pressure.get("first_date")
        block["last_date"] = blood_pressure.get("last_date")
    return block


def classify_blood_pressure(blood_pressure: dict[str, Any]) -> bool | None:
    """High readings (True), normal ones (False) or undecided (None).

    A component counts only with readings on ``BP_MIN_READING_DAYS`` days.
    Either usable component at or above its threshold is high (130/80, as in the
    NCHS 511 / ACC-AHA definition of hypertension); normal needs both usable and
    below threshold.
    """

    def usable(days_key: str, mean_key: str) -> float | None:
        mean = blood_pressure.get(mean_key)
        if mean is None or int(blood_pressure.get(days_key) or 0) < BP_MIN_READING_DAYS:
            return None
        return float(mean)

    sbp = usable("n_systolic_days", "mean_systolic")
    dbp = usable("n_diastolic_days", "mean_diastolic")
    if (sbp is not None and sbp >= HYPERTENSION_SYSTOLIC_THRESHOLD) or (
        dbp is not None and dbp >= HYPERTENSION_DIASTOLIC_THRESHOLD
    ):
        return True
    if sbp is not None and dbp is not None:
        return False
    return None


BpMedicationSource = Literal["profile", "self_report"]


def resolve_bp_medication(
    profile: Profile,
    routine: SelfReportedRoutine | None = None,
) -> tuple[bool | None, BpMedicationSource | None]:
    """Whether the person takes BP medication, and where that answer came from.

    A value set on the profile itself (not ``None``) wins; otherwise the
    declared self-report's ``taking_bp_medication``; otherwise unknown
    (``(None, None)``). Every reader of the medication flag on the ground-up
    path goes through this one helper, so they all see the same value.
    """
    if profile.taking_bp_medication is not None:
        return profile.taking_bp_medication, "profile"
    if routine is not None and routine.taking_bp_medication is not None:
        return routine.taking_bp_medication, "self_report"
    return None, None


def _first_status_answer(
    *sources: tuple[bool | None, float | None],
) -> tuple[bool | None, float | None]:
    """The first (diagnosed, probability) pair that says anything."""
    for diagnosed, probability in sources:
        if diagnosed is not None or probability is not None:
            return diagnosed, probability
    return None, None


def _routine_probability(routine: SelfReportedRoutine | None) -> float | None:
    return None if routine is None else routine.hypertension_probability


def resolve_hypertension_input(
    profile: Profile,
    blood_pressure: dict[str, Any],
    *,
    publish_readings: bool = False,
    routine: SelfReportedRoutine | None = None,
    stored: dict[str, Any] | None = None,
    recorded: SelfReportedRoutine | None = None,
) -> dict[str, Any]:
    """Prefer today's declarations to the baseline, then readings, then prevalence.

    Normal readings alone leave the question open because medication may explain them.
    """
    stored = stored or {}
    answers = stored.get("answers") or {}
    taking_bp_medication, medication_source = resolve_bp_medication(profile, routine)
    if taking_bp_medication is None:
        taking_bp_medication = stored.get("taking_bp_medication")
        medication_source = stored.get("taking_bp_medication_source")
    if taking_bp_medication is None:
        taking_bp_medication, medication_source = resolve_bp_medication(
            profile, recorded
        )
    diagnosed, probability = _first_status_answer(
        (profile.has_hypertension, profile.hypertension_probability),
        (None, _routine_probability(routine)),
        (answers.get("diagnosed"), answers.get("probability")),
        (None, _routine_probability(recorded)),
    )
    known, chance = pressure_answer(diagnosed, probability, taking_bp_medication)
    # Stored readings are for display. Even an undecided classification stands.
    measured = (
        answers["measured"]
        if "measured" in answers
        else classify_blood_pressure(blood_pressure)
    )
    prior = hypertension_prevalence_prior(
        profile.age,
        profile.sex,
        untreated=taking_bp_medication is False,
        normal_readings=measured is False and taking_bp_medication is None,
    )
    result = {
        "prior": prior,
        "taking_bp_medication": taking_bp_medication,
        "taking_bp_medication_source": medication_source,
        "readings": stored.get("readings")
        or _published_bp_readings(blood_pressure, publish_readings),
        # What was said and measured, kept apart from the status it adds up to:
        # one of them decides the status and hides the others, and a later reader
        # may change that one.
        "answers": {
            "diagnosed": known
            if diagnosed is not None or probability is not None
            else None,
            "probability": chance,
            "measured": measured,
        },
    }

    if taking_bp_medication:
        status = "treated_hypertensive"
    elif known is not None:
        status = "declared_hypertensive" if known else "declared_normotensive"
    elif chance is not None:
        status = "declared_probability"
    elif measured:
        status = "measured_hypertensive"
        known = True
    elif measured is False and taking_bp_medication is False:
        status = "measured_normotensive"
        known = False
    else:
        status = "unknown"
        chance = prior["probability"]
    return {
        **result,
        "status": status,
        "has_hypertension": known,
        "probability": chance,
        "needs_input": known is None,
    }


def resolve_alcohol_input(
    profile: Profile,
    intake: dict[str, Any],
    routine: SelfReportedRoutine | None = None,
) -> dict[str, Any]:
    """Alcohol intake for the ground-up profile; unknown is "needs_input".

    Precedence, as for BP medication: a value a caller set on the profile
    itself; then the declared self-report (``routine``, source
    ``"self_report"``); then ``nutrition.alcohol_drinks`` with at least
    ``ALCOHOL_MIN_LOGGED_DAYS`` logged days; then unknown. A declared 0 is no
    drinking, not unknown.
    """
    logged = {
        "logged_n_days": int(intake.get("n_days") or 0),
        "logged_n_unusable": int(intake.get("n_unusable") or 0),
        "logged_drinks_per_week": intake.get("drinks_per_week"),
        "logged_source": intake.get("source"),
    }
    if profile.alcohol_drinks_per_week is not None:
        return {
            **logged,
            "status": "profile",
            "source": "profile.alcohol_drinks_per_week",
            "drinks_per_week": float(profile.alcohol_drinks_per_week),
            "needs_input": False,
        }
    if routine is not None and routine.alcohol_drinks_per_week is not None:
        return {
            **logged,
            "status": "self_report",
            "source": routine.source,
            "drinks_per_week": float(routine.alcohol_drinks_per_week),
            "needs_input": False,
        }
    if logged["logged_n_days"] >= ALCOHOL_MIN_LOGGED_DAYS:
        return {
            **logged,
            "status": "logged",
            "source": intake.get("source"),
            "drinks_per_week": float(intake["drinks_per_week"]),
            "needs_input": False,
        }
    return {
        **logged,
        "status": "needs_input",
        "source": intake.get("source"),
        "drinks_per_week": None,
        "needs_input": True,
        "declared_input_env": SELF_REPORT_ENV,
    }


def declared_profile(context: ProtocolContext) -> Profile:
    """``context.profile`` without what ``apply_profile_inputs`` wrote to it."""
    if context.profile_resolution is None:
        return context.profile
    if context.profile is not context.profile_resolution.person.profile:
        raise ValueError(
            "this profile was edited after its inputs were resolved, so an answer "
            "that repeats a resolved value would be lost; use update_profile()"
        )
    return context.profile_resolution.declared


def update_profile(context: ProtocolContext, **answers: Any) -> ProtocolContext:
    """``context`` with these profile fields declared, whatever they were before.

    A diagnosis and a hypertension probability answer one question, so giving
    either takes back the other. The result is as declared: run
    ``apply_profile_inputs`` on it to resolve it.
    """
    status = {"has_hypertension": None, "hypertension_probability": None}
    if status.keys() & answers.keys():
        answers = {**status, **answers}
    return replace(
        context,
        profile=replace(declared_profile(context), **answers),
        profile_resolution=None,
    )


def self_report_for(
    baseline: dict[str, Any], context: ProtocolContext | None
) -> SelfReportedRoutine | None:
    """The declared routine, answer by answer.

    The context's answers win; the ones it leaves open come from the routine the
    baseline recorded.
    """
    recorded = self_reported_routine_from_payload(baseline.get("self_reported_routine"))
    declared = None if context is None else context.self_reported_routine
    if declared is None or recorded is None:
        return declared or recorded
    return replace(
        recorded,
        **{
            answer.name: getattr(declared, answer.name)
            for answer in fields(declared)
            if getattr(declared, answer.name) is not None
        },
    )


def hypertension_input_for(
    baseline: dict[str, Any], context: ProtocolContext
) -> dict[str, Any]:
    """The hypertension input for ``context`` on ``baseline``.

    Answer by answer, what the context declares wins, and the baseline supplies
    what the context leaves open: what was measured, or answered when it was
    loaded. The status is then resolved once, as if each question had had only
    its latest answer from the start. The one reader of this input on the
    ground-up path, so a new declaration is never overwritten by an older
    baseline.

    To take an answer back, load the baseline again.
    """
    profile = declared_profile(context)
    stored = (baseline.get("profile_inputs") or {}).get("hypertension") or {}
    return resolve_hypertension_input(
        profile,
        {},
        routine=context.self_reported_routine,
        stored=stored,
        recorded=self_report_for(baseline, None),
    )


def alcohol_input_for(
    baseline: dict[str, Any], context: ProtocolContext
) -> dict[str, Any]:
    """The alcohol input for ``context`` on ``baseline``; see
    :func:`hypertension_input_for`."""
    stored = (baseline.get("profile_inputs") or {}).get("alcohol") or {}
    profile = declared_profile(context)
    routine = context.self_reported_routine
    if (
        profile.alcohol_drinks_per_week is None
        and (routine is None or routine.alcohol_drinks_per_week is None)
        and stored.get("drinks_per_week") is not None
    ):
        return stored
    return resolve_alcohol_input(
        profile,
        {
            "n_days": stored.get("logged_n_days"),
            "n_unusable": stored.get("logged_n_unusable"),
            "drinks_per_week": stored.get("logged_drinks_per_week"),
            "source": stored.get("logged_source"),
        },
        self_report_for(baseline, context),
    )


def _risk_levels(baseline, declared, hypertension, ldl, effects):
    """Undo the effects already in measurements before valuing the items once."""
    labs = baseline.get("labs") or {}
    total = _float_or_none(
        labs.get("Total Cholesterol", baseline.get("_total_cholesterol"))
    )
    hdl = _float_or_none(labs.get("HDL"))
    tg = _float_or_none(labs.get("Triglycerides"))
    measured = _float_or_none(labs.get("LDL"))
    kidney = _float_or_none(labs.get("eGFR"))
    if kidney is not None:
        kidney = limits.bounded(kidney, limits.EGFR)
    sbp = baseline.get("_systolic")
    # A declared level is already without the items. Restore only measured levels.
    if declared.systolic_bp is not None:
        sbp = None
    non_hdl = None
    if declared.non_hdl is None:
        if (total is None or hdl is None) and measured is not None and tg is not None:
            inferred = measured + tg / 5
            if hdl is None:
                # The widest difference between any two permitted measurements.
                non_hdl = limits.bounded(inferred, limits.NON_HDL)
            else:
                total = inferred + hdl
        if total is not None and hdl is not None:
            non_hdl = limits.bounded(total, limits.TOTAL_CHOLESTEROL) - limits.bounded(
                hdl, limits.HDL
            )
    medication = hypertension["taking_bp_medication"]
    known = hypertension["has_hypertension"]
    normal_readings = hypertension["answers"]["measured"] is False
    if medication is None and normal_readings and known is not None:
        medication = known
    if sbp is not None or non_hdl is not None:
        ldl_fall, normal_fall = central_falls(ldl, 0.0, effects)
        if non_hdl is not None:
            non_hdl += ldl - measured if measured is not None else ldl_fall
        if sbp is not None:
            _, high_fall = central_falls(ldl, 1.0, effects)
            measured_bp = limits.bounded(sbp, limits.SYSTOLIC)
            # With normal readings only medication can explain hypertension.
            treated = medication is True or (medication is None and normal_readings)
            normal = measured_bp + normal_fall
            high = measured_bp + high_fall + limits.BP_DRUG_FALL * treated
            if known is None:
                sbp = PressureByStatus(normal, high, treated)
            else:
                sbp = high if known else normal
    if declared.systolic_bp is not None:
        sbp = declared.systolic_bp
        if (
            known is None
            and medication is None
            and normal_readings
            and not isinstance(sbp, PressureByStatus)
        ):
            sbp = PressureByStatus(sbp, sbp, True)
    return dict(
        systolic_bp=sbp,
        taking_bp_medication=medication,
        egfr=kidney if declared.egfr is None else declared.egfr,
        non_hdl=declared.non_hdl if non_hdl is None else non_hdl,
    )


def apply_profile_inputs(
    context: ProtocolContext,
    baseline: dict[str, Any],
) -> ProtocolContext:
    """Resolve the declarations, measurements and items in use together."""
    declared = declared_profile(context)
    hypertension = hypertension_input_for(baseline, context)
    alcohol = alcohol_input_for(baseline, context)
    labs = baseline.get("labs") or {}
    measured = _float_or_none(labs.get("LDL"))
    in_use = tuple(active_state_item_ids(load_protocol_items(context)))
    effects = [RISK_FACTOR_EFFECTS[i] for i in in_use if i in RISK_FACTOR_EFFECTS]
    # Only this person's measured LDL reflects the items they take.
    ldl = (
        REFERENCE_LABS["LDL"]
        if measured is None
        else ldl_without_items(measured, effects)
    )
    levels = _risk_levels(baseline, declared, hypertension, ldl, effects)
    profile = ProtocolProfile(
        **{
            **vars(declared),
            **levels,
            "has_hypertension": hypertension["has_hypertension"],
            "hypertension_probability": hypertension["probability"],
            "alcohol_drinks_per_week": alcohol["drinks_per_week"],
        }
    )
    person = RiskFactorPerson(
        ldl,
        profile,
        measured,
        in_use,
        hba1c=_float_or_none(labs.get("HbA1c")),
        glucose=_float_or_none(labs.get("Glucose")),
        triglycerides=_float_or_none(labs.get("Triglycerides")),
        creatinine=_float_or_none(labs.get("Creatinine")),
        vitamin_d=_float_or_none(labs.get("Vitamin D")),
    )
    resolution = ProfileResolution(declared, person, hypertension["status"])
    if resolution == context.profile_resolution:
        return context
    return replace(context, profile=profile, profile_resolution=resolution)


def resolved_context(
    context: ProtocolContext | None, baseline: dict[str, Any]
) -> ProtocolContext:
    """Recheck the measurements and current items even when the profile looks unchanged."""
    return apply_profile_inputs(resolve_protocol_context(context), baseline)


def needs_input_flags(
    baseline: dict[str, Any], profile: Profile | None = None
) -> list[str]:
    """Profile inputs the model had to assume: not on record, or not read."""
    inputs = baseline.get("profile_inputs") or {}
    flags = []
    # A later declaration can settle an answer missing when the logs were read.
    if (inputs.get("hypertension") or {}).get("needs_input") and (
        profile is None or profile.has_hypertension is None
    ):
        flags.append("blood_pressure")
    if (inputs.get("alcohol") or {}).get("needs_input") and (
        profile is None or profile.alcohol_drinks_per_week is None
    ):
        flags.append("alcohol_intake")
    habits = (baseline.get("exercise_doses") or {}).get("needs_input") or []
    flags.extend(f"{habit}_routine" for habit in habits)
    if (baseline.get("exercise_90d") or {}).get("volume_known") is False:
        flags.append("workout_log")
    if missing_lipid_labs(baseline["labs"]):
        flags.append("lipid_labs")
    # Unknown stands for the share of his peers who have it, at a much higher risk.
    if profile is not None and profile.has_vascular_disease is None:
        flags.append("heart_disease_history")
    return flags


def _round_or_none(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def sleep_duration_uncertainty_payload(
    measured_duration: MeasuredDuration,
    *,
    measured_sd: float | None,
    calibrated_sd: float | None,
    construct_sd: float | None,
) -> dict[str, Any]:
    """Each named part of the uncertainty in habitual sleep duration.

    Measured-scale parts (devices, sampling) pass through the
    self-report mapping on the calibrated scale, where the offset's standard
    error adds in quadrature. ``total_sd_h`` adds the threshold SD: it is the SD
    of the gap between habitual duration and the threshold that the burden
    averages over.
    """
    measured = measured_duration.hours
    offset = offset_sd = None
    if measured is not None:
        offset = self_report_offset_hours(measured)
        offset_sd = self_report_offset_sd_hours(measured)
    total = None
    if construct_sd is not None:
        total = float(np.hypot(construct_sd, DURATION_THRESHOLD_SD_H))
    return {
        "devices": list(measured_duration.devices),
        "device_sd_h": round(measured_duration.device_sd_h, 4),
        "sampling_sd_h": round(measured_duration.sampling_sd_h, 4),
        "measured_sd_h": _round_or_none(measured_sd),
        "self_report_offset_h": _round_or_none(offset),
        "self_report_offset_sd_h": _round_or_none(offset_sd),
        "calibrated_self_report_sd_h": _round_or_none(calibrated_sd),
        "construct_sd_h": _round_or_none(construct_sd),
        "threshold_sd_h": round(DURATION_THRESHOLD_SD_H, 4),
        "total_sd_h": _round_or_none(total),
    }


def lab_number(marker: str, value: Any) -> float | None:
    """A lab as a number from zero up. It is published, so anything else is an error.

    The error doesn't repeat what stands there, because errors get logged.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"the latest {marker} in the health database is no number")
    if number < 0:
        raise ValueError(f"the latest {marker} in the health database is below zero")
    return number


def lab_date(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        # Without the first error, which repeats the text.
        raise ValueError(
            "the latest lab date in the health database is no date"
        ) from None


def load_baseline(context: ProtocolContext | None = None) -> dict[str, Any]:
    context = resolve_protocol_context(context)
    conn = sqlite3.connect(f"file:{context.health_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    # SQLite's own error for text that isn't UTF-8 repeats the text.
    conn.text_factory = lambda raw: raw.decode(errors="replace")

    anchor_date = conn.execute("SELECT MAX(date) FROM sleep_nights").fetchone()[0]
    sleep, sleep_months = month_averages(
        conn, anchor_date, SLEEP_MONTHS, SLEEP_READINGS
    )
    training, _ = month_averages(conn, anchor_date, TRAINING_MONTHS, TRAINING_READINGS)
    window_end = last_full_month_end(conn, anchor_date)
    target_markers = [
        "LDL",
        "HDL",
        "Triglycerides",
        "HbA1c",
        "Glucose",
        "Vitamin D",
        "TSH",
        "eGFR",
        "Creatinine",
    ]
    labs = {}
    lab_days = []
    listed = set(target_markers)
    if context.read_private_logs:
        target_markers.append("Total Cholesterol")
    for marker in target_markers:
        row = conn.execute(
            """
            SELECT value, date
            FROM bloodwork
            WHERE marker = ? AND value IS NOT NULL
            ORDER BY date DESC
            LIMIT 1
            """,
            (marker,),
        ).fetchone()
        labs[marker] = lab_number(marker, row["value"]) if row else None
        if marker in listed and row and row["date"] is not None:
            lab_days.append(lab_date(row["date"]))
    latest_lab_date = max(lab_days, default=None)
    # Which physical product supplies each tracked item. Several catalog items
    # share one capsule or powder, so they cannot be dropped independently —
    # see co_packaged_item_ids(). Optional: CI fixtures carry only the tables
    # the model needs to simulate, and the catalog's own bundle ids cover most
    # of this mapping anyway.
    has_product_mappings = bool(
        conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'catalog_product_mappings'"
        ).fetchone()
    )
    # A row for an item outside the catalog changes nothing, so it isn't kept: the
    # baseline goes into the output file.
    supplying_products = (
        {
            str(row["catalog_id"]): str(row["product_name"])
            for row in conn.execute(
                "SELECT catalog_id, product_name FROM catalog_product_mappings "
                "WHERE product_name IS NOT NULL ORDER BY catalog_id, product_name"
            )
            if str(row["catalog_id"]) in CATALOG
        }
        if has_product_mappings
        else {}
    )
    if not context.read_private_logs:
        # A published run keeps to the items of the public file.
        listed = listed_item_ids(context)
        supplying_products = public_product_names(
            {key: name for key, name in supplying_products.items() if key in listed}
        )
    if context.read_private_logs:
        exercise_baseline = ex.load_exercise_baseline(
            conn, anchor_date, context.self_reported_routine
        )
        blood_pressure = read_blood_pressure(conn, anchor_date)
        alcohol_intake = read_alcohol_intake(conn, anchor_date)
    else:
        exercise_baseline = ex.unknown_exercise_baseline(NOT_READ)
        blood_pressure = {"n_days": 0, "source": NOT_READ}
        alcohol_intake = {"n_days": 0, "source": NOT_READ}
    conn.close()
    profile_inputs = {
        "hypertension": resolve_hypertension_input(
            declared_profile(context),
            blood_pressure,
            publish_readings=(
                context.publish_bp_readings and context.read_private_logs
            ),
            routine=context.self_reported_routine,
        ),
        "alcohol": resolve_alcohol_input(
            declared_profile(context), alcohol_intake, context.self_reported_routine
        ),
    }

    measured_duration = combine_devices(sleep, sleep_months)
    measured_sleep = measured_duration.hours
    calibrated_sleep = duration_for_construct(measured_sleep, "calibrated_self_report")
    combined_sleep = duration_for_construct(measured_sleep, context.duration_construct)
    measured_sleep_sd = duration_sd_for_construct(
        measured_sleep, measured_duration.sd_h, "measured"
    )
    calibrated_sleep_sd = duration_sd_for_construct(
        measured_sleep, measured_duration.sd_h, "calibrated_self_report"
    )
    combined_sleep_sd = (
        measured_sleep_sd
        if context.duration_construct == "measured"
        else calibrated_sleep_sd
    )
    # No dated airway intervention is modeled. Rolling pre/post windows cannot
    # identify a treatment effect; keep this zero until a dated analysis exists.
    airway_response_signal = 0.0
    sleep_metrics = SleepMetrics(
        duration_hours=combined_sleep,
        duration_sd_hours=combined_sleep_sd,
        recovery_score=sleep["whoop_recovery"],
        sleep_quality_score=sleep["eight_quality"],
        waso_min=sleep["eight_waso"],
        routine_score=sleep["eight_routine"],
        social_jetlag_min=sleep["eight_social_jetlag"],
        latency_min=sleep["eight_latency"],
        spo2=sleep["whoop_spo2"],
        snore_pct=sleep["eight_snore_pct"],
        airway_response_signal=airway_response_signal,
    )
    wearable_sleep_estimate = estimate_sleep_burden(
        sleep_metrics,
        breathing_mortality_gate_override=context.breathing_mortality_gate_override,
    )
    sleep_estimate = apply_sleep_study(
        wearable_sleep_estimate,
        context.home_sleep_study,
        breathing_mortality_gate_override=context.breathing_mortality_gate_override,
    )
    measured_duration_burden = duration_burden(measured_sleep, measured_sleep_sd)
    calibrated_duration_burden = duration_burden(calibrated_sleep, calibrated_sleep_sd)
    sleep_need = clamp(
        0.55 * sleep_estimate.component_burdens["duration"]
        + 0.30 * sleep_estimate.component_burdens["daytime"]
        + 0.15 * sleep_estimate.component_burdens["continuity"],
        0.0,
        1.0,
    )
    recovery_gap = sleep_estimate.component_burdens["daytime"]
    sleep_quality_gap = sleep_estimate.component_burdens["quality"]
    waso_gap = sleep_estimate.component_burdens["continuity"]
    sleep_burden_annual_qaly = sleep_estimate.annual_qaly_loss
    high_strain_share = float(training["high_strain_share"] or 0.0)
    very_high_strain_share = float(training["very_high_strain_share"] or 0.0)
    avg_rhr, avg_hrv = training["avg_rhr"], training["avg_hrv"]
    structured_intensity_headroom = clamp(
        1.0
        - (
            0.30 * clamp(high_strain_share / 0.35, 0.0, 1.0)
            + 0.70 * clamp(very_high_strain_share / 0.08, 0.0, 1.0)
        ),
        0.2,
        1.0,
    )
    # A reading with no average adds nothing, as if it showed no fitness.
    fitness_signal = 0.0
    if avg_rhr is not None:
        fitness_signal += 0.5 * clamp((50.0 - avg_rhr) / 15.0, 0.0, 1.0)
    if avg_hrv is not None:
        fitness_signal += 0.5 * clamp((avg_hrv - 80.0) / 60.0, 0.0, 1.0)
    hiit_headroom = clamp(
        structured_intensity_headroom * (1.0 - 0.35 * fitness_signal), 0.15, 1.0
    )
    strength_dose = ex.resolve_strength_dose(
        context.self_reported_routine, exercise_baseline
    )
    interval_dose = ex.resolve_interval_dose(
        context.self_reported_routine, exercise_baseline
    )
    baseline = {
        "window_end_date": window_end,
        "sleep_3_months": sleep,
        "training_6_months": training,
        "_systolic": blood_pressure.get("mean_systolic")
        if blood_pressure.get("n_systolic_days", 0) >= BP_MIN_READING_DAYS
        else None,
        "_total_cholesterol": labs.get("Total Cholesterol"),
        "exercise_90d": exercise_baseline.payload(),
        "self_reported_routine": None
        if context.self_reported_routine is None
        else context.self_reported_routine.payload(),
        "exercise_doses": {
            "strength": strength_dose.payload(),
            "intervals": interval_dose.payload(),
            "needs_input": [
                dose.habit for dose in (strength_dose, interval_dose) if not dose.known
            ],
            "declared_input_env": SELF_REPORT_ENV,
        },
        "latest_lab_date": latest_lab_date,
        "labs": {
            "LDL": labs.get("LDL"),
            "HDL": labs.get("HDL"),
            "Triglycerides": labs.get("Triglycerides"),
            "HbA1c": labs.get("HbA1c"),
            "Glucose": labs.get("Glucose"),
            "Vitamin D": labs.get("Vitamin D"),
            "TSH": labs.get("TSH"),
            "eGFR": labs.get("eGFR"),
            "Creatinine": labs.get("Creatinine"),
        },
        "supplying_products": supplying_products,
        "profile_inputs": profile_inputs,
        "derived": {
            "duration_construct": context.duration_construct,
            "combined_sleep_h": None
            if combined_sleep is None
            else round(combined_sleep, 2),
            "measured_sleep_h": None
            if measured_sleep is None
            else round(measured_sleep, 2),
            "calibrated_self_report_sleep_h": None
            if calibrated_sleep is None
            else round(calibrated_sleep, 2),
            "measured_duration_burden": measured_duration_burden,
            "calibrated_self_report_duration_burden": calibrated_duration_burden,
            "sleep_duration_uncertainty": sleep_duration_uncertainty_payload(
                measured_duration,
                measured_sd=measured_sleep_sd,
                calibrated_sd=calibrated_sleep_sd,
                construct_sd=combined_sleep_sd,
            ),
            "sleep_need": round(sleep_need, 3),
            "recovery_gap": round(recovery_gap, 3),
            "sleep_quality_gap": round(sleep_quality_gap, 3),
            "waso_gap": round(waso_gap, 3),
            "sleep_burden_annual_qaly": round(sleep_burden_annual_qaly, 5),
            "sleep_component_burdens": {
                key: round(value, 3)
                for key, value in sleep_estimate.component_burdens.items()
            },
            "sleep_component_losses": {
                key: round(value, 5)
                for key, value in sleep_estimate.component_losses.items()
            },
            "sleep_component_utility_weight_ids": dict(
                sleep_estimate.component_utility_weight_ids
            ),
            "sleep_component_utility_lineage": sleep_utility_lineage(sleep_estimate),
            "sleep_mortality_signal": round(sleep_estimate.mortality_signal, 3),
            "sleep_breathing_mortality_gate": sleep_estimate.breathing_mortality_gate,
            "airway_response_signal": round(airway_response_signal, 3),
            "airway_response_note": "No dated airway-intervention analysis is available; rolling pre/post windows were removed and response is set to zero.",
            "sleep_study": sleep_study_payload(context.home_sleep_study),
            "sleep_airway": {
                "upper_airway_probability": round(
                    float(sleep_estimate.airway.upper_airway_probability)
                    if sleep_estimate.airway
                    else 0.0,
                    3,
                ),
                "nasal_inflammation_probability": round(
                    float(sleep_estimate.airway.nasal_inflammation_probability)
                    if sleep_estimate.airway
                    else 0.0,
                    3,
                ),
                "mucus_probability": round(
                    float(sleep_estimate.airway.mucus_probability)
                    if sleep_estimate.airway
                    else 0.0,
                    3,
                ),
            },
            "structured_intensity_headroom": round(structured_intensity_headroom, 3),
            "fitness_signal": round(fitness_signal, 3),
            "hiit_headroom": round(hiit_headroom, 3),
        },
    }
    person = apply_profile_inputs(context, baseline).person
    baseline["derived"].update(
        vitamin_d_need=_round_or_none(vitamin_d_need(person.vitamin_d), 3),
        cardio_need=lipid_need(person),
        kidney_caution=kidney_caution(person),
    )
    return baseline


BP_STATUS_TEXT = {
    "declared_hypertensive": "declared hypertensive",
    "treated_hypertensive": "hypertensive, on BP medication",
    "measured_hypertensive": "measured hypertensive from health.db readings",
    "measured_normotensive": (
        "normal health.db readings and no BP medication, so not hypertensive"
    ),
    "declared_normotensive": "declared not hypertensive",
    "declared_probability": "not known (a declared probability)",
    "unknown": "not known",
}


def risk_factor_spec(
    item_id: str, person: RiskFactorPerson, **fields: Any
) -> StackSpec:
    """The spec of an item that is valued by its LDL and blood-pressure effects alone."""
    return StackSpec(
        item_id,
        observed_hr=1.0,
        log_sd=0.0,
        apply_profile_effect_rules=False,
        person=person,
        risk_factors=RiskFactorPlan(RISK_FACTOR_EFFECTS[item_id], person),
        **fields,
    )


def ldl_text(person: RiskFactorPerson) -> str:
    """The LDL level that the model starts from, and where it has it from."""
    if person.ldl_measured is None:
        return (
            f"Your LDL cholesterol is not measured, so the model takes {person.ldl:.0f} "
            "mg/dL, the average of US adults."
        )
    text = f"Your LDL cholesterol was measured as {person.ldl_measured:g} mg/dL"
    changed_by = [
        CATALOG[item_id].name
        for item_id in person.risk_items
        if RISK_FACTOR_EFFECTS[item_id].changes_ldl
    ]
    if not changed_by:
        return f"{text}."
    return (
        f"{text}. The model assumes that you took {' and '.join(changed_by)} then. "
        f"Without that it would be about {person.ldl:.0f} mg/dL, where the model starts."
    )


def pressure_text(person: RiskFactorPerson, hypertension_status: str) -> str:
    """Which of an item's two pressure effects counts, and why."""
    known = {
        1.0: "So what trials found in people with hypertension counts.",
        0.0: "So what trials found in people without hypertension counts.",
    }
    return (
        "How far the pressure falls depends on your BP status: "
        f"{BP_STATUS_TEXT[hypertension_status]}. "
        + known.get(
            person.hypertension,
            f"The model takes a {person.hypertension:.0%} chance of hypertension, and the "
            "range covers both cases.",
        )
    )


def risk_factor_fall_text(item_id: str, person: RiskFactorPerson) -> str:
    """The middle of what the item does by itself.

    Beside other items it does less: a fall in LDL is a share of what they leave.
    """
    effect = RISK_FACTOR_EFFECTS[item_id]
    ldl_fall, sbp_fall = central_falls(person.ldl, person.hypertension, [effect])
    changes = [
        f"{'lowers' if fall > 0 else 'raises'} {name} by {abs(round(fall, 1)):g} {unit}"
        for name, fall, unit in (
            ("LDL", ldl_fall, "mg/dL"),
            ("systolic pressure", sbp_fall, "mm Hg"),
        )
        if round(fall, 1)
    ]
    if not changes:
        return "By itself the item then changes neither LDL nor pressure on average."
    text = f"By itself the item then {' and '.join(changes)} on average."
    if not round(ldl_fall, 1):
        return text
    return (
        f"{text} That is from the LDL without any of these items. Beside another one "
        "that lowers LDL it changes LDL by less."
    )


def new_diabetes_text(person: RiskFactorPerson) -> str:
    """How the statin's added diabetes depends on the person."""
    if person.profile.has_diabetes:
        return "You have diabetes on record, so no new diabetes is charged."
    if person.hba1c is None:
        return (
            "Your HbA1c is not measured, so the model takes the average US rate of new "
            "diabetes."
        )
    text = f"Your HbA1c was measured as {person.hba1c:g}%"
    if has_diabetes(person):
        return (
            f"{text}. The model counts a reading from {DIABETES_HBA1C:g}% up as diabetes, "
            "so it charges no new diabetes."
        )
    if person.hba1c >= PREDIABETES_HBA1C:
        return (
            f"{text}. From {PREDIABETES_HBA1C:g}% up the model takes about 2.5 times the "
            "average US rate of new diabetes."
        )
    return (
        f"{text}. Below {PREDIABETES_HBA1C:g}% the model takes about half the average US "
        "rate of new diabetes."
    )


# What the two slopes rest on, and what every such item leaves out.
RISK_SLOPE_SOURCES = (
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC3437972/",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC8102467/",
)
SURROGATE_NOTE = (
    "The estimate turns such a fall into fewer vascular deaths and heart attacks at the "
    "rate that statin and blood-pressure trials found. The starting chance depends "
    "on pressure, diabetes, kidney function and earlier disease, and only weakly on "
    "non-HDL cholesterol. It leaves out non-fatal strokes "
    "and stent or bypass operations, which by itself makes it too low. It counts a fall "
    "in full from the first day, which by itself makes it too high."
)


def build_specs(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> dict[str, StackSpec]:
    context = resolved_context(context, baseline)
    sleep_need = baseline["derived"]["sleep_need"]
    person = context.person
    make_spec = partial(StackSpec, person=person)
    cardio_need = lipid_need(person)

    sleep_multiplier = 0.75 + 0.5 * sleep_need
    cardio_multiplier = 0.20 + 0.80 * cardio_need
    eye_multiplier = 0.20
    joint_multiplier = 0.30
    fatigue_multiplier = 0.45
    exercise_multiplier = 0.55
    kidney_safe_multiplier = 1.0 - 0.25 * kidney_caution(person)
    age = context.profile.age
    activity_level = context.profile.activity_level
    pressure = pressure_text(person, context.profile_resolution.pressure_status)

    return _apply_protocol_confounding_priors(
        {
            "tadalafil_2.5mg": make_spec(
                item_id="tadalafil_2.5mg",
                observed_hr=math.exp(math.log(0.90) * cardio_multiplier),
                log_sd=0.10,
                qol_annual=0.0032,
                qol_years=15,
                general_qol_utility_weight_ids=SEXUAL_FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Low-dose tadalafil's modeled utility is a small fraction of the published "
                    "time-tradeoff utility gain for treating erectile dysfunction."
                ),
                low_qaly=0.02,
                high_qaly=0.09,
                personalization=(
                    "The quality-of-life effect stands for sexual function and wellbeing in men who "
                    "want the drug for that. The mortality side is heavily shrunk because PDE5 "
                    "survival data are mostly observational in older, higher-risk men."
                ),
                rationale=(
                    "Tadalafil probably matters more through sexual-function / wellbeing utility than "
                    "through proven life-extension at your baseline risk."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/38777751/",
                    "https://pubmed.ncbi.nlm.nih.gov/34775577/",
                ),
            ),
            # What the hair is worth, the years and the ratio of deaths are the catalog's.
            "finasteride_1.25mg": make_spec(
                item_id="finasteride_1.25mg",
                general_qol_utility_weight_ids=HAIR_QOL,
                general_qol_lineage_note=(
                    "Hair-preservation utility is mapped from mild alopecia health-state utilities; "
                    "the source is alopecia areata rather than androgenetic alopecia."
                ),
                low_qaly=-0.01,
                high_qaly=0.06,
                personalization=(
                    "It has three parts: the value of keeping hair, the risk of sexual side "
                    "effects, and the ratio of deaths of the largest trial, 1.02 (0.97 to 1.08), "
                    "of which only a share counts. The deaths weigh more with age: for a "
                    "healthy man of 60 they take back about a third of what the hair is worth. "
                    f"{FINASTERIDE_NOTE}"
                ),
                rationale=(
                    "Hair-loss treatment has meaningful psychosocial value for some men. No trial "
                    "shows that it prevents deaths."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/21806672/",
                    "https://pubmed.ncbi.nlm.nih.gov/37605428/",
                    "https://pubmed.ncbi.nlm.nih.gov/28396101/",
                ),
            ),
            "magnesium_200": risk_factor_spec(
                "magnesium_200",
                person,
                qol_annual=0.0018 * sleep_multiplier,
                qol_years=12,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual hand-estimated utility is anchored to insomnia/anxiety disability "
                    "weights; component sleep relief is modeled separately."
                ),
                sleep_component_relief={
                    "duration": 0.08,
                    "quality": 0.20,
                    "daytime": 0.15,
                },
                low_qaly=0.01,
                high_qaly=0.05,
                personalization=(
                    f"Your three-month duration construct is {_nightly_hours(baseline['derived']['combined_sleep_h'])}; "
                    f"the sleep effects follow from that. {pressure} "
                    + risk_factor_fall_text("magnesium_200", person)
                ),
                rationale=(
                    "Magnesium counts as a sleep aid and a small blood-pressure item. In "
                    "trials with a median dose of 365 mg a day systolic pressure fell by 3.0 "
                    "mm Hg in people with hypertension. In those on blood-pressure drugs it "
                    "was 7.7, and in the others 0.9, which was not significant. With normal "
                    "pressure it was 0.6, which was not significant either. "
                    f"{SURROGATE_NOTE}"
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/33865376/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC12529988/",
                    "https://pubmed.ncbi.nlm.nih.gov/27402922/",
                    *RISK_SLOPE_SOURCES,
                ),
            ),
            "trazodone_50mg": make_spec(
                item_id="trazodone_50mg",
                log_sd=0.06,
                qol_annual=0.0030 * sleep_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual symptom utility is anchored to insomnia/anxiety disability weights; "
                    "sedation harms and component sleep relief are modeled separately."
                ),
                low_qaly=-0.01,
                high_qaly=0.06,
                personalization=(
                    "Weighted by how far the modeled sleep is from its target, and netted against hangover / "
                    "dependency / long-run medication burden rather than assuming all sleep-med utility is durable."
                ),
                rationale=(
                    "Trazodone looks like a symptomatic sleep/QOL tool here, not a credible mortality intervention."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/36216367/",
                    "https://pubmed.ncbi.nlm.nih.gov/22208861/",
                    "https://pubmed.ncbi.nlm.nih.gov/41209816/",
                ),
            ),
            "melatonin_300mcg": make_spec(
                item_id="melatonin_300mcg",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0014 * sleep_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual symptom utility is anchored to insomnia/anxiety disability weights; "
                    "component sleep relief is modeled separately."
                ),
                low_qaly=-0.01,
                high_qaly=0.03,
                personalization=(
                    "Weighted by how far the modeled sleep is from its target, but kept modest because human meta-analytic effects "
                    "are measured in minutes, not hours."
                ),
                rationale=(
                    "Small, probably real sleep-onset benefit; unlikely to be a big standalone QALY driver."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/15649737/",
                    "https://pubmed.ncbi.nlm.nih.gov/22208861/",
                ),
            ),
            "nasacort_nightly": make_spec(
                item_id="nasacort_nightly",
                qol_annual=0.0002,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Small residual nasal-comfort utility is anchored to sleep-apnoea/insomnia "
                    "fallback weights; component sleep-breathing relief is modeled separately."
                ),
                low_qaly=-0.01,
                high_qaly=0.06,
                personalization=(
                    "No dated airway intervention establishes a personal response; "
                    "the airway-response signal is zero."
                ),
                rationale=(
                    "Nasacort looks like a phenotype-specific sleep intervention here: worthwhile if nasal inflammation or congestion "
                    "is meaningfully contributing, not a generic prevention supplement."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/9042068/",
                    "https://pubmed.ncbi.nlm.nih.gov/15124166/",
                    # Fluticasone RCTs in rhinitis (Kiely 2004, Craig 2003).
                    "https://pubmed.ncbi.nlm.nih.gov/14694248/",
                    "https://pubmed.ncbi.nlm.nih.gov/12635578/",
                ),
            ),
            "nasal_strips_nightly": make_spec(
                item_id="nasal_strips_nightly",
                qol_annual=0.0001,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Small residual nasal-comfort utility is anchored to sleep-apnoea/insomnia "
                    "fallback weights; component sleep-breathing relief is modeled separately."
                ),
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=(
                    "No dated trial isolates a benefit from nasal strips; "
                    "the modeled effect rests on general evidence and the sleep phenotype."
                ),
                rationale=(
                    "Nasal strips can help if upper-airway narrowing is part of the problem, but they are usually an adjunct rather than a decisive treatment."
                ),
                sources=("https://pubmed.ncbi.nlm.nih.gov/30154874/",),
            ),
            "humidifier_nightly": make_spec(
                item_id="humidifier_nightly",
                qol_annual=0.00005,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Fallback proxy for nasal-airway comfort; this is not a formal nasal-dryness "
                    "utility source."
                ),
                low_qaly=0.0,
                high_qaly=0.01,
                personalization=(
                    "Kept small because dry air is only one of several causes of nasal trouble; "
                    f"your modeled nasal-inflammation probability is {baseline['derived']['sleep_airway']['nasal_inflammation_probability']}."
                ),
                rationale=(
                    "A bedroom humidifier is modeled as a modest nasal-comfort adjunct, not a real OSA treatment. "
                    "It is most attractive when the room is actually dry or you wake with dry irritated nasal passages."
                ),
                sources=(
                    "https://www.aaaai.org/tools-for-the-public/conditions-library/allergies/humidifiers-and-indoor-allergies",
                    "https://www.epa.gov/mold/mold-course-chapter-2",
                    "https://pubmed.ncbi.nlm.nih.gov/3348500/",
                ),
            ),
            "mouth_tape_nightly": make_spec(
                item_id="mouth_tape_nightly",
                qol_annual=0.00008,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Small residual mouth-breathing comfort utility is anchored to sleep-apnoea/"
                    "insomnia fallback weights."
                ),
                low_qaly=-0.002,
                high_qaly=0.03,
                personalization=(
                    "Kept below nasal strips and head elevation, because mouth tape only makes sense if mouth breathing is "
                    f"part of the problem; your modeled upper-airway probability is {baseline['derived']['sleep_airway']['upper_airway_probability']}."
                ),
                rationale=(
                    "Mouth tape is modeled as a plausible adjunct if habitual open-mouth breathing is part of the problem, "
                    "not as a broad OSA treatment. The direct evidence is small and mostly in mild OSA or snoring."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/25450408/",
                    "https://pubmed.ncbi.nlm.nih.gov/38780959/",
                    "https://pubmed.ncbi.nlm.nih.gov/39662104/",
                    "https://pubmed.ncbi.nlm.nih.gov/25766699/",
                ),
            ),
            "head_elevation_nightly": make_spec(
                item_id="head_elevation_nightly",
                qol_annual=0.0001,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Small residual positional-comfort utility is anchored to sleep-apnoea/"
                    "insomnia fallback weights."
                ),
                low_qaly=0.0,
                high_qaly=0.04,
                personalization=(
                    f"Your modeled upper-airway probability is {baseline['derived']['sleep_airway']['upper_airway_probability']}, and no dated trial isolates head elevation from other airway changes."
                ),
                rationale=(
                    "Head elevation is a low-risk positional airway aid with the best case in upper-airway-predominant sleep-disordered breathing."
                ),
                sources=("https://pubmed.ncbi.nlm.nih.gov/39347559/",),
            ),
            "cocoa_flavanols_500": risk_factor_spec(
                "cocoa_flavanols_500",
                person,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=(
                    f"{ldl_text(person)} {pressure} "
                    + risk_factor_fall_text("cocoa_flavanols_500", person)
                ),
                rationale=(
                    "In trials cocoa lowered systolic pressure by 4 mm Hg in people with "
                    "hypertension and by 0.65 mm Hg, which was not significant, in people "
                    "with normal pressure. It lowered LDL cholesterol by 5.9 mg/dL within 2 "
                    "to 12 weeks. "
                    f"{SURROGATE_NOTE} COSMOS, the outcome trial of a cocoa extract in men "
                    "from 60 and women from 65, found a hazard ratio of 0.90 (0.78 to "
                    "1.02) for cardiovascular events. That was its primary outcome and "
                    "not significant. For cardiovascular deaths, a secondary outcome, it "
                    "was 0.73 (0.54 to 0.98). The model uses neither, because it values "
                    "every cholesterol and blood-pressure item in the same way."
                ),
                sources=(
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6478304/",
                    "https://pubmed.ncbi.nlm.nih.gov/21559039/",
                    "https://pubmed.ncbi.nlm.nih.gov/35294962/",
                    *RISK_SLOPE_SOURCES,
                ),
            ),
            "creatine_5g": make_spec(
                item_id="creatine_5g",
                observed_hr=1.0,
                log_sd=0.04,
                qol_annual=0.0014 * exercise_multiplier * kidney_safe_multiplier,
                qol_years=15,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Functional/performance utility is anchored to a mild motor-impairment "
                    "fallback weight; the modeled annual utility is intentionally much smaller."
                ),
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=(
                    "Kept positive for muscle/performance resilience, but trimmed at any age: the evidence is strongest in older adults "
                    "who are losing muscle. Trimmed further when creatinine is above 1.1 mg/dL or eGFR below 80."
                ),
                rationale=(
                    "Creatine has decent functional evidence, but most of the compelling data are performance / body-composition "
                    "and older-adult contexts rather than mortality."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/39074168/",
                    "https://pubmed.ncbi.nlm.nih.gov/24576864/",
                ),
            ),
            "omega3_clo": make_spec(
                item_id="omega3_clo",
                **scaled_deaths("omega3_clo", omega3_deaths_scale(cardio_need)),
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.015,
                personalization=(
                    "The ratio of deaths of 14 pooled trials, 0.98 (0.95 to 1.02), scaled down by "
                    f"{lipid_need_text(person)}. Another omega-3 product has the same "
                    "effect, and the two count once together."
                ),
                rationale=(
                    "The marginal benefit of low-dose cod liver oil looks small at your baseline risk."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/32722395/",
                    "https://pubmed.ncbi.nlm.nih.gov/24638908/",
                    # Gencer 2021: the atrial-fibrillation harm.
                    "https://pubmed.ncbi.nlm.nih.gov/34612056/",
                ),
            ),
            "garlic_1200": risk_factor_spec(
                "garlic_1200",
                person,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=(
                    f"{ldl_text(person)} {pressure} "
                    + risk_factor_fall_text("garlic_1200", person)
                ),
                rationale=(
                    "In trials garlic lowered systolic pressure by 8.7 mm Hg in people with "
                    "hypertension. In people without it the fall was 1.5 mm Hg and not "
                    "significant. For LDL the model groups the trials of a 2013 review by "
                    "the level they started from, and moves one that the review has in the "
                    "wrong group. By that grouping LDL fell by 8.1 mg/dL in trials that "
                    "started above 130 mg/dL on average. In the others it rose by 0.5 "
                    "mg/dL, which may be chance. The review itself prints a fall of 9.1 and "
                    "a rise of 3.5. The estimate takes the fall of 8.1 when LDL without any "
                    "of these items is above 130 mg/dL, and the rise of 0.5 otherwise. "
                    "The trial that was moved is evidence against garlic. It took 192 "
                    "people whose LDL was between 130 and 190 mg/dL. Those on aged garlic "
                    "extract started at 136 mg/dL on average and those on placebo at 139. "
                    "In six months neither the extract nor raw garlic nor garlic powder "
                    "lowered LDL. These trials measured pressure and cholesterol, and not "
                    f"heart attacks or deaths. {SURROGATE_NOTE}"
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/26764326/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC2442048/",
                    "https://pubmed.ncbi.nlm.nih.gov/19017826/",
                    "https://pubmed.ncbi.nlm.nih.gov/23590705/",
                    "https://pubmed.ncbi.nlm.nih.gov/17325296/",
                    *RISK_SLOPE_SOURCES,
                ),
            ),
            "prebiotics": make_spec(
                item_id="prebiotics",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0008,
                qol_years=10,
                general_qol_utility_weight_ids=BOWEL_HABIT_QOL,
                general_qol_lineage_note=(
                    "Gut-comfort utility is anchored to bowel-habit/IBS fallback disability weights."
                ),
                low_qaly=0.0,
                high_qaly=0.02,
                personalization=(
                    "Modeled as a gut-symptom / bowel-habit item rather than a mortality lever."
                ),
                rationale=(
                    "Prebiotics may help GI comfort or satiety, but human hard-endpoint evidence is weak."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/24230488/",
                    "https://pubmed.ncbi.nlm.nih.gov/41233756/",
                ),
            ),
            "vitamin_d_2000": make_spec(
                item_id="vitamin_d_2000",
                **vitamin_d_deaths(_round_or_none(vitamin_d_need(person.vitamin_d), 3)),
                qol_annual=0.0,
                qol_years=15,
                low_qaly=-0.02,
                high_qaly=0.005,
                personalization=vitamin_d_personalization(person.vitamin_d),
                rationale=(
                    "Vitamin D looks more like a deficiency correction tool than an additional-optimization tool."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/37004841/",
                    "https://pubmed.ncbi.nlm.nih.gov/28096125/",
                ),
            ),
            "astaxanthin_12": make_spec(
                item_id="astaxanthin_12",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Kept near zero because the human literature is mostly biomarker and specialty-population work."
                ),
                rationale=(
                    "Interesting antioxidant biomarker story, but weak evidence for durable clinical payoff in healthy adults."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/41596351/",
                    "https://pubmed.ncbi.nlm.nih.gov/41710469/",
                ),
            ),
            "nac_1200": make_spec(
                item_id="nac_1200",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0010 * fatigue_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Fatigue/functional-reserve utility is anchored to a mild motor-impairment "
                    "fallback weight; airway sleep relief is modeled separately."
                ),
                sleep_component_relief={
                    "breathing": 0.08,
                    "quality": 0.02,
                },
                airway_target_weights={
                    "mucus": 0.75,
                    "upper_airway": 0.25,
                },
                low_qaly=0.0,
                high_qaly=0.015,
                personalization=(
                    "Trimmed because its best case is mucus-heavy airways, not nasal or upper-airway obstruction. "
                    "NAC keeps some value for fatigue or secretions, but much less than airway-targeted measures."
                ),
                rationale=(
                    "NAC remains speculative for broad prevention. Its respiratory upside is much more credible in chronic bronchitis or mucus-heavy phenotypes than in nasal-obstruction sleep problems."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/38555190/",
                    "https://pubmed.ncbi.nlm.nih.gov/28122105/",
                ),
            ),
            "curcumin_250": make_spec(
                item_id="curcumin_250",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0008 * fatigue_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=JOINT_QOL,
                general_qol_lineage_note=(
                    "Anti-inflammatory symptom utility is anchored to a mild musculoskeletal-pain "
                    "fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.012,
                personalization=(
                    "Kept small because dose is modest and the strongest human data are for biomarker shifts or disease-specific pain populations."
                ),
                rationale=(
                    "Curcumin is better supported as an anti-inflammatory biomarker intervention than a proven longevity intervention."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/38945354/",
                    "https://pubmed.ncbi.nlm.nih.gov/39478418/",
                ),
            ),
            "collagen_22g": apply_joint_fall_pathway(
                make_spec(
                    item_id="collagen_22g",
                    observed_hr=1.0,
                    log_sd=0.05,
                    qol_annual=0.0008 * joint_multiplier,
                    qol_years=10,
                    general_qol_utility_weight_ids=JOINT_QOL,
                    general_qol_lineage_note=(
                        "Joint-comfort utility is anchored to a mild musculoskeletal-pain "
                        "fallback weight."
                    ),
                    low_qaly=0.0,
                    high_qaly=0.01,
                    personalization=(
                        "Strongly downweighted because the better human data are in osteoarthritis / meniscopathy, not healthy adults without documented joint disease."
                    ),
                    rationale=(
                        "Collagen may help joint or skin outcomes in the right phenotype, but nothing here identifies who responds."
                    ),
                    sources=(
                        "https://pubmed.ncbi.nlm.nih.gov/39212129/",
                        "https://pubmed.ncbi.nlm.nih.gov/38218227/",
                        "https://pubmed.ncbi.nlm.nih.gov/37432180/",
                    ),
                ),
                age=age,
                activity_level=activity_level,
                joint_multiplier=joint_multiplier,
            ),
            "lutein_zeaxanthin": make_spec(
                item_id="lutein_zeaxanthin",
                observed_hr=1.0,
                log_sd=0.04,
                qol_annual=0.0004 * eye_multiplier,
                qol_years=20,
                general_qol_utility_weight_ids=VISION_QOL,
                general_qol_lineage_note=(
                    "Vision-preservation utility is anchored to a mild vision-impairment "
                    "fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.008,
                personalization=(
                    "Downweighted because AREDS2 is secondary prevention in older adults with existing AMD risk, not primary prevention in healthy adults."
                ),
                rationale=(
                    "Reasonable eye-health hedge, but the extrapolation to healthy adults is thin."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/39025435/",
                    "https://pubmed.ncbi.nlm.nih.gov/24638908/",
                ),
            ),
            "vitamin_k2": make_spec(
                item_id="vitamin_k2",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=20,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization=(
                    "Kept near zero because the more favorable fracture/BMD data are mostly in older postmenopausal populations."
                ),
                rationale=(
                    "Vitamin K2 is a weak preventive bet unless there is a clear bone risk."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/35625785/",
                    "https://pubmed.ncbi.nlm.nih.gov/36033779/",
                ),
            ),
            "ubiquinol_50": make_spec(
                item_id="ubiquinol_50",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization=(
                    "Near zero because the strongest CoQ10 evidence is in heart failure."
                ),
                rationale=(
                    "CoQ10 can be useful in cardiac disease or statin myalgia, but that is not the main story here."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/39462324/",
                    "https://pubmed.ncbi.nlm.nih.gov/35608922/",
                ),
            ),
            "ubiquinol_50_unbundled": make_spec(
                item_id="ubiquinol_50_unbundled",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization=(
                    "Same small CoQ10 estimate as the bundled version; the standalone question is mostly about whether it is worth buying separately."
                ),
                rationale=(
                    "Standalone ubiquinol should inherit the same weak phenotype-specific estimate as bundled ubiquinol."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/39462324/",
                    "https://pubmed.ncbi.nlm.nih.gov/35608922/",
                    "https://www.lifeextension.com/vitamins-supplements/item01425/super-ubiquinol-coq10-with-ppm-pyrroloquinoline-quinone",
                ),
            ),
            "nr_300": make_spec(
                item_id="nr_300",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0009 * fatigue_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Fatigue/recovery utility is anchored to a mild motor-impairment fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.015,
                personalization=(
                    "I kept a small positive here only because there is at least one recent long-COVID RCT signal, but in healthier adults the literature is mostly NAD+ biomarker movement without obvious clinical payoff."
                ),
                rationale=(
                    "NR is still mostly a mechanistic bet, with a small possible symptom pathway for fatigue / recovery."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/41357333/",
                    "https://pubmed.ncbi.nlm.nih.gov/29184669/",
                    "https://pubmed.ncbi.nlm.nih.gov/32320006/",
                ),
            ),
            "nr_300_unbundled": make_spec(
                item_id="nr_300_unbundled",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0009 * fatigue_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Fatigue/recovery utility is anchored to a mild motor-impairment fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.015,
                personalization=(
                    "Same biology as bundled NR; the question here is whether it is worth buying as a standalone product."
                ),
                rationale=(
                    "Standalone NR should inherit the same tiny clinical estimate as bundled NR, with cost deciding the verdict."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/41357333/",
                    "https://pubmed.ncbi.nlm.nih.gov/29184669/",
                    "https://pubmed.ncbi.nlm.nih.gov/32320006/",
                    "https://www.truniagen.com/products/tru-niagen-300mg",
                ),
            ),
            "luteolin_100": make_spec(
                item_id="luteolin_100",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Near zero because I could not justify a meaningful clinical effect from current human outcome data."
                ),
                rationale=(
                    "Luteolin remains mostly a mechanistic / preclinical longevity ingredient."
                ),
                sources=(),
            ),
            "luteolin_100_unbundled": make_spec(
                item_id="luteolin_100_unbundled",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Same near-zero estimate as bundled luteolin; useful mainly to compare whether buying it separately makes any sense."
                ),
                rationale=(
                    "Standalone luteolin should inherit the same mechanistic-only estimate as bundled luteolin."
                ),
                sources=("https://doublewoodsupplements.com/products/luteolin",),
            ),
            "lithium_1mg_orotate": make_spec(
                item_id="lithium_1mg_orotate",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Kept near zero because microdose lithium/orotate evidence is too thin to support a stronger estimate."
                ),
                rationale=(
                    "Interesting hypothesis space, but not enough human intervention data for a large claim."
                ),
                sources=(),
            ),
            "hyaluronic_acid_120": apply_joint_fall_pathway(
                make_spec(
                    item_id="hyaluronic_acid_120",
                    observed_hr=1.0,
                    log_sd=0.05,
                    qol_annual=0.0006 * joint_multiplier,
                    qol_years=10,
                    general_qol_utility_weight_ids=JOINT_QOL,
                    general_qol_lineage_note=(
                        "Joint-comfort utility is anchored to a mild musculoskeletal-pain "
                        "fallback weight."
                    ),
                    low_qaly=0.0,
                    high_qaly=0.01,
                    personalization=(
                        "Downweighted because oral HA benefits are mostly in chronic pain / joint-discomfort populations."
                    ),
                    rationale=(
                        "Oral hyaluronic acid may have symptom value, but it looks phenotype-specific."
                    ),
                    sources=(
                        "https://pubmed.ncbi.nlm.nih.gov/25415767/",
                        "https://pubmed.ncbi.nlm.nih.gov/41479667/",
                    ),
                ),
                age=age,
                activity_level=activity_level,
                joint_multiplier=joint_multiplier,
            ),
            "broccoli_seed_200": make_spec(
                item_id="broccoli_seed_200",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization=(
                    "Near zero because sulforaphane has mechanistic appeal but little direct hard-endpoint evidence in a healthy adult."
                ),
                rationale=(
                    "Promising biology; still thin as a personalized QALY lever."
                ),
                sources=(),
            ),
            "spermidine_10": make_spec(
                item_id="spermidine_10",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Near zero because the better human RCT found no memory benefit despite strong preclinical enthusiasm."
                ),
                rationale=(
                    "Spermidine is still more of a longevity hypothesis than a demonstrated human benefit."
                ),
                sources=("https://pubmed.ncbi.nlm.nih.gov/35616942/",),
            ),
            "fisetin_100_unbundled": make_spec(
                item_id="fisetin_100_unbundled",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.02,
                personalization="Same skeptical estimate as bundled fisetin; standalone purchase is mostly a cost question.",
                rationale="There is still no strong human basis for a meaningful fisetin QALY claim.",
                sources=("https://doublewoodsupplements.com/products/fisetin",),
            ),
            "lycopene_15": make_spec(
                item_id="lycopene_15",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Near zero because the cardiovascular literature is mainly observational and food-pattern confounding is hard to strip away."
                ),
                rationale=(
                    "Lycopene may be fine, but I do not see a strong supplement-specific QALY signal."
                ),
                sources=("https://pubmed.ncbi.nlm.nih.gov/28318092/",),
            ),
            "ginger_400": apply_joint_fall_pathway(
                make_spec(
                    item_id="ginger_400",
                    observed_hr=1.0,
                    log_sd=0.05,
                    qol_annual=0.0005 * joint_multiplier,
                    qol_years=10,
                    general_qol_utility_weight_ids=JOINT_QOL,
                    general_qol_lineage_note=(
                        "Joint-comfort utility is anchored to a mild musculoskeletal-pain "
                        "fallback weight."
                    ),
                    low_qaly=0.0,
                    high_qaly=0.01,
                    personalization=(
                        "Small positive only: human data support biomarker improvements and some joint-pain benefit, which matters less without inflammatory pain."
                    ),
                    rationale=("Ginger looks mildly helpful, but not transformative."),
                    sources=(
                        "https://pubmed.ncbi.nlm.nih.gov/41123858/",
                        "https://pubmed.ncbi.nlm.nih.gov/40732990/",
                    ),
                ),
                age=age,
                activity_level=activity_level,
                joint_multiplier=joint_multiplier,
            ),
            "boron_3": make_spec(
                item_id="boron_3",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization=(
                    "Near zero because I could not justify a clinically meaningful human outcome effect here."
                ),
                rationale=(
                    "Boron may matter for micronutrient biology, but not enough to give it a real QALY number beyond noise."
                ),
                sources=(),
            ),
            "fisetin_100": make_spec(
                item_id="fisetin_100",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.002,
                high_qaly=0.005,
                personalization=(
                    "Modeled as flat because fisetin is still largely a senolytic hypothesis in humans."
                ),
                rationale=(
                    "Strong marketing and interesting biology, but not enough human evidence for a positive ground-up estimate."
                ),
                sources=(),
            ),
        },
    )


# Every exercise mortality leg shrinks with the calibrated exercise category
# prior (Ballin 2021 RCT review, Finnish Twin Cohort, Mendelian randomization).
EXERCISE_CONFOUNDING_PRIOR = CATEGORY_PRIORS["exercise"]
# Judgment: the yearly QoL gain of meeting the aerobic guideline with easy work.
# The size is authored, not sourced.
ZONE2_QOL_AT_GUIDELINE = 0.0018


def exercise_inputs_from_baseline(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> tuple[ex.ExerciseBaseline, ex.ResolvedDose, ex.ResolvedDose]:
    """The workout log and the declared strength and interval doses.

    A routine the context declares wins over the one the baseline recorded. It raises
    an error if it has more or less lifting that the log doesn't show, by over 0.001
    minutes a week, because the baseline's aerobic range was worked out with the first
    routine's.
    """
    log = ex.exercise_baseline_from_payload(baseline.get("exercise_90d"))
    routine = self_report_for(baseline, context)
    lifting = ex.unlogged_lifting_minutes_per_week(routine, log)
    # The baseline rounds the minutes to three decimals.
    if (
        log.volume_known
        and abs(lifting - log.unlogged_lifting_minutes_per_week) > 0.001
    ):
        raise ValueError(
            "This routine has more or less lifting that the log doesn't show than the "
            "one the baseline was loaded with: load the baseline with this routine"
        )
    return (
        log,
        ex.resolve_strength_dose(routine, log),
        ex.resolve_interval_dose(routine, log),
    )


def build_exercise_specs(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> dict[str, StackSpec]:
    """Exercise items, from the declared routine and the workout log.

    Each item is worth its dose-response curve at the weekly dose with the item,
    minus the curve at the dose of the rest of the routine
    (``exercise.item_doses``). That is the same for an item the person takes now
    and for one they could add. Strength and interval doses come
    from the declared routine, because the workout labels can miss both;
    zone 2 reads aerobic volume from the log.
    """
    context = resolved_context(context, baseline)
    derived = baseline["derived"]
    sleep_need = float(derived["sleep_need"])
    hiit_headroom = float(derived["hiit_headroom"])
    training = baseline.get("training_6_months", {})
    log, strength_dose, interval_dose = exercise_inputs_from_baseline(baseline, context)
    make_spec = partial(StackSpec, person=context.person)
    stack = set(context.person.items_in_use)
    # Only the first interval item prints the strain numbers.
    strain_sentence = (
        "Your Whoop has too few nights to show how often you train hard, so that "
        "doesn't lower the quality-of-life gain of interval work. "
        if training.get("high_strain_share") is None
        else f"Your six-month Whoop pattern shows avg strain {training['avg_strain']} with about "
        f"{round(100 * float(training['high_strain_share']))}% of days at >=14 strain, "
        "which scales the quality-of-life gain of interval work. "
    )

    def leg(
        observed_hr: float, base_log_sd: float, extra_sd: float = 0.0
    ) -> dict[str, Any]:
        return {
            "observed_hr": observed_hr,
            "log_sd": ex.combine_log_sd(base_log_sd, extra_sd),
            "conf_alpha": EXERCISE_CONFOUNDING_PRIOR.alpha,
            "conf_beta": EXERCISE_CONFOUNDING_PRIOR.beta,
            "has_direct_mortality_effect": True,
        }

    cardio_sources = (
        "https://pubmed.ncbi.nlm.nih.gov/26243014/",
        "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        "https://pubmed.ncbi.nlm.nih.gov/2204507/",
        "https://pubmed.ncbi.nlm.nih.gov/40976973/",
    )
    function_lineage = "Exercise-function utility is anchored to a mild motor-impairment fallback weight."
    specs: dict[str, StackSpec] = {}
    cardio_meta = {
        "hiit_1x_week": (
            0.06,
            0.0,
            0.04,
            "One weekly HIIT session looks like a plausible way to improve VO2max/cardiorespiratory fitness a bit without assuming sedentary-person returns.",
        ),
        "hiit_2x_week": (
            0.07,
            0.0,
            0.06,
            "Two HIIT sessions per week is still plausible as a small positive, but only if it replaces easier cardio rather than stacking on top of everything.",
        ),
        "hiit_3x_week": (
            0.08,
            -0.005,
            0.05,
            "A third interval session adds no expected VO2max over two (a 2025 frequency study found no clear extra benefit from 3x over 2x in recreational runners) and carries a recovery cost that grows with sleep need.",
        ),
        "tempo_run_1x_week": (
            0.06,
            0.0,
            0.045,
            "A weekly tempo run is a credible middle-ground training intervention with modest expected upside, between easy running and true intervals.",
        ),
    }
    for item_id, (base_log_sd, low_qaly, high_qaly, rationale) in cardio_meta.items():
        doses = without, with_item = ex.interval_item_doses(
            item_id, interval_dose, stack
        )
        gain = ex.interval_vo2_gain(with_item) - ex.interval_vo2_gain(without)
        observed_hr = ex.crf_observed_hr(gain)
        qol = ex.interval_qol(with_item) - ex.interval_qol(without)
        if item_id == "tempo_run_1x_week":
            qol += ex.TEMPO_QOL_BESIDE_INTERVALS
        specs[item_id] = make_spec(
            item_id,
            **leg(observed_hr, base_log_sd, ex.crf_log_sd_extra(gain)),
            qol_annual=hiit_headroom * qol,
            qol_penalty_annual=ex.interval_loss(with_item, sleep_need)
            - ex.interval_loss(without, sleep_need),
            qol_years=12,
            general_qol_utility_weight_ids=FUNCTION_QOL,
            general_qol_lineage_note=function_lineage,
            low_qaly=low_qaly,
            high_qaly=high_qaly,
            personalization=(strain_sentence if item_id == "hiit_1x_week" else "")
            + ex.cardio_personalization(
                log,
                interval_dose,
                doses,
                gain,
                observed_hr,
                in_stack=item_id in stack,
                replaces=not stack.isdisjoint(ex.INTERVAL_ITEM_SESSIONS),
            ),
            rationale=rationale,
            sources=(
                cardio_sources
                if item_id != "tempo_run_1x_week"
                else tuple(s for s in cardio_sources if "40976973" not in s)
            ),
        )

    in_stack = "zone2_cardio_2x_week" in stack
    zone2_gain = ex.zone2_guideline_gain(log, in_stack=in_stack)
    zone2_hr, zone2_sd = ex.zone2_observed_hr(log, in_stack=in_stack)
    specs["zone2_cardio_2x_week"] = make_spec(
        "zone2_cardio_2x_week",
        **leg(zone2_hr, 0.05, zone2_sd),
        qol_annual=ZONE2_QOL_AT_GUIDELINE * zone2_gain,
        qol_years=12,
        general_qol_utility_weight_ids=FUNCTION_QOL,
        general_qol_lineage_note=function_lineage,
        low_qaly=0.0,
        high_qaly=0.025,
        personalization=ex.zone2_personalization(
            log, zone2_gain, zone2_hr, in_stack=in_stack
        ),
        rationale="Added easy volume helps most below the aerobic guideline. Past it, the same minutes lower the risk less.",
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/25844730/",
            "https://pubmed.ncbi.nlm.nih.gov/35876019/",
            "https://www.cdc.gov/nchs/products/databriefs/db443.htm",
        ),
    )

    in_stack = "strength_maintenance" in stack
    strength_gain = ex.strength_guideline_gain(strength_dose, in_stack=in_stack)
    strength_hr, strength_sd = ex.strength_observed_hr(strength_dose, in_stack=in_stack)
    specs["strength_maintenance"] = make_spec(
        "strength_maintenance",
        **leg(strength_hr, 0.04, strength_sd),
        qol_annual=ex.STRENGTH_QOL_AT_GUIDELINE * strength_gain,
        qol_years=12,
        general_qol_utility_weight_ids=FUNCTION_QOL,
        general_qol_lineage_note=(
            "Strength/function utility is anchored to a mild motor-impairment fallback weight."
        ),
        # The predeclared range. The modeled value can be above it, and the run
        # then reports that.
        low_qaly=0.0,
        high_qaly=0.01,
        personalization=ex.strength_personalization(
            log, strength_dose, strength_hr, in_stack=in_stack
        ),
        rationale="Two weekly strength sessions are worth most to someone who does little muscle-strengthening work now; past ~40 min/week the cohort dose-response gives no further mortality gain.",
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/35228201/",
            "https://pubmed.ncbi.nlm.nih.gov/35599175/",
            "https://odphp.health.gov/sites/default/files/2019-10/PAG_ExecutiveSummary.pdf",
            "https://www.cdc.gov/nchs/products/databriefs/db443.htm",
        ),
    )
    return specs


def build_additional_specs(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> dict[str, StackSpec]:
    context = resolved_context(context, baseline)
    sleep_need = baseline["derived"]["sleep_need"]
    person = context.person
    make_spec = partial(StackSpec, person=person)
    cardio_need = lipid_need(person)
    sleep_airway = baseline["derived"]["sleep_airway"]
    sleep_study = baseline["derived"].get("sleep_study") or {}
    stress_multiplier = 0.45 + 0.55 * sleep_need
    metabolic_multiplier = 0.10 + 0.35 * cardio_need
    by_weight = {}
    if _can_be_valued("semaglutide", context.profile):
        by_weight["semaglutide"] = build_semaglutide_spec(baseline, person)
    pressure = pressure_text(person, context.profile_resolution.pressure_status)
    return _apply_protocol_confounding_priors(
        {
            "statin_5mg": risk_factor_spec(
                "statin_5mg",
                person,
                harm_effects=statin_harms(person),
                qol_annual=0.0,
                qol_years=20,
                low_qaly=-0.01,
                high_qaly=0.05,
                personalization=(
                    f"{ldl_text(person)} {risk_factor_fall_text('statin_5mg', person)} "
                    + new_diabetes_text(person)
                ),
                rationale=(
                    "Rosuvastatin 5 mg lowers LDL cholesterol by 39%. In 27 statin trials "
                    "together each mmol/L (39 mg/dL) less meant 15% fewer vascular deaths in "
                    "people without vascular disease, and fewer heart attacks. The estimate "
                    "takes that rate, and not the result of any one trial. It charges the "
                    "new diabetes that statins cause and, once for a person who starts, "
                    "their muscle symptoms. Non-HDL cholesterol has little weight in the "
                    "starting risk. The benefit of lowering LDL comes from the trials. "
                    "The estimate leaves out non-fatal strokes and stent or "
                    "bypass operations, which by itself makes it too low. It counts the "
                    "fall in full from the first day, which by itself makes it too high."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/22607822/",
                    # The fall in LDL: Cochrane 2014, and Law 2003 as a check.
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6463960/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC162260/",
                    "https://pubmed.ncbi.nlm.nih.gov/38554713/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6557467/",
                    "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=325a5d0e-9a72-4015-9fcd-1655fb504cee",
                ),
            ),
            "metformin_500mg": make_spec(
                "metformin_500mg",
                observed_hr=math.exp(math.log(0.97) * metabolic_multiplier),
                log_sd=0.10,
                qol_annual=0.0,
                qol_years=12,
                low_qaly=-0.01,
                high_qaly=0.02,
                personalization=(
                    "The strongest outcome data are in people with diabetes or "
                    "prediabetes. Diabetes raises starting risk. The model gives "
                    "metformin no extra trial benefit for either diagnosis."
                ),
                rationale="Metformin is plausible as a modest metabolic-risk intervention, but not a big generic longevity lever.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/28802803/",),
            ),
            "empagliflozin": make_spec(
                "empagliflozin",
                observed_hr=math.exp(math.log(0.98) * metabolic_multiplier),
                log_sd=0.10,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.02,
                personalization=(
                    "The main trials found benefits in people with diabetes, heart "
                    "failure or chronic kidney disease. Diabetes, vascular history "
                    "and kidney function affect starting risk. The model gives "
                    "empagliflozin no extra trial benefit for those diagnoses."
                ),
                rationale="SGLT2 inhibitors are clinically important in the right phenotype, but they should not look like a major longevity drug for a healthy adult.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/26378978/",),
            ),
            "aspirin_81mg": make_spec(
                "aspirin_81mg",
                # The ratio of deaths is the catalog's.
                qol_annual=0.0,
                qol_years=12,
                low_qaly=-0.03,
                high_qaly=0.01,
                rationale="Low-dose aspirin is now mostly a narrow-risk tool, not a generic prevention default.",
                sources=(
                    # The bleeds.
                    "https://pubmed.ncbi.nlm.nih.gov/30221597/",
                ),
            ),
            **by_weight,
            "rapamycin_5mg_wk": make_spec(
                "rapamycin_5mg_wk",
                observed_hr=1.0,
                log_sd=0.12,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.03,
                personalization="I am treating this mainly as an uncertain translational hypothesis, not a currently supported personal-health intervention.",
                rationale="Rapamycin remains interesting, but human longevity evidence is too incomplete for a large positive estimate.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/35322235/",),
            ),
            "lithium_5mg": make_spec(
                "lithium_5mg",
                observed_hr=1.0,
                log_sd=0.07,
                qol_annual=0.0002,
                qol_years=15,
                general_qol_utility_weight_ids=STRESS_QOL,
                general_qol_lineage_note=(
                    "Mood-stability hedge utility is anchored to a mild-anxiety fallback disability weight."
                ),
                low_qaly=-0.015,
                high_qaly=0.015,
                personalization="Kept small because the low-dose human outcome case is still mostly ecological and indirect.",
                rationale="Interesting neuropsychiatric hedge, but still thin as a quantified longevity intervention.",
            ),
            "17a_estradiol": make_spec(
                "17a_estradiol",
                observed_hr=1.0,
                log_sd=0.10,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.02,
                personalization="Near zero because this is still mostly mouse lifespan extrapolation.",
                rationale="No strong basis for a meaningful human QALY claim here yet.",
            ),
            "acarbose_50mg": make_spec(
                "acarbose_50mg",
                observed_hr=1.0,
                log_sd=0.08,
                qol_annual=-0.0005,
                qol_years=10,
                general_qol_utility_weight_ids=GUT_QOL,
                general_qol_lineage_note=(
                    "Negative utility is anchored to an IBS fallback disability weight for GI burden."
                ),
                low_qaly=-0.02,
                high_qaly=0.01,
                personalization="Modeled as mildly negative because GI burden transports better than lifespan-mouse optimism.",
                rationale="Acarbose is more likely to create hassle than durable value for someone without diabetes.",
            ),
            "glycine_2g": make_spec(
                "glycine_2g",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0010 * stress_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual calming utility is anchored to insomnia/anxiety disability weights; "
                    "component sleep relief is modeled separately."
                ),
                sleep_component_relief={
                    "duration": 0.06,
                    "quality": 0.14,
                    "daytime": 0.10,
                },
                low_qaly=-0.01,
                high_qaly=0.03,
                personalization="Weighted by how far the modeled sleep is from its target, but the evidence is still mainly symptom-level and measured in modest changes.",
                rationale="Glycine looks like a plausible sleep/QOL helper rather than a major mortality intervention.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/22529837/",),
            ),
            "apigenin_50": make_spec(
                "apigenin_50",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0008 * stress_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=STRESS_QOL,
                general_qol_lineage_note=(
                    "Calming utility is anchored to a mild-anxiety fallback disability weight."
                ),
                sleep_component_relief={
                    "quality": 0.12,
                    "daytime": 0.08,
                },
                low_qaly=-0.01,
                high_qaly=0.02,
                personalization="Kept positive only through plausible calming/sleep utility, not through a strong causal longevity claim.",
                rationale="Apigenin is a reasonable sleep-stack experiment, but not a proven life-extension tool.",
            ),
            "omega3_epa_2g": make_spec(
                "omega3_epa_2g",
                **scaled_deaths("omega3_epa_2g", omega3_deaths_scale(cardio_need)),
                qol_annual=0.0,
                qol_years=15,
                low_qaly=-0.002,
                high_qaly=0.02,
                personalization=(
                    "The same effect on deaths as cod liver oil, because a higher dose hasn't been "
                    "shown to prevent more: 0.98 (0.95 to 1.02) in 14 pooled trials, scaled down by "
                    f"{lipid_need_text(person)}. Next to cod liver oil it adds none."
                ),
                rationale="Some cardiometabolic plausibility remains, but the incremental value for a healthy adult is modest.",
                # Trials behind the claim: REDUCE-IT (4 g pure EPA vs mineral
                # oil, HR 0.75), STRENGTH (4 g EPA+DHA vs corn oil, HR 0.99),
                # VITAL (1 g, HR 0.92), Cochrane 2020 (all-cause RR 0.97), and
                # Gencer 2021 (AF HR 1.49 above 1 g/d).
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/33190147/",
                    "https://pubmed.ncbi.nlm.nih.gov/34612056/",
                ),
            ),
            "taurine_500_topup": make_spec(
                "taurine_500_topup",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization="Very small because this is only a top-up on top of Longevity Mix, not a full taurine intervention.",
                rationale="The marginal increment from 1.5g to 2g should not look large.",
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/34039357/",
                    "https://pubmed.ncbi.nlm.nih.gov/39796489/",
                ),
            ),
            "urolithin_a_500": make_spec(
                "urolithin_a_500",
                observed_hr=1.0,
                log_sd=0.07,
                qol_annual=0.0003,
                qol_years=12,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Exercise-recovery utility is anchored to a mild motor-impairment fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.015,
                personalization="I kept a small functional upside for exercise recovery / mitochondria, but not enough to justify a major QALY number.",
                rationale="Urolithin A is plausible but still early and expensive.",
            ),
            "ergothioneine_5": make_spec(
                "ergothioneine_5",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization="Near zero because most of the case is still observational and nutrient-status based.",
                rationale="Interesting biomarker story, weak supplement-level clinical story.",
            ),
            "quercetin_500": make_spec(
                "quercetin_500",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0003,
                qol_years=10,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Symptom/function utility is anchored to a mild motor-impairment fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.012,
                personalization="Kept small because the best case is symptom relief in inflammatory/viral-persistence settings, not generic prevention.",
                rationale="Quercetin might matter in the right symptom cluster, but not as a broad longevity capsule.",
            ),
            "sulforaphane_20_extra": make_spec(
                "sulforaphane_20_extra",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization="Incremental-only because food and the bundled broccoli seed extract may already supply some sulforaphane.",
                rationale="The extra dose is mostly mechanistic optimism.",
            ),
            "pterostilbene_50": make_spec(
                "pterostilbene_50",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.002,
                high_qaly=0.008,
                personalization="Near zero because this is still a resveratrol-family hypothesis, not a robust human outcome intervention.",
                rationale="Little reason to assign a meaningful QALY effect.",
            ),
            "egcg_400": risk_factor_spec(
                "egcg_400",
                person,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.01,
                personalization=(
                    f"{ldl_text(person)} {risk_factor_fall_text('egcg_400', person)}"
                ),
                rationale=(
                    "Green tea lowered LDL cholesterol by 4.6 mg/dL in trials. "
                    f"{SURROGATE_NOTE} The risk of liver injury from high-dose extracts "
                    "counts against it. Studies of people who drink green tea don't count, "
                    "because those people differ in other ways too."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/32434539/",
                    *RISK_SLOPE_SOURCES,
                ),
            ),
            "berberine_500": make_spec(
                "berberine_500",
                observed_hr=math.exp(math.log(0.98) * metabolic_multiplier),
                log_sd=0.08,
                qol_annual=-0.0005,
                qol_years=10,
                general_qol_utility_weight_ids=GUT_QOL,
                general_qol_lineage_note=(
                    "Negative utility is anchored to an IBS fallback disability weight for GI burden."
                ),
                low_qaly=-0.02,
                high_qaly=0.01,
                personalization=(
                    "The evidence for benefit comes from trials in people with "
                    "diabetes. Diabetes raises starting risk. The model gives "
                    "berberine no extra trial benefit for diabetes and counts "
                    "digestive side effects separately."
                ),
                rationale="Berberine is not an attractive intervention without diabetes or high lipids.",
            ),
            "alpha_lipoic_acid_300": make_spec(
                "alpha_lipoic_acid_300",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization="Near zero because the best-supported use case is diabetic neuropathy.",
                rationale="Weak general-prevention case.",
            ),
            "pqq_20": make_spec(
                "pqq_20",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization="Mostly a mitochondrial-biomarker bet with little direct human utility evidence.",
                rationale="Should be near zero unless future evidence improves materially.",
            ),
            "tmg_1g": make_spec(
                "tmg_1g",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.005,
                personalization="Tiny because this is mostly a methylation-support adjunct, not a clinically demonstrated intervention.",
                rationale="Hard to justify more than noise-level utility.",
            ),
            "ashwagandha_600": make_spec(
                "ashwagandha_600",
                observed_hr=1.0,
                log_sd=0.07,
                qol_annual=0.0012 * stress_multiplier,
                qol_years=10,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Stress/sleep utility is anchored to insomnia/anxiety disability weights; "
                    "component sleep relief is modeled separately."
                ),
                sleep_component_relief={
                    "duration": 0.05,
                    "quality": 0.12,
                    "daytime": 0.12,
                },
                low_qaly=-0.015,
                high_qaly=0.04,
                personalization="Kept positive because trials show symptomatic benefit for stress and poor sleep.",
                rationale="Ashwagandha is best modeled as a stress/sleep/QOL intervention with non-zero rare downside.",
            ),
            "lions_mane_1g": make_spec(
                "lions_mane_1g",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0006,
                qol_years=15,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Cognition/function utility is anchored to a mild motor-impairment fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.015,
                personalization="Small only: human evidence is mainly cognition/mood signal, not durable prevention.",
                rationale="Lion’s Mane is plausible as a small cognitive/QOL bet, not a large life-extension lever.",
            ),
            "black_seed_oil_1g": make_spec(
                "black_seed_oil_1g",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization="Kept near zero because evidence remains mostly biomarker and specialty-population work.",
                rationale="Interesting anti-inflammatory profile, weak quantified personal-health case.",
            ),
            "cistanche_200": make_spec(
                "cistanche_200",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.00075,
                qol_years=15,
                general_qol_utility_weight_ids=FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Performance/recovery utility is anchored to a mild motor-impairment fallback weight."
                ),
                low_qaly=0.0,
                high_qaly=0.02,
                personalization="Small positive through possible exercise/recovery utility, not because I trust a direct longevity story.",
                rationale="Cistanche is a plausible functional-performance bet with weak hard-outcome evidence.",
            ),
            "nmn_500": make_spec(
                "nmn_500",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization="Near zero because NR/NMN remain mostly NAD-biomarker interventions in humans.",
                rationale="Mechanistic appeal is stronger than demonstrated clinical value.",
            ),
            "ghk_cu": make_spec(
                "ghk_cu",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization="Modeled as flat because aesthetic/skin appearance utility is not currently represented in the public-health QALY reference case.",
                rationale="Topical GHK-Cu may help skin appearance, but I am not assigning generic healthspan QALYs without a mapped utility domain.",
            ),
            "vitamin_c_500_extra": make_spec(
                "vitamin_c_500_extra",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.002,
                high_qaly=0.005,
                personalization="Incremental vitamin C on top of adequate intake should be near flat.",
                rationale="No reason to expect much marginal benefit here.",
            ),
            "zinc_carnosine_75": make_spec(
                "zinc_carnosine_75",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0002,
                qol_years=10,
                general_qol_utility_weight_ids=UPPER_GI_QOL,
                general_qol_lineage_note=(
                    "Upper-GI symptom utility is anchored to a reflux fallback disability weight."
                ),
                low_qaly=0.0,
                high_qaly=0.006,
                personalization="Useful mainly if you have a real GI barrier/irritation problem; otherwise near zero.",
                rationale="Zinc carnosine is a phenotype-specific gut-symptom intervention, not a broad longevity tool.",
            ),
            "probiotic_daily": make_spec(
                "probiotic_daily",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0004,
                qol_years=10,
                general_qol_utility_weight_ids=GUT_QOL,
                general_qol_lineage_note=(
                    "Gut-comfort utility is anchored to an IBS fallback disability weight."
                ),
                low_qaly=-0.002,
                high_qaly=0.01,
                personalization=(
                    "Downweighted because the best evidence is for specific GI conditions, "
                    "so most of the plausible value here is small symptomatic upside."
                ),
                rationale=(
                    "Daily probiotics are reasonable to test for GI comfort, but the broad long-run health case is weak "
                    "and the marginal value on top of other gut supplements should be small."
                ),
                sources=(
                    "https://www.sportsresearch.store/products/probiotic-60-billion",
                    "https://pubmed.ncbi.nlm.nih.gov/24230488/",
                    "https://pubmed.ncbi.nlm.nih.gov/41233756/",
                ),
            ),
            "apap_nightly": make_spec(
                "apap_nightly",
                qol_annual=0.0002,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Residual mask/convenience-adjusted utility is anchored to sleep-apnoea/"
                    "insomnia fallback weights; main sleep benefit is modeled separately."
                ),
                low_qaly=0.0,
                high_qaly=0.15,
                personalization=pap_personalization(
                    sleep_study, sleep_airway["upper_airway_probability"]
                ),
                rationale=(
                    "With confirmed OSA, PAP is the most evidence-backed next sleep intervention by a wide margin."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/31806413/",
                    "https://aasm.org/wp-content/uploads/2019/11/Treatment-OSA-with-PAP-Patient-Guide.pdf",
                    "https://pubmed.ncbi.nlm.nih.gov/30736887/",
                ),
            ),
            "oral_appliance_custom": make_spec(
                "oral_appliance_custom",
                qol_annual=0.0002,
                qol_years=10,
                general_qol_utility_weight_ids=AIRWAY_SLEEP_QOL,
                general_qol_lineage_note=(
                    "Residual appliance-convenience utility is anchored to sleep-apnoea/"
                    "insomnia fallback weights; main sleep benefit is modeled separately."
                ),
                low_qaly=0.0,
                high_qaly=0.10,
                personalization=oral_appliance_personalization(
                    sleep_study, sleep_airway["upper_airway_probability"]
                ),
                rationale=(
                    "Custom oral appliance should usually underperform PAP on efficacy but can still be a credible option in mild OSA, especially if you prefer non-PAP treatment."
                ),
                sources=(
                    "https://aasm.org/aasm-and-aadsm-issue-new-joint-clinical-practice-guideline-for-oral-appliance-therapy/",
                    "https://pubmed.ncbi.nlm.nih.gov/26094920/",
                    "https://pubmed.ncbi.nlm.nih.gov/32665778/",
                ),
            ),
            "doxepin_3mg": make_spec(
                "doxepin_3mg",
                qol_annual=0.0011 * stress_multiplier,
                qol_years=8,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual insomnia/stress utility is anchored to insomnia/anxiety disability "
                    "weights; component sleep relief is modeled separately."
                ),
                low_qaly=-0.01,
                high_qaly=0.04,
                personalization=(
                    "Modeled as a better-targeted sleep-maintenance bridge than trazodone, but still with some hangover and respiratory caution rather than assuming it is free upside."
                ),
                rationale=(
                    "Low-dose doxepin has better insomnia-guideline support than trazodone for sleep maintenance, but it remains a symptom treatment rather than an airway fix."
                ),
                sources=(
                    "https://aasm.org/resources/pdf/pharmacologictreatmentofinsomnia.pdf",
                    "https://www.accessdata.fda.gov/drugsatfda_docs/label/2010/022036lbl.pdf",
                ),
            ),
            "daridorexant_25mg": make_spec(
                "daridorexant_25mg",
                qol_annual=0.0013 * stress_multiplier,
                qol_years=8,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual insomnia/stress utility is anchored to insomnia/anxiety disability "
                    "weights; component sleep relief is modeled separately."
                ),
                low_qaly=-0.005,
                high_qaly=0.05,
                personalization=(
                    "Modeled as the cleanest trazodone replacement candidate because it targets maintenance insomnia and has direct mild-to-moderate OSA respiratory-safety evidence, but its cost is brutal."
                ),
                rationale=(
                    "Daridorexant looks like a more evidence-aligned insomnia alternative than trazodone in mild OSA, especially if you want less generic sedation."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/35065036/",
                    "https://pubmed.ncbi.nlm.nih.gov/33305817/",
                    "https://pubmed.ncbi.nlm.nih.gov/39543812/",
                ),
            ),
            "lemborexant_5mg": make_spec(
                "lemborexant_5mg",
                qol_annual=0.00145 * stress_multiplier,
                qol_years=8,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual insomnia/stress utility is anchored to insomnia/anxiety disability "
                    "weights; component sleep relief is modeled separately."
                ),
                low_qaly=-0.005,
                high_qaly=0.055,
                personalization=(
                    "Modeled as a strong maintenance-insomnia candidate with actual OSA respiratory-safety data, "
                    "but probably a bit more next-day drag than daridorexant."
                ),
                rationale=(
                    "Lemborexant looks like a credible evidence-based trazodone alternative in mild OSA, with stronger sleep-maintenance efficacy than doxepin "
                    "and less respiratory discomfort than suvorexant."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/32585700/",
                    "https://pubmed.ncbi.nlm.nih.gov/32187781/",
                    "https://pubmed.ncbi.nlm.nih.gov/37677076/",
                    "https://pubmed.ncbi.nlm.nih.gov/40848323/",
                ),
            ),
            "suvorexant_10mg": make_spec(
                "suvorexant_10mg",
                qol_annual=0.0012 * stress_multiplier,
                qol_years=8,
                general_qol_utility_weight_ids=SLEEP_RESIDUAL_QOL,
                general_qol_lineage_note=(
                    "Residual insomnia/stress utility is anchored to insomnia/anxiety disability "
                    "weights; component sleep relief is modeled separately."
                ),
                low_qaly=-0.008,
                high_qaly=0.045,
                personalization=(
                    "Modeled as meaningfully better than trazodone on mechanism, but with more OSA-specific respiratory caution and next-day somnolence risk "
                    "than daridorexant or lemborexant."
                ),
                rationale=(
                    "Suvorexant is still a plausible maintenance-insomnia option, but the respiratory-safety story in OSA is less clean, "
                    "so it ranks below the other DORAs."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/27397664/",
                    "https://pubmed.ncbi.nlm.nih.gov/26194728/",
                    "https://pubmed.ncbi.nlm.nih.gov/39543812/",
                    "https://www.drugs.com/pro/belsomra.html",
                ),
            ),
            **build_exercise_specs(baseline, context),
            "traditional_sauna_4x_week": make_spec(
                "traditional_sauna_4x_week",
                observed_hr=1.0,
                log_sd=0.08,
                qol_annual=0.0008,
                qol_years=15,
                general_qol_utility_weight_ids=STRESS_QOL + FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Relaxation/recovery utility is anchored to mild anxiety and functional "
                    "impairment fallback weights."
                ),
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=(
                    ex.exercise_routine_summary(
                        *exercise_inputs_from_baseline(baseline, context)
                    )
                    + " I treat sauna as a modest relaxation/recovery and BP-surrogate intervention rather than as a real direct-longevity claim."
                ),
                rationale=(
                    "Traditional dry sauna is the most plausible of the classic biohacker add-ons, but the credible benefit still looks modest."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/25705824/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC9394774/",
                ),
            ),
            "infrared_sauna_4x_week": make_spec(
                "infrared_sauna_4x_week",
                observed_hr=1.0,
                log_sd=0.07,
                qol_annual=0.00035,
                qol_years=10,
                general_qol_utility_weight_ids=STRESS_QOL + FUNCTION_QOL,
                general_qol_lineage_note=(
                    "Relaxation/recovery utility is anchored to mild anxiety and functional "
                    "impairment fallback weights."
                ),
                low_qaly=0.0,
                high_qaly=0.015,
                personalization=(
                    "I treat infrared sauna as a weaker recovery/relaxation analog to traditional dry sauna rather than as an equivalent longevity intervention."
                ),
                rationale=(
                    "Infrared sauna may help relaxation or recovery a bit, but the evidence is materially weaker than for Finnish-style dry sauna."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/41049507/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC9394774/",
                ),
            ),
            "hbot_60sessions": make_spec(
                "hbot_60sessions",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=5,
                low_qaly=-0.01,
                high_qaly=0.01,
                personalization=(
                    "I am treating HBOT as a high-cost surrogate-biomarker play with uncertain persistence, not as a demonstrated healthy-aging intervention."
                ),
                rationale=(
                    "Interesting but weakly grounded for a healthy adult; the evidence does not justify a large QALY estimate."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/35649312/",
                    "https://www.fda.gov/medical-devices/letters-health-care-providers/follow-instructions-safe-use-hyperbaric-oxygen-therapy-devices-letter-health-care-providers",
                ),
            ),
            "bpc157_cycle": make_spec(
                "bpc157_cycle",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=2,
                low_qaly=-0.01,
                high_qaly=0.005,
                personalization=(
                    "Without a concrete injury or ulcer-healing phenotype, BPC-157 is mostly gray-market uncertainty and injection burden."
                ),
                rationale=(
                    "For a healthy user, BPC-157 should be modeled as near-zero or slightly negative until real human efficacy and product-quality evidence improve."
                ),
                sources=(
                    "https://index.mirasmart.com/AAOS2025/PDFfiles/AAOS2025-009087.PDF",
                    "https://www.fda.gov/drugs/human-drug-compounding/understanding-risks-compounded-drugs",
                ),
            ),
            "tb500_cycle": make_spec(
                "tb500_cycle",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=2,
                low_qaly=-0.012,
                high_qaly=0.004,
                personalization=(
                    "This is even more speculative than BPC-157 in the absence of a specific recovery use case."
                ),
                rationale=(
                    "TB-500 looks like a gray-market hypothesis stack component, not a credible general-health intervention."
                ),
                sources=(
                    "https://www.fda.gov/drugs/human-drug-compounding/understanding-risks-compounded-drugs",
                ),
            ),
            # Blueprint Longevity Mix actives added to the catalog in 4bf5a610.
            # These are sparse specs: they declare only the QALY sanity range and, for
            # four of them, the years, and inherit every evidence field (HR, log_sd, confounding prior, QoL,
            # sources, rationale) from the cited CatalogEntry via resolve_stack_spec,
            # so nothing is fabricated here. Four are modeled-null (catalog HR=1.0),
            # so their years only set how long the mix is bought: ten, as for the
            # other ingredients sold only in the mix, and not the catalog's default of 40.
            # L-theanine carries a small cited QoL term but no mortality signal. Magnesium
            # citrate is no such spec: it is valued by its blood-pressure effect.
            "caakg_2000": make_spec(
                "caakg_2000", qol_years=10, low_qaly=-0.01, high_qaly=0.01
            ),
            "glucosamine_sulfate_750": make_spec(
                "glucosamine_sulfate_750", qol_years=10, low_qaly=-0.01, high_qaly=0.15
            ),
            "glutathione_250": make_spec(
                "glutathione_250", qol_years=10, low_qaly=-0.01, high_qaly=0.01
            ),
            "l_lysine_1000": make_spec(
                "l_lysine_1000", qol_years=10, low_qaly=-0.01, high_qaly=0.01
            ),
            "l_theanine_200": make_spec(
                "l_theanine_200", low_qaly=-0.01, high_qaly=0.05
            ),
            "magnesium_citrate_150": risk_factor_spec(
                "magnesium_citrate_150",
                person,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.01,
                personalization=(
                    f"{pressure} {risk_factor_fall_text('magnesium_citrate_150', person)}"
                ),
                rationale=(
                    "A small blood-pressure item. In trials with a median dose of 365 mg a "
                    "day systolic pressure fell by 3.0 mm Hg in people with hypertension "
                    "and by 0.6, which was not significant, in people with normal pressure. "
                    "The 150 mg in the mix get their part of that by dose. Together with "
                    f"other magnesium they get the whole fall at most. {SURROGATE_NOTE}"
                ),
                sources=(
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC12529988/",
                    *RISK_SLOPE_SOURCES,
                ),
            ),
            # Standalone bedtime L-theanine (added 2026-09-23). A sparse spec:
            # every model field, including the provisional sleep relief, comes
            # from the catalog entry, which reads optiqal/provisional_params.py.
            L_THEANINE_BEDTIME_ID: make_spec(
                L_THEANINE_BEDTIME_ID,
                low_qaly=L_THEANINE_BEDTIME_SANITY_RANGE[0],
                high_qaly=L_THEANINE_BEDTIME_SANITY_RANGE[1],
            ),
            # Eight Sleep Pod 6 upgrade (added 2026-09-24). Sparse spec: the
            # provisional relief, airway weights, cost and device life all come
            # from the catalog entry, which reads optiqal/provisional_params.py.
            EIGHT_SLEEP_POD6_UPGRADE_ID: make_spec(
                EIGHT_SLEEP_POD6_UPGRADE_ID,
                low_qaly=EIGHT_SLEEP_POD6_SANITY_RANGE[0],
                high_qaly=EIGHT_SLEEP_POD6_SANITY_RANGE[1],
            ),
        },
    )


def about(row: Mapping[str, Any]) -> str:
    """What a printed price starts with when it rests on an estimated one."""
    return "about " if row.get("price_is_estimate") else ""


def estimated_price_lines(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """Names the items at an estimated price, which a stack's total can't show."""
    names = [str(item["name"]) for item in items if about(item)]
    if not names:
        return []
    return [
        "",
        "These items come in a product with no known price, so their prices are "
        "estimates, and so is the cost of a stack that holds one: "
        f"{', '.join(names)}. The optimizer weighs each of them on its own, also where "
        "several come in one product.",
    ]


def shared_product_lines(state: Mapping[str, Any]) -> list[str]:
    """What each product that supplies items of the stack costs, counted once."""
    costs = state.get("shared_product_costs") or {}
    if not costs:
        return []
    listed = [f"{name} ${cost:,.0f}" for name, cost in costs.items()]
    return [
        "",
        "Over the modeled years the stack pays once for each shared product: "
        f"{', '.join(listed)}. Dropping one of its items saves money only when "
        "nothing else in the stack needs the product for as long. So an item can look "
        "free while the whole product isn't worth its price: the Constrained Optimizer "
        "section weighs whole products.",
    ]


def format_item_cost(item: dict[str, Any]) -> str:
    """The item's own cost, or the shared product that carries it."""
    shared = item.get("shared_product")
    if shared:
        return f"in {shared['name']}"
    return f"{about(item)}${item['modeled_total_cost']:,.0f}"


def format_cost_per_qaly(item: dict[str, Any]) -> str:
    if item["total_qaly"] <= 0:
        return "net negative"
    if item.get("shared_product"):
        return "—"
    if item["modeled_total_cost"] <= 0:
        return "dominant"
    cost_per = item["cost_per_qaly"]
    return "—" if cost_per is None else f"{about(item)}${cost_per:,}"


def render_ranking_table(items: list[dict[str, Any]]) -> list[str]:
    if not items:
        return ["_None._"]
    lines = [
        "| Item | Status | Type | Total QALY | Days | Cost | $/QALY | P(harm) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in items:
        lines.append(
            f"| {item['name']} | {item['status']} | {item['display_category']} | "
            f"{item['total_qaly']:.4f} | {item['days']:.1f} | "
            f"{format_item_cost(item)} | {format_cost_per_qaly(item)} | "
            f"{item['p_harm']:.1%} |"
        )
    return lines


def cost_label(qaly: float, cost: float) -> str:
    """What a $/QALY ratio is, or why there is none ("priced": there is).

    Give it unrounded values: a gain too small to print is still a gain. Below
    1e-9 QALY (a thirtieth of a second) counts as no change. A move that gains
    nothing isn't automatically a bad one: if it frees up money, it dominates.
    """
    if qaly <= -1e-9:
        return "net negative"
    if cost < 0:
        return "dominant"
    if qaly < 1e-9:
        return "cost, no gain" if cost > 0 else "flat"
    return "priced" if cost > 0 else "free/bundled"


def value_of_keeping(qaly: float, cost: float) -> tuple[int | None, str]:
    """``($/QALY, label)`` for an item worth ``qaly`` that costs ``cost``."""
    label = cost_label(qaly, cost)
    return (round(cost / qaly) if label == "priced" else None), label


def format_drop_cost_per_qaly(row: dict[str, Any], view: str) -> str:
    """$/QALY of keeping a drop row's item, or the label saying why not.

    ``view`` is ``"in_stack"`` (given everything else in the stack: what the
    stack loses and saves without it) or ``"standalone"`` (as the only item).
    """
    label = row[f"{view}_cost_label"]
    if label != "priced":
        return label
    return f"{about(row)}${row[f'{view}_cost_per_qaly']:,}"


def format_drop_granularity(row: dict[str, Any]) -> str:
    """How a drop can actually be executed, given co-packaged ingredients."""
    if row.get("separably_droppable") is not False:
        return "on its own"
    product = row.get("supplying_product") or "shared product"
    n_others = len(row.get("co_packaged_with") or [])
    return f"only with {product} ({n_others} others)"


def render_current_stack_drop_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = [
        "| Item | Status | Drop ΔQALY | Drop days | Drop helps | In-stack $/QALY | "
        "Standalone $/QALY | Droppable | Lineage |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['status']} | {row['drop_qaly']:+.4f} | "
            f"{row['drop_days']:+.1f} | {row['p_drop_benefit']:.1%} | "
            f"{format_drop_cost_per_qaly(row, 'in_stack')} | "
            f"{format_drop_cost_per_qaly(row, 'standalone')} | "
            f"{format_drop_granularity(row)} | "
            f"{row['reference_case_status']} |"
        )
    return lines


def simulate_structured_qaly(
    spec: StackSpec,
    item_id: str,
    sleep_estimate: SleepBurdenEstimate | None = None,
    person: RiskFactorPerson | None = None,
    active_interaction_tags: tuple[str, ...] = (),
    *,
    include_sleep_relief: bool = True,
) -> dict[str, Any]:
    catalog_entry = CATALOG[item_id]
    resolved = resolve_stack_spec(spec, catalog_entry)
    if person is not None and resolved.person != person:
        raise ValueError("The item and its death rates need the same resolved person.")
    active_profile = resolved.person.profile
    profile_effect_multiplier = (
        expected_profile_effect(catalog_entry, active_profile)
        if resolved.apply_profile_effect_rules
        else 1.0
    )
    adjusted_observed_hr = profile_adjusted_observed_hr(
        resolved.observed_hr,
        profile_effect_multiplier,
    )
    if abs(adjusted_observed_hr - 1.0) < 1e-12:
        hazard_ratio = Distribution(type="point", params={"value": 1.0})
    else:
        hazard_ratio = Distribution(
            type="lognormal",
            params={
                "hr": adjusted_observed_hr,
                "log_sd": resolved.log_sd,
            },
        )
    plan = resolved.risk_factors
    intervention = Intervention(
        id=resolved.item_id,
        name=resolved.item_id,
        category="medical",
        mortality=(
            MortalityEffect(
                hazard_ratio=hazard_ratio,
                # It goes with the catalog's own ratio.
                carry_over=(
                    catalog_entry.carry_over() if spec.observed_hr is None else None
                ),
                group=catalog_entry.deaths_group,
            )
            if plan is None
            # In place of the catalog's ratio of all deaths, and not beside it.
            else plan.mortality(N_SIMULATIONS)
        ),
        heart_attacks=None if plan is None else plan.heart_attacks(N_SIMULATIONS),
        # A harm of the spec needs a source or a registration as much as the catalog's.
        harm_model=guarded_harm_effects(
            item_id, [*catalog_entry.harm_effects, *resolved.harm_effects]
        ),
        interaction_tags=list(catalog_entry.interaction_tags),
        interaction_rules=guarded_interaction_rules(catalog_entry.interaction_rules),
        # Randomized trials measured the slopes and the changes, so there is no
        # confounding to take off.
        confounding_prior=(
            ConfoundingPrior(alpha=resolved.conf_alpha, beta=resolved.conf_beta)
            if plan is None
            else None
        ),
    )
    # Evidence-guard the relief fractions BEFORE they reach the mortality
    # multiplier: sleep-relief-derived mortality benefit previously bypassed
    # every evidence adjustment (it is applied after the confounding step).
    scaled_sleep_relief = guarded_component_relief(
        effective_sleep_component_relief(
            sleep_estimate,
            resolved.sleep_component_relief,
            resolved.airway_target_weights,
        ),
        sleep_relief_evidence_for(item_id),
    )
    if not include_sleep_relief:
        scaled_sleep_relief = {}
    result, qaly_draws = simulate_qaly_profile_vectorized(
        intervention,
        active_profile,
        n_simulations=N_SIMULATIONS,
        discount_rate=QALY_DISCOUNT_RATE,
        baseline_hazard_multiplier=sleep_baseline_mortality_multiplier(sleep_estimate),
        global_intervention_hr_multiplier=sleep_intervention_mortality_hr_multiplier(
            sleep_estimate,
            scaled_sleep_relief,
        ),
        active_interaction_tags=active_interaction_tags,
        active_years=resolved.qol_years,
        random_state=(
            # Items that share one effect on deaths have the same draws of it. Their dose
            # bands go by the same random numbers too: a high risk in one is one in all.
            stable_random_seed(catalog_entry.deaths_group or item_id, "structured_qaly")
            if plan is None
            else RISK_FACTOR_SEED
        ),
        return_qaly_gains=True,
    )
    direct_harm_qaly = float(
        result.expected_harm_qalys + result.expected_interaction_harm_qalys
    )
    heart_attack_qaly = 0.0 if plan is None else result.expected_heart_attack_qalys
    mortality_qaly = float(result.mean - direct_harm_qaly - heart_attack_qaly)
    return {
        "mortality_qaly": mortality_qaly,
        "heart_attack_qaly": heart_attack_qaly,
        "direct_harm_qaly": direct_harm_qaly,
        "simulated_qaly": float(result.mean),
        "p_benefit": float(result.prob_positive),
        "p_harm": float(result.prob_negative),
        "qaly_draws": qaly_draws,
        "profile_effect_multiplier": profile_effect_multiplier,
        "effective_observed_hr": adjusted_observed_hr,
    }


PREDECLARED_RANGES_PATH = Path(__file__).parent / "data" / "predeclared_ranges_v1.json"
# Catalog items added after predeclared_ranges_v1.json was frozen. The frozen
# file is never edited to admit them; drift reporting lists them apart from
# items that are missing from the freeze without a declared reason.
ITEMS_ADDED_AFTER_RANGE_FREEZE: dict[str, str] = {
    L_THEANINE_BEDTIME_ID: (
        "2026-09-23: standalone bedtime L-theanine with provisional parameters; "
        "its spec range was declared after the freeze."
    ),
    EIGHT_SLEEP_POD6_UPGRADE_ID: (
        "2026-09-24: Eight Sleep Pod 6 upgrade with provisional parameters; "
        "its spec range was declared after the freeze."
    ),
}


def load_predeclared_ranges() -> dict[str, Any]:
    """Frozen per-item ranges, kept outside this file so the range check is a
    real precommitment rather than a same-file consistency check."""
    return json.loads(PREDECLARED_RANGES_PATH.read_text())


def predeclared_range_drift(estimates: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare live spec ranges and outcomes against the frozen range file."""
    frozen = load_predeclared_ranges()
    frozen_ranges = frozen.get("ranges", {})
    edited: list[str] = []
    outside_frozen: list[str] = []
    unfrozen: list[str] = []
    added_after_freeze: list[str] = []
    for item in estimates:
        item_id = str(item["id"])
        pair = frozen_ranges.get(item_id)
        if pair is None:
            if item_id in ITEMS_ADDED_AFTER_RANGE_FREEZE:
                added_after_freeze.append(item_id)
            else:
                unfrozen.append(item_id)
            continue
        low, high = float(pair[0]), float(pair[1])
        if not (
            math.isclose(low, float(item["range_low_qaly"]), abs_tol=1e-9)
            and math.isclose(high, float(item["range_high_qaly"]), abs_tol=1e-9)
        ):
            edited.append(item_id)
        if not (low <= float(item["total_qaly"]) <= high):
            outside_frozen.append(item_id)
    return {
        "frozen_at": frozen.get("frozen_at"),
        "frozen_from": frozen.get("frozen_from"),
        "ranges_edited_since_freeze": edited,
        "items_outside_frozen_range": outside_frozen,
        "items_missing_from_freeze": unfrozen,
        "items_added_after_freeze": added_after_freeze,
    }


def qol_evidence_guard_summary(estimates: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate what the QoL evidence guard removed, for transparency."""
    general_claimed = general_effective = 0.0
    sleep_claimed = sleep_effective = 0.0
    n_general = n_sleep = 0
    for item in estimates:
        payload = item.get("qol_evidence") or {}
        if payload.get("general_qol") is not None:
            n_general += 1
            general_claimed += float(payload["general_qol_claimed_qaly"])
            general_effective += float(item["general_qol_qaly"])
        if payload.get("sleep_relief") is not None:
            n_sleep += 1
            sleep_claimed += float(payload["sleep_qol_claimed_qaly"])
            sleep_effective += float(item["sleep_qol_qaly"])
    return {
        "n_general_claims_guarded": n_general,
        "n_sleep_claims_guarded": n_sleep,
        "general_qol_claimed_qaly": round(general_claimed, 4),
        "general_qol_effective_qaly": round(general_effective, 4),
        "sleep_qol_claimed_qaly": round(sleep_claimed, 4),
        "sleep_qol_effective_qaly": round(sleep_effective, 4),
    }


def unsourced_harm_summary(estimates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every harm term that is not sourced, with the multiplier it took."""
    rows: list[dict[str, Any]] = []
    for item in estimates:
        for harm in item.get("harm_evidence") or []:
            if harm["classification"] == "sourced":
                continue
            rows.append(
                {
                    "item_id": item["id"],
                    "harm_id": harm["id"],
                    "kind": harm["kind"],
                    "classification": harm["classification"],
                    "basis": harm["basis"],
                    "multiplier": harm["multiplier"],
                }
            )
    return rows


def _unsourced_harm_marks(item: dict[str, Any]) -> tuple[str, str]:
    """Dagger marks for the Direct Harm and QOL columns of the ranking table."""
    unsourced = [
        harm
        for harm in item.get("harm_evidence") or []
        if harm["classification"] not in ("sourced", "registered")
    ]
    harm_mark = "†" if any(h["kind"] != "negative_qol" for h in unsourced) else ""
    qol_mark = "†" if any(h["kind"] == "negative_qol" for h in unsourced) else ""
    return harm_mark, qol_mark


def protocol_sleep_estimate_from_baseline_dict(
    baseline: dict[str, Any],
) -> SleepBurdenEstimate:
    """Rebuild the personalized sleep estimate from a load_baseline() payload."""
    derived = baseline["derived"]
    sleep_estimate = SleepBurdenEstimate(
        component_burdens={
            key: float(value)
            for key, value in derived.get("sleep_component_burdens", {}).items()
        },
        component_losses={
            key: float(value)
            for key, value in derived.get("sleep_component_losses", {}).items()
        },
        annual_qaly_loss=float(derived.get("sleep_burden_annual_qaly", 0.0)),
        mortality_signal=float(derived.get("sleep_mortality_signal", 0.0)),
        breathing_mortality_gate=float(
            derived.get("sleep_breathing_mortality_gate", 0.0)
        ),
        airway=None,
        component_utility_weight_ids={
            key: str(value)
            for key, value in (
                derived.get("sleep_component_utility_weight_ids") or {}
            ).items()
        },
    )
    airway = derived.get("sleep_airway") or {}
    if airway:
        sleep_estimate = SleepBurdenEstimate(
            component_burdens=sleep_estimate.component_burdens,
            component_losses=sleep_estimate.component_losses,
            annual_qaly_loss=sleep_estimate.annual_qaly_loss,
            mortality_signal=sleep_estimate.mortality_signal,
            breathing_mortality_gate=sleep_estimate.breathing_mortality_gate,
            airway=AirwayContributorEstimate(
                upper_airway_probability=float(
                    airway.get("upper_airway_probability", 0.0)
                ),
                nasal_inflammation_probability=float(
                    airway.get("nasal_inflammation_probability", 0.0)
                ),
                mucus_probability=float(airway.get("mucus_probability", 0.0)),
                response_signal=float(derived.get("airway_response_signal", 0.0)),
            ),
            component_utility_weight_ids=sleep_estimate.component_utility_weight_ids,
        )
    return sleep_estimate


def estimate_item(
    item: dict[str, Any],
    spec: StackSpec,
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
    active_interaction_tags: tuple[str, ...] = (),
    include_draws: bool = False,
) -> dict[str, Any]:
    context = resolved_context(context, baseline)
    resolved = resolve_stack_spec(spec, CATALOG[item["id"]])
    if resolved.person != context.person:
        raise ValueError(
            "Build the item and its death rates for the same resolved person."
        )
    effective_residual = apply_sleep_residual_rule(
        item["id"],
        resolved.qol_annual,
        context.residual_mode,
        sleep_component_relief=resolved.sleep_component_relief,
    )
    if effective_residual != resolved.qol_annual:
        resolved = replace(
            resolved,
            qol_annual=effective_residual,
            general_qol_utility_weight_ids=(),
            general_qol_lineage_note="Sleep-only outcomes are counted in component relief; no separate general-QoL claim.",
        )
    sleep_estimate = protocol_sleep_estimate_from_baseline_dict(baseline)
    simulated = simulate_structured_qaly(
        spec,
        item["id"],
        sleep_estimate=sleep_estimate,
        person=context.person,
        active_interaction_tags=active_interaction_tags,
    )
    mortality_qaly = simulated["mortality_qaly"]
    heart_attack_qaly = simulated.get("heart_attack_qaly", 0.0)
    direct_harm_qaly = simulated["direct_harm_qaly"]
    plan = resolved.risk_factors

    # General-QoL evidence guard: gains take the benefit guard and losses the
    # harm guard (harm_annotations). An item with both is guarded part by part.
    general_evidence = general_qol_evidence_for(
        item["id"],
        residual_mode=context.residual_mode,
        sleep_component_relief=resolved.sleep_component_relief,
    )
    qol_factor = discount_factor(resolved.qol_years)
    claimed_gain_qaly = max(resolved.qol_annual, 0.0) * qol_factor
    # The spec's yearly value stands in for the catalog's named gains, not for its
    # named losses.
    named_loss = sum(
        min(effect.annual_qaly.mean, 0.0) for effect in CATALOG[item["id"]].qol_effects
    )
    claimed_loss_qaly = (
        min(resolved.qol_annual, 0.0) - resolved.qol_penalty_annual + named_loss
    ) * qol_factor
    general_qol_claimed_qaly = claimed_gain_qaly + claimed_loss_qaly
    gain_evidence = general_evidence if claimed_gain_qaly > 0 else None
    loss_evidence = (
        harm_guard(negative_qol_evidence(item["id"])) if claimed_loss_qaly < 0 else None
    )
    general_gain_qaly = claimed_gain_qaly * (
        1.0 if gain_evidence is None else gain_evidence.multiplier_mean
    )
    general_loss_qaly = claimed_loss_qaly * (
        1.0 if loss_evidence is None else loss_evidence.multiplier_mean
    )
    general_qol_qaly = general_gain_qaly + general_loss_qaly

    # Sleep-relief evidence guard: relief fractions are pure evidence claims
    # (personal severity is measured upstream), so they take the full
    # published_delta transport prior — and the guarded fractions feed both
    # the QoL leg here and the mortality multiplier in
    # simulate_structured_qaly.
    sleep_evidence = sleep_relief_evidence_for(item["id"])
    unguarded_sleep_relief = effective_sleep_component_relief(
        sleep_estimate,
        resolved.sleep_component_relief,
        resolved.airway_target_weights,
    )
    scaled_sleep_relief = guarded_component_relief(
        unguarded_sleep_relief,
        sleep_evidence,
    )
    sleep_qol_claimed_annual = estimate_sleep_relief_annual_qaly(
        sleep_estimate,
        unguarded_sleep_relief,
    )
    sleep_qol_annual = estimate_sleep_relief_annual_qaly(
        sleep_estimate,
        scaled_sleep_relief,
    )
    sleep_baseline_hazard_multiplier = sleep_baseline_mortality_multiplier(
        sleep_estimate
    )
    sleep_mortality_hr_multiplier = sleep_intervention_mortality_hr_multiplier(
        sleep_estimate,
        scaled_sleep_relief,
    )
    # Paired same-seed counterfactual isolates the direct-HR mortality leg.
    # Harms and baseline sleep hazard are unchanged. Avoid a second simulation
    # when the guarded sleep relief has no mortality pathway.
    without_relief = simulated
    if sleep_mortality_hr_multiplier != 1.0:
        without_relief = simulate_structured_qaly(
            spec,
            item["id"],
            sleep_estimate=sleep_estimate,
            person=context.person,
            active_interaction_tags=active_interaction_tags,
            include_sleep_relief=False,
        )
    direct_mortality_qaly = without_relief["mortality_qaly"]
    sleep_mortality_qaly = mortality_qaly - direct_mortality_qaly
    sleep_qol_qaly = sleep_qol_annual * discount_factor(resolved.qol_years)
    sleep_overlap = {
        "relief": dict(scaled_sleep_relief),
        "annual_losses": dict(sleep_estimate.component_losses),
        "component_qol_qaly": {
            component: sleep_estimate.component_losses.get(component, 0.0)
            * relief
            * discount_factor(resolved.qol_years)
            for component, relief in scaled_sleep_relief.items()
        },
        "qol_years": resolved.qol_years,
        "sleep_mortality_qaly": sleep_mortality_qaly,
        "mortality_weights": {
            component: estimate_sleep_mortality_relief_fraction(
                sleep_estimate, {component: 1.0}
            )
            for component in sleep_estimate.component_burdens
        },
        "mortality_year_weights": mortality_exposure_weights(
            context.profile, sleep_baseline_hazard_multiplier, QALY_DISCOUNT_RATE
        )
        if sleep_mortality_qaly > 0
        else [],
    }
    general_qol_draws = np.zeros(N_SIMULATIONS)
    if general_gain_qaly != 0:
        general_qol_draws = general_qol_draws + _evidence_scaled_draws(
            general_gain_qaly,
            item_id=item["id"],
            component="general_qol",
            evidence_quality=CATALOG[item["id"]].evidence_quality,
            evidence=gain_evidence,
        )
    if loss_evidence is not None:
        general_qol_draws = general_qol_draws + general_loss_qaly * guess_multipliers(
            negative_qol_guess(item["id"]), N_SIMULATIONS
        )
    elif general_loss_qaly != 0:
        general_qol_draws = general_qol_draws + _evidence_scaled_draws(
            general_loss_qaly,
            item_id=item["id"],
            component="general_qol_penalty" if general_gain_qaly > 0 else "general_qol",
            evidence_quality=CATALOG[item["id"]].evidence_quality,
            evidence=None,
        )
    sleep_qol_draws = _evidence_scaled_draws(
        sleep_qol_qaly,
        item_id=item["id"],
        component="sleep_qol",
        evidence_quality=CATALOG[item["id"]].evidence_quality,
        evidence=sleep_evidence if sleep_qol_qaly > 0 else None,
    )
    qol_qaly = float(np.mean(general_qol_draws + sleep_qol_draws))
    # What an item gains through LDL or blood pressure composes by itself
    # (``cardiometabolic.risk_draws``), so the overlap pools don't see it.
    pooled_mortality_qaly = max(direct_mortality_qaly, 0.0) if plan is None else 0.0
    # Deaths that better sleep prevents must not hide the ones the item causes.
    mortality_gain_qaly = pooled_mortality_qaly + max(sleep_mortality_qaly, 0.0)
    benefit_qaly = mortality_gain_qaly + max(qol_qaly - general_loss_qaly, 0.0)
    qaly_draws = simulated["qaly_draws"].plus(general_qol_draws).plus(sleep_qol_draws)
    risk_factors = None
    if plan is not None:
        setting = RiskSetting(
            ldl=plan.person.ldl,
            profile=context.profile,
            hazard_multiplier=sleep_baseline_hazard_multiplier,
            discount_rate=QALY_DISCOUNT_RATE,
            n_draws=N_SIMULATIONS,
        )
        risk_factors = estimate_payload(plan, setting, years=resolved.qol_years)
        if without_relief is not simulated:
            # The deaths that better sleep prevents aren't in a stack's combined value.
            qaly_draws = qaly_draws.plus(
                qaly_draws.risk_factor_gain
                - without_relief["qaly_draws"].risk_factor_gain
            )
        # As a stack works it out, so that it is the same number in both.
        member = Member(item["id"], plan.effect, resolved.qol_years)
        qaly_draws = replace(qaly_draws, risk_factor_gain=risk_draws([member], setting))
    if qaly_draws.has_shared_parts:
        qaly_draws = in_latent_order_beside_shared_parts(
            item["id"],
            qaly_draws,
            plan.person.hypertension if plan is not None else None,
        )
    total_draws = qaly_draws.net()
    total_qaly = float(np.mean(total_draws))
    p_benefit = chance_of_gain(total_draws)
    p_harm = chance_of_loss(total_draws)
    sticker_input, shared_product, price_is_estimate = item_price(
        item["id"], item.get("annual_cost"), baseline
    )
    sticker_annual_cost, patient_annual_cost = item_annual_costs(
        item["id"], sticker_input, context.insurance
    )
    total_cost = modeled_total_cost(patient_annual_cost, resolved.qol_years)
    if shared_product is not None:
        product_annual_cost = max(
            item_annual_costs(member, shared_product.annual_cost, context.insurance)[1]
            for member in shared_product.item_ids
        )
        shared_product = {
            "name": shared_product.name,
            "sticker_annual_cost": shared_product.annual_cost,
            "annual_cost": product_annual_cost,
            # In whole cents, like an item's own cost, so that the prices shown add up.
            "modeled_total_cost": round(
                modeled_total_cost(product_annual_cost, resolved.qol_years), 2
            ),
        }
    item_cost_per_qaly = cost_per_qaly(total_cost, total_qaly)
    qaly_lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=mortality_qaly,
        direct_harm_qaly=direct_harm_qaly,
        general_qol_qaly=general_qol_qaly,
        sleep_qol_qaly=sleep_qol_qaly,
        heart_attack_qaly=heart_attack_qaly,
        direct_harm_lineage=item_harm_utility_lineage(
            item["id"], active_interaction_tags, resolved.harm_effects
        ),
        sleep_lineage=sleep_utility_lineage(sleep_estimate, scaled_sleep_relief),
    )

    harm_evidence = item_harm_evidence_payload(
        item["id"],
        [*CATALOG[item["id"]].harm_effects, *resolved.harm_effects],
        triggered_interaction_rules(item["id"], active_interaction_tags),
        negative_qol_claimed=claimed_loss_qaly < 0,
    )
    estimate = {
        "id": item["id"],
        "name": item["name"],
        "status": item.get("status"),
        "category": item.get("category"),
        "display_category": item.get("display_category"),
        # ``annual_cost`` is what the model charges (patient cost under
        # ``context.insurance``); the sticker stays alongside it so any
        # insurance discount is auditable.
        "annual_cost": patient_annual_cost,
        "sticker_annual_cost": sticker_annual_cost,
        "patient_annual_cost": patient_annual_cost,
        # True when nobody has a price for what it is bought as (``item_price``).
        "price_is_estimate": price_is_estimate,
        "insurance_context": context.insurance.name,
        "modeled_total_cost": round(total_cost, 2),
        # The capsule or powder this ingredient comes in, if the catalog has a price
        # for it. That is not in the item's own cost: a state pays it once.
        "shared_product": shared_product,
        # What the item is bought as, for labels only: nothing is priced by it.
        "_supplying_product": product_name(
            item["id"], item.get("annual_cost"), baseline
        ),
        "cost_per_qaly": (
            None if item_cost_per_qaly is None else round(item_cost_per_qaly)
        ),
        "time_of_day": item.get("time_of_day"),
        "mortality_qaly": round(mortality_qaly, 4),
        "heart_attack_qaly": round(heart_attack_qaly, 4),
        "direct_harm_qaly": round(direct_harm_qaly, 4),
        # The part of it that only a person who starts the item is charged.
        "starting_harm_qaly": round(
            0.0
            if qaly_draws.starting_charge is None
            else float(np.mean(qaly_draws.starting_charge)),
            6,
        ),
        "general_qol_qaly": round(general_qol_qaly, 4),
        "general_qol_loss_qaly": round(general_loss_qaly, 4),
        "sleep_qol_qaly": round(sleep_qol_qaly, 4),
        "sleep_overlap": sleep_overlap,
        # For the overlap pools: without the gain through LDL or blood pressure.
        "non_sleep_benefit_qaly": general_gain_qaly + pooled_mortality_qaly,
        "legacy_benefit_qaly": benefit_qaly,
        "qol_qaly": round(qol_qaly, 4),
        "total_qaly": round(total_qaly, 4),
        "days": round(total_qaly * 365.25, 1),
        "p_benefit": round(p_benefit, 4),
        "p_harm": round(p_harm, 4),
        "range_low_qaly": resolved.low_qaly,
        "range_high_qaly": resolved.high_qaly,
        "within_range": resolved.low_qaly <= total_qaly <= resolved.high_qaly,
        "reference_case_status": qaly_lineage["overall_reference_case_status"],
        "qaly_lineage": qaly_lineage,
        "qol_evidence": {
            "general_qol": (
                None
                if gain_evidence is None
                else gain_evidence.lineage(claimed_gain_qaly)
            ),
            "general_qol_claimed_qaly": round(general_qol_claimed_qaly, 4),
            "sleep_relief": (
                sleep_evidence.lineage(
                    sleep_qol_claimed_annual * discount_factor(resolved.qol_years)
                )
                if sleep_evidence is not None and sleep_qol_claimed_annual > 0
                else None
            ),
            "sleep_qol_claimed_qaly": round(
                sleep_qol_claimed_annual * discount_factor(resolved.qol_years), 4
            ),
        },
        "harm_evidence": harm_evidence,
        "assumptions": {
            # An item valued by its risk factors has no all-cause ratio.
            "observed_hr": resolved.observed_hr if plan is None else None,
            "profile_effect_multiplier": round(
                simulated["profile_effect_multiplier"], 6
            ),
            "apply_profile_effect_rules": resolved.apply_profile_effect_rules,
            "effective_observed_hr": (
                round(simulated["effective_observed_hr"], 6) if plan is None else None
            ),
            "genetic_rule_matches": matching_genetic_rule_rationales(
                CATALOG[item["id"]],
                context.profile,
            ),
            "log_sd": resolved.log_sd if plan is None else None,
            "confounding_prior": (
                {"alpha": resolved.conf_alpha, "beta": resolved.conf_beta}
                if plan is None
                else None
            ),
            "qol_annual": round(resolved.qol_annual, 6),
            "qol_penalty_annual": round(resolved.qol_penalty_annual, 6),
            "residual_mode": context.residual_mode,
            "sleep_qol_annual": round(sleep_qol_annual, 6),
            "sleep_baseline_hazard_multiplier": round(
                sleep_baseline_hazard_multiplier, 6
            ),
            "sleep_mortality_hr_multiplier": round(sleep_mortality_hr_multiplier, 6),
            "sleep_component_relief": {
                key: round(value, 4) for key, value in scaled_sleep_relief.items()
            },
            "airway_target_weights": {
                key: round(value, 3)
                for key, value in resolved.airway_target_weights.items()
            },
            "qol_years": resolved.qol_years,
            "cost_years": resolved.qol_years,
            "qol_uncertainty_relative_sd": qol_uncertainty_relative_sd(
                CATALOG[item["id"]].evidence_quality,
            ),
        },
        "personalization": resolved.personalization,
        "rationale": resolved.rationale,
        "sources": list(resolved.sources),
    }
    if resolved.model_details is not None:
        estimate["assumptions"]["model_details"] = resolved.model_details
    if risk_factors is not None:
        estimate["risk_factors"] = risk_factors
    estimate["_risk_person"] = context.person
    if include_draws:
        # Paired draws are made from them and kept, so nobody can write to them.
        estimate["_total_draws"] = immutable_draws(total_draws)
        estimate["_qaly_draws"] = qaly_draws.immutable()
        estimate["_sleep_overlap"] = sleep_overlap
        estimate["_non_sleep_benefit_overlap_qaly"] = estimate["non_sleep_benefit_qaly"]
        estimate["_benefit_overlap_qaly"] = benefit_qaly
    return estimate


def public_estimate_payload(estimate: dict[str, Any]) -> dict[str, Any]:
    """Keep the person and simulation draws out of the item payload."""
    return {key: value for key, value in estimate.items() if not key.startswith("_")}


def estimates_in_stack(
    estimates_by_id: Mapping[str, dict[str, Any]], current_ids: Collection[str]
) -> dict[str, dict[str, Any]]:
    """The estimates that states are worked out from, for a stack with these items.

    An item's estimate is that of a person who starts it. An item of the current stack
    has been started, so no state is charged what only a start brings
    (``HarmEffect.only_when_starting``): not the current one, and not one that takes the
    item out and puts it back. Only the draws and the total are changed for that.
    ``_standalone_total_qaly`` keeps the item's value on its own, and
    ``_uncharged_start_qaly`` what isn't charged, unrounded. The other estimates are the
    same objects.
    """
    in_stack = dict(estimates_by_id)
    for item_id in current_ids:
        draws = (in_stack.get(item_id) or {}).get("_qaly_draws")
        if draws is None or draws.starting_charge is None:
            continue
        uncharged = -float(np.mean(draws.starting_charge))
        draws = draws.once_started().immutable()
        total_draws = immutable_draws(draws.net())
        in_stack[item_id] = {
            # Not the latent draws that a state may have kept.
            **{k: v for k, v in in_stack[item_id].items() if "_latent_" not in k},
            "total_qaly": round(float(np.mean(total_draws)), 4),
            "_standalone_total_qaly": in_stack[item_id]["total_qaly"],
            "_uncharged_start_qaly": uncharged,
            "_total_draws": total_draws,
            "_qaly_draws": draws,
        }
    return in_stack


def require_own_values(estimates_by_id: Mapping[str, dict[str, Any]]) -> None:
    """Refuse estimates that ``estimates_in_stack`` changed.

    A table of own values needs those of a person who starts the item. And a search from
    another stack would take the start of an item for paid that its person never paid.
    """
    changed = sorted(
        item_id
        for item_id, estimate in estimates_by_id.items()
        if "_uncharged_start_qaly" in estimate
    )
    if changed:
        raise ValueError(
            f"The estimates of {', '.join(changed)} are those of a stack that has them. "
            "Pass the estimates of a person who starts them."
        )


def active_state_item_ids(protocol_items: list[dict[str, Any]]) -> list[str]:
    """Return item ids that define the currently active protocol state."""
    return [
        str(item["id"])
        for item in protocol_items
        if str(item.get("status", "")) in CURRENT_STACK_STATUSES
    ]


def _ordered_state_ids(item_ids: list[str]) -> list[str]:
    """Stable unique state id list, preserving catalog/protocol order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item_id in item_ids:
        if item_id in seen:
            continue
        seen.add(item_id)
        ordered.append(item_id)
    return ordered


def _state_item_active_years(
    item_ids: list[str],
    specs: Mapping[str, StackSpec],
    person: RiskFactorPerson,
) -> dict[str, float]:
    years: dict[str, float] = {}
    for item_id in item_ids:
        if item_id not in specs or item_id not in CATALOG:
            continue
        spec = specs[item_id]
        if spec.person != person:
            raise ValueError(
                "Specs for different people or settings cannot share a stack."
            )
        years[item_id] = resolve_stack_spec(spec, CATALOG[item_id]).qol_years
    return years


def _state_item_qalys(
    item_ids: list[str],
    estimates_by_id: dict[str, dict[str, Any]],
) -> dict[str, float]:
    return {
        item_id: float(
            estimates_by_id[item_id].get(
                "_benefit_overlap_qaly",
                max(float(estimates_by_id[item_id].get("total_qaly", 0.0)), 0.0),
            )
        )
        for item_id in item_ids
        if item_id in estimates_by_id
    }


def evaluate_protocol_state(
    item_ids: list[str],
    estimates_by_id: dict[str, dict[str, Any]],
    specs: dict[str, StackSpec],
    context: ProtocolContext,
) -> dict[str, Any]:
    """Evaluate a full protocol state once, including shared stack effects.

    An item counts as its estimate says. So for a person with a stack, give
    ``estimates_in_stack``. ``additive_qaly`` is the sum of the items' own values, each
    for a person who starts it. ``uncharged_start_qaly`` is what that sum charges for
    starts that the person has behind them. Those two and the shared adjustment add up
    to the total, apart from rounding.

    A state charges a stack rule itself, once. So an estimate made next to other
    items' tags, which holds a share of a rule, is refused.
    """
    state_ids = _ordered_state_ids(item_ids)
    # Added up in one order, so that a drop is the exact opposite of its add.
    sorted_ids = sorted(state_ids)
    interactions = ProtocolInteractionEvaluator(
        {item_id: estimates_by_id[item_id] for item_id in sorted_ids},
        _state_item_active_years(sorted_ids, specs, context.person),
        context.person,
        QALY_DISCOUNT_RATE,
        context.overlap_mode,
    )
    draws = np.zeros(N_SIMULATIONS)
    additive_qaly = 0.0
    uncharged_start_qaly = 0.0
    for item_id in sorted_ids:
        estimate = estimates_by_id[item_id]
        draws += item_draws_in_state(
            item_id,
            estimate,
            legacy_entry=interactions.legacy_entry(item_id),
        )
        additive_qaly += float(
            estimate.get("_standalone_total_qaly", estimate["total_qaly"])
        )
        uncharged_start_qaly += estimate.get("_uncharged_start_qaly", 0.0)
    total_cost = purchase_cost(state_ids, estimates_by_id, "modeled_total_cost")
    product_costs = shared_product_costs(
        state_ids, estimates_by_id, "modeled_total_cost"
    )

    interaction_qaly, interaction_details = interactions.evaluate(state_ids)
    # Worked out again, because taking the refund off the total above leaves rounding.
    state_draws = draws + interactions.shared_draws(sorted_ids, N_SIMULATIONS)
    total_qaly = float(np.mean(state_draws))
    return {
        "item_ids": state_ids,
        "n_items": len(state_ids),
        "additive_qaly": round(additive_qaly, 4),
        "uncharged_start_qaly": round(uncharged_start_qaly, 4),
        "stack_interaction_qaly": round(interaction_qaly, 4),
        "total_qaly": round(total_qaly, 4),
        "total_days": round(total_qaly * 365.25, 1),
        "modeled_total_cost": round(total_cost, 2),
        "shared_product_costs": {
            name: round(cost, 2) for name, cost in sorted(product_costs.items())
        },
        "p_positive": round(chance_of_gain(state_draws), 4),
        "interaction_details": interaction_details,
        "draw_model": "paired_latent_rank_copula",
        "overlap_mode": context.overlap_mode,
        "_total_qaly_raw": total_qaly,
        "_modeled_total_cost_raw": total_cost,
        "_draws": state_draws,
    }


def marginal_cost_per_qaly(delta_cost: float, delta_qaly: float) -> int | None:
    if cost_label(delta_qaly, delta_cost) != "priced":
        return None
    return round(delta_cost / delta_qaly)


def draw_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def format_marginal_cost_per_qaly(row: dict[str, Any]) -> str:
    if row["cost_label"] != "priced":
        return row["cost_label"]
    return f"{about(row)}${row['cost_per_qaly']:,}"


def named_products(baseline: Mapping[str, Any]) -> dict[str, str]:
    """The person's own list: the product each item comes in, by name.

    A blank name maps nothing, and the id of a product in the catalog is as good as
    its name.
    """
    names = {
        item_id: name.strip()
        for item_id, name in (baseline.get("supplying_products") or {}).items()
        if name and name.strip()
    }
    return {
        item_id: BUNDLES[name].name if name in BUNDLES else name
        for item_id, name in names.items()
    }


def public_product_names(supplying_products: Mapping[str, str]) -> dict[str, str]:
    """The list with a neutral name for each product that ``BUNDLES`` doesn't have.

    The names are free text from the health database, and the list is published.
    Items in the same product still share a name.
    """
    names = named_products({"supplying_products": supplying_products})
    known = {bundle.name for bundle in BUNDLES.values()}
    others = list(dict.fromkeys(name for name in names.values() if name not in known))
    return {
        item_id: name if name in known else f"{OTHER_PRODUCT}{others.index(name) + 1}"
        for item_id, name in names.items()
    }


def product_name(
    item_id: str, own_price: float | None, baseline: Mapping[str, Any]
) -> str | None:
    """What an item is bought as; None when nothing says so.

    The person's own list comes first. Without a name there, an item comes in the
    catalog's bundle only if neither the protocol nor the catalog has a price for
    the item itself. So a standalone product on the list for one ingredient can't
    rename the bundle of the others.
    """
    name = named_products(baseline).get(item_id)
    entry = CATALOG.get(item_id)
    if name or own_price or entry is None or not entry.bundle_id:
        return name
    if entry.annual_cost > 0:
        return None
    bundle = BUNDLES.get(entry.bundle_id)
    return bundle.name if bundle else entry.bundle_id


def item_price(
    item_id: str,
    own_price: float | None,
    baseline: Mapping[str, Any],
) -> tuple[float | None, Bundle | None, bool]:
    """``(yearly price of the item itself, product that supplies it, estimate?)``.

    ``own_price`` is the price on the protocol's row. Without one, the item takes
    the catalog's.

    An ingredient of a product that the catalog has a price for costs nothing
    itself: the state pays for the product, once (``bundles.purchase_cost``). This is
    the one place that decides it.

    Any other item pays its own price, also when the person's list puts several in
    one product that nobody has priced. Then no item needs to know the others'
    prices, and none is counted twice. An ingredient with no price of its own pays its
    share of the product that the catalog knows it from. Charging nothing would be
    worse.

    The last value says that the price is an estimate and not a sticker price: a
    share, or one item's part of a product that nobody has priced.
    """
    entry = CATALOG[item_id]
    if own_price is None:
        own_price = entry.annual_cost
    name = product_name(item_id, own_price, baseline)
    for bundle in BUNDLES.values():
        if bundle.name == name:
            return 0.0, bundle, False
    if not own_price and entry.annual_cost <= 0:
        share = entry.effective_annual_cost()
        return share, None, share > 0
    listed = [
        i for i, n in named_products(baseline).items() if n == name and i in CATALOG
    ]
    return own_price, None, name is not None and len(listed) > 1


def items_by_product(
    item_ids: Iterable[str],
    estimates_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """The listed items that each product with a price supplies, by its name."""
    by_product: dict[str, list[str]] = {}
    for item_id in _ordered_state_ids(list(item_ids)):
        product = (estimates_by_id.get(item_id) or {}).get("shared_product")
        if product:
            by_product.setdefault(str(product["name"]), []).append(item_id)
    return by_product


def co_packaged_item_ids(
    item_ids: Iterable[str],
    estimates_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """The other listed items in each item's product, where there are any.

    Several tracked items arrive in one capsule or powder (Blueprint Essential
    Capsules supplies nine of them). "Stop the vitamin D inside the capsule you
    keep taking" is not an executable action, so drop rows carry this so the
    report can say which drops only work at product granularity. That goes for a
    product nobody has priced too.
    """
    by_name: dict[str, list[str]] = {}
    for item_id in _ordered_state_ids(list(item_ids)):
        name = (estimates_by_id.get(item_id) or {}).get("_supplying_product")
        if name:
            by_name.setdefault(name, []).append(item_id)
    return {
        item_id: [sibling for sibling in members if sibling != item_id]
        for members in by_name.values()
        if len(members) > 1
        for item_id in members
    }


def build_state_marginal_decision_table(
    protocol_items: list[dict[str, Any]],
    estimates_by_id: dict[str, dict[str, Any]],
    specs: dict[str, StackSpec],
    context: ProtocolContext,
) -> list[dict[str, Any]]:
    """Value each add, drop and swap as V(new full state) - V(current full state).

    An item the stack doesn't have takes the place of any in its exclusive group.
    That row is a "swap", and ``replaces`` lists the items it takes out.

    A drop is the exact opposite of adding the item to the stack without it, unless
    a start brings a harm of its own (``estimates_in_stack``): the drop doesn't give
    that back. An item's value alone (``standalone_...``) is always a new user's.
    """
    current_ids = active_state_item_ids(protocol_items)
    require_own_values(estimates_by_id)
    in_stack = estimates_in_stack(estimates_by_id, current_ids)
    groups = exclusive_group_by_id([str(item["id"]) for item in protocol_items])
    current_state = evaluate_protocol_state(current_ids, in_stack, specs, context)
    current_draws = current_state["_draws"]
    current_cost = protocol_state_cost(current_state)
    co_packaged = co_packaged_item_ids(current_ids, estimates_by_id)

    rows: list[dict[str, Any]] = []
    for item in protocol_items:
        item_id = str(item["id"])
        status = str(item.get("status", ""))
        replaces: list[str] = []
        if status in CURRENT_STACK_STATUSES:
            action = "drop"
            new_ids = [state_id for state_id in current_ids if state_id != item_id]
        elif is_actionable_item(item):
            if item_id in groups:
                replaces = [
                    state_id
                    for state_id in current_ids
                    if groups.get(state_id) == groups[item_id]
                ]
            action = "swap" if replaces else "add"
            new_ids = [i for i in current_ids if i not in replaces] + [item_id]
        else:
            continue

        new_state = evaluate_protocol_state(new_ids, in_stack, specs, context)
        new_draws = new_state["_draws"]
        delta_draws = new_draws - current_draws
        delta_qaly = float(np.mean(delta_draws))
        delta_cost = protocol_state_cost(new_state) - current_cost
        paired_state_correlation = draw_correlation(current_draws, new_draws)
        independent_delta_sd = math.sqrt(
            float(np.var(current_draws)) + float(np.var(new_draws)),
        )
        estimate = estimates_by_id[item_id]
        row = {
            "id": item_id,
            "name": estimate["name"],
            "action": action,
            "replaces": replaces,
            "status": status,
            "display_category": estimate.get("display_category"),
            "standalone_total_qaly": estimate["total_qaly"],
            "delta_qaly": round(delta_qaly, 4),
            "delta_days": round(delta_qaly * 365.25, 1),
            "delta_sd": round(float(np.std(delta_draws)), 4),
            "independent_delta_sd": round(independent_delta_sd, 4),
            "paired_state_correlation": (
                None
                if paired_state_correlation is None
                else round(paired_state_correlation, 4)
            ),
            "delta_ci80": [
                round(float(np.percentile(delta_draws, 10)), 4),
                round(float(np.percentile(delta_draws, 90)), 4),
            ],
            "p_positive": round(chance_of_gain(delta_draws), 4),
            "delta_cost": round(delta_cost, 2),
            "price_is_estimate": any(
                estimates_by_id[changed].get("price_is_estimate", False)
                for changed in (item_id, *replaces)
            ),
            "cost_per_qaly": marginal_cost_per_qaly(delta_cost, delta_qaly),
            "cost_label": cost_label(delta_qaly, delta_cost),
            "state_total_qaly_after": new_state["total_qaly"],
            "state_interaction_delta_qaly": round(
                float(new_state["stack_interaction_qaly"])
                - float(current_state["stack_interaction_qaly"]),
                4,
            ),
            "reference_case_status": estimate["reference_case_status"],
            "qaly_lineage_issues": list(estimate["qaly_lineage"]["issues"]),
        }
        if action == "drop":
            siblings = co_packaged.get(item_id, [])
            # Keeping the item buys -delta_qaly in the full state for the
            # -delta_cost that dropping would save. That is its in-stack
            # $/QALY. The standalone figure sits next to it: the item as the
            # only one taken, paying for the whole product it comes in.
            in_stack_cost_per_qaly, in_stack_label = value_of_keeping(
                -delta_qaly, -delta_cost
            )
            alone = evaluate_protocol_state([item_id], estimates_by_id, specs, context)
            alone_cost = protocol_state_cost(alone)
            alone_cost_per_qaly, alone_label = value_of_keeping(
                protocol_state_qaly(alone), alone_cost
            )
            row.update(
                {
                    "continue_total_qaly": in_stack[item_id]["total_qaly"],
                    "drop_qaly": row["delta_qaly"],
                    "drop_days": row["delta_days"],
                    "p_drop_benefit": row["p_positive"],
                    "continue_in_stack_qaly": round(-delta_qaly, 4),
                    "continue_in_stack_cost": round(0.0 - delta_cost, 2),
                    "in_stack_cost_per_qaly": in_stack_cost_per_qaly,
                    "in_stack_cost_label": in_stack_label,
                    "standalone_cost_per_qaly": alone_cost_per_qaly,
                    "standalone_cost_label": alone_label,
                    "standalone_total_cost": round(alone_cost, 2),
                    "sticker_annual_cost": estimate.get("sticker_annual_cost"),
                    "patient_annual_cost": estimate.get("patient_annual_cost"),
                    # An ingredient costs 0 itself: this has its product's price.
                    "shared_product": copy(estimate.get("shared_product")),
                    "supplying_product": estimate.get("_supplying_product"),
                    "co_packaged_with": siblings,
                    # A drop is only executable on its own if nothing else in
                    # the stack ships in the same product.
                    "separably_droppable": not siblings,
                }
            )
        rows.append(row)

    rows.sort(key=lambda row: row["delta_qaly"], reverse=True)
    return rows


def optimizable_protocol_item_ids(protocol_items: list[dict[str, Any]]) -> list[str]:
    """Return item ids the state optimizer may keep, add, or drop."""
    return _ordered_state_ids(
        [
            str(item["id"])
            for item in protocol_items
            if (
                str(item.get("status", "")) in CURRENT_STACK_STATUSES
                or is_actionable_item(item)
            )
        ]
    )


def exclusive_group(entry: CatalogEntry | None) -> str | None:
    """The group, if any, that a state holds at most one item of.

    In this run zone 2 is added weekly volume, and an interval item is intensity at
    the same volume, so the two go together. The public zone 2 entry adds no
    volume, and there it stays an alternative to the interval items.
    """
    if entry is None or entry.id == "zone2_cardio_2x_week":
        return None
    return entry.exclusive_group


def exclusive_group_by_id(item_ids: list[str]) -> dict[str, str]:
    groups = {item_id: exclusive_group(CATALOG.get(item_id)) for item_id in item_ids}
    return {item_id: group for item_id, group in groups.items() if group}


def feasible_protocol_state(
    item_ids: list[str],
    exclusive_groups: dict[str, str],
) -> list[str]:
    """Return a stable feasible state, keeping the first item in each group."""
    selected_groups: set[str] = set()
    feasible_ids: list[str] = []
    for item_id in _ordered_state_ids(item_ids):
        group = exclusive_groups.get(item_id)
        if group and group in selected_groups:
            continue
        if group:
            selected_groups.add(group)
        feasible_ids.append(item_id)
    return feasible_ids


def state_transition_actions(
    current_ids: list[str],
    target_ids: list[str],
) -> dict[str, list[str]]:
    current = set(current_ids)
    target = set(target_ids)
    added = sorted(target - current)
    dropped = sorted(current - target)
    groups = exclusive_group_by_id([*current_ids, *target_ids])
    swaps = [
        f"{dropped_id}->{added_id}"
        for added_id in added
        for dropped_id in dropped
        if added_id in groups and groups.get(dropped_id) == groups[added_id]
    ]
    return {
        "add": added,
        "drop": dropped,
        "swap": swaps,
    }


def state_objective_value(
    state: dict[str, Any],
    objective: str,
    wtp: float,
) -> float:
    qaly = float(state.get("_total_qaly_raw", state["total_qaly"]))
    if objective == "qaly":
        return qaly
    if objective == "net_benefit":
        cost = float(state.get("_modeled_total_cost_raw", state["modeled_total_cost"]))
        return qaly * wtp - cost
    raise ValueError(f"Unknown optimizer objective: {objective}")


def protocol_state_cost(state: dict[str, Any]) -> float:
    return float(state.get("_modeled_total_cost_raw", state["modeled_total_cost"]))


def protocol_state_qaly(state: dict[str, Any]) -> float:
    return float(state.get("_total_qaly_raw", state["total_qaly"]))


def _in_place_of_their_group(
    kept_ids: list[str], new_ids: list[str], exclusive_groups: dict[str, str]
) -> list[str]:
    """Both lists, without the kept items that are in a new one's exclusive group."""
    groups = {exclusive_groups.get(i) for i in new_ids} - {None}
    return [i for i in kept_ids if exclusive_groups.get(i) not in groups] + new_ids


def protocol_optimizer_neighbors(
    state_ids: list[str],
    universe_ids: list[str],
    exclusive_groups: dict[str, str],
    products: Mapping[str, Mapping[str, float]] | None = None,
    worth_adding: Collection[str] = (),
) -> list[list[str]]:
    """Generate add/drop/swap neighbors for local full-state search.

    One item goes, or one comes and takes the place of any in its exclusive group.

    A product is paid for as long as the longest-taken of its items, so one item
    can be too dear alone, or save nothing by going, where several together
    aren't. ``products`` has, by product, what it costs to buy it for each of its
    items. So a product also goes whole. And for each of those costs, the items
    that need the product for longer go, or the ``worth_adding`` ones that it covers
    come, all at once. Where a new item shares an exclusive group with one of the
    stack's, the stack's stays in one neighbor and makes room in another. Of two new
    ones that share a group, the first listed comes.
    """
    selected = set(state_ids)
    neighbors: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add_neighbor(candidate_ids: list[str]) -> None:
        feasible_ids = feasible_protocol_state(candidate_ids, exclusive_groups)
        key = tuple(feasible_ids)
        if key == tuple(state_ids) or key in seen:
            return
        seen.add(key)
        neighbors.append(feasible_ids)

    for item_id in state_ids:
        add_neighbor(
            [selected_id for selected_id in state_ids if selected_id != item_id]
        )

    outside = [i for i in universe_ids if i not in selected]
    for item_id in outside:
        add_neighbor(_in_place_of_their_group(state_ids, [item_id], exclusive_groups))

    gaining = [i for i in outside if i in worth_adding]
    for costs in (products or {}).values():
        add_neighbor([i for i in state_ids if i not in costs])
        for paid in sorted(set(costs.values())):
            add_neighbor([i for i in state_ids if costs.get(i, 0.0) <= paid])
            added = [i for i in gaining if costs.get(i, math.inf) <= paid]
            add_neighbor(state_ids + added)
            add_neighbor(_in_place_of_their_group(state_ids, added, exclusive_groups))

    return neighbors


def protocol_product_trades(
    state_ids: list[str],
    universe_ids: list[str],
    exclusive_groups: dict[str, str],
    products: Mapping[str, Mapping[str, float]],
    worth_adding: Collection[str],
) -> list[list[str]]:
    """The stacks with one ``worth_adding`` item in place of one of their products.

    The item isn't one of that product's, and also takes the place of any in its
    exclusive group. Such as a capsule for the same ingredient in a bottle of its own: to add the
    bottle first pays for both, and to drop the capsule first loses its gain. The
    search tries these only when no neighbor is better, because a trade of two
    things that have nothing to do with each other is clearer as two steps.
    """
    return [
        _in_place_of_their_group(
            [i for i in state_ids if i not in costs], [item_id], exclusive_groups
        )
        for costs in products.values()
        if any(i in costs for i in state_ids)
        for item_id in universe_ids
        if item_id in worth_adding and item_id not in costs and item_id not in state_ids
    ]


def build_optimizer_step(
    *,
    step: int,
    previous_ids: list[str],
    new_ids: list[str],
    previous_state: dict[str, Any],
    new_state: dict[str, Any],
    previous_objective_value: float,
    new_objective_value: float,
    objective: str,
    wtp: float,
    estimates_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    delta_draws = new_state["_draws"] - previous_state["_draws"]
    delta_qaly = float(np.mean(delta_draws))
    delta_cost = protocol_state_cost(new_state) - protocol_state_cost(previous_state)
    actions = state_transition_actions(previous_ids, new_ids)
    return {
        "step": step,
        "objective": objective,
        "actions": actions,
        "add_names": [estimates_by_id[item_id]["name"] for item_id in actions["add"]],
        "drop_names": [estimates_by_id[item_id]["name"] for item_id in actions["drop"]],
        "delta_qaly": round(delta_qaly, 4),
        "delta_days": round(delta_qaly * 365.25, 1),
        "p_positive": round(chance_of_gain(delta_draws), 4),
        "delta_cost": round(delta_cost, 2),
        "cost_per_qaly": marginal_cost_per_qaly(delta_cost, delta_qaly),
        "delta_net_benefit": round(delta_qaly * wtp - delta_cost, 2),
        "delta_objective_value": (
            round(new_objective_value - previous_objective_value, 2)
            if objective == "net_benefit"
            else round(new_objective_value - previous_objective_value, 4)
        ),
        "state_total_qaly": new_state["total_qaly"],
        "state_total_days": new_state["total_days"],
        "state_total_cost": new_state["modeled_total_cost"],
        "state_objective_value": (
            round(new_objective_value, 2)
            if objective == "net_benefit"
            else round(new_objective_value, 4)
        ),
        "delta_ci80": [
            round(float(np.percentile(delta_draws, 10)), 4),
            round(float(np.percentile(delta_draws, 90)), 4),
        ],
        "paired_state_correlation": (
            None
            if draw_correlation(previous_state["_draws"], new_state["_draws"]) is None
            else round(
                float(draw_correlation(previous_state["_draws"], new_state["_draws"])),
                4,
            )
        ),
    }


def optimize_protocol_state(
    protocol_items: list[dict[str, Any]],
    estimates_by_id: dict[str, dict[str, Any]],
    specs: dict[str, StackSpec],
    context: ProtocolContext,
    *,
    objective: str = "net_benefit",
    wtp: float = PROTOCOL_OPTIMIZER_WTP,
) -> dict[str, Any]:
    """Greedy local search over full protocol states with exclusivity constraints.

    A stack can hold two items that don't go together, such as a sleeping pill the
    person takes and one they test. The search then starts from the first of them,
    and ``search_starts_without`` lists the others. The steps in ``path`` are counted
    from that start, and the result's own changes and actions from the whole stack.

    The search takes one step at a time. So it can miss a stack that is better only
    after two, such as a trade for a product that is worth its price only with two
    of its items.
    """
    universe_ids = optimizable_protocol_item_ids(protocol_items)
    exclusive_groups = exclusive_group_by_id(universe_ids)
    stack_ids = _ordered_state_ids(active_state_item_ids(protocol_items))
    require_own_values(estimates_by_id)
    estimates_by_id = estimates_in_stack(estimates_by_id, stack_ids)
    current_ids = start_ids = feasible_protocol_state(stack_ids, exclusive_groups)
    products = {
        name: {
            item_id: float(
                estimates_by_id[item_id]["shared_product"]["modeled_total_cost"]
            )
            for item_id in members
        }
        for name, members in items_by_product(universe_ids, estimates_by_id).items()
    }
    worth_adding = {
        item_id
        for item_id in universe_ids
        # Not the rounded gain: several small ones can be worth a product together.
        if np.mean(latent_protocol_item_draws(item_id, estimates_by_id[item_id])) > 0
    }
    state_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    def evaluate_ids(item_ids: list[str]) -> dict[str, Any]:
        key = tuple(item_ids)
        if key not in state_cache:
            state_cache[key] = evaluate_protocol_state(
                item_ids,
                estimates_by_id,
                specs,
                context,
            )
        return state_cache[key]

    initial_state = evaluate_ids(stack_ids)
    current_state = evaluate_ids(current_ids)
    current_objective_value = state_objective_value(current_state, objective, wtp)
    path: list[dict[str, Any]] = []

    # Each step is better than the last, so the search ends.
    while True:
        best_ids: list[str] | None = None
        best_state: dict[str, Any] | None = None
        best_objective_value = current_objective_value
        for candidates in (protocol_optimizer_neighbors, protocol_product_trades):
            for neighbor_ids in candidates(
                current_ids, universe_ids, exclusive_groups, products, worth_adding
            ):
                neighbor_state = evaluate_ids(neighbor_ids)
                neighbor_objective_value = state_objective_value(
                    neighbor_state,
                    objective,
                    wtp,
                )
                if (
                    neighbor_objective_value
                    > best_objective_value + PROTOCOL_OPTIMIZER_MIN_IMPROVEMENT
                ):
                    best_ids = neighbor_ids
                    best_state = neighbor_state
                    best_objective_value = neighbor_objective_value
            if best_ids is not None:
                break

        if best_ids is None or best_state is None:
            break

        path.append(
            build_optimizer_step(
                step=len(path) + 1,
                previous_ids=current_ids,
                new_ids=best_ids,
                previous_state=current_state,
                new_state=best_state,
                previous_objective_value=current_objective_value,
                new_objective_value=best_objective_value,
                objective=objective,
                wtp=wtp,
                estimates_by_id=estimates_by_id,
            )
        )
        current_ids = best_ids
        current_state = best_state
        current_objective_value = best_objective_value

    delta_draws = current_state["_draws"] - initial_state["_draws"]
    delta_qaly = float(np.mean(delta_draws))
    delta_cost = protocol_state_cost(current_state) - protocol_state_cost(initial_state)
    transition = state_transition_actions(stack_ids, current_ids)
    return {
        "objective": objective,
        "wtp": wtp,
        "search_strategy": "greedy_full_state_local_search",
        "search_starts_without": state_transition_actions(stack_ids, start_ids)["drop"],
        "steps_taken": len(path),
        "initial_state": public_state_payload(initial_state),
        "recommended_state": public_state_payload(current_state),
        "delta_qaly": round(delta_qaly, 4),
        "delta_days": round(delta_qaly * 365.25, 1),
        "p_positive_delta": round(chance_of_gain(delta_draws), 4),
        "delta_cost": round(delta_cost, 2),
        "cost_per_qaly": marginal_cost_per_qaly(delta_cost, delta_qaly),
        "delta_net_benefit": round(
            state_objective_value(current_state, "net_benefit", wtp)
            - state_objective_value(initial_state, "net_benefit", wtp),
            2,
        ),
        "delta_ci80": [
            round(float(np.percentile(delta_draws, 10)), 4),
            round(float(np.percentile(delta_draws, 90)), 4),
        ],
        "price_is_estimate": any(
            estimates_by_id[item_id].get("price_is_estimate", False)
            for item_id in (*transition["add"], *transition["drop"])
        ),
        "actions_from_current": transition,
        "add_names": [
            estimates_by_id[item_id]["name"] for item_id in transition["add"]
        ],
        "drop_names": [
            estimates_by_id[item_id]["name"] for item_id in transition["drop"]
        ],
        "path": path,
        "exclusive_groups": exclusive_groups,
        "evaluated_state_count": len(state_cache),
    }


def build_protocol_optimizers(
    protocol_items: list[dict[str, Any]],
    estimates_by_id: dict[str, dict[str, Any]],
    specs: dict[str, StackSpec],
    context: ProtocolContext,
    *,
    wtp: float = PROTOCOL_OPTIMIZER_WTP,
) -> dict[str, Any]:
    return {
        "net_benefit": optimize_protocol_state(
            protocol_items,
            estimates_by_id,
            specs,
            context,
            objective="net_benefit",
            wtp=wtp,
        ),
        "qaly": optimize_protocol_state(
            protocol_items,
            estimates_by_id,
            specs,
            context,
            objective="qaly",
            wtp=wtp,
        ),
    }


def public_state_payload(state: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in state.items() if not key.startswith("_")}


MARGINAL_ROWS_SHOWN = 30


def marginal_rows_shown(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The best rows, and every swap: the other lists send the reader to those."""
    rest = rows[MARGINAL_ROWS_SHOWN:]
    return rows[:MARGINAL_ROWS_SHOWN] + [row for row in rest if row["action"] == "swap"]


def render_state_marginal_decision_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = [
        "| Action | Item | ΔQALY | Δdays | P(+Δ) | Δcost | $/QALY | Stack Δ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        name = row["name"]
        if row.get("replaces"):
            replaced = " and ".join(CATALOG[i].name for i in row["replaces"])
            name += f" (replaces {replaced})"
        lines.append(
            f"| {row['action']} | {name} | {row['delta_qaly']:+.4f} | "
            f"{row['delta_days']:+.1f} | {row['p_positive']:.1%} | "
            f"{about(row)}${row['delta_cost']:,.0f} | "
            f"{format_marginal_cost_per_qaly(row)} | "
            f"{row['state_interaction_delta_qaly']:+.4f} |"
        )
    return lines


def render_protocol_optimizer_table(optimizers: dict[str, Any]) -> list[str]:
    if not optimizers:
        return ["_None._"]
    lines = [
        "| Objective | ΔQALY | Δdays | P(+Δ) | Δcost | Net benefit | Adds | Drops | Steps |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for key in ("net_benefit", "qaly"):
        result = optimizers.get(key)
        if not result:
            continue
        adds = ", ".join(result["add_names"]) or "—"
        drops = ", ".join(result["drop_names"]) or "—"
        lines.append(
            f"| {key.replace('_', ' ')} | {result['delta_qaly']:+.4f} | "
            f"{result['delta_days']:+.1f} | {result['p_positive_delta']:.1%} | "
            f"{about(result)}${result['delta_cost']:,.0f} | "
            f"{about(result)}${result['delta_net_benefit']:,.0f} | "
            f"{adds} | {drops} | {result['steps_taken']} |"
        )
    # Both searches start from the same stack.
    left_out = next(iter(optimizers.values()))["search_starts_without"]
    if left_out:
        names = " and ".join(CATALOG[item_id].name for item_id in left_out)
        lines += [
            "",
            "The current stack holds items that can't be combined. The search starts "
            f"without {names}, and the changes above are counted from the whole stack.",
        ]
    return lines


def _nightly_hours(hours: float | None) -> str:
    return "unknown" if hours is None else f"{hours} h/night"


def _average_text(average: float | None, unit: str = "") -> str:
    """A device's average in a window, as the report prints it."""
    return "too few nights" if average is None else f"{average}{unit}"


def sleep_lines(baseline: dict[str, Any]) -> list[str]:
    """The report's lines on the wearables' sleep averages and what they leave open."""
    derived, window = baseline["derived"], baseline["sleep_3_months"]
    sigma = derived["sleep_duration_uncertainty"]
    scores = (
        f"- Three-month Whoop recovery: {_average_text(window['whoop_recovery'])}; "
        f"Eight Sleep score: {_average_text(window['eight_score'])}"
    )
    lines = [
        f"- Three-month sleep duration ({derived['duration_construct']}): "
        f"{_nightly_hours(derived['combined_sleep_h'])} "
        f"(measured time asleep: Whoop "
        f"{_average_text(window['whoop_sleep_h'], ' h/night')}, "
        f"Eight Sleep {_average_text(window['eight_sleep_h'], ' h/night')})"
    ]
    if not sigma["devices"]:
        return [
            *lines,
            f"- Measured sleep duration: too few nights. No device recorded {MIN_NIGHTS} "
            f"in any of the {SLEEP_MONTHS} full months read, so it is unknown and no loss "
            "is charged for it",
            scores,
        ]
    return [
        *lines,
        f"- Measured sleep duration: {derived['measured_sleep_h']} h. The "
        f"burden averages over an SD of {sigma['total_sd_h']} h, which joins "
        f"{sigma['construct_sd_h']} h for the duration and "
        f"{sigma['threshold_sd_h']} h for the 7 h and 9 h thresholds (as the root of "
        "the sum of their squares)",
        scores,
    ]


def _left_out(count: int) -> str:
    entries = "entry" if count == 1 else "entries"
    return f" ({count} {entries} could not be used)" if count else ""


def _bp_means_text(readings: dict[str, Any]) -> str:
    if not readings.get("published"):
        return "means not published (`publish_bp_readings=False`)"
    systolic, diastolic = readings["mean_systolic"], readings["mean_diastolic"]
    if systolic is None or diastolic is None:
        name, mean = (
            ("systolic", systolic) if diastolic is None else ("diastolic", diastolic)
        )
        return f"mean {name} pressure {mean} mmHg"
    return f"mean {systolic}/{diastolic} mmHg"


def render_exercise_input_lines(baseline: dict[str, Any]) -> list[str]:
    """Markdown lines for the training habits and workout log that are unknown."""
    doses = baseline.get("exercise_doses") or {}
    log = baseline.get("exercise_90d") or {}
    assumed = {
        "strength": (
            "strength work is valued as an average over US adults, of whom "
            f"{ex.POPULATION_SHARE_MEETING_MSA:.0%} meet the guideline"
        ),
        "intervals": "interval items are priced as if you do none outside your stack",
    }
    lines = [
        f"- {doses[key]['habit'].capitalize()} routine: **needs input**; "
        f"{doses[key]['reason']}, so {effect}"
        for key, effect in assumed.items()
        if key in doses and doses[key]["status"] == "unknown"
    ]
    if log.get("volume_known") is False:
        lines.append(
            f"- Workout log: **needs input**; {log['reason']}, so zone 2 work is valued "
            "as an average over US adults, of whom "
            f"{ex.POPULATION_SHARE_MEETING_AEROBIC:.0%} meet the aerobic guideline"
        )
    return lines


def render_profile_input_lines(inputs: dict[str, Any] | None) -> list[str]:
    """Markdown lines for the BP and alcohol inputs; flags what is unknown."""
    if not inputs:
        return []
    lines = []
    htn = inputs["hypertension"]
    readings = htn["readings"]
    # A published file doesn't have the counts, because its run doesn't open the log.
    counts = (
        ""
        if readings["source"] == NOT_READ
        else f"{readings['n_systolic_days']} days of systolic and "
        f"{readings['n_diastolic_days']} of diastolic readings"
        + _left_out(readings["n_unusable"])
    )
    # Say where a declared medication answer came from when it was the
    # self-report; a profile value keeps the wording it had.
    medication_from_self_report = htn.get("taking_bp_medication_source") == (
        "self_report"
    )
    if htn["status"] == "unknown":
        prior = htn["prior"]
        conditioned = (
            f", {prior['conditioned_on']}" if prior.get("conditioned_on") else ""
        )
        if conditioned and medication_from_self_report:
            conditioned += ", per the self-report"
        treatment = (
            f"modeled as the expectation over a {htn['probability']:.1%} prevalence prior "
            f"(NCHS Data Brief 511, {prior['sex']} {prior['age_band']}{conditioned})"
        )
        if readings["source"] == NOT_READ:
            why = f"{NOT_READ}, so"
        elif htn["answers"]["measured"] is False:
            why = (
                f"{counts} are normal on average, which medication can also explain, so"
            )
        else:
            why = f"{counts} in health.db don't settle it, so"
        lines.append(
            f"- Blood pressure: **needs input**; {why} hypertension status is "
            f"unknown and {treatment}"
        )
    elif htn["status"].startswith("measured"):
        lines.append(
            f"- Blood pressure: {htn['status'].replace('_', ' ')} from {counts}; "
            f"{_bp_means_text(readings)}"
        )
    elif htn["status"] == "declared_probability":
        lines.append(
            "- Blood pressure: **needs input**; modeled as the expectation over a "
            f"declared {htn['probability']:.1%} chance of hypertension"
        )
    elif htn["status"] == "treated_hypertensive":
        declared_by = "self-report" if medication_from_self_report else "profile"
        lines.append(
            f"- Blood pressure: hypertensive, on BP medication ({declared_by})"
        )
    else:
        lines.append(f"- Blood pressure: {htn['status'].replace('_', ' ')}")
    return lines + _render_alcohol_input_lines(inputs["alcohol"])


def _render_alcohol_input_lines(alcohol: dict[str, Any]) -> list[str]:
    if alcohol["needs_input"] and alcohol.get("source") == NOT_READ:
        return [
            f"- Alcohol intake: **needs input**; {NOT_READ}, so intake is unknown "
            "(not assumed zero)"
        ]
    if alcohol["needs_input"]:
        return [
            "- Alcohol intake: **needs input**; no self-report, and "
            f"{alcohol['logged_n_days']} logged days"
            f"{_left_out(alcohol['logged_n_unusable'])} in the {ALCOHOL_WINDOW_DAYS} to "
            f"the last sleep night and since ({ALCOHOL_MIN_LOGGED_DAYS} needed), so "
            "intake is unknown (not assumed zero)"
        ]
    if alcohol["status"] == "logged":
        source = f", logged on {alcohol['logged_n_days']} days"
        source += _left_out(alcohol["logged_n_unusable"])
    else:
        source = f" ({alcohol['status'].replace('_', ' ')})"
    return [f"- Alcohol intake: {alcohol['drinks_per_week']:.1f} drinks/week{source}"]


def render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Protocol Ground-Up Estimates")
    lines.append("")
    lines.append(
        "Fresh, personalized ground-up estimates using the live protocol inventory from `protocol-data.json` "
        "and personalization from `health.db`, rather than the existing protocol-page QALY outputs."
    )
    lines.append("")
    lines.append("## Reference Case")
    lines.append("")
    reference_case = payload["reference_case"]["base"]
    current_model = payload["reference_case"]["current_protocol_model"]
    lines.append(f"- Base reference case: {reference_case['name']}")
    lines.append(f"- Perspective: {reference_case['perspective']}")
    lines.append(
        f"- Reference-case discounting: {reference_case['health_discount_rate']:.1%} health, "
        f"{reference_case['cost_discount_rate']:.1%} costs"
    )
    lines.append(
        f"- Current protocol discounting: {current_model['health_discount_rate']:.1%} health"
        f", {current_model['cost_discount_rate']:.1%} costs"
    )
    lines.append(
        f"- Reference-case alignment: {current_model['reference_case_alignment']}; "
        f"formal reference case: {'yes' if current_model['is_formal_reference_case'] else 'no'}"
    )
    lines.append(f"- Utility gap: {current_model['gap']}")
    cost_perspective = payload.get("cost_perspective")
    if cost_perspective:
        perspective_label = (
            "sticker (cash retail)"
            if cost_perspective["perspective"] == "sticker"
            else "patient out-of-pocket"
        )
        lines.append(
            f"- Cost perspective: {perspective_label}; insurance context "
            f"`{cost_perspective['insurance_context']}`. {cost_perspective['note']}"
        )
    lines.append("")
    lines.append("## Baseline")
    lines.append("")
    lines.append(f"- Generated: {payload['generated_at']}")
    lines.extend(sleep_lines(payload["baseline"]))
    lines.append(
        f"- Modeled annual sleep-burden drag: {payload['baseline']['derived']['sleep_burden_annual_qaly']:.4f} QALY/year "
        f"from direct sleep-related utility loss"
    )
    lines.append(
        "- Sleep burden components: "
        + ", ".join(
            f"{name} {value:.4f}"
            for name, value in payload["baseline"]["derived"][
                "sleep_component_losses"
            ].items()
            if value > 0
        )
    )
    lines.append(render_lab_line(payload["baseline"]))
    lines.extend(render_profile_input_lines(payload["baseline"].get("profile_inputs")))
    lines.extend(render_exercise_input_lines(payload["baseline"]))
    if "heart_disease_history" in payload["summary"].get("needs_input", ()):
        lines.append(
            "- Heart disease or a past stroke: **needs input**; the risk is the average "
            "over people with the same other answers, some of whom have had one"
        )
    if payload["summary"].get("private_inputs_note"):
        lines.append(f"- {payload['summary']['private_inputs_note']}")
    lines.append("")
    lines.append(
        f"- Reference-case audit: {payload['summary']['items_needing_utility_lineage']} "
        "items still need explicit preference-based utility lineage; "
        f"{payload['summary']['items_using_fallback_utility_lineage']} items use fallback disability-weight lineage"
    )
    lines.append("")
    lines.append("## Current State")
    lines.append("")
    current_state = payload["current_state"]
    lines.append(
        f"- Full-state value: {current_state['total_qaly']:.4f} QALY "
        f"({current_state['total_days']:.1f} days)"
    )
    lines.append(
        f"- Additive standalone value: {current_state['additive_qaly']:.4f} QALY; "
        f"shared stack adjustment: {current_state['stack_interaction_qaly']:.4f} QALY"
    )
    if current_state["uncharged_start_qaly"]:
        lines.append(
            "- Side effects of starting that this stack isn't charged again: "
            f"{current_state['uncharged_start_qaly']:.4f} QALY"
        )
    if current_state["interaction_details"]:
        lines.append(
            "- Shared interaction adjustments: "
            + ", ".join(
                f"{detail['id']} {detail['penalty_qaly']:.4f}"
                for detail in current_state["interaction_details"]
            )
        )
    lines.append("")
    lines.append("## Marginal Decisions")
    lines.append("")
    lines.append(
        "Decision rows are computed as V(new full state) - V(current full state), "
        "so shared stack effects are counted once. A swap takes out every item that "
        "the new one can't be combined with. The table has the best "
        f"{MARGINAL_ROWS_SHOWN} rows, and every swap below them."
    )
    lines.append("")
    lines.extend(
        render_state_marginal_decision_table(
            marginal_rows_shown(payload["state_marginal_decisions"])
        )
    )
    lines.append("")
    lines.append("## Constrained Optimizer")
    lines.append("")
    lines.append(
        "The optimizer searches full protocol states with exclusive groups enforced "
        "(for example, one interval item and one primary OSA therapy), rather than "
        "treating every positive marginal as independently addable."
    )
    lines.append("")
    lines.extend(render_protocol_optimizer_table(payload["protocol_optimizers"]))
    lines.append("")
    if payload.get("sleep_stack"):
        # Local import: sleep_stack imports this module.
        from .sleep_stack import render_sleep_stack_markdown

        lines.extend(render_sleep_stack_markdown(payload["sleep_stack"]))
        lines.append("")
    lines.append("## Current Stack Drop Table")
    lines.append("")
    lines.append(
        "Positive Drop ΔQALY means stopping the item is expected to help; negative means stopping is expected to hurt. "
        "These are full-state marginal drop values. In-stack $/QALY is what dropping saves divided by the QALY "
        "the stack loses without the item; Standalone $/QALY values the item on its own, outside the stack, at the "
        "price of the whole product it comes in where that is known. "
        "The Droppable column shows which items share one capsule or powder with something else in the stack. "
        "Those cannot be stopped individually, so their drop row is a modeling counterfactual rather than an action."
    )
    lines.append("")
    lines.extend(render_current_stack_drop_table(payload["current_stack_drop_table"]))
    lines.extend(shared_product_lines(payload["current_state"]))
    lines.append("")
    lines.append("## Decision Slices")
    lines.append("")
    lines.append(
        "Each list values an item on its own. For an item that would replace one in "
        "the stack, Marginal Decisions has the difference."
    )
    lines.append("")
    lines.append("### Actionable By Total QALY")
    lines.append("")
    lines.extend(render_ranking_table(payload["rankings"]["actionable_by_total_qaly"]))
    lines.append("")
    lines.append("### Actionable By $/QALY")
    lines.append("")
    lines.extend(
        render_ranking_table(payload["rankings"]["actionable_by_cost_per_qaly"])
    )
    lines.append("")
    lines.append("### Supplement Candidates By $/QALY")
    lines.append("")
    lines.extend(
        render_ranking_table(
            payload["rankings"]["supplement_candidates_by_cost_per_qaly"]
        )
    )
    lines.append("")
    lines.append("### Free Positive Actions")
    lines.append("")
    lines.extend(render_ranking_table(payload["rankings"]["free_positive_actions"]))
    lines.append("")
    lines.append("### Negative Actionable Items")
    lines.append("")
    lines.extend(render_ranking_table(payload["rankings"]["negative_actionable"]))
    lines.append("")
    lines.append("## Ranking")
    lines.append("")
    lines.append(
        "| Item | Status | Type | Total QALY | Days | Cost | $/QALY | "
        "Mortality QALY | Heart Attacks | Direct Harm | QOL QALY |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for item in payload["items"]:
        cpq = "—"
        if item["cost_per_qaly"] is not None:
            cpq = f"{about(item)}${item['cost_per_qaly']:,}"
        harm_mark, qol_mark = _unsourced_harm_marks(item)
        lines.append(
            f"| {item['name']} | {item['status']} | {item['display_category']} | "
            f"{item['total_qaly']:.4f} | {item['days']:.1f} | "
            f"{format_item_cost(item)} | {cpq} | "
            f"{item['mortality_qaly']:.4f} | {item['heart_attack_qaly']:.4f} | "
            f"{item['direct_harm_qaly']:.4f}{harm_mark} | "
            f"{item['qol_qaly']:.4f}{qol_mark} |"
        )
    lines.append("")
    lines.append(
        "† includes a harm with no primary source for its size, which counts at "
        f"{UNSOURCED_HARM_GUARD.multiplier_mean:.1%} of the authored loss on average. "
        "That is a guess: in each draw it lies between nothing and twice as much. See "
        "Notes By Item. Heart Attacks are the non-fatal ones that a fall in cholesterol "
        "or blood pressure prevents."
    )
    lines.extend(estimated_price_lines(payload["items"]))
    lines.append("")
    lines.append("## Notes By Item")
    lines.append("")
    for item in payload["items"]:
        lines.append(f"### {item['name']}")
        lines.append("")
        lines.append(
            f"- Estimate: {item['total_qaly']:.4f} QALY ({item['days']:.1f} days), "
            f"sanity range [{item['range_low_qaly']:.3f}, {item['range_high_qaly']:.3f}]"
        )
        lines.append(f"- Reference-case status: {item['reference_case_status']}")
        if item["qaly_lineage"]["issues"]:
            lines.append(
                "- Utility-lineage gaps: " + ", ".join(item["qaly_lineage"]["issues"])
            )
        unsourced = [
            harm
            for harm in item.get("harm_evidence") or []
            if harm["classification"] != "sourced"
        ]
        if unsourced:
            lines.append(
                "- Harms whose size has no primary source: "
                + ", ".join(
                    f"{harm['id']} x{harm['multiplier']:.3f} ({harm['basis']})"
                    for harm in unsourced
                )
            )
        lines.append(f"- Why: {item['rationale']}")
        lines.append(f"- Personalization: {item['personalization']}")
        if item["sources"]:
            lines.append(f"- Sources: {', '.join(item['sources'])}")
        else:
            lines.append(
                "- Sources: no robust, directly on-point human outcome source found in this pass"
            )
        lines.append("")
    return "\n".join(lines)


def main(context: ProtocolContext | None = None) -> None:
    # The default context is for publishing, so its private answers stay unread.
    context = resolve_protocol_context(context, private_answers=False)
    personal = context.publish_personal_inputs
    if not personal:
        context = without_private_inputs(context)
    baseline = load_baseline(context)
    # Blood-pressure and alcohol inputs come from health.db; an unknown status
    # becomes a prior expectation (or needs-input flag), never a silent "no".
    context = apply_profile_inputs(context, baseline)
    specs = build_specs(baseline, context)
    specs.update(build_additional_specs(baseline, context))
    protocol_items = load_protocol_items(context)

    missing = [item["id"] for item in protocol_items if item["id"] not in specs]
    if missing:
        raise RuntimeError(f"Missing specs for protocol items: {missing}")

    internal_estimates = [
        estimate_item(
            item,
            specs[item["id"]],
            baseline,
            context,
            active_interaction_tags=(),
            include_draws=True,
        )
        for item in protocol_items
    ]
    estimates_by_id = {item["id"]: item for item in internal_estimates}
    current_ids = list(context.person.items_in_use)
    current_state = evaluate_protocol_state(
        current_ids,
        estimates_in_stack(estimates_by_id, current_ids),
        specs,
        context,
    )
    state_marginal_decisions = build_state_marginal_decision_table(
        protocol_items,
        estimates_by_id,
        specs,
        context,
    )
    protocol_optimizers = build_protocol_optimizers(
        protocol_items,
        estimates_by_id,
        specs,
        context,
    )
    # Local imports: both import this module.
    from .public_sources import read_public_sources
    from .sleep_stack import optimize_sleep_stack

    sleep_stack_started = time.perf_counter()
    sleep_stack = optimize_sleep_stack(
        protocol_items,
        estimates_by_id,
        specs,
        context,
    )
    sleep_stack["runtime_seconds"] = round(time.perf_counter() - sleep_stack_started, 1)
    estimates = [public_estimate_payload(item) for item in internal_estimates]
    estimates.sort(key=lambda x: x["total_qaly"], reverse=True)
    current_stack_drop_table = [
        row for row in state_marginal_decisions if row["action"] == "drop"
    ]

    payload = {
        "generated_at": date.today().isoformat(),
        "profile": profile_payload(context.profile),
        "reference_case": reference_case_payload(),
        "cost_perspective": cost_perspective_payload(context.insurance),
        "assumptions": {
            "qaly_discount_rate": QALY_DISCOUNT_RATE,
            "cost_discount_rate": COST_DISCOUNT_RATE,
            "n_simulations": N_SIMULATIONS,
            "method": (
                "Fresh item-by-item assumptions: structured components are simulated through "
                "Optiqal's vectorized lifecycle model with skeptical confounding priors and direct harms; "
                "quality-of-life components are hand-estimated annual utilities discounted "
                "over item-specific durability windows."
            ),
            "state_draw_model": {
                "type": "paired_latent_rank_copula",
                "description": (
                    "Each Monte Carlo row is treated as one latent personal world. Item draws keep "
                    "their original marginal distributions but are rank-paired through shared global, "
                    "mechanism, and category factors before full-state values and marginal deltas are "
                    "computed. What several items can share is an exception: what a change in LDL "
                    "cholesterol or blood pressure brings, an effect on deaths that two products "
                    "have in common, and the harm of a dose. Each of these keeps its row and counts "
                    "once for all of the items together, and only the rest of their draws is "
                    "rank-paired."
                ),
                "global_score_weight": LATENT_GLOBAL_SCORE_WEIGHT,
                "mechanism_score_weight": LATENT_MECHANISM_SCORE_WEIGHT,
                "category_score_weight": LATENT_CATEGORY_SCORE_WEIGHT,
                "max_shared_score_weight": LATENT_MAX_SHARED_SCORE_WEIGHT,
            },
            "protocol_optimizer": {
                "wtp": PROTOCOL_OPTIMIZER_WTP,
                "min_improvement": PROTOCOL_OPTIMIZER_MIN_IMPROVEMENT,
                "search_strategy": "greedy_full_state_local_search",
            },
            "caveat": (
                "These are explicit judgment calls, not clinical truth. The point is to create "
                "a transparent, reusable benchmark that can later be upgraded to a study-level Bayesian model."
            ),
        },
        "baseline": {k: v for k, v in baseline.items() if not k.startswith("_")},
        "summary": {
            "needs_input": needs_input_flags(baseline, context.profile),
            "private_inputs_note": (None if personal else PRIVATE_INPUTS_NOTE),
            "n_items": len(estimates),
            "total_stack_qaly": current_state["total_qaly"],
            "total_stack_days": current_state["total_days"],
            "standalone_additive_qaly": current_state["additive_qaly"],
            "state_uncharged_start_qaly": current_state["uncharged_start_qaly"],
            "state_stack_interaction_qaly": current_state["stack_interaction_qaly"],
            "items_within_range": sum(1 for item in estimates if item["within_range"]),
            "items_outside_range": sum(
                1 for item in estimates if not item["within_range"]
            ),
            "items_needing_utility_lineage": sum(
                1
                for item in estimates
                if item["reference_case_status"] == "needs_utility_lineage"
            ),
            "items_using_fallback_utility_lineage": sum(
                1
                for item in estimates
                if any(
                    "uses_fallback" in issue for issue in item["qaly_lineage"]["issues"]
                )
            ),
            "qol_evidence_guard": qol_evidence_guard_summary(estimates),
            "unsourced_harms": unsourced_harm_summary(estimates),
            "predeclared_range_drift": predeclared_range_drift(estimates),
        },
        "current_state": public_state_payload(current_state),
        "state_marginal_decisions": state_marginal_decisions,
        "protocol_optimizers": protocol_optimizers,
        "sleep_stack": sleep_stack,
        "current_stack_drop_table": current_stack_drop_table,
        "rankings": build_decision_rankings(estimates),
        "items": estimates,
    }

    text = everything = json.dumps(payload, indent=2) + "\n"
    if not personal:
        left_out: set[str] = set()
        payload = only_listed_fields(
            json.loads(everything), published_fields(), left_out
        )
        text = json.dumps(payload, indent=2) + "\n"
        if unknown := unknown_fields(left_out):
            print(
                "Left out, because published_fields.json doesn't know them: "
                + ", ".join(unknown)
            )
    # From here on, everything comes from the text of the file.
    payload = json.loads(text)
    estimates, sleep_stack = payload["items"], payload["sleep_stack"]
    markdown = render_markdown(payload) + "\n"
    if not personal:
        sources = read_public_sources(context)
        check_profile(context.profile, sources)
        check_published(everything, markdown, sources)
    context.output_json.write_text(text)
    context.output_md.write_text(markdown)

    top = estimates[:8]
    print("Wrote:")
    print(f"  {context.output_json}")
    print(f"  {context.output_md}")
    print("")
    print("Top items by personalized ground-up total QALY:")
    for item in top:
        print(
            f"  {item['name']:<28} {item['total_qaly']:>7.4f} QALY  ({item['days']:>5.1f} days)"
        )
    print("")
    print(
        f"Total stack: {payload['summary']['total_stack_qaly']:.4f} QALY ({payload['summary']['total_stack_days']:.1f} days)"
    )
    guard = payload["summary"]["qol_evidence_guard"]
    print(
        "QoL evidence guard: general "
        f"{guard['general_qol_claimed_qaly']:+.4f} -> {guard['general_qol_effective_qaly']:+.4f} QALY "
        f"({guard['n_general_claims_guarded']} claims); sleep "
        f"{guard['sleep_qol_claimed_qaly']:+.4f} -> {guard['sleep_qol_effective_qaly']:+.4f} QALY "
        f"({guard['n_sleep_claims_guarded']} claims)"
    )
    print(
        f"Unsourced harm terms across protocol items: "
        f"{len(payload['summary']['unsourced_harms'])}"
    )
    headline_wtp = str(PROTOCOL_OPTIMIZER_WTP)
    for label, block in (
        (
            f"${PROTOCOL_OPTIMIZER_WTP:,}/QALY",
            sleep_stack["net_benefit"].get(headline_wtp),
        ),
        ("QALY only", sleep_stack["qaly"]),
    ):
        if not block:
            continue
        delta = block["delta_vs_current"]
        print(
            f"Sleep stack optimum ({label}, {sleep_stack['state_count']:,} states, "
            f"{sleep_stack['runtime_seconds']:.1f}s): "
            f"{', '.join(block['optimum']['names']) or '(none)'}; "
            f"{delta['delta_qaly']:+.4f} QALY ({delta['delta_days']:+.1f} days) vs current, "
            f"P>0 {delta['p_delta_positive']:.1%}, "
            f"cost {about(delta)}{delta['delta_cost']:+,.0f}"
        )
    drift = payload["summary"]["predeclared_range_drift"]
    print(
        f"Sanity check: {payload['summary']['items_within_range']}/{payload['summary']['n_items']} "
        f"item estimates inside predeclared ranges (frozen {drift['frozen_at']}; "
        f"{len(drift['ranges_edited_since_freeze'])} ranges edited since freeze; "
        f"{len(drift['items_added_after_freeze'])} items added after it, "
        f"{len(drift['items_missing_from_freeze'])} missing from it undeclared)"
    )
    outside = [item for item in estimates if not item["within_range"]]
    if outside:
        print(
            "Outside range (the ranges were authored before the evidence "
            "discounts and the exercise mortality effects, and are deliberately "
            "NOT rewritten to match):"
        )
        for item in outside:
            print(
                f"  {item['name']}: {item['total_qaly']:.4f} vs "
                f"[{item['range_low_qaly']:.4f}, {item['range_high_qaly']:.4f}]"
            )


if __name__ == "__main__":
    main()
