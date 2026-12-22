"""Personalized protocol assumptions and ground-up analysis for Max.

This is the canonical implementation backing the protocol exports. Site scripts
should call into this module rather than owning parallel model logic.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import exercise as ex
from .bundles import BUNDLES, Bundle, purchase_cost, shared_product_costs
from .catalog import (
    CATALOG,
    UNINSURED,
    CatalogEntry,
    InsuranceContext,
    blank_entry,
    public_display_category,
)
from .confounding import (
    CATEGORY_PRIORS,
    ConfoundingPrior,
    get_confounding_prior,
    publication_bias_correct,
)
from .exercise import ExerciseModel
from .harm_annotations import (
    DEFAULT_HARM_GUARD,
    HarmGuardMode,
    guarded_harm_effects,
    guarded_interaction_rules,
    item_harm_evidence_payload,
    negative_qol_guard,
)
from .intervention import (
    Distribution,
    Intervention,
    MortalityEffect,
    allocate_interaction_rule,
)
from .preventive_items import (
    ALCOHOL_AHI_INCREASE,
    ALCOHOL_BREATHING_MODES,
    ALCOHOL_MORTALITY_STUDY_QUALITY,
    ALCOHOL_MORTALITY_URL,
    ALCOHOL_SLEEP_APNEA_FULL_TEXT_URL,
    ALCOHOL_SLEEP_APNEA_URL,
    ALCOHOL_STOP_ID,
    ALCOHOL_STOP_SANITY_RANGE,
    ALCOHOL_STOP_YEARS,
    ALCOHOL_TRIAL_DRINKS_PER_NIGHT,
    BP_CUFF_ID,
    BP_CUFF_LEAD_TIME_YEARS,
    BP_CUFF_MORTALITY_STUDY_QUALITY,
    BP_CUFF_PRICE_USD,
    BP_CUFF_SANITY_RANGE,
    BP_STATUSES_HYPERTENSIVE,
    BP_STATUSES_KNOWN,
    BP_TREATMENT_SBP_REDUCTION_MMHG,
    CDC_ADULT_SCHEDULE_URL,
    CDC_FLU_BURDEN_URL,
    CDC_FLU_PRICE_LIST_URL,
    CMS_PFS_URL,
    DEFAULT_ALCOHOL_BREATHING_MODE,
    DEFAULT_FLU_ATTACK_RATE,
    FLU_QALD_URL,
    FLU_VACCINE_ELDERLY_REVIEW_URL,
    FLU_VACCINE_FEVER_CONTROL,
    FLU_VACCINE_FEVER_VACCINATED,
    FLU_VACCINE_HORIZON_YEARS,
    FLU_VACCINE_ID,
    FLU_VACCINE_MORTALITY_STUDY_QUALITY,
    FLU_VACCINE_REVIEW_URL,
    FLU_VACCINE_RR,
    FLU_VACCINE_RR_65_PLUS,
    FLU_VACCINE_SANITY_RANGE,
    USPSTF_HYPERTENSION_URL,
    AlcoholBreathingMode,
    FluAttackRate,
    alcohol_band_label,
    alcohol_breathing_relief,
    alcohol_change_hazard_ratio,
    alcohol_change_log_sd,
    alcohol_excess_rr,
    bp_cuff_parameters,
    flu_vaccine_parameters,
)
from .priors import load_priors
from .profile import Profile
from .protocol_overlap import OverlapMode, ProtocolInteractionEvaluator
from .provisional_params import (
    EIGHT_SLEEP_POD6_SANITY_RANGE,
    EIGHT_SLEEP_POD6_UPGRADE_ID,
    L_THEANINE_BEDTIME_ID,
    L_THEANINE_BEDTIME_SANITY_RANGE,
)
from .publishing import (
    LOG_NOT_READ,
    PRIVATE_INPUTS_NOTE,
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
    SELF_REPORT_ENV,
    SelfReportedRoutine,
    self_reported_routine_from_env,
    self_reported_routine_from_payload,
)
from .simulate import simulate_qaly_profile_vectorized
from .sleep import (
    COMPONENT_MAX_ANNUAL_QALY_LOSS,
    DURATION_THRESHOLD_SD_H,
    AirwayContributorEstimate,
    DurationBurdenMode,
    DurationThresholdPrior,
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
    short_threshold_moments,
    sleep_baseline_mortality_multiplier,
    sleep_intervention_mortality_hr_multiplier,
    sleep_utility_lineage,
)
from .sleep_baseline import (
    WHOOP_ASLEEP_HOURS_SQL,
    DevicePairingMode,
    DurationConstruct,
    OffsetMode,
    combine_device_nights,
    duration_for_construct,
    duration_sd_for_construct,
    rounded_window,
    self_report_offset_hours,
    self_report_offset_sd_hours,
    self_report_scale_slope,
    sleep_duration_nights,
    sleep_window,
)
from .sleep_items import (
    CBT_I_COMPONENTS,
    CBT_I_ID,
    CBT_I_QOL_YEARS,
    CBT_I_SOURCES,
    SLEEP_EXTENSION_ID,
    SLEEP_EXTENSION_SOURCES,
    ZOLPIDEM_MOTN_ID,
    ZOLPIDEM_MOTN_SOURCES,
    cbt_i_effect,
    cbt_i_personalization,
    read_hypnotic_rescue_log,
    sleep_extension_effect,
    sleep_extension_personalization,
    sleep_metrics_inputs_payload,
    withheld_hypnotic_rescue_log,
    zolpidem_motn_effect,
    zolpidem_motn_personalization,
)
from .sleep_overlap import mortality_exposure_weights
from .sleep_residual import ResidualMode, apply_sleep_residual_rule
from .stack_interactions import DEFAULT_OVERLAP_ORDER, OverlapOrder

N_SIMULATIONS = 40_000
SEED = 42
QALY_DISCOUNT_RATE = DEFAULT_REFERENCE_CASE.health_discount_rate
COST_DISCOUNT_RATE = DEFAULT_REFERENCE_CASE.cost_discount_rate
ACTIONABLE_STATUSES = {"considering", "testing", "watching"}
CURRENT_STACK_STATUSES = {"taking", "testing"}
# Item statuses set from the spec when a personal input is missing or shows the
# item does not apply; both lie outside ACTIONABLE_STATUSES and
# CURRENT_STACK_STATUSES, so the item is valued (at 0) but never ranked,
# added, dropped or optimized.
ItemInputStatus = Literal["needs_input", "not_applicable"]
ITEM_INPUT_STATUSES: tuple[ItemInputStatus, ...] = ("needs_input", "not_applicable")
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
    "sexual_or_mood_side_effects": SEXUAL_FUNCTION_QOL + STRESS_QOL,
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
}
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
PROTOCOL_OPTIMIZER_MAX_STEPS = 40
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


# How the ground-up path treats a hypertension status that health.db cannot
# establish (no usable BP readings and no declared diagnosis):
#   "prior": expectation over the NCHS age/sex prevalence prior, flagged as
#            needing input;
#   "assume_false": read it as normotensive (the behaviour before BP status
#            was tri-state), kept for sensitivity runs.
UnknownHypertensionMode = Literal["prior", "assume_false"]


@dataclass(frozen=True)
class ProtocolContext:
    """Container for personalized protocol inputs and filesystem locations."""

    root: Path
    protocol_json: Path
    health_db: Path
    output_json: Path
    output_md: Path
    profile: Profile
    home_sleep_study: SleepStudyResult
    duration_construct: DurationConstruct = "calibrated_self_report"
    # Sleep-duration methodology switches (2026-11-29). The old construct is
    # device_pairing_mode="unpaired", offset_mode="flat",
    # duration_burden_mode="point". duration_threshold_prior picks the prior
    # on the 7 h edge in the expected burden ("symmetric" or "one_sided").
    device_pairing_mode: DevicePairingMode = "paired"
    offset_mode: OffsetMode = "duration_dependent"
    duration_burden_mode: DurationBurdenMode = "expected"
    duration_threshold_prior: DurationThresholdPrior = "symmetric"
    breathing_mortality_gate_override: float | None = None
    overlap_mode: OverlapMode = "component"
    # Benefit-cluster queue: "claimed_value" (default) ranks members by claimed
    # value, the minimum-penalty order; "evidence_tier" ranks by study-quality
    # tier first (see stack_interactions.OverlapOrder).
    overlap_order: OverlapOrder = DEFAULT_OVERLAP_ORDER
    residual_mode: ResidualMode = "evidence_rule"
    # "symmetric_floor" (default) shrinks unsourced harms with the same
    # evidence machinery benefits get, but never below the mildest tier;
    # "symmetric" drops that floor; "benefits_only" reproduces the earlier
    # one-sided guard exactly. See optiqal/harm_annotations.py.
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD
    # "measured" gives exercise items sourced mortality legs, with strength
    # and interval doses from the declared routine and aerobic volume from
    # the workouts table; "legacy" reproduces the strain-only, QoL-only
    # exercise model (see build_exercise_specs).
    exercise_model: ExerciseModel = "measured"
    # Who pays for each item. ``UNINSURED`` prices everything at the catalog's
    # cash retail sticker, which is what this path did before insurance was
    # represented; any other context prices coverable items (prescriptions,
    # DME, specialist devices) at expected out-of-pocket cost through
    # ``InsuranceContext.patient_cost`` and the item's ``AccessProfile``.
    insurance: InsuranceContext = UNINSURED
    unknown_hypertension: UnknownHypertensionMode = "prior"
    # The default output is the public site's data folder. Blood-pressure
    # means and reading dates are a health-data class the payload did not
    # carry before, so they stay out of it (status and day counts only)
    # unless this is set.
    publish_bp_readings: bool = False
    # Logged zolpidem doses (rescue-night counts, strengths, time-of-day
    # labels) are a health-data class the payload did not carry before. The
    # middle-of-the-night rescue item's value, cost and text are all
    # functions of that log, so an output cannot use the log without
    # revealing it: unless this is set, the log is not read, the item is not
    # valued (needs input) and the payload is the same whatever the log
    # holds.
    publish_hypnotic_log: bool = False
    # The declared routine, alcohol intake, blood pressure and workout log are
    # private. Unless this is set, ``main`` values its output without them, so
    # the output cannot depend on them. See optiqal/publishing.py.
    publish_personal_inputs: bool = False
    # Off: ``load_baseline`` leaves the workout, blood-pressure and alcohol logs
    # closed. ``publishing.without_private_inputs`` turns it off.
    read_private_logs: bool = True
    # The person's declared routine and inputs (strength, intervals, alcohol,
    # BP medication; source "self_report"). One precedence for every answer: a
    # value set on ``profile`` in code wins, then this self-report, then
    # health.db's log. None = nothing declared, so every habit is unknown.
    self_reported_routine: SelfReportedRoutine | None = None
    # ``(declared, resolved)`` profiles, kept by ``apply_profile_inputs`` when it
    # writes the resolved blood-pressure and alcohol inputs into ``profile``.
    # Those are not declarations; ``declared_profile`` uses the pair to tell them
    # apart. None = ``profile`` is still as declared.
    profile_resolution: tuple[Profile, Profile] | None = None
    # Breathing leg of stopping alcohol (preventive_items.ALCOHOL_BREATHING_MODES):
    # "dose_scaled" (default) scales the Kolla 2018 overall effect to the
    # weekly intake on a study-burden curve without the engine's REI-5 jump;
    # "off" drops the leg; "per_drink_night" is the first form (full trial
    # effect per drink, OSA-subgroup effect at REI >= 5), kept for comparison.
    alcohol_breathing: AlcoholBreathingMode = DEFAULT_ALCOHOL_BREATHING_MODE
    # Influenza illness rate for the flu vaccine's QoL leg
    # (preventive_items.FLU_ATTACK_RATES): "cdc" (default) is the CDC 2023-24
    # symptomatic illness rate; "trial_control" the Cochrane control-arm
    # lab-confirmed risk (about a fifth of it at 18-49).
    flu_attack_rate: FluAttackRate = DEFAULT_FLU_ATTACK_RATE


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
        has_hypertension=False,
        activity_level="active",
    ),
    home_sleep_study=pooled_home_sleep_study(),
    # The repository is public, so the person's declared inputs are read from
    # OPTIQAL_SELF_REPORT (a private JSON file path or inline JSON), like the
    # birth date; unset means nothing is declared.
    self_reported_routine=self_reported_routine_from_env(),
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
    # None keeps the catalog entry's flag; True lets a personalized overlay
    # carry a mortality leg the generic entry lacks (still null at HR 1.0).
    has_direct_mortality_effect: bool | None = None
    # "needs_input": a personal input the value depends on is missing;
    # "not_applicable": the inputs show the item does not apply. Either way the
    # spec is null (value 0) and apply_spec_input_statuses gives the item that
    # status, which keeps it out of rankings, the add/drop table and the
    # optimizers. ``missing_inputs`` names what a needs_input item lacks.
    input_status: ItemInputStatus | None = None
    missing_inputs: tuple[str, ...] = ()
    # Sticker annual cost computed from runtime inputs (e.g. a per-use price
    # times logged uses). None keeps the catalog entry's annual_cost.
    annual_cost: float | None = None
    # An authored yearly quality-of-life loss (>= 0) that comes with the gain in
    # ``qol_annual``. Kept apart so the gain takes the benefit guard and the
    # loss takes the harm guard; netting them first would hand the loss the
    # gain's multiplier.
    qol_penalty_annual: float = 0.0
    # False when the item's hazard ratio is already for death from any cause,
    # so its sleep relief must not add a second mortality gain. The relief
    # still counts for quality of life.
    sleep_relief_adds_mortality: bool = True


@dataclass(frozen=True)
class ResolvedStackSpec:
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
    has_direct_mortality_effect: bool | None = None
    input_status: ItemInputStatus | None = None
    missing_inputs: tuple[str, ...] = ()
    annual_cost: float | None = None
    qol_penalty_annual: float = 0.0
    sleep_relief_adds_mortality: bool = True


def _protocol_confounding_prior_values(prior_key: str) -> tuple[float, float]:
    prior = PROTOCOL_CONFOUNDING_PRIORS[prior_key]
    return float(prior["alpha"]), float(prior["beta"])


def _apply_protocol_confounding_priors(
    specs: dict[str, StackSpec],
) -> dict[str, StackSpec]:
    """Fill shipped protocol priors without overriding explicit caller values."""
    resolved: dict[str, StackSpec] = {}
    for item_id, spec in specs.items():
        prior = PROTOCOL_CONFOUNDING_PRIORS.get(item_id)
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


def resolve_protocol_context(context: ProtocolContext | None = None) -> ProtocolContext:
    """Return the provided protocol context or the default personalized context.

    The default points at Max's personal files under ``~``. Environment
    overrides let CI and other machines (which lack those files) redirect the
    health DB and protocol JSON to fixtures without code changes:
    ``OPTIQAL_HEALTH_DB`` and ``OPTIQAL_PROTOCOL_JSON``.
    """
    if context is not None:
        return context

    health_db_override = os.environ.get("OPTIQAL_HEALTH_DB")
    protocol_json_override = os.environ.get("OPTIQAL_PROTOCOL_JSON")
    if not health_db_override and not protocol_json_override:
        return DEFAULT_PROTOCOL_CONTEXT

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
    )


def make_spec(
    item_id: str,
    observed_hr: float | None = None,
    log_sd: float | None = None,
    conf_alpha: float | None = None,
    conf_beta: float | None = None,
    qol_annual: float | None = None,
    qol_years: float | None = None,
    low_qaly: float = math.nan,
    high_qaly: float = math.nan,
    personalization: str | None = None,
    rationale: str | None = None,
    sources: tuple[str, ...] | None = None,
    general_qol_utility_weight_ids: tuple[str, ...] | None = None,
    general_qol_lineage_note: str | None = None,
    sleep_component_relief: dict[str, float] | None = None,
    airway_target_weights: dict[str, float] | None = None,
    apply_profile_effect_rules: bool = True,
    model_details: dict[str, Any] | None = None,
    has_direct_mortality_effect: bool | None = None,
    input_status: ItemInputStatus | None = None,
    missing_inputs: tuple[str, ...] = (),
    annual_cost: float | None = None,
    qol_penalty_annual: float = 0.0,
    sleep_relief_adds_mortality: bool = True,
) -> StackSpec:
    if input_status is not None and input_status not in ITEM_INPUT_STATUSES:
        raise ValueError(f"Unknown item input status: {input_status!r}")
    if not qol_penalty_annual >= 0.0:
        raise ValueError(
            f"qol_penalty_annual is a loss, so it must be >= 0: {qol_penalty_annual}"
        )
    return StackSpec(
        item_id=item_id,
        observed_hr=observed_hr,
        log_sd=log_sd,
        conf_alpha=conf_alpha,
        conf_beta=conf_beta,
        qol_annual=qol_annual,
        qol_years=qol_years,
        low_qaly=low_qaly,
        high_qaly=high_qaly,
        personalization=personalization,
        rationale=rationale,
        sources=None if sources is None else tuple(sources),
        general_qol_utility_weight_ids=(
            None
            if general_qol_utility_weight_ids is None
            else tuple(general_qol_utility_weight_ids)
        ),
        general_qol_lineage_note=general_qol_lineage_note,
        sleep_component_relief=None
        if sleep_component_relief is None
        else dict(sleep_component_relief),
        airway_target_weights=None
        if airway_target_weights is None
        else dict(airway_target_weights),
        apply_profile_effect_rules=apply_profile_effect_rules,
        model_details=None if model_details is None else dict(model_details),
        has_direct_mortality_effect=has_direct_mortality_effect,
        input_status=input_status,
        missing_inputs=tuple(missing_inputs),
        annual_cost=None if annual_cost is None else float(annual_cost),
        qol_penalty_annual=float(qol_penalty_annual),
        sleep_relief_adds_mortality=sleep_relief_adds_mortality,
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
    fallback_sources = tuple(base_entry.sources) if base_entry is not None else ()

    resolved = ResolvedStackSpec(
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
        sources=fallback_sources if spec.sources is None else tuple(spec.sources),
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
        has_direct_mortality_effect=spec.has_direct_mortality_effect,
        input_status=spec.input_status,
        missing_inputs=tuple(spec.missing_inputs),
        annual_cost=spec.annual_cost,
        qol_penalty_annual=spec.qol_penalty_annual,
        sleep_relief_adds_mortality=spec.sleep_relief_adds_mortality,
    )
    if spec.input_status is None:
        return resolved
    # An item its inputs hold back is not valued: no gain, no loss, no price.
    return replace(
        resolved,
        observed_hr=1.0,
        qol_annual=0.0,
        qol_penalty_annual=0.0,
        sleep_component_relief={},
        airway_target_weights={},
        annual_cost=0.0,
    )


def apply_spec_to_catalog_entry(
    base_entry: CatalogEntry,
    spec: StackSpec,
    *,
    annual_cost: float | None = None,
) -> CatalogEntry:
    """Apply a protocol overlay spec onto a canonical catalog entry.

    The price is ``annual_cost`` when given, else the spec's own, and then the
    item is bought on its own at that price; else the entry keeps its price or
    its share of a product. An item its inputs hold back is a blank entry: only
    what identifies it is kept.
    """
    resolved = resolve_stack_spec(spec, base_entry)
    if resolved.input_status is not None:
        return replace(
            blank_entry(base_entry),
            notes=resolved.rationale or base_entry.notes,
            sources=list(resolved.sources or base_entry.sources),
        )
    if annual_cost is None:
        annual_cost = resolved.annual_cost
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
        qol_penalty_annual=resolved.qol_penalty_annual,
        sleep_relief_adds_mortality=resolved.sleep_relief_adds_mortality,
        qol_years=resolved.qol_years,
        sleep_component_relief=dict(resolved.sleep_component_relief),
        airway_target_weights=dict(resolved.airway_target_weights),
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


def latest_lab_value(
    baseline: dict[str, Any],
    marker: str,
    default: float | None = None,
) -> float | None:
    parsed = _float_or_none(baseline.get("labs", {}).get(marker))
    return default if parsed is None else parsed


def glp1_obesity_qol_disutility(bmi_category: str) -> float:
    """Annual function/QOL decrement available to recover through weight loss."""
    return {
        "normal": 0.0,
        "overweight": 0.006,
        "obese": 0.025,
        "severely_obese": 0.050,
    }.get(bmi_category, 0.0)


def glp1_weight_loss_fraction(
    profile: Profile,
    *,
    cardiometabolic_signal: float,
) -> float:
    """Durable placebo-subtracted weight-loss fraction for a phenotype.

    STEP trials show about 12.4 percentage points placebo-subtracted loss at
    68 weeks in obesity/overweight trial populations. This converts that to a
    long-horizon expected fraction after persistence, discontinuation, and
    regain, and zeroes intentional weight loss for normal-BMI profiles.
    """
    if profile.bmi_category == "normal":
        return 0.0
    if profile.bmi_category == "overweight":
        raw = GLP1_STEP_WEIGHT_LOSS_FRACTION * (0.45 + 0.35 * cardiometabolic_signal)
    elif profile.bmi_category == "obese":
        raw = GLP1_STEP_WEIGHT_LOSS_FRACTION
    else:
        raw = GLP1_STEP_WEIGHT_LOSS_FRACTION * 1.10
    if profile.has_diabetes:
        raw *= GLP1_DIABETES_WEIGHT_LOSS_MULTIPLIER
    return raw * GLP1_DURABLE_EFFECT_FRACTION


def build_glp1_phenotype_model(
    baseline: dict[str, Any],
    profile: Profile,
) -> dict[str, Any]:
    """Phenotype-conditioned GLP-1 model for chronic semaglutide therapy."""
    bmi = profile.bmi_midpoint
    a1c = latest_lab_value(baseline, "HbA1c", 5.4)
    glucose = latest_lab_value(baseline, "Glucose", 90.0)
    cardio_need = float(baseline.get("derived", {}).get("cardio_need", 0.0))
    sleep_breathing_burden = float(
        baseline.get("derived", {})
        .get("sleep_component_burdens", {})
        .get("breathing", 0.0)
    )
    diabetes_signal = 1.0 if profile.has_diabetes or (a1c or 0) >= 6.5 else 0.0
    prediabetes_signal = max(
        clamp(((a1c or 0.0) - 5.6) / 0.8, 0.0, 1.0),
        clamp(((glucose or 0.0) - 100.0) / 25.0, 0.0, 1.0),
    )
    cardiometabolic_signal = clamp(
        0.45 * cardio_need
        + 0.25 * prediabetes_signal
        + 0.20 * profile.expected_hypertension
        + 0.20 * diabetes_signal
        + 0.10 * float(profile.smoking_status == "current")
        + 0.10 * clamp((profile.age - 45) / 20.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    durable_weight_loss_fraction = glp1_weight_loss_fraction(
        profile,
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
    observed_hr = profile_adjusted_observed_hr(GLP1_ALL_CAUSE_PROXY_HR, cv_transport)

    adiposity_signal = clamp((bmi - 25.0) / 10.0, 0.0, 1.0)
    weight_loss_signal = clamp(durable_weight_loss_fraction / 0.10, 0.0, 1.0)
    sleep_relief_signal = adiposity_signal * weight_loss_signal
    sleep_component_relief = {
        "breathing": round(0.18 * sleep_relief_signal, 4),
        "daytime": round(0.06 * sleep_relief_signal, 4),
        "quality": round(0.04 * sleep_relief_signal, 4),
    }
    if sleep_breathing_burden <= 0:
        sleep_component_relief = {key: 0.0 for key in sleep_component_relief}

    return {
        "bmi_category": profile.bmi_category,
        "bmi_midpoint": bmi,
        "a1c": a1c,
        "glucose": glucose,
        "cardio_need": round(cardio_need, 4),
        "diabetes_signal": round(diabetes_signal, 4),
        "prediabetes_signal": round(prediabetes_signal, 4),
        "cardiometabolic_signal": round(cardiometabolic_signal, 4),
        "durable_weight_loss_fraction": round(durable_weight_loss_fraction, 4),
        "excess_bmi_reversal_fraction": round(excess_bmi_reversal_fraction, 4),
        "annual_weight_qol_gain": round(annual_weight_qol_gain, 6),
        "annual_glycemic_qol_gain": round(annual_glycemic_qol_gain, 6),
        "annual_lean_mass_penalty": round(annual_lean_mass_penalty, 6),
        "annual_off_label_penalty": round(annual_off_label_penalty, 6),
        "net_qol_annual": round(net_qol_annual, 6),
        "cv_transport": round(cv_transport, 4),
        "observed_hr": round(observed_hr, 6),
        "all_cause_proxy_hr_source": GLP1_ALL_CAUSE_PROXY_HR,
        "sleep_component_relief": sleep_component_relief,
    }


def _sleep_metrics_inputs(baseline: dict[str, Any]) -> dict[str, Any]:
    return dict(baseline["derived"].get("sleep_metrics_inputs") or {})


def _max_sleep_qaly(components: tuple[str, ...] | list[str], years: float) -> float:
    """Unguarded ceiling: every listed component's whole burden relieved."""
    return sum(COMPONENT_MAX_ANNUAL_QALY_LOSS[c] for c in components) * discount_factor(
        years
    )


def build_cbt_i_spec(baseline: dict[str, Any]) -> StackSpec:
    """CBT-I: relief computed from the pooled WASO/latency change at runtime."""
    effect = cbt_i_effect(_sleep_metrics_inputs(baseline))
    return make_spec(
        CBT_I_ID,
        # Sanity range: zero to the unguarded ceiling of the one component
        # the item acts on over its one-year window (no mortality leg:
        # continuity carries no mortality weight).
        low_qaly=0.0,
        high_qaly=_max_sleep_qaly(CBT_I_COMPONENTS, CBT_I_QOL_YEARS),
        sleep_component_relief=effect.relief,
        personalization=cbt_i_personalization(effect),
        rationale=(
            "Multicomponent CBT-I is the first-line treatment for chronic insomnia "
            "(ACP 2016, strong; AASM 2021, strong). The model credits the pooled "
            "change in wake after sleep onset and sleep latency (Trauer 2015) on "
            "your measured baseline, held for one year (van der Zweerde 2019)."
        ),
        sources=CBT_I_SOURCES,
        model_details=effect.model_details,
        input_status="needs_input" if effect.needs_input else None,
        missing_inputs=effect.needs_input,
        annual_cost=effect.annual_cost,
    )


def build_sleep_extension_spec(baseline: dict[str, Any]) -> StackSpec:
    """Sleep extension: +1.2 h measured, through the expected duration burden."""
    inputs = _sleep_metrics_inputs(baseline)
    effect = sleep_extension_effect(inputs)
    return make_spec(
        SLEEP_EXTENSION_ID,
        # Judgment: sanity range only (no effect on the value), the APAP
        # item's upper bound, since both carry a duration/breathing
        # mortality leg over a long horizon.
        low_qaly=0.0,
        high_qaly=0.15,
        sleep_component_relief=effect.relief,
        personalization=sleep_extension_personalization(inputs, effect),
        rationale=(
            "An earlier bedtime aimed at 8.5 h in bed added 1.2 h/night of "
            "actigraphy sleep in a 2-week RCT of short sleepers (Tasali 2022). "
            "The model adds that change to your measured habitual duration and "
            "reads the duration burden, and its mortality share, off the "
            "expected-burden function."
        ),
        sources=SLEEP_EXTENSION_SOURCES,
        model_details=effect.model_details,
        input_status="needs_input" if effect.needs_input else None,
        missing_inputs=effect.needs_input,
    )


# Home sleep test REI at or above 5/h is sleep apnea (AASM).
SLEEP_APNEA_REI_THRESHOLD = 5.0


def build_zolpidem_motn_spec(
    baseline: dict[str, Any],
    context: ProtocolContext,
) -> StackSpec:
    """Zolpidem SL rescue: per-night PSG effect x the logged rescue frequency."""
    inputs = _sleep_metrics_inputs(baseline)
    derived = baseline["derived"]
    rescue_log = dict(derived.get("hypnotic_rescue_log") or {"status": "no_table"})
    profile = context.profile
    effect = zolpidem_motn_effect(
        inputs, rescue_log, sex=profile.sex, age=float(profile.age)
    )
    concomitant = tuple(
        CATALOG[str(item["id"])].name
        for item in load_protocol_items(context)
        if str(item.get("status", "")) in CURRENT_STACK_STATUSES
        and str(item["id"]) != ZOLPIDEM_MOTN_ID
        and "sedating" in CATALOG[str(item["id"])].interaction_tags
    )
    rei = (derived.get("sleep_study") or {}).get("rei")
    return make_spec(
        ZOLPIDEM_MOTN_ID,
        # Judgment: sanity range only (no effect on the value), the APAP
        # item's upper bound, since the duration share carries a mortality
        # leg over a long horizon.
        low_qaly=0.0,
        high_qaly=0.15,
        sleep_component_relief=effect.relief,
        personalization=zolpidem_motn_personalization(
            rescue_log,
            effect,
            sex=profile.sex,
            age=float(profile.age),
            concomitant_sedatives=concomitant,
            sleep_apnea_flag=None
            if rei is None
            else float(rei) >= SLEEP_APNEA_REI_THRESHOLD,
        ),
        rationale=(
            "Low-dose sublingual zolpidem is labelled for a middle-of-the-night "
            "awakening with at least 4 h left in bed. In a placebo-controlled "
            "PSG crossover it shortened the return to sleep and added sleep over "
            "the remaining 4 h; the model applies that per rescue night, times "
            "the rescue nights in your dose log, against your measured sleep."
        ),
        sources=ZOLPIDEM_MOTN_SOURCES,
        model_details=effect.model_details,
        input_status="needs_input" if effect.needs_input else None,
        missing_inputs=effect.needs_input,
        annual_cost=effect.annual_cost,
    )


def build_semaglutide_spec(
    baseline: dict[str, Any],
    profile: Profile,
) -> StackSpec:
    model = build_glp1_phenotype_model(baseline, profile)
    is_weight_indicated = profile.bmi_category != "normal"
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
            f"Raised blood sugar gives a glycemic gain of {glycemic_gain:.4f} "
            "QALY/year before the evidence guard."
            if glycemic_gain > 0
            else "No raised blood sugar is on record, so there is no glycemic gain."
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
    return make_spec(
        "semaglutide",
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
    """True when the context leaves every price at sticker (no payer share).

    With ``cost_share >= 1`` a covered claim and a denied one both cost the
    full sticker, so ``patient_cost`` returns the sticker for every item,
    unless the context covers ACA preventive services at $0.
    """
    return float(insurance.cost_share) >= 1.0 and not insurance.covers_aca_preventive


def item_annual_costs(
    item_id: str,
    sticker: float | None,
    insurance: InsuranceContext,
) -> tuple[float | None, float | None]:
    """Return ``(sticker, patient)`` annual cost for one protocol item.

    ``sticker`` is the catalog's cash retail price. ``patient`` is the expected
    out-of-pocket price under ``insurance`` for the item's ``AccessProfile``.
    When coverage changes nothing the authored sticker value is returned as
    the patient cost unchanged, so the uninsured path stays byte-identical.
    """
    if sticker is None:
        return None, None
    patient = insurance.patient_cost(float(sticker), CATALOG[item_id].access_profile)
    if patient == float(sticker):
        return sticker, sticker
    return sticker, patient


def cost_perspective_payload(insurance: InsuranceContext) -> dict[str, Any]:
    """Describe whose costs the $/QALY figures count."""
    sticker = is_sticker_perspective(insurance)
    return {
        "insurance_context": insurance.name,
        "perspective": "sticker" if sticker else "patient_out_of_pocket",
        "cost_share": float(insurance.cost_share),
        "denial_rate": dict(insurance.denial_rate),
        "covers_aca_preventive": bool(insurance.covers_aca_preventive),
        "note": (
            "Every item is priced at its cash retail sticker."
            if sticker
            else (
                "Coverable items (generic/brand Rx, DME, specialist devices) are priced at "
                "expected patient out-of-pocket cost under this insurance context; OTC "
                "supplements and behavioral items stay at sticker. Insurance moves who pays, "
                "not what the item costs: under a health-sector or societal perspective the "
                "sticker price is still the cost."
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


def profile_payload(profile: Profile) -> dict[str, Any]:
    """Serialize profile fields without leaking derived genetic details."""
    payload = asdict(replace(profile, genetic_profile=None))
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
) -> list[Any]:
    """Return stack-aware interaction rules activated for an item."""
    catalog_entry = CATALOG[item_id]
    tag_counts = Counter(active_interaction_tags)
    for tag in catalog_entry.interaction_tags:
        tag_counts[tag] += 1

    triggered = []
    for rule in catalog_entry.interaction_rules:
        threshold = rule.minimum_matches or len(rule.requires_tags)
        matches = sum(tag_counts[tag] for tag in rule.requires_tags)
        if matches >= threshold and all(
            tag_counts[tag] > 0 for tag in rule.requires_tags
        ):
            triggered.append(allocate_interaction_rule(rule, matches))
    return triggered


def harm_utility_lineage_payload(
    harm_sources: list[Any],
) -> dict[str, dict[str, Any]]:
    """Return explicit utility lineage for direct harms or interaction rules."""
    lineage: dict[str, dict[str, Any]] = {}
    for harm in harm_sources:
        weight_ids = HARM_UTILITY_WEIGHT_IDS.get(harm.id, ())
        note = (
            "Direct-harm QALY penalty is anchored to this fallback health-state utility; "
            "the catalog still owns the event probability or annual loss magnitude."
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
) -> dict[str, dict[str, Any]]:
    """Return direct plus triggered interaction harm lineage for an item."""
    catalog_entry = CATALOG[item_id]
    harms = list(catalog_entry.harm_effects)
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
    direct_status = utility_lineage_component_status(
        direct_weight_lineage,
        empty_status="needs_utility_lineage",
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
        if not direct_lineage or not direct_weight_lineage:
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
            "direct_harm": {
                "qaly": round(direct_harm_qaly, 6),
                "method": "harm_model_annual_or_event_loss",
                "reference_case_status": (
                    "not_applicable"
                    if abs(direct_harm_qaly) <= 1e-12
                    else direct_status
                ),
                "utility_lineage": direct_lineage,
            },
            "general_qol": {
                "qaly": round(general_qol_qaly, 6),
                "annual_utility": round(resolved.qol_annual, 6),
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
    # An item held by its inputs is never actionable, even before
    # apply_spec_input_statuses() gives it that status.
    if item.get("input_status"):
        return False
    return str(item.get("status", "")) in ACTIONABLE_STATUSES


def apply_spec_input_statuses(
    protocol_items: list[dict[str, Any]],
    specs: dict[str, StackSpec],
) -> list[dict[str, Any]]:
    """Give items whose spec sets ``input_status`` that status.

    The listed status (from protocol-data.json or the category) is kept as
    ``listed_status``. Items without an input status are returned unchanged. A
    current item keeps its status: it is in the state whatever its inputs say.
    It is still held (``input_status``): with no value there is no case for
    dropping it, so the drop table and the optimizers leave it where it is.
    """
    updated: list[dict[str, Any]] = []
    for item in protocol_items:
        spec = specs.get(str(item.get("id")))
        if spec is None or spec.input_status is None:
            updated.append(item)
            continue
        listed_status = item.get("status")
        updated.append(
            {
                **item,
                "status": (
                    listed_status
                    if str(listed_status or "") in CURRENT_STACK_STATUSES
                    else spec.input_status
                ),
                "listed_status": listed_status,
                "input_status": spec.input_status,
                "missing_inputs": list(spec.missing_inputs),
            }
        )
    return updated


def item_input_status_summary(estimates: list[dict[str, Any]]) -> dict[str, Any]:
    """Items valued at 0 because an input is missing or shows they do not apply."""
    return {
        "needs_input": [
            {"id": item["id"], "missing_inputs": list(item.get("missing_inputs", []))}
            for item in estimates
            if item.get("input_status") == "needs_input"
        ],
        "not_applicable": [
            item["id"]
            for item in estimates
            if item.get("input_status") == "not_applicable"
        ],
    }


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


def stable_random_seed(*parts: str) -> int:
    """Return a deterministic seed for item/component-level Monte Carlo draws."""
    digest = hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**32)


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


def latent_protocol_item_draws(
    item_id: str,
    estimate: dict[str, Any],
    *,
    legacy_entry: CatalogEntry | None = None,
) -> np.ndarray:
    """Pair draws, keeping the restored legacy tag ordering in its own cache."""
    cache_key = (
        "_legacy_latent_total_draws"
        if legacy_entry is not None
        else "_latent_total_draws"
    )
    legacy_signature = (
        (
            public_display_category(legacy_entry),
            tuple(sorted(set(legacy_entry.benefit_tags))),
            tuple(sorted(set(legacy_entry.interaction_tags))),
        )
        if legacy_entry is not None
        else None
    )
    cached = estimate.get(cache_key)
    if cached is not None and (
        legacy_entry is None
        or estimate.get("_legacy_latent_tag_signature") == legacy_signature
    ):
        return cached
    # Synthetic callers may supply already-paired arrays without standalone
    # draws. Preserve their existing contract in either overlap mode.
    if "_total_draws" not in estimate and "_latent_total_draws" in estimate:
        return estimate["_latent_total_draws"]
    score = latent_protocol_item_score(item_id, entry=legacy_entry)
    draws = rank_preserving_latent_draws(estimate["_total_draws"], score)
    estimate[cache_key] = draws
    if legacy_entry is not None:
        # A later sensitivity may restore legacy sedation tags after an
        # earlier legacy-overlap evaluation; it needs a new latent ordering.
        estimate["_legacy_latent_tag_signature"] = legacy_signature
    return draws


def load_protocol_items(context: ProtocolContext | None = None) -> list[dict[str, Any]]:
    context = resolve_protocol_context(context)
    existing = {}
    if context.protocol_json.exists():
        data = json.loads(context.protocol_json.read_text())
        existing = {item["id"]: item for item in data.get("supplements", [])}

    items = []
    for entry in CATALOG.values():
        prior = existing.get(entry.id, {})
        items.append(
            {
                "id": entry.id,
                "name": entry.name,
                "status": prior.get("status", status_for_category(entry.category)),
                "category": entry.category,
                "display_category": public_display_category(entry),
                "annual_cost": entry.annual_cost,
                "dose_notes": prior.get("dose_notes"),
                "time_of_day": prior.get("time_of_day"),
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


def sleep_study_payload(study: SleepStudyResult) -> dict[str, Any]:
    """JSON view of the home sleep study the baseline was updated with.

    A pooled record also lists its dates, its per-night records and its total
    sleep hours, so the per-night values stay visible next to the pooled ones.
    """
    payload: dict[str, Any] = {
        "date": study.study_date,
        "type": study.study_type,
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


def _format_rei(sleep_study: dict[str, Any]) -> str:
    value = sleep_study.get("rei")
    return "n/a" if value is None else f"{float(value):.1f}"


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
# Medication use is part of the brief's hypertension definition, so a person
# known to take none has P(HTN | untreated) = p (1 - t) / (1 - p t).
NCHS_DB511_HYPERTENSION_TREATMENT: dict[
    str, tuple[tuple[int, int | None, float], ...]
] = {
    "male": ((18, 39, 0.101), (40, 59, 0.463), (60, None, 0.674)),
    "female": ((18, 39, 0.214), (40, 59, 0.480), (60, None, 0.705)),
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
# Judgment: classify on readings in the year ending at the latest one. Each
# day's readings are averaged first, then the days, so a day with many cuff
# readings counts once. A component (systolic or diastolic) is usable only
# with readings on at least two days. Either usable component at or above its
# threshold is hypertensive; normotensive needs both usable and below; anything
# else leaves the status unknown.
BP_WINDOW_DAYS = 365
BP_MIN_READING_DAYS = 2
# Judgment: usual alcohol intake is the mean over logged days in the 90 days
# ending at the latest logged day. Unlogged days are unknown, not zero.
ALCOHOL_WINDOW_DAYS = 90


def _age_band(
    bands: tuple[tuple[int, int | None, float], ...], age: int
) -> tuple[int, int | None, float]:
    chosen = bands[0]
    for band in bands:
        if age >= band[0]:
            chosen = band
    return chosen


def hypertension_prevalence_prior(
    age: int, sex: str, *, untreated: bool = False
) -> dict[str, Any]:
    """NCHS Data Brief 511 hypertension prevalence for an age and sex.

    With ``untreated=True`` (the person is known to take no BP medication)
    the prior is conditioned on that: the brief counts everyone on BP
    medication as hypertensive, so P(HTN | untreated) = p (1 - t) / (1 - p t)
    with t the treated share among hypertensive adults of that age and sex.
    """
    low, high, prevalence = _age_band(NCHS_DB511_HYPERTENSION_PREVALENCE[sex], age)
    prior = {
        "probability": prevalence,
        "sex": sex,
        "age_band": f"{low}+" if high is None else f"{low}-{high}",
        "definition": "SBP >= 130 or DBP >= 80 mm Hg, or taking BP medication",
        "conditioned_on": None,
        "source": NCHS_DB511_URL,
    }
    if not untreated:
        return prior
    treated = _age_band(NCHS_DB511_HYPERTENSION_TREATMENT[sex], age)[2]
    return {
        **prior,
        "probability": prevalence * (1.0 - treated) / (1.0 - prevalence * treated),
        "population_probability": prevalence,
        "treated_share": treated,
        "conditioned_on": "taking no BP medication",
    }


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        is not None
    )


def read_blood_pressure(conn: sqlite3.Connection) -> dict[str, Any]:
    """Mean BP over the latest year of ``metrics`` readings, if any.

    Means are of daily means and are not rounded (classification uses them
    as is). Rows in a unit other than mmHg (or blank) are ignored.
    """
    empty = {
        "n_days": 0,
        "n_systolic_days": 0,
        "n_diastolic_days": 0,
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
        f"WHERE LOWER(key) IN ({placeholders}) AND value IS NOT NULL",
        keys,
    ).fetchall()
    rows = [
        row
        for row in rows
        if row["unit"] is None or str(row["unit"]).strip().lower() in {"mmhg", "mm hg"}
    ]
    if not rows:
        return empty
    last = max(str(row["date"])[:10] for row in rows)
    first_allowed = date.fromisoformat(last).toordinal() - BP_WINDOW_DAYS + 1
    window = [
        row
        for row in rows
        if date.fromisoformat(str(row["date"])[:10]).toordinal() >= first_allowed
    ]

    def daily_means(keys: tuple[str, ...]) -> list[float]:
        by_day: dict[str, list[float]] = {}
        for row in window:
            if row["key"] in keys:
                by_day.setdefault(str(row["date"])[:10], []).append(float(row["value"]))
        return [sum(values) / len(values) for values in by_day.values()]

    systolic = daily_means(BP_SYSTOLIC_KEYS)
    diastolic = daily_means(BP_DIASTOLIC_KEYS)
    days = {str(row["date"])[:10] for row in window}
    return {
        "n_days": len(days),
        "n_systolic_days": len(systolic),
        "n_diastolic_days": len(diastolic),
        "mean_systolic": None if not systolic else sum(systolic) / len(systolic),
        "mean_diastolic": None if not diastolic else sum(diastolic) / len(diastolic),
        "first_date": min(days),
        "last_date": last,
        "source": "metrics",
    }


def read_alcohol_intake(conn: sqlite3.Connection) -> dict[str, Any]:
    """Usual drinks/week from ``nutrition.alcohol_drinks`` logged days, if any."""
    empty = {"n_days": 0, "drinks_per_week": None, "source": "nutrition.alcohol_drinks"}
    if not _table_exists(conn, "nutrition"):
        return {**empty, "source": "no nutrition table"}
    columns = {row[1] for row in conn.execute("PRAGMA table_info(nutrition)")}
    if "alcohol_drinks" not in columns:
        return {**empty, "source": "no nutrition.alcohol_drinks column"}
    rows = conn.execute(
        "SELECT date, alcohol_drinks FROM nutrition WHERE alcohol_drinks IS NOT NULL"
    ).fetchall()
    if not rows:
        return empty
    last = max(str(row["date"])[:10] for row in rows)
    first_allowed = date.fromisoformat(last).toordinal() - ALCOHOL_WINDOW_DAYS + 1
    window = [
        float(row["alcohol_drinks"])
        for row in rows
        if date.fromisoformat(str(row["date"])[:10]).toordinal() >= first_allowed
    ]
    return {
        "n_days": len(window),
        "drinks_per_week": sum(window) / len(window) * 7.0,
        "last_date": last,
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
    """Hypertensive (True), normotensive (False) or unknown (None) from readings.

    A component counts only with readings on ``BP_MIN_READING_DAYS`` days.
    Either usable component at or above its threshold is hypertensive (the
    NCHS 511 / ACC-AHA 130/80 definition); normotensive needs both usable and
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


def resolve_hypertension_input(
    profile: Profile,
    blood_pressure: dict[str, Any],
    mode: UnknownHypertensionMode,
    *,
    publish_readings: bool = False,
    routine: SelfReportedRoutine | None = None,
    measured: bool | None = None,
) -> dict[str, Any]:
    """Hypertension status for the ground-up profile.

    Precedence: a declared diagnosis (``profile.has_hypertension``); declared
    BP medication (``True``: treated, so hypertensive whatever the readings
    say); an explicit ``profile.hypertension_probability``; then BP readings
    (``measured`` passes on what readings already showed); then unknown.
    ``has_hypertension=False`` says only that no diagnosis is declared. It does
    not outrank high readings, and without readings the prior applies, because
    the survey behind it counts undiagnosed cases. To state that the person
    does not have hypertension, set ``hypertension_probability=0``: 0 and 1 are
    answers and settle the status, anything between stays a guess. The
    medication answer is ``profile.taking_bp_medication`` when set, else the
    self-report's (``routine``); see :func:`resolve_bp_medication`. An unknown
    status under ``"prior"`` takes the NCHS 511 prevalence, and when no BP
    medication is declared, the prevalence conditioned on being untreated.
    ``has_hypertension`` and ``probability`` are what the model uses
    (``probability`` is set only when the status is not known).
    """
    if mode not in ("prior", "assume_false"):
        raise ValueError(f"Unknown unknown_hypertension mode: {mode!r}")
    taking_bp_medication, medication_source = resolve_bp_medication(profile, routine)
    prior = hypertension_prevalence_prior(
        profile.age, profile.sex, untreated=taking_bp_medication is False
    )
    result = {
        "mode": mode,
        "prior": prior,
        "taking_bp_medication": taking_bp_medication,
        "taking_bp_medication_source": medication_source,
        "readings": _published_bp_readings(blood_pressure, publish_readings),
    }
    probability = profile.hypertension_probability
    if measured is None:
        measured = classify_blood_pressure(blood_pressure)
    # What was said and measured, kept apart from the status it adds up to: one
    # of them decides the status and hides the others, and a later reader may
    # change that one.
    result["answers"] = {
        "diagnosed": profile.has_hypertension,
        "probability": probability,
        "measured": measured,
    }

    if profile.has_hypertension:
        status = "declared_hypertensive"
    elif taking_bp_medication:
        status = "treated_hypertensive"
    elif probability is not None:
        status = {0.0: "declared_normotensive", 1.0: "declared_hypertensive"}.get(
            probability, "declared_probability"
        )
    elif measured is not None:
        status = "measured_hypertensive" if measured else "measured_normotensive"
    else:
        status = "unknown"
        probability = prior["probability"] if mode == "prior" else None
    settled = status in BP_STATUSES_KNOWN
    return {
        **result,
        "status": status,
        "has_hypertension": status in BP_STATUSES_HYPERTENSIVE,
        "probability": None if settled else probability,
        "needs_input": not settled,
    }


def resolve_alcohol_input(
    profile: Profile,
    intake: dict[str, Any],
    routine: SelfReportedRoutine | None = None,
) -> dict[str, Any]:
    """Alcohol intake for the ground-up profile; unknown is "needs_input".

    Precedence, as for BP medication: a value a caller set on the profile
    itself; then the declared self-report (``routine``, source
    ``"self_report"``); then logged ``nutrition.alcohol_drinks`` rows; then
    unknown. A declared 0 is no drinking: no modifier and no needs-input flag.
    """
    logged = {
        "logged_n_days": int(intake.get("n_days") or 0),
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
    if intake.get("drinks_per_week") is not None:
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


RESOLVED_PROFILE_FIELDS = (
    "has_hypertension",
    "hypertension_probability",
    "taking_bp_medication",
    "alcohol_drinks_per_week",
)


def declared_profile(context: ProtocolContext) -> Profile:
    """``context.profile`` without what ``apply_profile_inputs`` wrote to it.

    A resolved field still holding the resolved value goes back to what was
    declared; one changed since then is a new declaration and stays.
    """
    if context.profile_resolution is None:
        return context.profile
    declared, resolved = context.profile_resolution
    return replace(
        context.profile,
        **{
            name: getattr(declared, name)
            for name in RESOLVED_PROFILE_FIELDS
            if getattr(context.profile, name) == getattr(resolved, name)
        },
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
    loaded. The status is then resolved once from the answers together, as if
    they had all been there from the start. The one reader of this input on the
    ground-up path, so a new declaration is never overwritten by an older
    baseline.

    An open answer is not a "no": ``has_hypertension=False`` alone says nothing,
    and ``hypertension_probability=0`` says "no". To take an answer back, load
    the baseline again.
    """
    profile = declared_profile(context)
    stored = (baseline.get("profile_inputs") or {}).get("hypertension") or {}
    answers = stored.get("answers") or {}
    medication, source = resolve_bp_medication(profile, context.self_reported_routine)
    if medication is None:
        medication = stored.get("taking_bp_medication")
        source = stored.get("taking_bp_medication_source")
    if medication is None:
        # A baseline that records the routine but resolved nothing from it.
        medication, source = resolve_bp_medication(
            profile, self_report_for(baseline, None)
        )
    if not profile.has_hypertension and profile.hypertension_probability is None:
        profile = replace(
            profile,
            has_hypertension=bool(answers.get("diagnosed")),
            hypertension_probability=answers.get("probability"),
        )
    resolved = resolve_hypertension_input(
        replace(profile, taking_bp_medication=medication),
        {},
        context.unknown_hypertension,
        measured=answers.get("measured"),
    )
    resolved["taking_bp_medication_source"] = source
    if "readings" in stored:
        resolved["readings"] = stored["readings"]
    return resolved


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
            "drinks_per_week": stored.get("logged_drinks_per_week"),
            "source": stored.get("logged_source"),
        },
        self_report_for(baseline, context),
    )


def apply_profile_inputs(
    context: ProtocolContext,
    baseline: dict[str, Any],
) -> ProtocolContext:
    """``context`` with the resolved profile inputs written into its profile.

    The declared profile is kept beside it (``context.profile_resolution``), so
    resolving again never reads a resolved value as a declaration. A hand-built
    baseline with neither a ``profile_inputs`` block nor a declared routine to
    go with it leaves the context unchanged.
    """
    if (
        not baseline.get("profile_inputs")
        and self_report_for(baseline, context) is None
    ):
        return context
    hypertension = hypertension_input_for(baseline, context)
    alcohol = alcohol_input_for(baseline, context)
    declared = declared_profile(context)
    profile = replace(
        declared,
        has_hypertension=bool(hypertension["has_hypertension"]),
        hypertension_probability=hypertension["probability"],
        # The resolved medication answer (profile, else self-report), so the
        # profile payload and later readers carry the value the status used.
        taking_bp_medication=hypertension.get(
            "taking_bp_medication", declared.taking_bp_medication
        ),
        alcohol_drinks_per_week=alcohol["drinks_per_week"],
    )
    if profile == context.profile:
        return context
    return replace(context, profile=profile, profile_resolution=(declared, profile))


def needs_input_flags(baseline: dict[str, Any]) -> list[str]:
    """Profile inputs the model had to assume because health.db lacks them."""
    inputs = baseline.get("profile_inputs") or {}
    flags = []
    if (inputs.get("hypertension") or {}).get("needs_input"):
        flags.append("blood_pressure")
    if (inputs.get("alcohol") or {}).get("needs_input"):
        flags.append("alcohol_intake")
    habits = (baseline.get("exercise_doses") or {}).get("needs_input") or []
    flags.extend(f"{habit}_routine" for habit in habits)
    if (baseline.get("exercise_90d") or {}).get("known") is False:
        flags.append("workout_log")
    return flags


def query_one(conn: sqlite3.Connection, sql: str) -> sqlite3.Row:
    row = conn.execute(sql).fetchone()
    if row is None:
        raise RuntimeError(f"Query returned no rows: {sql}")
    return row


def _round_or_none(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def sleep_duration_uncertainty_payload(
    context: ProtocolContext,
    measured_duration: Any,
    *,
    measured_sd: float | None,
    calibrated_sd: float | None,
    combined_sd: float | None,
) -> dict[str, Any]:
    """Each named component of the habitual-duration uncertainty, at runtime.

    Measured-scale components (device disagreement, sampling) pass through the
    self-report slope on the calibrated scale; the offset SE and the threshold
    SD add in quadrature. ``total_sd_h`` is the SD of the short-sleep gap
    T - H for the chosen construct and threshold prior (zero for the point
    hinge); ``threshold_sd_h`` is the normal SD the 9 h edge (and, under the
    symmetric prior, the 7 h edge) carries.
    """
    measured = measured_duration.hours
    threshold_sd = DURATION_THRESHOLD_SD_H
    short_mean, short_sd = short_threshold_moments(context.duration_threshold_prior)
    total = None if combined_sd is None else float(np.hypot(combined_sd, short_sd))
    return {
        "device_pairing_mode": context.device_pairing_mode,
        "offset_mode": context.offset_mode,
        "duration_burden_mode": context.duration_burden_mode,
        "duration_threshold_prior": context.duration_threshold_prior,
        "short_threshold_mean_h": round(short_mean, 4),
        "short_threshold_sd_h": round(short_sd, 4),
        "pairing_status": measured_duration.status,
        "devices": list(measured_duration.devices),
        "nights": measured_duration.nights,
        "paired_nights": measured_duration.paired_nights,
        "device_difference_whoop_minus_eight_mean_h": _round_or_none(
            measured_duration.device_difference_mean_h
        ),
        "device_difference_whoop_minus_eight_median_h": _round_or_none(
            measured_duration.device_difference_median_h
        ),
        "device_difference_whoop_minus_eight_sd_h": _round_or_none(
            measured_duration.device_difference_sd_h
        ),
        "device_disagreement_sd_h": round(
            measured_duration.device_disagreement_sd_h, 4
        ),
        "sampling_sd_h": round(measured_duration.sampling_sd_h, 4),
        "measured_sd_h": _round_or_none(measured_sd),
        "self_report_offset_h": None
        if measured is None
        else round(self_report_offset_hours(measured, context.offset_mode), 4),
        "self_report_offset_sd_h": None
        if measured is None
        else round(self_report_offset_sd_hours(measured, context.offset_mode), 4),
        "self_report_scale_slope": None
        if measured is None
        else self_report_scale_slope(measured, context.offset_mode),
        "calibrated_self_report_sd_h": _round_or_none(calibrated_sd),
        "construct_sd_h": _round_or_none(combined_sd),
        "threshold_sd_h": round(threshold_sd, 4),
        "total_sd_h": _round_or_none(total)
        if context.duration_burden_mode == "expected"
        else 0.0,
    }


def load_baseline(context: ProtocolContext | None = None) -> dict[str, Any]:
    context = resolve_protocol_context(context)
    conn = sqlite3.connect(f"file:{context.health_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    anchor_date = conn.execute("SELECT MAX(date) FROM sleep_nights").fetchone()[0]
    sleep_90 = sleep_window(conn, anchor_date, 90)
    sleep_30 = sleep_window(conn, anchor_date, 30)
    sleep_90_nights = sleep_duration_nights(conn, anchor_date, 90)
    training_180 = query_one(
        conn,
        f"""
        WITH recent AS (
          SELECT * FROM sleep_nights
          WHERE date >= date((SELECT MAX(date) FROM sleep_nights), '-180 day')
            AND whoop_strain IS NOT NULL
        )
        SELECT
          COUNT(*) AS days,
          AVG(whoop_strain) AS avg_strain,
          AVG(whoop_recovery) AS avg_recovery,
          AVG(whoop_hrv) AS avg_hrv,
          AVG(whoop_rhr) AS avg_rhr,
          AVG({WHOOP_ASLEEP_HOURS_SQL}) AS avg_sleep_h,
          AVG(whoop_sleep_perf) AS avg_sleep_perf,
          AVG(CASE WHEN whoop_strain >= 14 THEN 1.0 ELSE 0.0 END) AS high_strain_share,
          AVG(CASE WHEN whoop_strain >= 16 THEN 1.0 ELSE 0.0 END) AS very_high_strain_share
        FROM recent
        """,
    )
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
    for marker in target_markers:
        row = conn.execute(
            """
            SELECT value
            FROM bloodwork
            WHERE marker = ?
            ORDER BY date DESC
            LIMIT 1
            """,
            (marker,),
        ).fetchone()
        labs[marker] = row["value"] if row else None
    latest_lab_date = query_one(
        conn,
        "SELECT MAX(date) AS latest_lab_date FROM bloodwork",
    )["latest_lab_date"]
    latest_body_comp = conn.execute(
        """
        SELECT date, weight_kg, body_fat_pct, muscle_mass_kg, source
        FROM body_comp
        ORDER BY date DESC
        LIMIT 1
        """
    ).fetchone()
    body_comp_180 = query_one(
        conn,
        """
        WITH recent AS (
          SELECT * FROM body_comp
          WHERE date >= date((SELECT MAX(date) FROM sleep_nights), '-180 day')
            AND date <= (SELECT MAX(date) FROM sleep_nights)
        )
        SELECT
          COUNT(*) AS days,
          AVG(weight_kg) AS avg_weight_kg,
          AVG(body_fat_pct) AS avg_body_fat_pct,
          AVG(muscle_mass_kg) AS avg_muscle_mass_kg
        FROM recent
        """,
    )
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
    supplying_products = (
        {
            str(row["catalog_id"]): str(row["product_name"])
            for row in conn.execute(
                "SELECT catalog_id, product_name FROM catalog_product_mappings "
                "ORDER BY catalog_id, product_name"
            )
        }
        if has_product_mappings
        else {}
    )
    if context.read_private_logs:
        exercise_baseline = ex.load_exercise_baseline(
            conn, anchor_date, context.self_reported_routine
        )
        blood_pressure = read_blood_pressure(conn)
        alcohol_intake = read_alcohol_intake(conn)
    else:
        exercise_baseline = ex.unknown_exercise_baseline(LOG_NOT_READ, anchor_date)
        blood_pressure = {"n_days": 0, "source": LOG_NOT_READ}
        alcohol_intake = {"n_days": 0, "source": LOG_NOT_READ}
    # Logged zolpidem doses (counts only, never dates) for the
    # middle-of-the-night rescue item's frequency; a product the person maps
    # to that item counts as zolpidem too. Read only when the output may
    # publish them (``publish_hypnotic_log``).
    hypnotic_rescue_log = (
        {
            **read_hypnotic_rescue_log(
                conn,
                anchor_date,
                product_names=tuple(
                    name
                    for item_id, name in supplying_products.items()
                    if item_id == ZOLPIDEM_MOTN_ID
                ),
            ),
            "published": True,
        }
        if context.publish_hypnotic_log
        else withheld_hypnotic_rescue_log()
    )
    conn.close()
    profile_inputs = {
        "hypertension": resolve_hypertension_input(
            declared_profile(context),
            blood_pressure,
            context.unknown_hypertension,
            publish_readings=(
                context.publish_bp_readings and context.read_private_logs
            ),
            routine=context.self_reported_routine,
        ),
        "alcohol": resolve_alcohol_input(
            declared_profile(context), alcohol_intake, context.self_reported_routine
        ),
    }

    measured_duration = combine_device_nights(
        sleep_90_nights, pairing_mode=context.device_pairing_mode, window=sleep_90
    )
    measured_sleep = measured_duration.hours
    calibrated_sleep = duration_for_construct(
        measured_sleep, "calibrated_self_report", context.offset_mode
    )
    combined_sleep = duration_for_construct(
        measured_sleep, context.duration_construct, context.offset_mode
    )
    measured_sleep_sd = duration_sd_for_construct(
        measured_sleep, measured_duration.sd_h, "measured", context.offset_mode
    )
    calibrated_sleep_sd = duration_sd_for_construct(
        measured_sleep,
        measured_duration.sd_h,
        "calibrated_self_report",
        context.offset_mode,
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
        recovery_score=sleep_90["whoop_recovery"],
        sleep_quality_score=sleep_90["eight_quality"],
        waso_min=sleep_90["eight_waso"],
        routine_score=sleep_90["eight_routine"],
        social_jetlag_min=sleep_90["eight_social_jetlag"],
        latency_min=sleep_90["eight_latency"],
        spo2=sleep_90["whoop_spo2"],
        snore_pct=sleep_90["eight_snore_pct"],
        airway_response_signal=airway_response_signal,
    )
    wearable_sleep_estimate = estimate_sleep_burden(
        sleep_metrics,
        breathing_mortality_gate_override=context.breathing_mortality_gate_override,
        duration_burden_mode=context.duration_burden_mode,
        duration_threshold_prior=context.duration_threshold_prior,
    )
    sleep_estimate = apply_sleep_study(
        wearable_sleep_estimate,
        context.home_sleep_study,
        breathing_mortality_gate_override=context.breathing_mortality_gate_override,
    )
    measured_duration_burden = duration_burden(
        measured_sleep,
        measured_sleep_sd,
        mode=context.duration_burden_mode,
        threshold_prior=context.duration_threshold_prior,
    )
    calibrated_duration_burden = duration_burden(
        calibrated_sleep,
        calibrated_sleep_sd,
        mode=context.duration_burden_mode,
        threshold_prior=context.duration_threshold_prior,
    )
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
    cardio_need = clamp(
        0.6 * clamp((float(labs.get("LDL", 64.0)) - 50.0) / 70.0, 0.0, 1.0)
        + 0.4
        * clamp((float(labs.get("Triglycerides", 137.0)) - 100.0) / 150.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    high_strain_share = float(training_180["high_strain_share"] or 0.0)
    very_high_strain_share = float(training_180["very_high_strain_share"] or 0.0)
    avg_rhr = float(training_180["avg_rhr"] or 44.0)
    avg_hrv = float(training_180["avg_hrv"] or 110.0)
    structured_intensity_headroom = clamp(
        1.0
        - (
            0.30 * clamp(high_strain_share / 0.35, 0.0, 1.0)
            + 0.70 * clamp(very_high_strain_share / 0.08, 0.0, 1.0)
        ),
        0.2,
        1.0,
    )
    fitness_signal = clamp(
        0.5 * clamp((50.0 - avg_rhr) / 15.0, 0.0, 1.0)
        + 0.5 * clamp((avg_hrv - 80.0) / 60.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    hiit_headroom = clamp(
        structured_intensity_headroom * (1.0 - 0.35 * fitness_signal), 0.15, 1.0
    )
    strength_dose = ex.resolve_strength_dose(
        context.self_reported_routine, exercise_baseline
    )
    interval_dose = ex.resolve_interval_dose(
        context.self_reported_routine, exercise_baseline
    )
    vitamin_d_need = clamp((30.0 - float(labs.get("Vitamin D", 51.5))) / 20.0, 0.0, 1.0)
    kidney_caution = clamp(
        max(
            (80.0 - float(labs.get("eGFR", 76.0))) / 30.0,
            (float(labs.get("Creatinine", 1.24)) - 1.1) / 0.4,
        ),
        0.0,
        1.0,
    )

    return {
        "window_anchor_date": anchor_date,
        "sleep_90d": rounded_window(sleep_90),
        "sleep_30d": rounded_window(sleep_30),
        "training_180d": {
            "days": int(training_180["days"]),
            "avg_strain": None
            if training_180["avg_strain"] is None
            else round(float(training_180["avg_strain"]), 2),
            "avg_recovery": None
            if training_180["avg_recovery"] is None
            else round(float(training_180["avg_recovery"]), 1),
            "avg_hrv": None
            if training_180["avg_hrv"] is None
            else round(float(training_180["avg_hrv"]), 1),
            "avg_rhr": None
            if training_180["avg_rhr"] is None
            else round(float(training_180["avg_rhr"]), 1),
            "avg_sleep_h": None
            if training_180["avg_sleep_h"] is None
            else round(float(training_180["avg_sleep_h"]), 2),
            "avg_sleep_perf": None
            if training_180["avg_sleep_perf"] is None
            else round(float(training_180["avg_sleep_perf"]), 1),
            "high_strain_share": None
            if training_180["high_strain_share"] is None
            else round(high_strain_share, 3),
            "very_high_strain_share": None
            if training_180["very_high_strain_share"] is None
            else round(very_high_strain_share, 3),
        },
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
        "body_comp_latest": (
            None
            if latest_body_comp is None
            else {
                "date": latest_body_comp["date"],
                "weight_kg": latest_body_comp["weight_kg"],
                "body_fat_pct": latest_body_comp["body_fat_pct"],
                "muscle_mass_kg": latest_body_comp["muscle_mass_kg"],
                "source": latest_body_comp["source"],
            }
        ),
        "body_comp_180d": {
            "days": int(body_comp_180["days"]),
            "avg_weight_kg": (
                None
                if body_comp_180["avg_weight_kg"] is None
                else round(float(body_comp_180["avg_weight_kg"]), 1)
            ),
            "avg_body_fat_pct": (
                None
                if body_comp_180["avg_body_fat_pct"] is None
                else round(float(body_comp_180["avg_body_fat_pct"]), 1)
            ),
            "avg_muscle_mass_kg": (
                None
                if body_comp_180["avg_muscle_mass_kg"] is None
                else round(float(body_comp_180["avg_muscle_mass_kg"]), 1)
            ),
        },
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
            "combined_sleep_h_90d": None
            if combined_sleep is None
            else round(combined_sleep, 2),
            "measured_sleep_h_90d": None
            if measured_sleep is None
            else round(measured_sleep, 2),
            "calibrated_self_report_sleep_h_90d": None
            if calibrated_sleep is None
            else round(calibrated_sleep, 2),
            "measured_duration_burden": measured_duration_burden,
            "calibrated_self_report_duration_burden": calibrated_duration_burden,
            "sleep_duration_uncertainty": sleep_duration_uncertainty_payload(
                context,
                measured_duration,
                measured_sd=measured_sleep_sd,
                calibrated_sd=calibrated_sleep_sd,
                combined_sd=combined_sleep_sd,
            ),
            # Unrounded inputs behind the sleep burden, so metric-change items
            # (optiqal/sleep_items.py) can recompute it with a change applied.
            "sleep_metrics_inputs": sleep_metrics_inputs_payload(
                sleep_metrics,
                measured_hours=measured_sleep,
                measured_sd_h=measured_duration.sd_h,
                duration_construct=context.duration_construct,
                offset_mode=context.offset_mode,
                duration_burden_mode=context.duration_burden_mode,
                duration_threshold_prior=context.duration_threshold_prior,
            ),
            "hypnotic_rescue_log": hypnotic_rescue_log,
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
            "cardio_need": round(cardio_need, 3),
            "structured_intensity_headroom": round(structured_intensity_headroom, 3),
            "fitness_signal": round(fitness_signal, 3),
            "hiit_headroom": round(hiit_headroom, 3),
            "exercise_baseline_known": exercise_baseline.known,
            "strength_headroom": round(ex.strength_headroom(strength_dose), 3),
            "zone2_headroom": round(ex.zone2_headroom(exercise_baseline), 3),
            "vitamin_d_need": round(vitamin_d_need, 3),
            "kidney_caution": round(kidney_caution, 3),
        },
    }


BP_STATUS_TEXT = {
    "declared_hypertensive": "declared hypertensive",
    "treated_hypertensive": "hypertensive, on BP medication",
    "measured_hypertensive": "measured hypertensive from health.db readings",
    "measured_normotensive": "measured normotensive from health.db readings",
    "declared_normotensive": "declared not hypertensive",
    "declared_probability": "not known (a declared probability)",
    "unknown": "not known (no diagnosis or readings to go on)",
}


def garlic_personalization(hypertension_status: str) -> str:
    """Garlic's personalization text, from the resolved hypertension status."""
    return (
        "Scaled by your lipid need (LDL/TG) only. Garlic's BP signal is clearest "
        "in hypertensive adults, but BP is not a term in this estimate; your BP "
        f"status: {BP_STATUS_TEXT[hypertension_status]}."
    )


def build_specs(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> dict[str, StackSpec]:
    context = resolve_protocol_context(context)
    sleep_need = baseline["derived"]["sleep_need"]
    cardio_need = baseline["derived"]["cardio_need"]
    vitamin_d_need = baseline["derived"]["vitamin_d_need"]
    kidney_caution = baseline["derived"]["kidney_caution"]

    sleep_multiplier = 0.75 + 0.5 * sleep_need
    cardio_multiplier = 0.20 + 0.80 * cardio_need
    vitamin_d_multiplier = 0.05 + 0.95 * vitamin_d_need
    eye_multiplier = 0.20
    joint_multiplier = 0.30
    fatigue_multiplier = 0.45
    exercise_multiplier = 0.55
    kidney_safe_multiplier = 1.0 - 0.25 * kidney_caution
    age = context.profile.age
    activity_level = context.profile.activity_level

    return _apply_protocol_confounding_priors(
        {
            "tadalafil_2.5mg": StackSpec(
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
                    "Kept meaningful on QOL because current use reveals real private value, but "
                    "the mortality side is heavily shrunk because PDE5 survival data are mostly "
                    "observational in older, higher-risk men."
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
            "finasteride_1.25mg": StackSpec(
                item_id="finasteride_1.25mg",
                observed_hr=1.0,
                log_sd=0.03,
                qol_annual=0.0024,
                qol_years=15,
                general_qol_utility_weight_ids=HAIR_QOL,
                general_qol_lineage_note=(
                    "Hair-preservation utility is mapped from mild alopecia health-state utilities; "
                    "the source is alopecia areata rather than androgenetic alopecia."
                ),
                low_qaly=-0.01,
                high_qaly=0.06,
                personalization=(
                    "Modeled almost entirely as QOL: hair preservation seems clearly valued, but I netted "
                    "that against sexual-side-effect risk rather than assuming pure upside."
                ),
                rationale=(
                    "Hair-loss treatment has meaningful psychosocial value for some men, but very little "
                    "credible mortality effect."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/21806672/",
                    "https://pubmed.ncbi.nlm.nih.gov/37605428/",
                    "https://pubmed.ncbi.nlm.nih.gov/28396101/",
                ),
            ),
            "magnesium_200": StackSpec(
                item_id="magnesium_200",
                observed_hr=math.exp(math.log(0.96) * cardio_multiplier),
                log_sd=0.08,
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
                    f"Your 90-day duration construct is {baseline['derived']['combined_sleep_h_90d']} h/night; "
                    "small BP benefit remains because magnesium RCTs are stronger than most supplements."
                ),
                rationale=(
                    "At your baseline, magnesium looks more like a sleep-support and small BP intervention "
                    "than a major longevity lever."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/33865376/",
                    "https://pubmed.ncbi.nlm.nih.gov/41000008/",
                    "https://pubmed.ncbi.nlm.nih.gov/27402922/",
                ),
            ),
            "trazodone_50mg": StackSpec(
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
                    "Upweighted because sleep is still clearly below target, but netted against hangover / "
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
            "melatonin_300mcg": StackSpec(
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
                    "Upweighted because short sleep is a live issue, but kept modest because human meta-analytic effects "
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
            "nasacort_nightly": StackSpec(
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
            "nasal_strips_nightly": StackSpec(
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
            "humidifier_nightly": StackSpec(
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
                    "Kept small because your current evidence points more to upper-airway obstruction and nasal inflammation "
                    f"than to dry-air irritation alone; nasal-inflammation probability is {baseline['derived']['sleep_airway']['nasal_inflammation_probability']}."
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
            "mouth_tape_nightly": StackSpec(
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
                    "You have confirmed mild OSA, with no dated airway-response evidence; "
                    "but kept below strips and head elevation because mouth tape only really makes sense if mouth breathing "
                    f"is part of the phenotype and your data still point heavily to nasal and upper-airway contributors; upper-airway probability is {baseline['derived']['sleep_airway']['upper_airway_probability']}."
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
            "head_elevation_nightly": StackSpec(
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
                    "Confirmed mild OSA supports an airway contributor, but no dated trial isolates head elevation from other airway changes."
                ),
                rationale=(
                    "Head elevation is a low-risk positional airway aid with the best case in upper-airway-predominant sleep-disordered breathing."
                ),
                sources=("https://pubmed.ncbi.nlm.nih.gov/39347559/",),
            ),
            "cocoa_flavanols_500": StackSpec(
                item_id="cocoa_flavanols_500",
                observed_hr=math.exp(math.log(0.95) * cardio_multiplier),
                log_sd=0.09,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=(
                    "Downweighted because LDL and glycemia are already good and COSMOS enrolled much older adults."
                ),
                rationale=(
                    "Some plausible cardiometabolic value, but your current risk profile leaves less headroom."
                ),
                sources=("https://pubmed.ncbi.nlm.nih.gov/35294962/",),
            ),
            "creatine_5g": StackSpec(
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
                    "Kept positive for muscle/performance resilience, but trimmed because you are 39 rather than sarcopenic "
                    "and because creatinine/eGFR make me avoid giving it a free pass."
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
            "omega3_clo": StackSpec(
                item_id="omega3_clo",
                observed_hr=math.exp(math.log(0.97) * cardio_multiplier),
                log_sd=0.08,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.015,
                personalization=(
                    "Strongly downweighted because this is a low dose and your LDL/HbA1c are already favorable."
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
            "garlic_1200": StackSpec(
                item_id="garlic_1200",
                observed_hr=math.exp(math.log(0.95) * cardio_multiplier),
                log_sd=0.08,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=0.0,
                high_qaly=0.03,
                personalization=garlic_personalization(
                    hypertension_input_for(baseline, context)["status"]
                ),
                rationale=(
                    "Garlic is a plausible small cardiometabolic adjunct, not a major longevity mover for you."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/40735665/",
                    "https://pubmed.ncbi.nlm.nih.gov/26764326/",
                ),
            ),
            "prebiotics": StackSpec(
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
            "vitamin_d_2000": StackSpec(
                item_id="vitamin_d_2000",
                observed_hr=math.exp(math.log(0.94) * vitamin_d_multiplier),
                log_sd=0.08,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=-0.02,
                high_qaly=0.005,
                personalization=(
                    f"Almost fully downweighted because your latest 25(OH)D is {baseline['labs']['Vitamin D']} ng/mL, already in a replete range."
                ),
                rationale=(
                    "Vitamin D looks more like a deficiency correction tool than an additional-optimization tool at your current level."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/37004841/",
                    "https://pubmed.ncbi.nlm.nih.gov/28096125/",
                ),
            ),
            "astaxanthin_12": StackSpec(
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
                    "Interesting antioxidant biomarker story, but weak evidence for durable clinical payoff in someone like you."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/41596351/",
                    "https://pubmed.ncbi.nlm.nih.gov/41710469/",
                ),
            ),
            "nac_1200": StackSpec(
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
                    "Trimmed because your sleep pattern and recent response point more to an upper-airway/nasal issue than a mucus-heavy phenotype. "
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
            "curcumin_250": StackSpec(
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
                StackSpec(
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
                        "Collagen may help joint or skin outcomes in the right phenotype, but your baseline does not scream high-yield collagen responder."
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
            "lutein_zeaxanthin": StackSpec(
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
                    "Downweighted because AREDS2 is secondary prevention in older adults with existing AMD risk, not primary prevention for a 39-year-old."
                ),
                rationale=(
                    "Reasonable eye-health hedge, but the extrapolation to you is thin."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/39025435/",
                    "https://pubmed.ncbi.nlm.nih.gov/24638908/",
                ),
            ),
            "vitamin_k2": StackSpec(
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
                    "Vitamin K2 is a weak preventive bet at your age unless there is a clearer bone-risk story."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/35625785/",
                    "https://pubmed.ncbi.nlm.nih.gov/36033779/",
                ),
            ),
            "ubiquinol_50": StackSpec(
                item_id="ubiquinol_50",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.01,
                personalization=(
                    "Near zero because the strongest CoQ10 evidence is in heart failure, which is not your phenotype."
                ),
                rationale=(
                    "CoQ10 can be useful in cardiac disease or statin myalgia, but that is not the main story here."
                ),
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/39462324/",
                    "https://pubmed.ncbi.nlm.nih.gov/35608922/",
                ),
            ),
            "ubiquinol_50_unbundled": StackSpec(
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
            "nr_300": StackSpec(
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
            "nr_300_unbundled": StackSpec(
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
            "luteolin_100": StackSpec(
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
            "luteolin_100_unbundled": StackSpec(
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
            "lithium_1mg_orotate": StackSpec(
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
                StackSpec(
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
            "broccoli_seed_200": StackSpec(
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
            "spermidine_10": StackSpec(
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
            "fisetin_100_unbundled": StackSpec(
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
            "lycopene_15": StackSpec(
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
                StackSpec(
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
                        "Small positive only because human data support biomarker improvements and some joint-pain benefit, but your baseline does not show an obvious inflammatory pain phenotype."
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
            "boron_3": StackSpec(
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
            "fisetin_100": StackSpec(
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
        }
    )


EXERCISE_ITEM_IDS = (
    "hiit_1x_week",
    "hiit_2x_week",
    "hiit_3x_week",
    "zone2_cardio_2x_week",
    "tempo_run_1x_week",
    "strength_maintenance",
)
# The measured model shrinks every exercise mortality leg with the calibrated
# exercise category prior (Ballin 2021 RCT review, Finnish Twin Cohort,
# Mendelian randomization). The legacy model keeps the item-level rows in
# priors.yaml, which were inert while every observed HR was 1.0.
EXERCISE_CONFOUNDING_PRIOR = CATEGORY_PRIORS["exercise"]
# Authored QoL coefficients per unit of headroom (unchanged by this model).
HIIT_QOL_PER_HEADROOM = {
    "hiit_1x_week": 0.0028,
    "hiit_2x_week": 0.0045,
    "hiit_3x_week": 0.0038,
    "tempo_run_1x_week": 0.0034,
}
ZONE2_QOL_PER_HEADROOM = 0.0018
# Recovery cost of a third weekly interval session. It grows with sleep need
# (a burden: higher means worse sleep).
# Judgment: the authored 0.0008/yr is kept as the cost at the worst sleep
# (sleep_need = 1). The old code multiplied it by (1 - sleep_need), which
# charged good sleepers almost the full cost and poor sleepers none; after the
# sign fix a good sleeper (sleep_need near 0.05) pays about 1/20 of it. The
# size of the cost is unsourced and needs a ruling.
HIIT_3X_RECOVERY_PENALTY_PER_SLEEP_NEED = 0.0008


def hiit_3x_recovery_penalty(sleep_need: float, unmet_share: float = 1.0) -> float:
    """Yearly recovery loss of the sessions the item adds.

    Someone already doing three sessions a week changes nothing, so they lose
    nothing.
    """
    return HIIT_3X_RECOVERY_PENALTY_PER_SLEEP_NEED * sleep_need * unmet_share


# The exercise items' rationale and citations before they carried mortality
# legs, restored under exercise_model="legacy".
LEGACY_EXERCISE_TEXT: dict[str, tuple[str, tuple[str, ...]]] = {
    "hiit_1x_week": (
        "One weekly HIIT session looks like a plausible way to improve VO2max/cardiorespiratory fitness a bit without assuming sedentary-person returns.",
        (
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        ),
    ),
    "hiit_2x_week": (
        "Two HIIT sessions per week is still plausible as a small positive, but only if it replaces easier cardio rather than stacking on top of everything.",
        (
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
            "https://pubmed.ncbi.nlm.nih.gov/40976973/",
        ),
    ),
    "hiit_3x_week": (
        "Three HIIT sessions per week could be fine for some people, but for you I model it as roughly flat to slightly worse than 2x/week unless the extra stimulus clearly outperforms the recovery cost.",
        (
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
            "https://pubmed.ncbi.nlm.nih.gov/40976973/",
        ),
    ),
    "zone2_cardio_2x_week": (
        "Structured zone-2 work is still plausible as a small positive, but less likely than HIIT to create a meaningful new stimulus in your current routine.",
        ("https://pubmed.ncbi.nlm.nih.gov/38599681/",),
    ),
    "tempo_run_1x_week": (
        "A weekly tempo run is a credible middle-ground training intervention with modest expected upside.",
        (
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        ),
    ),
    "strength_maintenance": (
        "Strength is important in general, but your marginal gain from formalizing it further appears small.",
        ("https://pubmed.ncbi.nlm.nih.gov/38599681/",),
    ),
}


def exercise_inputs_from_baseline(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> tuple[ex.ExerciseBaseline, ex.ResolvedDose, ex.ResolvedDose]:
    """The workout log and the declared strength and interval doses.

    A routine the context declares wins over the one the baseline recorded.
    """
    log = ex.exercise_baseline_from_payload(baseline.get("exercise_90d"))
    routine = self_report_for(baseline, context)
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

    ``exercise_model="measured"`` (default) gives strength a
    muscle-strengthening dose-response leg and interval and tempo work a
    cardiorespiratory-fitness leg, both from the declared routine only (the
    workout labels cannot show either), and zone 2 an aerobic-volume leg from
    the log. Strength and interval QoL headroom come from the declared doses,
    zone-2 headroom from logged easy minutes. ``"legacy"`` reproduces the
    earlier strain-only, QoL-only numbers, text and citations: observed HR
    1.0, a constant strength claim and zone-2 headroom from the strain proxy.
    The HIIT 3x recovery-penalty sign fix applies to both.
    """
    context = resolve_protocol_context(context)
    derived = baseline["derived"]
    sleep_need = float(derived["sleep_need"])
    hiit_headroom = float(derived["hiit_headroom"])
    training_180 = baseline.get("training_180d", {})
    log, strength_dose, interval_dose = exercise_inputs_from_baseline(baseline, context)
    legacy = context.exercise_model == "legacy"
    current_intervals = ex.interval_current_sessions(interval_dose)
    strain_sentence = (
        f"Your 180-day Whoop pattern shows avg strain {training_180.get('avg_strain', 0)} with "
        f"{round(100 * float(training_180.get('high_strain_share') or 0.0), 1)}% of days at >=14 strain, "
        "which scales the interval-work QoL headroom."
    )

    def leg(
        item_id: str, observed_hr: float, base_log_sd: float, extra_sd: float = 0.0
    ) -> dict[str, Any]:
        if legacy:
            return {"observed_hr": 1.0, "log_sd": base_log_sd}
        return {
            "observed_hr": observed_hr,
            "log_sd": ex.combine_log_sd(base_log_sd, extra_sd),
            "conf_alpha": EXERCISE_CONFOUNDING_PRIOR.alpha,
            "conf_beta": EXERCISE_CONFOUNDING_PRIOR.beta,
            "has_direct_mortality_effect": True,
        }

    def words(item_id: str, measured: str, rationale: str, sources: tuple[str, ...]):
        if legacy:
            old_rationale, old_sources = LEGACY_EXERCISE_TEXT[item_id]
            return {
                "personalization": (
                    "Legacy exercise model (no mortality leg, constant strength "
                    "claim, strain-based zone-2 headroom). "
                    + ex.exercise_routine_summary(log, strength_dose, interval_dose)
                ),
                "rationale": old_rationale,
                "sources": old_sources,
            }
        return {"personalization": measured, "rationale": rationale, "sources": sources}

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
        gain = ex.interval_item_vo2_gain(item_id, current_intervals)
        observed_hr = ex.crf_observed_hr(gain)
        # The strain proxy still scales the QoL claim (high training load
        # leaves less fitness-function upside); the declared dose sets how
        # much of the item the person already does.
        unmet = (
            1.0 if legacy else ex.interval_item_unmet_share(item_id, current_intervals)
        )
        specs[item_id] = make_spec(
            item_id,
            **leg(item_id, observed_hr, base_log_sd, ex.crf_log_sd_extra(gain)),
            qol_annual=HIIT_QOL_PER_HEADROOM[item_id] * hiit_headroom * unmet,
            qol_penalty_annual=(
                hiit_3x_recovery_penalty(sleep_need, unmet)
                if item_id == "hiit_3x_week"
                else 0.0
            ),
            qol_years=12,
            general_qol_utility_weight_ids=FUNCTION_QOL,
            general_qol_lineage_note=function_lineage,
            low_qaly=low_qaly,
            high_qaly=high_qaly,
            **words(
                item_id,
                strain_sentence
                + " "
                + ex.cardio_personalization(
                    item_id, log, interval_dose, gain, observed_hr
                ),
                rationale,
                cardio_sources
                if item_id != "tempo_run_1x_week"
                else tuple(s for s in cardio_sources if "40976973" not in s),
            ),
        )

    zone2_headroom = hiit_headroom if legacy else ex.zone2_headroom(log)
    zone2_hr, zone2_sd = ex.zone2_observed_hr(log)
    specs["zone2_cardio_2x_week"] = make_spec(
        "zone2_cardio_2x_week",
        **leg("zone2_cardio_2x_week", zone2_hr, 0.05, zone2_sd),
        qol_annual=ZONE2_QOL_PER_HEADROOM * zone2_headroom,
        qol_years=12,
        general_qol_utility_weight_ids=FUNCTION_QOL,
        general_qol_lineage_note=function_lineage,
        low_qaly=0.0,
        high_qaly=0.025,
        **words(
            "zone2_cardio_2x_week",
            ex.zone2_personalization(log, zone2_headroom, zone2_hr),
            "Structured zone-2 work helps most below the aerobic guideline; at or above it the volume sits on the flat part of the dose-response curve.",
            (
                "https://pubmed.ncbi.nlm.nih.gov/25844730/",
                "https://pubmed.ncbi.nlm.nih.gov/35876019/",
                "https://www.cdc.gov/nchs/products/databriefs/db443.htm",
            ),
        ),
    )

    strength_hr, strength_sd = ex.strength_observed_hr(strength_dose)
    strength_headroom = ex.strength_headroom(strength_dose)
    specs["strength_maintenance"] = make_spec(
        "strength_maintenance",
        **leg("strength_maintenance", strength_hr, 0.04, strength_sd),
        qol_annual=(
            ex.LEGACY_STRENGTH_QOL_ANNUAL
            if legacy
            else ex.STRENGTH_QOL_FULL_HEADROOM * strength_headroom
        ),
        qol_years=12,
        general_qol_utility_weight_ids=FUNCTION_QOL,
        general_qol_lineage_note=(
            "Strength/function utility is anchored to a mild motor-impairment fallback weight."
        ),
        # The sanity range stays the frozen precommitment (predeclared ranges
        # v1); a measured estimate above it is reported, not hidden.
        low_qaly=0.0,
        high_qaly=0.01,
        **words(
            "strength_maintenance",
            ex.strength_personalization(log, strength_dose, strength_hr),
            "Two weekly strength sessions are worth most to someone who does little muscle-strengthening work now; past ~40 min/week the cohort dose-response gives no further mortality gain.",
            (
                "https://pubmed.ncbi.nlm.nih.gov/35228201/",
                "https://pubmed.ncbi.nlm.nih.gov/35599175/",
                "https://odphp.health.gov/sites/default/files/2019-10/PAG_ExecutiveSummary.pdf",
                "https://www.cdc.gov/nchs/products/databriefs/db443.htm",
            ),
        ),
    )
    return specs


# Judgment: the preventive items' mortality legs rest on RCT evidence (or a
# cohort meta-analysis for alcohol), so their confounding prior is the
# calibrated category prior adjusted for that evidence type
# (confounding.get_confounding_prior), not an item-level number.
PREVENTIVE_RCT_CONFOUNDING_PRIOR = get_confounding_prior("medical", "rct")


def build_flu_vaccine_spec(
    baseline: dict[str, Any],
    context: ProtocolContext,
    *,
    burden_multiplier: float = 1.0,
    vaccine_rr: float | None = None,
    attack_rate: str | None = None,
) -> StackSpec:
    """Annual influenza vaccine, valued if not already vaccinated yearly.

    Age-banded CDC 2023-24 illness and death rates, the age band's Cochrane
    RR on lab-confirmed influenza (healthy adults below 65, the elderly review
    from 65) and the Flu Watch QALD per case give a yearly QoL gain and hazard
    ratio at the person's age in each season of the horizon
    (``preventive_items.flu_vaccine_parameters``). The derived HR takes the
    mortality study-quality shrinkage of its tier; the QoL claim takes the QoL
    evidence guard in ``estimate_item``; the confounding prior acts in the
    simulator. ``burden_multiplier`` (a heavier or milder season) and
    ``vaccine_rr`` (one RR at every age) are sensitivity inputs; the defaults
    are the sourced values. ``attack_rate`` overrides
    ``context.flu_attack_rate`` (``preventive_items.FLU_ATTACK_RATES``).
    """
    profile = context.profile
    attack_rate = context.flu_attack_rate if attack_rate is None else attack_rate
    sleep_estimate = protocol_sleep_estimate_from_baseline_dict(baseline)
    params = flu_vaccine_parameters(
        profile,
        horizon_years=FLU_VACCINE_HORIZON_YEARS,
        discount_rate=QALY_DISCOUNT_RATE,
        baseline_hazard_multiplier=sleep_baseline_mortality_multiplier(sleep_estimate),
        burden_multiplier=burden_multiplier,
        vaccine_rr=vaccine_rr,
        attack_rate=attack_rate,
    )
    observed_hr = publication_bias_correct(
        params.observed_hr, study_quality=FLU_VACCINE_MORTALITY_STUDY_QUALITY
    )
    if not params.years:
        return make_spec(
            FLU_VACCINE_ID,
            observed_hr=1.0,
            log_sd=0.0,
            qol_annual=0.0,
            qol_years=0.0,
            low_qaly=FLU_VACCINE_SANITY_RANGE[0],
            high_qaly=FLU_VACCINE_SANITY_RANGE[1],
            personalization=(
                f"Not valued: at age {profile.age} the model has no years left to "
                "count. This says nothing about whether to get the vaccine."
            ),
            input_status="not_applicable",
        )
    first = params.years[0]
    averted_cases = first.illness_per_100k / 1e5 * (1.0 - first.vaccine_rr) * 100.0
    averted_deaths = first.deaths_per_100k * (1.0 - first.vaccine_rr)
    illness_text = (
        "CDC 2023-24 rates for your age band give"
        if attack_rate == "cdc"
        else "the trials' control-arm influenza risk for your age and CDC 2023-24 "
        "death rates give"
    )
    ages_65 = [row.age for row in params.years if row.age >= 65]
    rr_text = (
        f" From age {ages_65[0]:g} the elderly-trial RR ({FLU_VACCINE_RR_65_PLUS}, "
        "low certainty) applies."
        if ages_65 and params.vaccine_rr_override is None and profile.age < 65
        else ""
    )
    personalization = (
        f"Valued as if you are not already vaccinated every season (health.db has no "
        f"vaccination record). At age {profile.age}, {illness_text} about "
        f"{averted_cases:.1f} averted influenza illnesses per 100 "
        f"vaccinated adults a season and {averted_deaths:.1f} averted deaths per "
        f"100,000 at the average death risk for your age and sex, scaled by how "
        f"yours compares; the {params.horizon_years}-season horizon follows your age "
        f"bands.{rr_text}"
    )
    return make_spec(
        FLU_VACCINE_ID,
        observed_hr=observed_hr,
        log_sd=params.log_sd,
        conf_alpha=PREVENTIVE_RCT_CONFOUNDING_PRIOR.alpha,
        conf_beta=PREVENTIVE_RCT_CONFOUNDING_PRIOR.beta,
        qol_annual=params.qol_annual,
        qol_years=float(params.horizon_years),
        low_qaly=FLU_VACCINE_SANITY_RANGE[0],
        high_qaly=FLU_VACCINE_SANITY_RANGE[1],
        personalization=personalization,
        rationale=(
            "ACIP recommends one dose every season for adults 19 and up. In "
            f"placebo-controlled trials of healthy adults the vaccine cut "
            f"lab-confirmed influenza by {1.0 - FLU_VACCINE_RR:.0%} (RR "
            f"{FLU_VACCINE_RR}), and in adults 65 and older by "
            f"{1.0 - FLU_VACCINE_RR_65_PLUS:.0%} (RR {FLU_VACCINE_RR_65_PLUS}, low "
            "certainty); deaths are assumed to fall by the same share. "
            f"Fever after vaccination rises from {FLU_VACCINE_FEVER_CONTROL:.1%} to "
            f"{FLU_VACCINE_FEVER_VACCINATED:.1%} and is charged as a sourced harm."
        ),
        sources=(
            FLU_VACCINE_REVIEW_URL,
            FLU_VACCINE_ELDERLY_REVIEW_URL,
            CDC_FLU_BURDEN_URL,
            FLU_QALD_URL,
            CDC_ADULT_SCHEDULE_URL,
            CDC_FLU_PRICE_LIST_URL,
            CMS_PFS_URL,
        ),
        has_direct_mortality_effect=True,
        model_details={
            "flu_vaccine": params.payload(),
            "mortality_study_quality": FLU_VACCINE_MORTALITY_STUDY_QUALITY,
            "confounding_prior": "medical category prior adjusted for RCT evidence",
        },
    )


def hypertension_dependent_item_ids() -> list[str]:
    """Catalog items whose effect depends on the hypertension status."""
    return sorted(
        item_id
        for item_id, entry in CATALOG.items()
        if any(rule.has_hypertension is not None for rule in entry.profile_effect_rules)
    )


def build_bp_cuff_spec(baseline: dict[str, Any], context: ProtocolContext) -> StackSpec:
    """Home BP cuff with a yearly check, from the resolved hypertension input.

    The cuff is valued by the treatment that follows detecting hypertension
    that would otherwise go undetected within the lead time
    (``preventive_items.bp_cuff_parameters``). A known status (declared,
    treated, or classified from health.db readings) leaves nothing to detect:
    the item does not apply. An unknown status without a prior
    (``unknown_hypertension="assume_false"``) needs the BP input.
    """
    profile = context.profile
    hypertension = hypertension_input_for(baseline, context)
    treated_share = _age_band(
        NCHS_DB511_HYPERTENSION_TREATMENT[profile.sex], profile.age
    )[2]
    params = bp_cuff_parameters(hypertension, profile.age, profile.sex, treated_share)
    dependents = hypertension_dependent_item_ids()
    resolves = (
        "A reading also settles the hypertension status that "
        + (", ".join(dependents) if dependents else "no other item")
        + " use."
    )
    sources = (
        USPSTF_HYPERTENSION_URL,
        NCHS_DB511_URL,
        "https://pubmed.ncbi.nlm.nih.gov/33933205/",
        "https://pubmed.ncbi.nlm.nih.gov/26724178/",
    )
    rationale = (
        "USPSTF (grade A) recommends yearly screening at 40 and up, confirmed with "
        "out-of-office readings. Treatment lowers systolic BP by "
        f"{BP_TREATMENT_SBP_REDUCTION_MMHG} mm Hg on average in trials (BPLTTC 2021), "
        f"worth an all-cause HR of {params.treatment_hr:.3f} (Ettehad 2016, RR 0.87 "
        f"per 10 mm Hg). The cuff (about ${BP_CUFF_PRICE_USD:.0f}) brings detection "
        f"forward by {BP_CUFF_LEAD_TIME_YEARS:g} years."
    )
    status = str(hypertension.get("status"))
    model_details = {
        "bp_cuff": params.payload(),
        "hypertension_status": status,
        "hypertension_dependent_items": dependents,
        "mortality_study_quality": BP_CUFF_MORTALITY_STUDY_QUALITY,
    }
    if not params.applies:
        known = status in BP_STATUSES_KNOWN
        personalization = (
            f"Does not apply now: your hypertension status is already known "
            f"({BP_STATUS_TEXT[status]}), so a cuff detects nothing "
            "new (value 0). Re-checking yearly for new hypertension is not modeled."
            if known
            else "Needs your blood pressure: there is no diagnosis or reading to go on, "
            "and the model is set not to use a prevalence prior "
            "(unknown_hypertension='assume_false')."
        )
        return make_spec(
            BP_CUFF_ID,
            observed_hr=1.0,
            log_sd=0.0,
            qol_annual=0.0,
            qol_years=BP_CUFF_LEAD_TIME_YEARS,
            low_qaly=BP_CUFF_SANITY_RANGE[0],
            high_qaly=BP_CUFF_SANITY_RANGE[1],
            personalization=personalization + " " + resolves,
            rationale=rationale,
            sources=sources,
            model_details=model_details,
            input_status="not_applicable" if known else "needs_input",
            missing_inputs=() if known else ("blood_pressure",),
        )
    prior = hypertension.get("prior") or {}
    personalization = (
        f"Your hypertension status is {BP_STATUS_TEXT[status]}. "
        f"For {profile.sex} {prior.get('age_band', profile.age)} (NCHS Data Brief 511) "
        f"the chance of hypertension you are unaware of is "
        f"{params.p_undetected_hypertension:.1%}, and "
        f"{params.treatment_uptake:.0%} of aware adults like you are treated, so the "
        f"check leads to new treatment with probability {params.effective_exponent:.1%}. "
        + resolves
    )
    return make_spec(
        BP_CUFF_ID,
        observed_hr=publication_bias_correct(
            params.observed_hr, study_quality=BP_CUFF_MORTALITY_STUDY_QUALITY
        ),
        log_sd=params.log_sd,
        conf_alpha=PREVENTIVE_RCT_CONFOUNDING_PRIOR.alpha,
        conf_beta=PREVENTIVE_RCT_CONFOUNDING_PRIOR.beta,
        qol_annual=0.0,
        qol_years=BP_CUFF_LEAD_TIME_YEARS,
        low_qaly=BP_CUFF_SANITY_RANGE[0],
        high_qaly=BP_CUFF_SANITY_RANGE[1],
        personalization=personalization,
        rationale=rationale,
        sources=sources,
        has_direct_mortality_effect=True,
        model_details=model_details,
    )


# Judgment: the alcohol mortality leg rests on a meta-analysis of cohorts, so
# its confounding prior is the calibrated substance prior adjusted for cohort
# evidence (confounding.get_confounding_prior), not an item-level number.
ALCOHOL_COHORT_CONFOUNDING_PRIOR = get_confounding_prior("substance", "cohort")


def build_alcohol_stop_spec(
    baseline: dict[str, Any], context: ProtocolContext
) -> StackSpec:
    """Stop drinking alcohol, from the resolved alcohol-intake input.

    Unknown intake needs input; a known intake of 0 has nothing to stop (the
    item does not apply). A positive intake gives the all-cause HR of moving
    to the lifetime-nondrinker level (Zhao 2023 bands, floored at RR 1) and,
    when a home sleep study is on file, the breathing relief of removing the
    Kolla 2018 alcohol effect, computed as ``context.alcohol_breathing`` says
    (``preventive_items.ALCOHOL_BREATHING_MODES``).
    """
    if context.alcohol_breathing not in ALCOHOL_BREATHING_MODES:
        raise ValueError(
            f"alcohol_breathing must be one of {ALCOHOL_BREATHING_MODES}, "
            f"got {context.alcohol_breathing!r}"
        )
    alcohol = alcohol_input_for(baseline, context)
    drinks = alcohol.get("drinks_per_week")
    source = str(alcohol.get("source") or alcohol.get("status") or "unknown")
    sources = (
        ALCOHOL_MORTALITY_URL,
        ALCOHOL_SLEEP_APNEA_URL,
        ALCOHOL_SLEEP_APNEA_FULL_TEXT_URL,
    )
    rationale = (
        "All-cause mortality by mean daily intake vs lifetime nondrinkers comes "
        "from a meta-analysis of 107 cohorts adjusted for former-drinker bias "
        "(Zhao 2023); bands with RR below 1 count as no excess. Alcohol before "
        "sleep raised AHI by 2.33/h overall and 7.10/h in OSA in a meta-analysis "
        "of 14 RCTs (Kolla 2018)."
    )
    null_kwargs = dict(
        observed_hr=1.0,
        log_sd=0.0,
        qol_annual=0.0,
        qol_years=ALCOHOL_STOP_YEARS,
        low_qaly=ALCOHOL_STOP_SANITY_RANGE[0],
        high_qaly=ALCOHOL_STOP_SANITY_RANGE[1],
        rationale=rationale,
        sources=sources,
    )
    if drinks is None:
        return make_spec(
            ALCOHOL_STOP_ID,
            personalization=(
                "Needs your alcohol intake: none declared (alcohol_drinks_per_week "
                f"in {alcohol.get('declared_input_env') or SELF_REPORT_ENV}) and none "
                f"logged ({alcohol.get('logged_n_days') or 0} days; "
                f"{alcohol.get('logged_source') or 'nutrition.alcohol_drinks'}), so "
                "the item is not valued."
            ),
            model_details={"alcohol_input": dict(alcohol)},
            input_status="needs_input",
            missing_inputs=("alcohol_drinks_per_week",),
            **null_kwargs,
        )
    drinks = float(drinks)
    if drinks <= 0:
        return make_spec(
            ALCOHOL_STOP_ID,
            personalization=(
                f"Does not apply: your alcohol intake is 0 drinks/week ({source}), "
                "so there is nothing to stop (value 0)."
            ),
            model_details={"alcohol_input": dict(alcohol)},
            input_status="not_applicable",
            **null_kwargs,
        )
    hr = alcohol_change_hazard_ratio(drinks)
    sleep_estimate = protocol_sleep_estimate_from_baseline_dict(baseline)
    breathing = (
        float(sleep_estimate.component_burdens.get("breathing", 0.0))
        if sleep_estimate is not None
        else 0.0
    )
    relief = alcohol_breathing_relief(
        context.home_sleep_study,
        breathing,
        drinks,
        mode=context.alcohol_breathing,
    )
    rr = alcohol_excess_rr(drinks)
    mortality_text = (
        f"stopping moves you to the lifetime-nondrinker level (HR {hr:.3f} before "
        "the engine's evidence adjustments)"
        if hr < 1.0
        else "that band carries no excess all-cause risk, so stopping has no "
        "mortality effect here"
    )
    if relief > 0 and context.alcohol_breathing == "dose_scaled":
        sleep_text = (
            f" On your home sleep study, the trial effect on breathing (AHI "
            f"+{ALCOHOL_AHI_INCREASE}/h per {ALCOHOL_TRIAL_DRINKS_PER_NIGHT:g}-drink "
            f"night), scaled to {drinks:.1f} drinks/week, is {relief:.1%} of your "
            "modeled breathing burden."
        )
    elif relief > 0:
        sleep_text = (
            f" Removing alcohol from drinking nights lowers your modeled breathing "
            f"burden by {relief:.1%}."
        )
    else:
        sleep_text = ""
    personalization = (
        f"You drink about {drinks:.1f} drinks/week ({source}), "
        f"{alcohol_band_label(drinks)} (RR {rr:.2f} vs lifetime nondrinkers): "
        f"{mortality_text}.{sleep_text}"
    )
    return make_spec(
        ALCOHOL_STOP_ID,
        observed_hr=publication_bias_correct(
            hr, study_quality=ALCOHOL_MORTALITY_STUDY_QUALITY
        ),
        log_sd=alcohol_change_log_sd(drinks),
        conf_alpha=ALCOHOL_COHORT_CONFOUNDING_PRIOR.alpha,
        conf_beta=ALCOHOL_COHORT_CONFOUNDING_PRIOR.beta,
        qol_annual=0.0,
        qol_years=ALCOHOL_STOP_YEARS,
        low_qaly=ALCOHOL_STOP_SANITY_RANGE[0],
        high_qaly=ALCOHOL_STOP_SANITY_RANGE[1],
        personalization=personalization,
        rationale=rationale,
        sources=sources,
        sleep_component_relief={"breathing": relief} if relief > 0 else {},
        # Zhao's RR is for death from any cause, breathing included.
        sleep_relief_adds_mortality=False,
        has_direct_mortality_effect=hr < 1.0,
        model_details={
            "alcohol_input": dict(alcohol),
            "drinks_per_week": drinks,
            "band": alcohol_band_label(drinks),
            "band_rr": rr,
            "hazard_ratio_before_shrinkage": hr,
            "mortality_study_quality": ALCOHOL_MORTALITY_STUDY_QUALITY,
            "breathing_burden": breathing,
            "breathing_relief": relief,
            "breathing_mode": context.alcohol_breathing,
        },
    )


def build_preventive_specs(
    baseline: dict[str, Any], context: ProtocolContext
) -> dict[str, StackSpec]:
    """Ground-up specs for the preventive items (preventive_items.py)."""
    return {
        FLU_VACCINE_ID: build_flu_vaccine_spec(baseline, context),
        BP_CUFF_ID: build_bp_cuff_spec(baseline, context),
        ALCOHOL_STOP_ID: build_alcohol_stop_spec(baseline, context),
    }


def build_additional_specs(
    baseline: dict[str, Any],
    context: ProtocolContext | None = None,
) -> dict[str, StackSpec]:
    context = resolve_protocol_context(context)
    sleep_need = baseline["derived"]["sleep_need"]
    cardio_need = baseline["derived"]["cardio_need"]
    sleep_airway = baseline["derived"]["sleep_airway"]
    sleep_study = baseline["derived"].get("sleep_study") or {}
    stress_multiplier = 0.45 + 0.55 * sleep_need
    metabolic_multiplier = 0.10 + 0.35 * cardio_need
    semaglutide_spec = build_semaglutide_spec(baseline, context.profile)
    return _apply_protocol_confounding_priors(
        {
            "statin_5mg": make_spec(
                "statin_5mg",
                observed_hr=math.exp(math.log(0.95) * (0.15 + 0.55 * cardio_need)),
                log_sd=0.08,
                qol_annual=0.0,
                qol_years=20,
                low_qaly=-0.01,
                high_qaly=0.05,
                personalization="Strong causal class, but you already have LDL 64 and no documented ASCVD, so most trial effects shrink hard on transport.",
                rationale="Statins are one of the more credible preventive drug classes, but the marginal benefit for a lean 39-year-old with already-good lipids is much smaller than headline meta-analytic averages.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/22607822/",),
            ),
            "metformin_500mg": make_spec(
                "metformin_500mg",
                observed_hr=math.exp(math.log(0.97) * metabolic_multiplier),
                log_sd=0.10,
                qol_annual=0.0,
                qol_years=12,
                low_qaly=-0.01,
                high_qaly=0.02,
                personalization="Downweighted heavily because your glycemia is already good and most compelling outcome data are in diabetic or prediabetic populations.",
                rationale="Metformin is plausible as a modest metabolic-risk intervention, but not a big generic longevity lever for your phenotype.",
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
                personalization="Transport is extremely weak here because the flagship benefits are in diabetes, heart failure, and CKD populations rather than a healthy lean 39-year-old.",
                rationale="SGLT2 inhibitors are clinically important in the right phenotype, but they should not look like a major longevity drug for you.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/26378978/",),
            ),
            "aspirin_81mg": make_spec(
                "aspirin_81mg",
                observed_hr=math.exp(math.log(0.985) * (0.20 + 0.40 * cardio_need)),
                log_sd=0.08,
                qol_annual=0.0,
                qol_years=12,
                low_qaly=-0.03,
                high_qaly=0.01,
                personalization="The bleeding downside transports better to you than the net-prevention upside, because you are young and low-risk rather than high-ASCVD.",
                rationale="Low-dose aspirin is now mostly a narrow-risk tool, not a generic prevention default.",
                sources=("https://pubmed.ncbi.nlm.nih.gov/30221597/",),
            ),
            "semaglutide": semaglutide_spec,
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
                rationale="Acarbose is more likely to create hassle than durable value for your current phenotype.",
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
                personalization="Upweighted because sleep remains an active problem, but the evidence is still mainly symptom-level and measured in modest changes.",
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
                observed_hr=math.exp(math.log(0.97) * (0.25 + 0.60 * cardio_need)),
                log_sd=0.09,
                qol_annual=0.0,
                qol_years=15,
                low_qaly=-0.002,
                high_qaly=0.02,
                personalization="Marginally more plausible than low-dose omega-3 because triglycerides are not perfect, but still sharply trimmed at your baseline risk.",
                rationale="Some cardiometabolic plausibility remains, but the incremental value over your existing health profile is modest.",
                # Trials behind the claim: REDUCE-IT (4 g pure EPA vs mineral
                # oil, HR 0.75), STRENGTH (4 g EPA+DHA vs corn oil, HR 0.99),
                # VITAL (1 g, HR 0.92), Cochrane 2020 (all-cause RR 0.97), and
                # Gencer 2021 (AF HR 1.49 above 1 g/d).
                sources=(
                    "https://pubmed.ncbi.nlm.nih.gov/30415628/",
                    "https://pubmed.ncbi.nlm.nih.gov/33190147/",
                    "https://pubmed.ncbi.nlm.nih.gov/30415637/",
                    "https://pubmed.ncbi.nlm.nih.gov/32114706/",
                    "https://pubmed.ncbi.nlm.nih.gov/34612056/",
                    "https://www.amazon.com/dp/B07DX89ZHN",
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
                personalization="Incremental-only because you already get some sulforaphane exposure from food and the bundled broccoli seed extract.",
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
            "egcg_400": make_spec(
                "egcg_400",
                observed_hr=1.0,
                log_sd=0.06,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=-0.01,
                high_qaly=0.01,
                personalization="Near zero or slightly negative because liver-risk transport is clearer than mortality benefit transport in a supplement user like you.",
                rationale="Green-tea epidemiology should not become a large EGCG-capsule claim.",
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
                personalization="Your glycemia is already good, so the GI downside matters more than the diabetes-trial upside.",
                rationale="Berberine is not an attractive personal intervention at your baseline.",
            ),
            "alpha_lipoic_acid_300": make_spec(
                "alpha_lipoic_acid_300",
                observed_hr=1.0,
                log_sd=0.05,
                qol_annual=0.0,
                qol_years=10,
                low_qaly=0.0,
                high_qaly=0.008,
                personalization="Near zero because the best-supported use case is diabetic neuropathy, not your phenotype.",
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
                personalization="This is one of the few candidates I’d keep meaningfully positive because your sleep/stress profile leaves room for symptomatic benefit.",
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
                    "Downweighted because you do not have a strong documented GI indication, "
                    "and you already run other gut-support items, so most of the plausible value here is small symptomatic upside."
                ),
                rationale=(
                    "Daily probiotics are reasonable to test for GI comfort, but the broad long-run health case is weak "
                    "and the marginal value on top of your existing gut stack should be small."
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
                personalization=(
                    f"{sleep_study_subject(sleep_study, dated=True)} showed mild OSA (REI {_format_rei(sleep_study)}/hr), "
                    f"and the updated airway probability is {sleep_airway['upper_airway_probability']}, so PAP now gets "
                    "credit from an actual diagnosis rather than only wearable inference."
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
                personalization=(
                    f"{sleep_study_subject(sleep_study, dated=False)} {'are' if sleep_study.get('pooled') else 'is'} already in the nonsevere range (REI {_format_rei(sleep_study)}/hr), so a custom oral appliance is now a concrete non-PAP option rather than a speculative backup."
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
                    "but probably a bit more next-day drag than daridorexant and likely not covered on your plan."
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
                    "so it ranks below the other DORAs for you."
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
                    "Traditional dry sauna is the most plausible of the classic biohacker add-ons, but the credible benefit for you still looks modest."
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
                    "Interesting but weakly grounded for a healthy 39-year-old; the evidence does not justify a large QALY estimate."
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
            # These are sparse specs: they declare only the QALY sanity range and
            # inherit every evidence field (HR, log_sd, confounding prior, QoL,
            # sources, rationale) from the cited CatalogEntry via resolve_stack_spec,
            # so nothing is fabricated here. Five are modeled-null (catalog HR=1.0);
            # glucosamine alone carries a cohort mortality signal (catalog HR=0.92),
            # and l-theanine carries a small cited QoL term but no mortality signal.
            "caakg_2000": make_spec("caakg_2000", low_qaly=-0.01, high_qaly=0.01),
            "glucosamine_sulfate_750": make_spec(
                "glucosamine_sulfate_750", low_qaly=-0.01, high_qaly=0.15
            ),
            "glutathione_250": make_spec(
                "glutathione_250", low_qaly=-0.01, high_qaly=0.01
            ),
            "l_lysine_1000": make_spec("l_lysine_1000", low_qaly=-0.01, high_qaly=0.01),
            "l_theanine_200": make_spec(
                "l_theanine_200", low_qaly=-0.01, high_qaly=0.05
            ),
            "magnesium_citrate_150": make_spec(
                "magnesium_citrate_150", low_qaly=-0.01, high_qaly=0.01
            ),
            # Standalone bedtime L-theanine (added 2026-09-23). A sparse spec:
            # every model field, including the provisional sleep relief, comes
            # from the catalog entry, which reads optiqal/provisional_params.py.
            L_THEANINE_BEDTIME_ID: make_spec(
                L_THEANINE_BEDTIME_ID,
                low_qaly=L_THEANINE_BEDTIME_SANITY_RANGE[0],
                high_qaly=L_THEANINE_BEDTIME_SANITY_RANGE[1],
            ),
            # Metric-change sleep items (added 2026-11-29): relief computed
            # at runtime from the person's baseline (optiqal/sleep_items.py).
            CBT_I_ID: build_cbt_i_spec(baseline),
            SLEEP_EXTENSION_ID: build_sleep_extension_spec(baseline),
            ZOLPIDEM_MOTN_ID: build_zolpidem_motn_spec(baseline, context),
            # Eight Sleep Pod 6 upgrade (added 2026-09-24). Sparse spec: the
            # provisional relief, airway weights, cost and device life all come
            # from the catalog entry, which reads optiqal/provisional_params.py.
            EIGHT_SLEEP_POD6_UPGRADE_ID: make_spec(
                EIGHT_SLEEP_POD6_UPGRADE_ID,
                low_qaly=EIGHT_SLEEP_POD6_SANITY_RANGE[0],
                high_qaly=EIGHT_SLEEP_POD6_SANITY_RANGE[1],
            ),
            # Preventive items (added 2026-11-29): flu vaccine, home BP cuff,
            # stopping alcohol. Personal inputs are read at runtime.
            **build_preventive_specs(baseline, context),
        }
    )


def format_item_cost(item: dict[str, Any]) -> str:
    """The item's own cost, or the shared product that carries it."""
    shared = item.get("shared_product")
    return f"in {shared['name']}" if shared else f"${item['modeled_total_cost']:,.0f}"


def format_cost_per_qaly(item: dict[str, Any]) -> str:
    if item["total_qaly"] <= 0:
        return "net negative"
    if item.get("shared_product"):
        return "—"
    if item["modeled_total_cost"] <= 0:
        return "dominant"
    cost_per = item["cost_per_qaly"]
    return "—" if cost_per is None else f"${cost_per:,}"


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
    1e-9 QALY (a thirtieth of a second) is simulation noise.
    """
    if abs(qaly) < 1e-9:
        return "cost, no gain" if cost > 0 else "flat"
    if qaly < 0:
        return "net negative"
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
    return f"${row[f'{view}_cost_per_qaly']:,}"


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
    profile: Profile | None = None,
    active_interaction_tags: tuple[str, ...] = (),
    *,
    include_sleep_relief: bool = True,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> dict[str, Any]:
    catalog_entry = CATALOG[item_id]
    resolved = resolve_stack_spec(spec, catalog_entry)
    held = resolved.input_status is not None
    active_profile = profile or PROFILE
    profile_effect_multiplier = (
        catalog_entry.profile_effect_multiplier(active_profile)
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
    intervention = Intervention(
        id=resolved.item_id,
        name=resolved.item_id,
        category="medical",
        mortality=MortalityEffect(hazard_ratio=hazard_ratio),
        harm_model=guarded_harm_effects(
            item_id, [] if held else catalog_entry.harm_effects, harm_guard
        ),
        interaction_tags=[] if held else list(catalog_entry.interaction_tags),
        interaction_rules=guarded_interaction_rules(
            [] if held else catalog_entry.interaction_rules, harm_guard
        ),
        confounding_prior=ConfoundingPrior(
            alpha=resolved.conf_alpha, beta=resolved.conf_beta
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
    if not include_sleep_relief or not resolved.sleep_relief_adds_mortality:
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
        random_state=stable_random_seed(item_id, "structured_qaly"),
        return_qaly_gains=True,
    )
    direct_harm_qaly = float(
        result.expected_harm_qalys + result.expected_interaction_harm_qalys
    )
    mortality_qaly = float(result.mean - direct_harm_qaly)
    return {
        "mortality_qaly": mortality_qaly,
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
    FLU_VACCINE_ID: (
        "2026-11-29: annual influenza vaccine (red-team fix 8); its spec range "
        "was declared after the freeze."
    ),
    BP_CUFF_ID: (
        "2026-11-29: home blood-pressure cuff with a yearly check (red-team fix "
        "8); its spec range was declared after the freeze."
    ),
    ALCOHOL_STOP_ID: (
        "2026-11-29: stopping alcohol (red-team fix 8); its spec range was "
        "declared after the freeze."
    ),
    CBT_I_ID: (
        "2026-11-29: CBT-I course (red-team wave B); its spec range, zero to "
        "the unguarded continuity ceiling, was declared after the freeze."
    ),
    SLEEP_EXTENSION_ID: (
        "2026-11-29: behavioural sleep extension (red-team wave B); its spec "
        "range was declared after the freeze."
    ),
    ZOLPIDEM_MOTN_ID: (
        "2026-11-29: zolpidem middle-of-the-night rescue (red-team wave B); "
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
                    "study_quality": harm["study_quality"],
                    "multiplier": harm["multiplier"],
                }
            )
    return rows


def _unsourced_harm_marks(item: dict[str, Any]) -> tuple[str, str]:
    """Dagger marks for the Direct Harm and QOL columns of the ranking table."""
    unsourced = [
        harm
        for harm in item.get("harm_evidence") or []
        if harm["classification"] != "sourced"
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
    context = resolve_protocol_context(context)
    resolved = resolve_stack_spec(spec, CATALOG[item["id"]])
    held = resolved.input_status is not None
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
        profile=context.profile,
        active_interaction_tags=active_interaction_tags,
        harm_guard=context.harm_guard,
    )
    mortality_qaly = simulated["mortality_qaly"]
    direct_harm_qaly = simulated["direct_harm_qaly"]

    # General-QoL evidence guard. Gains take the benefit guard. Losses
    # (authored harms) take the harm guard: by default an unsourced harm is
    # shrunk like a benefit of the item's tier, but never below the mildest
    # tier, and a sourced one is not shrunk. "benefits_only" leaves losses
    # unshrunk, as before. An item with both is guarded part by part.
    general_evidence = general_qol_evidence_for(
        item["id"],
        residual_mode=context.residual_mode,
        sleep_component_relief=resolved.sleep_component_relief,
    )
    qol_factor = discount_factor(resolved.qol_years)
    claimed_gain_qaly = max(resolved.qol_annual, 0.0) * qol_factor
    claimed_loss_qaly = (
        min(resolved.qol_annual, 0.0) - resolved.qol_penalty_annual
    ) * qol_factor
    general_qol_claimed_qaly = claimed_gain_qaly + claimed_loss_qaly
    gain_evidence = general_evidence if claimed_gain_qaly > 0 else None
    loss_evidence = (
        negative_qol_guard(item["id"], context.harm_guard)[1]
        if claimed_loss_qaly < 0
        else None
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
    sleep_mortality_hr_multiplier = (
        sleep_intervention_mortality_hr_multiplier(sleep_estimate, scaled_sleep_relief)
        if resolved.sleep_relief_adds_mortality
        else 1.0
    )
    # Paired same-seed counterfactual isolates the direct-HR mortality leg.
    # Harms and baseline sleep hazard are unchanged. Avoid a second simulation
    # when the guarded sleep relief has no mortality pathway.
    direct_mortality_qaly = mortality_qaly
    if sleep_mortality_hr_multiplier != 1.0:
        direct_mortality_qaly = simulate_structured_qaly(
            spec,
            item["id"],
            sleep_estimate=sleep_estimate,
            profile=context.profile,
            active_interaction_tags=active_interaction_tags,
            include_sleep_relief=False,
            harm_guard=context.harm_guard,
        )["mortality_qaly"]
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
    for component, part_qaly, evidence in (
        ("general_qol", general_gain_qaly, gain_evidence),
        (
            "general_qol_penalty" if general_gain_qaly > 0 else "general_qol",
            general_loss_qaly,
            loss_evidence,
        ),
    ):
        if part_qaly != 0:
            general_qol_draws = general_qol_draws + _evidence_scaled_draws(
                part_qaly,
                item_id=item["id"],
                component=component,
                evidence_quality=CATALOG[item["id"]].evidence_quality,
                evidence=evidence,
            )
    sleep_qol_draws = _evidence_scaled_draws(
        sleep_qol_qaly,
        item_id=item["id"],
        component="sleep_qol",
        evidence_quality=CATALOG[item["id"]].evidence_quality,
        evidence=sleep_evidence if sleep_qol_qaly > 0 else None,
    )
    qol_qaly = float(np.mean(general_qol_draws + sleep_qol_draws))
    total_draws = simulated["qaly_draws"] + general_qol_draws + sleep_qol_draws
    total_qaly = float(np.mean(total_draws))
    p_benefit = float(np.mean(total_draws > 0))
    p_harm = float(np.mean(total_draws < 0))
    if p_benefit == 0.0 and p_harm == 0.0:
        p_benefit = p_harm = 0.5
    # A spec-level sticker (computed from runtime inputs, such as a per-use
    # price times logged uses) replaces the catalog's annual cost.
    sticker_input, shared_product = (
        (resolved.annual_cost, None)
        if resolved.annual_cost is not None
        else item_price(item["id"], item.get("annual_cost"), baseline)
    )
    sticker_annual_cost, patient_annual_cost = item_annual_costs(
        item["id"], sticker_input, context.insurance
    )
    total_cost = modeled_total_cost(patient_annual_cost, resolved.qol_years)
    if shared_product is not None:
        product_annual_cost = item_annual_costs(
            item["id"], shared_product.annual_cost, context.insurance
        )[1]
        shared_product = {
            "name": shared_product.name,
            "annual_cost": product_annual_cost,
            "modeled_total_cost": modeled_total_cost(
                product_annual_cost, resolved.qol_years
            ),
        }
    item_cost_per_qaly = cost_per_qaly(total_cost, total_qaly)
    qaly_lineage = qaly_lineage_payload(
        resolved=resolved,
        mortality_qaly=mortality_qaly,
        direct_harm_qaly=direct_harm_qaly,
        general_qol_qaly=general_qol_qaly,
        sleep_qol_qaly=sleep_qol_qaly,
        direct_harm_lineage=item_harm_utility_lineage(
            item["id"], active_interaction_tags
        ),
        sleep_lineage=sleep_utility_lineage(sleep_estimate, scaled_sleep_relief),
    )

    harm_evidence = item_harm_evidence_payload(
        item["id"],
        [] if held else CATALOG[item["id"]].harm_effects,
        []
        if held
        else triggered_interaction_rules(item["id"], active_interaction_tags),
        negative_qol_claimed=claimed_loss_qaly < 0,
        harm_guard=context.harm_guard,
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
        "insurance_context": context.insurance.name,
        "modeled_total_cost": round(total_cost, 2),
        # The capsule or powder this ingredient comes in, if others share it.
        # Its price is not in the item's own cost: a state pays it once.
        "shared_product": shared_product,
        # What the item is bought as, for labels only: nothing is priced by it.
        # An overlay's own price is for the item alone, whatever it came in.
        "_supplying_product": (
            None
            if resolved.annual_cost is not None
            else resolve_supplying_products(baseline, [item["id"]]).get(item["id"])
        ),
        "cost_per_qaly": (
            None if item_cost_per_qaly is None else round(item_cost_per_qaly)
        ),
        "dose_notes": item.get("dose_notes"),
        "time_of_day": item.get("time_of_day"),
        "mortality_qaly": round(mortality_qaly, 4),
        "direct_harm_qaly": round(direct_harm_qaly, 4),
        "general_qol_qaly": round(general_qol_qaly, 4),
        "general_qol_loss_qaly": round(general_loss_qaly, 4),
        "sleep_qol_qaly": round(sleep_qol_qaly, 4),
        "sleep_overlap": sleep_overlap,
        "non_sleep_benefit_qaly": general_gain_qaly + max(direct_mortality_qaly, 0.0),
        "legacy_benefit_qaly": max(mortality_qaly, 0.0) + max(qol_qaly, 0.0),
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
            "negative_general_qol": (
                None
                if loss_evidence is None
                else loss_evidence.lineage(claimed_loss_qaly)
            ),
        },
        "harm_guard": context.harm_guard,
        "harm_evidence": harm_evidence,
        "assumptions": {
            "observed_hr": resolved.observed_hr,
            "profile_effect_multiplier": round(
                simulated["profile_effect_multiplier"], 6
            ),
            "apply_profile_effect_rules": resolved.apply_profile_effect_rules,
            "effective_observed_hr": round(simulated["effective_observed_hr"], 6),
            "genetic_rule_matches": matching_genetic_rule_rationales(
                CATALOG[item["id"]],
                context.profile,
            ),
            "log_sd": resolved.log_sd,
            "confounding_prior": {
                "alpha": resolved.conf_alpha,
                "beta": resolved.conf_beta,
            },
            "qol_annual": round(resolved.qol_annual, 6),
            "qol_penalty_annual": round(resolved.qol_penalty_annual, 6),
            "residual_mode": context.residual_mode,
            "harm_guard": context.harm_guard,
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
    if resolved.input_status is not None:
        estimate["input_status"] = resolved.input_status
        estimate["missing_inputs"] = list(resolved.missing_inputs)
    if include_draws:
        estimate["_total_draws"] = total_draws
        estimate["_sleep_overlap"] = sleep_overlap
        estimate["_non_sleep_benefit_overlap_qaly"] = estimate["non_sleep_benefit_qaly"]
        estimate["_benefit_overlap_qaly"] = max(mortality_qaly, 0.0) + max(
            qol_qaly, 0.0
        )
    return estimate


def public_estimate_payload(estimate: dict[str, Any]) -> dict[str, Any]:
    """Drop internal Monte Carlo arrays before JSON serialization."""
    return {key: value for key, value in estimate.items() if not key.startswith("_")}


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
    specs: dict[str, StackSpec],
) -> dict[str, float]:
    years: dict[str, float] = {}
    for item_id in item_ids:
        if item_id not in specs or item_id not in CATALOG:
            continue
        years[item_id] = resolve_stack_spec(specs[item_id], CATALOG[item_id]).qol_years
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
    """Evaluate a full protocol state once, including shared stack effects."""
    state_ids = _ordered_state_ids(item_ids)
    interactions = ProtocolInteractionEvaluator(
        {item_id: estimates_by_id[item_id] for item_id in state_ids},
        _state_item_active_years(state_ids, specs),
        context.profile,
        QALY_DISCOUNT_RATE,
        context.overlap_mode,
        harm_guard=context.harm_guard,
        overlap_order=context.overlap_order,
    )
    draws = np.zeros(N_SIMULATIONS)
    additive_qaly = 0.0
    for item_id in state_ids:
        estimate = estimates_by_id[item_id]
        draws += latent_protocol_item_draws(
            item_id,
            estimate,
            legacy_entry=(
                interactions.catalog.get(item_id)
                if context.overlap_mode == "legacy_rank_retention"
                else None
            ),
        )
        additive_qaly += float(estimate["total_qaly"])
    total_cost = purchase_cost(state_ids, estimates_by_id, "modeled_total_cost")
    product_costs = shared_product_costs(
        state_ids, estimates_by_id, "modeled_total_cost"
    )

    interaction_qaly, interaction_details = interactions.evaluate(state_ids)
    state_draws = draws + interaction_qaly
    total_qaly = float(np.mean(state_draws))
    return {
        "item_ids": state_ids,
        "n_items": len(state_ids),
        "additive_qaly": round(additive_qaly, 4),
        "stack_interaction_qaly": round(interaction_qaly, 4),
        "total_qaly": round(total_qaly, 4),
        "total_days": round(total_qaly * 365.25, 1),
        "modeled_total_cost": round(total_cost, 2),
        "shared_product_costs": {
            name: round(cost, 2) for name, cost in sorted(product_costs.items())
        },
        "p_positive": round(float(np.mean(state_draws > 0)), 4),
        "interaction_details": interaction_details,
        "draw_model": "paired_latent_rank_copula",
        "overlap_mode": context.overlap_mode,
        "overlap_order": context.overlap_order,
        "_total_qaly_raw": total_qaly,
        "_modeled_total_cost_raw": total_cost,
        "_draws": state_draws,
    }


def marginal_cost_per_qaly(delta_cost: float, delta_qaly: float) -> int | None:
    if delta_qaly <= 0 or delta_cost <= 0:
        return None
    return round(delta_cost / delta_qaly)


def draw_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def format_marginal_cost_per_qaly(row: dict[str, Any]) -> str:
    if row["delta_qaly"] < 0:
        return "net negative"
    if row["delta_qaly"] == 0:
        # A zero-QALY move is not automatically a bad one: if it also frees up
        # money it dominates, and if nothing changes either way it is flat.
        # Collapsing all three into "net negative" argued against strictly
        # cost-saving drops.
        if row["delta_cost"] < 0:
            return "dominant"
        if row["delta_cost"] == 0:
            return "flat"
        return "cost, no gain"
    if row["delta_cost"] < 0:
        return "dominant"
    if row["delta_cost"] == 0:
        return "free/bundled"
    cost_per = row.get("cost_per_qaly")
    return "—" if cost_per is None else f"${cost_per:,}"


def resolve_supplying_products(
    baseline: dict[str, Any],
    state_ids: list[str],
) -> dict[str, str]:
    """Map each item to the physical product that supplies it.

    health.db maps most items to their product by name; the catalog knows bundle
    membership by id. Resolve missing mappings through the explicit bundle
    catalog: a standalone product supplying one member cannot rename a bundle.
    An unmapped item with a price of its own is bought on its own, so it gets
    no bundle.
    """
    supplying = dict(baseline.get("supplying_products") or {})
    bundle_product_names = {
        bundle_id: bundle.name for bundle_id, bundle in BUNDLES.items()
    }
    for item_id in state_ids:
        entry = CATALOG.get(item_id)
        if item_id in supplying or entry is None or not entry.bundle_id:
            continue
        if entry.annual_cost <= 0:
            supplying[item_id] = bundle_product_names.get(
                entry.bundle_id, entry.bundle_id
            )
    return supplying


def supplying_product(item_id: str, baseline: dict[str, Any]) -> Bundle | None:
    """The product an item comes in; None when it is bought on its own.

    A product the catalog prices is found by its name. Any other product that
    supplies several tracked items is priced at what those items cost in the
    catalog, so that it too is one purchase.
    """
    name = resolve_supplying_products(baseline, [item_id]).get(item_id)
    if name is None:
        return None
    for bundle in BUNDLES.values():
        if bundle.name == name:
            return bundle
    members = tuple(
        member
        for member, product in (baseline.get("supplying_products") or {}).items()
        if product == name and member in CATALOG
    )
    if len(members) < 2:
        return None
    price = sum(CATALOG[member].effective_annual_cost() for member in members)
    return Bundle(id=name, name=name, annual_cost=price, item_ids=members)


def item_price(
    item_id: str,
    own_price: float | None,
    baseline: dict[str, Any],
) -> tuple[float | None, Bundle | None]:
    """``(yearly price of the item itself, product that supplies it)``.

    An ingredient of a shared product has no price of its own: the state pays
    for the product (``bundles.purchase_cost``). This is the one place that
    decides it; packaging labels read the estimate's ``shared_product``.
    """
    product = supplying_product(item_id, baseline)
    if product is not None:
        return 0.0, product
    if own_price == 0:
        # A bundle ingredient bought as some other product, whose price the
        # catalog lacks: its share of the bundle price stands in.
        return CATALOG[item_id].effective_annual_cost(), None
    return own_price, None


def items_by_product(
    item_ids: Iterable[str],
    estimates_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """The listed items each shared product supplies, by the product's name."""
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
    report can say which drops only work at product granularity.
    """
    return {
        item_id: [sibling for sibling in members if sibling != item_id]
        for members in items_by_product(item_ids, estimates_by_id).values()
        if len(members) > 1
        for item_id in members
    }


def build_state_marginal_decision_table(
    protocol_items: list[dict[str, Any]],
    estimates_by_id: dict[str, dict[str, Any]],
    specs: dict[str, StackSpec],
    context: ProtocolContext,
) -> list[dict[str, Any]]:
    """Compute add/drop decisions as V(new full state) - V(current full state)."""
    current_ids = active_state_item_ids(protocol_items)
    current_state = evaluate_protocol_state(
        current_ids, estimates_by_id, specs, context
    )
    current_draws = current_state["_draws"]
    current_cost = protocol_state_cost(current_state)
    co_packaged = co_packaged_item_ids(current_ids, estimates_by_id)

    rows: list[dict[str, Any]] = []
    for item in protocol_items:
        item_id = str(item["id"])
        status = str(item.get("status", ""))
        if item.get("input_status"):
            continue
        if status in CURRENT_STACK_STATUSES:
            action = "drop"
            new_ids = [state_id for state_id in current_ids if state_id != item_id]
        elif is_actionable_item(item):
            action = "add"
            new_ids = current_ids + [item_id]
        else:
            continue

        new_state = evaluate_protocol_state(new_ids, estimates_by_id, specs, context)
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
            "p_positive": round(float(np.mean(delta_draws > 0)), 4),
            "delta_cost": round(delta_cost, 2),
            "cost_per_qaly": marginal_cost_per_qaly(delta_cost, delta_qaly),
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
                    "continue_total_qaly": estimate["total_qaly"],
                    "drop_qaly": row["delta_qaly"],
                    "drop_days": row["delta_days"],
                    "p_drop_benefit": row["p_positive"],
                    "continue_in_stack_qaly": round(-delta_qaly, 4),
                    "continue_in_stack_cost": round(-delta_cost, 2),
                    "in_stack_cost_per_qaly": in_stack_cost_per_qaly,
                    "in_stack_cost_label": in_stack_label,
                    "standalone_cost_per_qaly": alone_cost_per_qaly,
                    "standalone_cost_label": alone_label,
                    "continue_cost_per_qaly": in_stack_cost_per_qaly,
                    "modeled_total_cost": round(alone_cost, 2),
                    "sticker_annual_cost": estimate.get("sticker_annual_cost"),
                    "patient_annual_cost": estimate.get("patient_annual_cost"),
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
            if not item.get("input_status")
            and (
                str(item.get("status", "")) in CURRENT_STACK_STATUSES
                or is_actionable_item(item)
            )
        ]
    )


def exclusive_group_by_id(item_ids: list[str]) -> dict[str, str]:
    return {
        item_id: CATALOG[item_id].exclusive_group
        for item_id in item_ids
        if item_id in CATALOG and CATALOG[item_id].exclusive_group
    }


def feasible_protocol_state(
    item_ids: list[str],
    exclusive_groups: dict[str, str],
    held: Iterable[str] = (),
) -> list[str]:
    """Return a stable feasible state, keeping the first item in each group.

    A ``held`` item (taken now, not valued because an input is missing) always
    stays, beside whichever other member of its group is taken now.
    """
    held = set(held)
    selected_groups: set[str] = set()
    feasible_ids: list[str] = []
    for item_id in _ordered_state_ids(item_ids):
        group = None if item_id in held else exclusive_groups.get(item_id)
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
    swaps: list[str] = []
    for added_id in added:
        added_group = (
            CATALOG.get(added_id).exclusive_group if added_id in CATALOG else None
        )
        if not added_group:
            continue
        for dropped_id in dropped:
            dropped_group = (
                CATALOG.get(dropped_id).exclusive_group
                if dropped_id in CATALOG
                else None
            )
            if dropped_group == added_group:
                swaps.append(f"{dropped_id}->{added_id}")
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


def protocol_optimizer_neighbors(
    state_ids: list[str],
    universe_ids: list[str],
    exclusive_groups: dict[str, str],
    products: Mapping[str, Collection[str]] | None = None,
    worth_adding: Collection[str] = (),
) -> list[list[str]]:
    """Generate add/drop/swap neighbors for local full-state search.

    A current item outside ``universe_ids`` is held: it is never dropped, nor
    swapped out for another member of its exclusive group. A product costs the
    same with one of its items taken as with all, so each of ``products`` (its
    items by name) is also dropped whole, and added with all of its items that
    are ``worth_adding``.
    """
    selected = set(state_ids)
    held = selected - set(universe_ids)
    neighbors: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add_neighbor(candidate_ids: list[str]) -> None:
        feasible_ids = feasible_protocol_state(candidate_ids, exclusive_groups, held)
        key = tuple(feasible_ids)
        if key == tuple(state_ids) or key in seen:
            return
        seen.add(key)
        neighbors.append(feasible_ids)

    for item_id in state_ids:
        if item_id not in held:
            add_neighbor(
                [selected_id for selected_id in state_ids if selected_id != item_id]
            )

    for item_id in universe_ids:
        if item_id in selected:
            continue
        group = exclusive_groups.get(item_id)
        if group:
            conflicting_ids = [
                selected_id
                for selected_id in state_ids
                if exclusive_groups.get(selected_id) == group
            ]
            if held.intersection(conflicting_ids):
                continue
            if conflicting_ids:
                add_neighbor(
                    [
                        selected_id
                        for selected_id in state_ids
                        if selected_id not in conflicting_ids
                    ]
                    + [item_id]
                )
                continue
        add_neighbor(state_ids + [item_id])

    for members in (products or {}).values():
        add_neighbor([i for i in state_ids if i in held or i not in members])
        add_neighbor(
            state_ids
            + [
                i
                for i in universe_ids
                if i in members and i in worth_adding and i not in selected
            ]
        )

    return neighbors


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
        "p_positive": round(float(np.mean(delta_draws > 0)), 4),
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
    max_steps: int = PROTOCOL_OPTIMIZER_MAX_STEPS,
    min_improvement: float = PROTOCOL_OPTIMIZER_MIN_IMPROVEMENT,
) -> dict[str, Any]:
    """Greedy local search over full protocol states with exclusivity constraints."""
    universe_ids = optimizable_protocol_item_ids(protocol_items)
    active_ids = active_state_item_ids(protocol_items)
    exclusive_groups = exclusive_group_by_id([*active_ids, *universe_ids])
    initial_ids = feasible_protocol_state(
        active_ids, exclusive_groups, set(active_ids) - set(universe_ids)
    )
    products = items_by_product(universe_ids, estimates_by_id)
    worth_adding = {
        item_id
        for item_id in universe_ids
        if estimates_by_id[item_id]["total_qaly"] > 0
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

    current_ids = initial_ids
    current_state = evaluate_ids(current_ids)
    initial_state = current_state
    current_objective_value = state_objective_value(current_state, objective, wtp)
    path: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        best_ids: list[str] | None = None
        best_state: dict[str, Any] | None = None
        best_objective_value = current_objective_value
        for neighbor_ids in protocol_optimizer_neighbors(
            current_ids,
            universe_ids,
            exclusive_groups,
            products,
            worth_adding,
        ):
            neighbor_state = evaluate_ids(neighbor_ids)
            neighbor_objective_value = state_objective_value(
                neighbor_state,
                objective,
                wtp,
            )
            if neighbor_objective_value > best_objective_value + min_improvement:
                best_ids = neighbor_ids
                best_state = neighbor_state
                best_objective_value = neighbor_objective_value

        if best_ids is None or best_state is None:
            break

        path.append(
            build_optimizer_step(
                step=step,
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
    transition = state_transition_actions(initial_ids, current_ids)
    return {
        "objective": objective,
        "wtp": wtp,
        "search_strategy": "greedy_full_state_local_search",
        "max_steps": max_steps,
        "steps_taken": len(path),
        "initial_state": public_state_payload(initial_state),
        "recommended_state": public_state_payload(current_state),
        "delta_qaly": round(delta_qaly, 4),
        "delta_days": round(delta_qaly * 365.25, 1),
        "p_positive_delta": round(float(np.mean(delta_draws > 0)), 4),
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


def render_state_marginal_decision_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = [
        "| Action | Item | ΔQALY | Δdays | P(+Δ) | Δcost | $/QALY | Stack Δ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['action']} | {row['name']} | {row['delta_qaly']:+.4f} | "
            f"{row['delta_days']:+.1f} | {row['p_positive']:.1%} | "
            f"${row['delta_cost']:,.0f} | {format_marginal_cost_per_qaly(row)} | "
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
            f"${result['delta_cost']:,.0f} | ${result['delta_net_benefit']:,.0f} | "
            f"{adds} | {drops} | {result['steps_taken']} |"
        )
    return lines


def render_profile_input_lines(inputs: dict[str, Any] | None) -> list[str]:
    """Markdown lines for the BP and alcohol inputs; flags what is unknown."""
    if not inputs:
        return []
    lines = []
    htn = inputs["hypertension"]
    readings = htn["readings"]
    # Say where a declared medication answer came from when it was the
    # self-report; a profile value keeps the wording it had.
    medication_from_self_report = htn.get("taking_bp_medication_source") == (
        "self_report"
    )
    if htn["status"] == "unknown":
        if htn["probability"] is None:
            treatment = "treated as normotensive (`unknown_hypertension=assume_false`)"
        else:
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
        why = (
            f"{LOG_NOT_READ}, so"
            if readings["source"] == LOG_NOT_READ
            else f"{readings['n_days']} reading days in health.db, so"
        )
        lines.append(
            f"- Blood pressure: **needs input**; {why} hypertension status is "
            f"unknown and {treatment}"
        )
    elif htn["status"].startswith("measured"):
        means = (
            f"mean {readings['mean_systolic']}/{readings['mean_diastolic']} mmHg"
            if readings.get("published")
            else "means not published (`publish_bp_readings=False`)"
        )
        lines.append(
            f"- Blood pressure: {htn['status'].replace('_', ' ')} from {readings['n_days']} "
            f"reading days ({means})"
        )
    elif htn["status"] == "treated_hypertensive":
        declared_by = "self-report" if medication_from_self_report else "profile"
        lines.append(
            f"- Blood pressure: hypertensive, on BP medication ({declared_by})"
        )
    else:
        lines.append(f"- Blood pressure: {htn['status'].replace('_', ' ')} (profile)")
    return lines + _render_alcohol_input_lines(inputs["alcohol"])


def _render_alcohol_input_lines(alcohol: dict[str, Any]) -> list[str]:
    if alcohol["needs_input"] and alcohol.get("source") == LOG_NOT_READ:
        return [
            f"- Alcohol intake: **needs input**; {LOG_NOT_READ}, so intake is unknown "
            "(not assumed zero)"
        ]
    if alcohol["needs_input"]:
        return [
            "- Alcohol intake: **needs input**; no self-report and no logged intake "
            f"({alcohol.get('source') or 'nutrition.alcohol_drinks'}: "
            f"{alcohol.get('logged_n_days', 0)} logged days), so intake is unknown "
            "(not assumed zero)"
        ]
    return [
        f"- Alcohol intake: {alcohol['drinks_per_week']:.1f} drinks/week "
        f"({alcohol['status'].replace('_', ' ')})"
    ]


def render_item_input_status_lines(summary: dict[str, Any]) -> list[str]:
    """Markdown lines for items left unranked by a missing or ruling-out input."""
    status = summary.get("item_input_status") or {}
    lines = []
    for row in status.get("needs_input", []):
        lines.append(
            f"- {row['id']}: **needs input** ({', '.join(row['missing_inputs'])}); "
            "valued at 0 and left out of rankings and optimizers"
        )
    for item_id in status.get("not_applicable", []):
        lines.append(f"- {item_id}: does not apply on current inputs (value 0)")
    return lines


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
    lines.append(
        f"- 90-day sleep duration ({payload['baseline']['derived']['duration_construct']}): {payload['baseline']['derived']['combined_sleep_h_90d']} h/night "
        f"(measured time asleep: Whoop {payload['baseline']['sleep_90d']['whoop_sleep_h']} h, Eight Sleep {payload['baseline']['sleep_90d']['eight_sleep_h']} h)"
    )
    duration_sigma = payload["baseline"]["derived"].get("sleep_duration_uncertainty")
    if duration_sigma:
        pairing = duration_sigma["device_pairing_mode"]
        if duration_sigma["pairing_status"] != pairing:
            pairing += f", {duration_sigma['pairing_status']}"
        lines.append(
            f"- Duration construct: measured {payload['baseline']['derived']['measured_sleep_h_90d']} h "
            f"({pairing}; "
            f"{duration_sigma['paired_nights']} of {duration_sigma['nights']} nights paired), "
            f"offset {duration_sigma['offset_mode']}, burden {duration_sigma['duration_burden_mode']} "
            f"({duration_sigma['duration_threshold_prior']} 7 h threshold prior); "
            f"SD {duration_sigma['total_sd_h']} h incl. 7 h threshold SD {duration_sigma['short_threshold_sd_h']} h"
        )
    lines.append(
        f"- 90-day Whoop recovery: {payload['baseline']['sleep_90d']['whoop_recovery']}; "
        f"Eight Sleep score: {payload['baseline']['sleep_90d']['eight_score']}"
    )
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
    lines.append(
        f"- Latest labs ({payload['baseline']['latest_lab_date']}): LDL {payload['baseline']['labs']['LDL']}, "
        f"HDL {payload['baseline']['labs']['HDL']}, TG {payload['baseline']['labs']['Triglycerides']}, "
        f"HbA1c {payload['baseline']['labs']['HbA1c']}, Vitamin D {payload['baseline']['labs']['Vitamin D']}, "
        f"eGFR {payload['baseline']['labs']['eGFR']}, creatinine {payload['baseline']['labs']['Creatinine']}"
    )
    lines.extend(render_profile_input_lines(payload["baseline"].get("profile_inputs")))
    lines.extend(render_item_input_status_lines(payload["summary"]))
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
    if current_state.get("overlap_order"):
        lines.append(
            f"- Benefit-overlap queue: {current_state['overlap_order']} "
            "(who keeps the high-retention slots inside a benefit cluster)"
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
        "so shared stack effects are counted once."
    )
    lines.append("")
    lines.extend(
        render_state_marginal_decision_table(payload["state_marginal_decisions"][:30])
    )
    lines.append("")
    lines.append("## Constrained Optimizer")
    lines.append("")
    lines.append(
        "The optimizer searches full protocol states with exclusive groups enforced "
        "(for example, one cardio mode and one primary OSA therapy), rather than "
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
        "the stack loses without the item; Standalone $/QALY values the item on its own, outside the stack. "
        "The Droppable column reads from health.db product mappings: items "
        "that share one capsule or powder with something else in the stack cannot be stopped individually, so their "
        "drop row is a modeling counterfactual rather than an action."
    )
    lines.append("")
    lines.extend(render_current_stack_drop_table(payload["current_stack_drop_table"]))
    lines.append("")
    lines.append("## Decision Slices")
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
        "Mortality QALY | Direct Harm | QOL QALY |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in payload["items"]:
        if item.get("input_status"):
            continue  # not valued; listed above with what it needs
        cpq = "—" if item["cost_per_qaly"] is None else f"${item['cost_per_qaly']:,}"
        harm_mark, qol_mark = _unsourced_harm_marks(item)
        lines.append(
            f"| {item['name']} | {item['status']} | {item['display_category']} | "
            f"{item['total_qaly']:.4f} | {item['days']:.1f} | "
            f"{format_item_cost(item)} | {cpq} | "
            f"{item['mortality_qaly']:.4f} | {item['direct_harm_qaly']:.4f}{harm_mark} | "
            f"{item['qol_qaly']:.4f}{qol_mark} |"
        )
    lines.append("")
    harm_guard = payload.get("summary", {}).get("harm_guard", DEFAULT_HARM_GUARD)
    lines.append(
        f"† includes a harm with no primary source for its size (harm guard: "
        f"{harm_guard}; under 'symmetric' it is shrunk like a benefit of the "
        "item's evidence tier, and under 'symmetric_floor' never below the "
        "mildest tier). See Notes By Item."
    )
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
        if item.get("input_status") == "needs_input":
            lines.append(
                "- Needs input: "
                + ", ".join(item["missing_inputs"])
                + " (value not computed; left out of rankings and optimizers)"
            )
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
                f"- Unsourced harms (harm guard {harm_guard}): "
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
    context = resolve_protocol_context(context)
    if not context.publish_personal_inputs:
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
    # An item whose personal input is missing (or shows it does not apply) is
    # valued at 0 and kept out of every ranking, decision and optimizer.
    protocol_items = apply_spec_input_statuses(protocol_items, specs)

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
    current_state = evaluate_protocol_state(
        active_state_item_ids(protocol_items),
        estimates_by_id,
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
    # Local import: sleep_stack imports this module.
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
                    "computed."
                ),
                "global_score_weight": LATENT_GLOBAL_SCORE_WEIGHT,
                "mechanism_score_weight": LATENT_MECHANISM_SCORE_WEIGHT,
                "category_score_weight": LATENT_CATEGORY_SCORE_WEIGHT,
                "max_shared_score_weight": LATENT_MAX_SHARED_SCORE_WEIGHT,
            },
            "protocol_optimizer": {
                "wtp": PROTOCOL_OPTIMIZER_WTP,
                "max_steps": PROTOCOL_OPTIMIZER_MAX_STEPS,
                "min_improvement": PROTOCOL_OPTIMIZER_MIN_IMPROVEMENT,
                "search_strategy": "greedy_full_state_local_search",
            },
            "caveat": (
                "These are explicit judgment calls, not clinical truth. The point is to create "
                "a transparent, reusable benchmark that can later be upgraded to a study-level Bayesian model."
            ),
        },
        "baseline": baseline,
        "summary": {
            "needs_input": needs_input_flags(baseline),
            "item_input_status": item_input_status_summary(estimates),
            "private_inputs_note": (
                None if context.publish_personal_inputs else PRIVATE_INPUTS_NOTE
            ),
            "n_items": len(estimates),
            "total_stack_qaly": current_state["total_qaly"],
            "total_stack_days": current_state["total_days"],
            "standalone_additive_qaly": current_state["additive_qaly"],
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
            "harm_guard": context.harm_guard,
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

    context.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    context.output_md.write_text(render_markdown(payload) + "\n")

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
        f"Harm guard: {payload['summary']['harm_guard']}; "
        f"{len(payload['summary']['unsourced_harms'])} unsourced harm terms "
        "across protocol items"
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
            f"P>0 {delta['p_delta_positive']:.1%}, cost {delta['delta_cost']:+,.0f}"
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
            "Outside range (expected where the evidence guard moved totals "
            "below pre-guard authored expectations — ranges deliberately NOT "
            "rewritten to match):"
        )
        for item in outside:
            print(
                f"  {item['name']}: {item['total_qaly']:.4f} vs "
                f"[{item['range_low_qaly']:.4f}, {item['range_high_qaly']:.4f}]"
            )


if __name__ == "__main__":
    main()
