"""Per-item evidence annotations for QoL and sleep-relief claims.

Single source of truth consumed by BOTH pipelines (the catalog/analyzer path
behind protocol-data.json and the personalized ground-up path), so the two can
never drift on how a claim's evidence is graded.

Conventions:

- **Positive claims only here.** These annotations grade benefit claims.
  Authored *negative* qol_annual values (e.g. the lean-user GLP-1 penalty)
  and direct harm_effects are classified in ``harm_annotations``. Under the
  default ``harm_guard="symmetric_floor"`` an unsourced harm takes the
  shrinkage a benefit of the item's tier gets, but never below the mildest
  tier; a sourced harm is never shrunk. ``harm_guard="benefits_only"`` restores the earlier one-sided rule.
- **General-QoL claims default to ``authored_shaded``**: the authored means
  already embed a private severity judgment, so they take study-quality
  shrinkage plus a residual-optimism prior only. Re-anchoring one to a
  published placebo-adjusted delta (``published_delta``) is a per-item
  decision that needs the user's severity input.
- **Sleep-relief fractions use ``published_delta``**: personal severity is
  measured upstream (wearables + home sleep study), so the relief fraction is
  a pure evidence claim and takes the full category transport prior.
"""

from __future__ import annotations

from typing import Dict, Optional

from .preventive_items import (
    ALCOHOL_SLEEP_APNEA_URL,
    ALCOHOL_SLEEP_QOL_CATEGORY,
    ALCOHOL_SLEEP_QOL_STUDY_QUALITY,
    ALCOHOL_STOP_ID,
    CDC_FLU_BURDEN_URL,
    FLU_QALD_URL,
    FLU_VACCINE_ELDERLY_REVIEW_URL,
    FLU_VACCINE_ID,
    FLU_VACCINE_QOL_CATEGORY,
    FLU_VACCINE_QOL_STUDY_QUALITY,
    FLU_VACCINE_REVIEW_URL,
)
from .provisional_params import (
    EIGHT_SLEEP_POD6_QOL_CATEGORY,
    EIGHT_SLEEP_POD6_QOL_STUDY_QUALITY,
    EIGHT_SLEEP_POD6_UPGRADE_ID,
    L_THEANINE_BEDTIME_ID,
    L_THEANINE_BEDTIME_QOL_CATEGORY,
    L_THEANINE_BEDTIME_QOL_STUDY_QUALITY,
)
from .qol_evidence import QolEvidence
from .sleep_items import CBT_I_ID, SLEEP_EXTENSION_ID, ZOLPIDEM_MOTN_ID
from .sleep_residual import ResidualMode, apply_sleep_residual_rule

# --------------------------------------------------------------------------
# General QoL (qol_annual) claims — anchor: authored_shaded unless noted.
# --------------------------------------------------------------------------
GENERAL_QOL_EVIDENCE: Dict[str, QolEvidence] = {
    "tadalafil_2.5mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sexual_function",
        note="Large placebo-adjusted IIEF deltas in pivotal PDE5 RCTs; authored mean already shades the Stolk TTO gain for severity.",
        sources=("Goldstein 1998",),
    ),
    "trazodone_50mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sleep_symptom",
        note="Short placebo-controlled insomnia trials with modest subjective gains; no long-term efficacy RCTs at hypnotic doses.",
        sources=("Yi 2018 meta-analysis",),
    ),
    "finasteride_1.25mg": QolEvidence(
        "rct_objective_endpoint",
        "hair_skin",
        note="Objective photographic hair-count RCTs; utility mapping leans on an alopecia TTO proxy.",
        sources=("Kaufman 1998",),
    ),
    "hiit_1x_week": QolEvidence(
        "rct_objective_endpoint",
        "fitness_function",
        note="CRF gains are objective and meta-analytic; shrink covers the CRF-to-utility mapping.",
        sources=("Milanovic 2015",),
    ),
    "hiit_2x_week": QolEvidence(
        "rct_objective_endpoint",
        "fitness_function",
        note="As hiit_1x_week.",
        sources=("Milanovic 2015",),
    ),
    "hiit_3x_week": QolEvidence(
        "rct_objective_endpoint",
        "fitness_function",
        note="As hiit_1x_week; marginal dose already discounted by hiit_headroom.",
        sources=("Milanovic 2015",),
    ),
    "tempo_run_1x_week": QolEvidence(
        "rct_objective_endpoint",
        "fitness_function",
        note="Threshold-training CRF evidence, intermediate intensity.",
        sources=("Milanovic 2015",),
    ),
    "zone2_cardio_2x_week": QolEvidence(
        "rct_objective_endpoint",
        "fitness_function",
        note="Moderate-intensity CRF evidence; the personalized claim scales with easy aerobic minutes the workout log shows below the guideline.",
    ),
    "strength_maintenance": QolEvidence(
        "rct_objective_endpoint",
        "fitness_function",
        note="Strength gains are objective; the personalized claim scales with the share of the twice-weekly guideline the declared routine leaves unmet.",
    ),
    "magnesium_200": QolEvidence(
        "supplement_industry_rct",
        "sleep_symptom",
        note="Small, high-bias sleep trials; systematic review grades certainty low-to-very-low.",
        sources=("Mah & Pitre 2021",),
    ),
    "melatonin_300mcg": QolEvidence(
        "meta_analysis_placebo_rcts",
        "sleep_symptom",
        note="Meta-analytic but objectively tiny effects (latency ~-7 min); low-dose protocol.",
        sources=("Ferracioli-Oda 2013",),
    ),
    "lemborexant_5mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sleep_symptom",
        note="Registered pharma RCTs with PSG support; QoL claim is daytime function.",
        sources=("SUNRISE trials",),
    ),
    "daridorexant_25mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sleep_symptom",
        note="Registered RCTs including a daytime-functioning instrument (IDSIQ).",
    ),
    "suvorexant_10mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sleep_symptom",
        note="Registered RCTs; subjective daytime benefit modest.",
    ),
    "doxepin_3mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sleep_symptom",
        note="Low-dose doxepin RCTs with objective WASO endpoints.",
    ),
    "prebiotics": QolEvidence(
        "supplement_industry_rct",
        "gi_symptom",
        note="Fiber/prebiotic trials are small with subjective GI endpoints.",
    ),
    "probiotic_daily": QolEvidence(
        "supplement_industry_rct",
        "gi_symptom",
        note="Strain-specific effects transport poorly across products.",
        sources=("Ford 2018",),
    ),
    "zinc_carnosine_75": QolEvidence(
        "supplement_industry_rct",
        "gi_symptom",
        note="Small manufacturer-adjacent gut-lining trials.",
    ),
    "ginger_400": QolEvidence(
        "supplement_industry_rct",
        "gi_symptom",
        note="Real nausea RCTs exist, but the claim here is diffuse GI/anti-inflammatory support.",
    ),
    "ashwagandha_600": QolEvidence(
        "supplement_industry_rct",
        "mood_stress",
        note="Commercial trials small and unregistered; effects shrink in better designs.",
        sources=("Speers 2021",),
    ),
    "l_theanine_200": QolEvidence(
        "supplement_industry_rct",
        "mood_stress",
        note="Small acute-stress trials, subjective endpoints.",
    ),
    L_THEANINE_BEDTIME_ID: QolEvidence(
        L_THEANINE_BEDTIME_QOL_STUDY_QUALITY,
        L_THEANINE_BEDTIME_QOL_CATEGORY,
        note="PROVISIONAL tier (glycine_2g's) pending evidence adjudication; see provisional_params.py.",
    ),
    "lithium_5mg": QolEvidence(
        "observational_symptom",
        "mood_stress",
        note="Low-dose mood claim rides on ecological/observational signals only.",
    ),
    "creatine_5g": QolEvidence(
        "rct_placebo_patient_reported",
        "cognitive",
        note="Strength effects are robust; the authored claim is mostly cognitive-resilience, where meta-analytic effects are small and domain-specific.",
        sources=("Avgerinos 2018",),
    ),
    "lions_mane_1g": QolEvidence(
        "supplement_industry_rct",
        "cognitive",
        note="Tiny pilot trials; healthy-adult cognition evidence weakest tier of RCT.",
        sources=("Docherty 2023",),
    ),
    "apigenin_50": QolEvidence(
        "mechanistic_or_self_experiment",
        "sleep_symptom",
        note="Mechanistic (GABA-adjacent) rationale; no human sleep RCTs at this dose.",
    ),
    "glycine_2g": QolEvidence(
        "supplement_industry_rct",
        "sleep_symptom",
        note="Small manufacturer-affiliated sleep-quality trials.",
    ),
    "nac_1200": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        note="Placebo-controlled mucolytic RCTs in chronic airway disease; upper-airway sleep transport far weaker.",
    ),
    "nr_300": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="NAD-precursor trials raise biomarkers, not validated wellbeing endpoints.",
    ),
    "nr_300_unbundled": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="As nr_300.",
    ),
    "urolithin_a_500": QolEvidence(
        "supplement_industry_rct",
        "fitness_function",
        note="Manufacturer RCTs report small muscle-endurance gains.",
    ),
    "quercetin_500": QolEvidence(
        "mechanistic_or_self_experiment",
        "general_vitality",
        note="Senolytic rationale is mechanistic; human functional endpoints absent.",
    ),
    "collagen_22g": QolEvidence(
        "supplement_industry_rct",
        "hair_skin",
        note="Industry skin-elasticity trials; joint claims weaker still.",
    ),
    "hyaluronic_acid_120": QolEvidence(
        "supplement_industry_rct",
        "hair_skin",
        note="Oral HA skin-hydration trials are small and industry-run.",
    ),
    "curcumin_250": QolEvidence(
        "supplement_industry_rct",
        "pain_joint",
        note="Joint/inflammation trials with large placebo responses; bioavailability varies by formulation.",
    ),
    "cistanche_200": QolEvidence(
        "mechanistic_or_self_experiment",
        "general_vitality",
        note="Largely animal/mechanistic literature.",
    ),
    "traditional_sauna_4x_week": QolEvidence(
        "observational_symptom",
        "general_vitality",
        note="KIHD association plus small relaxation trials; wellbeing claim subjective.",
    ),
    "infrared_sauna_4x_week": QolEvidence(
        "observational_symptom",
        "general_vitality",
        note="Weaker evidence base than traditional sauna.",
    ),
    "nasacort_nightly": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        note=(
            "Robust allergic-rhinitis RCT base; sleep-specific benefit more modest. "
            "The sleep trials (Kiely 2004, Craig 2003) enrolled people with "
            "rhinitis, so the effect transports only to congestion-driven symptoms."
        ),
        sources=(
            "Kiely 2004, PMID 14694248",
            "Craig 2003, PMID 12635578",
        ),
    ),
    "nasal_strips_nightly": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        note="Placebo-controlled congestion trials show modest objective effects.",
    ),
    "head_elevation_nightly": QolEvidence(
        "mechanistic_or_self_experiment",
        "respiratory_airway",
        note="Positional rationale with small uncontrolled studies.",
    ),
    "mouth_tape_nightly": QolEvidence(
        "mechanistic_or_self_experiment",
        "respiratory_airway",
        note="Mechanistic nasal-route rationale; near-absent trial evidence.",
    ),
    "humidifier_nightly": QolEvidence(
        "mechanistic_or_self_experiment",
        "respiratory_airway",
        note="Comfort rationale; no controlled sleep trials.",
    ),
    "apap_nightly": QolEvidence(
        "rct_objective_endpoint",
        "respiratory_airway",
        note="Sham-controlled CPAP trials plus objective AHI normalization.",
        sources=("Jenkinson 1999",),
    ),
    "oral_appliance_custom": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        note="MAD RCTs against sham devices; smaller objective effect than CPAP.",
    ),
    "lutein_zeaxanthin": QolEvidence(
        "rct_objective_endpoint",
        "general_vitality",
        note="AREDS2 is objective for progression in AMD patients; healthy-eye visual-function claim is a far transport.",
        sources=("AREDS2 2013",),
    ),
    # ---- Catalog-level candidates and bundle constituents (positive claims
    # that appear in the public catalog even when the personal spec overrides
    # them, e.g. semaglutide is a net-negative for a lean user). ----
    "semaglutide": QolEvidence(
        "rct_placebo_patient_reported",
        "metabolic_symptom",
        note="STEP/SELECT RCTs are strong for weight and events; the catalog QoL claim maps weight loss to wellbeing.",
        sources=("SELECT 2023",),
    ),
    "empagliflozin": QolEvidence(
        "rct_placebo_patient_reported",
        "metabolic_symptom",
        note="Registered cardiometabolic RCTs; QoL claim indirect for a normoglycemic user.",
    ),
    "astaxanthin_12": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="Small industry trials on skin/fatigue endpoints.",
    ),
    "omega3_epa_2g": QolEvidence(
        "rct_placebo_patient_reported",
        "mood_stress",
        note="High-EPA mood RCTs exist in depressed populations; transport to euthymic users is far.",
    ),
    "omega3_clo": QolEvidence(
        "rct_placebo_patient_reported",
        "general_vitality",
        note="Omega-3 RCT base broad; wellbeing claim diffuse at replete status.",
    ),
    "ghk_cu": QolEvidence(
        "mechanistic_or_self_experiment",
        "hair_skin",
        note="Peptide cosmetic claims; no registered trials.",
    ),
    "luteolin_100": QolEvidence(
        "mechanistic_or_self_experiment",
        "general_vitality",
        note="Mechanistic senolytic/anti-inflammatory rationale only.",
    ),
    "luteolin_100_unbundled": QolEvidence(
        "mechanistic_or_self_experiment",
        "general_vitality",
        note="As luteolin_100.",
    ),
    "ubiquinol_50": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="CoQ10 fatigue trials small; statin-myalgia context does not apply.",
    ),
    "ubiquinol_50_unbundled": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="As ubiquinol_50.",
    ),
    "lithium_1mg_orotate": QolEvidence(
        "observational_symptom",
        "mood_stress",
        note="Trace-dose mood claim rides on ecological associations.",
    ),
    "cocoa_flavanols_500": QolEvidence(
        "rct_placebo_patient_reported",
        "cognitive",
        note="COSMOS-Mind cognition signal exists but is contested and modest.",
        sources=("COSMOS-Mind 2022",),
    ),
    "ergothioneine_5": QolEvidence(
        "observational_symptom",
        "general_vitality",
        note="Observational longevity-marker associations only.",
    ),
    "pqq_20": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="Tiny industry fatigue/sleep trials.",
    ),
    "nmn_500": QolEvidence(
        "supplement_industry_rct",
        "general_vitality",
        note="NAD-precursor trials raise biomarkers, not validated wellbeing endpoints.",
    ),
    "hbot_60sessions": QolEvidence(
        "rct_open_label",
        "general_vitality",
        note="HBOT longevity protocols rest on small open-label or poorly blinded studies.",
    ),
    "taurine_500_topup": QolEvidence(
        "observational_symptom",
        "general_vitality",
        note="Cross-species longevity signal; human wellbeing claim diffuse.",
    ),
    "bpc157_cycle": QolEvidence(
        "mechanistic_or_self_experiment",
        "pain_joint",
        note="Animal-only evidence; no human RCTs.",
    ),
    "tb500_cycle": QolEvidence(
        "mechanistic_or_self_experiment",
        "pain_joint",
        note="Animal-only evidence; no human RCTs.",
    ),
    # Published delta: the claim is the Cochrane placebo-controlled RR on
    # lab-confirmed influenza times CDC age-band illness rates times the
    # Fragaszy community-cohort QALD per case, with no authored shading.
    FLU_VACCINE_ID: QolEvidence(
        FLU_VACCINE_QOL_STUDY_QUALITY,
        FLU_VACCINE_QOL_CATEGORY,
        "published_delta",
        note=(
            "Averted influenza illness: placebo-controlled RCT meta-analyses on "
            "an objective endpoint (lab-confirmed influenza; healthy adults "
            "below 65, adults 65 and older from 65), CDC age-band burden and a "
            "measured EQ-5D loss per case."
        ),
        sources=(
            FLU_VACCINE_REVIEW_URL,
            FLU_VACCINE_ELDERLY_REVIEW_URL,
            CDC_FLU_BURDEN_URL,
            FLU_QALD_URL,
        ),
    ),
}

# --------------------------------------------------------------------------
# Sleep-relief fraction claims — anchor: published_delta (severity measured).
# --------------------------------------------------------------------------
_SLEEP = "published_delta"
SLEEP_RELIEF_EVIDENCE: Dict[str, QolEvidence] = {
    "apap_nightly": QolEvidence(
        "rct_objective_endpoint",
        "respiratory_airway",
        _SLEEP,
        note="Objective AHI control; sham-controlled subjective gains.",
        sources=("Jenkinson 1999",),
    ),
    "oral_appliance_custom": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        _SLEEP,
        note="Sham-controlled MAD trials.",
    ),
    "nasacort_nightly": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        _SLEEP,
        note=(
            "Two small placebo-controlled crossover trials of fluticasone, both in "
            "rhinitis: Kiely 2004 (snorers; AHI fell, sleep quality unchanged) and "
            "Craig 2003 (perennial allergic rhinitis; subjective sleep improved, AHI "
            "unchanged). Transport: the relief applies to congestion-driven "
            "breathing, which the airway target weights carry."
        ),
        sources=(
            "Kiely 2004, PMID 14694248",
            "Craig 2003, PMID 12635578",
        ),
    ),
    "nasal_strips_nightly": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        _SLEEP,
        note="Placebo-controlled, small objective effects.",
    ),
    "mouth_tape_nightly": QolEvidence(
        "mechanistic_or_self_experiment",
        "respiratory_airway",
        _SLEEP,
        note="Mechanistic only.",
    ),
    "head_elevation_nightly": QolEvidence(
        "mechanistic_or_self_experiment",
        "respiratory_airway",
        _SLEEP,
        note="Small uncontrolled positional studies.",
    ),
    EIGHT_SLEEP_POD6_UPGRADE_ID: QolEvidence(
        EIGHT_SLEEP_POD6_QOL_STUDY_QUALITY,
        EIGHT_SLEEP_POD6_QOL_CATEGORY,
        _SLEEP,
        note=(
            "PROVISIONAL: no trial of any Pod 6 feature; the apnea mitigation "
            "feature is filed, not cleared. See provisional_params.py."
        ),
    ),
    # Relief computed at runtime from the pooled metric change on the
    # person's own baseline (optiqal/sleep_items.py), so the claim is a
    # published delta. The comparators are inactive and unblinded and the
    # outcomes are sleep diaries: open-label tier.
    CBT_I_ID: QolEvidence(
        "rct_open_label",
        "sleep_symptom",
        _SLEEP,
        note=(
            "Trauer 2015 meta-analysis of 20 RCTs vs inactive comparators, "
            "diary WASO -26.0 and SOL -19.0 min; continuity only."
        ),
        sources=("PMID 26054060", "PMID 31491656"),
    ),
    # Behavioural RCT whose endpoint is objective (actigraphy duration), and
    # the claim is the duration relief computed from that endpoint at
    # runtime: objective-endpoint tier, like APAP's AHI and doxepin's PSG.
    SLEEP_EXTENSION_ID: QolEvidence(
        "rct_objective_endpoint",
        "sleep_symptom",
        _SLEEP,
        note=(
            "Tasali 2022 RCT, actigraphy +1.2 h/night (1.0-1.4) in short "
            "sleepers aged 21-40 with overweight, over 2 weeks; duration only."
        ),
        sources=("PMID 35129580",),
    ),
    # Placebo-controlled crossover with PSG endpoints after a scheduled
    # middle-of-the-night awakening; the claim is the continuity and duration
    # relief computed from those endpoints at runtime.
    ZOLPIDEM_MOTN_ID: QolEvidence(
        "rct_objective_endpoint",
        "sleep_symptom",
        _SLEEP,
        note=(
            "Roth 2008 crossover RCT, 82 adults with insomnia, PSG after a "
            "scheduled awakening: latency to persistent sleep and total sleep "
            "time over the remaining 4 h, per rescue night."
        ),
        sources=("PMID 18788653",),
    ),
    "humidifier_nightly": QolEvidence(
        "mechanistic_or_self_experiment",
        "respiratory_airway",
        _SLEEP,
        note="Comfort rationale only.",
    ),
    "nac_1200": QolEvidence(
        "rct_placebo_patient_reported",
        "respiratory_airway",
        _SLEEP,
        note="Mucolytic RCTs in lower-airway disease; sleep transport weak.",
    ),
    "trazodone_50mg": QolEvidence(
        "rct_placebo_patient_reported",
        "sleep_symptom",
        _SLEEP,
        note="Short placebo-controlled trials; subjective endpoints.",
        sources=("Yi 2018 meta-analysis",),
    ),
    "magnesium_200": QolEvidence(
        "supplement_industry_rct",
        "sleep_symptom",
        _SLEEP,
        note="Low-certainty small trials.",
        sources=("Mah & Pitre 2021",),
    ),
    "melatonin_300mcg": QolEvidence(
        "meta_analysis_placebo_rcts",
        "sleep_symptom",
        _SLEEP,
        note="Meta-analytic; objectively small.",
        sources=("Ferracioli-Oda 2013",),
    ),
    "ashwagandha_600": QolEvidence(
        "supplement_industry_rct",
        "sleep_symptom",
        _SLEEP,
        note="Commercial sleep-quality trials.",
        sources=("Speers 2021",),
    ),
    "glycine_2g": QolEvidence(
        "supplement_industry_rct",
        "sleep_symptom",
        _SLEEP,
        note="Manufacturer-affiliated trials.",
    ),
    L_THEANINE_BEDTIME_ID: QolEvidence(
        L_THEANINE_BEDTIME_QOL_STUDY_QUALITY,
        L_THEANINE_BEDTIME_QOL_CATEGORY,
        _SLEEP,
        note="PROVISIONAL tier (glycine_2g's) pending evidence adjudication; see provisional_params.py.",
    ),
    "apigenin_50": QolEvidence(
        "mechanistic_or_self_experiment",
        "sleep_symptom",
        _SLEEP,
        note="No human sleep RCTs at supplement doses.",
    ),
    "lemborexant_5mg": QolEvidence(
        "rct_objective_endpoint",
        "sleep_symptom",
        _SLEEP,
        note="PSG-verified sleep-architecture endpoints.",
        sources=("SUNRISE trials",),
    ),
    "daridorexant_25mg": QolEvidence(
        "rct_objective_endpoint",
        "sleep_symptom",
        _SLEEP,
        note="PSG-verified endpoints.",
    ),
    "suvorexant_10mg": QolEvidence(
        "rct_objective_endpoint",
        "sleep_symptom",
        _SLEEP,
        note="PSG-verified endpoints.",
    ),
    "doxepin_3mg": QolEvidence(
        "rct_objective_endpoint",
        "sleep_symptom",
        _SLEEP,
        note="PSG WASO endpoints in registered trials.",
    ),
    # Breathing relief of stopping alcohol (set by the ground-up spec only
    # when intake is positive and a home sleep study is on file).
    ALCOHOL_STOP_ID: QolEvidence(
        ALCOHOL_SLEEP_QOL_STUDY_QUALITY,
        ALCOHOL_SLEEP_QOL_CATEGORY,
        _SLEEP,
        note=(
            "Meta-analysis of 14 RCTs of alcohol before sleep with objective "
            "AHI and SpO2 endpoints, scaled to the weekly intake from the "
            "trials' median dose (alcohol_breathing='dose_scaled')."
        ),
        sources=(ALCOHOL_SLEEP_APNEA_URL,),
    ),
}


def general_qol_evidence_for(
    item_id: str,
    *,
    residual_mode: ResidualMode = "evidence_rule",
    sleep_component_relief: dict[str, float] | None = None,
) -> Optional[QolEvidence]:
    """Return evidence for general QoL retained by the selected residual rule.

    The default omits duplicate sleep-only claims. Historical annotations
    remain available explicitly through ``residual_mode="authored"``.
    """
    if (
        apply_sleep_residual_rule(
            item_id, 1.0, residual_mode, sleep_component_relief=sleep_component_relief
        )
        == 0
    ):
        return None
    return GENERAL_QOL_EVIDENCE.get(item_id)


def sleep_relief_evidence_for(item_id: str) -> Optional[QolEvidence]:
    return SLEEP_RELIEF_EVIDENCE.get(item_id)
