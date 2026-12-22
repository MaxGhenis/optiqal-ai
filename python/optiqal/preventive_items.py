"""Preventive catalog items: annual flu vaccine, home BP cuff, stopping alcohol.

Added 2026-11-29 (red-team fix 8). Each item's value is the value "if not
already done". This module holds the sourced inputs and the pure functions
that turn them, plus runtime personal inputs (age, sex, the resolved profile
inputs), into the quantities a ground-up spec needs. ``protocol_ground_up.build_preventive_specs``
wraps them into ``StackSpec`` overlays; the engine's own priors (study-quality
shrinkage, the QoL transport guard, confounding) then compute the value.

No personal number lives here. Every figure below is a published one, and
each is cited where it is defined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal, Mapping, Optional, Sequence

from .lifecycle import get_mortality_rate
from .profile import (
    ALCOHOL_ALL_CAUSE_MORTALITY_RR,
    STANDARD_DRINK_GRAMS_ETHANOL,
    Profile,
    alcohol_grams_per_day,
    alcohol_mortality_rr,
)
from .sleep import SleepStudyResult, _study_breathing_burden
from .sleep_overlap import mortality_exposure_weights

FLU_VACCINE_ID = "influenza_vaccine_annual"
BP_CUFF_ID = "home_bp_cuff_yearly"
ALCOHOL_STOP_ID = "alcohol_stop"

PREVENTIVE_ITEM_IDS = (FLU_VACCINE_ID, BP_CUFF_ID, ALCOHOL_STOP_ID)


def _age_band_row(
    rows: Sequence[tuple[int, Optional[int], Any]], age: float
) -> tuple[int, Optional[int], Any]:
    """The row whose lower age bound is the highest one at or below ``age``.

    Ages below the first band take the first band.
    """
    chosen = rows[0]
    for row in rows:
        if age >= row[0]:
            chosen = row
    return chosen


def _discount(t: int, rate: float) -> float:
    return 1.0 / ((1.0 + rate) ** t)


# =============================================================================
# Annual influenza vaccine
# =============================================================================

# Demicheli 2018, Cochrane review CD001269, PMID 29388196 (efetch abstract
# read 2026-11-29): inactivated vaccine vs placebo or no vaccine in healthy
# adults 16-65, 25 studies: lab-confirmed influenza 2.3% -> 0.9%, RR 0.41
# (95% CI 0.36-0.47; 71,221 participants; moderate certainty).
FLU_VACCINE_RR = 0.41
FLU_VACCINE_RR_CI = (0.36, 0.47)
# Same review: fever 1.5% (placebo) -> 2.3% (vaccine); no association with
# serious adverse events. Hospitalisation RR 0.96 (0.85-1.08), not
# significant, low certainty.
FLU_VACCINE_FEVER_CONTROL = 0.015
FLU_VACCINE_FEVER_VACCINATED = 0.023
FLU_VACCINE_HOSPITALISATION_RR = 0.96
FLU_VACCINE_REVIEW_URL = "https://pubmed.ncbi.nlm.nih.gov/29388196/"
# The control-arm risk of that review: 2.3% lab-confirmed influenza a season.
FLU_TRIAL_CONTROL_RISK = 0.023

# Demicheli 2018, Cochrane review CD004876, PMID 29388197 (efetch abstract
# read 2026-11-29): adults 65 and older, 8 RCTs (over 5,000 participants,
# 1965-2000): influenza over a single season 6% (placebo) -> 2.4% (RR 0.42,
# 95% CI 0.27-0.66; low certainty, "due to uncertainty over how influenza
# was diagnosed"); ILI RR 0.59 (0.47-0.73); mortality RR 1.02 (0.11-9.72,
# very low certainty, one underpowered trial); fever 1.6% -> 2.5% (RR 1.57,
# 0.92-2.71).
FLU_VACCINE_RR_65_PLUS = 0.42
FLU_VACCINE_RR_65_PLUS_CI = (0.27, 0.66)
FLU_TRIAL_CONTROL_RISK_65_PLUS = 0.06
FLU_VACCINE_ELDERLY_REVIEW_URL = "https://pubmed.ncbi.nlm.nih.gov/29388197/"

# Vaccine efficacy by age: (min age, max age or None, (RR, RR 95% CI,
# control-arm influenza risk a season)). The healthy-adult review (16-65)
# applies below 65, the elderly review (65 and older) from 65; a profile under
# 16 takes the first row.
FLU_VACCINE_EFFICACY_BY_AGE: tuple[
    tuple[int, Optional[int], tuple[float, tuple[float, float], float]], ...
] = (
    (16, 64, (FLU_VACCINE_RR, FLU_VACCINE_RR_CI, FLU_TRIAL_CONTROL_RISK)),
    (
        65,
        None,
        (
            FLU_VACCINE_RR_65_PLUS,
            FLU_VACCINE_RR_65_PLUS_CI,
            FLU_TRIAL_CONTROL_RISK_65_PLUS,
        ),
    ),
)

# Where the season's influenza illness rate comes from (QoL leg).
#   "cdc" (default): the CDC 2023-24 symptomatic illness rate of the age band
#       (11.7% a season at 18-49), the US burden the item is valued against.
#   "trial_control": the control-arm lab-confirmed influenza risk of the
#       Cochrane review for that age (2.3% below 65, 6% from 65), about a
#       fifth of the CDC rate at 18-49. The trials' surveillance counted
#       lab-confirmed cases only, so the two measure different things.
# The death leg uses the CDC death rate in both.
FluAttackRate = Literal["cdc", "trial_control"]
FLU_ATTACK_RATES: tuple[str, ...] = ("cdc", "trial_control")
DEFAULT_FLU_ATTACK_RATE: FluAttackRate = "cdc"

# CDC preliminary 2023-2024 US influenza burden, Table 2, rates per 100,000
# (https://archive.cdc.gov/www_cdc_gov/flu-burden/php/data-vis/2023-2024.html,
# read 2026-11-29; the page marks the estimates preliminary). Rows are
# (min age, max age or None, symptomatic illness, death, death 95% UI).
# 18-49: illness 11,654.3, death 1.9 (1.1-3.2); 50-64: illness 14,461.4,
# death 9.1 (4.8-12.7); 65+: illness 4,405.5, death 32.1 (25.0-77.2).
# A profile under 18 takes the 18-49 band.
CDC_FLU_BURDEN_2023_24_PER_100K: tuple[
    tuple[int, Optional[int], tuple[float, float, tuple[float, float]]], ...
] = (
    (18, 49, (11654.3, 1.9, (1.1, 3.2))),
    (50, 64, (14461.4, 9.1, (4.8, 12.7))),
    (65, None, (4405.5, 32.1, (25.0, 77.2))),
)
CDC_FLU_BURDEN_URL = (
    "https://archive.cdc.gov/www_cdc_gov/flu-burden/php/data-vis/2023-2024.html"
)

# Fragaszy 2018, Flu Watch community cohort (England, 2006-2011, RT-PCR
# confirmed, EQ-5D-3L), PMID 28991409; table read in Europe PMC full text
# PMC5818341 on 2026-11-29: QALDs lost per case at ages 16-65: H1N1pdm09
# 1.74 (n=23), influenza B 2.37 (n=7); all acute respiratory illness (ARI)
# at ages 16-65: 0.34 QALD per episode.
# Judgment: the H1N1pdm09 figure (the larger sample) is the loss per averted
# case at every adult age. The study's 65+ rows (H1N1pdm09 1.75 QALD,
# influenza B 0.95, n=4 each) are too small to use.
FLU_QALD_PER_CASE = 1.74
ARI_QALD_PER_EPISODE = 0.34
FLU_QALD_URL = "https://pubmed.ncbi.nlm.nih.gov/28991409/"

# CDC adult immunization schedule notes (page dated 2025-07-02, read
# 2026-11-29): "Age 19 years or older: 1 dose any influenza vaccine
# appropriate for age and health status annually."
CDC_ADULT_SCHEDULE_URL = (
    "https://www.cdc.gov/vaccines/hcp/imz-schedules/adult-notes.html"
)

# Price of one dose. CDC adult influenza vaccine price list, 2026-27
# contracts (Adult-Influenza-Vaccine-Price-List-11-01-26.pdf, read
# 2026-11-29): standard-dose trivalent (Fluzone/Fluarix/FluLaval)
# private-sector cost $21.08 per dose.
FLU_VACCINE_DOSE_PRICE_USD = 21.08
CDC_FLU_PRICE_LIST_URL = (
    "https://www.cdc.gov/vaccines-for-children/php/awardees/"
    "current-cdc-vaccine-price-list.html"
)
# Administration. CMS Physician Fee Schedule 2026 (pfs.data.cms.gov
# "Indicators for 2026", queried 2026-11-29): CPT 90471 immunization
# administration, national non-facility total 0.66 RVU x conversion factor
# $33.4009 = $22.04. (G0008, Medicare's influenza administration code, is
# status X with no RVUs on the schedule.)
# Judgment: the Medicare fee-schedule amount stands in for the cash
# administration fee; retail pharmacy cash prices were not sourced.
FLU_VACCINE_ADMIN_PRICE_USD = round(0.66 * 33.4009, 2)
CMS_PFS_URL = "https://pfs.data.cms.gov/"
FLU_VACCINE_ANNUAL_COST = round(
    FLU_VACCINE_DOSE_PRICE_USD + FLU_VACCINE_ADMIN_PRICE_USD, 2
)

# Expected annual QALY loss from post-vaccination fever: the Cochrane excess
# fever rate (2.3% - 1.5% per vaccination, one vaccination a year) times the
# Fragaszy QALD of an adult ARI episode.
# Judgment: a post-vaccination fever costs what an average adult ARI episode
# costs (an ARI lasts longer, so this likely overstates the loss).
# Judgment: the healthy-adult excess applies at every age. The elderly review's
# is 0.9 points (1.6% -> 2.5%) against 0.8 here, so from 65 the loss is about an
# eighth too low, about a millionth of a QALY a year.
FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS = (
    (FLU_VACCINE_FEVER_VACCINATED - FLU_VACCINE_FEVER_CONTROL)
    * ARI_QALD_PER_EPISODE
    / 365.0
)
# Judgment: neither source gives an interval for these two figures (the review
# abstract reports the rates, the Flu Watch table a mean with min-max), so the
# loss is drawn with an SD of 25% of its mean. Draws are clipped at zero, which
# at four SDs leaves the mean unchanged.
FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS_SD = 0.25 * FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS

# Judgment: the planning horizon is 10 years, the window most protocol items
# use (qol_years=10); vaccination repeats every year inside it.
FLU_VACCINE_HORIZON_YEARS = 10

# QoL-guard tier for the averted-illness QoL claim. Judgment: the claim is a
# meta-analysis of placebo-controlled RCTs on an objective (lab-confirmed)
# endpoint, times a published per-case utility loss, so it takes the
# published_delta anchor; respiratory_airway is the closest existing claim
# category for a respiratory illness.
FLU_VACCINE_QOL_STUDY_QUALITY = "meta_analysis_placebo_rcts"
FLU_VACCINE_QOL_CATEGORY = "respiratory_airway"
# Mortality study-quality tier (confounding.STUDY_QUALITY_SHRINKAGE) applied
# to the derived hazard ratio in the ground-up spec.
FLU_VACCINE_MORTALITY_STUDY_QUALITY = "meta_analysis_rcts"
# Sanity range for the protocol spec (total QALY), declared here because the
# item was added after data/predeclared_ranges_v1.json was frozen.
FLU_VACCINE_SANITY_RANGE: tuple[float, float] = (-0.002, 0.03)


@dataclass(frozen=True)
class FluVaccineYear:
    """One modeled season of the horizon."""

    year: int
    age: float
    illness_per_100k: float
    deaths_per_100k: float
    qol_gain_qaly: float
    log_hazard_ratio: float
    vaccine_rr: float


@dataclass(frozen=True)
class FluVaccineParameters:
    """Constant-equivalent spec inputs for the vaccine over the horizon."""

    qol_annual: float
    observed_hr: float
    log_sd: float
    horizon_years: int
    burden_multiplier: float
    years: tuple[FluVaccineYear, ...]
    attack_rate: str = DEFAULT_FLU_ATTACK_RATE
    vaccine_rr_override: Optional[float] = None

    def payload(self) -> dict[str, Any]:
        return {
            "qol_annual": self.qol_annual,
            "observed_hr_before_shrinkage": self.observed_hr,
            "log_sd": self.log_sd,
            "horizon_years": self.horizon_years,
            "burden_multiplier": self.burden_multiplier,
            "attack_rate": self.attack_rate,
            "vaccine_rr_override": self.vaccine_rr_override,
            "qald_per_case": FLU_QALD_PER_CASE,
            "years": [
                {
                    "year": row.year,
                    "age": row.age,
                    "illness_per_100k": row.illness_per_100k,
                    "deaths_per_100k": row.deaths_per_100k,
                    "vaccine_rr": row.vaccine_rr,
                    "qol_gain_qaly": row.qol_gain_qaly,
                    "log_hazard_ratio": row.log_hazard_ratio,
                }
                for row in self.years
            ],
        }


def flu_burden_for_age(
    age: float,
) -> tuple[float, float, tuple[float, float]]:
    """CDC 2023-24 (illness, death, death UI) per 100,000 at ``age``."""
    return _age_band_row(CDC_FLU_BURDEN_2023_24_PER_100K, age)[2]


def flu_vaccine_efficacy_for_age(
    age: float,
) -> tuple[float, tuple[float, float], float]:
    """Cochrane (RR, RR 95% CI, control-arm risk) for the age's population."""
    return _age_band_row(FLU_VACCINE_EFFICACY_BY_AGE, age)[2]


def flu_vaccine_parameters(
    profile: Profile,
    *,
    horizon_years: int = FLU_VACCINE_HORIZON_YEARS,
    discount_rate: float = 0.03,
    baseline_hazard_multiplier: float = 1.0,
    burden_multiplier: float = 1.0,
    vaccine_rr: Optional[float] = None,
    qald_per_case: float = FLU_QALD_PER_CASE,
    attack_rate: str = DEFAULT_FLU_ATTACK_RATE,
) -> FluVaccineParameters:
    """Annual-vaccination QoL and mortality inputs over the horizon.

    Each season at the person's age that year: averted cases per person =
    illness rate x (1 - RR), each worth ``qald_per_case`` QALDs; averted
    deaths = flu death rate x (1 - RR), as a share of the life-table
    all-cause death rate at that age and sex, which gives that year's hazard
    ratio. The RR is that age's Cochrane figure (healthy adults below 65,
    the elderly review from 65; ``FLU_VACCINE_EFFICACY_BY_AGE``); a
    ``vaccine_rr`` given applies at every age instead (a sensitivity input,
    with the healthy-adult CI; ``FLU_VACCINE_RR`` reproduces the first form of
    this item, which used the healthy-adult RR at every age). The illness
    rate is CDC's or the trial control arm's (``attack_rate``, see
    ``FLU_ATTACK_RATES``). ``burden_multiplier`` scales the season's illness
    and deaths together (a heavier or milder season than 2023-24).

    The engine takes one constant annual QoL and one constant HR per item.
    The QoL equivalent is the discounted mean of the yearly gains. The HR
    equivalent averages the yearly log hazard ratios with the life-table
    weights ``mortality_exposure_weights`` (the QALY derivative with respect
    to a log-hazard change in each year), so the simulator's constant HR gives
    the same mortality QALYs to first order.

    Judgment: the vaccine's effect on influenza death equals its effect on
    lab-confirmed influenza (neither review has a usable death endpoint; the
    elderly review's mortality RR 1.02 rests on 4 deaths), and the CDC
    population rates, which include vaccinated people, stand in for an
    unvaccinated person's risk (this understates that risk).
    Judgment: influenza deaths are the same share of a person's all-cause death
    risk as of the population's at that age and sex. The engine applies the
    hazard ratio to the person's own hazard, so someone at twice the average
    risk of death averts twice the population's influenza deaths. The usual
    drivers of a higher risk (age, heart and lung disease, diabetes, smoking)
    raise influenza deaths too, but no source here gives their ratio, so the
    share is held constant.
    Judgment: the uncertainty (``log_sd``) comes from the death UI and the RR
    CI of the person's current age band, even where later seasons fall in the
    next band.
    """
    if horizon_years < 1:
        raise ValueError("horizon_years must be at least 1")
    if burden_multiplier < 0:
        raise ValueError("burden_multiplier must be non-negative")
    if attack_rate not in FLU_ATTACK_RATES:
        raise ValueError(
            f"flu attack_rate must be one of {FLU_ATTACK_RATES}, got {attack_rate!r}"
        )
    weights = mortality_exposure_weights(
        profile, baseline_hazard_multiplier, discount_rate
    )
    n_years = min(int(horizon_years), len(weights))
    if n_years == 0:
        # The life table ends at this age: there is no season left to value.
        return FluVaccineParameters(
            qol_annual=0.0,
            observed_hr=1.0,
            log_sd=0.0,
            horizon_years=0,
            burden_multiplier=float(burden_multiplier),
            years=(),
            attack_rate=attack_rate,
            vaccine_rr_override=None if vaccine_rr is None else float(vaccine_rr),
        )
    years: list[FluVaccineYear] = []
    for t in range(n_years):
        age = float(profile.age + t)
        illness, deaths, _ = flu_burden_for_age(age)
        banded_rr, _, control_risk = flu_vaccine_efficacy_for_age(age)
        rr = banded_rr if vaccine_rr is None else float(vaccine_rr)
        if attack_rate == "trial_control":
            illness = control_risk * 1e5
        illness *= burden_multiplier
        deaths *= burden_multiplier
        averted_share = 1.0 - rr
        qol_gain = illness / 1e5 * averted_share * qald_per_case / 365.0
        all_cause = get_mortality_rate(age, profile.sex)
        relative_reduction = min(deaths / 1e5 * averted_share / all_cause, 0.99)
        years.append(
            FluVaccineYear(
                year=t,
                age=age,
                illness_per_100k=illness,
                deaths_per_100k=deaths,
                qol_gain_qaly=qol_gain,
                log_hazard_ratio=math.log(1.0 - relative_reduction),
                vaccine_rr=rr,
            )
        )
    discounts = [_discount(row.year, discount_rate) for row in years]
    qol_annual = sum(row.qol_gain_qaly * d for row, d in zip(years, discounts)) / sum(
        discounts
    )
    window = [weights[row.year] for row in years]
    if sum(window) > 0:
        log_hr = sum(row.log_hazard_ratio * w for row, w in zip(years, window)) / sum(
            window
        )
    else:
        log_hr = sum(row.log_hazard_ratio for row in years) / len(years)
    # Relative uncertainty of the log HR: the CDC death UI of the current age
    # band (log-scale width) and the Cochrane RR CI carried to (1 - RR).
    _, _, (death_lo, death_hi) = flu_burden_for_age(profile.age)
    if vaccine_rr is None:
        current_rr, (rr_lo, rr_hi), _ = flu_vaccine_efficacy_for_age(profile.age)
    else:
        current_rr, (rr_lo, rr_hi) = float(vaccine_rr), FLU_VACCINE_RR_CI
    death_rel_sd = math.log(death_hi / death_lo) / (2 * 1.959964)
    rr_log_sd = math.log(rr_hi / rr_lo) / (2 * 1.959964)
    averted_rel_sd = current_rr * rr_log_sd / max(1.0 - current_rr, 1e-9)
    rel_sd = math.hypot(death_rel_sd, averted_rel_sd)
    return FluVaccineParameters(
        qol_annual=qol_annual,
        observed_hr=math.exp(log_hr),
        log_sd=abs(log_hr) * rel_sd,
        horizon_years=n_years,
        burden_multiplier=float(burden_multiplier),
        years=tuple(years),
        attack_rate=attack_rate,
        vaccine_rr_override=None if vaccine_rr is None else float(vaccine_rr),
    )


# =============================================================================
# Home blood-pressure cuff with a yearly check
# =============================================================================

# NCHS Data Brief 511 (https://www.cdc.gov/nchs/products/databriefs/db511.htm),
# "Data table for Figure 2", read 2026-11-29: hypertension awareness among
# adults with hypertension (told by a doctor or other health professional),
# NHANES August 2021-August 2023. All adults 59.2% (56.4-61.9).
# Men: 18-39 23.3%, 40-59 55.1%, 60+ 72.8%.
# Women: 18-39 34.6%, 40-59 58.5%, 60+ 74.5%.
NCHS_DB511_HYPERTENSION_AWARENESS: dict[
    str, tuple[tuple[int, Optional[int], float], ...]
] = {
    "male": ((18, 39, 0.233), (40, 59, 0.551), (60, None, 0.728)),
    "female": ((18, 39, 0.346), (40, 59, 0.585), (60, None, 0.745)),
}

# Ettehad 2016 Lancet, PMID 26724178 (efetch abstract read 2026-11-29): per 10
# mm Hg SBP reduction, all-cause mortality RR 0.87 (0.84-0.91); 123 studies,
# 613,815 participants.
BP_ALL_CAUSE_RR_PER_10_MMHG = 0.87
BP_ALL_CAUSE_RR_PER_10_MMHG_CI = (0.84, 0.91)
# BPLTTC 2021 Lancet, PMID 33933205 (abstract and PMC8102467 full text read
# 2026-11-29): mean achieved SBP difference between randomised groups,
# excluding the first 12 months, 6.3 mm Hg (6.1-6.4); MACE HR per 5 mm Hg
# 0.91 (0.89-0.94) in people without previous CVD.
BP_TREATMENT_SBP_REDUCTION_MMHG = 6.3
BP_TREATMENT_MACE_HR_PER_5_MMHG_NO_CVD = 0.91
# USPSTF 2021 (Grade A): screen adults 18+ without known hypertension;
# annual screening at 40+; confirm with measurements outside the clinic
# before starting treatment.
USPSTF_HYPERTENSION_URL = (
    "https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/"
    "hypertension-in-adults-screening"
)

# Judgment: a cuff check detects hypertension that would otherwise go
# undetected for 2 years (the lead time); after that the person would have
# been diagnosed anyway, so the treatment effect runs for those 2 years only.
BP_CUFF_LEAD_TIME_YEARS = 2.0
# Judgment: the cuff costs about $40 once (a validated upper-arm cuff); the
# price was not checked at a retailer. It is spread over the lead time.
BP_CUFF_PRICE_USD = 40.0
BP_CUFF_MORTALITY_STUDY_QUALITY = "meta_analysis_rcts"
BP_CUFF_SANITY_RANGE: tuple[float, float] = (-0.001, 0.02)


def bp_treatment_hazard_ratio(
    sbp_reduction_mmhg: float = BP_TREATMENT_SBP_REDUCTION_MMHG,
) -> float:
    """All-cause HR for an SBP reduction, log-linear in Ettehad's per-10 RR."""
    return math.exp(math.log(BP_ALL_CAUSE_RR_PER_10_MMHG) * sbp_reduction_mmhg / 10.0)


def bp_treatment_log_sd(
    sbp_reduction_mmhg: float = BP_TREATMENT_SBP_REDUCTION_MMHG,
) -> float:
    """SD of the treatment log HR from Ettehad's CI, scaled like the mean."""
    low, high = BP_ALL_CAUSE_RR_PER_10_MMHG_CI
    return math.log(high / low) / (2 * 1.959964) * sbp_reduction_mmhg / 10.0


def hypertension_awareness(age: float, sex: str) -> float:
    """NCHS 511 share of hypertensive adults aware of it, by age and sex."""
    return _age_band_row(NCHS_DB511_HYPERTENSION_AWARENESS[sex], age)[2]


@dataclass(frozen=True)
class BpCuffParameters:
    """Detection chain for the cuff check, from the resolved BP input."""

    applies: bool
    reason: str
    p_undetected_hypertension: float
    treatment_uptake: float
    treatment_hr: float
    treatment_log_sd: float
    effective_exponent: float
    observed_hr: float
    log_sd: float
    awareness: Optional[float]
    treated_share: Optional[float]

    def payload(self) -> dict[str, Any]:
        return {
            "applies": self.applies,
            "reason": self.reason,
            "p_undetected_hypertension": self.p_undetected_hypertension,
            "treatment_uptake": self.treatment_uptake,
            "treatment_hr": self.treatment_hr,
            "treatment_sbp_reduction_mmhg": BP_TREATMENT_SBP_REDUCTION_MMHG,
            "effective_exponent": self.effective_exponent,
            "observed_hr_before_shrinkage": self.observed_hr,
            "log_sd": self.log_sd,
            "awareness": self.awareness,
            "treated_share": self.treated_share,
            "lead_time_years": BP_CUFF_LEAD_TIME_YEARS,
        }


# Settled statuses (``resolve_hypertension_input``): nothing is missing, and a
# cuff cannot find what is not already known. The two others, "unknown" and
# "declared_probability", still need input.
BP_STATUSES_HYPERTENSIVE = (
    "declared_hypertensive",
    "treated_hypertensive",
    "measured_hypertensive",
)
BP_STATUSES_KNOWN = (
    *BP_STATUSES_HYPERTENSIVE,
    "declared_normotensive",
    "measured_normotensive",
)


def bp_cuff_parameters(
    hypertension: Mapping[str, Any],
    age: float,
    sex: str,
    treated_share: float,
) -> BpCuffParameters:
    """Value chain for a home cuff from the resolved hypertension input.

    ``hypertension`` is ``baseline["profile_inputs"]["hypertension"]``
    (``resolve_hypertension_input``). When the status is already known
    (declared, treated or measured), the cuff detects nothing new and the item
    does not apply. Otherwise

        P(undetected hypertension) x P(treated | detected)

    is the chance the check leads to treatment that would not otherwise
    happen within the lead time, and the treatment HR is raised to that power
    (the expectation of the log HR over "treated" and "not").

    P(undetected) is P(hypertensive and unaware) under the prior: with the
    NCHS 511 prevalence p and awareness a, p (1 - a); when the prior is
    conditioned on taking no BP medication (treated share t), the treated are
    a subset of the aware, so it is p (1 - a) / (1 - p t). A declared
    probability q stands in for p.
    Judgment: a person whose status the model does not know is as likely to
    be unaware as the NCHS population of the same age and sex.
    Judgment: a newly detected person starts treatment at the rate aware
    hypertensive adults of that age and sex are treated (t / a, NCHS 511).
    """
    status = str(hypertension.get("status"))
    awareness = hypertension_awareness(age, sex)
    uptake = min(max(float(treated_share) / awareness, 0.0), 1.0)
    treatment_hr = bp_treatment_hazard_ratio()
    treatment_log_sd = bp_treatment_log_sd()
    if status in BP_STATUSES_KNOWN:
        return BpCuffParameters(
            applies=False,
            reason=f"hypertension status already known ({status})",
            p_undetected_hypertension=0.0,
            treatment_uptake=uptake,
            treatment_hr=treatment_hr,
            treatment_log_sd=treatment_log_sd,
            effective_exponent=0.0,
            observed_hr=1.0,
            log_sd=0.0,
            awareness=awareness,
            treated_share=float(treated_share),
        )
    probability = hypertension.get("probability")
    if probability is None:
        return BpCuffParameters(
            applies=False,
            reason="hypertension status unknown and no prior probability "
            "(unknown_hypertension='assume_false')",
            p_undetected_hypertension=0.0,
            treatment_uptake=uptake,
            treatment_hr=treatment_hr,
            treatment_log_sd=treatment_log_sd,
            effective_exponent=0.0,
            observed_hr=1.0,
            log_sd=0.0,
            awareness=awareness,
            treated_share=float(treated_share),
        )
    prior = hypertension.get("prior") or {}
    if status == "unknown" and prior.get("conditioned_on") is not None:
        p_pop = float(prior["population_probability"])
        t = float(prior["treated_share"])
        p_undetected = p_pop * (1.0 - awareness) / (1.0 - p_pop * t)
    else:
        p_undetected = float(probability) * (1.0 - awareness)
    p_undetected = min(max(p_undetected, 0.0), 1.0)
    exponent = p_undetected * uptake
    return BpCuffParameters(
        applies=True,
        reason=f"hypertension status {status}",
        p_undetected_hypertension=p_undetected,
        treatment_uptake=uptake,
        treatment_hr=treatment_hr,
        treatment_log_sd=treatment_log_sd,
        effective_exponent=exponent,
        observed_hr=math.exp(math.log(treatment_hr) * exponent),
        log_sd=treatment_log_sd * exponent,
        awareness=awareness,
        treated_share=float(treated_share),
    )


def one_time_cost_as_annual(price: float, years: float, rate: float = 0.03) -> float:
    """Annual cost whose discounted sum over ``years`` equals a one-time price.

    The ground-up path charges ``annual_cost x discount_factor(qol_years)``,
    so this makes a purchase made once cost its price over the item window.
    """
    whole = int(math.floor(years))
    factor = sum(_discount(t, rate) for t in range(whole))
    remainder = years - whole
    if remainder:
        factor += remainder * _discount(whole, rate)
    if factor <= 0:
        raise ValueError("years must be positive")
    return float(price) / factor


BP_CUFF_ANNUAL_COST = round(
    one_time_cost_as_annual(BP_CUFF_PRICE_USD, BP_CUFF_LEAD_TIME_YEARS), 2
)


# =============================================================================
# Stop drinking alcohol
# =============================================================================

# Zhao 2023, JAMA Netw Open 6:e236185, PMID 37000449: all-cause mortality by
# mean daily intake vs lifetime nondrinkers, fully adjusted model (107
# cohorts). The bands and point RRs are profile.ALCOHOL_ALL_CAUSE_MORTALITY_RR
# (wave A4). The 95% CIs below were read in the Europe PMC full text
# (PMC10066463, Results and Table 2, all studies, fully adjusted) on
# 2026-11-29: occasional (>0-<1.3 g/day) 0.96 (0.86-1.06); low volume
# (1.3-<25) 0.93 (0.85-1.01); medium (25-<45) 1.05 (0.96-1.14); high
# (45-<65) 1.19 (1.07-1.32); higher (>=65) 1.35 (1.23-1.47). Each row is
# (lower bound in g/day, (CI low, CI high)), matching the RR table's bands.
ALCOHOL_ALL_CAUSE_MORTALITY_RR_CI: tuple[tuple[float, tuple[float, float]], ...] = (
    (0.0, (0.86, 1.06)),
    (1.3, (0.85, 1.01)),
    (25.0, (0.96, 1.14)),
    (45.0, (1.07, 1.32)),
    (65.0, (1.23, 1.47)),
)
ALCOHOL_MORTALITY_URL = "https://pubmed.ncbi.nlm.nih.gov/37000449/"
# Kolla 2018, Sleep Med Rev 42:59-67, PMID 30017492 (efetch abstract read
# 2026-11-29): meta-analysis of 14 RCTs (n=422) of alcohol before sleep: AHI
# rose 2.33/h (1.41-3.25) overall and 7.10/h (3.59-10.61) in people with an
# OSA diagnosis; mean SpO2 fell 0.60 points (0.49-0.72) and nadir SpO2 1.25
# points (0.50-2.00).
ALCOHOL_AHI_INCREASE = 2.33
ALCOHOL_AHI_INCREASE_OSA = 7.10
ALCOHOL_MEAN_SPO2_DROP = 0.60
ALCOHOL_NADIR_SPO2_DROP = 1.25
ALCOHOL_SLEEP_APNEA_URL = "https://pubmed.ncbi.nlm.nih.gov/30017492/"
# Kolla 2018 full text (author manuscript PMC8520474, read via NCBI PMC efetch
# 2026-11-29), on the trial doses: at 70 kg body weight and 14 g per standard
# drink the trials gave 1.5 to 6 drinks a night, most of them 2 to 3; in g/kg,
# "from 0.325 g/kg to 1.2 g/kg with a median dose of 0.5 g/kg". The median
# trial night is therefore 0.5 g/kg x 70 kg / 14 g = 2.5 standard drinks, and
# the largest about 6.
ALCOHOL_TRIAL_MEDIAN_DOSE_G_PER_KG = 0.5
ALCOHOL_TRIAL_REFERENCE_WEIGHT_KG = 70.0
ALCOHOL_TRIAL_DRINKS_PER_NIGHT = (
    ALCOHOL_TRIAL_MEDIAN_DOSE_G_PER_KG
    * ALCOHOL_TRIAL_REFERENCE_WEIGHT_KG
    / STANDARD_DRINK_GRAMS_ETHANOL
)
ALCOHOL_TRIAL_MAX_DRINKS_PER_NIGHT = 6.0
ALCOHOL_SLEEP_APNEA_FULL_TEXT_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8520474/"

# How the breathing leg of stopping alcohol is computed (ProtocolContext
# field ``alcohol_breathing``).
#   "dose_scaled" (default): the Kolla overall effect (AHI +2.33/h, SpO2) per
#       median trial dose, scaled to the person's weekly intake, evaluated on
#       the engine's study-burden curve with its jump at REI 5 removed.
#   "off": no breathing leg (mortality only).
#   "per_drink_night": the first form of this item, kept for comparison. Each
#       drink is a separate night carrying the full trial effect, with the OSA
#       subgroup effect (7.10/h) at REI >= 5, evaluated on the engine curve
#       as it is. Near REI 5 its value is driven by the engine's step, not by
#       the evidence (red-team review of unit B2, 2026-11-29).
AlcoholBreathingMode = Literal["dose_scaled", "off", "per_drink_night"]
ALCOHOL_BREATHING_MODES: tuple[str, ...] = ("dose_scaled", "off", "per_drink_night")
DEFAULT_ALCOHOL_BREATHING_MODE: AlcoholBreathingMode = "dose_scaled"

# "per_drink_night" only. Judgment: the OSA subgroup effect applies at a study
# REI >= 5 events/h (the usual diagnostic threshold), the overall effect below
# it.
ALCOHOL_OSA_REI_THRESHOLD = 5.0
# "per_drink_night" only. Judgment: each drink is on a separate night, up to
# every night (7 a week), and a drinking night carries the full trial effect
# (the Kolla trials dosed alcohol on the study night), a dry night none.
ALCOHOL_MAX_DRINKING_NIGHTS = 7.0
# The REI at which sleep._study_breathing_burden steps from 0.10 x REI/5 to
# 0.25 + ... (a diagnostic-category jump). "dose_scaled" integrates the
# engine curve's slope across it and leaves the jump out.
ENGINE_STUDY_REI_STEP = 5.0

# Judgment: stopping returns all-cause risk to the lifetime-nondrinker level
# of Zhao's comparison (former drinkers carried higher risk there, read as
# sick-quitter confounding, not a harm of stopping). Bands whose RR is below
# 1 are floored at no change, as in profile.alcohol_intake_modifier.
ALCOHOL_MORTALITY_STUDY_QUALITY = "cohort_meta_analysis"
# Judgment: a 10-year window, as most protocol items use; the item costs $0
# (money no longer spent on alcohol is not counted, and neither is any
# enjoyment given up).
ALCOHOL_STOP_YEARS = 10.0
ALCOHOL_STOP_SANITY_RANGE: tuple[float, float] = (-0.001, 0.3)
# QoL-guard tier for the breathing relief. Judgment: a meta-analysis of RCTs
# on an objective endpoint (AHI, SpO2); respiratory_airway is the existing
# claim category for breathing during sleep.
ALCOHOL_SLEEP_QOL_STUDY_QUALITY = "meta_analysis_placebo_rcts"
ALCOHOL_SLEEP_QOL_CATEGORY = "respiratory_airway"


def _alcohol_band(rows: Sequence[tuple[float, Any]], grams_per_day: float) -> Any:
    chosen = rows[0][1]
    for lower, value in rows:
        if grams_per_day >= lower:
            chosen = value
    return chosen


def alcohol_excess_rr(drinks_per_week: float) -> float:
    """Zhao RR at this intake, floored at 1 (no excess below the floor)."""
    return max(alcohol_mortality_rr(alcohol_grams_per_day(drinks_per_week)), 1.0)


def alcohol_change_hazard_ratio(
    drinks_per_week: float, target_drinks_per_week: float = 0.0
) -> float:
    """All-cause HR of moving from the current intake to the target intake.

    ``RR(target) / RR(current)`` with each RR floored at 1, so stopping (the
    default target 0) gives ``1 / RR(current)``, a cut within the floored
    bands gives 1, and the HR never exceeds 1 for a cut.
    """
    if target_drinks_per_week > drinks_per_week:
        raise ValueError("target intake must not exceed current intake")
    return alcohol_excess_rr(target_drinks_per_week) / alcohol_excess_rr(
        drinks_per_week
    )


def alcohol_change_log_sd(drinks_per_week: float) -> float:
    """SD of the log RR of the current band from Zhao's 95% CI (0 if floored)."""
    if alcohol_excess_rr(drinks_per_week) <= 1.0:
        return 0.0
    grams = alcohol_grams_per_day(drinks_per_week)
    low, high = _alcohol_band(ALCOHOL_ALL_CAUSE_MORTALITY_RR_CI, grams)
    return math.log(high / low) / (2 * 1.959964)


def alcohol_band_label(drinks_per_week: float) -> str:
    """Zhao band of this intake, as "<low>-<high> g/day" or "<low>+ g/day"."""
    grams = alcohol_grams_per_day(drinks_per_week)
    if grams <= 0:
        return "none"
    lowers = [lower for lower, _ in ALCOHOL_ALL_CAUSE_MORTALITY_RR]
    index = max(i for i, lower in enumerate(lowers) if grams >= lower)
    if index + 1 < len(lowers):
        return f"{lowers[index]:g}-{lowers[index + 1]:g} g/day"
    return f"{lowers[index]:g}+ g/day"


def alcohol_drinking_night_share(drinks_per_week: float) -> float:
    """Share of nights with alcohol at this intake ("per_drink_night" only)."""
    return min(max(float(drinks_per_week), 0.0), ALCOHOL_MAX_DRINKING_NIGHTS) / 7.0


def alcohol_trial_dose_exposure(drinks_per_week: float) -> float:
    """Mean nightly alcohol exposure in median Kolla trial doses.

    Judgment: the breathing effect is linear in the dose, so a night with d
    drinks carries d / 2.5 of the trial effect, and the weekly mean is
    drinks_per_week / (7 x 2.5) whatever the drinks per occasion are.
    Judgment: the dose is not extrapolated past the trials' largest night
    (about 6 drinks), so the exposure stops rising at 6 drinks every night
    (42 a week).
    """
    drinks = min(
        max(float(drinks_per_week), 0.0), 7.0 * ALCOHOL_TRIAL_MAX_DRINKS_PER_NIGHT
    )
    return drinks / 7.0 / ALCOHOL_TRIAL_DRINKS_PER_NIGHT


def _study_without_alcohol(
    study: SleepStudyResult, exposure: float, ahi_increase: float
) -> SleepStudyResult:
    """The study with ``exposure`` trial-effect units of alcohol removed."""
    return replace(
        study,
        rei=max(study.rei - exposure * ahi_increase, 0.0),
        mean_spo2=None
        if study.mean_spo2 is None
        else min(study.mean_spo2 + exposure * ALCOHOL_MEAN_SPO2_DROP, 100.0),
        nadir_spo2=None
        if study.nadir_spo2 is None
        else min(study.nadir_spo2 + exposure * ALCOHOL_NADIR_SPO2_DROP, 100.0),
    )


def step_free_study_burden_drop(
    with_alcohol: SleepStudyResult, without_alcohol: SleepStudyResult
) -> float:
    """Study-burden drop between two studies, without the engine's REI-5 jump.

    ``sleep._study_breathing_burden`` jumps at REI 5. When the REI path from
    ``with_alcohol`` down to ``without_alcohol`` crosses 5, the drop is split
    there: the part at or above 5 (with-alcohol SpO2), then the part from just
    below 5 down; the jump itself is left out. Otherwise it is the plain
    difference. The drop is continuous in both REIs and in the SpO2 values.
    """
    high = with_alcohol.rei
    low = without_alcohol.rei
    if low < ENGINE_STUDY_REI_STEP <= high:
        at_step = replace(with_alcohol, rei=ENGINE_STUDY_REI_STEP)
        below_step = replace(
            with_alcohol, rei=math.nextafter(ENGINE_STUDY_REI_STEP, 0.0)
        )
        return (
            _study_breathing_burden(with_alcohol)
            - _study_breathing_burden(at_step)
            + _study_breathing_burden(below_step)
            - _study_breathing_burden(without_alcohol)
        )
    return _study_breathing_burden(with_alcohol) - _study_breathing_burden(
        without_alcohol
    )


def _relief_from_counterfactual_study(
    study_burden: float, study_burden_without: float, breathing_burden: float
) -> float:
    """Relief when the study burden falls from ``study_burden`` to ``..._without``."""
    b = float(breathing_burden)
    wearable = max(4.0 * b - 3.0 * study_burden, 0.0) if study_burden >= b else b
    b_without = max(wearable, 0.25 * wearable + 0.75 * study_burden_without)
    return min(max(1.0 - b_without / b, 0.0), 1.0)


def alcohol_breathing_relief(
    study: Optional[SleepStudyResult],
    breathing_burden: float,
    drinks_per_week: float,
    target_drinks_per_week: float = 0.0,
    *,
    mode: str = DEFAULT_ALCOHOL_BREATHING_MODE,
) -> float:
    """Fraction of the modeled breathing burden that the change removes.

    The home study's REI and SpO2 are read as averages over the person's usual
    mix of drinking and dry nights. Removing the Kolla effect for the alcohol
    that stops gives the study as it would read after the change. The model
    blends the study into the wearable burden w as ``max(w, 0.25 w + 0.75 s)``
    (``sleep.apply_sleep_study``); w is recovered from the blended burden b:
    ``4 b - 3 s`` when the study branch is the larger one (``s >= b``), else b
    itself. Without a study there is nothing to adjust and the relief is 0.

    ``mode`` is one of ``ALCOHOL_BREATHING_MODES`` (see there).
    """
    if mode not in ALCOHOL_BREATHING_MODES:
        raise ValueError(
            f"alcohol_breathing must be one of {ALCOHOL_BREATHING_MODES}, got {mode!r}"
        )
    if mode == "off" or study is None or breathing_burden <= 0:
        return 0.0
    s_with = _study_breathing_burden(study)
    if mode == "per_drink_night":
        share = alcohol_drinking_night_share(drinks_per_week) - (
            alcohol_drinking_night_share(target_drinks_per_week)
        )
        if share <= 0:
            return 0.0
        ahi_increase = (
            ALCOHOL_AHI_INCREASE_OSA
            if study.rei >= ALCOHOL_OSA_REI_THRESHOLD
            else ALCOHOL_AHI_INCREASE
        )
        s_without = _study_breathing_burden(
            _study_without_alcohol(study, share, ahi_increase)
        )
        return _relief_from_counterfactual_study(s_with, s_without, breathing_burden)
    exposure = alcohol_trial_dose_exposure(drinks_per_week) - (
        alcohol_trial_dose_exposure(target_drinks_per_week)
    )
    if exposure <= 0:
        return 0.0
    # Judgment: the overall Kolla effect at every REI. The OSA-subgroup effect
    # (7.10/h, two small trials in diagnosed OSA) is not used, so the effect
    # does not jump at the diagnostic threshold; this understates the relief
    # for a drinker with moderate or severe OSA.
    drop = step_free_study_burden_drop(
        study, _study_without_alcohol(study, exposure, ALCOHOL_AHI_INCREASE)
    )
    return _relief_from_counterfactual_study(
        s_with, max(s_with - drop, 0.0), breathing_burden
    )
