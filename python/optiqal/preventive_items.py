"""Preventive catalog items: the annual influenza vaccine.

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
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .lifecycle import get_mortality_rate
from .profile import Profile
from .sleep_overlap import mortality_exposure_weights

FLU_VACCINE_ID = "influenza_vaccine_annual"

PREVENTIVE_ITEM_IDS = (FLU_VACCINE_ID,)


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
# case at every adult age; the study has no age-65+ split for adults.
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


@dataclass(frozen=True)
class FluVaccineParameters:
    """Constant-equivalent spec inputs for the vaccine over the horizon."""

    qol_annual: float
    observed_hr: float
    log_sd: float
    horizon_years: int
    burden_multiplier: float
    years: tuple[FluVaccineYear, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "qol_annual": self.qol_annual,
            "observed_hr_before_shrinkage": self.observed_hr,
            "log_sd": self.log_sd,
            "horizon_years": self.horizon_years,
            "burden_multiplier": self.burden_multiplier,
            "vaccine_rr": FLU_VACCINE_RR,
            "qald_per_case": FLU_QALD_PER_CASE,
            "years": [
                {
                    "year": row.year,
                    "age": row.age,
                    "illness_per_100k": row.illness_per_100k,
                    "deaths_per_100k": row.deaths_per_100k,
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


def flu_vaccine_parameters(
    profile: Profile,
    *,
    horizon_years: int = FLU_VACCINE_HORIZON_YEARS,
    discount_rate: float = 0.03,
    baseline_hazard_multiplier: float = 1.0,
    burden_multiplier: float = 1.0,
    vaccine_rr: float = FLU_VACCINE_RR,
    qald_per_case: float = FLU_QALD_PER_CASE,
) -> FluVaccineParameters:
    """Annual-vaccination QoL and mortality inputs over the horizon.

    Each season at the person's age that year: averted cases per person =
    illness rate x (1 - RR), each worth ``qald_per_case`` QALDs; averted
    deaths = flu death rate x (1 - RR), as a share of the life-table
    all-cause death rate at that age and sex, which gives that year's hazard
    ratio. ``burden_multiplier`` scales the season's illness and deaths
    together (a heavier or milder season than 2023-24).

    The engine takes one constant annual QoL and one constant HR per item.
    The QoL equivalent is the discounted mean of the yearly gains. The HR
    equivalent averages the yearly log hazard ratios with the life-table
    weights ``mortality_exposure_weights`` (the QALY derivative with respect
    to a log-hazard change in each year), so the simulator's constant HR gives
    the same mortality QALYs to first order.

    Judgment: the vaccine's effect on influenza death equals its effect on
    lab-confirmed influenza (the Cochrane review has no death endpoint), and
    the CDC population rates, which include vaccinated people, stand in for
    an unvaccinated person's risk (this understates that risk).
    """
    if horizon_years < 1:
        raise ValueError("horizon_years must be at least 1")
    if burden_multiplier < 0:
        raise ValueError("burden_multiplier must be non-negative")
    weights = mortality_exposure_weights(
        profile, baseline_hazard_multiplier, discount_rate
    )
    n_years = min(int(horizon_years), len(weights))
    averted_share = 1.0 - float(vaccine_rr)
    years: list[FluVaccineYear] = []
    for t in range(n_years):
        age = float(profile.age + t)
        illness, deaths, _ = flu_burden_for_age(age)
        illness *= burden_multiplier
        deaths *= burden_multiplier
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
    death_rel_sd = math.log(death_hi / death_lo) / (2 * 1.959964)
    rr_log_sd = math.log(FLU_VACCINE_RR_CI[1] / FLU_VACCINE_RR_CI[0]) / (2 * 1.959964)
    averted_rel_sd = float(vaccine_rr) * rr_log_sd / max(averted_share, 1e-9)
    rel_sd = math.hypot(death_rel_sd, averted_rel_sd)
    return FluVaccineParameters(
        qol_annual=qol_annual,
        observed_hr=math.exp(log_hr),
        log_sd=abs(log_hr) * rel_sd,
        horizon_years=n_years,
        burden_multiplier=float(burden_multiplier),
        years=tuple(years),
    )
