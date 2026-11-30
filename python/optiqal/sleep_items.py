"""Sleep items whose evidence is a change in measured sleep metrics.

The trials behind these items report minutes of wake after sleep onset, sleep
latency or hours of sleep, not relief fractions. Each item here turns those
sourced changes into the engine's ``sleep_component_relief`` at runtime: it
applies the change to the person's own baseline sleep metrics and asks the
engine's burden functions (``optiqal.sleep``) how much of each component's
burden goes away (``counterfactual_component_relief``). Nothing personal is
stored here; the baseline metrics come from ``load_baseline`` at runtime.

The evidence guard, transport prior, overlap rules and mortality pathway then
treat the fractions exactly like any other item's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional

from .sleep import (
    DEFAULT_DURATION_BURDEN_MODE,
    DEFAULT_DURATION_THRESHOLD_PRIOR,
    SleepMetrics,
    counterfactual_component_relief,
)
from .sleep_baseline import duration_for_construct, duration_sd_for_construct

CBT_I_ID = "cbt_i_course"

# SleepMetrics fields the baseline exposes for counterfactuals, in order.
SLEEP_METRIC_FIELDS = (
    "duration_hours",
    "duration_sd_hours",
    "recovery_score",
    "sleep_quality_score",
    "waso_min",
    "routine_score",
    "social_jetlag_min",
    "latency_min",
    "spo2",
    "snore_pct",
    "sleep_debt_min",
    "airway_response_signal",
)


@dataclass(frozen=True)
class SleepItemEffect:
    """What one metric-change item contributes, computed at runtime."""

    relief: dict[str, float]
    needs_input: tuple[str, ...] = ()
    model_details: dict[str, Any] = field(default_factory=dict)
    annual_cost: Optional[float] = None


def sleep_metrics_inputs_payload(
    metrics: SleepMetrics,
    *,
    measured_hours: Optional[float],
    measured_sd_h: Optional[float],
    duration_construct: str,
    offset_mode: str,
    duration_burden_mode: str,
    duration_threshold_prior: str,
) -> dict[str, Any]:
    """The exact inputs behind the baseline sleep burden, for counterfactuals.

    ``measured_hours`` and ``measured_sd_h`` are the device-scale habitual
    duration and its SD before the construct mapping, so an effect measured
    by actigraphy or PSG can be added on the scale it was measured on.
    """
    return {
        "metrics": {name: getattr(metrics, name) for name in SLEEP_METRIC_FIELDS},
        "measured_hours": measured_hours,
        "measured_sd_h": measured_sd_h,
        "duration_construct": duration_construct,
        "offset_mode": offset_mode,
        "duration_burden_mode": duration_burden_mode,
        "duration_threshold_prior": duration_threshold_prior,
    }


def metrics_from_inputs(inputs: Mapping[str, Any]) -> SleepMetrics:
    raw = inputs.get("metrics") or {}
    return SleepMetrics(**{name: raw.get(name) for name in SLEEP_METRIC_FIELDS})


def _burden_switches(inputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "duration_burden_mode": inputs.get(
            "duration_burden_mode", DEFAULT_DURATION_BURDEN_MODE
        ),
        "duration_threshold_prior": inputs.get(
            "duration_threshold_prior", DEFAULT_DURATION_THRESHOLD_PRIOR
        ),
    }


def _shift_minutes(value: Optional[float], delta_min: float) -> Optional[float]:
    if value is None:
        return None
    return max(0.0, float(value) + float(delta_min))


def metrics_with_measured_duration_change(
    inputs: Mapping[str, Any], delta_measured_h: float
) -> SleepMetrics:
    """Baseline metrics with habitual duration changed on the measured scale.

    The new measured duration goes through the same construct mapping the
    baseline used (``duration_for_construct`` / ``duration_sd_for_construct``),
    so on the calibrated self-report scale the change follows the
    duration-dependent offset rather than adding hour for hour.
    """
    metrics = metrics_from_inputs(inputs)
    measured = inputs.get("measured_hours")
    if measured is None:
        return metrics
    new_measured = float(measured) + float(delta_measured_h)
    construct = str(inputs["duration_construct"])
    offset_mode = str(inputs["offset_mode"])
    measured_sd = inputs.get("measured_sd_h")
    return replace(
        metrics,
        duration_hours=duration_for_construct(new_measured, construct, offset_mode),
        duration_sd_hours=(
            metrics.duration_sd_hours
            if measured_sd is None
            else duration_sd_for_construct(
                new_measured, float(measured_sd), construct, offset_mode
            )
        ),
    )


# --- CBT-I -------------------------------------------------------------------
#
# Representation: one item, a therapist-led multicomponent CBT-I course. The
# effect inputs are Trauer 2015's pooled face-to-face trials, so the item is
# the face-to-face course they measured; digital CBT-I's evidence (Stokes
# 2022, PMID 36216367) reports mapped EQ-5D QALYs, a different outcome scale,
# from a trial co-authored by the app's maker, and is not pooled with it here.
#
# Trauer JM et al., Ann Intern Med 2015;163:191-204, PMID 26054060: 20 RCTs,
# 1162 adults with chronic insomnia, face-to-face multicomponent CBT-I vs
# inactive comparators, sleep-diary outcomes at posttreatment. Sleep onset
# latency -19.03 min (95% CI -14.12 to -23.93), wake after sleep onset
# -26.00 min (-15.48 to -36.52), total sleep time +7.61 min (-0.51 to 15.74,
# not significant), sleep efficiency +9.91%.
CBT_I_WASO_DELTA_MIN = -26.00
CBT_I_LATENCY_DELTA_MIN = -19.03
# Not applied: the interval includes zero, so duration relief is not
# credited ("duration only as the evidence supports").
CBT_I_TST_DELTA_MIN = 7.61
CBT_I_TST_DELTA_CI_MIN = (-0.51, 15.74)
# Quality and daytime are not credited either: the engine's burdens for them
# are the Eight Sleep quality score and the WHOOP recovery score, and no
# CBT-I trial reports an effect on either device score.
CBT_I_COMPONENTS = ("continuity",)

# Durability. van der Zweerde T et al., Sleep Med Rev 2019;48:101208, PMID
# 31491656: 30 RCTs vs non-active controls; insomnia-severity Hedges g 0.64
# at 3 months, 0.40 at 6 months, 0.25 at 12 months; "effects decline over
# time" and "last up to a year after therapy". The effect window is the
# 12 months the follow-ups cover; nothing after 12 months is credited.
# Judgment: the posttreatment (Trauer) effect is held for the whole year,
# which overstates the within-year decline the follow-ups show, while
# crediting nothing after a year understates the g = 0.25 still present at
# 12 months. Listed for Max's ruling.
CBT_I_QOL_YEARS = 1.0

# Price: CMS Physician Fee Schedule 2026, national non-facility payment
# (PFS look-up API, retrieved 2026-11-29): CPT 90791 psychiatric diagnostic
# evaluation 5.19 RVU x conversion factor 33.4009 = $173.35; CPT 90834
# psychotherapy 45 minutes 3.41 RVU x 33.5675 = $114.47.
CMS_PFS_2026_CPT_90791_USD = 173.35
CMS_PFS_2026_CPT_90834_USD = 114.47
# Four treatment sessions, the CBT-I course length in Sweetman 2019 (Sleep
# 2019;42:zsz178, PMID 31403168: "four sessions of CBT-i").
# Judgment: billing the course as one 90791 intake plus four 90834 sessions.
# Medicare rates understate cash-pay rates; the price is a floor.
CBT_I_TREATMENT_SESSIONS = 4
CBT_I_COURSE_PRICE_USD = round(
    CMS_PFS_2026_CPT_90791_USD + CBT_I_TREATMENT_SESSIONS * CMS_PFS_2026_CPT_90834_USD,
    2,
)

CBT_I_SOURCES = (
    "https://pubmed.ncbi.nlm.nih.gov/27136449/",  # ACP guideline: CBT-I first line
    "https://pubmed.ncbi.nlm.nih.gov/33164742/",  # AASM: multicomponent CBT-I, strong
    "https://pubmed.ncbi.nlm.nih.gov/26054060/",  # effect inputs
    "https://pubmed.ncbi.nlm.nih.gov/31491656/",  # durability
    "https://pubmed.ncbi.nlm.nih.gov/31403168/",  # four-session course; COMISA
    "https://pubmed.ncbi.nlm.nih.gov/36216367/",  # digital CBT-I QALYs (not pooled)
    "https://www.healthcare.gov/coverage/mental-health-substance-abuse-coverage/",
)


def cbt_i_effect(inputs: Mapping[str, Any]) -> SleepItemEffect:
    """CBT-I relief on this person's baseline, or ``needs_input``."""
    metrics = metrics_from_inputs(inputs)
    if metrics.waso_min is None and metrics.latency_min is None:
        return SleepItemEffect(
            relief={},
            needs_input=("sleep_continuity_metrics",),
            model_details={
                "missing": "WASO and sleep latency are both missing from the "
                "90-day sleep window, so the continuity burden CBT-I acts on "
                "cannot be computed."
            },
        )
    counterfactual = replace(
        metrics,
        waso_min=_shift_minutes(metrics.waso_min, CBT_I_WASO_DELTA_MIN),
        latency_min=_shift_minutes(metrics.latency_min, CBT_I_LATENCY_DELTA_MIN),
    )
    relief = counterfactual_component_relief(
        metrics, counterfactual, CBT_I_COMPONENTS, **_burden_switches(inputs)
    )
    return SleepItemEffect(
        relief=relief,
        model_details={
            "waso_delta_min": CBT_I_WASO_DELTA_MIN,
            "latency_delta_min": CBT_I_LATENCY_DELTA_MIN,
            "tst_delta_min_not_credited": CBT_I_TST_DELTA_MIN,
            "tst_delta_ci_min": list(CBT_I_TST_DELTA_CI_MIN),
            "components_not_credited": {
                "duration": "Pooled TST change is not significant (CI includes 0).",
                "quality": "No CBT-I effect on the Eight Sleep quality score is published.",
                "daytime": "No CBT-I effect on the WHOOP recovery score is published.",
            },
            "effect_window_years": CBT_I_QOL_YEARS,
            "course_price_usd": CBT_I_COURSE_PRICE_USD,
            "transport_note": (
                "Effect inputs are sleep-diary minutes in adults with chronic "
                "insomnia; the engine's WASO and latency are Eight Sleep device "
                "measures."
            ),
        },
    )


def cbt_i_personalization(effect: SleepItemEffect) -> str:
    if effect.needs_input:
        return (
            "Needs input: the sleep window has no WASO or sleep-latency data, so "
            "the continuity burden CBT-I acts on cannot be computed. The item "
            "stays out of rankings and optimizers until it can."
        )
    relief = effect.relief.get("continuity", 0.0)
    if relief <= 0.0:
        return (
            "Your measured WASO and sleep latency carry no continuity burden in "
            "the model, so the pooled CBT-I change (WASO -26 min, latency "
            "-19 min) relieves nothing here. Duration, quality and daytime "
            "effects are not credited."
        )
    return (
        "Applying the pooled CBT-I change (WASO -26 min, latency -19 min) to your "
        f"measured 90-day WASO and latency removes {relief:.0%} of the model's "
        "continuity burden before the evidence guard. Duration is not credited "
        "(pooled TST change not significant), nor are quality or daytime "
        "(no published effect on the device scores the model uses). The course "
        "is priced once, at Medicare rates for an intake and four sessions, "
        "and its effect is held for the 12 months the follow-ups cover."
    )


# --- Behavioural sleep extension --------------------------------------------
#
# Tasali E et al., JAMA Intern Med 2022;182:365-374, PMID 35129580 (full text
# PMC8822469): 80 adults aged 21-40 with BMI 25.0-29.9 and habitual sleep
# under 6.5 h; one individualized sleep-hygiene counselling session aimed at
# 8.5 h in bed, followed for a 2-week intervention period; actigraphy sleep
# duration +1.2 h/night (95% CI 1.0 to 1.4) vs control. The change is on the
# measured (actigraphy) scale, so it is added to measured habitual duration
# and mapped through the baseline's construct and expected-burden switches.
# Transport gap: young adults with overweight who curtailed their sleep, over
# two weeks; the evidence guard's sleep-symptom transport prior is the
# engine's only adjustment for it.
SLEEP_EXTENSION_ID = "sleep_extension_nightly"
SLEEP_EXTENSION_MEASURED_DELTA_H = 1.2
SLEEP_EXTENSION_MEASURED_DELTA_CI_H = (1.0, 1.4)
SLEEP_EXTENSION_TRIAL_MAX_HABITUAL_H = 6.5
SLEEP_EXTENSION_COMPONENTS = ("duration",)
# Judgment: the effect lasts as long as the habit, over the catalog's
# default horizon for nightly behaviours (head elevation uses the same 40
# years). The trial observed two weeks. Listed for Max's ruling.
SLEEP_EXTENSION_QOL_YEARS = 40.0

SLEEP_EXTENSION_SOURCES = (
    "https://pubmed.ncbi.nlm.nih.gov/35129580/",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC8822469/",
)


def sleep_extension_effect(inputs: Mapping[str, Any]) -> SleepItemEffect:
    """Sleep-extension relief on this person's baseline, or ``needs_input``."""
    measured = inputs.get("measured_hours")
    if measured is None:
        return SleepItemEffect(
            relief={},
            needs_input=("measured_sleep_duration",),
            model_details={
                "missing": "No measured habitual sleep duration in the 90-day "
                "window, so the duration burden cannot be computed."
            },
        )
    metrics = metrics_from_inputs(inputs)
    counterfactual = metrics_with_measured_duration_change(
        inputs, SLEEP_EXTENSION_MEASURED_DELTA_H
    )
    relief = counterfactual_component_relief(
        metrics,
        counterfactual,
        SLEEP_EXTENSION_COMPONENTS,
        **_burden_switches(inputs),
    )
    return SleepItemEffect(
        relief=relief,
        model_details={
            "measured_delta_h": SLEEP_EXTENSION_MEASURED_DELTA_H,
            "measured_delta_ci_h": list(SLEEP_EXTENSION_MEASURED_DELTA_CI_H),
            "baseline_duration_h": metrics.duration_hours,
            "counterfactual_duration_h": counterfactual.duration_hours,
            "duration_construct": inputs.get("duration_construct"),
            "within_trial_population": float(measured)
            < SLEEP_EXTENSION_TRIAL_MAX_HABITUAL_H,
            "time_cost_note": (
                "Priced at $0: Optiqal does not value time, so the extra time "
                "in bed costs nothing in this model."
            ),
            "transport_note": (
                "Trial population: adults 21-40 with overweight and habitual "
                "sleep under 6.5 h, followed for 2 weeks."
            ),
        },
    )


def sleep_extension_personalization(
    inputs: Mapping[str, Any], effect: SleepItemEffect
) -> str:
    if effect.needs_input:
        return (
            "Needs input: no measured habitual sleep duration, so the duration "
            "burden sleep extension acts on cannot be computed. The item stays "
            "out of rankings and optimizers until it can."
        )
    details = effect.model_details
    measured = float(inputs["measured_hours"])
    population = "inside" if details["within_trial_population"] else "above"
    relief = effect.relief.get("duration", 0.0)
    return (
        f"Adding the trial's +1.2 h of actigraphy sleep to your measured "
        f"{measured:.2f} h moves the model's duration from "
        f"{details['baseline_duration_h']:.2f} h to "
        f"{details['counterfactual_duration_h']:.2f} h "
        f"({details['duration_construct']} scale), removing {relief:.0%} of the "
        "duration burden before the evidence guard. Your measured duration is "
        f"{population} the trial's under-6.5 h inclusion range, and the trial "
        "lasted two weeks. Cost is $0 because Optiqal does not value time."
    )
