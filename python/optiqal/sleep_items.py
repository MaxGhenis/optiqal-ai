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
# 12 months.
CBT_I_QOL_YEARS = 1.0

# Price: CMS Physician Fee Schedule 2026, national non-facility payment
# (PFS indicators API, dataset 7c7df311-5315-4f38-b9ed-fd62f8bebe11,
# retrieved 2026-11-29). Each code has two rows, one per 2026 conversion
# factor: 33.5675 for qualifying APM participants and 33.4009 for everyone
# else. Both codes use the general (non-qualifying) 33.4009: CPT 90791
# psychiatric diagnostic evaluation 5.19 RVU x 33.4009 = $173.35; CPT 90834
# psychotherapy 45 minutes 3.41 RVU x 33.4009 = $113.90. Each session is
# billed at its per-code fee, rounded to the cent.
CMS_PFS_2026_CONVERSION_FACTOR = 33.4009
CMS_PFS_2026_CPT_90791_RVU = 5.19
CMS_PFS_2026_CPT_90834_RVU = 3.41
CMS_PFS_2026_CPT_90791_USD = round(
    CMS_PFS_2026_CPT_90791_RVU * CMS_PFS_2026_CONVERSION_FACTOR, 2
)
CMS_PFS_2026_CPT_90834_USD = round(
    CMS_PFS_2026_CPT_90834_RVU * CMS_PFS_2026_CONVERSION_FACTOR, 2
)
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
            # Not valued, so not priced either.
            annual_cost=0.0,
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
# years). The trial observed two weeks.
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


# --- Zolpidem as a middle-of-the-night rescue -------------------------------
#
# The candidate is the label-conformant middle-of-the-night (MOTN) product:
# zolpidem tartrate sublingual 1.75/3.5 mg. FDA label, Intermezzo, NDA 022328
# S-008, revised 08/2019 (INTERMEZZO_LABEL_URL below; the brand is
# discontinued; generic sublingual labels carry the same text):
# - 1, 2.1: taken in bed after a MOTN awakening with difficulty returning to
#   sleep, only if at least 4 h of bedtime remain;
# - 2.2: 1.75 mg for women, 3.5 mg for men, once per night as needed;
# - 2.3: 1.75 mg with concomitant CNS depressants; use with other
#   sedative-hypnotics at bedtime or the middle of the night is not
#   recommended (hence exclusive group insomnia_rx);
# - 2.4: 1.75 mg over 65;
# - boxed warning and 5.1: complex sleep behaviours (sleep-walking,
#   sleep-driving), possibly with serious injury, at recommended doses;
# - 5.2: driving impaired with under 4 h remaining; in the driving study the
#   4-hour condition was not significant ("cannot be completely excluded");
# - 5.7: in mild-to-moderate sleep apnea zolpidem lowered the lowest oxygen
#   saturation and increased time below 80% and 90% (no magnitudes given).
# Immediate-release zolpidem, FDA label, Ambien, 2016,
# https://www.accessdata.fda.gov/drugsatfda_docs/label/2016/019908s037lbl.pdf:
# 2.1 once per night immediately before bedtime with at least 7-8 h
# remaining, not readministered the same night.
ZOLPIDEM_MOTN_ID = "zolpidem_sl_motn"
INTERMEZZO_LABEL_URL = (
    "https://www.accessdata.fda.gov/drugsatfda_docs/label/2019/022328s008lbl.pdf"
)
AMBIEN_LABEL_URL = (
    "https://www.accessdata.fda.gov/drugsatfda_docs/label/2016/019908s037lbl.pdf"
)
ZOLPIDEM_MOTN_DOSE_MG = 3.5
ZOLPIDEM_MOTN_REDUCED_DOSE_MG = 1.75
ZOLPIDEM_MOTN_REDUCED_DOSE_OVER_AGE = 65
ZOLPIDEM_MOTN_MIN_BEDTIME_REMAINING_H = 4.0
ZOLPIDEM_IR_MIN_BEDTIME_REMAINING_H = 7.0

# Effect per rescue night. Roth T et al., Sleep 2008;31:1277-84, PMID
# 18788653, PMC2542968 Table 3: 82 adults with insomnia, 3-way crossover;
# awakened 4 h after lights out, dosed, kept awake 30 min, then back to bed
# for 4 h (abstract, re-read 2026-11-29); PSG least-squares means.
# Latency to persistent sleep: placebo 28.12 min, 1.75 mg 16.89, 3.5 mg
# 9.69. Total sleep time: placebo 183.12 min, 1.75 mg 197.80, 3.5 mg 208.99.
# WASO after the return to sleep did not differ (15.71 / 15.81 / 15.06), and
# next-morning DSST and sleepiness did not differ from placebo.
# The minutes awake before falling back asleep count as wake after sleep
# onset in a device night, so the latency change lowers WASO; the TST change
# (PSG, a measured scale) adds to measured duration.
_ROTH_PLACEBO_LPS_MIN = 28.12
_ROTH_PLACEBO_TST_MIN = 183.12
ZOLPIDEM_MOTN_EFFECT_PER_NIGHT = {
    ZOLPIDEM_MOTN_DOSE_MG: {
        "waso_delta_min": round(9.69 - _ROTH_PLACEBO_LPS_MIN, 2),
        "tst_delta_min": round(208.99 - _ROTH_PLACEBO_TST_MIN, 2),
    },
    ZOLPIDEM_MOTN_REDUCED_DOSE_MG: {
        "waso_delta_min": round(16.89 - _ROTH_PLACEBO_LPS_MIN, 2),
        "tst_delta_min": round(197.80 - _ROTH_PLACEBO_TST_MIN, 2),
    },
}
ZOLPIDEM_MOTN_COMPONENTS = ("continuity", "duration")

# Price per tablet: CMS NADAC 2026 (data.medicaid.gov dataset
# fbb83258-11c7-47f5-8b18-5f8e79f7e704; effective 2026-11-18, as of
# 2026-11-25, retrieved 2026-11-29), zolpidem tartrate SL tablets: 3.5 mg
# $5.83760, 1.75 mg $4.80666.
# Judgment: NADAC is the pharmacy acquisition cost, a floor under the cash
# retail price; no dispensing fee or prescriber visit is added (the catalog's
# other prescriptions carry no visit either).
NADAC_ZOLPIDEM_SL_USD_PER_TABLET = {
    ZOLPIDEM_MOTN_DOSE_MG: 5.83760,
    ZOLPIDEM_MOTN_REDUCED_DOSE_MG: 4.80666,
}

# The zolpidem labels above 3.5 mg checked here are all bedtime-only (the
# Zolpimist spray is not on openFDA and was not checked): Ambien (above,
# 5/10 mg) and, from the openFDA drug label API (retrieved 2026-11-29),
# Edluar sublingual 5/10 mg (label effective 2022-08-15: "immediately before
# bedtime") and Ambien CR 6.25/12.5 mg (effective 2025-02-07: "immediately
# before bedtime with at least 7-8 hours remaining").

# Reading rescue nights from the dose log (health.db ``supplements``). The
# table's time_of_day is a free-text label (the schema comment lists
# "morning, evening, bedtime"), so each label is classed three ways after
# normalising (lower case; spaces and hyphens to underscores):
# - bedtime-like: a dose at lights-out, not a rescue night;
# - post-bedtime: explicitly after going to bed, a rescue night; only these
#   are ever called outside the labels' timing;
# - anything else (e.g. "morning", "afternoon", "night"): timing unknown
#   relative to bedtime.
ZOLPIDEM_LOG_NAMES = ("zolpidem", "ambien", "intermezzo", "edluar", "zolpimist")
BEDTIME_TIME_OF_DAY_LABELS = frozenset({"bedtime", "before_bed", "evening"})
POST_BEDTIME_TIME_OF_DAY_LABELS = frozenset(
    {
        "middle_of_night",
        "middle_of_the_night",
        "night_waking",
        "overnight",
        "early_morning",
        "early_am",
        "pre_dawn",
    }
)
# Judgment: the frequency window is the sleep baseline's 90-day window. A
# logged zolpidem dose that is not bedtime-like marks a rescue night: a
# post-bedtime label does, and so does a dose with no label or a label whose
# timing is unknown (both flagged, never called off-label). A dose logged
# with strength 0 or NULL is a dose whose strength was not recorded.
RESCUE_LOG_WINDOW_DAYS = 90
ZOLPIDEM_MOTN_QOL_YEARS = 40.0

ZOLPIDEM_MOTN_SOURCES = (
    INTERMEZZO_LABEL_URL,
    AMBIEN_LABEL_URL,
    "https://pubmed.ncbi.nlm.nih.gov/18788653/",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC2542968/",
    "https://data.medicaid.gov/dataset/fbb83258-11c7-47f5-8b18-5f8e79f7e704",
)


def time_of_day_class(label: Optional[str]) -> str:
    """``"bedtime"``, ``"post_bedtime"``, ``"unknown"`` or ``"not_recorded"``."""
    normalised = _normalise_label(label)
    if not normalised:
        return "not_recorded"
    if normalised in BEDTIME_TIME_OF_DAY_LABELS:
        return "bedtime"
    if normalised in POST_BEDTIME_TIME_OF_DAY_LABELS:
        return "post_bedtime"
    return "unknown"


def _normalise_label(label: Optional[str]) -> str:
    if not label:
        return ""
    return "_".join(str(label).strip().lower().replace("-", " ").split())


def read_hypnotic_rescue_log(
    conn: Any,
    anchor_date: Optional[str],
    *,
    product_names: tuple[str, ...] = (),
    window_days: int = RESCUE_LOG_WINDOW_DAYS,
) -> dict[str, Any]:
    """Counts of logged zolpidem doses in the window ending at ``anchor_date``.

    Reads ``supplements(date, name, dose_mg, time_of_day)``. Returns counts and
    label flags only, never dates. ``status`` is ``"no_table"`` without the
    table, ``"no_rows"`` when no zolpidem dose was ever logged (the rescue
    frequency is then unknown), else ``"logged"``.
    """
    from datetime import date, timedelta

    has_table = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'supplements'"
    ).fetchone()
    base = {
        "window_days": window_days,
        "window_nights": window_days + 1,
        "rescue_nights": 0,
        "bedtime_doses": 0,
        "rescue_nights_per_year": 0.0,
        "time_of_day_counts": {},
        "doses_above_motn_max": 0,
        # Doses above the MOTN maximum logged with a post-bedtime label: a
        # bedtime zolpidem product taken after going to bed.
        "rescue_doses_above_motn_max": 0,
        "rescue_above_motn_max_time_of_day_counts": {},
        # Doses above the MOTN maximum whose timing is unknown or not
        # recorded: never called outside the labels' timing.
        "doses_above_motn_max_timing_unknown": 0,
        "doses_within_motn_max": 0,
        "doses_strength_not_recorded": 0,
        "rescue_nights_timing_not_recorded": 0,
        "rescue_nights_timing_unknown": 0,
        "timing_unknown_time_of_day_counts": {},
        "rows_outside_window": 0,
    }
    if not has_table:
        return {"status": "no_table", **base}
    lowered = tuple(name.lower() for name in product_names)
    rows = []
    for row in conn.execute("SELECT date, name, dose_mg, time_of_day FROM supplements"):
        name = str(row[1] or "").lower()
        if any(token in name for token in ZOLPIDEM_LOG_NAMES) or name in lowered:
            rows.append(row)
    if not rows:
        return {"status": "no_rows", **base}
    if anchor_date is None:
        return {"status": "no_window", **base, "rows_outside_window": len(rows)}
    end = date.fromisoformat(str(anchor_date)[:10])
    start = end - timedelta(days=window_days)
    in_window = [r for r in rows if start <= date.fromisoformat(str(r[0])[:10]) <= end]
    rescue_dates: set[str] = set()
    untimed_dates: set[str] = set()
    unknown_dates: set[str] = set()
    labels: dict[str, int] = {}
    above_max_labels: dict[str, int] = {}
    unknown_labels: dict[str, int] = {}
    counts = dict(base)
    for day, _name, dose_mg, time_of_day in in_window:
        timing = time_of_day_class(time_of_day)
        shown = _normalise_label(time_of_day) or "not_recorded"
        labels[shown] = labels.get(shown, 0) + 1
        if dose_mg is None or float(dose_mg) <= 0.0:
            counts["doses_strength_not_recorded"] += 1
        elif float(dose_mg) > ZOLPIDEM_MOTN_DOSE_MG:
            counts["doses_above_motn_max"] += 1
            if timing == "post_bedtime":
                counts["rescue_doses_above_motn_max"] += 1
                above_max_labels[shown] = above_max_labels.get(shown, 0) + 1
            elif timing != "bedtime":
                counts["doses_above_motn_max_timing_unknown"] += 1
        else:
            counts["doses_within_motn_max"] += 1
        if timing == "bedtime":
            counts["bedtime_doses"] += 1
            continue
        night = str(day)[:10]
        rescue_dates.add(night)
        if timing == "not_recorded":
            untimed_dates.add(night)
        elif timing == "unknown":
            unknown_dates.add(night)
            unknown_labels[shown] = unknown_labels.get(shown, 0) + 1
    counts["rescue_nights"] = len(rescue_dates)
    counts["rescue_nights_timing_not_recorded"] = len(untimed_dates)
    counts["rescue_nights_timing_unknown"] = len(unknown_dates)
    counts["rescue_nights_per_year"] = (
        len(rescue_dates) * 365.25 / counts["window_nights"]
    )
    counts["time_of_day_counts"] = dict(sorted(labels.items()))
    counts["rescue_above_motn_max_time_of_day_counts"] = dict(
        sorted(above_max_labels.items())
    )
    counts["timing_unknown_time_of_day_counts"] = dict(sorted(unknown_labels.items()))
    counts["rows_outside_window"] = len(rows) - len(in_window)
    return {"status": "logged", **counts}


# The rescue log's payload when the output may not publish it
# (``ProtocolContext.publish_hypnotic_log`` off): the log is not read, so
# this block is the same whatever the dose log holds.
RESCUE_LOG_WITHHELD = "withheld"
PUBLISH_HYPNOTIC_LOG_SWITCH = "publish_hypnotic_log"


def withheld_hypnotic_rescue_log() -> dict[str, Any]:
    return {
        "status": RESCUE_LOG_WITHHELD,
        "published": False,
        "switch": PUBLISH_HYPNOTIC_LOG_SWITCH,
    }


def zolpidem_motn_dose_mg(sex: str, age: float) -> float:
    """Label 2.2 and 2.4: 3.5 mg for men up to 65, else 1.75 mg.

    Judgment: the label doses by sex (1.75 mg women, 3.5 mg men) and gives no
    dose for another sex value, so anyone not recorded as male gets the lower
    label dose.
    """
    if sex != "male" or float(age) > ZOLPIDEM_MOTN_REDUCED_DOSE_OVER_AGE:
        return ZOLPIDEM_MOTN_REDUCED_DOSE_MG
    return ZOLPIDEM_MOTN_DOSE_MG


def zolpidem_motn_effect(
    inputs: Mapping[str, Any],
    rescue_log: Mapping[str, Any],
    *,
    sex: str,
    age: float,
) -> SleepItemEffect:
    """Per-rescue-night effect averaged over the logged rescue frequency."""
    status = rescue_log.get("status")
    if status == RESCUE_LOG_WITHHELD:
        return SleepItemEffect(
            relief={},
            needs_input=("zolpidem_rescue_frequency",),
            annual_cost=0.0,
            model_details={
                "missing": "The rescue frequency comes from the dose log, which "
                f"is read only when {PUBLISH_HYPNOTIC_LOG_SWITCH} is set.",
                "rescue_log_status": status,
            },
        )
    if status != "logged":
        return SleepItemEffect(
            relief={},
            needs_input=("zolpidem_rescue_frequency",),
            annual_cost=0.0,
            model_details={
                "missing": "No zolpidem dose is logged in the supplements table, "
                "so how many nights a rescue dose would be used is unknown.",
                "rescue_log_status": status,
            },
        )
    metrics = metrics_from_inputs(inputs)
    if metrics.waso_min is None and inputs.get("measured_hours") is None:
        return SleepItemEffect(
            relief={},
            needs_input=("sleep_continuity_and_duration_metrics",),
            annual_cost=0.0,
            model_details={
                "missing": "No WASO and no measured duration in the sleep window."
            },
        )
    dose = zolpidem_motn_dose_mg(sex, age)
    per_night = ZOLPIDEM_MOTN_EFFECT_PER_NIGHT[dose]
    nights = int(rescue_log["rescue_nights"])
    window_nights = int(rescue_log["window_nights"])
    share = nights / window_nights
    # The logged rescue nights are inside the measured sleep window, so the
    # measured metrics already carry the doses' effect. Take it back out to get
    # the sleep without them; the gain is the burden that would return, as a
    # share of the measured burden (the scale of every relief fraction).
    without_doses = replace(
        metrics_with_measured_duration_change(
            inputs, -share * per_night["tst_delta_min"] / 60.0
        ),
        waso_min=_shift_minutes(metrics.waso_min, -share * per_night["waso_delta_min"]),
    )
    avoided = counterfactual_component_relief(
        without_doses, metrics, ZOLPIDEM_MOTN_COMPONENTS, **_burden_switches(inputs)
    )
    relief = {
        component: 1.0 if part >= 0.5 else part / (1.0 - part)
        for component, part in avoided.items()
    }
    understated = sorted(c for c, part in avoided.items() if part > 0.5)
    nights_per_year = float(rescue_log["rescue_nights_per_year"])
    return SleepItemEffect(
        relief=relief,
        annual_cost=round(NADAC_ZOLPIDEM_SL_USD_PER_TABLET[dose] * nights_per_year, 2),
        model_details={
            "dose_mg": dose,
            "rescue_nights_in_window": nights,
            "window_nights": window_nights,
            "rescue_nights_per_year": round(nights_per_year, 2),
            "per_rescue_night": dict(per_night),
            "average_waso_delta_min": round(share * per_night["waso_delta_min"], 3),
            "average_tst_delta_min": round(share * per_night["tst_delta_min"], 3),
            "price_per_tablet_usd": NADAC_ZOLPIDEM_SL_USD_PER_TABLET[dose],
            "harms_not_quantified": {
                "next_day_impairment": (
                    "Not charged for label-conformant use: the driving study "
                    "was not significant with 4 h remaining, and next-morning "
                    "DSST and sleepiness did not differ from placebo in the "
                    "dose-finding trial. Raised by under 4 h remaining, a "
                    "higher dose, or other CNS depressants."
                ),
                "complex_sleep_behaviours": (
                    "Boxed warning; the label gives no incidence, so no size "
                    "is modeled."
                ),
                "sleep_apnea_desaturation": (
                    "Label 5.7: lower oxygen saturation in mild-to-moderate "
                    "sleep apnea; no magnitude given, so not modeled."
                ),
                "label_adverse_reactions": (
                    "Label Table 1 (4-week study): gastrointestinal 4% vs 2% "
                    "placebo, nervous system 5% vs 3% (headache 3% vs 1%), "
                    "general 3% vs 0%. Not modeled: a utility loss per event "
                    "would be authored."
                ),
            },
            "baseline_note": (
                "Logged rescue nights are already part of the 90-day sleep "
                "metrics, so the gain is measured against the same metrics "
                "with the doses' effect taken out."
            ),
            # A relief fraction cannot exceed the burden still measured, so a
            # component the doses more than halve is valued too low.
            "understated_components": understated,
        },
    )


def zolpidem_motn_personalization(
    rescue_log: Mapping[str, Any],
    effect: SleepItemEffect,
    *,
    sex: str,
    age: float,
    concomitant_sedatives: tuple[str, ...] = (),
    sleep_apnea_flag: Optional[bool] = None,
) -> str:
    """Runtime text, including where logged use falls outside the labels."""
    if rescue_log.get("status") == RESCUE_LOG_WITHHELD:
        # The same text whatever the log holds, so it reveals nothing.
        return (
            "Not valued in this output: the rescue frequency this item's value "
            "and cost scale with comes from the dose log, and the log is read "
            f"only when {PUBLISH_HYPNOTIC_LOG_SWITCH} is set, because the value, "
            "cost and this text would reveal the logged doses. The item stays "
            "out of rankings and optimizers."
        )
    if effect.needs_input == ("sleep_continuity_and_duration_metrics",):
        return (
            "Needs input: zolpidem doses are logged, but the sleep window has no "
            "minutes awake after sleep onset and no measured duration, so there "
            "is no sleep to value them against. The item stays out of rankings "
            "and optimizers until then."
        )
    if effect.needs_input:
        return (
            "Needs input: no zolpidem dose is logged, so the rescue frequency "
            "this item's value scales with is unknown. Log doses (date, "
            "strength, time of day) to get an estimate. The item stays out of "
            "rankings and optimizers until then."
        )
    log = rescue_log
    details = effect.model_details
    dose = details["dose_mg"]
    reason = (
        "label 2.2/2.4: the lower dose, for women and anyone over 65; the "
        "label gives no dose for other sex values, so they get it too"
        if dose == ZOLPIDEM_MOTN_REDUCED_DOSE_MG
        else "label 2.2: men up to 65"
    )
    parts = [
        f"Modeled as the label-conformant sublingual middle-of-the-night dose, "
        f"{dose:g} mg ({reason}), on the {log['rescue_nights']} rescue nights "
        f"logged in the last {log['window_days']} days (about "
        f"{details['rescue_nights_per_year']:.0f} nights a year)."
    ]
    if log.get("rescue_doses_above_motn_max"):
        label_text = ", ".join(
            f"'{label}'" for label in log["rescue_above_motn_max_time_of_day_counts"]
        )
        parts.append(
            "Logged use outside the labels' timing: "
            f"{log['rescue_doses_above_motn_max']} dose(s) logged at "
            f"{label_text}, after going to bed, exceed the 3.5 mg "
            "middle-of-the-night maximum; the zolpidem labels at those "
            "strengths (immediate-release, extended-release, 5/10 mg "
            "sublingual) are for a dose immediately before bedtime, not "
            "after going to bed."
        )
    if log.get("bedtime_doses"):
        parts.append(
            f"{log['bedtime_doses']} dose(s) logged at bedtime or in the "
            "evening are not counted as rescue nights."
        )
    if log.get("rescue_nights_timing_unknown"):
        label_text = ", ".join(
            f"'{label}'" for label in log.get("timing_unknown_time_of_day_counts", {})
        )
        parts.append(
            f"{log['rescue_nights_timing_unknown']} rescue night(s) have a "
            f"time-of-day label ({label_text}) the model cannot place relative "
            "to bedtime; they are counted as rescue nights, and their timing "
            "is not judged against the labels."
        )
    if log.get("rescue_nights_timing_not_recorded"):
        parts.append(
            f"{log['rescue_nights_timing_not_recorded']} rescue night(s) have "
            "no time of day recorded; they are counted as rescue nights."
        )
    if log["doses_strength_not_recorded"]:
        parts.append(
            f"{log['doses_strength_not_recorded']} logged dose(s) have no "
            "strength recorded."
        )
    parts.append(
        "The log has no clock time, so the 4-hours-remaining rule cannot be "
        "checked for any dose."
    )
    if concomitant_sedatives:
        parts.append(
            "You also take "
            + ", ".join(concomitant_sedatives)
            + ": label 2.3 calls for 1.75 mg with another CNS depressant and "
            "advises against combining sedative-hypnotics at bedtime or in the "
            "night. The estimate uses the dose above, as if the other were "
            "stopped: the optimizers never hold both (insomnia_rx group), and "
            "the add row on top of it carries the sedation-stack penalty "
            "instead."
        )
    if sleep_apnea_flag:
        parts.append(
            "Your sleep study shows sleep apnea (REI 5/h or more); in "
            "mild-to-moderate sleep apnea the label reports lower oxygen "
            "saturation on zolpidem but gives no size, so the model does not "
            "charge it."
        )
    # Said to everyone: a sentence that depended on the declared intake would
    # reveal it.
    parts.append("The label warns against combining zolpidem with alcohol.")
    parts.append(
        "Complex sleep behaviours (boxed warning) are not charged: the label "
        "gives no incidence. Logged rescue nights are already in your 90-day "
        "sleep metrics, so the estimate is the sleep you would lose without them."
    )
    if details["understated_components"]:
        parts.append(
            "It is too low for sleep "
            + " and ".join(details["understated_components"])
            + ": the doses remove more of that burden than is still measured."
        )
    return " ".join(parts)
