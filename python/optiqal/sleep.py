"""Sleep phenotype and burden estimation.

This is the first vertical slice of a more explicit evidence-pathway model:

sleep metrics -> phenotype components -> annual utility burden

The component structure is designed to be more inspectable than a single
hand-tuned scalar:
- duration
- continuity / fragmentation
- subjective sleep quality
- regularity / circadian stability
- daytime impairment
- sleep-disordered-breathing signal

The weights are intentionally conservative and utility-first. They aim to
capture the direct QALY burden of suboptimal sleep for personal decisions,
without claiming a large hard-outcome mortality effect from consumer metrics
alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, Literal, Mapping, Optional, Sequence, Tuple

from .reference_case import PUBLIC_HEALTH_UTILITY_WEIGHTS

# "expected" averages the duration burden over the uncertainty in habitual
# duration and in the threshold; "point" evaluates the hinge at one value.
DurationBurdenMode = Literal["expected", "point"]
DURATION_BURDEN_MODES: Tuple[str, ...] = ("expected", "point")
DEFAULT_DURATION_BURDEN_MODE: DurationBurdenMode = "expected"
# Prior on the 7 h short-sleep threshold in the expected burden: "symmetric"
# is Normal(7, DURATION_THRESHOLD_SD_H^2); "one_sided" is Uniform[6, 7], the
# interval the Watson 2015 consensus leaves open (see the thresholds below).
# The 9 h long-sleep threshold keeps the symmetric prior under both.
DurationThresholdPrior = Literal["symmetric", "one_sided"]
DURATION_THRESHOLD_PRIORS: Tuple[str, ...] = ("symmetric", "one_sided")
DEFAULT_DURATION_THRESHOLD_PRIOR: DurationThresholdPrior = "symmetric"


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class SleepMetrics:
    duration_hours: Optional[float] = None
    # Standard deviation of ``duration_hours`` as an estimate of habitual
    # duration on the scale of the 7 h threshold (measurement, sampling and
    # construct-calibration error). None means no measurement uncertainty is
    # known: the expected burden then carries only the threshold uncertainty.
    duration_sd_hours: Optional[float] = None
    recovery_score: Optional[float] = None
    sleep_quality_score: Optional[float] = None
    waso_min: Optional[float] = None
    routine_score: Optional[float] = None
    social_jetlag_min: Optional[float] = None
    latency_min: Optional[float] = None
    # Retained for input compatibility, but ignored: Eight's 0-14 event index
    # is not a validated wearable burden or intervention-response measure.
    breathing_score: Optional[float] = None
    spo2: Optional[float] = None
    snore_pct: Optional[float] = None
    sleep_debt_min: Optional[float] = None
    airway_response_signal: Optional[float] = None


@dataclass(frozen=True)
class SleepStudyResult:
    study_type: str
    rei: float
    mean_spo2: Optional[float] = None
    nadir_spo2: Optional[float] = None
    total_sleep_hours: Optional[float] = None
    obstructive_apneas: Optional[int] = None
    hypopneas: Optional[int] = None
    central_apneas: Optional[int] = None
    mixed_apneas: Optional[int] = None
    supine_fraction: Optional[float] = None
    supine_rei: Optional[float] = None
    # Descriptive only; None means that use was not recorded.
    used_nasal_steroid: Optional[bool] = None
    used_nasal_strips: Optional[bool] = None
    # Descriptive only; no model computation reads the date.
    study_date: Optional[str] = None
    # Set by pool_sleep_studies: the individual nights behind a pooled record.
    nights: Tuple["SleepStudyResult", ...] = ()


SLEEP_STUDY_EVENT_COUNT_FIELDS = (
    "obstructive_apneas",
    "hypopneas",
    "central_apneas",
    "mixed_apneas",
)
# Reported REIs are rounded to 0.1 events/h and sleep time to 0.1 h, so the
# scored event counts over sleep time reproduce the reported REI only to about
# that precision. A larger gap means a transcription error, not rounding.
SLEEP_STUDY_REI_CONSISTENCY_TOLERANCE = 0.15


def _study_event_total(study: SleepStudyResult) -> Optional[int]:
    counts = [getattr(study, name) for name in SLEEP_STUDY_EVENT_COUNT_FIELDS]
    if any(count is None for count in counts):
        return None
    return sum(int(count) for count in counts)


def _pooled_flag(
    name: str,
    studies: Sequence[SleepStudyResult],
    explicit: Optional[bool],
) -> Optional[bool]:
    if explicit is not None:
        return bool(explicit)
    values = {getattr(study, name) for study in studies}
    if None in values:
        return None
    if len(values) != 1:
        raise ValueError(
            f"nights disagree on {name}; pass {name}= explicitly to "
            "pool_sleep_studies rather than letting one night decide"
        )
    return values.pop()


def pool_sleep_studies(
    studies: Sequence[SleepStudyResult],
    *,
    used_nasal_steroid: Optional[bool] = None,
    used_nasal_strips: Optional[bool] = None,
) -> SleepStudyResult:
    """Pool diagnostic nights into one study-level record.

    - ``rei``: total scored events over total sleep hours (a ratio of sums,
      not a mean of the nights' REIs). A night without all four event counts
      contributes ``rei * total_sleep_hours`` events.
    - ``supine_rei``: mean of the nights' supine REIs weighted by supine
      hours (``supine_fraction * total_sleep_hours``).
    - ``supine_fraction``: total supine hours over total sleep hours.
    - ``mean_spo2``: sleep-hour-weighted mean. ``nadir_spo2``: minimum.
    - Event counts and ``total_sleep_hours`` are totals over the pooled nights:
      they are the numerator and denominator of the pooled REI.
    - Per-night facts stay per night: every input night is kept, unchanged,
      in ``nights``. The nasal-treatment flags describe a condition on one
      night, so an unknown night makes the pooled flag unknown. When known
      flags disagree the caller must pass the pooled value explicitly.

    A single study is returned unchanged. Pooling needs every night's
    ``total_sleep_hours`` and one shared ``study_type`` (a home test and an
    in-lab PSG are not exchangeable: the model treats home tests as
    underestimating severity).
    """
    studies = list(studies)
    if not studies:
        raise ValueError("pool_sleep_studies needs at least one study")
    if len(studies) == 1 and used_nasal_steroid is None and used_nasal_strips is None:
        return studies[0]
    study_types = {study.study_type.lower() for study in studies}
    if len(study_types) != 1:
        raise ValueError(f"cannot pool different study types: {sorted(study_types)}")
    hours: list[float] = []
    events: list[float] = []
    for study in studies:
        if study.total_sleep_hours is None or study.total_sleep_hours <= 0:
            raise ValueError("every pooled night needs a positive total_sleep_hours")
        night_hours = float(study.total_sleep_hours)
        counted = _study_event_total(study)
        if counted is None:
            night_events = float(study.rei) * night_hours
        else:
            implied_rei = counted / night_hours
            tolerance = max(
                SLEEP_STUDY_REI_CONSISTENCY_TOLERANCE, 0.03 * float(study.rei)
            )
            if abs(implied_rei - float(study.rei)) > tolerance:
                raise ValueError(
                    f"{study.study_date or 'a night'}: {counted} events over "
                    f"{night_hours:.3f} h imply REI {implied_rei:.2f}, not the "
                    f"reported {study.rei}"
                )
            night_events = float(counted)
        hours.append(night_hours)
        events.append(night_events)
    total_hours = sum(hours)

    supine_known = all(
        study.supine_fraction is not None and study.supine_rei is not None
        for study in studies
    )
    supine_fraction = supine_rei = None
    if supine_known:
        supine_hours = [
            float(study.supine_fraction) * night_hours
            for study, night_hours in zip(studies, hours)
        ]
        total_supine_hours = sum(supine_hours)
        supine_fraction = total_supine_hours / total_hours
        if total_supine_hours > 0:
            supine_rei = (
                sum(
                    float(study.supine_rei) * night_supine
                    for study, night_supine in zip(studies, supine_hours)
                )
                / total_supine_hours
            )

    mean_spo2 = None
    if all(study.mean_spo2 is not None for study in studies):
        mean_spo2 = (
            sum(
                float(study.mean_spo2) * night_hours
                for study, night_hours in zip(studies, hours)
            )
            / total_hours
        )
    nadirs = [
        float(study.nadir_spo2) for study in studies if study.nadir_spo2 is not None
    ]

    def total_count(name: str) -> Optional[int]:
        values = [getattr(study, name) for study in studies]
        if any(value is None for value in values):
            return None
        return sum(int(value) for value in values)

    return SleepStudyResult(
        study_type=studies[0].study_type,
        rei=sum(events) / total_hours,
        mean_spo2=mean_spo2,
        nadir_spo2=min(nadirs) if nadirs else None,
        total_sleep_hours=total_hours,
        obstructive_apneas=total_count("obstructive_apneas"),
        hypopneas=total_count("hypopneas"),
        central_apneas=total_count("central_apneas"),
        mixed_apneas=total_count("mixed_apneas"),
        supine_fraction=supine_fraction,
        supine_rei=supine_rei,
        used_nasal_steroid=_pooled_flag(
            "used_nasal_steroid", studies, used_nasal_steroid
        ),
        used_nasal_strips=_pooled_flag("used_nasal_strips", studies, used_nasal_strips),
        study_date=None,
        nights=tuple(studies),
    )


@dataclass(frozen=True)
class AirwayContributorEstimate:
    upper_airway_probability: float
    nasal_inflammation_probability: float
    mucus_probability: float
    response_signal: float


@dataclass(frozen=True)
class SleepBurdenEstimate:
    component_burdens: Dict[str, float]
    component_losses: Dict[str, float]
    annual_qaly_loss: float
    mortality_signal: float
    airway: Optional[AirwayContributorEstimate] = None
    component_utility_weight_ids: Dict[str, str] = field(default_factory=dict)
    breathing_mortality_gate: float = 0.0


INSOMNIA_UTILITY_WEIGHT_ID = "insomnia_disability_weight_europe_2015"
SLEEP_APNOEA_UTILITY_WEIGHT_ID = "sleep_apnoea_disability_weight_europe_2015"

NON_BREATHING_SLEEP_COMPONENT_SHARES = {
    "duration": 0.2500,
    "continuity": 0.1667,
    "quality": 0.2083,
    "regularity": 0.1250,
    "daytime": 0.2500,
}

SLEEP_COMPONENT_UTILITY_WEIGHT_IDS = {
    "duration": INSOMNIA_UTILITY_WEIGHT_ID,
    "continuity": INSOMNIA_UTILITY_WEIGHT_ID,
    "quality": INSOMNIA_UTILITY_WEIGHT_ID,
    "regularity": INSOMNIA_UTILITY_WEIGHT_ID,
    "daytime": INSOMNIA_UTILITY_WEIGHT_ID,
    "breathing": SLEEP_APNOEA_UTILITY_WEIGHT_ID,
}

_INSOMNIA_DECREMENT = PUBLIC_HEALTH_UTILITY_WEIGHTS[
    INSOMNIA_UTILITY_WEIGHT_ID
].utility_decrement
_SLEEP_APNOEA_DECREMENT = PUBLIC_HEALTH_UTILITY_WEIGHTS[
    SLEEP_APNOEA_UTILITY_WEIGHT_ID
].utility_decrement

COMPONENT_MAX_ANNUAL_QALY_LOSS = {
    **{
        component: _INSOMNIA_DECREMENT * share
        for component, share in NON_BREATHING_SLEEP_COMPONENT_SHARES.items()
    },
    "breathing": _SLEEP_APNOEA_DECREMENT,
}

# Mortality is only supported well enough to use a subset of sleep components.
# The strongest evidence is for short sleep duration, sleep regularity, and
# sleep-disordered breathing. We intentionally exclude "quality" and "daytime"
# from the mortality path and leave continuity out until we have a better
# component-level evidence mapping.
MORTALITY_COMPONENT_WEIGHTS = {
    "duration": 0.40,
    "regularity": 0.25,
    "breathing": 0.35,
}

# Punjabi et al. 2009, SHHS, PMID 19688045 (fetched 2026-09-23): adjusted
# mortality HRs were 0.93 (0.80-1.08) at AHI 5-14.9, 1.17 (0.97-1.42) at
# AHI 15-29.9, and 1.46 (1.14-1.86) at AHI >=30.
# https://pubmed.ncbi.nlm.nih.gov/19688045/
# These transport gates are a judgment based on the severity pattern, not
# observed treatment effects; the mild band receives no mortality credit.
BREATHING_MORTALITY_REI_THRESHOLDS = (15.0, 30.0)
BREATHING_MORTALITY_SEVERITY_GATES = (0.0, 0.5, 1.0)
# Judgment: consumer metrics alone cannot establish moderate/severe OSA, so
# absent a diagnostic REI there is no breathing-derived mortality credit.
UNKNOWN_REI_BREATHING_MORTALITY_GATE = 0.0


def breathing_mortality_gate_for_rei(
    rei: Optional[float],
    override: Optional[float] = None,
) -> float:
    """Severity-specific breathing transport, with an explicit sensitivity override."""
    if override is not None:
        if not math.isfinite(override) or not 0.0 <= override <= 1.0:
            raise ValueError("breathing mortality gate override must be in [0, 1]")
        return float(override)
    if rei is None:
        return UNKNOWN_REI_BREATHING_MORTALITY_GATE
    for threshold, gate in zip(
        BREATHING_MORTALITY_REI_THRESHOLDS, BREATHING_MORTALITY_SEVERITY_GATES
    ):
        if rei < threshold:
            return gate
    return BREATHING_MORTALITY_SEVERITY_GATES[-1]


def mortality_component_weights(breathing_mortality_gate: float) -> Dict[str, float]:
    """Use the same gated weights for baseline hazard and intervention relief."""
    return {
        component: weight
        * (breathing_mortality_gate if component == "breathing" else 1.0)
        for component, weight in MORTALITY_COMPONENT_WEIGHTS.items()
    }


def _sleep_mortality_signal(
    burdens: Mapping[str, float], breathing_mortality_gate: float
) -> float:
    return _clamp(
        sum(
            weight * float(burdens.get(component, 0.0))
            for component, weight in mortality_component_weights(
                breathing_mortality_gate
            ).items()
        )
    )


# Literature-scale signal for pronounced poor sleep / airway pathology is often
# in the ~1.3-1.6 HR range. Consumer-device-derived sleep phenotypes should not
# inherit the full effect, so we transport only a fraction of that signal until
# more definitive sleep-study data are available.
EXTREME_SLEEP_MORTALITY_HR = 1.50
CONSUMER_SLEEP_MORTALITY_TRANSPORT = 0.30
DEFAULT_AIRWAY_TARGET_MULTIPLIER = 0.35

SLEEP_COMPONENT_BENEFIT_TAGS = {
    "duration": "sleep_duration_support",
    "continuity": "sleep_continuity_support",
    "quality": "sleep_quality_support",
    "regularity": "sleep_regularity_support",
    "daytime": "sleep_daytime_support",
    "breathing": "sleep_breathing_support",
}


# Burden ramps of the duration component: full burden 1.5 h below the 7 h
# short-sleep threshold and 2 h above the 9 h long-sleep threshold.
# Watson et al. 2015 AASM/SRS consensus (PMID 26039963) recommends 7 or more
# hours for adults. Its methodology paper (PMID 26235159, PMC4513271, read
# 2026-11-29) calls self-report "the method most relevant to clinical, public
# health, and policy recommendations", so the thresholds are on the
# self-report scale. https://pubmed.ncbi.nlm.nih.gov/26039963/
# The ramp widths (1.5 h, 2 h) predate this note and are not from the paper.
SHORT_SLEEP_THRESHOLD_H = 7.0
SHORT_SLEEP_RAMP_H = 1.5
LONG_SLEEP_THRESHOLD_H = 9.0
LONG_SLEEP_RAMP_H = 2.0

# Watson et al. 2015 methodology (PMID 26235159, PMC4513271, read 2026-11-29):
# "Panel members voted on the appropriateness of one-hour increments ranging
# from 5 to 10 hours of sleep", in bins <5, 5-6, 6-7, 7-8, 8-9, 9-10, >=10 h.
# Voting summary: consensus that "6 hours of sleep or less was inappropriate"
# and that "7-9 hours of sleep were appropriate"; for 9 or more hours,
# appropriateness "could not be ascertained with certainty"; "Consensus could
# not be reached regarding the appropriateness of sleep durations in the 6-7
# hour range, but the median vote indicated this duration was in the
# inappropriate range". https://pmc.ncbi.nlm.nih.gov/articles/PMC4513271/
# So the consensus places the short-sleep edge in [6, 7] h, with the median
# vote leaning to 7 h, and leaves the 9 h edge open on both sides.
# Judgment: DURATION_THRESHOLD_SD_H = 1/sqrt(12) = 0.289 h, the SD of a uniform
# error over one 1 h voting bin, on both edges. On the 9 h edge that matches
# "could not be ascertained". On the 7 h edge a symmetric prior puts half its
# mass above 7 h, which the 7-9 h consensus rules out, so near 7 h it gives
# more burden than any prior inside [6, 7]. The one-sided Uniform[6, 7] prior
# (threshold_prior="one_sided") keeps to both consensus edges but ignores the
# median vote, so it gives less burden than a prior leaning to 7 h. The two
# bracket the evidence. The default is the symmetric prior, because the 7 h
# edge is a rounded guideline that short sleep can miss on either side.
DURATION_THRESHOLD_SD_H = 1.0 / math.sqrt(12.0)
# Lower end of the one-sided short-sleep threshold prior: the consensus that
# 6 h or less is inappropriate (PMC4513271, above). Judgment: the panel gives
# no shape inside [6, 7], so the one-sided prior is uniform there.
SHORT_SLEEP_THRESHOLD_ONE_SIDED_LOW_H = 6.0


def _duration_burden(duration_hours: Optional[float]) -> float:
    if duration_hours is None:
        return 0.0
    if duration_hours < SHORT_SLEEP_THRESHOLD_H:
        return _clamp((SHORT_SLEEP_THRESHOLD_H - duration_hours) / SHORT_SLEEP_RAMP_H)
    if duration_hours > LONG_SLEEP_THRESHOLD_H:
        return _clamp((duration_hours - LONG_SLEEP_THRESHOLD_H) / LONG_SLEEP_RAMP_H)
    return 0.0


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _expected_positive_part(mean: float, sd: float) -> float:
    """E[max(0, X)] for X ~ Normal(mean, sd^2), sd > 0.

    E[max(0, X)] = mean * Phi(mean / sd) + sd * phi(mean / sd).
    """
    z = mean / sd
    return max(0.0, mean * _normal_cdf(z) + sd * _normal_pdf(z))


def _expected_ramp(gap_mean: float, gap_sd: float, width: float) -> float:
    """E[clamp(G / width, 0, 1)] for G ~ Normal(gap_mean, gap_sd^2).

    clamp(g / w, 0, 1) = (max(0, g) - max(0, g - w)) / w, and each positive
    part has the closed-form normal expectation above.
    """
    if gap_sd <= 0.0:
        return _clamp(gap_mean / width)
    return _clamp(
        (
            _expected_positive_part(gap_mean, gap_sd)
            - _expected_positive_part(gap_mean - width, gap_sd)
        )
        / width
    )


def _positive_part_antiderivative(mean: float, sd: float) -> float:
    """Q(mean) with dQ/dmean = E[max(0, X)], X ~ Normal(mean, sd^2), Q(-inf) = 0.

    With u = mean / sd: Q = sd^2 ((u^2 + 1) / 2 Phi(u) + u / 2 phi(u)), whose
    derivative is mean Phi(u) + sd phi(u). At sd = 0, Q = max(0, mean)^2 / 2.
    """
    if sd <= 0.0:
        return 0.5 * max(0.0, mean) ** 2
    u = mean / sd
    return sd * sd * (0.5 * (u * u + 1.0) * _normal_cdf(u) + 0.5 * u * _normal_pdf(u))


def _expected_ramp_uniform_shift(
    gap_low: float, gap_high: float, noise_sd: float, width: float
) -> float:
    """E[clamp(G / width, 0, 1)] for G = U + N, U ~ Uniform[gap_low, gap_high]
    and N ~ Normal(0, noise_sd^2) independent.

    Averaging the normal ramp expectation over U integrates each positive part,
    so E = [Q(b) - Q(a) - Q(b - w) + Q(a - w)] / (w (b - a)) with Q above.
    """
    if gap_high - gap_low <= 0.0:
        return _expected_ramp(gap_low, noise_sd, width)
    q = _positive_part_antiderivative
    return _clamp(
        (
            q(gap_high, noise_sd)
            - q(gap_low, noise_sd)
            - q(gap_high - width, noise_sd)
            + q(gap_low - width, noise_sd)
        )
        / (width * (gap_high - gap_low))
    )


def expected_duration_burden(
    duration_hours: Optional[float],
    duration_sd_hours: Optional[float] = None,
    *,
    threshold_sd_hours: float = DURATION_THRESHOLD_SD_H,
    threshold_prior: DurationThresholdPrior = DEFAULT_DURATION_THRESHOLD_PRIOR,
    short_threshold_low_hours: float = SHORT_SLEEP_THRESHOLD_ONE_SIDED_LOW_H,
) -> float:
    """Expected duration burden with uncertain habitual duration and thresholds.

    Habitual duration H ~ Normal(duration_hours, duration_sd_hours^2) and each
    threshold T ~ Normal(T0, threshold_sd_hours^2), independent. The short-sleep
    ramp depends only on T - H ~ Normal(7 - mu, sd_H^2 + sd_T^2), the long-sleep
    ramp only on H - 9, so the expectation of the hinge is the sum of two
    closed-form normal ramp expectations. It is smooth in the mean, has no kink
    at 7 h, and equals the point hinge when both SDs are zero.

    ``threshold_prior="one_sided"`` replaces the short-sleep prior with
    T ~ Uniform[short_threshold_low_hours, 7], so T - H is a uniform shift plus
    Normal(0, sd_H^2); the 9 h edge keeps its normal prior. It is still smooth
    in the mean (no kink at 7 h), and with sd_H zero its short-sleep part is
    zero from 7 h up.
    """
    if threshold_prior not in DURATION_THRESHOLD_PRIORS:
        raise ValueError(f"Unknown duration threshold prior: {threshold_prior}")
    if duration_hours is None:
        return 0.0
    sd_h = 0.0 if duration_sd_hours is None else float(duration_sd_hours)
    sd_t = float(threshold_sd_hours)
    if not (math.isfinite(sd_h) and sd_h >= 0.0):
        raise ValueError("duration_sd_hours must be a finite number >= 0")
    if not (math.isfinite(sd_t) and sd_t >= 0.0):
        raise ValueError("threshold_sd_hours must be a finite number >= 0")
    total_sd = math.hypot(sd_h, sd_t)
    mean = float(duration_hours)
    if threshold_prior == "one_sided":
        low = float(short_threshold_low_hours)
        if not (math.isfinite(low) and low <= SHORT_SLEEP_THRESHOLD_H):
            raise ValueError("short_threshold_low_hours must be finite and <= 7 h")
        return _clamp(
            _expected_ramp_uniform_shift(
                low - mean, SHORT_SLEEP_THRESHOLD_H - mean, sd_h, SHORT_SLEEP_RAMP_H
            )
            + _expected_ramp(mean - LONG_SLEEP_THRESHOLD_H, total_sd, LONG_SLEEP_RAMP_H)
        )
    if total_sd == 0.0:
        return _duration_burden(duration_hours)
    return _clamp(
        _expected_ramp(SHORT_SLEEP_THRESHOLD_H - mean, total_sd, SHORT_SLEEP_RAMP_H)
        + _expected_ramp(mean - LONG_SLEEP_THRESHOLD_H, total_sd, LONG_SLEEP_RAMP_H)
    )


def short_threshold_moments(
    threshold_prior: DurationThresholdPrior = DEFAULT_DURATION_THRESHOLD_PRIOR,
    *,
    threshold_sd_hours: float = DURATION_THRESHOLD_SD_H,
    short_threshold_low_hours: float = SHORT_SLEEP_THRESHOLD_ONE_SIDED_LOW_H,
) -> Tuple[float, float]:
    """Mean and SD of the short-sleep threshold under the chosen prior."""
    if threshold_prior not in DURATION_THRESHOLD_PRIORS:
        raise ValueError(f"Unknown duration threshold prior: {threshold_prior}")
    if threshold_prior == "symmetric":
        return SHORT_SLEEP_THRESHOLD_H, float(threshold_sd_hours)
    low = float(short_threshold_low_hours)
    width = SHORT_SLEEP_THRESHOLD_H - low
    return (low + SHORT_SLEEP_THRESHOLD_H) / 2.0, width / math.sqrt(12.0)


def duration_burden(
    duration_hours: Optional[float],
    duration_sd_hours: Optional[float] = None,
    *,
    mode: DurationBurdenMode = DEFAULT_DURATION_BURDEN_MODE,
    threshold_sd_hours: float = DURATION_THRESHOLD_SD_H,
    threshold_prior: DurationThresholdPrior = DEFAULT_DURATION_THRESHOLD_PRIOR,
) -> float:
    """Duration component burden under the chosen construct.

    ``mode="point"`` is the pre-2026-11-29 hinge at the point estimate (it
    ignores both SDs and the threshold prior); ``mode="expected"`` is
    :func:`expected_duration_burden`.
    """
    if threshold_prior not in DURATION_THRESHOLD_PRIORS:
        raise ValueError(f"Unknown duration threshold prior: {threshold_prior}")
    if mode == "point":
        return _duration_burden(duration_hours)
    if mode == "expected":
        return expected_duration_burden(
            duration_hours,
            duration_sd_hours,
            threshold_sd_hours=threshold_sd_hours,
            threshold_prior=threshold_prior,
        )
    raise ValueError(f"Unknown duration burden mode: {mode}")


def _continuity_burden(
    waso_min: Optional[float], latency_min: Optional[float]
) -> float:
    waso = _clamp(((waso_min or 0.0) - 20.0) / 40.0)
    latency = _clamp(((latency_min or 0.0) - 20.0) / 30.0)
    return _clamp(0.7 * waso + 0.3 * latency)


def _quality_burden(sleep_quality_score: Optional[float]) -> float:
    if sleep_quality_score is None:
        return 0.0
    return _clamp((85.0 - sleep_quality_score) / 25.0)


def _regularity_burden(
    routine_score: Optional[float],
    social_jetlag_min: Optional[float],
) -> float:
    routine = _clamp((85.0 - (routine_score or 85.0)) / 25.0)
    jetlag = _clamp(((social_jetlag_min or 0.0) - 20.0) / 60.0)
    return _clamp(0.7 * routine + 0.3 * jetlag)


def _daytime_burden(
    recovery_score: Optional[float], sleep_debt_min: Optional[float]
) -> float:
    recovery = _clamp((65.0 - (recovery_score or 65.0)) / 20.0)
    debt = _clamp(((sleep_debt_min or 0.0) - 30.0) / 150.0)
    return _clamp(0.8 * recovery + 0.2 * debt)


def _breathing_burden(
    spo2: Optional[float],
    snore_pct: Optional[float],
) -> float:
    oxygen = _clamp((96.0 - (spo2 or 96.0)) / 4.0)
    snore = _clamp(((snore_pct or 0.0) - 5.0) / 20.0)
    return _clamp(0.7 * oxygen + 0.3 * snore)


def estimate_airway_response_signal(
    pre: Optional[SleepMetrics],
    post: Optional[SleepMetrics],
) -> float:
    """Estimate how strongly an airway-targeted trial appears to have helped."""
    if pre is None or post is None:
        return 0.0

    def improvement(
        before: Optional[float], after: Optional[float], scale: float
    ) -> float:
        if before is None or after is None:
            return 0.0
        return _clamp((after - before) / scale)

    oxygen = improvement(pre.spo2, post.spo2, 1.0)
    snore = improvement(pre.snore_pct, post.snore_pct, -5.0)
    latency = improvement(pre.latency_min, post.latency_min, -20.0)
    waso = improvement(pre.waso_min, post.waso_min, -20.0)
    quality = improvement(pre.sleep_quality_score, post.sleep_quality_score, 20.0)

    return _clamp(
        0.15 * oxygen + 0.20 * snore + 0.15 * latency + 0.15 * waso + 0.10 * quality
    )


def _estimate_airway_contributors(
    metrics: SleepMetrics,
    burdens: Mapping[str, float],
) -> AirwayContributorEstimate:
    response_signal = _clamp(metrics.airway_response_signal or 0.0)
    breathing_burden = float(burdens.get("breathing", 0.0))
    snore_signal = _clamp(((metrics.snore_pct or 0.0) - 5.0) / 15.0)

    upper_airway = _clamp(
        0.08 + 0.45 * breathing_burden + 0.10 * snore_signal + 0.35 * response_signal
    )
    nasal_inflammation = _clamp(0.05 + 0.30 * breathing_burden + 0.45 * response_signal)
    mucus = _clamp(
        0.02 + 0.12 * breathing_burden + 0.08 * snore_signal + 0.18 * response_signal
    )

    return AirwayContributorEstimate(
        upper_airway_probability=upper_airway,
        nasal_inflammation_probability=nasal_inflammation,
        mucus_probability=mucus,
        response_signal=response_signal,
    )


def estimate_sleep_burden(
    metrics: SleepMetrics,
    *,
    breathing_mortality_gate_override: Optional[float] = None,
    duration_burden_mode: DurationBurdenMode = DEFAULT_DURATION_BURDEN_MODE,
    duration_threshold_prior: DurationThresholdPrior = (
        DEFAULT_DURATION_THRESHOLD_PRIOR
    ),
) -> SleepBurdenEstimate:
    """Estimate annual direct QALY burden from a sleep phenotype.

    The duration component is the expected hinge over the uncertainty in
    ``metrics.duration_sd_hours`` and the 7 h / 9 h thresholds by default;
    ``duration_burden_mode="point"`` restores the point hinge, and
    ``duration_threshold_prior`` picks the prior on the 7 h edge.
    """
    burdens = {
        "duration": duration_burden(
            metrics.duration_hours,
            metrics.duration_sd_hours,
            mode=duration_burden_mode,
            threshold_prior=duration_threshold_prior,
        ),
        "continuity": _continuity_burden(metrics.waso_min, metrics.latency_min),
        "quality": _quality_burden(metrics.sleep_quality_score),
        "regularity": _regularity_burden(
            metrics.routine_score, metrics.social_jetlag_min
        ),
        "daytime": _daytime_burden(metrics.recovery_score, metrics.sleep_debt_min),
        "breathing": _breathing_burden(metrics.spo2, metrics.snore_pct),
    }
    losses = {
        component: burden * COMPONENT_MAX_ANNUAL_QALY_LOSS[component]
        for component, burden in burdens.items()
    }
    gate = breathing_mortality_gate_for_rei(None, breathing_mortality_gate_override)
    mortality_signal = _sleep_mortality_signal(burdens, gate)
    airway = _estimate_airway_contributors(metrics, burdens)
    return SleepBurdenEstimate(
        component_burdens=burdens,
        component_losses=losses,
        annual_qaly_loss=sum(losses.values()),
        mortality_signal=mortality_signal,
        airway=airway,
        component_utility_weight_ids=dict(SLEEP_COMPONENT_UTILITY_WEIGHT_IDS),
        breathing_mortality_gate=gate,
    )


def _study_breathing_burden(study: SleepStudyResult) -> float:
    """Translate a sleep-study result into a breathing-burden signal."""
    if study.rei < 5.0:
        severity_core = 0.10 * _clamp(study.rei / 5.0)
    elif study.rei < 15.0:
        severity_core = 0.25 + 0.25 * _clamp((study.rei - 5.0) / 10.0)
    elif study.rei < 30.0:
        severity_core = 0.50 + 0.30 * _clamp((study.rei - 15.0) / 15.0)
    else:
        severity_core = 0.80 + 0.20 * _clamp((study.rei - 30.0) / 30.0)

    mean_oxygen_signal = _clamp(((97.0 - (study.mean_spo2 or 97.0)) / 3.0))
    nadir_oxygen_signal = _clamp(((95.0 - (study.nadir_spo2 or 95.0)) / 6.0))

    underestimation_multiplier = 1.0
    if study.study_type.lower() == "home":
        underestimation_multiplier += 0.08

    burden = severity_core + 0.06 * mean_oxygen_signal + 0.10 * nadir_oxygen_signal
    return _clamp(burden * underestimation_multiplier)


def apply_sleep_study(
    estimate: SleepBurdenEstimate,
    study: Optional[SleepStudyResult],
    *,
    breathing_mortality_gate_override: Optional[float] = None,
) -> SleepBurdenEstimate:
    """Update a wearable-derived sleep phenotype with diagnostic study evidence."""
    if study is None:
        if breathing_mortality_gate_override is not None:
            gate = breathing_mortality_gate_for_rei(
                None, breathing_mortality_gate_override
            )
            return replace(
                estimate,
                mortality_signal=_sleep_mortality_signal(
                    estimate.component_burdens, gate
                ),
                breathing_mortality_gate=gate,
            )
        return estimate

    burdens = dict(estimate.component_burdens)
    losses = dict(estimate.component_losses)

    study_breathing_burden = _study_breathing_burden(study)
    burdens["breathing"] = max(
        float(burdens.get("breathing", 0.0)),
        0.25 * float(burdens.get("breathing", 0.0)) + 0.75 * study_breathing_burden,
    )
    losses["breathing"] = (
        burdens["breathing"] * COMPONENT_MAX_ANNUAL_QALY_LOSS["breathing"]
    )

    gate = breathing_mortality_gate_for_rei(
        study.rei, breathing_mortality_gate_override
    )
    mortality_signal = _sleep_mortality_signal(burdens, gate)

    airway = estimate.airway
    response_signal = float(airway.response_signal) if airway is not None else 0.0
    total_events = max(
        1,
        int(study.obstructive_apneas or 0)
        + int(study.hypopneas or 0)
        + int(study.central_apneas or 0)
        + int(study.mixed_apneas or 0),
    )
    obstructive_fraction = (
        int(study.obstructive_apneas or 0) + int(study.hypopneas or 0)
    ) / total_events
    severity_fraction = _clamp(study.rei / 15.0)
    upper_airway_probability = _clamp(
        0.40
        + 0.30 * severity_fraction
        + 0.15 * response_signal
        + 0.10 * obstructive_fraction
    )
    nasal_inflammation_probability = _clamp(
        0.12 + 0.10 * severity_fraction + 0.25 * response_signal
    )
    mucus_probability = _clamp(0.03 + 0.08 * response_signal + 0.05 * severity_fraction)

    return SleepBurdenEstimate(
        component_burdens=burdens,
        component_losses=losses,
        annual_qaly_loss=sum(losses.values()),
        mortality_signal=mortality_signal,
        airway=AirwayContributorEstimate(
            upper_airway_probability=upper_airway_probability,
            nasal_inflammation_probability=nasal_inflammation_probability,
            mucus_probability=mucus_probability,
            response_signal=response_signal,
        ),
        component_utility_weight_ids=(
            dict(estimate.component_utility_weight_ids)
            if estimate.component_utility_weight_ids
            else dict(SLEEP_COMPONENT_UTILITY_WEIGHT_IDS)
        ),
        breathing_mortality_gate=gate,
    )


def sleep_utility_lineage(
    estimate: SleepBurdenEstimate,
    component_filter: Mapping[str, float] | None = None,
) -> Dict[str, dict[str, object]]:
    """Return source utility weights for sleep components used in a QALY estimate."""
    lineage: Dict[str, dict[str, object]] = {}
    component_ids = (
        estimate.component_utility_weight_ids
        if estimate.component_utility_weight_ids
        else SLEEP_COMPONENT_UTILITY_WEIGHT_IDS
    )
    for component, weight_id in component_ids.items():
        if (
            component_filter is not None
            and float(component_filter.get(component, 0.0)) <= 0
        ):
            continue
        weight = PUBLIC_HEALTH_UTILITY_WEIGHTS[weight_id]
        annual_loss = float(estimate.component_losses.get(component, 0.0))
        lineage[component] = {
            "utility_weight_id": weight.id,
            "label": weight.label,
            "instrument": weight.instrument,
            "reference_case_status": weight.reference_case_status,
            "utility_decrement": weight.utility_decrement,
            "source_url": weight.source_url,
            "citation": weight.citation,
            "component_annual_loss": round(annual_loss, 6),
            "component_burden": round(
                float(estimate.component_burdens.get(component, 0.0)), 6
            ),
        }
    return lineage


def estimate_sleep_relief_annual_qaly(
    estimate: SleepBurdenEstimate,
    component_relief: Mapping[str, float],
) -> float:
    """Map intervention-specific sleep component relief into annual QALY benefit."""
    relief = 0.0
    for component, fraction in component_relief.items():
        if component not in estimate.component_losses:
            continue
        relief += estimate.component_losses[component] * _clamp(float(fraction))
    return relief


def counterfactual_component_relief(
    baseline: SleepMetrics,
    counterfactual: SleepMetrics,
    components: Sequence[str],
    *,
    duration_burden_mode: DurationBurdenMode = DEFAULT_DURATION_BURDEN_MODE,
    duration_threshold_prior: DurationThresholdPrior = (
        DEFAULT_DURATION_THRESHOLD_PRIOR
    ),
) -> Dict[str, float]:
    """Relief fractions ``1 - b(counterfactual) / b(baseline)`` per component.

    For an item whose evidence is a change in a measured sleep metric (minutes
    of WASO, hours of sleep), the relief is what the engine's own burden
    functions give for the metrics with and without the change, under the
    same duration-burden switches as the baseline. A component with no
    baseline burden gets 0. The fraction is clamped to [0, 1] like every
    other relief fraction: a change that would raise a burden earns 0 here,
    not a harm.
    """
    before = estimate_sleep_burden(
        baseline,
        duration_burden_mode=duration_burden_mode,
        duration_threshold_prior=duration_threshold_prior,
    ).component_burdens
    after = estimate_sleep_burden(
        counterfactual,
        duration_burden_mode=duration_burden_mode,
        duration_threshold_prior=duration_threshold_prior,
    ).component_burdens
    relief: Dict[str, float] = {}
    for component in components:
        if component not in before:
            raise ValueError(f"Unknown sleep component: {component}")
        start = float(before[component])
        relief[component] = (
            0.0 if start <= 0.0 else _clamp(1.0 - float(after[component]) / start)
        )
    return relief


def estimate_airway_target_multiplier(
    estimate: Optional[SleepBurdenEstimate],
    target_weights: Optional[Mapping[str, float]],
) -> float:
    """Map latent airway contributors into an intervention-specific effect multiplier."""
    if not target_weights:
        return 1.0
    if estimate is None or estimate.airway is None:
        return DEFAULT_AIRWAY_TARGET_MULTIPLIER

    airway = estimate.airway
    lookup = {
        "upper_airway": airway.upper_airway_probability,
        "nasal_inflammation": airway.nasal_inflammation_probability,
        "mucus": airway.mucus_probability,
    }
    denom = sum(max(0.0, float(weight)) for weight in target_weights.values())
    if denom <= 0:
        return DEFAULT_AIRWAY_TARGET_MULTIPLIER
    numerator = sum(
        max(0.0, float(weight)) * lookup.get(target, DEFAULT_AIRWAY_TARGET_MULTIPLIER)
        for target, weight in target_weights.items()
    )
    return _clamp(numerator / denom)


def effective_sleep_component_relief(
    estimate: Optional[SleepBurdenEstimate],
    component_relief: Mapping[str, float],
    airway_target_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Scale sleep-component relief by the relevant airway phenotype when needed."""
    multiplier = estimate_airway_target_multiplier(estimate, airway_target_weights)
    return {
        component: _clamp(float(fraction) * multiplier)
        for component, fraction in component_relief.items()
    }


def estimate_sleep_mortality_relief_fraction(
    estimate: SleepBurdenEstimate,
    component_relief: Mapping[str, float],
) -> float:
    """Fraction of the current sleep mortality signal relieved by an intervention."""
    denominator = 0.0
    numerator = 0.0
    for component, weight in mortality_component_weights(
        estimate.breathing_mortality_gate
    ).items():
        burden = float(estimate.component_burdens.get(component, 0.0))
        denominator += weight * burden
        numerator += (
            weight * burden * _clamp(float(component_relief.get(component, 0.0)))
        )
    if denominator <= 0:
        return 0.0
    return _clamp(numerator / denominator)


def sleep_baseline_mortality_multiplier(
    estimate: Optional[SleepBurdenEstimate],
) -> float:
    """Translate the latent sleep mortality signal into a modest baseline hazard multiplier."""
    if estimate is None:
        return 1.0
    return float(
        math.exp(
            math.log(EXTREME_SLEEP_MORTALITY_HR)
            * CONSUMER_SLEEP_MORTALITY_TRANSPORT
            * _clamp(estimate.mortality_signal)
        )
    )


def sleep_intervention_mortality_hr_multiplier(
    estimate: Optional[SleepBurdenEstimate],
    component_relief: Mapping[str, float],
) -> float:
    """Relative hazard multiplier from relieving part of the user's sleep mortality burden."""
    if estimate is None or not component_relief:
        return 1.0
    baseline_multiplier = sleep_baseline_mortality_multiplier(estimate)
    relief_fraction = estimate_sleep_mortality_relief_fraction(
        estimate, component_relief
    )
    if baseline_multiplier <= 1.0 or relief_fraction <= 0:
        return 1.0
    return float(math.exp(-math.log(baseline_multiplier) * relief_fraction))


def sleep_component_overlap_multipliers(
    estimate: SleepBurdenEstimate,
) -> Dict[str, float]:
    """Map unmet sleep-component burden into overlap-penalty multipliers."""
    multipliers: Dict[str, float] = {}
    for component, tag in SLEEP_COMPONENT_BENEFIT_TAGS.items():
        burden = float(estimate.component_burdens.get(component, 0.0))
        multipliers[tag] = round(max(0.55, 1.0 - 0.75 * burden), 3)
    return multipliers


def sleep_support_overlap_multiplier(estimate: SleepBurdenEstimate) -> float:
    """Lower multiplier means less overlap penalty because there is more unmet need."""
    burdens = estimate.component_burdens
    headroom = (
        0.45 * burdens["daytime"]
        + 0.25 * burdens["duration"]
        + 0.15 * burdens["continuity"]
        + 0.15 * burdens["regularity"]
    )
    return round(max(0.55, 1.0 - 0.35 * headroom), 3)
