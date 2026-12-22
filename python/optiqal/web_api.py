"""Shared payload handlers for Optiqal web-facing baseline and frontier APIs."""

from __future__ import annotations

import math
from typing import Any, Dict, Literal, Optional

# Import from defining submodules, never the optiqal package root: this module
# is itself imported during package __init__, so a root import would create a
# cycle that only resolves for some __init__ import orders.
from optiqal.analyzer import AnalysisConfig, analyze
from optiqal.bundles import marginal_purchase_cost, purchase_cost
from optiqal.catalog import (
    CATALOG_EXERCISE_MODELS,
    PublicPolicy,
    build_public_policy_spec,
    get_catalog,
    has_meaningful_public_airway_signal,
    has_meaningful_public_nasal_dryness_signal,
    has_meaningful_public_osa_therapy_signal,
    is_publicly_rankable,
    public_display_category,
    public_display_name,
    public_rankability_reason,
    public_recommendation_lane,
)
from optiqal.combination import rank_interventions_by_marginal_cost_per_qaly
from optiqal.decision_states import (
    build_public_sleep_decision_sequence,
    build_public_sleep_decision_specs,
    evaluate_decision_states,
)
from optiqal.defaults import DEFAULT_QALY_DISCOUNT_RATE
from optiqal.lifecycle import (
    CONDITION_DECREMENTS,
    get_mortality_rate,
    get_quality_weight,
)
from optiqal.profile import (
    ACTIVITY_MORTALITY_RR,
    BMI_MORTALITY_RR,
    DIABETES_MORTALITY_RR,
    HYPERTENSION_MORTALITY_RR,
    SMOKING_MORTALITY_RR,
    Profile,
)
from optiqal.report import (
    serialize_decision_sequence,
    serialize_decision_state_evaluations,
)
from optiqal.sleep import (
    DEFAULT_DURATION_BURDEN_MODE,
    DEFAULT_DURATION_THRESHOLD_PRIOR,
    DurationBurdenMode,
    DurationThresholdPrior,
    SleepMetrics,
    estimate_sleep_burden,
    sleep_baseline_mortality_multiplier,
)
from optiqal.stack_interactions import (
    DEFAULT_OVERLAP_ORDER,
    OverlapOrder,
    build_stack_interaction_penalty_fn,
)

Sex = Literal["male", "female"]

CALIBRATION_BY_AGE_SEX: dict[str, dict[str, float]] = {
    "18-24": {"male": 1.8136, "female": 1.8746},
    "25-34": {"male": 2.4368, "female": 2.4272},
    "35-44": {"male": 2.6050, "female": 2.5871},
    "45-54": {"male": 2.7883, "female": 3.0324},
    "55-64": {"male": 3.0901, "female": 2.9073},
    "65-74": {"male": 2.9299, "female": 3.0071},
    "75-84": {"male": 2.8262, "female": 2.9369},
}
CALIBRATION_BY_SEX = {"male": 2.6415, "female": 2.6912}
AGE_GROUP_BOUNDS = [
    (18, 24, "18-24"),
    (25, 34, "25-34"),
    (35, 44, "35-44"),
    (45, 54, "45-54"),
    (55, 64, "55-64"),
    (65, 74, "65-74"),
    (75, 84, "75-84"),
]
MAX_AGE = 110
ACCESS_COVERAGE_RANK = {"likely": 0, "na": 0, "mixed": 1, "unlikely": 2}
ACCESS_FRICTION_RANK = {"low": 0, "medium": 1, "high": 2}


def _clean_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _bounded_number(value: Any, *, name: str, low: float, high: float) -> float:
    """Coerce ``value`` to a float and require it within [low, high].

    Defence-in-depth: the TypeScript contract validates these bounds first, but
    the FastAPI engine can be reached directly, where an out-of-range age drives
    an effectively unbounded life-table loop and a zero height divides by zero.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if math.isnan(number) or math.isinf(number) or not (low <= number <= high):
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def _optional_bounded_number(
    value: Any, *, name: str, low: float, high: float
) -> Optional[float]:
    if value in (None, ""):
        return None
    return _bounded_number(value, name=name, low=low, high=high)


def _bounded_simulations(value: Any, *, default: int = 5000, cap: int = 20000) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(cap, number))


def _bmi_category(weight_kg: float, height_cm: float) -> str:
    bmi = weight_kg / ((height_cm / 100.0) ** 2)
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "overweight"
    if bmi < 35:
        return "obese"
    return "severely_obese"


def _sexes(value: str) -> list[Sex]:
    if value == "other":
        return ["male", "female"]
    return [value if value in {"male", "female"} else "male"]  # type: ignore[list-item]


def _build_sleep_metrics(
    payload: Dict[str, Any], fallback_duration: Optional[float] = None
) -> Optional[SleepMetrics]:
    fields = {
        "duration_hours": _optional_bounded_number(
            payload.get("duration_hours"), name="duration_hours", low=0, high=24
        )
        if payload.get("duration_hours") not in (None, "")
        else fallback_duration,
        "recovery_score": _optional_bounded_number(
            payload.get("recovery_score"), name="recovery_score", low=0, high=100
        ),
        "sleep_quality_score": _optional_bounded_number(
            payload.get("sleep_quality_score"),
            name="sleep_quality_score",
            low=0,
            high=100,
        ),
        "waso_min": _optional_bounded_number(
            payload.get("waso_min"), name="waso_min", low=0, high=1440
        ),
        "routine_score": _optional_bounded_number(
            payload.get("routine_score"), name="routine_score", low=0, high=100
        ),
        "social_jetlag_min": _optional_bounded_number(
            payload.get("social_jetlag_min"),
            name="social_jetlag_min",
            low=0,
            high=1440,
        ),
        "latency_min": _optional_bounded_number(
            payload.get("latency_min"), name="latency_min", low=0, high=1440
        ),
        "breathing_score": _optional_bounded_number(
            payload.get("breathing_score"), name="breathing_score", low=0, high=1
        ),
        "spo2": _optional_bounded_number(
            payload.get("spo2"), name="spo2", low=0, high=100
        ),
        "snore_pct": _optional_bounded_number(
            payload.get("snore_pct"), name="snore_pct", low=0, high=100
        ),
        "sleep_debt_min": _optional_bounded_number(
            payload.get("sleep_debt_min"), name="sleep_debt_min", low=0, high=1440
        ),
        "airway_response_signal": _optional_bounded_number(
            payload.get("airway_response_signal"),
            name="airway_response_signal",
            low=0,
            high=1,
        ),
    }
    if not any(value is not None for value in fields.values()):
        return None
    return SleepMetrics(**fields)


def _request_sleep_metrics(
    profile_payload: Dict[str, Any], sleep_payload: Dict[str, Any]
) -> Optional[SleepMetrics]:
    """The one reading of a request's sleep inputs, shared by both endpoints.

    The profile's ``sleep_hours_per_night`` is validated on every request and
    supplies the duration whenever ``sleep_metrics`` omits ``duration_hours``,
    so adding other sleep metrics never discards the reported sleep duration.

    A request carries no device data, so a reported duration is taken at face
    value on the self-report scale: ``duration_sd_hours`` stays None, which
    the expected duration burden reads as sd_H = 0. Only the threshold prior
    then spreads the duration burden.
    """
    sleep_hours = _optional_bounded_number(
        profile_payload.get("sleep_hours_per_night"),
        name="sleep_hours_per_night",
        low=0,
        high=24,
    )
    return _build_sleep_metrics(sleep_payload, sleep_hours)


def _get_calibration_factor(age: int, sex: Sex) -> float:
    for min_age, max_age, label in AGE_GROUP_BOUNDS:
        if min_age <= age <= max_age:
            return CALIBRATION_BY_AGE_SEX[label][sex]
    return CALIBRATION_BY_SEX[sex]


def _condition_quality_decrement(has_diabetes: bool, has_hypertension: bool) -> float:
    decrement = 0.0
    if has_diabetes:
        decrement += float(CONDITION_DECREMENTS["diabetes"])
    if has_hypertension:
        decrement += float(CONDITION_DECREMENTS["hypertension"])
    return decrement


def _annual_survival(
    *,
    age: int,
    sex: Sex,
    mortality_multiplier: float,
) -> list[float]:
    """Survival from ``age`` to the start of each projection year.

    Entry ``year`` is the probability of being alive at age ``age + year``.
    The series always runs to ``MAX_AGE`` without truncation, so the series for
    different sexes share one annual age grid and can be mixed entry by entry.
    """
    survival = 1.0
    series: list[float] = []
    for year in range(max(0, MAX_AGE - age + 1)):
        series.append(survival)
        base_qx = min(get_mortality_rate(age + year, sex) * mortality_multiplier, 0.99)
        survival *= 1.0 - base_qx
    return series


def _mix_survival(series: list[list[float]]) -> list[float]:
    """Equal-weight mixture of cohorts that are equally sized at the start age.

    Each entry is the share of the combined cohort still alive, so the mixture
    stays a non-increasing survival curve; its composition shifts toward the
    longer-lived cohort with age. A single series passes through with its
    values unchanged.
    """
    return [sum(values) / len(values) for values in zip(*series)]


def _calculate_projection(
    *,
    age: int,
    survival_by_year: list[float],
    quality_decrement: float,
    discount_rate: float,
) -> dict[str, Any]:
    remaining_life_expectancy = 0.0
    remaining_qalys = 0.0
    # Discounted QALYs accrued while alive (NOT survival-weighted): the lifetime
    # QALYs realized by someone who dies in a given year. Used for the interval.
    realized_qalys = 0.0
    current_quality_weight = max(0.0, get_quality_weight(age) - quality_decrement)
    curve: list[dict[str, float]] = []

    # Age-at-death prediction interval, captured as cumulative survival decays.
    # When survival first falls to <= t, ~(1 - t) of the cohort has died by this
    # age, so that year is the (1 - t) percentile of age at death.
    death_targets = {"p10": 0.90, "p50": 0.50, "p90": 0.10}
    le_at: dict[str, float] = {}
    qalys_at: dict[str, float] = {}
    last_year = 0

    for year, survival in enumerate(survival_by_year):
        # The projection ends once under 0.1% of the cohort is still alive.
        if survival < 0.001:
            break
        current_age = age + year
        quality_weight = max(0.0, get_quality_weight(current_age) - quality_decrement)
        discount = 1.0 / ((1.0 + discount_rate) ** year)
        expected_qaly = survival * quality_weight * discount

        remaining_life_expectancy += survival
        remaining_qalys += expected_qaly
        realized_qalys += quality_weight * discount

        for key, threshold in death_targets.items():
            if key not in le_at and survival <= threshold:
                le_at[key] = float(year)
                qalys_at[key] = float(realized_qalys)

        if year == 0 or current_age % 5 == 0 or survival < 0.02:
            curve.append(
                {
                    "age": float(current_age),
                    "survival_probability": float(survival),
                    "quality_weight": float(quality_weight),
                    "expected_qaly": float(expected_qaly),
                }
            )

        last_year = year

    # Percentiles not reached within the horizon clamp to the horizon end.
    for key in death_targets:
        le_at.setdefault(key, float(last_year))
        qalys_at.setdefault(key, float(realized_qalys))

    return {
        "remaining_life_expectancy": remaining_life_expectancy,
        "expected_death_age": age + remaining_life_expectancy,
        "remaining_qalys": remaining_qalys,
        "current_quality_weight": current_quality_weight,
        "curve": curve,
        "remaining_life_expectancy_ci": [le_at["p10"], le_at["p90"]],
        "expected_death_age_ci": [age + le_at["p10"], age + le_at["p90"]],
        "remaining_qalys_ci": [qalys_at["p10"], qalys_at["p90"]],
    }


def build_baseline_response(
    payload: Dict[str, Any],
    *,
    duration_burden_mode: DurationBurdenMode = DEFAULT_DURATION_BURDEN_MODE,
    duration_threshold_prior: DurationThresholdPrior = (
        DEFAULT_DURATION_THRESHOLD_PRIOR
    ),
) -> dict[str, Any]:
    """Baseline life expectancy and QALYs for one request.

    ``duration_burden_mode`` and ``duration_threshold_prior`` select the sleep
    duration burden (see :func:`optiqal.sleep.estimate_sleep_burden`);
    ``duration_burden_mode="point"`` reproduces the pre-2026-11-29 output.
    """
    profile_payload = payload.get("profile") or {}
    sleep_payload = payload.get("sleep_metrics") or {}

    age = int(_bounded_number(profile_payload["age"], name="age", low=0, high=120))
    sex_value = str(profile_payload.get("sex", "male"))
    weight_kg = _bounded_number(
        profile_payload["weight_kg"], name="weight_kg", low=20, high=500
    )
    height_cm = _bounded_number(
        profile_payload["height_cm"], name="height_cm", low=50, high=275
    )
    smoker = bool(profile_payload.get("smoker"))
    has_diabetes = bool(profile_payload.get("has_diabetes"))
    has_hypertension = bool(profile_payload.get("has_hypertension"))
    activity_level = str(profile_payload.get("activity_level", "light"))

    bmi_category = _bmi_category(weight_kg, height_cm)
    # Web sd_H = 0: the request's duration has no measurement SD (see
    # _request_sleep_metrics), so the expected burden uses the threshold prior
    # alone.
    sleep_metrics = _request_sleep_metrics(profile_payload, sleep_payload)
    sleep_estimate = (
        estimate_sleep_burden(
            sleep_metrics,
            duration_burden_mode=duration_burden_mode,
            duration_threshold_prior=duration_threshold_prior,
        )
        if sleep_metrics is not None
        else None
    )
    sleep_multiplier = sleep_baseline_mortality_multiplier(sleep_estimate)

    lifestyle_multiplier = (
        float(BMI_MORTALITY_RR[bmi_category])
        * float(SMOKING_MORTALITY_RR["current" if smoker else "never"])
        * float(ACTIVITY_MORTALITY_RR[activity_level])
    )
    condition_multiplier = (float(DIABETES_MORTALITY_RR) if has_diabetes else 1.0) * (
        float(HYPERTENSION_MORTALITY_RR) if has_hypertension else 1.0
    )
    raw_multiplier = (
        lifestyle_multiplier * condition_multiplier * float(sleep_multiplier)
    )

    # "other" is an equal mix of the male and female cohorts at the current
    # age. Mix their survival on one annual age grid, then project the mixed
    # cohort once, so the curve, point estimates and age-at-death interval all
    # describe the same population.
    survival_series = []
    calibration_factors = []
    calibrated_multipliers = []
    for sex in _sexes(sex_value):
        calibration_factor = _get_calibration_factor(age, sex)
        calibrated_multiplier = raw_multiplier / calibration_factor
        survival_series.append(
            _annual_survival(
                age=age, sex=sex, mortality_multiplier=calibrated_multiplier
            )
        )
        calibration_factors.append(calibration_factor)
        calibrated_multipliers.append(calibrated_multiplier)
    projection = _calculate_projection(
        age=age,
        survival_by_year=_mix_survival(survival_series),
        quality_decrement=_condition_quality_decrement(has_diabetes, has_hypertension),
        discount_rate=DEFAULT_QALY_DISCOUNT_RATE,
    )

    result = {
        "meta": {
            "model": "canonical_python_baseline",
            "qaly_discount_rate": DEFAULT_QALY_DISCOUNT_RATE,
            "explicit_inputs_only": True,
            "profile": {
                "age": age,
                "sex": sex_value,
                "bmi_category": bmi_category,
                "smoking_status": "current" if smoker else "never",
                "has_diabetes": has_diabetes,
                "has_hypertension": has_hypertension,
                "activity_level": activity_level,
            },
        },
        "point_estimate": {
            "remaining_life_expectancy": round(
                float(projection["remaining_life_expectancy"]), 1
            ),
            "expected_death_age": round(float(projection["expected_death_age"]), 1),
            "remaining_qalys": round(float(projection["remaining_qalys"]), 1),
            "current_quality_weight": round(
                float(projection["current_quality_weight"]), 3
            ),
            "remaining_life_expectancy_ci": [
                round(float(value), 1)
                for value in projection["remaining_life_expectancy_ci"]
            ],
            "expected_death_age_ci": [
                round(float(value), 1) for value in projection["expected_death_age_ci"]
            ],
            "remaining_qalys_ci": [
                round(float(value), 1) for value in projection["remaining_qalys_ci"]
            ],
        },
        "risk": {
            "lifestyle_multiplier": round(float(lifestyle_multiplier), 4),
            "condition_multiplier": round(float(condition_multiplier), 4),
            "sleep_multiplier": round(float(sleep_multiplier), 4),
            "raw_multiplier": round(float(raw_multiplier), 4),
            "calibration_factor": round(
                float(sum(calibration_factors) / len(calibration_factors)), 4
            ),
            "calibrated_multiplier": round(
                float(sum(calibrated_multipliers) / len(calibrated_multipliers)), 4
            ),
        },
        "survival_curve": [
            {
                "age": int(point["age"]),
                "survival_probability": round(float(point["survival_probability"]), 4),
                "quality_weight": round(float(point["quality_weight"]), 4),
                "expected_qaly": round(float(point["expected_qaly"]), 4),
            }
            for point in projection["curve"]
        ],
        "sleep_estimate": None,
    }

    if sleep_estimate is not None:
        result["sleep_estimate"] = {
            "annual_qaly_loss": round(float(sleep_estimate.annual_qaly_loss), 4),
            "mortality_signal": round(float(sleep_estimate.mortality_signal), 4),
            "baseline_hazard_multiplier": round(float(sleep_multiplier), 6),
            "component_losses": {
                key: round(float(value), 4)
                for key, value in sleep_estimate.component_losses.items()
            },
        }

    return result


def _sort_items(item: Dict[str, Any]) -> tuple:
    positive = item["total_qaly"] > 0
    annual_cost = item["annual_cost"]
    cost_per_qaly = item["cost_per_qaly"]
    if annual_cost is None:
        sort_cost = float("inf")
    elif annual_cost <= 0:
        sort_cost = 0.0
    else:
        sort_cost = cost_per_qaly if cost_per_qaly is not None else float("inf")
    return (
        0 if positive else 1,
        sort_cost,
        -item["total_qaly"],
        item["name"].lower(),
    )


def _access_payload(entry) -> Dict[str, Any]:
    profile = entry.access_profile
    return {
        "tier": profile.tier,
        "coverage_outlook": profile.coverage_outlook,
        "friction": profile.friction,
        "notes": profile.notes,
    }


def _access_rank(access: Dict[str, Any]) -> tuple[int, int]:
    return (
        ACCESS_COVERAGE_RANK[access["coverage_outlook"]],
        ACCESS_FRICTION_RANK[access["friction"]],
    )


def _option_access_payload(
    item_ids: list[str], entries: Dict[str, Any]
) -> Dict[str, Any]:
    if not item_ids:
        return {
            "tier": "none",
            "coverage_outlook": "na",
            "friction": "low",
            "notes": "No added intervention.",
            "item_accesses": [],
        }

    item_accesses = [_access_payload(entries[item_id]) for item_id in item_ids]
    worst_coverage = max(
        (access["coverage_outlook"] for access in item_accesses),
        key=lambda value: ACCESS_COVERAGE_RANK[value],
    )
    worst_friction = max(
        (access["friction"] for access in item_accesses),
        key=lambda value: ACCESS_FRICTION_RANK[value],
    )
    notes = [access["notes"] for access in item_accesses if access["notes"]]
    return {
        "tier": item_accesses[0]["tier"] if len(item_accesses) == 1 else "multiple",
        "coverage_outlook": worst_coverage,
        "friction": worst_friction,
        "notes": notes[0]
        if len(notes) == 1
        else "Mixed access burden across added items.",
        "item_accesses": item_accesses,
    }


def _decision_spec_item_ids(spec: Any) -> list[str]:
    item_ids = list(getattr(spec, "base_item_ids", []))
    for option in getattr(spec, "options", []) or []:
        item_ids.extend(option.added_item_ids)
    return item_ids


def _decision_sequence_step_is_public(step: Any, public_state_ids: set[str]) -> bool:
    referenced_state_ids = [
        getattr(step, "state_id", None),
        getattr(step, "preferred_state_id", None),
        getattr(step, "alternative_state_id", None),
    ]
    return all(
        state_id in public_state_ids
        for state_id in referenced_state_ids
        if state_id is not None
    )


def _best_biology_option_id(options: list[Dict[str, Any]]) -> Optional[str]:
    candidates = [
        option
        for option in options
        if option["marginal_qaly"] > 0 and option["added_item_ids"]
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda option: (
            option["marginal_qaly"],
            -option["access_rank"][0],
            -option["access_rank"][1],
        ),
    )["id"]


def _best_access_option_id(options: list[Dict[str, Any]]) -> Optional[str]:
    candidates = [
        option
        for option in options
        if option["marginal_qaly"] > 0 and option["added_item_ids"]
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda option: (
            option["access_rank"][0],
            option["access_rank"][1],
            -option["marginal_qaly"],
        ),
    )["id"]


def _round_or_none(value: Any, digits: int) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def build_frontier_response(
    payload: Dict[str, Any],
    *,
    duration_burden_mode: DurationBurdenMode = DEFAULT_DURATION_BURDEN_MODE,
    duration_threshold_prior: DurationThresholdPrior = (
        DEFAULT_DURATION_THRESHOLD_PRIOR
    ),
) -> dict[str, Any]:
    return build_frontier_response_with_policy(
        payload,
        duration_burden_mode=duration_burden_mode,
        duration_threshold_prior=duration_threshold_prior,
    )


def build_frontier_response_with_policy(
    payload: Dict[str, Any],
    *,
    public_policy: Optional[PublicPolicy] = None,
    duration_burden_mode: DurationBurdenMode = DEFAULT_DURATION_BURDEN_MODE,
    duration_threshold_prior: DurationThresholdPrior = (
        DEFAULT_DURATION_THRESHOLD_PRIOR
    ),
    exercise_model: Optional[str] = None,
    overlap_order: OverlapOrder = DEFAULT_OVERLAP_ORDER,
) -> dict[str, Any]:
    """Public frontier for one request.

    ``exercise_model`` (keyword, else the payload's ``"exercise_model"``,
    default ``"measured"``) picks the exercise entries: ``"measured"`` gives
    interval, tempo and strength items their sourced mortality legs;
    ``"legacy"`` restores the QoL-only entries and the earlier numbers.
    """
    profile_payload = payload.get("profile") or {}
    resolved_exercise_model = (
        exercise_model
        if exercise_model is not None
        else payload.get("exercise_model", "measured")
    )
    if resolved_exercise_model not in CATALOG_EXERCISE_MODELS:
        raise ValueError(f"exercise_model must be one of {CATALOG_EXERCISE_MODELS}")
    sleep_payload = payload.get("sleep_metrics") or {}

    weight_kg = _bounded_number(
        profile_payload["weight_kg"], name="weight_kg", low=20, high=500
    )
    height_cm = _bounded_number(
        profile_payload["height_cm"], name="height_cm", low=50, high=275
    )
    sex = profile_payload.get("sex", "male")
    if sex not in ("male", "female"):
        sex = "male"

    profile = Profile(
        age=int(_bounded_number(profile_payload["age"], name="age", low=0, high=120)),
        sex=sex,
        bmi_category=_bmi_category(weight_kg, height_cm),
        smoking_status="current" if bool(profile_payload.get("smoker")) else "never",
        has_diabetes=bool(profile_payload.get("has_diabetes")),
        has_hypertension=bool(profile_payload.get("has_hypertension")),
        activity_level=profile_payload.get("activity_level", "light"),
    )

    sleep_metrics = _request_sleep_metrics(profile_payload, sleep_payload)

    n_simulations = _bounded_simulations(payload.get("n_simulations", 5000))
    categories = payload.get("categories")

    current_stack_ids = payload.get("current_stack_ids", [])
    if (
        not isinstance(current_stack_ids, list)
        or len(current_stack_ids) > 50
        or any(
            not isinstance(item_id, str) or not item_id or item_id != item_id.strip()
            for item_id in current_stack_ids
        )
        or len(set(current_stack_ids)) != len(current_stack_ids)
    ):
        raise ValueError("current_stack_ids must be a unique list of catalog IDs")

    # Web sd_H = 0, as in build_baseline_response.
    config = AnalysisConfig(
        profile=profile,
        n_simulations=n_simulations,
        random_state=42,
        categories=categories,
        sleep_metrics=sleep_metrics,
        duration_burden_mode=duration_burden_mode,
        duration_threshold_prior=duration_threshold_prior,
        overlap_order=overlap_order,
    )

    entries = get_catalog(categories, exercise_model=resolved_exercise_model)
    unknown_stack_ids = set(current_stack_ids) - set(entries)
    if unknown_stack_ids:
        raise ValueError("current_stack_ids contains an unknown catalog ID")
    private_stack_ids = {
        item_id
        for item_id in current_stack_ids
        if public_recommendation_lane(entries[item_id], policy=public_policy)
        == "personal_only"
    }
    if private_stack_ids:
        raise ValueError("current_stack_ids contains a non-public catalog ID")

    current_stack_groups: dict[str, str] = {}
    for item_id in current_stack_ids:
        exclusive_group = entries[item_id].exclusive_group
        if exclusive_group is None:
            continue
        conflicting_id = current_stack_groups.get(exclusive_group)
        if conflicting_id is not None:
            raise ValueError(
                "current_stack_ids contains mutually exclusive interventions: "
                f"{conflicting_id} and {item_id}"
            )
        current_stack_groups[exclusive_group] = item_id
    analysis = analyze(config, catalog_entries=entries)

    rankable_ids = [
        item_id
        for item_id, entry in entries.items()
        if is_publicly_rankable(
            entry,
            profile=config.profile,
            sleep_estimate=config.sleep_estimate,
            policy=public_policy,
        )
    ]

    # The ranking candidates stay limited to the curated public set, while the
    # user's current stack becomes the baseline state used to calculate each
    # candidate's truly marginal effect. Current items are therefore excluded
    # as additions but still participate in interactions, overlap, and cost.
    frontier_context_ids = set(rankable_ids) | set(current_stack_ids)

    single_qalys = {
        item_id: result["total_qaly"]
        for item_id, result in analysis.item_results_by_id.items()
        if item_id in frontier_context_ids
    }
    annual_costs = {
        item_id: result["effective_annual_cost"]
        for item_id, result in analysis.item_results_by_id.items()
        if item_id in frontier_context_ids
    }
    cost_values = {
        item_id: result["total_cost"]
        for item_id, result in analysis.item_results_by_id.items()
        if item_id in frontier_context_ids
    }
    exclusive_groups = {
        item_id: entry.exclusive_group
        for item_id, entry in entries.items()
        if entry.exclusive_group and item_id in frontier_context_ids
    }
    # Hazard-aware stacking: mortality combines multiplicatively (one joint
    # survival integration); non-mortality (QoL/harm) QALYs add across items.
    # Each item's effective HR is inverted from its own sim mort_qaly so a
    # single-item stack reproduces the sim exactly (raw posterior HR does not —
    # the MC mean is convex over the HR/quality draws).
    from .simulate import (
        effective_hr_for_mortality_qaly,
        mortality_qaly_for_combined_hr,
    )

    item_mortality_hrs = {
        item_id: effective_hr_for_mortality_qaly(
            config.profile,
            result["mort_qaly"],
            discount_rate=config.qaly_discount_rate,
            baseline_hazard_multiplier=config.sleep_baseline_hazard_multiplier,
        )
        for item_id, result in analysis.item_results_by_id.items()
        if item_id in frontier_context_ids
    }
    item_qol_qalys = {
        item_id: result["total_qaly"] - result["mort_qaly"]
        for item_id, result in analysis.item_results_by_id.items()
        if item_id in frontier_context_ids
    }

    def _stack_mortality_qaly(combined_hr: float) -> float:
        return mortality_qaly_for_combined_hr(
            config.profile,
            combined_hr,
            discount_rate=config.qaly_discount_rate,
            baseline_hazard_multiplier=config.sleep_baseline_hazard_multiplier,
        )

    stack_penalty_fn = build_stack_interaction_penalty_fn(
        catalog_entries=entries,
        profile=config.profile,
        qaly_discount_rate=config.qaly_discount_rate,
        item_qalys={
            item_id: analysis.item_results_by_id[item_id]["benefit_qaly"]
            for item_id in single_qalys
        },
        benefit_tag_multipliers=config.sleep_overlap_multipliers,
        harm_guard=config.harm_guard,
        overlap_order=config.overlap_order,
    )
    # A set of items pays for each shared product once.
    rows = analysis.item_results_by_id

    def marginal_cost_value(selected: list[str], candidate: str) -> float:
        return marginal_purchase_cost(selected, candidate, rows, "total_cost")

    def total_cost_value(item_ids: list[str]) -> float:
        return purchase_cost(item_ids, rows, "total_cost")

    def total_annual_cost(item_ids: list[str]) -> float:
        return purchase_cost(item_ids, rows, "effective_annual_cost")

    frontier = rank_interventions_by_marginal_cost_per_qaly(
        single_qalys=single_qalys,
        annual_costs=annual_costs,
        cost_values=cost_values,
        horizon_years=config.horizon_years,
        stack_interaction_penalty_fn=stack_penalty_fn,
        marginal_cost_value_fn=marginal_cost_value,
        total_annual_cost_fn=total_annual_cost,
        exclusive_groups=exclusive_groups,
        preselected=current_stack_ids,
        item_mortality_hrs=item_mortality_hrs,
        item_qol_qalys=item_qol_qalys,
        mortality_qaly_fn=_stack_mortality_qaly,
    )

    selected_ids = (
        set(frontier[-1]["selected_interventions"])
        if frontier
        else set(current_stack_ids)
    )

    items = []
    for raw in analysis.item_results:
        entry = entries[raw["id"]]
        public_lane = public_recommendation_lane(entry, policy=public_policy)
        rankable = is_publicly_rankable(
            entry,
            profile=config.profile,
            sleep_estimate=config.sleep_estimate,
            policy=public_policy,
        )
        preserve_current_pricing = (
            raw["id"] in current_stack_ids and public_lane == "conditional_public"
        )
        unpriced = not rankable and not preserve_current_pricing
        _raw_ci = raw.get("net_qaly_ci", [0.0, 0.0])
        _net_qaly_ci = [round(float(_raw_ci[0]), 4), round(float(_raw_ci[1]), 4)]
        items.append(
            {
                "id": raw["id"],
                "name": public_display_name(entry, public_policy),
                "category": entry.category,
                "display_category": public_display_category(entry, public_policy),
                "public_lane": public_lane,
                "exclusive_group": entry.exclusive_group,
                "annual_cost": None
                if unpriced
                else round(float(raw["effective_annual_cost"]), 2),
                "total_cost": round(float(raw["total_cost"]), 2),
                "cost_per_qaly": None
                if unpriced
                else _round_or_none(raw["cost_per_qaly"], 0),
                "total_qaly": round(float(raw["total_qaly"]), 4),
                "days": round(float(raw["days"]), 1),
                "p_benefit": round(float(raw["p_benefit"]), 2),
                "p_harm": round(float(raw["p_harm"]), 2),
                "net_qaly_ci": _net_qaly_ci,
                "net_days_ci": [
                    round(_net_qaly_ci[0] * 365.25, 1),
                    round(_net_qaly_ci[1] * 365.25, 1),
                ],
                "mort_qaly": round(float(raw["mort_qaly"]), 4),
                "harm_qaly": round(float(raw["harm_qaly"]), 4),
                "qol_qaly": round(float(raw["qol_qaly"]), 4),
                "sleep_qol_qaly": round(float(raw["sleep_qol_qaly"]), 4),
                "profile_effect_multiplier": round(
                    float(raw.get("profile_effect_multiplier", 1.0)), 4
                ),
                "airway_effect_multiplier": round(
                    float(raw.get("airway_effect_multiplier", 1.0)), 4
                ),
                "sleep_mortality_hr_multiplier": round(
                    float(raw.get("sleep_mortality_hr_multiplier", 1.0)), 6
                ),
                "sleep_mortality_relief_fraction": round(
                    float(raw.get("sleep_mortality_relief_fraction", 0.0)), 4
                ),
                "interaction_tags": list(entry.interaction_tags),
                "benefit_tags": list(entry.benefit_tags),
                "notes": entry.notes,
                "sources": list(entry.sources),
                "selected_in_frontier": raw["id"] in selected_ids,
                "pricing_status": "unpriced"
                if unpriced
                else ("free" if raw["effective_annual_cost"] <= 0 else "priced"),
                "rankability_reason": public_rankability_reason(
                    entry,
                    profile=config.profile,
                    sleep_estimate=config.sleep_estimate,
                    policy=public_policy,
                ),
                "access": _access_payload(entry),
            }
        )

    items.sort(key=_sort_items)
    items_by_id = {item["id"]: item for item in items}
    public_items = [
        item
        for item in items
        if item["pricing_status"] != "unpriced" or item["id"] in current_stack_ids
    ]

    frontier_rows = []
    # Each step's cost is the difference of the totals shown, so the column adds
    # up to the last total to the cent.
    shown_cost_value = round(total_cost_value(current_stack_ids), 2)
    for step in frontier:
        previous_cost_value = shown_cost_value
        shown_cost_value = round(float(step["total_cost_value"]), 2)
        item_id = step["added_intervention"]
        item = items_by_id[item_id]
        frontier_rows.append(
            {
                "step": step["step"],
                "added_intervention": item_id,
                "added_name": item["name"],
                "marginal_qaly": round(float(step["marginal_qaly"]), 4),
                "marginal_days": round(float(step["marginal_qaly"]) * 365.25, 1),
                "marginal_cost_per_qaly": _round_or_none(
                    step["marginal_cost_per_qaly"], 0
                ),
                "marginal_cost_value": round(shown_cost_value - previous_cost_value, 2),
                "marginal_interaction_qaly": round(
                    float(step["marginal_interaction_qaly"]), 4
                ),
                "total_qaly": round(float(step["total_qaly"]), 4),
                "total_days": round(float(step["total_qaly"]) * 365.25, 1),
                "interaction_penalty_qaly": round(
                    float(step["interaction_penalty_qaly"]), 4
                ),
                "interaction_penalty_days": round(
                    float(step["interaction_penalty_qaly"]) * 365.25, 1
                ),
                "total_cost_value": shown_cost_value,
                "total_annual_cost": round(float(step["total_annual_cost"]), 2),
                "selected_interventions": list(step["selected_interventions"]),
            }
        )

    def option_item_summary(item_id: str) -> Dict[str, Any]:
        item = items_by_id[item_id]
        return {
            "id": item_id,
            "name": item["name"],
            "days": item["days"],
            "annual_cost": item["annual_cost"],
            "cost_per_qaly": item["cost_per_qaly"],
            "p_benefit": item["p_benefit"],
            "p_harm": item["p_harm"],
            "access": item["access"],
        }

    decision_states = []
    decision_sequence = []
    support_signal = has_meaningful_public_airway_signal(
        config.sleep_estimate, policy=public_policy
    )
    humidifier_signal = has_meaningful_public_nasal_dryness_signal(
        config.sleep_estimate,
        policy=public_policy,
    )
    therapy_signal = has_meaningful_public_osa_therapy_signal(
        config.sleep_estimate,
        policy=public_policy,
    )
    if therapy_signal:
        support_signal = True

    decision_specs = (
        build_public_sleep_decision_specs(
            include_therapy=therapy_signal,
            include_humidifier=humidifier_signal,
        )
        if support_signal
        else []
    )

    # The public sleep pathways encode their own sequential baseline. Preserve
    # unaffected branches, and suppress only a state whose own baseline/options
    # already overlap the supplied routine to avoid duplicate additions.
    if support_signal:
        rankable_id_set = set(rankable_ids)
        current_stack_id_set = set(current_stack_ids)
        decision_specs = [
            spec
            for spec in decision_specs
            if current_stack_id_set.isdisjoint(_decision_spec_item_ids(spec))
            and all(
                item_id in rankable_id_set for item_id in _decision_spec_item_ids(spec)
            )
        ]
        public_decision_state_ids = {spec.id for spec in decision_specs}
        decision_item_ids: list[str] = []
        seen_decision_ids: set[str] = set()
        for spec in decision_specs:
            for item_id in spec.base_item_ids:
                if item_id not in seen_decision_ids:
                    decision_item_ids.append(item_id)
                    seen_decision_ids.add(item_id)
            if getattr(spec, "options", None) is None:
                continue
            for option in spec.options:
                for item_id in option.added_item_ids:
                    if item_id not in seen_decision_ids:
                        decision_item_ids.append(item_id)
                        seen_decision_ids.add(item_id)

        decision_single_qalys = {
            item_id: analysis.item_results_by_id[item_id]["total_qaly"]
            for item_id in decision_item_ids
            if item_id in analysis.item_results_by_id
        }
        decision_annual_costs = {
            item_id: analysis.item_results_by_id[item_id]["effective_annual_cost"]
            for item_id in decision_item_ids
            if item_id in analysis.item_results_by_id
        }
        decision_cost_values = {
            item_id: analysis.item_results_by_id[item_id]["total_cost"]
            for item_id in decision_item_ids
            if item_id in analysis.item_results_by_id
        }
        decision_exclusive_groups = {
            item_id: entry.exclusive_group
            for item_id, entry in entries.items()
            if entry.exclusive_group and item_id in decision_single_qalys
        }
        raw_decision_states = evaluate_decision_states(
            decision_specs,
            single_qalys=decision_single_qalys,
            annual_costs=decision_annual_costs,
            cost_values=decision_cost_values,
            horizon_years=config.horizon_years,
            stack_interaction_penalty_fn=stack_penalty_fn,
            marginal_cost_value_fn=marginal_cost_value,
            total_annual_cost_fn=total_annual_cost,
            total_cost_value_fn=total_cost_value,
            exclusive_groups=decision_exclusive_groups,
        )
        serialized_states = serialize_decision_state_evaluations(
            raw_decision_states,
            item_name_by_id={item["id"]: item["name"] for item in items},
            item_summary_for_id=option_item_summary,
        )

        for spec in decision_specs:
            state_id = spec.id
            raw_state = raw_decision_states[state_id]
            serialized_state = serialized_states[state_id]
            if raw_state["kind"] == "choice":
                option_rows = []
                for option in serialized_state["options"]:
                    access = _option_access_payload(option["added_item_ids"], entries)
                    option_rows.append(
                        {
                            **option,
                            "access": access,
                            "access_rank": _access_rank(access),
                        }
                    )

                best_biology_option_id = _best_biology_option_id(option_rows)
                best_access_option_id = _best_access_option_id(option_rows)
                for option in option_rows:
                    option.pop("access_rank", None)

                decision_states.append(
                    {
                        "id": state_id,
                        "kind": "choice",
                        "label": serialized_state["label"],
                        "description": serialized_state["description"],
                        "baseline": serialized_state["baseline"],
                        "best_biology_option_id": best_biology_option_id,
                        "best_access_option_id": best_access_option_id,
                        "options": option_rows,
                    }
                )
                continue

            decision_states.append(
                {
                    "id": state_id,
                    "kind": "frontier",
                    "label": serialized_state["label"],
                    "description": serialized_state["description"],
                    "baseline": serialized_state["baseline"],
                    "steps": serialized_state["steps"],
                }
            )

        decision_sequence = serialize_decision_sequence(
            [
                step
                for step in build_public_sleep_decision_sequence(
                    include_therapy=therapy_signal
                )
                if _decision_sequence_step_is_public(step, public_decision_state_ids)
            ]
        )

    positive_items = sum(1 for item in public_items if item["total_qaly"] > 0)
    blocked_exclusive_groups = {
        entries[item_id].exclusive_group
        for item_id in current_stack_ids
        if entries[item_id].exclusive_group is not None
    }
    candidate_ids = {
        item_id
        for item_id in rankable_ids
        if item_id not in current_stack_ids
        and entries[item_id].exclusive_group not in blocked_exclusive_groups
    }
    payload_out = {
        "meta": {
            "selection_mode": "ordered_by_marginal_cost_per_qaly",
            "analyzed_count": len(items),
            "positive_count": positive_items,
            "qaly_discount_rate": config.qaly_discount_rate,
            "cost_discount_rate": config.cost_discount_rate,
            "n_simulations": config.n_simulations,
            "rankable_count": len(candidate_ids),
            "profile": {
                "age": profile.age,
                "sex": profile.sex,
                "bmi_category": profile.bmi_category,
                "smoking_status": profile.smoking_status,
                "has_diabetes": profile.has_diabetes,
                "has_hypertension": profile.has_hypertension,
                "activity_level": profile.activity_level,
            },
        },
        "sleep_estimate": None,
        "public_policy": build_public_policy_spec(entries, policy=public_policy),
        "frontier": frontier_rows,
        "items": public_items,
        "decision_states": decision_states,
        "decision_sequence": decision_sequence,
    }

    if config.sleep_estimate is not None:
        payload_out["sleep_estimate"] = {
            "annual_qaly_loss": round(float(config.sleep_estimate.annual_qaly_loss), 4),
            "mortality_signal": round(float(config.sleep_estimate.mortality_signal), 4),
            "component_losses": {
                key: round(float(value), 4)
                for key, value in config.sleep_estimate.component_losses.items()
            },
            "component_burdens": {
                key: round(float(value), 3)
                for key, value in config.sleep_estimate.component_burdens.items()
            },
            "airway": (
                {
                    "upper_airway_probability": round(
                        float(config.sleep_estimate.airway.upper_airway_probability), 3
                    ),
                    "nasal_inflammation_probability": round(
                        float(
                            config.sleep_estimate.airway.nasal_inflammation_probability
                        ),
                        3,
                    ),
                    "mucus_probability": round(
                        float(config.sleep_estimate.airway.mucus_probability), 3
                    ),
                    "response_signal": round(
                        float(config.sleep_estimate.airway.response_signal), 3
                    ),
                }
                if config.sleep_estimate.airway is not None
                else None
            ),
        }

    return payload_out
