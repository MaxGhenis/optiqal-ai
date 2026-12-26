"""Invariants of the web API's baseline and frontier responses.

The baseline checks compare ``build_baseline_response`` with an independent
oracle: a from-scratch life-table recurrence written here and in
``population_reference``, which takes only data (the CDC life table, the
quality-weight table, the risk tables and the shares of the population) as input. They run over an exhaustive age grid for every
sex value and over Hypothesis-generated profiles. The sleep checks require
both endpoints to read a request's sleep inputs identically, with the
profile's nightly hours standing in for a missing sleep duration.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from population_reference import (
    average_ratios,
    group_share,
    person_rate,
    table_rate,
)

from optiqal import web_api
from optiqal.analyzer import AnalysisConfig
from optiqal.lifecycle import CONDITION_DECREMENTS, QUALITY_WEIGHTS
from optiqal.profile import (
    ACTIVITY_MORTALITY_RR,
    BMI_MORTALITY_RR,
    SMOKING_MORTALITY_RR,
)
from optiqal.sleep import (
    COMPONENT_MAX_ANNUAL_QALY_LOSS,
    MORTALITY_COMPONENT_WEIGHTS,
    SleepMetrics,
    duration_burden,
    estimate_sleep_burden,
    sleep_baseline_mortality_multiplier,
)
from optiqal.web_api import build_baseline_response

# The projection contract the oracle implements. Survival is tracked to the
# start of each year up to HORIZON_END_AGE (or ten years on, if that is later), the
# projection stops once under
# PROJECTION_FLOOR of the cohort is alive, and the published curve keeps the
# first year, every fifth age and every year with survival under
# CURVE_TAIL_SURVIVAL. "other" is a cohort that is half male and half female
# at the current age.
HORIZON_END_AGE = 110
PROJECTION_FLOOR = 0.001
CURVE_TAIL_SURVIVAL = 0.02
QALY_DISCOUNT_RATE = 0.03
COHORT_SEXES = {"male": ("male",), "female": ("female",), "other": ("male", "female")}

HEALTHY = {
    "weight_kg": 75,
    "height_cm": 175,
    "smoker": False,
    "has_diabetes": False,
    "has_hypertension": False,
    "activity_level": "light",
}
HIGH_RISK = {
    "weight_kg": 150,
    "height_cm": 175,
    "smoker": True,
    "has_diabetes": True,
    "has_hypertension": True,
    "activity_level": "sedentary",
    "sleep_hours_per_night": 3,
}


# ---------------------------------------------------------------------------
# Independent oracle
# ---------------------------------------------------------------------------


def _interpolate(table: dict, age: float) -> float:
    """Piecewise linear interpolation of an age table, clamped at both ends."""
    ages = sorted(table)
    if age <= ages[0]:
        return float(table[ages[0]])
    if age >= ages[-1]:
        return float(table[ages[-1]])
    upper = next(a for a in ages if a > age)
    lower = max(a for a in ages if a <= age)
    fraction = (age - lower) / (upper - lower)
    low_value, high_value = float(table[lower]), float(table[upper])
    return low_value + fraction * (high_value - low_value)


def _smoking_ratio(profile: dict, sex: str) -> float:
    """A no to smoking stands for people who never did and people who stopped."""
    if profile.get("smoker"):
        return SMOKING_MORTALITY_RR["current"]
    never, former = (
        sum(
            group_share(int(profile["age"]), sex, f"{weight}/{status}/{activity}")
            for weight in BMI_MORTALITY_RR
            for activity in ACTIVITY_MORTALITY_RR
        )
        for status in ("never", "former")
    )
    return (
        never * SMOKING_MORTALITY_RR["never"] + former * SMOKING_MORTALITY_RR["former"]
    ) / (never + former)


def _lifestyle_ratio(profile: dict, sex: str) -> float:
    bmi = profile["weight_kg"] / (profile["height_cm"] / 100.0) ** 2
    if bmi < 25:
        category = "normal"
    elif bmi < 30:
        category = "overweight"
    elif bmi < 35:
        category = "obese"
    else:
        category = "severely_obese"
    return (
        BMI_MORTALITY_RR[category]
        * _smoking_ratio(profile, sex)
        * ACTIVITY_MORTALITY_RR[profile.get("activity_level", "light")]
    )


def _sleep_multiplier(profile: dict) -> float:
    hours = profile.get("sleep_hours_per_night")
    if hours is None:
        return 1.0
    return sleep_baseline_mortality_multiplier(
        estimate_sleep_burden(SleepMetrics(duration_hours=float(hours)))
    )


@dataclass
class Oracle:
    survival: list[float]  # mixed-cohort survival to the start of each kept year
    quality: list[float]
    discount: list[float]
    life_expectancy: float
    qalys: float
    curve: list[tuple[int, float, float, float]]


def oracle_projection(profile: dict) -> Oracle:
    """Project the profile's cohort from the data tables alone."""
    age = int(profile["age"])
    years = range(last_age(age) - age + 1)
    per_sex = []
    for sex in COHORT_SEXES[profile.get("sex", "male")]:
        ratio, sleep = _lifestyle_ratio(profile, sex), _sleep_multiplier(profile)
        alive, series = 1.0, []
        for year in years:
            series.append(alive)
            alive *= 1.0 - person_rate(age, sex, year, ratio, sleep)
        per_sex.append(series)
    mixed = [sum(values) / len(values) for values in zip(*per_sex)]
    survival = []
    for alive in mixed:
        if alive < PROJECTION_FLOOR:
            break
        survival.append(alive)
    decrement = (
        CONDITION_DECREMENTS["diabetes"] if profile.get("has_diabetes") else 0
    ) + (CONDITION_DECREMENTS["hypertension"] if profile.get("has_hypertension") else 0)
    quality = [
        max(0.0, _interpolate(QUALITY_WEIGHTS, age + year) - decrement)
        for year in range(len(survival))
    ]
    discount = [(1.0 + QALY_DISCOUNT_RATE) ** -year for year in range(len(survival))]
    curve = [
        (age + year, s, q, s * q * d)
        for year, (s, q, d) in enumerate(zip(survival, quality, discount))
        if year == 0 or (age + year) % 5 == 0 or s < CURVE_TAIL_SURVIVAL
    ]
    return Oracle(
        survival=survival,
        quality=quality,
        discount=discount,
        life_expectancy=sum(survival),
        qalys=sum(s * q * d for s, q, d in zip(survival, quality, discount)),
        curve=curve,
    )


def oracle_death_interval(oracle: Oracle) -> tuple[list[float], list[float]]:
    """p10/p90 years to death, and realized QALYs there, for the mixed cohort.

    The first year whose starting survival is at or below 1 - p is the p
    percentile; percentiles the projection never reaches take its last year.
    The QALYs are those accrued in the years before that one.
    """
    years, qalys = [], []
    for threshold in (0.9, 0.1):
        year = next(
            (y for y, s in enumerate(oracle.survival) if s <= threshold),
            max(len(oracle.survival) - 1, 0),
        )
        years.append(float(year))
        qalys.append(sum(q * d for q, d in zip(oracle.quality[:year], oracle.discount)))
    return years, qalys


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

# Values are published rounded; a published value may differ from the exact
# oracle value by half the last published digit plus float noise.
ROUNDING_4DP = 0.5e-4 + 1e-9
ROUNDING_1DP = 0.05 + 1e-9


def assert_baseline_invariants(profile: dict, response: dict) -> None:
    age = int(profile["age"])
    curve = response["survival_curve"]
    ages = [point["age"] for point in curve]
    assert ages == sorted(set(ages)), f"curve ages not increasing: {ages}"
    if curve:
        assert curve[0]["age"] == age and curve[0]["survival_probability"] == 1.0
    for point in curve:
        assert 0.0 <= point["survival_probability"] <= 1.0, point
        assert 0.0 <= point["quality_weight"] <= 1.0, point
        assert point["expected_qaly"] >= 0.0, point
    for earlier, later in zip(curve, curve[1:]):
        assert later["survival_probability"] <= earlier["survival_probability"], (
            f"survival rises from {earlier} to {later} for {profile}"
        )

    estimate = response["point_estimate"]
    assert estimate["remaining_life_expectancy"] >= 0.0
    assert estimate["remaining_qalys"] >= 0.0
    assert 0.0 <= estimate["current_quality_weight"] <= 1.0
    assert estimate["expected_death_age"] >= age
    for field in (
        "remaining_life_expectancy_ci",
        "expected_death_age_ci",
        "remaining_qalys_ci",
    ):
        low, high = estimate[field]
        assert 0.0 <= low <= high, f"{field} unordered or negative: {[low, high]}"


def assert_risk_is_that_of_the_oracle(profile: dict, response: dict) -> None:
    age = int(profile["age"])
    sexes = COHORT_SEXES[profile.get("sex", "male")]
    ratios = [_lifestyle_ratio(profile, sex) for sex in sexes]
    averages = [average_ratios(age, sex)[0] for sex in sexes]
    sleep = _sleep_multiplier(profile)
    expected = {
        "lifestyle_multiplier": sum(ratios) / len(sexes),
        "condition_multiplier": 1.0,
        "sleep_multiplier": sleep,
        "raw_multiplier": sleep * sum(ratios) / len(sexes),
        "calibration_factor": sum(averages) / len(sexes),
        # After the limit on a yearly chance, and for "other" over both sexes at once.
        "calibrated_multiplier": sum(
            person_rate(age, sex, 0, ratio, sleep) for sex, ratio in zip(sexes, ratios)
        )
        / sum(table_rate(age, sex) for sex in sexes),
    }
    # The page that is live refuses an answer without one of these.
    assert response["risk"] == pytest.approx(expected, abs=ROUNDING_4DP)


def last_age(age: int) -> int:
    """At least ten years are projected, whatever the age."""
    return max(HORIZON_END_AGE, age + 10)


def assert_matches_oracle(profile: dict, response: dict) -> None:
    assert_risk_is_that_of_the_oracle(profile, response)
    oracle = oracle_projection(profile)
    curve = response["survival_curve"]
    assert [point["age"] for point in curve] == [row[0] for row in oracle.curve]
    for point, (_, survival, quality, expected_qaly) in zip(curve, oracle.curve):
        assert abs(point["survival_probability"] - survival) <= ROUNDING_4DP, point
        assert abs(point["quality_weight"] - quality) <= ROUNDING_4DP, point
        assert abs(point["expected_qaly"] - expected_qaly) <= ROUNDING_4DP, point

    estimate = response["point_estimate"]
    age = int(profile["age"])
    assert abs(estimate["remaining_life_expectancy"] - oracle.life_expectancy) <= (
        ROUNDING_1DP
    )
    assert abs(estimate["expected_death_age"] - (age + oracle.life_expectancy)) <= (
        ROUNDING_1DP
    )
    assert abs(estimate["remaining_qalys"] - oracle.qalys) <= ROUNDING_1DP

    years, qalys = oracle_death_interval(oracle)
    for got, want in zip(estimate["remaining_life_expectancy_ci"], years):
        assert abs(got - want) <= ROUNDING_1DP
    for got, want in zip(estimate["expected_death_age_ci"], years):
        assert abs(got - (age + want)) <= ROUNDING_1DP
    for got, want in zip(estimate["remaining_qalys_ci"], qalys):
        assert abs(got - want) <= ROUNDING_1DP


# ---------------------------------------------------------------------------
# Mixed-sex ("other") survival
# ---------------------------------------------------------------------------


def test_other_sex_survival_never_rises_at_the_end():
    """The audit of 2026-09-25 found survival that rose from 109 to 110: one point had
    only the men, and the next one both sexes."""
    profile = {**HEALTHY, "age": 18, "sex": "other"}
    response = build_baseline_response({"profile": profile})
    by_age = {p["age"]: p["survival_probability"] for p in response["survival_curve"]}

    oracle = oracle_projection(profile)
    last = max(by_age)
    assert oracle.survival[last - 18] < CURVE_TAIL_SURVIVAL
    for age in (last - 1, last):
        assert by_age[age] == round(oracle.survival[age - 18], 4)
    assert by_age[last - 1] > by_age[last]
    assert_baseline_invariants(profile, response)
    assert_matches_oracle(profile, response)


def test_other_sex_high_risk_survival_matches_mixed_cohort():
    """Audit verifier input: survival read 0.0164 at 69 and 0.0533 at 70."""
    profile = {**HIGH_RISK, "age": 18, "sex": "other"}
    response = build_baseline_response({"profile": profile})
    by_age = {p["age"]: p["survival_probability"] for p in response["survival_curve"]}

    oracle = oracle_projection(profile)
    assert oracle.survival[74 - 18] > CURVE_TAIL_SURVIVAL
    assert 74 not in by_age
    assert by_age[75] == round(oracle.survival[75 - 18], 4)
    assert_baseline_invariants(profile, response)
    assert_matches_oracle(profile, response)


@pytest.mark.parametrize("sex", ["male", "female", "other"])
@pytest.mark.parametrize("risk", [HEALTHY, HIGH_RISK], ids=["healthy", "high_risk"])
def test_baseline_invariants_hold_for_every_age(sex, risk):
    """Exhaustive over ages 0..120, the whole range the API accepts."""
    for age in range(0, 121):
        profile = {**risk, "age": age, "sex": sex}
        response = build_baseline_response({"profile": profile})
        assert_baseline_invariants(profile, response)
        assert_matches_oracle(profile, response)


@pytest.mark.parametrize(
    "profile, ratio",
    [
        # 2.06 x 2.80 x 1.40 would give him a chance of 110% this year. The limit is 99%,
        # and the table has 0.253029: 0.99 / 0.253029.
        (
            {
                "age": 95,
                "sex": "male",
                "weight_kg": 120,
                "height_cm": 175,
                "smoker": True,
                "activity_level": "sedentary",
            },
            3.9126,
        ),
        # Of as many men as women, 0.003540509 and 0.002020122 die this year. In the
        # table it is 0.007039 and 0.004287. The mean of the two ratios is 0.4871.
        (
            {
                "age": 55,
                "sex": "other",
                "weight_kg": 70,
                "height_cm": 175,
                "smoker": False,
                "activity_level": "moderate",
            },
            0.4910,
        ),
    ],
    ids=["at the limit", "both sexes"],
)
def test_the_reported_ratio_is_that_of_the_deaths(profile, ratio):
    """Worked out by hand from the two life tables."""
    risk = build_baseline_response({"profile": profile})["risk"]
    assert risk["calibrated_multiplier"] == ratio


@pytest.mark.parametrize("age", [105, 110, 120])
def test_the_projection_does_not_end_at_the_persons_age(age):
    """From 100 on the table's chance is the same every year, 1 / 2.52 for men.

    By hand from the shares at 85: of men like him 71% are alive after one year, 11.8%
    after five and 6.9% after six. Over eleven years that adds up to 2.95 years.
    """
    response = build_baseline_response({"profile": {**HEALTHY, "age": age}})
    estimate = response["point_estimate"]
    assert estimate["remaining_life_expectancy"] == pytest.approx(2.95, abs=0.06)
    assert estimate["remaining_life_expectancy_ci"] == [1.0, 6.0]


def test_diabetes_and_high_blood_pressure_change_quality_and_not_survival():
    """No path counts them in the chance of dying yet."""
    people = [
        {**HEALTHY, "age": 60, "has_diabetes": both, "has_hypertension": both}
        for both in (False, True)
    ]
    without, with_both = (build_baseline_response({"profile": p}) for p in people)
    assert without["risk"] == with_both["risk"]
    for field, falls in (
        ("remaining_life_expectancy", False),
        ("remaining_qalys", True),
    ):
        before, after = (r["point_estimate"][field] for r in (without, with_both))
        assert (after < before) if falls else (after == before)


def test_a_no_to_smoking_is_not_a_never():
    """Both endpoints read the form's answer the same way."""
    request = {"profile": {**HEALTHY, "age": 60, "sex": "female"}}
    baseline = build_baseline_response(request)
    assert baseline["meta"]["profile"]["smoking_status"] == "not_current"
    assert 1.15 < baseline["risk"]["lifestyle_multiplier"] < 1.15 * 1.34
    profile = frontier_analysis_config(request).profile
    assert profile.smoking_status == "not_current"
    assert "heart disease" in baseline["meta"]["scope"]


@pytest.mark.parametrize("risk", [HEALTHY, HIGH_RISK], ids=["healthy", "high_risk"])
def test_other_sex_estimates_lie_between_the_sexes(risk):
    """An equal mixture's expectations lie between those of its two halves.

    The tolerance covers one-decimal rounding of all three published values
    and the mixture keeping tail years that one sex alone would have dropped
    at the 0.1% projection floor.
    """
    for age in range(0, 121):
        estimates = {
            sex: build_baseline_response({"profile": {**risk, "age": age, "sex": sex}})[
                "point_estimate"
            ]
            for sex in ("male", "female", "other")
        }
        for field in ("remaining_life_expectancy", "remaining_qalys"):
            low = min(estimates["male"][field], estimates["female"][field])
            high = max(estimates["male"][field], estimates["female"][field])
            assert low - 0.15 <= estimates["other"][field] <= high + 0.15, (
                age,
                field,
                estimates,
            )


activity_levels = st.sampled_from(sorted(ACTIVITY_MORTALITY_RR))
baseline_profiles = st.fixed_dictionaries(
    {
        "age": st.integers(min_value=0, max_value=120),
        "sex": st.sampled_from(["male", "female", "other"]),
        "weight_kg": st.floats(min_value=20, max_value=500),
        "height_cm": st.floats(min_value=50, max_value=275),
        "smoker": st.booleans(),
        "has_diabetes": st.booleans(),
        "has_hypertension": st.booleans(),
        "activity_level": activity_levels,
    },
    optional={"sleep_hours_per_night": st.floats(min_value=0, max_value=24)},
)


@settings(max_examples=300, deadline=None)
@given(profile=baseline_profiles)
@example(profile={**HEALTHY, "age": 18, "sex": "other"})
@example(profile={**HIGH_RISK, "age": 0, "sex": "other"})
def test_baseline_invariants_hold_for_generated_profiles(profile):
    response = build_baseline_response({"profile": profile})
    assert_baseline_invariants(profile, response)
    assert_matches_oracle(profile, response)


# ---------------------------------------------------------------------------
# Male and female responses don't depend on the mixed cohort
# ---------------------------------------------------------------------------

# SHA-256 of ``json.dumps(response)`` (what scripts/web_baseline.py writes). A
# change to how "other" is mixed must leave these alone. The requests that give a
# sleep duration also move with the duration burden: pin them again only for a
# deliberate change to it.
PINNED_BASELINE_DIGESTS = {
    "male_35_healthy_7h": (
        {"profile": {**HEALTHY, "age": 35, "sex": "male", "sleep_hours_per_night": 7}},
        "1a5e2e57ea4ce96f5c616037334cffa659fdb54eb474fe87d795dd0192bcf3c3",
    ),
    "female_35_healthy_7h": (
        {
            "profile": {
                **HEALTHY,
                "age": 35,
                "sex": "female",
                "sleep_hours_per_night": 7,
            }
        },
        "e53996c4efb50a64b2365c71d0bfe19ec2e8b4818cc14da44f884e7283be41e2",
    ),
    "male_18_healthy": (
        {"profile": {**HEALTHY, "age": 18, "sex": "male"}},
        "3922e5a6b05dd22bea399a23bb42e39b9bad6a87579985a095e0f7bef868bceb",
    ),
    "female_75_high_risk": (
        {"profile": {**HIGH_RISK, "age": 75, "sex": "female"}},
        "53476df78e92d1c0f6e6bdfefab18b182567b6b91af0cc365f719e8b28727749",
    ),
    "male_0_high_risk": (
        {"profile": {**HIGH_RISK, "age": 0, "sex": "male"}},
        "62d951fbd610f6534abaeff5ade1445a52fa48dee8648a9a9172dbecf0d0a82e",
    ),
    "female_100_healthy": (
        {"profile": {**HEALTHY, "age": 100, "sex": "female"}},
        "9f2c540377f7e24e0c12c56d996e01d0272bd67ee02393581bef95fc459be9f3",
    ),
    "male_110_healthy": (
        {"profile": {**HEALTHY, "age": 110, "sex": "male"}},
        "14bc30a505c129b5d31b83f74bf86b819b2ca2bd0918f49b2eac3dedbf34d453",
    ),
    "male_50_sleep_metrics": (
        {
            "profile": {
                **HEALTHY,
                "age": 50,
                "sex": "male",
                "sleep_hours_per_night": 7,
            },
            "sleep_metrics": {
                "duration_hours": 6.2,
                "spo2": 93,
                "snore_pct": 12,
                "routine_score": 60,
            },
        },
        "f0bf3b830d0e48bfba8eddfe0cb7caa86dbc53baea7291f99c92e7995994c7e7",
    ),
}


@pytest.mark.parametrize("name", sorted(PINNED_BASELINE_DIGESTS))
def test_male_and_female_baseline_output_is_byte_identical(name):
    request, digest = PINNED_BASELINE_DIGESTS[name]
    text = json.dumps(build_baseline_response(request))
    assert hashlib.sha256(text.encode()).hexdigest() == digest, text


def test_the_interval_counts_only_years_that_were_lived():
    """By hand, at 110: a year is worth 0.75, and a later one 3% less each time.

    One in ten has died by the end of the first year and nine in ten by the end of the
    sixth. So they lived one full year and six.
    """
    request = {"profile": {**HEALTHY, "age": 110, "sex": "male"}}
    estimate = build_baseline_response(request)["point_estimate"]
    six_years = 0.75 * sum(1.03**-year for year in range(6))
    assert estimate["remaining_life_expectancy_ci"] == [1.0, 6.0]
    assert estimate["remaining_qalys_ci"] == [0.8, round(six_years, 1)] == [0.8, 4.2]


# ---------------------------------------------------------------------------
# Sleep inputs are read the same way by both endpoints
# ---------------------------------------------------------------------------

# The API's sleep_metrics fields and their accepted ranges.
SLEEP_FIELD_BOUNDS = {
    "duration_hours": (0, 24),
    "recovery_score": (0, 100),
    "sleep_quality_score": (0, 100),
    "waso_min": (0, 1440),
    "routine_score": (0, 100),
    "social_jetlag_min": (0, 1440),
    "latency_min": (0, 1440),
    "breathing_score": (0, 1),
    "spo2": (0, 100),
    "snore_pct": (0, 100),
    "sleep_debt_min": (0, 1440),
    "airway_response_signal": (0, 1),
}
sleep_hours = st.floats(min_value=0, max_value=24)
partial_sleep_metrics = st.fixed_dictionaries(
    {},
    optional={
        field: st.floats(min_value=low, max_value=high)
        for field, (low, high) in SLEEP_FIELD_BOUNDS.items()
        if field != "duration_hours"
    },
)
any_sleep_metrics = st.fixed_dictionaries(
    {},
    optional={
        field: st.floats(min_value=low, max_value=high)
        for field, (low, high) in SLEEP_FIELD_BOUNDS.items()
    },
)

# Age 75, 95 kg, 175 cm, smoker with diabetes and hypertension, sedentary: the
# audit verifier's profile, where sleep duration moves treatment estimates.
SLEEP_SENSITIVE_PROFILE = {
    "age": 75,
    "sex": "male",
    "weight_kg": 95,
    "height_cm": 175,
    "smoker": True,
    "has_diabetes": True,
    "has_hypertension": True,
    "activity_level": "sedentary",
}


class _ConfigCapturedError(Exception):
    """Raised once the frontier has built its analysis config."""


def frontier_analysis_config(request: dict) -> AnalysisConfig:
    """The AnalysisConfig the frontier builds for ``request``, without the
    Monte Carlo run that follows it."""
    captured = {}

    def capture(**kwargs):
        captured["config"] = AnalysisConfig(**kwargs)
        raise _ConfigCapturedError

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(web_api, "AnalysisConfig", capture)
        with pytest.raises(_ConfigCapturedError):
            web_api.build_frontier_response(request)
    return captured["config"]


def baseline_sleep_metrics(request: dict):
    """The SleepMetrics the baseline scores for ``request`` (None if none)."""
    captured = []

    def capture(metrics):
        captured.append(metrics)
        return estimate_sleep_burden(metrics)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(web_api, "estimate_sleep_burden", capture)
        build_baseline_response(request)
    assert len(captured) <= 1
    return captured[0] if captured else None


def expected_sleep_metrics(profile: dict, sleep_metrics: dict):
    """The documented reading: each supplied field as given, with the
    profile's nightly hours as the duration when duration_hours is absent."""
    fields = {field: sleep_metrics.get(field) for field in SLEEP_FIELD_BOUNDS}
    if fields["duration_hours"] is None:
        fields["duration_hours"] = profile.get("sleep_hours_per_night")
    if all(value is None for value in fields.values()):
        return None
    return SleepMetrics(
        **{
            field: None if value is None else float(value)
            for field, value in fields.items()
        }
    )


@settings(max_examples=200, deadline=None)
@given(profile=baseline_profiles, sleep_metrics=any_sleep_metrics)
@example(
    profile={**SLEEP_SENSITIVE_PROFILE, "sleep_hours_per_night": 3},
    sleep_metrics={"routine_score": 90},
)
def test_both_endpoints_derive_the_same_sleep_metrics_and_burden(
    profile, sleep_metrics
):
    request = {"profile": profile, "sleep_metrics": sleep_metrics}
    expected = expected_sleep_metrics(profile, sleep_metrics)

    config = frontier_analysis_config(request)
    assert baseline_sleep_metrics(request) == expected
    assert config.sleep_metrics == expected
    if expected is None:
        assert config.sleep_estimate is None
    else:
        assert config.sleep_estimate == estimate_sleep_burden(expected)


@settings(max_examples=200, deadline=None)
@given(
    profile=baseline_profiles, sleep_metrics=partial_sleep_metrics, hours=sleep_hours
)
def test_baseline_reads_profile_hours_as_the_missing_sleep_duration(
    profile, sleep_metrics, hours
):
    profile = {**profile, "sleep_hours_per_night": hours}
    implicit = build_baseline_response(
        {"profile": profile, "sleep_metrics": sleep_metrics}
    )
    explicit = build_baseline_response(
        {
            "profile": profile,
            "sleep_metrics": {**sleep_metrics, "duration_hours": hours},
        }
    )
    assert implicit == explicit


@settings(max_examples=4, deadline=None)
@given(sleep_metrics=partial_sleep_metrics, hours=sleep_hours)
@example(sleep_metrics={"routine_score": 90}, hours=3)
def test_frontier_reads_profile_hours_as_the_missing_sleep_duration(
    sleep_metrics, hours
):
    profile = {**SLEEP_SENSITIVE_PROFILE, "sleep_hours_per_night": hours}
    request = {"profile": profile, "sleep_metrics": sleep_metrics, "n_simulations": 8}
    implicit = web_api.build_frontier_response(request)
    explicit = web_api.build_frontier_response(
        {**request, "sleep_metrics": {**sleep_metrics, "duration_hours": hours}}
    )
    assert implicit == explicit

    # The frontier reports the same sleep burden as the baseline.
    baseline = build_baseline_response(request)["sleep_estimate"]
    for key in ("annual_qaly_loss", "mortality_signal", "component_losses"):
        assert implicit["sleep_estimate"][key] == baseline[key]


@pytest.mark.parametrize("hours", [5.5, 7, 9])
def test_typed_hours_carry_only_the_threshold_uncertainty(hours):
    """A person who types their hours gives no spread, and none is read."""
    request = {
        "profile": {**SLEEP_SENSITIVE_PROFILE, "sleep_hours_per_night": hours},
        "n_simulations": 8,
    }
    frontier = web_api.build_frontier_response(request)["sleep_estimate"]
    burden = duration_burden(hours, 0.0)
    assert 0.0 < burden < duration_burden(hours, 0.4) or hours == 5.5
    assert frontier["component_burdens"]["duration"] == round(burden, 3)
    assert baseline_sleep_metrics(request).duration_sd_hours is None
    spread = {**request, "sleep_metrics": {"duration_sd_hours": 0.4}}
    assert baseline_sleep_metrics(spread).duration_sd_hours is None


@pytest.mark.parametrize("hours", [3, 12])
def test_neutral_sleep_metric_keeps_profile_sleep_duration(hours):
    """Audit 2026-09-25 verifier input: with 3 (or 12) hours of sleep on the
    profile, adding a neutral ``{"routine_score": 90}`` dropped the duration
    burden to zero in the frontier (annual sleep loss 0.0057 -> 0.0) and moved
    statin_5mg from 104.7 to 107.1 days and semaglutide from 159.0 to 162.6
    at 30 draws, while the baseline was unchanged."""
    profile = {**SLEEP_SENSITIVE_PROFILE, "sleep_hours_per_night": hours}
    request = {"profile": profile, "n_simulations": 30}
    plain = web_api.build_frontier_response(request)
    partial = web_api.build_frontier_response(
        {**request, "sleep_metrics": {"routine_score": 90}}
    )
    assert partial == plain

    # 3 h and 12 h both carry the full duration burden and nothing else: a
    # routine score of 90 is above the 85 point where regularity burden starts.
    estimate = partial["sleep_estimate"]
    assert estimate["component_burdens"]["duration"] == 1.0
    assert estimate["component_burdens"]["regularity"] == 0.0
    assert estimate["annual_qaly_loss"] == round(
        COMPONENT_MAX_ANNUAL_QALY_LOSS["duration"], 4
    )
    assert estimate["mortality_signal"] == round(
        MORTALITY_COMPONENT_WEIGHTS["duration"], 4
    )
