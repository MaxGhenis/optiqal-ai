"""
Profile Module

Defines demographic profiles for precomputation with relative mortality adjustments.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Literal, Optional

from .risk_measurements import EGFR, SYSTOLIC
from .self_report import optional_bool, optional_number


def pressure_answer(
    status: bool | None, probability: float | None, medication: bool | None
) -> tuple[bool | None, float | None]:
    """A pressure drug counts as hypertension even with normal readings."""
    optional_bool(status, "has_hypertension")
    optional_bool(medication, "taking_bp_medication")
    probability = optional_number(probability, "hypertension_probability", 1.0)
    if medication:
        if status is False or probability not in (None, 1.0):
            raise ValueError(
                "Taking blood pressure medication means hypertension must be yes."
            )
        status = True
    if status is not None:
        if probability is not None and probability != float(status):
            raise ValueError("The hypertension status and probability must agree.")
        return status, None
    if probability in (0.0, 1.0):
        return bool(probability), None
    return None, probability


@dataclass(frozen=True)
class PressureByStatus:
    """Two starting pressures when a measured value has two explanations."""

    normal: float
    high: float
    treated_if_high: bool


@dataclass(frozen=True)
class Profile:
    """
    Demographic profile for QALY calculation.

    Represents a combination of risk factors that affect baseline mortality
    and intervention effectiveness.
    """

    age: int
    sex: Literal["male", "female"]
    # A missing answer is filled from the people who share the other answers.
    # "not_current" includes people who stopped.
    bmi_category: Optional[Literal["normal", "overweight", "obese", "severely_obese"]]
    smoking_status: Optional[Literal["never", "former", "current", "not_current"]]
    has_diabetes: Optional[bool]
    has_hypertension: Optional[bool] = None
    activity_level: Optional[Literal["sedentary", "light", "moderate", "active"]] = (
        "light"
    )
    # Optional genotype-derived decision inputs. Attached privately — never
    # serialized into public protocol-data.json. When present, catalog
    # entries' GeneticEffectRules can reweight per-item HRs.
    # Typed as ``Any`` to avoid a hard import of ``optiqal.genetics`` here,
    # preserving the ability to ship public builds that omit the genetics
    # module entirely. Use ``from optiqal.genetics import GeneticProfile``
    # at call sites.
    genetic_profile: Optional[Any] = field(default=None, hash=False)
    # Only an uncertain answer needs a probability.
    hypertension_probability: Optional[float] = None
    # Usual alcohol intake in US standard drinks per week. ``None`` is unknown
    # ("needs input"), never zero drinking.
    alcohol_drinks_per_week: Optional[float] = None
    # Whether the person takes prescribed blood-pressure medication. ``None``
    # is unknown. Taking it settles the status even with normal readings.
    taking_bp_medication: Optional[bool] = None

    has_vascular_disease: Optional[bool] = None
    # Levels without the items, in mm Hg, mg/dL and mL/min/1.73 m².
    systolic_bp: Optional[float | PressureByStatus] = None
    non_hdl: Optional[float] = None
    egfr: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("has_diabetes", "has_vascular_disease"):
            optional_bool(getattr(self, name), name)
        status, probability = pressure_answer(
            self.has_hypertension,
            self.hypertension_probability,
            self.taking_bp_medication,
        )
        object.__setattr__(self, "has_hypertension", status)
        object.__setattr__(self, "hypertension_probability", probability)
        object.__setattr__(
            self,
            "alcohol_drinks_per_week",
            optional_number(self.alcohol_drinks_per_week, "alcohol_drinks_per_week"),
        )

        # A caller can also settle the status by replacing the answer directly.
        pressure = self.systolic_bp
        if (
            isinstance(pressure, PressureByStatus)
            and self.taking_bp_medication is not None
            and self.taking_bp_medication != pressure.treated_if_high
        ):
            raise ValueError("The two pressures contradict the medication answer.")
        if (
            isinstance(pressure, PressureByStatus)
            and self.hypertension_probability is None
        ):
            if self.has_hypertension is None:
                raise ValueError("Two pressures need a probability")
            high = self.has_hypertension
            object.__setattr__(
                self, "systolic_bp", pressure.high if high else pressure.normal
            )
            object.__setattr__(
                self, "taking_bp_medication", high and pressure.treated_if_high
            )

        # Limits on declarations do not bound what an item can have taken off.
        restored = isinstance(self, ProtocolProfile)
        for name, low, high in (
            ("systolic_bp", SYSTOLIC[0], float("inf") if restored else 235),
            ("non_hdl", 0, float("inf") if restored else 600),
            ("egfr", *EGFR),
        ):
            value = getattr(self, name)
            if isinstance(value, PressureByStatus) and name == "systolic_bp":
                # Each level gets this check when its branch is selected.
                continue
            value = optional_number(value, name, high)
            if value is not None and value < low:
                raise ValueError(f"{name} must be at least {low}")
            object.__setattr__(self, name, value)

    def with_hypertension(self, high: bool):
        """Use the same starting level for a known answer and a sampled one."""
        return replace(self, has_hypertension=high, hypertension_probability=None)

    @property
    def expected_hypertension(self) -> Optional[float]:
        """P(hypertension): the declared status, or the prior when unknown.

        ``None`` if there is neither. That isn't a no.
        """
        if self.hypertension_probability is not None:
            return self.hypertension_probability
        return None if self.has_hypertension is None else float(self.has_hypertension)

    @property
    def known_hypertension(self) -> bool:
        """The status, for code that needs a yes or a no.

        An average is right for one factor alone. It isn't once a second factor, a
        limit or a threshold depends on the status too, so this stops instead.
        """
        p = self.expected_hypertension
        if p not in (0.0, 1.0):
            raise ValueError(
                "the hypertension status is unknown, and this needs a yes or a no: "
                "run it once for each, and average only the final numbers, "
                "weighted by the probability"
            )
        return p == 1.0

    @property
    def has_hypertension_for_sure(self) -> bool:
        """For an effect that is larger with hypertension.

        A person of whom the status isn't known at all keeps the effect as it is: that
        of the average person. A probability still stops the run.
        """
        return self.expected_hypertension is not None and self.known_hypertension

    @property
    def bmi_midpoint(self) -> Optional[float]:
        """Representative BMI value for category. None if the weight isn't known."""
        return {
            None: None,
            "normal": 22.0,
            "overweight": 27.5,
            "obese": 32.5,
            "severely_obese": 40.0,
        }[self.bmi_category]

    @property
    def _hypertension_label(self) -> str:
        """An unknown status is labelled by its probability, so no other result matches."""
        p = self.expected_hypertension
        settled = {
            0.0: "normotensive",
            1.0: "hypertensive",
            None: "hypertension-unknown",
        }
        return settled.get(p, f"hypertension-{p}")

    @property
    def _diabetes_label(self) -> str:
        return {True: "diabetic", False: "nondiabetic", None: "diabetes-unknown"}[
            self.has_diabetes
        ]

    @property
    def key(self) -> str:
        """Unique key for lookup table (v3: includes activity level)."""
        return f"{self.age}_{self.sex}_{self.bmi_category}_{self.smoking_status}_{self._diabetes_label}_{self._hypertension_label}_{self.activity_level}"

    @property
    def key_v2(self) -> str:
        """Key format with hypertension but without activity level."""
        return f"{self.age}_{self.sex}_{self.bmi_category}_{self.smoking_status}_{self._diabetes_label}_{self._hypertension_label}"

    @property
    def key_v1(self) -> str:
        """Legacy key format without hypertension (for backward compatibility)."""
        return f"{self.age}_{self.sex}_{self.bmi_category}_{self.smoking_status}_{self._diabetes_label}"

    def __str__(self) -> str:
        return self.key


@dataclass(frozen=True)
class KnownLipidTreatment(Profile):
    """The person's own items account for cholesterol treatment."""


@dataclass(frozen=True)
class ProtocolProfile(KnownLipidTreatment):
    """A protocol run has already bounded measurements and restored treatment."""


# =============================================================================
# RELATIVE MORTALITY RISKS
# =============================================================================

# BMI relative mortality risks (vs normal weight, BMI 18.5-25)
# Source: Global BMI Mortality Collaboration 2016, Lancet
# https://doi.org/10.1016/S0140-6736(16)30175-1
BMI_MORTALITY_RR = {
    "normal": 1.0,
    "overweight": 1.11,  # BMI 25-30: RR 1.11 (1.10-1.11)
    "obese": 1.44,  # BMI 30-35: RR 1.44 (1.41-1.47)
    # Our own choice for all above 35. The source has 1.92 for 35-40 and 2.71 for 40-60.
    "severely_obese": 2.06,
}

# Smoking relative mortality risks (vs never smokers). One ratio for both sexes and all
# ages is our own choice.
SMOKING_MORTALITY_RR = {
    "never": 1.0,
    # Its source isn't recorded. It matches Gellert et al. 2012, Arch Intern Med: 1.34
    # (1.28-1.40) in people of 60 and older.
    "former": 1.34,
    # Jha et al. 2013, NEJM: 2.8 for men and 3.0 for women
    "current": 2.80,
}

# Physical activity relative mortality risk (vs moderate activity). The values and the
# limits are our own choice, with Lear et al. 2017 (Lancet, PURE) and Ekelund et al. 2016
# (Lancet) in view. Neither has these four groups: see docs/methodology.md.
ACTIVITY_MORTALITY_RR = {
    "sedentary": 1.40,  # No activity in leisure or getting about. We don't ask about sitting
    "light": 1.15,  # Under 150 minutes a week
    "moderate": 1.00,  # 150 to 300 minutes a week
    "active": 0.90,  # 300 minutes a week or more
}


def get_baseline_mortality_multiplier(profile: Profile) -> Optional[float]:
    """The lifestyle component alone, for display and precomputed item metadata."""
    if None in (profile.smoking_status, profile.activity_level, profile.bmi_category):
        return None
    if profile.smoking_status == "not_current":
        from .population import share_that_stopped

        stopped = share_that_stopped(profile)
        smoking = (1 - stopped) * SMOKING_MORTALITY_RR[
            "never"
        ] + stopped * SMOKING_MORTALITY_RR["former"]
    else:
        smoking = SMOKING_MORTALITY_RR[profile.smoking_status]
    return (
        BMI_MORTALITY_RR[profile.bmi_category]
        * smoking
        * ACTIVITY_MORTALITY_RR[profile.activity_level]
    )


# =============================================================================
# INTERVENTION EFFECT MODIFIERS
# =============================================================================

# The effect of an exercise item, by the activity that the person has already.
EXERCISE_MODIFIER_BY_ACTIVITY: dict[Optional[str], float] = {
    "sedentary": 1.20,  # Largest gains from starting exercise
    "light": 1.00,  # Baseline effect
    "moderate": 0.60,  # Already meeting guidelines, smaller marginal gain
    "active": 0.30,  # Already exceeding guidelines, minimal additional benefit
    None: 1.00,  # Not known
}

# Some interventions have modified effectiveness by profile
# These are multiplicative adjustments to the intervention's hazard ratio effect


def get_intervention_modifier(profile: Profile, intervention_category: str) -> float:
    """
    Get multiplicative modifier for intervention effect.

    Some interventions work differently based on baseline risk profile.
    Modifier > 1 means the intervention is MORE effective (HR moves further from 1).
    Modifier < 1 means the intervention is LESS effective (diminishing returns).

    Evidence sources:
    - Exercise: Kodama et al 2009, Wahid et al 2016
    - Diet: Estruch et al 2018 (PREDIMED)
    - Smoking: Doll et al 2004 (British Doctors Study)
    - Activity level effects: Ekelund et al 2016

    Args:
        profile: Demographic profile
        intervention_category: Category of intervention (exercise, diet, etc.)

    Returns:
        Effect modifier (1.0 = no modification, >1 = enhanced effect)
    """
    modifier = 1.0

    if intervention_category == "exercise":
        # Exercise interventions show diminishing returns based on baseline activity
        # Sedentary → active: full effect
        # Already active → more active: much smaller marginal effect
        modifier *= EXERCISE_MODIFIER_BY_ACTIVITY[profile.activity_level]

        # Obese individuals may see larger metabolic improvements
        if profile.bmi_category in ("obese", "severely_obese"):
            modifier *= 1.15  # ~15% larger effect

        # Elderly (age > 70) have slightly smaller mortality effect
        # but larger functional/quality benefits (not captured here)
        if profile.age > 70:
            modifier *= 0.90  # ~10% smaller mortality effect

        # Hypertensive individuals see larger BP reduction from exercise
        if profile.has_hypertension_for_sure:
            modifier *= 1.10

    elif intervention_category == "diet":
        # Diet interventions more effective for those with poor metabolic health
        if profile.bmi_category in ("obese", "severely_obese"):
            modifier *= 1.20  # ~20% larger effect

        # Diabetics see larger metabolic improvements
        if profile.has_diabetes:
            modifier *= 1.15

        # Hypertensives benefit more from DASH/Mediterranean patterns
        if profile.has_hypertension_for_sure:
            modifier *= 1.10

    elif intervention_category == "smoking":
        # Smoking cessation: younger quitters benefit more
        # Doll et al 2004: quitting at 30 gains ~10 years, at 60 gains ~3 years
        if profile.age < 35:
            modifier *= 1.30  # Nearly eliminate excess risk
        elif profile.age < 45:
            modifier *= 1.15
        elif profile.age < 55:
            modifier *= 1.00  # Baseline
        elif profile.age < 65:
            modifier *= 0.85
        else:
            modifier *= 0.70  # Still beneficial but reduced

    elif intervention_category == "stress":
        # Meditation/stress interventions more effective for high-stress individuals
        # Activity level as proxy for stress management capacity
        if profile.activity_level == "sedentary":
            modifier *= 1.15  # More room for improvement

    elif intervention_category == "sleep":
        # Sleep interventions - sedentary individuals often have worse sleep
        if profile.activity_level == "sedentary":
            modifier *= 1.10

    elif intervention_category == "supplement":
        # Supplements generally less effective in healthy populations
        # More effective in those with deficiencies (proxy: poor lifestyle)
        if profile.activity_level == "sedentary" and profile.bmi_category in (
            "obese",
            "severely_obese",
        ):
            modifier *= 1.20  # More likely to have nutritional gaps

    return modifier


def get_intervention_modifier_breakdown(
    profile: Profile, intervention_category: str
) -> dict:
    """
    Get detailed breakdown of intervention effect modifiers.

    Useful for explaining why effect differs by profile.

    Returns:
        Dictionary with component modifiers and final combined modifier
    """
    components = {}
    modifier = 1.0

    if intervention_category == "exercise":
        activity_mod = EXERCISE_MODIFIER_BY_ACTIVITY[profile.activity_level]
        components["activity_level"] = activity_mod
        modifier *= activity_mod

        if profile.bmi_category in ("obese", "severely_obese"):
            components["obesity"] = 1.15
            modifier *= 1.15

        if profile.age > 70:
            components["age_over_70"] = 0.90
            modifier *= 0.90

        if profile.has_hypertension_for_sure:
            components["hypertension"] = 1.10
            modifier *= 1.10

    elif intervention_category == "diet":
        if profile.bmi_category in ("obese", "severely_obese"):
            components["obesity"] = 1.20
            modifier *= 1.20

        if profile.has_diabetes:
            components["diabetes"] = 1.15
            modifier *= 1.15

        if profile.has_hypertension_for_sure:
            components["hypertension"] = 1.10
            modifier *= 1.10

    elif intervention_category == "smoking":
        age_mods = [(35, 1.30), (45, 1.15), (55, 1.00), (65, 0.85), (999, 0.70)]
        for threshold, mod in age_mods:
            if profile.age < threshold:
                components["age_effect"] = mod
                modifier *= mod
                break

    components["combined"] = modifier
    return components


# =============================================================================
# PROFILE GENERATION
# =============================================================================


def generate_all_profiles(
    ages: Optional[list] = None,
    sexes: Optional[list] = None,
    bmi_categories: Optional[list] = None,
    smoking_statuses: Optional[list] = None,
    diabetes_statuses: Optional[list] = None,
    hypertension_statuses: Optional[list] = None,
    activity_levels: Optional[list] = None,
) -> Iterator[Profile]:
    """
    Generate all profile combinations for precomputation.

    Default grid (v2 with hypertension):
    - Ages: 25, 30, 35, ..., 80 (12 points)
    - Sexes: male, female (2)
    - BMI: normal, overweight, obese, severely_obese (4)
    - Smoking: never, former, current (3)
    - Diabetes: False, True (2)
    - Hypertension: False, True (2)
    - Activity: light (fixed - only varies via effect modifiers)

    Total: 12 × 2 × 4 × 3 × 2 × 2 = 1,152 profiles per intervention

    To include activity level in the grid:
        generate_all_profiles(activity_levels=["sedentary", "light", "moderate", "active"])
        → 4,608 profiles per intervention

    Yields:
        Profile objects for each combination
    """
    if ages is None:
        ages = list(range(25, 85, 5))  # 25, 30, 35, ..., 80

    if sexes is None:
        sexes = ["male", "female"]

    if bmi_categories is None:
        bmi_categories = ["normal", "overweight", "obese", "severely_obese"]

    if smoking_statuses is None:
        smoking_statuses = ["never", "former", "current"]

    if diabetes_statuses is None:
        diabetes_statuses = [False, True]

    if hypertension_statuses is None:
        hypertension_statuses = [False, True]

    if activity_levels is None:
        # Default to "light" only to keep grid manageable
        # Activity level primarily affects effect modifiers, not baseline mortality
        activity_levels = ["light"]

    for age in ages:
        for sex in sexes:
            for bmi in bmi_categories:
                for smoking in smoking_statuses:
                    for diabetes in diabetes_statuses:
                        for hypertension in hypertension_statuses:
                            for activity in activity_levels:
                                yield Profile(
                                    age=age,
                                    sex=sex,
                                    bmi_category=bmi,
                                    smoking_status=smoking,
                                    has_diabetes=diabetes,
                                    has_hypertension=hypertension,
                                    activity_level=activity,
                                )


def count_profiles(**kwargs) -> int:
    """Count total profiles without generating them."""
    ages = kwargs.get("ages", list(range(25, 85, 5)))
    sexes = kwargs.get("sexes", ["male", "female"])
    bmi_categories = kwargs.get(
        "bmi_categories", ["normal", "overweight", "obese", "severely_obese"]
    )
    smoking_statuses = kwargs.get("smoking_statuses", ["never", "former", "current"])
    diabetes_statuses = kwargs.get("diabetes_statuses", [False, True])
    hypertension_statuses = kwargs.get("hypertension_statuses", [False, True])
    activity_levels = kwargs.get("activity_levels", ["light"])

    return (
        len(ages)
        * len(sexes)
        * len(bmi_categories)
        * len(smoking_statuses)
        * len(diabetes_statuses)
        * len(hypertension_statuses)
        * len(activity_levels)
    )


# =============================================================================
# PRESET PROFILE CONFIGURATIONS
# =============================================================================

# Standard presets for different use cases

PRESET_MINIMAL = {
    "ages": [30, 50, 70],
    "sexes": ["male", "female"],
    "bmi_categories": ["normal", "obese"],
    "smoking_statuses": ["never", "current"],
    "diabetes_statuses": [False, True],
    "hypertension_statuses": [False],
    "activity_levels": ["light"],
}  # 3 × 2 × 2 × 2 × 2 × 1 × 1 = 48 profiles

PRESET_STANDARD = {
    "ages": list(range(25, 85, 5)),
    "sexes": ["male", "female"],
    "bmi_categories": ["normal", "overweight", "obese", "severely_obese"],
    "smoking_statuses": ["never", "former", "current"],
    "diabetes_statuses": [False, True],
    "hypertension_statuses": [False, True],
    "activity_levels": ["light"],
}  # 12 × 2 × 4 × 3 × 2 × 2 × 1 = 1,152 profiles

PRESET_FULL = {
    "ages": list(range(25, 85, 5)),
    "sexes": ["male", "female"],
    "bmi_categories": ["normal", "overweight", "obese", "severely_obese"],
    "smoking_statuses": ["never", "former", "current"],
    "diabetes_statuses": [False, True],
    "hypertension_statuses": [False, True],
    "activity_levels": ["sedentary", "light", "moderate", "active"],
}  # 12 × 2 × 4 × 3 × 2 × 2 × 4 = 4,608 profiles
