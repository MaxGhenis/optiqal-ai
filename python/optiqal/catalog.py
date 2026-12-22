"""
Intervention Catalog — structured database of supplements and interventions.

Each entry contains literature-derived hazard ratios, confounding priors,
costs, QoL modifiers, and source notes. All HRs are pre-publication-bias-
correction (raw observed values from studies).

Use with `publication_bias_correct()` from `confounding.py` before simulation.
"""

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional

import numpy as np

from . import exercise as _exercise
from .bundles import BUNDLES, Bundle
from .confounding import (
    CATEGORY_PRIORS,
    INTERVENTION_PRIORS,
    ConfoundingPrior,
    publication_bias_correct,
    shrinkage_for_study_quality,
)
from .defaults import (
    DEFAULT_COST_DISCOUNT_RATE,
    DEFAULT_QALY_DISCOUNT_RATE,
    validate_qaly_discount_rate,
)
from .harm_annotations import DEFAULT_HARM_GUARD, HarmGuardMode
from .intervention import (
    AgeBandedIncidence,
    Distribution,
    HarmEffect,
    InteractionRule,
    Intervention,
    InterventionLineage,
    MortalityEffect,
)
from .preventive_items import (
    ALCOHOL_STOP_ID,
    ALCOHOL_STOP_YEARS,
    BP_CUFF_ANNUAL_COST,
    BP_CUFF_ID,
    BP_CUFF_LEAD_TIME_YEARS,
    CDC_ADULT_SCHEDULE_URL,
    CDC_FLU_BURDEN_URL,
    FLU_VACCINE_ANNUAL_COST,
    FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS,
    FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS_SD,
    FLU_VACCINE_HORIZON_YEARS,
    FLU_VACCINE_ID,
    USPSTF_HYPERTENSION_URL,
)
from .priors import load_priors
from .profile import Profile
from .provisional_params import (
    EIGHT_SLEEP_POD6_AIRWAY_TARGET_WEIGHTS,
    EIGHT_SLEEP_POD6_ANNUAL_COST,
    EIGHT_SLEEP_POD6_HR,
    EIGHT_SLEEP_POD6_QOL_ANNUAL,
    EIGHT_SLEEP_POD6_QOL_YEARS,
    EIGHT_SLEEP_POD6_SLEEP_COMPONENT_RELIEF,
    EIGHT_SLEEP_POD6_UPGRADE_ID,
    L_THEANINE_BEDTIME_HR,
    L_THEANINE_BEDTIME_ID,
    L_THEANINE_BEDTIME_INTERACTION_TAGS,
    L_THEANINE_BEDTIME_QOL_ANNUAL,
    L_THEANINE_BEDTIME_QOL_YEARS,
    L_THEANINE_BEDTIME_SLEEP_COMPONENT_RELIEF,
)
from .sleep import (
    SLEEP_COMPONENT_BENEFIT_TAGS,
    SleepBurdenEstimate,
    effective_sleep_component_relief,
    estimate_airway_target_multiplier,
    estimate_sleep_mortality_relief_fraction,
    estimate_sleep_relief_annual_qaly,
    sleep_baseline_mortality_multiplier,
    sleep_intervention_mortality_hr_multiplier,
)
from .sleep_items import (
    CBT_I_COMPONENTS,
    CBT_I_COURSE_PRICE_USD,
    CBT_I_ID,
    CBT_I_QOL_YEARS,
    SLEEP_EXTENSION_COMPONENTS,
    SLEEP_EXTENSION_ID,
    SLEEP_EXTENSION_QOL_YEARS,
    ZOLPIDEM_MOTN_COMPONENTS,
    ZOLPIDEM_MOTN_ID,
    ZOLPIDEM_MOTN_QOL_YEARS,
)
from .sleep_residual import ResidualMode, apply_sleep_residual_rule


@dataclass(frozen=True)
class ProfileEffectRule:
    """Profile-conditioned transport multiplier for an intervention effect."""

    multiplier: float
    bmi_categories: Optional[tuple[str, ...]] = None
    has_diabetes: Optional[bool] = None
    has_hypertension: Optional[bool] = None
    activity_levels: Optional[tuple[str, ...]] = None
    min_age: Optional[int] = None
    max_age: Optional[int] = None

    def matches(self, profile: Profile) -> bool:
        if (
            self.bmi_categories is not None
            and profile.bmi_category not in self.bmi_categories
        ):
            return False
        if self.has_diabetes is not None and profile.has_diabetes != self.has_diabetes:
            return False
        if (
            self.has_hypertension is not None
            and profile.has_hypertension != self.has_hypertension
        ):
            return False
        if (
            self.activity_levels is not None
            and profile.activity_level not in self.activity_levels
        ):
            return False
        if self.min_age is not None and profile.age < self.min_age:
            return False
        if self.max_age is not None and profile.age > self.max_age:
            return False
        return True


@dataclass(frozen=True)
class AccessProfile:
    """Public-facing access and coverage friction metadata."""

    tier: Literal[
        "behavioral",
        "otc",
        "generic_rx",
        "brand_rx_prior_auth",
        "dme_rx",
        "specialist_device",
        "clinician_service",
        "cash_pay",
    ] = "cash_pay"
    coverage_outlook: Literal["na", "likely", "mixed", "unlikely"] = "na"
    friction: Literal["low", "medium", "high"] = "medium"
    notes: str = ""
    # A preventive service that ACA-compliant plans must cover without a
    # copayment or coinsurance when delivered in network (HealthCare.gov,
    # https://www.healthcare.gov/preventive-care-adults/, read 2026-11-29; the
    # list includes the influenza vaccine and blood pressure screening). It
    # changes the price only under an ``InsuranceContext`` with
    # ``covers_aca_preventive=True``.
    aca_preventive: bool = False


# Access tiers a payer can plausibly cover. Behavioral interventions cost
# nothing to begin with, and OTC supplements are excluded from essentially
# every US medical benefit, so neither is payable regardless of insurance.
# ``clinician_service`` is a course of clinician visits (e.g. psychotherapy):
# behavioral health treatment, "such as psychotherapy and counseling", is one
# of the services "all plans must cover" as an essential health benefit
# (https://www.healthcare.gov/coverage/mental-health-substance-abuse-coverage/,
# retrieved 2026-11-29).
COVERABLE_TIERS: frozenset[str] = frozenset(
    {
        "generic_rx",
        "brand_rx_prior_auth",
        "dme_rx",
        "specialist_device",
        "clinician_service",
    }
)


@dataclass(frozen=True)
class InsuranceContext:
    """Converts an item's sticker price into what the patient actually pays.

    Every ``annual_cost`` in this catalog is a cash retail price. That is the
    right number for supplements, which no payer covers, and the wrong number
    for prescriptions and durable medical equipment. Pricing a CPAP or a brand
    hypnotic at retail for someone whose insurance covers it puts a systematic
    thumb on the scale against clinical interventions and in favour of
    cash-pay supplements, because only the supplements were ever priced
    correctly.

    Expected patient cost for a coverable item is

        sticker * [(1 - p_denied) * cost_share + p_denied * 1.0]

    i.e. a covered claim costs ``cost_share`` of sticker, and a denied one
    reverts to full retail. Items outside ``COVERABLE_TIERS`` always cost
    sticker.

    ``denial_rate`` is a modelling prior, not a measured statistic. No payer
    publishes prior-authorization denial rates by coverage outlook, so these
    encode "how likely is this to clear utilization review", judged the same
    way ``conf_alpha``/``conf_beta`` are elsewhere in this catalog. They are
    deliberately not zero even for ``likely`` items: an intervention that
    needs prior authorization sometimes fails it.
    """

    name: str = "uninsured"
    cost_share: float = 1.0
    denial_rate: Mapping[str, float] = field(
        default_factory=lambda: {
            "likely": 0.15,
            "mixed": 0.50,
            "unlikely": 0.85,
            "na": 1.00,
        }
    )
    # An ACA-compliant plan: a covered claim for an ``aca_preventive`` item
    # costs nothing, whatever ``cost_share`` is. HealthCare.gov notes "$0 cost
    # isn't guaranteed in all cases" (out of network, a visit billed for
    # something else); the item's ``denial_rate`` stands for that. False keeps
    # the plain cost-share formula, so ``UNINSURED`` stays at sticker.
    covers_aca_preventive: bool = False

    def __post_init__(self) -> None:
        shares = {"cost_share": self.cost_share}
        shares.update(
            {f"denial_rate[{key!r}]": rate for key, rate in self.denial_rate.items()}
        )
        for name, value in shares.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be a share from 0 to 1, got {value!r}")

    def patient_cost(self, sticker: float, access: AccessProfile) -> float:
        """Expected annual out-of-pocket cost for an item at ``sticker``."""
        if sticker <= 0:
            return 0.0
        if access.tier not in COVERABLE_TIERS:
            return float(sticker)
        p_denied = float(self.denial_rate.get(access.coverage_outlook, 1.0))
        p_denied = min(max(p_denied, 0.0), 1.0)
        covered_share = (
            0.0
            if access.aca_preventive and self.covers_aca_preventive
            else float(self.cost_share)
        )
        share = (1.0 - p_denied) * covered_share + p_denied
        return float(sticker) * share


#: Nobody's coverage. Every price is retail. This reproduces the model's
#: behaviour before insurance was represented at all, so it is the default.
UNINSURED = InsuranceContext(name="uninsured", cost_share=1.0)

#: DC Medicaid managed care. DHCF states there is no cost sharing for
#: beneficiaries enrolled in Medicaid managed care, so a covered claim costs
#: the patient nothing; the residual expected cost is the chance of a denied
#: prior authorization reverting to self-pay.
#: https://dhcf.dc.gov/service/how-are-services-received
DC_MEDICAID_MANAGED_CARE = InsuranceContext(
    name="dc_medicaid_managed_care",
    cost_share=0.0,
)


@dataclass(frozen=True)
class QolEffect:
    """Named non-mortality QALY effect with explicit uncertainty."""

    id: str
    label: str
    annual_qaly: Distribution
    description: str = ""
    source: Optional[str] = None


EVIDENCE_EFFECT_MULTIPLIERS: Dict[
    Literal["high", "moderate", "low", "very-low"], float
] = {
    quality: row["multiplier"]
    for quality, row in load_priors()["evidence_effect_multipliers"].items()
}

EVIDENCE_CONFIDENCE_LABELS: Dict[
    Literal["high", "moderate", "low", "very-low"], Literal["high", "medium", "low"]
] = {
    "high": "high",
    "moderate": "medium",
    "low": "low",
    "very-low": "low",
}

PublicRecommendationLane = Literal[
    "consumer_public", "conditional_public", "personal_only"
]
PublicCondition = Literal[
    "airway_signal",
    "osa_therapy_signal",
    "nasal_dryness_signal",
    "cardiometabolic_signal",
    "metabolic_signal",
    "glp1_signal",
]
PublicDisplayCategory = Literal["exercise", "sleep", "service", "rx", "supplement"]

PublicThresholdSignal = Literal[
    "sleep_breathing_burden",
    "sleep_airway_response_signal",
    "sleep_upper_airway_probability",
    "sleep_nasal_inflammation_probability",
    "sleep_mucus_probability",
]
PublicProfileRuleField = Literal[
    "age",
    "bmi_category",
    "smoking_status",
    "has_diabetes",
    "has_hypertension",
]
PublicProfileRuleOperator = Literal["gte", "eq", "in"]
PublicConditionEvaluationKind = Literal["sleep_any_threshold", "profile_score"]
PUBLIC_RECOMMENDATION_LANE_VALUES: tuple[PublicRecommendationLane, ...] = (
    "consumer_public",
    "conditional_public",
    "personal_only",
)
PUBLIC_DISPLAY_CATEGORY_VALUES: tuple[PublicDisplayCategory, ...] = (
    "exercise",
    "sleep",
    "service",
    "rx",
    "supplement",
)

PUBLIC_CONDITION_VALUES: tuple[PublicCondition, ...] = (
    "airway_signal",
    "osa_therapy_signal",
    "nasal_dryness_signal",
    "cardiometabolic_signal",
    "metabolic_signal",
    "glp1_signal",
)
PUBLIC_THRESHOLD_SIGNAL_VALUES: tuple[PublicThresholdSignal, ...] = (
    "sleep_breathing_burden",
    "sleep_airway_response_signal",
    "sleep_upper_airway_probability",
    "sleep_nasal_inflammation_probability",
    "sleep_mucus_probability",
)
PUBLIC_PROFILE_RULE_FIELDS: tuple[PublicProfileRuleField, ...] = (
    "age",
    "bmi_category",
    "smoking_status",
    "has_diabetes",
    "has_hypertension",
)
PUBLIC_PROFILE_RULE_OPERATORS: tuple[PublicProfileRuleOperator, ...] = (
    "gte",
    "eq",
    "in",
)
PUBLIC_CONDITION_EVALUATION_KINDS: tuple[PublicConditionEvaluationKind, ...] = (
    "sleep_any_threshold",
    "profile_score",
)
PUBLIC_LANE_DATA_PATH = Path(__file__).parent / "data" / "public_policy_lanes.json"
PUBLIC_CONDITION_DATA_PATH = (
    Path(__file__).parent / "data" / "public_policy_conditions.json"
)
PUBLIC_ITEM_POLICY_DATA_PATH = (
    Path(__file__).parent / "data" / "public_policy_items.json"
)


@dataclass(frozen=True)
class PublicThresholdRule:
    """Threshold rule for a public condition trigger."""

    signal: PublicThresholdSignal
    threshold: float
    label: str


@dataclass(frozen=True)
class PublicProfileScoreRule:
    """Score contribution rule for a profile-based public condition."""

    field: PublicProfileRuleField
    operator: PublicProfileRuleOperator
    value: object
    points: int
    label: str

    def matches(self, profile: Profile) -> bool:
        field_value = getattr(profile, self.field)
        if self.operator == "gte":
            return bool(field_value >= self.value)
        if self.operator == "eq":
            return bool(field_value == self.value)
        if self.operator == "in":
            return bool(field_value in self.value)
        return False


@dataclass(frozen=True)
class PublicConditionSpec:
    """Declarative public condition definition used for gating and UI."""

    id: PublicCondition
    label: str
    description: str
    evaluation_kind: PublicConditionEvaluationKind
    hidden_reason: str
    threshold_rules: tuple[PublicThresholdRule, ...] = ()
    profile_rules: tuple[PublicProfileScoreRule, ...] = ()
    profile_score_threshold: Optional[int] = None


@dataclass(frozen=True)
class PublicLaneSpec:
    """Declarative public lane definition used for export and UI."""

    id: PublicRecommendationLane
    label: str
    description: str


@dataclass(frozen=True)
class PublicItemPolicySpec:
    """Declarative per-item public policy metadata."""

    item_id: str
    public_lane: Optional[PublicRecommendationLane] = None
    public_condition: Optional[PublicCondition] = None
    public_display_category_override: Optional[PublicDisplayCategory] = None


@dataclass(frozen=True)
class PublicPolicy:
    """Resolved public-frontier policy that can be overridden without editing the model."""

    lane_specs: Mapping[PublicRecommendationLane, PublicLaneSpec]
    condition_specs: Mapping[PublicCondition, PublicConditionSpec]
    item_policy_specs: Mapping[str, PublicItemPolicySpec]
    excluded_reasons: Mapping[str, str]


def _load_public_lane_specs() -> Dict[PublicRecommendationLane, PublicLaneSpec]:
    """Load declarative public lane definitions from packaged JSON."""
    raw_specs = json.loads(PUBLIC_LANE_DATA_PATH.read_text())
    loaded_specs: Dict[PublicRecommendationLane, PublicLaneSpec] = {}

    if set(raw_specs) != set(PUBLIC_RECOMMENDATION_LANE_VALUES):
        raise ValueError(
            "public_policy_lanes.json must define exactly "
            f"{sorted(PUBLIC_RECOMMENDATION_LANE_VALUES)}, got {sorted(raw_specs)}"
        )

    for lane_id, raw_spec in raw_specs.items():
        if lane_id not in PUBLIC_RECOMMENDATION_LANE_VALUES:
            raise ValueError(f"Unexpected public lane id: {lane_id}")
        loaded_specs[lane_id] = PublicLaneSpec(
            id=lane_id,
            label=str(raw_spec["label"]),
            description=str(raw_spec["description"]),
        )

    return loaded_specs


def _load_public_item_policy_specs() -> Dict[str, PublicItemPolicySpec]:
    """Load declarative per-item public metadata from packaged JSON."""
    raw_specs = json.loads(PUBLIC_ITEM_POLICY_DATA_PATH.read_text())
    loaded_specs: Dict[str, PublicItemPolicySpec] = {}

    for item_id, raw_spec in raw_specs.items():
        public_lane = raw_spec.get("public_lane")
        public_condition = raw_spec.get("public_condition")
        display_category = raw_spec.get("public_display_category_override")

        if (
            public_lane is not None
            and public_lane not in PUBLIC_RECOMMENDATION_LANE_VALUES
        ):
            raise ValueError(f"Unexpected public lane for {item_id}: {public_lane}")
        if (
            public_condition is not None
            and public_condition not in PUBLIC_CONDITION_VALUES
        ):
            raise ValueError(
                f"Unexpected public condition for {item_id}: {public_condition}"
            )
        if (
            display_category is not None
            and display_category not in PUBLIC_DISPLAY_CATEGORY_VALUES
        ):
            raise ValueError(
                f"Unexpected public display category override for {item_id}: {display_category}"
            )

        loaded_specs[item_id] = PublicItemPolicySpec(
            item_id=item_id,
            public_lane=public_lane,
            public_condition=public_condition,
            public_display_category_override=display_category,
        )

    return loaded_specs


def _load_public_condition_specs() -> Dict[PublicCondition, PublicConditionSpec]:
    """Load declarative public condition definitions from packaged JSON."""
    raw_specs = json.loads(PUBLIC_CONDITION_DATA_PATH.read_text())
    loaded_specs: Dict[PublicCondition, PublicConditionSpec] = {}

    if set(raw_specs) != set(PUBLIC_CONDITION_VALUES):
        raise ValueError(
            "public_policy_conditions.json must define exactly "
            f"{sorted(PUBLIC_CONDITION_VALUES)}, got {sorted(raw_specs)}"
        )

    for condition_id, raw_spec in raw_specs.items():
        if condition_id not in PUBLIC_CONDITION_VALUES:
            raise ValueError(f"Unexpected public condition id: {condition_id}")

        evaluation_kind = raw_spec["evaluation_kind"]
        if evaluation_kind not in PUBLIC_CONDITION_EVALUATION_KINDS:
            raise ValueError(
                f"Unexpected evaluation kind for {condition_id}: {evaluation_kind}"
            )

        threshold_rules = []
        for rule in raw_spec.get("threshold_rules", []):
            signal = rule["signal"]
            if signal not in PUBLIC_THRESHOLD_SIGNAL_VALUES:
                raise ValueError(
                    f"Unexpected threshold signal for {condition_id}: {signal}"
                )
            threshold_rules.append(
                PublicThresholdRule(
                    signal=signal,
                    threshold=float(rule["threshold"]),
                    label=str(rule["label"]),
                )
            )

        profile_rules = []
        for rule in raw_spec.get("profile_rules", []):
            field_name = rule["field"]
            operator = rule["operator"]
            value = rule["value"]
            if field_name not in PUBLIC_PROFILE_RULE_FIELDS:
                raise ValueError(
                    f"Unexpected profile field for {condition_id}: {field_name}"
                )
            if operator not in PUBLIC_PROFILE_RULE_OPERATORS:
                raise ValueError(
                    f"Unexpected profile operator for {condition_id}: {operator}"
                )
            if operator == "in" and isinstance(value, list):
                value = tuple(value)
            profile_rules.append(
                PublicProfileScoreRule(
                    field=field_name,
                    operator=operator,
                    value=value,
                    points=int(rule["points"]),
                    label=str(rule["label"]),
                )
            )

        profile_score_threshold = raw_spec.get("profile_score_threshold")
        if evaluation_kind == "profile_score" and profile_score_threshold is None:
            raise ValueError(
                f"profile_score condition {condition_id} requires profile_score_threshold"
            )

        loaded_specs[condition_id] = PublicConditionSpec(
            id=condition_id,
            label=str(raw_spec["label"]),
            description=str(raw_spec["description"]),
            evaluation_kind=evaluation_kind,
            hidden_reason=str(raw_spec["hidden_reason"]),
            threshold_rules=tuple(threshold_rules),
            profile_rules=tuple(profile_rules),
            profile_score_threshold=(
                int(profile_score_threshold)
                if profile_score_threshold is not None
                else None
            ),
        )

    return loaded_specs


PUBLIC_CONDITION_SPECS: Dict[PublicCondition, PublicConditionSpec] = (
    _load_public_condition_specs()
)
PUBLIC_LANE_SPECS: Dict[PublicRecommendationLane, PublicLaneSpec] = (
    _load_public_lane_specs()
)
PUBLIC_ITEM_POLICY_SPECS: Dict[str, PublicItemPolicySpec] = (
    _load_public_item_policy_specs()
)


def _profile_adjusted_hr(hr: float, multiplier: float) -> float:
    if multiplier == 1.0:
        return hr
    return float(np.exp(np.log(hr) * multiplier))


def _sleep_component_relief_effect(
    sleep_estimate: SleepBurdenEstimate,
    sleep_component_relief: Dict[str, float],
    airway_target_weights: Dict[str, float],
) -> Dict[str, float]:
    return effective_sleep_component_relief(
        sleep_estimate,
        sleep_component_relief,
        airway_target_weights,
    )


@dataclass(frozen=True)
class CatalogEntry:
    """A single intervention in the catalog."""

    id: str
    name: str
    category: Literal[
        "rx_current",
        "rx_candidate",
        "supplement_current",
        "supplement_bought",
        "supplement_candidate",
        "sleep_current",
        "sleep_candidate",
    ]
    hr_observed: float  # Raw observed HR from literature (before pub bias correction)
    log_sd: float  # Uncertainty in log(HR)
    conf_alpha: float  # Beta prior alpha for causal fraction
    conf_beta: float  # Beta prior beta for causal fraction
    annual_cost: float  # Annual cost in USD
    qol_annual: float = 0.0  # Annual QoL effect in QALYs (non-mortality)
    qol_effects: List[QolEffect] = field(default_factory=list)
    qol_years: float = 40.0
    has_direct_mortality_effect: bool = True
    harm_effects: List[HarmEffect] = field(default_factory=list)
    interaction_tags: List[str] = field(default_factory=list)
    interaction_rules: List[InteractionRule] = field(default_factory=list)
    benefit_tags: List[str] = field(default_factory=list)
    exclusive_group: Optional[str] = None
    sleep_component_relief: Dict[str, float] = field(default_factory=dict)
    airway_target_weights: Dict[str, float] = field(default_factory=dict)
    profile_effect_rules: List[ProfileEffectRule] = field(default_factory=list)
    # Optional genotype-conditioned HR multipliers. Typed as ``List`` of a
    # late-imported ``GeneticEffectRule`` so the core catalog doesn't
    # force the optional genetics module into public builds. Rules fire
    # only when ``profile.genetic_profile`` is set and a matching
    # phenotype is present.
    genetic_effect_rules: List["Any"] = field(default_factory=list)
    access_profile: AccessProfile = field(default_factory=AccessProfile)
    notes: str = ""
    sources: List[str] = field(default_factory=list)
    study_ids: List[str] = field(default_factory=list)
    evidence_quality: Literal["high", "moderate", "low", "very-low"] = "moderate"
    # Per-item publication-bias tier. When unset, the catalog falls back to the
    # caller's (AnalysisConfig) ``pub_bias_shrinkage`` value — preserving prior
    # behavior. Tiered shrinkage lets a PCPT-scale RCT keep most of its effect
    # while a small supplement-industry trial loses half of it.
    study_quality: Optional[str] = None
    # Optional allocation of bundled cost. When this item is packaged inside a
    # larger bundle (e.g. Blueprint Essential Capsules), ``bundle_cost_share``
    # is the dollar amount attributed to this item per year. The sim uses
    # ``effective_annual_cost()`` so $0 bundled items no longer free-ride.
    bundle_cost_share: float = 0.0
    bundle_id: Optional[str] = None
    # Two switches the protocol overlay sets (``apply_spec_to_catalog_entry``):
    # a yearly quality-of-life loss kept apart from ``qol_annual`` so it takes
    # the harm guard, and whether sleep relief may add a mortality gain on top
    # of ``hr_observed``.
    qol_penalty_annual: float = 0.0
    sleep_relief_adds_mortality: bool = True
    public_lane: PublicRecommendationLane = "personal_only"
    public_condition: Optional[PublicCondition] = None
    public_display_category_override: Optional[PublicDisplayCategory] = None
    # Valued only in the ground-up path: the generic entry is a null shell
    # (no benefit) and a ground-up spec computes the personal value from
    # runtime inputs. ``get_catalog`` leaves these entries out unless asked,
    # so ``analyze``, ``simulate_catalog`` and the web API, and any page built
    # from them, never list the shell as if it were the item's value. The
    # ground-up path reads ``CATALOG`` directly and keeps them.
    ground_up_only: bool = False

    def profile_effect_multiplier(self, profile: Optional[Profile]) -> float:
        """Transport-study effects into the user profile with explicit shrinkage rules.

        Includes genotype-derived multipliers when ``profile.genetic_profile``
        is populated (optional genetics module; private builds only). Each
        matching rule's multiplier is composed multiplicatively, same as
        demographic rules.
        """
        if profile is None:
            return 1.0
        p_hypertension = getattr(profile, "hypertension_probability", None)
        if p_hypertension is not None and any(
            rule.has_hypertension is not None for rule in self.profile_effect_rules
        ):
            # Hypertension status unknown: take the expectation over the two
            # statuses instead of reading an unrecorded BP as normotensive.
            p = float(p_hypertension)
            with_htn = self.profile_effect_multiplier(
                replace(profile, has_hypertension=True, hypertension_probability=None)
            )
            without_htn = self.profile_effect_multiplier(
                replace(profile, has_hypertension=False, hypertension_probability=None)
            )
            return p * with_htn + (1.0 - p) * without_htn
        multiplier = 1.0
        for rule in self.profile_effect_rules:
            if rule.matches(profile):
                multiplier *= rule.multiplier
        genetic_profile = getattr(profile, "genetic_profile", None)
        if genetic_profile is not None:
            for rule in self.genetic_effect_rules:
                # Late-bound call via duck typing keeps the core catalog
                # decoupled from optiqal.genetics.
                if getattr(rule, "matches", lambda _: False)(genetic_profile):
                    multiplier *= float(getattr(rule, "multiplier", 1.0))
        return multiplier

    def evidence_effect_multiplier(self) -> float:
        """Shrink benefit claims when the evidence base is weak or very indirect."""
        return EVIDENCE_EFFECT_MULTIPLIERS[self.evidence_quality]

    def evidence_confidence(self) -> Literal["high", "medium", "low"]:
        return EVIDENCE_CONFIDENCE_LABELS[self.evidence_quality]

    def _qol_annual_parts(self, residual_mode: ResidualMode) -> list[float]:
        """The yearly QoL claims the simulation guards one by one."""
        residual = apply_sleep_residual_rule(
            self.id,
            self.qol_annual,
            residual_mode,
            sleep_component_relief=self.sleep_component_relief,
        )
        return [
            residual,
            -self.qol_penalty_annual,
            *(effect.annual_qaly.mean for effect in self.qol_effects),
        ]

    def raw_qol_annual(self, residual_mode: ResidualMode = "evidence_rule") -> float:
        """Annual non-mortality QALY after the residual rule, before shrinkage."""
        return sum(self._qol_annual_parts(residual_mode))

    def effective_qol_annual(
        self,
        residual_mode: ResidualMode = "evidence_rule",
        harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
    ) -> float:
        # Same replacement rule as the draw path, claim by claim: calibrated
        # guard for annotated positive claims, legacy flat multiplier
        # otherwise. Under the default harm_guard a classified negative claim
        # takes the harm guard instead when it retains less than the legacy
        # multiplier (catalog_negative_qol_guard), so a sourced claim keeps
        # the legacy value; "benefits_only" keeps the legacy flat multiplier
        # on every negative claim.
        from .harm_annotations import catalog_negative_qol_guard
        from .qol_annotations import general_qol_evidence_for

        legacy = self.evidence_effect_multiplier()
        gain_evidence = general_qol_evidence_for(
            self.id,
            residual_mode=residual_mode,
            sleep_component_relief=self.sleep_component_relief,
        )
        loss_evidence = catalog_negative_qol_guard(self.id, legacy, harm_guard)
        gain = legacy if gain_evidence is None else gain_evidence.multiplier_mean
        loss = legacy if loss_evidence is None else loss_evidence.multiplier_mean
        return sum(
            part * (gain if part > 0 else loss)
            for part in self._qol_annual_parts(residual_mode)
        )

    def raw_sleep_qol_annual(
        self,
        sleep_estimate: Optional[SleepBurdenEstimate],
    ) -> float:
        if sleep_estimate is None or not self.sleep_component_relief:
            return 0.0
        return estimate_sleep_relief_annual_qaly(
            sleep_estimate,
            _sleep_component_relief_effect(
                sleep_estimate,
                self.sleep_component_relief,
                self.airway_target_weights,
            ),
        )

    def effective_pub_bias_shrinkage(self, fallback: float = 0.30) -> float:
        """Resolve the publication-bias shrinkage used for this entry."""
        return shrinkage_for_study_quality(self.study_quality, fallback=fallback)

    def corrected_hr_observed(
        self,
        pub_bias_shrinkage: float = 0.30,
        profile: Optional[Profile] = None,
    ) -> float:
        """Observed HR after publication-bias, evidence, and profile transport shrinkage.

        ``pub_bias_shrinkage`` is the fallback when ``self.study_quality`` is
        not set. When the entry declares a ``study_quality``, that tier wins.
        """
        shrinkage = self.effective_pub_bias_shrinkage(fallback=pub_bias_shrinkage)
        hr = publication_bias_correct(self.hr_observed, shrinkage=shrinkage)
        combined_multiplier = (
            self.profile_effect_multiplier(profile) * self.evidence_effect_multiplier()
        )
        return _profile_adjusted_hr(hr, combined_multiplier)

    def effective_annual_cost(
        self,
        insurance: Optional["InsuranceContext"] = None,
    ) -> float:
        """This item's yearly price, or its share of the product it comes in.

        An item with a price of its own is bought on its own and pays only
        that. One without (``annual_cost=0``) comes inside a product, and
        ``bundle_cost_share`` is its part of the product's price: right for
        comparing items, not for adding them up. A set of items pays for the
        whole product once (``bundles.purchase_cost``).

        ``insurance`` converts the sticker price into expected out-of-pocket
        cost via ``access_profile``. Omitting it prices everything at retail.
        """
        sticker = float(self.annual_cost) or float(self.bundle_cost_share)
        if insurance is None:
            return sticker
        return insurance.patient_cost(sticker, self.access_profile)

    def shared_product(self) -> Optional[Bundle]:
        """The product this item has to be bought in; None if sold on its own."""
        return None if self.annual_cost else BUNDLES.get(self.bundle_id or "")

    def _effective_sleep_component_relief(
        self,
        sleep_estimate: SleepBurdenEstimate,
    ) -> Dict[str, float]:
        relief = _sleep_component_relief_effect(
            sleep_estimate,
            self.sleep_component_relief,
            self.airway_target_weights,
        )
        # Prefer the calibrated per-claim evidence guard (study-quality
        # shrinkage x transport prior) when this item is annotated; the flat
        # evidence_quality multiplier stays as the legacy fallback. This is a
        # replacement, never a stack — an annotated claim must not be shrunk
        # twice. The guarded relief flows to the QoL leg AND the sleep
        # mortality multiplier, which is applied after the confounding step
        # and previously carried no evidence adjustment of its own.
        from .qol_annotations import sleep_relief_evidence_for

        evidence = sleep_relief_evidence_for(self.id)
        multiplier = (
            evidence.multiplier_mean
            if evidence is not None
            else self.evidence_effect_multiplier()
        )
        if multiplier == 1.0:
            return relief
        return {component: value * multiplier for component, value in relief.items()}

    def sleep_qol_annual(
        self,
        sleep_estimate: Optional[SleepBurdenEstimate],
    ) -> float:
        """Map a personalized sleep phenotype into intervention-specific annual QALY relief."""
        if sleep_estimate is None or not self.sleep_component_relief:
            return 0.0
        return estimate_sleep_relief_annual_qaly(
            sleep_estimate,
            self._effective_sleep_component_relief(sleep_estimate),
        )

    def airway_effect_multiplier(
        self,
        sleep_estimate: Optional[SleepBurdenEstimate],
    ) -> float:
        if not self.airway_target_weights:
            return 1.0
        return estimate_airway_target_multiplier(
            sleep_estimate,
            self.airway_target_weights,
        )

    def sleep_mortality_relief_fraction(
        self,
        sleep_estimate: Optional[SleepBurdenEstimate],
    ) -> float:
        """Fraction of current sleep-related mortality burden relieved by this intervention."""
        if sleep_estimate is None or not self.sleep_component_relief:
            return 0.0
        return estimate_sleep_mortality_relief_fraction(
            sleep_estimate,
            self._effective_sleep_component_relief(sleep_estimate),
        )

    def sleep_mortality_hr_multiplier(
        self,
        sleep_estimate: Optional[SleepBurdenEstimate],
    ) -> float:
        """Relative HR improvement from reducing the user's sleep-related mortality burden."""
        if (
            sleep_estimate is None
            or not self.sleep_component_relief
            or not self.sleep_relief_adds_mortality
        ):
            return 1.0
        return sleep_intervention_mortality_hr_multiplier(
            sleep_estimate,
            self._effective_sleep_component_relief(sleep_estimate),
        )

    def to_intervention(
        self,
        pub_bias_shrinkage: float = 0.30,
        profile: Optional[Profile] = None,
        harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
    ) -> Intervention:
        """Convert to an Intervention object with publication bias correction.

        ``harm_guard="symmetric_floor"`` (default) shrinks unsourced harm
        losses with the same evidence machinery benefits get, but never below
        the mildest tier (``harm_annotations``);
        ``"benefits_only"`` passes every harm through unchanged.
        """
        from .harm_annotations import (
            guarded_harm_effects,
            guarded_interaction_rules,
        )

        hr = self.corrected_hr_observed(pub_bias_shrinkage, profile)
        mortality = None
        confounding_prior = None
        if self.has_direct_mortality_effect:
            # Use hr-centered lognormal so E[HR] == hr exactly and downstream
            # Distribution.mean returns hr without floating-point drift.
            mortality = MortalityEffect(
                hazard_ratio=Distribution(
                    type="lognormal",
                    params={"hr": hr, "log_sd": self.log_sd},
                ),
            )
            confounding_prior = ConfoundingPrior(
                alpha=self.conf_alpha,
                beta=self.conf_beta,
            )
        return Intervention(
            id=self.id,
            name=self.name,
            category="diet",  # Generic; actual confounding prior is explicit
            mortality=mortality,
            harm_model=guarded_harm_effects(self.id, self.harm_effects, harm_guard),
            interaction_tags=list(self.interaction_tags),
            interaction_rules=guarded_interaction_rules(
                self.interaction_rules, harm_guard
            ),
            confounding_prior=confounding_prior,
            evidence_quality=self.evidence_quality,
            lineage=InterventionLineage(
                estimand="Lifetime net QALY delta versus not doing the intervention",
                model_version="canonical-v1",
                study_ids=list(self.study_ids),
            ),
        )


# =============================================================================
# CATALOG
# =============================================================================

CATALOG: Dict[str, CatalogEntry] = {}


def _catalog_entry(
    item_id: str,
    name: str,
    category: Literal[
        "rx_current",
        "rx_candidate",
        "supplement_current",
        "supplement_bought",
        "supplement_candidate",
        "sleep_current",
        "sleep_candidate",
    ],
    **kwargs: Any,
) -> CatalogEntry:
    """Build a production entry from its centrally loaded confounding prior."""
    prior = INTERVENTION_PRIORS[item_id]
    return CatalogEntry(
        id=item_id,
        name=name,
        category=category,
        conf_alpha=prior.alpha,
        conf_beta=prior.beta,
        **kwargs,
    )


SEDATION_STACK_RULE = InteractionRule(
    id="sedation_stack",
    requires_tags=["sedating"],
    minimum_matches=2,
    allocation="split_across_matches",
    description=(
        "Unsourced judgment: extra grogginess and coordination cost from stacking "
        "pharmacologic hypnotics."
    ),
    annual_qaly_loss=Distribution(type="point", params={"value": 0.0015}),
)

BLEEDING_STACK_RULE = InteractionRule(
    id="bleeding_stack",
    requires_tags=["bleeding_stack"],
    minimum_matches=3,
    allocation="split_across_matches",
    description="Small but non-zero additive bleeding risk from combining several blood-thinning agents.",
    event_probability=Distribution(type="point", params={"value": 0.0008}),
    event_qaly_loss=Distribution(type="point", params={"value": 0.05}),
)

DUPLICATE_VITAMIN_D_RULE = InteractionRule(
    id="duplicate_vitamin_d",
    requires_tags=["vitamin_d"],
    minimum_matches=2,
    allocation="split_across_matches",
    description="Redundant vitamin D dosing in an already replete user adds nuisance and modest downside.",
    annual_qaly_loss=Distribution(type="point", params={"value": 0.0002}),
)


def _add(entry: CatalogEntry) -> None:
    policy = PUBLIC_ITEM_POLICY_SPECS.get(entry.id)
    if policy is not None:
        entry = replace(
            entry,
            public_lane=policy.public_lane or entry.public_lane,
            public_condition=policy.public_condition,
            public_display_category_override=(
                policy.public_display_category_override
                or entry.public_display_category_override
            ),
        )
    CATALOG[entry.id] = entry


# ---------------------------------------------------------------------------
# Prescriptions — current
# ---------------------------------------------------------------------------
_add(
    _catalog_entry(
        "finasteride_1.25mg",
        "Finasteride 1.25mg",
        "rx_current",
        hr_observed=0.93,
        log_sd=0.10,
        annual_cost=171,  # $14.99 / (8*4 doses) * 365 = $171/yr
        qol_annual=0.015,
        harm_effects=[
            HarmEffect(
                id="sexual_or_mood_side_effects",
                description="Persistent sexual or mood side effects in a minority of users.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.0015, "sd": 0.0007}
                ),
            ),
        ],
        notes="PCPT RCT n=18882. Hair preservation.",
    )
)
_add(
    _catalog_entry(
        "tadalafil_2.5mg",
        "Tadalafil 2.5mg",
        "rx_current",
        hr_observed=0.88,
        log_sd=0.15,
        annual_cost=252,  # $20.72 / 30 * 365 = $252/yr
        qol_annual=0.020,
        harm_effects=[
            HarmEffect(
                id="headache_or_hypotension",
                description="Rare symptomatic hypotension or other PDE5 adverse effects.",
                event_probability=Distribution(type="point", params={"value": 0.002}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.02}),
            ),
        ],
        interaction_tags=["vasodilator"],
        notes="Anderson 2016 obs HR 0.67. Endothelial RCTs.",
    )
)
_add(
    _catalog_entry(
        "trazodone_50mg",
        "Trazodone 50mg",
        "rx_current",
        hr_observed=1.00,
        log_sd=0.05,
        annual_cost=223,  # $18.34 / 30 * 365 = $223/yr
        qol_annual=0.0005,
        has_direct_mortality_effect=False,
        exclusive_group="insomnia_rx",
        harm_effects=[
            HarmEffect(
                id="daytime_sedation",
                description="Residual morning grogginess or orthostatic effects.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.0012, "sd": 0.0005}
                ),
            ),
        ],
        interaction_tags=["sedating"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "duration": 0.22,
            "continuity": 0.20,
            "quality": 0.25,
            "daytime": 0.12,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="generic_rx",
            coverage_outlook="likely",
            friction="low",
            notes="Generic prescription. Usually lower-friction than branded insomnia agents if a clinician is willing to prescribe it.",
        ),
        notes="Sleep maintenance. No mortality data.",
        evidence_quality="moderate",
    )
)
_add(
    _catalog_entry(
        "doxepin_3mg",
        "Doxepin 3mg",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=60,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        exclusive_group="insomnia_rx",
        harm_effects=[
            HarmEffect(
                id="antihistamine_hangover",
                description="Possible morning grogginess, dry mouth, or anticholinergic nuisance.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00035, "sd": 0.00018}
                ),
            ),
        ],
        interaction_tags=["sedating"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "duration": 0.08,
            "continuity": 0.22,
            "quality": 0.10,
            "daytime": 0.06,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="generic_rx",
            coverage_outlook="likely",
            friction="low",
            notes="Generic prescription. Often easier to cover than branded DORAs.",
        ),
        notes=(
            "Low-dose doxepin is guideline-supported for sleep-maintenance insomnia. "
            "Respiratory caution exists in severe sleep apnea, but it is not clearly contraindicated in mild OSA."
        ),
        sources=[
            "https://aasm.org/resources/pdf/pharmacologictreatmentofinsomnia.pdf",
            "https://www.accessdata.fda.gov/drugsatfda_docs/label/2010/022036lbl.pdf",
        ],
        evidence_quality="moderate",
    )
)
_add(
    _catalog_entry(
        "daridorexant_25mg",
        "Daridorexant 25mg",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=6156,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        exclusive_group="insomnia_rx",
        harm_effects=[
            HarmEffect(
                id="next_day_somnolence",
                description="Residual somnolence or dizziness in a minority of users.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00022, "sd": 0.00012}
                ),
            ),
        ],
        interaction_tags=["sedating"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "duration": 0.12,
            "continuity": 0.24,
            "quality": 0.12,
            "daytime": 0.10,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="brand_rx_prior_auth",
            coverage_outlook="mixed",
            friction="high",
            notes="Brand-only DORA. Coverage often depends on prior authorization and plan-specific insomnia criteria.",
        ),
        notes=(
            "Dual orexin receptor antagonist with direct mild-to-moderate OSA respiratory-safety data. "
            "Modeled as a cleaner maintenance-insomnia option than trazodone, but very expensive."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/35065036/",
            "https://pubmed.ncbi.nlm.nih.gov/33305817/",
            "https://pubmed.ncbi.nlm.nih.gov/39543812/",
        ],
        evidence_quality="high",
    )
)
_add(
    _catalog_entry(
        "lemborexant_5mg",
        "Lemborexant 5mg",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=4350,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        exclusive_group="insomnia_rx",
        harm_effects=[
            HarmEffect(
                id="next_day_somnolence",
                description="Residual somnolence, balance impairment, or orexin-class parasomnia burden.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00028, "sd": 0.00014}
                ),
            ),
        ],
        interaction_tags=["sedating"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "duration": 0.13,
            "continuity": 0.28,
            "quality": 0.13,
            "daytime": 0.09,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="brand_rx_prior_auth",
            coverage_outlook="mixed",
            friction="high",
            notes="Brand-only DORA. Coverage often depends on prior authorization and prior step-therapy failures.",
        ),
        notes=(
            "Dual orexin receptor antagonist with direct respiratory-safety data in mild through severe OSA. "
            "Modeled as slightly more efficacious than daridorexant for maintenance insomnia, but with a bit more next-day drag."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/32585700/",
            "https://pubmed.ncbi.nlm.nih.gov/32187781/",
            "https://pubmed.ncbi.nlm.nih.gov/37677076/",
            "https://pubmed.ncbi.nlm.nih.gov/40848323/",
        ],
        evidence_quality="high",
    )
)
_add(
    _catalog_entry(
        "suvorexant_10mg",
        "Suvorexant 10mg",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=5686,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        exclusive_group="insomnia_rx",
        harm_effects=[
            HarmEffect(
                id="next_day_somnolence",
                description="Residual somnolence plus orexin-class complex sleep behavior and cataplexy-like burden.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00045, "sd": 0.0002}
                ),
            ),
        ],
        interaction_tags=["sedating"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "duration": 0.11,
            "continuity": 0.22,
            "quality": 0.11,
            "daytime": 0.08,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="brand_rx_prior_auth",
            coverage_outlook="mixed",
            friction="high",
            notes="Brand-only DORA. May be covered, but often with prior authorization and more respiratory caution than newer peers.",
        ),
        notes=(
            "Dual orexin receptor antagonist with clear insomnia efficacy, but the label keeps more respiratory caution in OSA "
            "than daridorexant or lemborexant. Modeled as a middling trazodone alternative for mild OSA."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/27397664/",
            "https://pubmed.ncbi.nlm.nih.gov/26194728/",
            "https://pubmed.ncbi.nlm.nih.gov/39543812/",
            "https://www.drugs.com/pro/belsomra.html",
        ],
        evidence_quality="low",
    )
)
# Metric-change sleep items (added 2026-11-29). Their relief fractions are
# personal: the ground-up spec computes them at runtime from the person's
# baseline sleep metrics (optiqal/sleep_items.py). The catalog lists the
# components each item acts on at relief 0.0, so the ground-up sleep-stack
# search and overlap tags see them. They are ground_up_only: a population path
# has no personal baseline to compute a counterfactual on, and listing the
# shell there would show the item as worth nothing.
_add(
    _catalog_entry(
        CBT_I_ID,
        "CBT-I course (therapist-led)",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        # One-time course: with qol_years 1.0 the engine's discounted cost
        # over the effect window equals the course price exactly.
        annual_cost=CBT_I_COURSE_PRICE_USD,
        qol_annual=0.0,
        qol_years=CBT_I_QOL_YEARS,
        has_direct_mortality_effect=False,
        sleep_component_relief={component: 0.0 for component in CBT_I_COMPONENTS},
        benefit_tags=[
            SLEEP_COMPONENT_BENEFIT_TAGS[component] for component in CBT_I_COMPONENTS
        ],
        access_profile=AccessProfile(
            tier="clinician_service",
            coverage_outlook="likely",
            friction="high",
            notes=(
                "Course of psychotherapy visits, an essential health benefit. "
                "Coverage is likely; finding a clinician trained in CBT-I is the "
                "main barrier."
            ),
        ),
        notes=(
            "Multicomponent cognitive behavioral therapy for insomnia, first-line "
            "for chronic insomnia in the ACP and AASM guidelines. A one-time course "
            "of an intake and four sessions; the effect window is the 12 months "
            "the follow-up trials cover. Relief is computed per person from the "
            "pooled change in wake after sleep onset and sleep latency; sources "
            "and figures are in optiqal/sleep_items.py."
        ),
        sources=[
            "https://www.healthcare.gov/coverage/mental-health-substance-abuse-coverage/",
        ],
        # ACP grades the CBT-I evidence moderate quality (strong recommendation).
        evidence_quality="moderate",
        ground_up_only=True,
    )
)
_add(
    _catalog_entry(
        SLEEP_EXTENSION_ID,
        "Sleep extension (earlier bedtime)",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        # Behavioural: no price. Optiqal does not value time, so the extra
        # time in bed costs nothing in this model.
        annual_cost=0.0,
        qol_annual=0.0,
        qol_years=SLEEP_EXTENSION_QOL_YEARS,
        has_direct_mortality_effect=False,
        sleep_component_relief={
            component: 0.0 for component in SLEEP_EXTENSION_COMPONENTS
        },
        benefit_tags=[
            SLEEP_COMPONENT_BENEFIT_TAGS[component]
            for component in SLEEP_EXTENSION_COMPONENTS
        ],
        access_profile=AccessProfile(
            tier="behavioral",
            coverage_outlook="na",
            friction="medium",
            notes="Earlier bedtime to extend time in bed; no product or visit.",
        ),
        notes=(
            "Behavioural sleep extension: an earlier bedtime aimed at 8.5 h in "
            "bed, which added about 1.2 h of actigraphy sleep in habitual short "
            "sleepers with overweight. Relief is computed per person by adding "
            "that change to measured habitual duration; sources and figures are "
            "in optiqal/sleep_items.py."
        ),
        evidence_quality="moderate",
        ground_up_only=True,
    )
)
_add(
    _catalog_entry(
        ZOLPIDEM_MOTN_ID,
        "Zolpidem SL 1.75/3.5 mg (middle-of-the-night rescue)",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        # Priced per rescue night at runtime (NADAC per tablet x the logged
        # rescue nights a year); the population catalog path has no rescue
        # frequency, so it carries no price and no relief.
        annual_cost=0.0,
        qol_annual=0.0,
        qol_years=ZOLPIDEM_MOTN_QOL_YEARS,
        has_direct_mortality_effect=False,
        # Label 2.3 advises against use with other sedative-hypnotics, so it
        # shares the insomnia_rx group: the optimizers hold at most one.
        exclusive_group="insomnia_rx",
        # No harm_effects: the labels give no magnitude for next-day
        # impairment, complex sleep behaviours or desaturation, and an
        # authored size would be an unsourced harm. The unquantified label
        # harms are listed in the spec's model_details at runtime.
        interaction_tags=["sedating"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            component: 0.0 for component in ZOLPIDEM_MOTN_COMPONENTS
        },
        benefit_tags=[
            SLEEP_COMPONENT_BENEFIT_TAGS[component]
            for component in ZOLPIDEM_MOTN_COMPONENTS
        ],
        access_profile=AccessProfile(
            tier="generic_rx",
            # Judgment: generic, but a Schedule IV hypnotic whose sublingual
            # form plan formularies often restrict; coverage is mixed.
            coverage_outlook="mixed",
            friction="medium",
            notes=(
                "Generic Schedule IV prescription, taken in bed only after a "
                "night awakening with at least 4 hours of bedtime left."
            ),
        ),
        notes=(
            "Low-dose sublingual zolpidem labelled for middle-of-the-night "
            "awakenings: 1.75 mg for women and adults over 65, 3.5 mg for men, "
            "once a night with at least 4 hours left in bed. Value scales with "
            "the rescue nights logged in the dose log; with none logged the "
            "item needs input. Sources and figures are in "
            "optiqal/sleep_items.py."
        ),
        evidence_quality="moderate",
        ground_up_only=True,
    )
)
_add(
    _catalog_entry(
        "nasacort_nightly",
        "Nasacort nightly",
        "sleep_current",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=120,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        sleep_component_relief={
            "breathing": 0.24,
            "continuity": 0.05,
            "quality": 0.06,
        },
        airway_target_weights={
            "upper_airway": 0.4,
            "nasal_inflammation": 0.6,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_continuity_support",
            "sleep_quality_support",
        ],
        access_profile=AccessProfile(
            tier="otc",
            coverage_outlook="na",
            friction="low",
            notes="Over-the-counter nasal steroid. Easy to trial without specialist access.",
        ),
        notes=(
            "Best-supported for congestion-mediated sleep disturbance and as an adjunct "
            "in nasal-obstruction OSA phenotypes. Main benefit is upper-airway, not "
            "general prevention. The treatment trials enrolled people with rhinitis: "
            "the effect transports only to congestion-driven snoring or OSA."
        ),
        # Young 1997 (PMID 9042068) and Kramer 2004 (PMID 15124166) are
        # association studies: nasal congestion goes with sleep-disordered
        # breathing; neither tests a nasal steroid. The treatment evidence is
        # two small placebo-controlled crossover RCTs of fluticasone, both in
        # rhinitis:
        # - Kiely 2004, Thorax 59:50 (PMID 14694248): 24 snorers with rhinitis,
        #   23 completed; median within-subject AHI change -3.2/h (95% CI -17.7
        #   to -0.2) vs placebo; snoring and sleep quality unchanged; diary
        #   congestion and daytime alertness improved.
        # - Craig 2003, Allergy Asthma Proc 24:53 (PMID 12635578): 32
        #   subjects with perennial allergic rhinitis; subjective sleep improved
        #   (p = 0.04) with no change in AHI.
        # Both trials are cited on the QoL annotations and the ground-up spec.
        # They stay out of `sources` until an independently verified study row
        # backs them (a bare catalog citation adds an unverified atom).
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/9042068/",
            "https://pubmed.ncbi.nlm.nih.gov/30154874/",
            "https://pubmed.ncbi.nlm.nih.gov/15124166/",
        ],
        # Judgment: GRADE-style "low". The cited RCTs start high and are
        # downgraded twice: imprecision (crossovers of 23 and 32 people) and
        # indirectness (rhinitis populations). The two trials also disagree:
        # Kiely found AHI fell with sleep quality unchanged, Craig found
        # subjective sleep improved with AHI unchanged. The grade was "high"
        # while the cited sources were association studies.
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        "nasal_strips_nightly",
        "Nasal strips nightly",
        "sleep_current",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=180,
        qol_annual=0.0001,
        has_direct_mortality_effect=False,
        sleep_component_relief={
            "breathing": 0.14,
            "quality": 0.05,
        },
        airway_target_weights={
            "upper_airway": 0.8,
            "nasal_inflammation": 0.2,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_quality_support",
        ],
        access_profile=AccessProfile(
            tier="otc",
            coverage_outlook="na",
            friction="low",
            notes="Over-the-counter and easy to test immediately, but usually only a modest airway aid.",
        ),
        notes=(
            "Primarily a subjective nasal-congestion and snoring aid. Helps when the "
            "problem is upper-airway narrowing, but usually not a large standalone OSA treatment."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/30154874/",
        ],
        evidence_quality="moderate",
    )
)
_add(
    _catalog_entry(
        "humidifier_nightly",
        "Humidifier nightly",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.06,
        annual_cost=80,
        qol_annual=0.00005,
        has_direct_mortality_effect=False,
        sleep_component_relief={
            "breathing": 0.05,
            "continuity": 0.03,
            "quality": 0.05,
        },
        airway_target_weights={
            "upper_airway": 0.25,
            "nasal_inflammation": 0.65,
            "mucus": 0.10,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_continuity_support",
            "sleep_quality_support",
        ],
        access_profile=AccessProfile(
            tier="cash_pay",
            coverage_outlook="na",
            friction="low",
            notes="Low-friction bedroom hardware, but only attractive if the room is actually dry and you keep humidity in a safe range.",
        ),
        notes=(
            "Modeled as a small dryness / nasal-comfort intervention, not a meaningful standalone OSA treatment. "
            "Best case is low ambient humidity or waking with dry irritated nasal passages."
        ),
        sources=[
            "https://www.aaaai.org/tools-for-the-public/conditions-library/allergies/humidifiers-and-indoor-allergies",
            "https://www.epa.gov/mold/mold-course-chapter-2",
            "https://pubmed.ncbi.nlm.nih.gov/3348500/",
        ],
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        "mouth_tape_nightly",
        "Mouth tape nightly",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.06,
        annual_cost=220,
        qol_annual=0.00008,
        has_direct_mortality_effect=False,
        harm_effects=[
            HarmEffect(
                id="mouth_tape_irritation_or_fragmentation",
                description="Skin irritation, discomfort, or fragmented sleep if it feels intolerable.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00018, "sd": 0.0001}
                ),
            ),
        ],
        sleep_component_relief={
            "breathing": 0.10,
            "quality": 0.04,
            "continuity": 0.02,
        },
        airway_target_weights={
            "upper_airway": 1.0,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_quality_support",
            "sleep_continuity_support",
        ],
        access_profile=AccessProfile(
            tier="cash_pay",
            coverage_outlook="na",
            friction="low",
            notes="Low-friction cash-pay adjunct. Best case is a clear mouth-breathing phenotype with decent nasal patency.",
        ),
        notes=(
            "Modeled as a phenotype-specific mouth-breathing intervention, not a generic OSA fix. "
            "The evidence suggests some benefit in mild OSA or snoring when habitual open-mouth breathing is part of the problem, "
            "but the literature is still thin."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/25450408/",
            "https://pubmed.ncbi.nlm.nih.gov/38780959/",
            "https://pubmed.ncbi.nlm.nih.gov/39662104/",
            "https://pubmed.ncbi.nlm.nih.gov/25766699/",
        ],
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        "head_elevation_nightly",
        "Head elevation nightly",
        "sleep_current",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=0,
        qol_annual=0.0001,
        has_direct_mortality_effect=False,
        sleep_component_relief={
            "breathing": 0.18,
            "continuity": 0.05,
        },
        airway_target_weights={
            "upper_airway": 1.0,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_continuity_support",
        ],
        access_profile=AccessProfile(
            tier="behavioral",
            coverage_outlook="na",
            friction="low",
            notes="Behavioral setup change. No prescription or purchase barrier if you already have the hardware.",
        ),
        notes=(
            "Behavioral airway aid. Most plausible in positional or upper-airway-predominant sleep-disordered breathing."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/39347559/",
        ],
        evidence_quality="moderate",
    )
)
_add(
    _catalog_entry(
        EIGHT_SLEEP_POD6_UPGRADE_ID,
        "Eight Sleep Pod 6 upgrade",
        "sleep_candidate",
        hr_observed=EIGHT_SLEEP_POD6_HR,
        log_sd=0.05,
        annual_cost=EIGHT_SLEEP_POD6_ANNUAL_COST,
        qol_annual=EIGHT_SLEEP_POD6_QOL_ANNUAL,
        qol_years=EIGHT_SLEEP_POD6_QOL_YEARS,
        has_direct_mortality_effect=False,
        sleep_component_relief=dict(EIGHT_SLEEP_POD6_SLEEP_COMPONENT_RELIEF),
        airway_target_weights=dict(EIGHT_SLEEP_POD6_AIRWAY_TARGET_WEIGHTS),
        benefit_tags=[
            SLEEP_COMPONENT_BENEFIT_TAGS[component]
            for component in EIGHT_SLEEP_POD6_SLEEP_COMPONENT_RELIEF
        ],
        access_profile=AccessProfile(
            tier="cash_pay",
            coverage_outlook="na",
            friction="low",
            notes=(
                "One-time hardware purchase (Pod 6 King cover + hub; the Pod 5 "
                "Base and the Autopilot plan carry over). 30-night trial."
            ),
        ),
        notes=(
            "Upgrade from a Pod 5 already in nightly use, modeled as the delta "
            "over it. PROVISIONAL: relief is the expected value of a sleep apnea "
            "mitigation feature that is filed but not cleared, plus a small "
            "thermal allowance; see optiqal/provisional_params.py. The one-time "
            "price is annualized over the device life so the engine's discounted "
            "cost equals it."
        ),
        sources=[
            "https://help.eightsleep.com/en_us/upgrading-to-pod-6-as-an-existing-member-SyypGUZWxl",
            "https://pubmed.ncbi.nlm.nih.gov/41133665/",
            "https://pubmed.ncbi.nlm.nih.gov/38671774/",
            "https://pubmed.ncbi.nlm.nih.gov/28647854/",
        ],
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "apap_nightly",
        "APAP nightly",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=400,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        exclusive_group="osa_primary_therapy",
        sleep_component_relief={
            "breathing": 0.65,
            "continuity": 0.25,
            "quality": 0.18,
            "daytime": 0.28,
        },
        airway_target_weights={
            "upper_airway": 0.6,
            "nasal_inflammation": 0.25,
            "mucus": 0.15,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="dme_rx",
            coverage_outlook="likely",
            friction="medium",
            notes="Usually requires a prescription plus a DME supplier, but often has better coverage than branded insomnia drugs.",
        ),
        notes=(
            "Modeled as the strongest pre-diagnosis airway intervention candidate. "
            "No direct mortality term; benefit comes through sleep-burden and sleep-mortality relief."
        ),
        sources=[
            "https://aasm.org/wp-content/uploads/2019/11/Treatment-OSA-with-PAP-Patient-Guide.pdf",
            "https://pubmed.ncbi.nlm.nih.gov/30736887/",
        ],
        evidence_quality="high",
    )
)
_add(
    _catalog_entry(
        "oral_appliance_custom",
        "Custom oral appliance",
        "sleep_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=500,
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        exclusive_group="osa_primary_therapy",
        sleep_component_relief={
            "breathing": 0.45,
            "continuity": 0.16,
            "quality": 0.12,
            "daytime": 0.18,
        },
        airway_target_weights={
            "upper_airway": 0.7,
            "nasal_inflammation": 0.2,
            "mucus": 0.1,
        },
        benefit_tags=[
            "sleep_breathing_support",
            "sleep_continuity_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        access_profile=AccessProfile(
            tier="specialist_device",
            coverage_outlook="mixed",
            friction="medium",
            notes="Usually needs a dentist or sleep specialist plus custom fabrication. Coverage is more variable than PAP.",
        ),
        notes=(
            "Custom mandibular advancement device, annualized over replacement and follow-up. "
            "Typically less effective than PAP but often easier to tolerate."
        ),
        sources=[
            "https://aasm.org/aasm-and-aadsm-issue-new-joint-clinical-practice-guideline-for-oral-appliance-therapy/",
            "https://pubmed.ncbi.nlm.nih.gov/26094920/",
        ],
        evidence_quality="high",
    )
)
# Exercise items. The generic entries describe someone who does not already
# do the item (the web API takes the person's current stack separately), so
# the interval items take their full Milanovic gain. Interval and tempo work carry a
# cardiorespiratory-fitness mortality leg and strength the resistance-training
# leg; zone 2 replaces easy work at the same volume and intensity, so the
# generic entry has none. The personalized protocol path re-derives every leg
# from the person's declared routine and workout log (optiqal/exercise.py).
# legacy_exercise_catalog_entries() returns the earlier QoL-only entries.


def _generic_cardio_gain(item_id: str) -> float:
    return _exercise.interval_item_vo2_gain(item_id, 0.0)


def _generic_cardio_hr(item_id: str) -> float:
    return _exercise.crf_observed_hr(_generic_cardio_gain(item_id))


def _generic_cardio_log_sd(item_id: str, authored_log_sd: float) -> float:
    """The authored log SD widened by the Milanovic gain uncertainty."""
    return _exercise.combine_log_sd(
        authored_log_sd, _exercise.crf_log_sd_extra(_generic_cardio_gain(item_id))
    )


# Shailendra 2022 Am J Prev Med (PMID 35599175): any resistance training vs
# none, all-cause mortality RR 0.85 (95% CI 0.77-0.93), 6 studies. Momma 2022
# (PMID 35228201) reports the same 0.85 for any muscle-strengthening activity.
GENERIC_STRENGTH_HR = 0.85


_add(
    _catalog_entry(
        "hiit_1x_week",
        "HIIT 1x/week",
        "supplement_candidate",
        hr_observed=_generic_cardio_hr("hiit_1x_week"),
        log_sd=_generic_cardio_log_sd("hiit_1x_week", 0.06),
        annual_cost=0,
        qol_annual=0.0014,
        qol_years=12,
        has_direct_mortality_effect=True,
        exclusive_group="cardio_mode",
        notes=(
            "Structured interval training once weekly, assumed to replace an easier cardio session rather than add volume. "
            "Modeled through modest CRF/VO2max utility plus a mortality leg: the expected VO2max gain over endurance work "
            "priced through the per-MET fitness-mortality association, then shrunk by the exercise confounding prior."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        ],
    )
)
_add(
    _catalog_entry(
        "hiit_2x_week",
        "HIIT 2x/week",
        "supplement_candidate",
        hr_observed=_generic_cardio_hr("hiit_2x_week"),
        log_sd=_generic_cardio_log_sd("hiit_2x_week", 0.07),
        annual_cost=0,
        qol_annual=0.0022,
        qol_years=12,
        has_direct_mortality_effect=True,
        exclusive_group="cardio_mode",
        notes=(
            "Structured interval training twice weekly, assumed to replace easier cardio. "
            "Modeled as a somewhat larger CRF stimulus with diminishing marginal return, with a "
            "CRF-mediated mortality leg shrunk by the exercise confounding prior."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
            "https://pubmed.ncbi.nlm.nih.gov/40976973/",
        ],
    )
)
_add(
    _catalog_entry(
        "hiit_3x_week",
        "HIIT 3x/week",
        "supplement_candidate",
        hr_observed=_generic_cardio_hr("hiit_3x_week"),
        log_sd=_generic_cardio_log_sd("hiit_3x_week", 0.08),
        annual_cost=0,
        qol_annual=0.0019,
        qol_years=12,
        has_direct_mortality_effect=True,
        exclusive_group="cardio_mode",
        notes=(
            "Three structured interval sessions weekly, assumed to replace easier cardio. "
            "Modeled with extra recovery uncertainty and a small recurring downside because current frequency evidence suggests no clear added benefit over 2x/week in recreational runners."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
            "https://pubmed.ncbi.nlm.nih.gov/40976973/",
        ],
    )
)
_add(
    _catalog_entry(
        "zone2_cardio_2x_week",
        "Zone 2 cardio 2x/week",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=0,
        qol_annual=0.0010,
        qol_years=12,
        has_direct_mortality_effect=False,
        exclusive_group="cardio_mode",
        notes=(
            "Two structured low-to-moderate intensity cardio sessions weekly, assumed to replace unstructured easier running. "
            "Modeled as a small CRF and recovery-positive intervention. It replaces easy work at the same volume and "
            "intensity, so the generic entry has no mortality leg; the personalized model adds a volume leg only for "
            "someone below the aerobic guideline."
        ),
        sources=[],
    )
)
_add(
    _catalog_entry(
        "tempo_run_1x_week",
        "Tempo run 1x/week",
        "supplement_candidate",
        hr_observed=_generic_cardio_hr("tempo_run_1x_week"),
        log_sd=_generic_cardio_log_sd("tempo_run_1x_week", 0.06),
        annual_cost=0,
        qol_annual=0.0016,
        qol_years=12,
        has_direct_mortality_effect=True,
        exclusive_group="cardio_mode",
        notes=(
            "One threshold/tempo-style run weekly, assumed to replace easier cardio. "
            "Modeled as intermediate between easy cardio and HIIT for CRF benefit, including the CRF-mediated mortality leg."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/26243014/",
            "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        ],
    )
)
_add(
    _catalog_entry(
        "strength_maintenance",
        "Strength maintenance",
        "supplement_candidate",
        hr_observed=GENERIC_STRENGTH_HR,
        log_sd=0.04,
        annual_cost=0,
        # The same full-headroom claim the protocol path scales by the
        # declared strength headroom (optiqal.exercise).
        qol_annual=_exercise.STRENGTH_QOL_FULL_HEADROOM,
        qol_years=12,
        has_direct_mortality_effect=True,
        exclusive_group="strength_mode",
        notes=(
            "Structured resistance training intended to preserve strength. The QoL claim is modeled conservatively because its "
            "marginal value depends heavily on the training already in your routine. The mortality leg is the cohort "
            "association of any resistance training vs none, shrunk by the exercise confounding prior."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/35599175/",
        ],
    )
)

# ---------------------------------------------------------------------------
# Prescriptions — candidates (off-label longevity)
# ---------------------------------------------------------------------------
_add(
    _catalog_entry(
        "rapamycin_5mg_wk",
        "Rapamycin 5mg/wk",
        "rx_candidate",
        hr_observed=0.85,
        log_sd=0.20,
        annual_cost=600,
        qol_annual=-0.003,
        notes="ITP mice: +26% median lifespan. Mannick 2014. Immunosuppression risk.",
    )
)
_add(
    _catalog_entry(
        "metformin_500mg",
        "Metformin 500mg",
        "rx_candidate",
        hr_observed=0.90,
        log_sd=0.12,
        annual_cost=48,
        qol_annual=0.000,
        benefit_tags=["cardiometabolic_support"],
        notes="Bannister 2014: diabetics on metformin outlived controls. TAME pending.",
    )
)
_add(
    _catalog_entry(
        "acarbose_50mg",
        "Acarbose 50mg",
        "rx_candidate",
        hr_observed=0.88,
        log_sd=0.18,
        annual_cost=120,
        qol_annual=-0.005,
        notes="ITP mice: +22% median lifespan (males). GI side effects.",
    )
)
_add(
    _catalog_entry(
        "aspirin_81mg",
        "Low-dose aspirin 81mg",
        "rx_candidate",
        hr_observed=0.94,
        log_sd=0.06,
        annual_cost=15,
        qol_annual=-0.001,
        harm_effects=[
            HarmEffect(
                id="bleeding",
                description="Clinically meaningful bleeding risk.",
                event_probability=Distribution(type="point", params={"value": 0.004}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.05}),
            ),
        ],
        interaction_tags=["bleeding_stack"],
        interaction_rules=[BLEEDING_STACK_RULE],
        benefit_tags=["cardiometabolic_support"],
        notes="ASPREE (>70yr): no benefit, more bleeding. USPSTF equivocal at 39.",
    )
)
_add(
    _catalog_entry(
        "semaglutide",
        "GLP-1 RA (semaglutide)",
        "rx_candidate",
        hr_observed=0.80,
        log_sd=0.12,
        annual_cost=6000,
        qol_annual=0.004,
        harm_effects=[
            HarmEffect(
                id="ongoing_gi_side_effects",
                description="Nausea, vomiting, or GI intolerance during treatment.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.004, "sd": 0.0015}
                ),
            ),
            HarmEffect(
                id="gallbladder_or_pancreatitis",
                description="Rare but meaningful biliary or pancreatic adverse event.",
                event_probability=Distribution(type="point", params={"value": 0.002}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.05}),
            ),
        ],
        profile_effect_rules=[
            ProfileEffectRule(
                multiplier=0.20,
                bmi_categories=("normal",),
            ),
            ProfileEffectRule(
                multiplier=0.75,
                has_diabetes=False,
                has_hypertension=False,
            ),
        ],
        benefit_tags=["cardiometabolic_support"],
        notes=(
            "SELECT trial: HR 0.80 MACE in overweight/obesity with established CVD. "
            "Strong transport shrinkage applied for lean, low-risk profiles plus GI/gallbladder harms."
        ),
    )
)
_add(
    _catalog_entry(
        "lithium_5mg",
        "Low-dose lithium 5mg",
        "rx_candidate",
        hr_observed=0.92,
        log_sd=0.18,
        annual_cost=60,
        qol_annual=0.001,
        notes="Ecological: municipal Li → lower suicide/dementia. No RCTs at low dose.",
    )
)
_add(
    _catalog_entry(
        "17a_estradiol",
        "17α-estradiol (topical)",
        "rx_candidate",
        hr_observed=0.88,
        log_sd=0.20,
        annual_cost=360,
        qol_annual=-0.002,
        notes="ITP mice: +19% median lifespan (males only). No human data.",
    )
)
_add(
    _catalog_entry(
        "empagliflozin",
        "SGLT2i (empagliflozin)",
        "rx_candidate",
        hr_observed=0.86,
        log_sd=0.10,
        annual_cost=3600,
        qol_annual=0.002,
        benefit_tags=["cardiometabolic_support"],
        notes="EMPA-REG: HR 0.68 CV death (diabetics). Off-label in healthy unclear.",
    )
)
_add(
    _catalog_entry(
        "statin_5mg",
        "Statin (rosuvastatin 5mg)",
        "rx_candidate",
        hr_observed=0.88,
        log_sd=0.08,
        annual_cost=120,
        qol_annual=-0.002,
        benefit_tags=["cardiometabolic_support"],
        notes="CTT meta: 21% CVD reduction per mmol/L LDL.",
    )
)

# ---------------------------------------------------------------------------
# Omega-3 and incident atrial fibrillation (a sourced harm)
# ---------------------------------------------------------------------------
# Relative risk: Gencer et al. 2021, Circulation 144:1981 (PMID 34612056),
# meta-analysis of 7 cardiovascular-outcome RCTs, 81,210 patients (mean age
# 65, 39% women, weighted follow-up 4.9 y). Omega-3 vs control raised incident
# AF: HR 1.25 (95% CI 1.07-1.46) overall; HR 1.12 (1.03-1.22) at <=1 g/d;
# HR 1.49 (1.04-2.15) at >1 g/d (meta-regression HR 1.11 per +1 g/d).
_Z_95 = 1.959963984540054


def _lognormal_ratio_from_ci(point: float, low: float, high: float) -> Distribution:
    """Lognormal with median ``point`` and the reported 95% CI on the log scale."""
    return Distribution(
        type="lognormal",
        params={
            "log_mean": float(np.log(point)),
            "log_sd": float((np.log(high) - np.log(low)) / (2 * _Z_95)),
        },
    )


OMEGA3_AF_RR_UP_TO_1G = _lognormal_ratio_from_ci(1.12, 1.03, 1.22)
OMEGA3_AF_RR_OVER_1G = _lognormal_ratio_from_ci(1.49, 1.04, 2.15)


# Each omega-3 item carries its own dose band's full relative risk against no
# omega-3: <=1 g/d for omega3_clo, >1 g/d for omega3_epa_2g. A stack holding
# both is in the >1 g/d band, so it is charged that band once, not the sum: the
# harms share ``dose_band_group``, and
# ``stack_interactions.dose_band_refund_qaly`` returns the rest. That holds in
# every state and year, including after one of the two stops.
OMEGA3_AF_DOSE_BAND_GROUP = "omega3_atrial_fibrillation"

# Baseline incidence: Kjerpeseth et al. 2021, Heart 107:201 (PMID 32820014),
# Table 1: age-standardised incidence of inpatient admission or death from AF
# per 100,000 person-years, whole Norwegian population, 2014. Men 18-44: 35;
# 45-64: 291; 65-84: 2125; >=85: 6195. Women 18-44: 9; 45-64: 105; 65-84:
# 1231; >=85: 4066. It counts hospital-diagnosed AF only, so it undercounts
# all incident AF. Judgment: the rate steps at each band edge, as tabulated.
AF_BASELINE_INCIDENCE_NORWAY_2014 = AgeBandedIncidence(
    male=((18, 35e-5), (45, 291e-5), (65, 2125e-5), (85, 6195e-5)),
    female=((18, 9e-5), (45, 105e-5), (65, 1231e-5), (85, 4066e-5)),
    source="https://pubmed.ncbi.nlm.nih.gov/32820014/",
)

# Utility loss with AF: Hvidberg & Hernandez Alava 2023, PharmacoEconomics
# 41:1287 (PMID 37330973), Table 6, US EQ-5D-3L value set, base ALDVMM
# (chronic conditions and age), "Atrial fibrillation and flutter" (ICD-10
# I48), marginal effect for a representative 50-year-old man -0.0159 (SE
# 0.0036); woman -0.0147 (SE 0.0035). Judgment: the harm's loss distribution
# is sex-agnostic and uses the male value; the female value lies within one
# SE of it. Registered as reference_case weight
# atrial_fibrillation_eq5d_us_base_hvidberg_2023.
AF_CHRONIC_ANNUAL_QALY_LOSS = Distribution(
    type="normal", params={"mean": 0.0159, "sd": 0.0036}
)
OMEGA3_AF_SOURCES = (
    "https://pubmed.ncbi.nlm.nih.gov/34612056/",
    "https://pubmed.ncbi.nlm.nih.gov/32820014/",
    "https://pubmed.ncbi.nlm.nih.gov/37330973/",
)


def omega3_atrial_fibrillation_harm(relative_risk: Distribution) -> HarmEffect:
    """Excess incident AF from omega-3 at the item's EPA+DHA dose band."""
    return HarmEffect(
        id="atrial_fibrillation",
        description=(
            "Excess incident atrial fibrillation while taking omega-3, then the "
            "EQ-5D utility loss of AF for life."
        ),
        source="https://pubmed.ncbi.nlm.nih.gov/34612056/",
        baseline_incidence=AF_BASELINE_INCIDENCE_NORWAY_2014,
        relative_risk=relative_risk,
        chronic_annual_qaly_loss=AF_CHRONIC_ANNUAL_QALY_LOSS,
        dose_band_group=OMEGA3_AF_DOSE_BAND_GROUP,
    )


# ---------------------------------------------------------------------------
# Supplements — current stack
# ---------------------------------------------------------------------------
_add(
    _catalog_entry(
        "omega3_clo",
        "Omega-3 CLO ~500mg",
        "supplement_current",
        hr_observed=0.92,
        log_sd=0.10,
        annual_cost=180,
        qol_annual=0.001,
        # ~500 mg/d EPA+DHA: Gencer 2021's <=1 g/d band.
        harm_effects=[omega3_atrial_fibrillation_harm(OMEGA3_AF_RR_UP_TO_1G)],
        interaction_tags=["bleeding_stack"],
        interaction_rules=[BLEEDING_STACK_RULE],
        benefit_tags=["cardiometabolic_support"],
        notes="Aung 2018 meta. VITAL.",
    )
)
_add(
    _catalog_entry(
        "vitamin_d_2000",
        "Vitamin D 2000 IU",
        "supplement_current",
        hr_observed=0.94,
        log_sd=0.08,
        # Supplied by Blueprint Essential Capsules (2000 IU/serving), not a
        # standalone bottle — see BUNDLE_ALLOCATIONS. A standalone annual_cost
        # here made dropping it look like it saved money, which it does not
        # while the bundle stays in the stack.
        annual_cost=0,
        qol_annual=0.000,
        interaction_tags=["vitamin_d"],
        interaction_rules=[DUPLICATE_VITAMIN_D_RULE],
        notes="VITAL NS. Bolland meta D3 HR 0.97.",
    )
)
_add(
    _catalog_entry(
        "magnesium_200",
        "Magnesium 400mg",
        "supplement_current",
        hr_observed=0.90,
        log_sd=0.12,
        annual_cost=146,
        qol_annual=0.0005,
        sleep_component_relief={
            "duration": 0.08,
            "quality": 0.20,
            "daytime": 0.15,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_quality_support",
            "sleep_daytime_support",
            "cardiometabolic_support",
        ],
        notes=(
            "Current dose is 400mg supplemental magnesium. Benefit is capped for diminishing returns; "
            "watch GI tolerance because the NIH supplemental UL is 350mg/day."
        ),
    )
)
_add(
    _catalog_entry(
        "garlic_1200",
        "Garlic 1200mg",
        "supplement_current",
        hr_observed=0.88,
        log_sd=0.12,
        annual_cost=300,
        qol_annual=0.000,
        interaction_tags=["bleeding_stack"],
        interaction_rules=[BLEEDING_STACK_RULE],
        benefit_tags=["cardiometabolic_support"],
        notes="Obs HR 0.88. BP + calcification RCTs.",
    )
)
_add(
    _catalog_entry(
        "creatine_5g",
        "Creatine 5g",
        "supplement_current",
        hr_observed=0.98,
        log_sd=0.08,
        annual_cost=120,
        qol_effects=[
            QolEffect(
                id="strength_power_lean_mass",
                label="Strength / power / lean mass",
                annual_qaly=Distribution(
                    type="normal", params={"mean": 0.0030, "sd": 0.0011}
                ),
                description=(
                    "Resistance-training performance and lean-mass support; more valuable with "
                    "aging reserve value and low dietary creatine."
                ),
                source="https://jissn.biomedcentral.com/articles/10.1186/s12970-017-0173-z",
            ),
            QolEffect(
                id="cognitive_resilience",
                label="Cognitive resilience",
                annual_qaly=Distribution(
                    type="normal", params={"mean": 0.0015, "sd": 0.0010}
                ),
                description=(
                    "Small average cognitive benefit, likely concentrated in memory/attention "
                    "and under higher brain-energy stress."
                ),
                source="https://www.frontiersin.org/journals/nutrition/articles/10.3389/fnut.2024.1424972/full",
            ),
            QolEffect(
                id="functional_reserve",
                label="Functional reserve",
                annual_qaly=Distribution(
                    type="normal", params={"mean": 0.0008, "sd": 0.0006}
                ),
                description="Small long-run reserve value from maintaining training capacity and muscle function.",
            ),
        ],
        harm_effects=[
            HarmEffect(
                id="gi_water_weight_lab_noise",
                description="GI nuisance, water-weight friction, and serum-creatinine/eGFR interpretability cost.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.0003, "sd": 0.0002}
                ),
                source="https://bmcnephrol.biomedcentral.com/articles/10.1186/s12882-025-04558-6",
            ),
        ],
        benefit_tags=["performance_recovery"],
        notes=(
            "No mortality RCTs. QoL decomposed into strength/lean-mass, cognitive-resilience, "
            "and functional-reserve components; nuisance harm captures GI/water-weight and creatinine lab noise."
        ),
        sources=[
            "https://jissn.biomedcentral.com/articles/10.1186/s12970-017-0173-z",
            "https://www.frontiersin.org/journals/nutrition/articles/10.3389/fnut.2024.1424972/full",
            "https://bmcnephrol.biomedcentral.com/articles/10.1186/s12882-025-04558-6",
        ],
    )
)
_add(
    _catalog_entry(
        "nac_1200",
        "NAC 1200mg",
        "supplement_current",
        hr_observed=0.93,
        log_sd=0.15,
        # Supplied by Blueprint NAC+Ginger+Curcumin, not a standalone bottle —
        # see BUNDLE_ALLOCATIONS.
        annual_cost=0,
        qol_annual=0.001,
        sleep_component_relief={
            "breathing": 0.08,
            "quality": 0.02,
        },
        airway_target_weights={
            "mucus": 0.75,
            "upper_airway": 0.25,
        },
        benefit_tags=["sleep_breathing_support", "sleep_quality_support"],
        notes=(
            "Best-supported as a mucolytic in chronic bronchitis/COPD. Much weaker for "
            "upper-airway sleep problems, so any sleep benefit is scaled to mucus-heavy phenotypes."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/38555190/",
            "https://pubmed.ncbi.nlm.nih.gov/28122105/",
        ],
    )
)
_add(
    _catalog_entry(
        "curcumin_250",
        "Curcumin 250mg",
        "supplement_current",
        hr_observed=0.90,
        log_sd=0.18,
        # Supplied by Blueprint NAC+Ginger+Curcumin, not a standalone bottle —
        # see BUNDLE_ALLOCATIONS.
        annual_cost=0,
        qol_annual=0.000,
        harm_effects=[
            HarmEffect(
                id="rare_liver_injury",
                description="Rare idiosyncratic liver injury concern.",
                event_probability=Distribution(type="point", params={"value": 0.0005}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.08}),
            ),
        ],
        interaction_tags=["bleeding_stack"],
        interaction_rules=[BLEEDING_STACK_RULE],
        notes="Anti-inflam. Bioavailability issues.",
    )
)
_add(
    _catalog_entry(
        "ginger_400",
        "Ginger 400mg",
        "supplement_current",
        hr_observed=0.96,
        log_sd=0.15,
        annual_cost=0,
        qol_annual=0.000,
        interaction_tags=["bleeding_stack"],
        interaction_rules=[BLEEDING_STACK_RULE],
        notes="Bundled. Anti-nausea.",
    )
)
_add(
    _catalog_entry(
        "vitamin_k2",
        "Vitamin K2 MK-7+MK-4",
        "supplement_current",
        hr_observed=0.92,
        log_sd=0.15,
        # Supplied by Blueprint Advanced Antioxidants (MK-4 5mg + MK-7 0.6mg
        # per serving), not a standalone bottle — see BUNDLE_ALLOCATIONS.
        annual_cost=0,
        qol_annual=0.000,
        notes="Rotterdam obs. Calcification RCTs.",
    )
)
_add(
    _catalog_entry(
        "melatonin_300mcg",
        "Melatonin 300mcg",
        "supplement_current",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=30,
        qol_annual=0.0003,
        harm_effects=[
            HarmEffect(
                id="residual_sedation",
                description="Morning grogginess or vivid-dream disutility.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00012, "sd": 0.00008}
                ),
            ),
        ],
        sleep_component_relief={
            "duration": 0.08,
            "continuity": 0.12,
            "regularity": 0.10,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_continuity_support",
            "sleep_regularity_support",
        ],
        access_profile=AccessProfile(
            tier="otc",
            coverage_outlook="na",
            friction="low",
            notes="Over-the-counter and low-friction. Good first stop before branded prescription sleep agents.",
        ),
        notes="Sleep onset RCTs.",
    )
)
_add(
    _catalog_entry(
        "collagen_22g",
        "Collagen 22g",
        "supplement_current",
        hr_observed=0.99,
        log_sd=0.05,
        annual_cost=360,
        qol_annual=0.003,
        notes="No mortality data. Joint/skin RCTs.",
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        "prebiotics",
        "Prebiotics combo",
        "supplement_current",
        hr_observed=0.96,
        log_sd=0.10,
        annual_cost=180,
        qol_annual=0.003,
        benefit_tags=["gut_support"],
        notes="Gut health markers.",
    )
)
_add(
    _catalog_entry(
        "probiotic_daily",
        "Daily probiotics",
        "supplement_bought",
        hr_observed=1.0,
        log_sd=0.08,
        annual_cost=273,
        qol_annual=0.001,
        has_direct_mortality_effect=False,
        evidence_quality="low",
        benefit_tags=["gut_support"],
        notes=(
            "Modeled as a low-evidence GI-support intervention, not a hard-endpoint longevity lever. "
            "Annual cost uses Sports Research Probiotic 60 Billion at the current official subscribe-and-save price; "
            "the currently owned expiring bottle has near-zero marginal cost."
        ),
        sources=[
            "https://www.sportsresearch.store/products/probiotic-60-billion",
            "https://pubmed.ncbi.nlm.nih.gov/24230488/",
            "https://pubmed.ncbi.nlm.nih.gov/41233756/",
        ],
    )
)
_add(
    _catalog_entry(
        "lutein_zeaxanthin",
        "Lutein+Zeaxanthin",
        "supplement_current",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=0,
        qol_annual=0.002,
        benefit_tags=["antioxidant_support"],
        notes="AREDS2. Eye health. Bundled.",
    )
)
_add(
    _catalog_entry(
        "astaxanthin_12",
        "Astaxanthin 12mg",
        "supplement_current",
        hr_observed=0.95,
        log_sd=0.12,
        annual_cost=0,
        qol_annual=0.002,
        benefit_tags=["antioxidant_support"],
        notes="CRP/HDL RCTs. Bundled.",
    )
)
_add(
    _catalog_entry(
        "lycopene_15",
        "Lycopene 15mg",
        "supplement_current",
        hr_observed=0.95,
        log_sd=0.15,
        annual_cost=0,
        qol_annual=0.000,
        benefit_tags=["antioxidant_support"],
        notes="Song meta obs. Bundled.",
    )
)
_add(
    _catalog_entry(
        "nr_300",
        "NR 300mg",
        "supplement_current",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=0,
        qol_annual=0.001,
        benefit_tags=["mitochondrial_support"],
        notes="NAD+ precursor. Bundled.",
    )
)
_add(
    _catalog_entry(
        "nr_300_unbundled",
        "NR 300mg (unbundled)",
        "supplement_candidate",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=396,
        qol_annual=0.001,
        benefit_tags=["mitochondrial_support"],
        notes=(
            "Standalone NR option using current official Tru Niagen 300mg "
            "180-count subscription pricing."
        ),
        sources=["https://www.truniagen.com/products/tru-niagen-300mg"],
    )
)
_add(
    _catalog_entry(
        "fisetin_100",
        "Fisetin 100mg",
        "supplement_current",
        hr_observed=0.97,
        log_sd=0.12,
        annual_cost=0,
        qol_annual=0.000,
        notes="Senolytic. Animal. Bundled.",
    )
)
_add(
    _catalog_entry(
        "fisetin_100_unbundled",
        "Fisetin 100mg (unbundled)",
        "supplement_candidate",
        hr_observed=0.97,
        log_sd=0.12,
        annual_cost=133,
        qol_annual=0.000,
        notes=(
            "Standalone fisetin using current Double Wood pricing, modeled at an "
            "Amazon-favored effective cost after 5% Prime cash back."
        ),
        sources=["https://doublewoodsupplements.com/products/fisetin"],
    )
)
_add(
    _catalog_entry(
        "spermidine_10",
        "Spermidine 10mg",
        "supplement_current",
        hr_observed=0.95,
        log_sd=0.15,
        annual_cost=0,
        qol_annual=0.000,
        notes="Madeo obs HR 0.70. Animal.",
    )
)
_add(
    _catalog_entry(
        "luteolin_100",
        "Luteolin 100mg",
        "supplement_current",
        hr_observed=0.97,
        log_sd=0.12,
        annual_cost=0,
        qol_annual=0.001,
        benefit_tags=["antioxidant_support"],
        notes="Anti-inflammatory. Neuroprotective. Bundled.",
    )
)
_add(
    _catalog_entry(
        "luteolin_100_unbundled",
        "Luteolin 100mg (unbundled)",
        "supplement_candidate",
        hr_observed=0.97,
        log_sd=0.12,
        annual_cost=115,
        qol_annual=0.001,
        benefit_tags=["antioxidant_support"],
        notes=(
            "Standalone luteolin using current Double Wood pricing, modeled at an "
            "Amazon-favored effective cost after 5% Prime cash back."
        ),
        sources=["https://doublewoodsupplements.com/products/luteolin"],
    )
)
_add(
    _catalog_entry(
        "ubiquinol_50",
        "Ubiquinol 50mg",
        "supplement_current",
        hr_observed=0.96,
        log_sd=0.12,
        annual_cost=0,
        qol_annual=0.001,
        benefit_tags=["mitochondrial_support"],
        notes="Q-SYMBIO RCT in HF. Healthy-pop extrapolation.",
    )
)
_add(
    _catalog_entry(
        "ubiquinol_50_unbundled",
        "Ubiquinol 50mg (unbundled)",
        "supplement_candidate",
        hr_observed=0.96,
        log_sd=0.12,
        annual_cost=120,
        qol_annual=0.001,
        benefit_tags=["mitochondrial_support"],
        notes=(
            "Standalone ubiquinol using current Life Extension pricing, modeled at "
            "an Amazon-favored effective cost after 5% Prime cash back."
        ),
        sources=[
            "https://www.lifeextension.com/vitamins-supplements/item01425/super-ubiquinol-coq10-with-ppm-pyrroloquinoline-quinone"
        ],
    )
)
_add(
    _catalog_entry(
        "boron_3",
        "Boron 3mg",
        "supplement_current",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=0,
        qol_annual=0.000,
        notes="Prostate/bone obs. Bundled.",
    )
)
_add(
    _catalog_entry(
        "lithium_1mg_orotate",
        "Lithium 1mg orotate",
        "supplement_current",
        hr_observed=0.98,
        log_sd=0.10,
        annual_cost=0,
        qol_annual=0.001,
        notes="Ecological Li data. Neuroprotective. Bundled.",
    )
)
_add(
    _catalog_entry(
        "broccoli_seed_200",
        "Broccoli Seed Ext 200mg",
        "supplement_current",
        hr_observed=0.95,
        log_sd=0.15,
        annual_cost=0,
        qol_annual=0.000,
        notes="Sulforaphane. Phase 2 enzyme induction. Bundled.",
    )
)
_add(
    _catalog_entry(
        "cocoa_flavanols_500",
        "Cocoa flavanols ~500mg",
        "supplement_current",
        hr_observed=0.90,
        log_sd=0.12,
        annual_cost=260,
        qol_annual=0.001,
        benefit_tags=["cardiometabolic_support"],
        notes=(
            "COSMOS RCT HR 0.73 CVD. "
            "Blueprint Cocoa priced at $41/container with 60 scoops x 5.76g; "
            "at ~6g/day this is ~58 days/container, or ~$260/yr."
        ),
    )
)
_add(
    _catalog_entry(
        "hyaluronic_acid_120",
        "Hyaluronic acid (oral)",
        "supplement_current",
        hr_observed=0.99,
        log_sd=0.08,
        annual_cost=0,
        qol_annual=0.001,
        notes="Joint/skin support. No mortality effect.",
        evidence_quality="low",
    )
)

# ---------------------------------------------------------------------------
# Supplements — already purchased (new additions)
# ---------------------------------------------------------------------------
_add(
    _catalog_entry(
        "glycine_2g",
        "Glycine 2g bedtime",
        "supplement_bought",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=28,  # $17.40 / 227 doses (1lb/151×3g servings, 2g dose) * 365
        qol_annual=0.0002,
        has_direct_mortality_effect=False,
        sleep_component_relief={
            "duration": 0.06,
            "quality": 0.14,
            "daytime": 0.10,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        notes=(
            "Sleep/QOL helper only. Human evidence supports modest next-day fatigue "
            "and sleep-quality improvement, not a mortality claim."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/22529837/",
            "https://www.amazon.com/dp/B0013OVZJW",
        ],
    )
)
_add(
    _catalog_entry(
        "apigenin_50",
        "Apigenin 50mg",
        "supplement_bought",
        hr_observed=0.96,
        log_sd=0.12,
        annual_cost=76,  # $24.95 / 120 caps * 365
        qol_annual=0.0003,
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "quality": 0.12,
            "daytime": 0.08,
        },
        benefit_tags=[
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        notes="CD38 inhibitor. Anxiolytic.",
        sources=["https://www.amazon.com/dp/B09DGTBBSF"],
    )
)
_add(
    _catalog_entry(
        "omega3_epa_2g",
        "High-EPA Omega-3 +2g",
        "supplement_bought",
        hr_observed=0.955,
        log_sd=0.10,
        annual_cost=227,  # $27.95 / 90 softgels * 2/day = 45 days, * 365/45
        qol_annual=0.002,
        # 2 g/d (product label, not verified here): Gencer 2021's >1 g/d band.
        harm_effects=[omega3_atrial_fibrillation_harm(OMEGA3_AF_RR_OVER_1G)],
        interaction_tags=["bleeding_stack"],
        interaction_rules=[BLEEDING_STACK_RULE],
        benefit_tags=["cardiometabolic_support"],
        notes="Incremental over CLO. VITAL/REDUCE-IT.",
        # Trial evidence. REDUCE-IT, VITAL and Cochrane are cited through
        # verified study rows (STUDY_IDS_BY_ID); STRENGTH and Gencer have no
        # verified row yet, so the ground-up spec cites them instead.
        # - REDUCE-IT, Bhatt 2019 (PMID 30415628): 4 g/d icosapent ethyl (pure
        #   EPA) vs mineral-oil placebo, 8,179 statin-treated high-risk adults
        #   with raised triglycerides; CV composite HR 0.75 (0.68-0.83).
        # - STRENGTH, Nicholls 2020 (PMID 33190147): 4 g/d EPA+DHA carboxylic
        #   acid vs corn oil, 13,078 similar patients; MACE HR 0.99 (0.90-1.09).
        # - VITAL, Manson 2019 (PMID 30415637): 1 g/d omega-3 vs placebo,
        #   25,871 primary-prevention adults; major CV events HR 0.92
        #   (0.80-1.06).
        # - Cochrane, Abdelhamid 2020 (PMID 32114706): all-cause mortality RR
        #   0.97 (0.93-1.01), 45 RCTs, high-certainty evidence of little or
        #   no effect.
        # - Gencer 2021 (PMID 34612056): atrial fibrillation HR 1.49
        #   (1.04-2.15) at >1 g/d and 1.12 (1.03-1.22) at <=1 g/d (the harm
        #   above is the step between the two bands).
        # The benefit HR (0.955) is left as authored: only REDUCE-IT (4 g/d
        # pure EPA against a mineral-oil comparator) shows a large effect;
        # STRENGTH and VITAL are null and the Cochrane mortality estimate is
        # 0.97.
        sources=[
            "https://www.amazon.com/dp/B07DX89ZHN",
            "https://pubmed.ncbi.nlm.nih.gov/30415628/",
            "https://pubmed.ncbi.nlm.nih.gov/30415637/",
            "https://pubmed.ncbi.nlm.nih.gov/32114706/",
        ],
    )
)
_add(
    _catalog_entry(
        "taurine_500_topup",
        "Taurine 500mg top-up",
        "supplement_bought",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=4.4,  # $23.97 / 2000 doses (1kg powder, 500mg top-up) * 365
        qol_annual=0.0001,
        has_direct_mortality_effect=False,
        benefit_tags=["performance_recovery"],
        notes=(
            "Tiny marginal top-up over 1500mg already in Longevity Mix. Most human "
            "signals are at 1-3g+ or in non-lean phenotypes."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/34039357/",
            "https://pubmed.ncbi.nlm.nih.gov/39796489/",
            "https://www.amazon.com/dp/B00ENSLW7A",
        ],
    )
)

# ---------------------------------------------------------------------------
# Supplements — candidates
# ---------------------------------------------------------------------------
_add(
    _catalog_entry(
        "urolithin_a_500",
        "Urolithin A 500mg",
        "supplement_candidate",
        hr_observed=0.94,
        log_sd=0.15,
        annual_cost=780,
        qol_annual=0.003,
        notes="Mitopure. RCTs: improved mitochondrial function. Expensive.",
    )
)
_add(
    _catalog_entry(
        "ergothioneine_5",
        "Ergothioneine 5mg",
        "supplement_candidate",
        hr_observed=0.94,
        log_sd=0.15,
        annual_cost=240,
        qol_annual=0.001,
        notes="Longevity vitamin hypothesis. Obs: low ergo → higher mortality.",
    )
)
_add(
    _catalog_entry(
        "quercetin_500",
        "Quercetin 500mg",
        "supplement_candidate",
        hr_observed=0.93,
        log_sd=0.15,
        annual_cost=60,
        qol_annual=0.000,
        benefit_tags=["antioxidant_support"],
        notes="Senolytic. Anti-inflammatory. Animal lifespan.",
    )
)
_add(
    _catalog_entry(
        "sulforaphane_20_extra",
        "Sulforaphane 20mg (extra)",
        "supplement_candidate",
        hr_observed=0.94,
        log_sd=0.15,
        annual_cost=180,
        qol_annual=0.000,
        notes="NRF2 activator. Incremental over Broccoli Seed Ext.",
    )
)
_add(
    _catalog_entry(
        "pterostilbene_50",
        "Pterostilbene 50mg",
        "supplement_candidate",
        hr_observed=0.96,
        log_sd=0.15,
        annual_cost=120,
        qol_annual=0.000,
        notes="Resveratrol analog. AMPK/SIRT1. Animal only.",
    )
)
_add(
    _catalog_entry(
        "egcg_400",
        "EGCG 400mg (green tea)",
        "supplement_candidate",
        hr_observed=0.92,
        log_sd=0.15,
        annual_cost=60,
        qol_annual=0.000,
        harm_effects=[
            HarmEffect(
                id="liver_injury",
                description="High-dose extract-associated liver injury concern.",
                event_probability=Distribution(type="point", params={"value": 0.001}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.08}),
            ),
        ],
        benefit_tags=["antioxidant_support", "cardiometabolic_support"],
        notes="Obs meta HR 0.74-0.85. Heavily confounded. Liver risk at high dose.",
    )
)
_add(
    _catalog_entry(
        "berberine_500",
        "Berberine 500mg",
        "supplement_candidate",
        hr_observed=0.88,
        log_sd=0.18,
        annual_cost=180,
        qol_annual=-0.004,
        notes="Metformin-like. RCTs in diabetes. GI side effects.",
    )
)
_add(
    _catalog_entry(
        "alpha_lipoic_acid_300",
        "Alpha-lipoic acid 300mg",
        "supplement_candidate",
        hr_observed=0.96,
        log_sd=0.12,
        annual_cost=60,
        qol_annual=0.000,
        notes="Antioxidant. RCTs for diabetic neuropathy.",
    )
)
_add(
    _catalog_entry(
        "pqq_20",
        "PQQ 20mg",
        "supplement_candidate",
        hr_observed=0.97,
        log_sd=0.12,
        annual_cost=180,
        qol_annual=0.001,
        benefit_tags=["mitochondrial_support", "antioxidant_support"],
        notes="Mitochondrial biogenesis. Small RCTs. Expensive.",
    )
)
_add(
    _catalog_entry(
        "tmg_1g",
        "TMG/Betaine 1g",
        "supplement_candidate",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=30,
        qol_annual=0.000,
        notes="Methyl donor. Homocysteine reduction. Often paired with NR/NMN.",
    )
)
_add(
    _catalog_entry(
        "ashwagandha_600",
        "Ashwagandha 600mg",
        "supplement_bought",
        hr_observed=0.96,
        log_sd=0.15,
        annual_cost=60,
        qol_annual=0.0010,
        harm_effects=[
            HarmEffect(
                id="sedation_or_emotional_blunting",
                description="Next-day dulling, sedation, or emotional blunting during use.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00015, "sd": 0.00015}
                ),
                source="https://www.nccih.nih.gov/health/ashwagandha",
            ),
            HarmEffect(
                id="gi_intolerance",
                description="GI upset, nausea, diarrhea, or vomiting.",
                event_probability=Distribution(type="point", params={"value": 0.015}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.003}),
                source="https://www.ncbi.nlm.nih.gov/books/NBK548536/",
            ),
            HarmEffect(
                id="thyroid_overactivation",
                description="Thyroid overactivation, thyroiditis, palpitations, or anxiety.",
                event_probability=Distribution(type="point", params={"value": 0.0015}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.035}),
                source="https://pubmed.ncbi.nlm.nih.gov/28829155/",
            ),
            HarmEffect(
                id="rare_liver_injury",
                description="Rare clinically apparent liver injury.",
                event_probability=Distribution(type="point", params={"value": 0.001}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.08}),
                source="https://www.ncbi.nlm.nih.gov/books/NBK548536/",
            ),
        ],
        interaction_tags=["thyroid_active"],
        interaction_rules=[SEDATION_STACK_RULE],
        sleep_component_relief={
            "duration": 0.05,
            "quality": 0.12,
            "daytime": 0.12,
        },
        benefit_tags=[
            "sleep_duration_support",
            "sleep_quality_support",
            "sleep_daytime_support",
        ],
        notes="RCTs: cortisol, anxiety, sleep, testosterone. Rare liver concern.",
    )
)
_add(
    _catalog_entry(
        "lions_mane_1g",
        "Lions Mane 1g",
        "supplement_bought",
        hr_observed=0.98,
        log_sd=0.12,
        annual_cost=287,  # $47.21 / 120 caps, 2/day = 60 days, * 365/60
        qol_annual=0.003,
        notes="NGF stimulation. Small RCTs: cognitive improvement.",
        sources=["https://www.amazon.com/dp/B00OVF9DVM"],
    )
)
_add(
    _catalog_entry(
        "black_seed_oil_1g",
        "Black seed oil 1g",
        "supplement_candidate",
        hr_observed=0.91,
        log_sd=0.18,
        annual_cost=60,
        qol_annual=0.000,
        notes="Thymoquinone. Anti-inflammatory. No mortality RCTs.",
    )
)
_add(
    _catalog_entry(
        "cistanche_200",
        "Cistanche 200mg",
        "supplement_bought",
        hr_observed=0.95,
        log_sd=0.18,
        annual_cost=231,  # $37.99 / 60 tabs, 1/day = 60 days, * 365/60
        qol_annual=0.002,
        benefit_tags=["performance_recovery"],
        notes="Testosterone, anti-aging TCM. Very limited human data.",
        sources=["https://www.amazon.com/dp/B08VTFXWQF"],
    )
)
_add(
    _catalog_entry(
        "nmn_500",
        "NMN 500mg",
        "supplement_candidate",
        hr_observed=0.96,
        log_sd=0.12,
        annual_cost=360,
        qol_annual=0.001,
        benefit_tags=["mitochondrial_support"],
        notes="NAD+ precursor (alt to NR). Already getting NR 300mg. Expensive.",
    )
)
_add(
    _catalog_entry(
        "ghk_cu",
        "GHK-Cu peptide (topical)",
        "supplement_candidate",
        hr_observed=0.99,
        log_sd=0.10,
        annual_cost=300,
        qol_annual=0.002,
        notes="Wound healing, collagen. Skin only.",
    )
)
_add(
    _catalog_entry(
        "vitamin_c_500_extra",
        "Vitamin C 500mg (extra)",
        "supplement_candidate",
        hr_observed=0.97,
        log_sd=0.08,
        annual_cost=15,
        qol_annual=0.000,
        notes="Already getting 250mg from Longevity Mix. Obs meta: modest CVD.",
    )
)
# -------------------------------------------------------------------------
# Blueprint Longevity Mix actives (1 scoop = 14.8 g, ~$537/yr, 30 servings).
# Added so the Mix can be modeled as a bundle AND ingredient-by-ingredient.
# Every prior traces to a cited source (see notes/sources). Where the
# longevity/mortality evidence is animal-only or biomarker-only, hr_observed is
# held at the 1.0 null rather than inventing a benefit. study_quality uses the
# tiers actually defined in confounding.STUDY_QUALITY_SHRINKAGE.
# -------------------------------------------------------------------------
_add(
    _catalog_entry(
        "caakg_2000",
        "Calcium AKG 2000mg",
        "supplement_current",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=0,
        qol_annual=0.0,
        has_direct_mortality_effect=False,
        benefit_tags=["mitochondrial_support"],
        notes=(
            "Calcium alpha-ketoglutarate, the largest active in the Blueprint "
            "Longevity Mix (2000 mg). Lifespan/healthspan evidence is animal-only: "
            "in C57BL/6 mice, CaAKG begun at 18 months extended median lifespan "
            "~12-16% and compressed morbidity/frailty (Asadi Shahmirzadi et al., "
            "Cell Metabolism 2020, PMID 32877690), an effect that was sexually "
            "dimorphic (stronger in females). The only human data is an open-label, "
            "uncontrolled biological-age (DNA-methylation) study of Rejuvant "
            "(Demidenko et al., Aging 2021) - not a mortality endpoint and heavily "
            "confounded. With no human all-cause mortality RCT or cohort, "
            "hr_observed is held at the 1.0 null (animal_or_mechanistic tier, "
            "speculative) rather than extrapolating the mouse effect to humans."
        ),
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/32877690/",
            "https://www.aging-us.com/article/203736/text",
        ),
        study_quality="animal_or_mechanistic",
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "glucosamine_sulfate_750",
        "Glucosamine sulfate 750mg",
        "supplement_current",
        hr_observed=1.0,
        log_sd=0.10,
        annual_cost=0,
        qol_annual=0.0,
        has_direct_mortality_effect=False,
        benefit_tags=["anti_inflammatory"],
        notes=(
            "Glucosamine sulfate 750 mg (Blueprint Longevity Mix). Held at the "
            "1.0 null as of 2026-08-03, revised down from an earlier 0.92. "
            "The headline association is UK Biobank (n=495,077, median 8.9 y, "
            "19,882 deaths): regular glucosamine use, all-cause mortality HR "
            "0.85 (95% CI 0.82-0.89) (Li et al., Ann Rheum Dis 2020;79:829-836, "
            "PMID 32253185). Four things argue that number should not carry "
            "benefit here. (1) Exposure is a single yes/no touchscreen "
            "checkbox; the paper states UK Biobank 'did not gather detailed "
            "information on the dosage, forms or duration of glucosamine use', "
            "so there is no dose-response anywhere in this literature and no "
            "basis to attribute the effect to 750 mg specifically. (2) Suissa "
            "et al. (Pharmacoepidemiol Drug Saf 2022) show all 11 "
            "glucosamine-mortality studies are prevalent-user cohorts subject "
            "to collider/selection bias, concluding they cannot support "
            "glucosamine as a preventive measure for mortality. (3) Mendelian "
            "randomization - the design that strips healthy-user confounding - "
            "does not replicate it: Hayward et al. (2025) found a strongly "
            "favourable observational association for albuminuria (OR 0.81) "
            "that vanished in the MR arm of the same paper. (4) A cohort of "
            "685,778 newly-diagnosed osteoarthritis patients found the "
            "opposite direction entirely (CVD HR 1.68, with a dose-response "
            "gradient), which the authors attribute to population differences "
            "from UK Biobank's healthy-volunteer base. No RCT has ever tested "
            "glucosamine for mortality at any dose. Separately, the OA-pain "
            "RCTs that did work used Rotta crystalline glucosamine sulfate "
            "stabilized with sodium chloride; generic sulfate and the "
            "hydrochloride salt (GAIT) failed to replicate, and this product "
            "is potassium-chloride stabilized - so the Mix does not even carry "
            "the formulation with trial support. Treated the same way CaAKG "
            "and lysine already are: no human evidence that survives "
            "confounding correction means no modelled benefit, rather than a "
            "shrunken one."
        ),
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/32253185/",
            "https://onlinelibrary.wiley.com/doi/abs/10.1002/pds.5535",
            "https://pubmed.ncbi.nlm.nih.gov/30566740/",
        ),
        study_quality="observational_speculative",
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "l_lysine_1000",
        "L-Lysine 1000mg",
        "supplement_current",
        hr_observed=1.0,
        log_sd=0.04,
        annual_cost=0,
        qol_annual=0.0,
        has_direct_mortality_effect=False,
        notes=(
            "L-Lysine 1000 mg (Blueprint Longevity Mix). Lysine is an essential "
            "amino acid generally replete in an adequate-protein diet, so "
            "incremental supplementation has limited expected effect. No all-cause "
            "mortality, longevity, or healthspan RCT/cohort exists for lysine. The "
            "human RCT evidence is for unrelated outcomes: recurrent herpes "
            "labialis prophylaxis at >=1 g/day (Griffith et al. 1987, PMID "
            "3115841; mixed across trials, Cochrane found no clear benefit), and "
            "reduced anxiety/cortisol only when COMBINED with L-arginine 2.64 g "
            "each (Smriga et al., Biomed Res 2007, PMID 17510493) - not lysine "
            "alone. With no mortality signal, hr_observed is held at the 1.0 null."
        ),
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/3115841/",
            "https://pubmed.ncbi.nlm.nih.gov/17510493/",
        ),
        study_quality="animal_or_mechanistic",
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "glutathione_250",
        "Reduced glutathione 250mg (oral)",
        "supplement_current",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=0,
        qol_annual=0.0,
        has_direct_mortality_effect=False,
        benefit_tags=["antioxidant_support"],
        notes=(
            "Oral reduced glutathione 250 mg (Blueprint Longevity Mix). A 6-month "
            "randomized, double-blind, placebo-controlled trial (n=54) of oral GSH "
            "at exactly 250 and 1000 mg/day raised body glutathione stores in "
            "blood, erythrocytes, lymphocytes and buccal cells and increased NK "
            "cytotoxicity (Richie et al., Eur J Nutr 2015;54:251-263, PMID "
            "24791752). Those are biomarker/surrogate endpoints only - no clinical "
            "or mortality outcome was measured, and oral GSH bioavailability is "
            "inherently limited by gut degradation. With no hard-endpoint or "
            "mortality evidence, hr_observed is held at the 1.0 null. Tiered as a "
            "supplement-industry surrogate-endpoint RCT (0.50 shrinkage)."
        ),
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/24791752/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC3162377/",
        ),
        study_quality="supplement_industry_rct",
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "l_theanine_200",
        "L-Theanine 200mg",
        "supplement_current",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=0,
        qol_annual=0.0004,
        qol_years=10,
        has_direct_mortality_effect=False,
        benefit_tags=["neurotrophic_support"],
        notes=(
            "L-Theanine 200 mg (Blueprint Longevity Mix). No mortality, longevity, "
            "or healthspan evidence exists. Randomized placebo-controlled trials at "
            "this 200 mg/day dose show modest benefits for stress, sleep quality, "
            "and cognition in healthy adults (Hidese et al., Nutrients 2019, PMID "
            "31623400; meta-analytic support for acute stress/anxiety at 200-400 "
            "mg). The mortality HR is held at the 1.0 null; a very small recurring "
            "quality-of-life term (~0.0004 QALY/yr) captures the stress/sleep "
            "benefit without implying any lifespan effect."
        ),
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/31623400/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6836118/",
        ),
        study_quality="rct_standard",
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        L_THEANINE_BEDTIME_ID,
        "L-Theanine 200mg bedtime",
        "supplement_current",
        hr_observed=L_THEANINE_BEDTIME_HR,
        log_sd=0.05,
        annual_cost=60.0,
        qol_annual=L_THEANINE_BEDTIME_QOL_ANNUAL,
        qol_years=L_THEANINE_BEDTIME_QOL_YEARS,
        has_direct_mortality_effect=False,
        interaction_tags=list(L_THEANINE_BEDTIME_INTERACTION_TAGS),
        sleep_component_relief=dict(L_THEANINE_BEDTIME_SLEEP_COMPONENT_RELIEF),
        benefit_tags=[
            SLEEP_COMPONENT_BENEFIT_TAGS[component]
            for component in L_THEANINE_BEDTIME_SLEEP_COMPONENT_RELIEF
        ],
        notes=(
            "Standalone L-theanine 200 mg taken before bed, a separate product "
            "from the 200 mg in the morning Blueprint Longevity Mix "
            "(l_theanine_200). PROVISIONAL: the sleep-relief fractions and the "
            "QoL-guard tier are placeholders in optiqal/provisional_params.py "
            "until the evidence is adjudicated; no study is linked yet and no "
            "mortality or general-QoL effect is modeled."
        ),
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        "magnesium_citrate_150",
        "Magnesium citrate 150mg",
        "supplement_current",
        hr_observed=1.0,
        log_sd=0.04,
        annual_cost=0,
        qol_annual=0.0,
        has_direct_mortality_effect=False,
        benefit_tags=["cardiometabolic_support"],
        notes=(
            "Magnesium citrate 150 mg (Blueprint Longevity Mix). Cohort meta-"
            "analyses link higher total magnesium intake to lower all-cause and "
            "cardiovascular mortality (Fang et al., BMC Med 2016, PMID 27927203), "
            "but the effect is intake/deficiency-driven and confounded. Critically, "
            "Max separately takes 400 mg magnesium glycinate nightly, so this 150 "
            "mg is incremental on top of an already-adequate intake; to avoid "
            "double-counting any magnesium mortality benefit, the incremental HR is "
            "held at the 1.0 null (observational_speculative tier, very-low)."
        ),
        sources=("https://pubmed.ncbi.nlm.nih.gov/27927203/",),
        study_quality="observational_speculative",
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "zinc_carnosine_75",
        "Zinc carnosine 75mg",
        "supplement_bought",
        hr_observed=0.97,
        log_sd=0.10,
        annual_cost=60,
        qol_annual=0.001,
        benefit_tags=["gut_support"],
        notes="Gut barrier integrity. Already getting zinc 15mg.",
    )
)
_add(
    _catalog_entry(
        "traditional_sauna_4x_week",
        "Traditional dry sauna 4x/week",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.08,
        annual_cost=2178,
        qol_annual=0.0008,
        qol_years=15,
        has_direct_mortality_effect=False,
        benefit_tags=["performance_recovery"],
        notes=(
            "Modeled as a modest Finnish-style dry sauna intervention, not a direct mortality claim. "
            "Effect assumes roughly 175-194F traditional dry sauna; cost uses current MINT DC club pricing as a local paid-access proxy."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/25705824/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC9394774/",
        ],
        evidence_quality="low",
    )
)
_add(
    _catalog_entry(
        "infrared_sauna_4x_week",
        "Infrared sauna 4x/week",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.07,
        annual_cost=3588,
        qol_annual=0.00035,
        qol_years=10,
        has_direct_mortality_effect=False,
        benefit_tags=["performance_recovery"],
        notes=(
            "Infrared sauna is modeled separately from Finnish dry sauna because the evidence is weaker and less directly transportable. "
            "Cost uses current Pure Sweat Georgetown unlimited pricing for 4x/week access."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/41049507/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC9394774/",
        ],
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "hbot_60sessions",
        "HBOT 60-session course",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.06,
        annual_cost=1800,
        qol_annual=0.0002,
        qol_years=5,
        has_direct_mortality_effect=False,
        harm_effects=[
            HarmEffect(
                id="barotrauma_or_oxygen_toxicity",
                description="Barotrauma, middle-ear injury, or rare oxygen-toxicity events.",
                event_probability=Distribution(type="point", params={"value": 0.003}),
                event_qaly_loss=Distribution(type="point", params={"value": 0.02}),
            ),
        ],
        benefit_tags=["performance_recovery"],
        notes=(
            "Cost annualized from a clinic course. Healthy-aging evidence remains early and mostly surrogate-driven."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/35649312/",
            "https://www.fda.gov/medical-devices/letters-health-care-providers/follow-instructions-safe-use-hyperbaric-oxygen-therapy-devices-letter-health-care-providers",
            "https://www.uhms.org/pl/resources/featured-resources/hbo-indications.html",
        ],
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "bpc157_cycle",
        "BPC-157 cycle",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.06,
        annual_cost=1200,
        qol_annual=0.00005,
        qol_years=2,
        has_direct_mortality_effect=False,
        harm_effects=[
            HarmEffect(
                id="gray_market_peptide_quality_risk",
                description="Injection burden, contamination, dosing, or immunogenicity risk from gray-market peptides.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.0004, "sd": 0.00015}
                ),
            ),
        ],
        notes=(
            "Modeled for a generic annual cycle in an otherwise uninjured user. Human efficacy evidence is extremely thin and product-quality uncertainty is real."
        ),
        sources=[
            "https://pubmed.ncbi.nlm.nih.gov/40756949/",
            "https://www.fda.gov/drugs/human-drug-compounding/understanding-risks-compounded-drugs",
        ],
        evidence_quality="very-low",
    )
)
_add(
    _catalog_entry(
        "tb500_cycle",
        "TB-500 cycle",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.06,
        annual_cost=1500,
        qol_annual=0.00003,
        qol_years=2,
        has_direct_mortality_effect=False,
        harm_effects=[
            HarmEffect(
                id="gray_market_tb500_quality_risk",
                description="Injection burden plus contamination and immunogenicity risk with minimal human efficacy data.",
                annual_qaly_loss=Distribution(
                    type="normal", params={"mean": 0.00045, "sd": 0.00018}
                ),
            ),
        ],
        notes=(
            "Treated as an even weaker evidence base than BPC-157 for a general healthy user."
        ),
        sources=[
            "https://www.fda.gov/drugs/human-drug-compounding/understanding-risks-compounded-drugs",
        ],
        evidence_quality="very-low",
    )
)

# ---------------------------------------------------------------------------
# Preventive items (added 2026-11-29, red-team fix 8). Each generic entry is a
# null-effect shell: the personal value is computed at runtime by the
# ground-up spec (protocol_ground_up.build_preventive_specs) from sourced
# inputs in optiqal/preventive_items.py. The citations live there and in the
# spec, not here, until study rows with an independent verifier back them.
# They are ground_up_only, so the generic analysis (and the protocol page
# generator, which lists analyze()'s item_results) never shows the shell.
# ---------------------------------------------------------------------------
_add(
    _catalog_entry(
        FLU_VACCINE_ID,
        "Annual influenza vaccine",
        "rx_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=FLU_VACCINE_ANNUAL_COST,
        qol_annual=0.0,
        qol_years=float(FLU_VACCINE_HORIZON_YEARS),
        has_direct_mortality_effect=False,
        harm_effects=[
            HarmEffect(
                id="post_vaccination_fever",
                description=(
                    "Excess fever after vaccination (Cochrane review of healthy "
                    "adults: 2.3% vaccinated vs 1.5% placebo), costed as one "
                    "adult acute respiratory illness episode."
                ),
                annual_qaly_loss=Distribution(
                    type="normal",
                    params={
                        "mean": FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS,
                        "sd": FLU_VACCINE_FEVER_ANNUAL_QALY_LOSS_SD,
                    },
                ),
                source="optiqal/preventive_items.py",
            ),
        ],
        access_profile=AccessProfile(
            tier="generic_rx",
            coverage_outlook="likely",
            friction="low",
            notes=(
                "Pharmacy or clinic vaccination. An ACA preventive service: $0 "
                "in network under a plan that covers it."
            ),
            aca_preventive=True,
        ),
        notes=(
            "One dose of any age-appropriate influenza vaccine every season, "
            "as the CDC adult schedule recommends for ages 19 and up. The "
            "value is the value if not already vaccinated yearly: averted "
            "influenza illness and deaths at the person's age each season. "
            "Price: CDC private-sector dose price plus the CMS fee-schedule "
            "administration amount."
        ),
        sources=[CDC_ADULT_SCHEDULE_URL, CDC_FLU_BURDEN_URL],
        evidence_quality="moderate",
        public_display_category_override="service",
        ground_up_only=True,
    )
)

_add(
    _catalog_entry(
        BP_CUFF_ID,
        "Home blood-pressure cuff, yearly check",
        "rx_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=BP_CUFF_ANNUAL_COST,
        qol_annual=0.0,
        qol_years=BP_CUFF_LEAD_TIME_YEARS,
        has_direct_mortality_effect=False,
        access_profile=AccessProfile(
            tier="otc",
            coverage_outlook="na",
            friction="low",
            notes=(
                "A validated upper-arm cuff bought over the counter. ACA plans "
                "cover blood pressure screening visits, not the cuff."
            ),
        ),
        notes=(
            "A validated home cuff and a reading at least once a year, as USPSTF "
            "recommends for adults 40 and up (grade A), with out-of-office "
            "readings to confirm before treatment. The value is earlier detection "
            "of hypertension that would otherwise go undetected, and the "
            "treatment that follows. A reading also resolves the unknown "
            "hypertension status other items use. The price is spread over the "
            "detection window so the cuff costs its price once."
        ),
        sources=[USPSTF_HYPERTENSION_URL],
        evidence_quality="moderate",
        public_display_category_override="service",
        ground_up_only=True,
    )
)

_add(
    _catalog_entry(
        ALCOHOL_STOP_ID,
        "Stop drinking alcohol",
        "supplement_candidate",
        hr_observed=1.0,
        log_sd=0.05,
        annual_cost=0,
        qol_annual=0.0,
        qol_years=ALCOHOL_STOP_YEARS,
        has_direct_mortality_effect=False,
        access_profile=AccessProfile(
            tier="behavioral",
            coverage_outlook="na",
            friction="medium",
            notes="A behavior change; no purchase or prescription.",
        ),
        notes=(
            "Stop drinking alcohol. The value is the value if the person drinks "
            "now: all-cause mortality by daily intake against lifetime "
            "nondrinkers and, with a home sleep study on file, the effect of "
            "alcohol on breathing during sleep. It needs the person's intake in "
            "drinks per week (declared, or logged in health.db); at 0 it does not "
            "apply. Money no longer spent on alcohol and any enjoyment given up "
            "are not counted."
        ),
        sources=[
            "https://www.niaaa.nih.gov/alcohols-effects-health/what-standard-drink"
        ],
        evidence_quality="moderate",
        public_display_category_override="service",
        ground_up_only=True,
    )
)

missing_public_policy_items = sorted(
    item_id for item_id in PUBLIC_ITEM_POLICY_SPECS if item_id not in CATALOG
)
if missing_public_policy_items:
    raise ValueError(
        "public_policy_items.json references unknown catalog ids: "
        f"{missing_public_policy_items}"
    )


# =============================================================================
# POST-HOC ANNOTATIONS
# =============================================================================
#
# Rather than editing every CatalogEntry literal above, we apply three
# orthogonal annotation layers after construction. This keeps each annotation
# auditable (one dict per concern) and easy to override from a calibration
# harness later.
#
# 1. STUDY_QUALITY_BY_ID:   per-item pub-bias shrinkage tier.
# 2. STUDY_IDS_BY_ID:       link catalog claims to verified evidence-table rows.
# 3. BUNDLE_ALLOCATIONS:    allocate bundle dollar cost to constituent items.
# 4. EXTRA_BENEFIT_TAGS:    attach mechanism-cluster tags so the stack overlap
#                           penalty fires for correlated supplements.
# 5. EVIDENCE_OVERRIDES:    drop evidence_quality for items that have weaker
#                           evidence than their default tier implies.

STUDY_QUALITY_BY_ID: Dict[str, str] = {
    # Preregistered RCTs with hard endpoints — minimal residual inflation.
    "finasteride_1.25mg": "rct_preregistered_hard_endpoint",
    "statin_5mg": "rct_preregistered_hard_endpoint",
    "semaglutide": "rct_preregistered_hard_endpoint",
    "empagliflozin": "rct_preregistered_hard_endpoint",
    "aspirin_81mg": "rct_preregistered_hard_endpoint",
    "daridorexant_25mg": "rct_preregistered_hard_endpoint",
    "lemborexant_5mg": "rct_preregistered_hard_endpoint",
    # Standard RCTs / surrogate endpoints.
    "tadalafil_2.5mg": "rct_standard",
    "magnesium_200": "rct_standard",
    "melatonin_300mcg": "rct_standard",
    "trazodone_50mg": "rct_standard",
    "doxepin_3mg": "rct_standard",
    "suvorexant_10mg": "rct_standard",
    "omega3_epa_2g": "rct_standard",
    "metformin_500mg": "rct_standard",
    "vitamin_d_2000": "rct_standard",
    # Meta-analyses of RCTs.
    "omega3_clo": "meta_analysis_rcts",
    # Large cohort / observational (Ioannidis baseline).
    "garlic_1200": "cohort_large",
    "cocoa_flavanols_500": "cohort_large",
    "vitamin_k2": "cohort_large",
    "vitamin_c_500_extra": "cohort_large",
    # Supplement-industry RCT tier (short, surrogate, unpreregistered, sponsor bias).
    "ashwagandha_600": "supplement_industry_rct",
    "nr_300": "supplement_industry_rct",
    "nr_300_unbundled": "supplement_industry_rct",
    "nmn_500": "supplement_industry_rct",
    "urolithin_a_500": "supplement_industry_rct",
    "apigenin_50": "supplement_industry_rct",
    "creatine_5g": "supplement_industry_rct",
    "glycine_2g": "supplement_industry_rct",
    "collagen_22g": "supplement_industry_rct",
    "lions_mane_1g": "supplement_industry_rct",
    "curcumin_250": "supplement_industry_rct",
    "quercetin_500": "supplement_industry_rct",
    "egcg_400": "supplement_industry_rct",
    "taurine_500_topup": "supplement_industry_rct",
    "fisetin_100": "supplement_industry_rct",
    "fisetin_100_unbundled": "supplement_industry_rct",
    "ubiquinol_50": "supplement_industry_rct",
    "ubiquinol_50_unbundled": "supplement_industry_rct",
    "nac_1200": "supplement_industry_rct",
    "probiotic_daily": "supplement_industry_rct",
    "berberine_500": "supplement_industry_rct",
    "zinc_carnosine_75": "supplement_industry_rct",
    # Observational / ecological / speculative.
    "spermidine_10": "observational_speculative",
    "lithium_5mg": "observational_speculative",
    "lithium_1mg_orotate": "observational_speculative",
    "ergothioneine_5": "observational_speculative",
    "black_seed_oil_1g": "observational_speculative",
    "broccoli_seed_200": "observational_speculative",
    "boron_3": "observational_speculative",
    "hyaluronic_acid_120": "observational_speculative",
    "prebiotics": "observational_speculative",
    "pqq_20": "observational_speculative",
    "tmg_1g": "observational_speculative",
    "alpha_lipoic_acid_300": "observational_speculative",
    "pterostilbene_50": "observational_speculative",
    "cistanche_200": "observational_speculative",
    "ghk_cu": "observational_speculative",
    "luteolin_100": "observational_speculative",
    "luteolin_100_unbundled": "observational_speculative",
    "lutein_zeaxanthin": "observational_speculative",
    "astaxanthin_12": "observational_speculative",
    "lycopene_15": "observational_speculative",
    # Animal-only / mechanistic.
    "17a_estradiol": "animal_or_mechanistic",
    "acarbose_50mg": "animal_or_mechanistic",
    "sulforaphane_20_extra": "animal_or_mechanistic",
    "ginger_400": "animal_or_mechanistic",
    "rapamycin_5mg_wk": "animal_or_mechanistic",
    # Exercise mortality legs come from cohort meta-analyses (CRF per MET,
    # resistance training vs none), so those items take the cohort tier; the
    # causal fraction is weak (Ballin 2021, Finnish Twin Cohort) and the
    # exercise confounding prior carries that shrinkage. Zone 2 has no generic
    # mortality leg, so no hazard-ratio tier applies to it.
    "hiit_1x_week": "cohort_meta_analysis",
    "hiit_2x_week": "cohort_meta_analysis",
    "hiit_3x_week": "cohort_meta_analysis",
    "tempo_run_1x_week": "cohort_meta_analysis",
    "strength_maintenance": "cohort_meta_analysis",
    # Behavioral / environmental sleep interventions.
    "head_elevation_nightly": "observational_speculative",
    "nasacort_nightly": "rct_standard",
}

STUDY_IDS_BY_ID: Dict[str, List[str]] = {
    "finasteride_1.25mg": ["thompson2013_pcpt_survival"],
    "tadalafil_2.5mg": ["anderson2016_pde5_mortality"],
    "aspirin_81mg": ["mcneil2018_aspree_mortality"],
    "semaglutide": ["lincoff2023_select_mace"],
    "empagliflozin": ["zinman2015_empareg_mace"],
    "statin_5mg": ["ctt2010_ldl_vascular"],
    "cocoa_flavanols_500": ["sesso2022_cosmos_cvd"],
    "omega3_clo": ["manson2019_vital_cvd", "aung2018_omega3_vascular"],
    "omega3_epa_2g": [
        "manson2019_vital_cvd",
        "bhatt2019_reduceit_primary",
        "abdelhamid2020_omega3_mortality",
    ],
    "vitamin_d_2000": ["bjelakovic2014_vitamin_d3_mortality"],
    "vitamin_k2": ["geleijnse2004_k2_mortality"],
    "melatonin_300mcg": ["ferraciolioda2013_melatonin_sleep_quality"],
    "glucosamine_sulfate_750": [
        "li2020_glucosamine_mortality",
        "suissa2022_glucosamine_selection_bias",
    ],
    "magnesium_citrate_150": ["fang2016_magnesium_mortality"],
    "traditional_sauna_4x_week": ["laukkanen2015_sauna_scd"],
    "strength_maintenance": ["shailendra2022_resistance_training_mortality"],
}

# Bundle cost allocation. Each tuple is (bundle_id, annual_dollar_share).
# Each product's shares sum to its price in ``bundles.BUNDLES``. Prior to this
# annotation, bundled items had annual_cost=0 and inflated their $/QALY.
BUNDLE_ALLOCATIONS: Dict[str, tuple[str, float]] = {
    # Blueprint Essential Capsules: $596/yr split evenly across 9 tracked
    # constituents → about $66.22/yr each. Vitamin D belongs here (2000 IU per
    # serving) rather than carrying a standalone bottle cost.
    "fisetin_100": ("blueprint_essential_capsules", 596 / 9),
    "spermidine_10": ("blueprint_essential_capsules", 596 / 9),
    "nr_300": ("blueprint_essential_capsules", 596 / 9),
    "ubiquinol_50": ("blueprint_essential_capsules", 596 / 9),
    "lithium_1mg_orotate": ("blueprint_essential_capsules", 596 / 9),
    "boron_3": ("blueprint_essential_capsules", 596 / 9),
    "broccoli_seed_200": ("blueprint_essential_capsules", 596 / 9),
    "luteolin_100": ("blueprint_essential_capsules", 596 / 9),
    "vitamin_d_2000": ("blueprint_essential_capsules", 596 / 9),
    # Blueprint Advanced Antioxidants: $596/yr across 4 tracked items → $149
    # each. K2 (MK-4 5mg + MK-7 0.6mg per serving) is in this capsule too.
    "astaxanthin_12": ("blueprint_advanced_antioxidants", 149.0),
    "lutein_zeaxanthin": ("blueprint_advanced_antioxidants", 149.0),
    "lycopene_15": ("blueprint_advanced_antioxidants", 149.0),
    "vitamin_k2": ("blueprint_advanced_antioxidants", 149.0),
    # Blueprint Longevity Mix: 1 scoop (14.8 g) = ~$537/yr across 11 actives.
    # Shares are allocated in proportion to each active's dose (mg) so they sum
    # to the real $537 retail price (total dose 9920 mg). Reused items
    # (creatine, taurine, glycine, vitamin C, HA) get their Mix-attributable
    # share here; their standalone annual_cost models the separate unbundled
    # product they could also be bought as.
    "caakg_2000": ("blueprint_longevity_mix", 108.0),
    "taurine_500_topup": ("blueprint_longevity_mix", 81.0),
    "creatine_5g": ("blueprint_longevity_mix", 135.0),
    "glycine_2g": ("blueprint_longevity_mix", 65.0),
    "l_lysine_1000": ("blueprint_longevity_mix", 54.0),
    "glucosamine_sulfate_750": ("blueprint_longevity_mix", 41.0),
    "glutathione_250": ("blueprint_longevity_mix", 14.0),
    "hyaluronic_acid_120": ("blueprint_longevity_mix", 6.0),
    "l_theanine_200": ("blueprint_longevity_mix", 11.0),
    "magnesium_citrate_150": ("blueprint_longevity_mix", 8.0),
    "vitamin_c_500_extra": ("blueprint_longevity_mix", 14.0),
    # Blueprint NAC+Ginger+Curcumin: one capsule, ~$329/yr, split
    # across its three tracked actives. Pricing NAC and curcumin as standalone
    # bottles made each of them look individually cost-saving to drop, which is
    # not possible while the capsule stays in the stack.
    "nac_1200": ("blueprint_nac_ginger_curcumin", 109.67),
    "curcumin_250": ("blueprint_nac_ginger_curcumin", 109.67),
    "ginger_400": ("blueprint_nac_ginger_curcumin", 109.66),
}

# Extra benefit tags to enable mechanism-cluster diminishing returns. Each
# value is appended to the entry's existing benefit_tags, deduped.
EXTRA_BENEFIT_TAGS: Dict[str, List[str]] = {
    "curcumin_250": ["anti_inflammatory", "antioxidant_support"],
    "ginger_400": ["anti_inflammatory"],
    "quercetin_500": ["anti_inflammatory", "senolytic_support"],
    "egcg_400": ["anti_inflammatory"],
    "black_seed_oil_1g": ["anti_inflammatory"],
    "fisetin_100": ["senolytic_support", "anti_inflammatory", "antioxidant_support"],
    "fisetin_100_unbundled": [
        "senolytic_support",
        "anti_inflammatory",
        "antioxidant_support",
    ],
    "spermidine_10": ["senolytic_support"],
    "luteolin_100": ["anti_inflammatory"],
    "luteolin_100_unbundled": ["anti_inflammatory"],
    "broccoli_seed_200": ["antioxidant_support", "anti_inflammatory"],
    "pterostilbene_50": [
        "anti_inflammatory",
        "mitochondrial_support",
        "senolytic_support",
    ],
    "alpha_lipoic_acid_300": ["antioxidant_support"],
    "tmg_1g": ["methylation_support"],
    "nr_300": ["nad_precursor"],
    "nr_300_unbundled": ["nad_precursor"],
    "nmn_500": ["nad_precursor"],
    "astaxanthin_12": ["anti_inflammatory"],
    "vitamin_c_500_extra": ["antioxidant_support"],
    "ergothioneine_5": ["antioxidant_support"],
    "urolithin_a_500": ["mitochondrial_support"],
    "lions_mane_1g": ["neurotrophic_support"],
    "cistanche_200": ["neurotrophic_support"],
    "creatine_5g": ["neurotrophic_support"],
    "lithium_1mg_orotate": ["neurotrophic_support"],
    "sulforaphane_20_extra": ["antioxidant_support", "anti_inflammatory"],
    "boron_3": ["cardiometabolic_support"],
}

# Drop evidence_quality when it's miscalibrated relative to the actual
# supporting evidence base (mostly surrogate endpoints / rodent data).
EVIDENCE_OVERRIDES: Dict[str, str] = {
    "nr_300": "low",
    "nr_300_unbundled": "low",
    "nmn_500": "low",
    "cistanche_200": "very-low",
    "lions_mane_1g": "low",
    "ergothioneine_5": "low",
    "urolithin_a_500": "low",
    "black_seed_oil_1g": "low",
    "pterostilbene_50": "low",
    "spermidine_10": "low",
    "fisetin_100": "low",
    "fisetin_100_unbundled": "low",
    "apigenin_50": "low",
    "luteolin_100": "low",
    "luteolin_100_unbundled": "low",
    "lithium_1mg_orotate": "low",
    "boron_3": "low",
    "ghk_cu": "low",
    "pqq_20": "low",
    "hyaluronic_acid_120": "low",
    "probiotic_daily": "low",
}


def _replace_entry(item_id: str, **changes) -> None:
    """Replace a CatalogEntry in place using dataclasses.replace."""
    entry = CATALOG.get(item_id)
    if entry is None:
        return
    CATALOG[item_id] = replace(entry, **changes)


def _apply_annotations() -> None:
    """Apply the post-hoc annotation layers to CATALOG."""
    # 1. Study-quality tiers.
    for item_id, tier in STUDY_QUALITY_BY_ID.items():
        _replace_entry(item_id, study_quality=tier)

    # 2. Verified evidence-table rows.
    for item_id, study_ids in STUDY_IDS_BY_ID.items():
        _replace_entry(item_id, study_ids=list(study_ids))

    # 3. Bundle cost allocations.
    for item_id, (bundle_id, share) in BUNDLE_ALLOCATIONS.items():
        _replace_entry(item_id, bundle_id=bundle_id, bundle_cost_share=float(share))

    # 4. Extra benefit tags (mechanism clusters).
    for item_id, extra_tags in EXTRA_BENEFIT_TAGS.items():
        entry = CATALOG.get(item_id)
        if entry is None:
            continue
        existing = list(entry.benefit_tags or [])
        for tag in extra_tags:
            if tag not in existing:
                existing.append(tag)
        _replace_entry(item_id, benefit_tags=existing)

    # 5. Evidence-quality overrides.
    for item_id, quality in EVIDENCE_OVERRIDES.items():
        _replace_entry(item_id, evidence_quality=quality)

    # 6. Individual calibrations:
    #
    # Aspirin primary-prevention calibration: raise the bleeding event
    # probability and add a low-risk-profile transport adjustment.
    aspirin = CATALOG.get("aspirin_81mg")
    if aspirin is not None:
        new_harms: List[HarmEffect] = []
        for harm in aspirin.harm_effects:
            if harm.id == "bleeding":
                new_harms.append(
                    HarmEffect(
                        id="bleeding",
                        description="Clinically meaningful bleeding risk in primary prevention.",
                        event_probability=Distribution(
                            type="point", params={"value": 0.008}
                        ),
                        event_qaly_loss=Distribution(
                            type="point", params={"value": 0.06}
                        ),
                    )
                )
            else:
                new_harms.append(harm)
        _replace_entry(
            "aspirin_81mg",
            harm_effects=new_harms,
            profile_effect_rules=list(aspirin.profile_effect_rules)
            + [
                ProfileEffectRule(
                    multiplier=0.30,
                    bmi_categories=("normal",),
                    has_diabetes=False,
                    has_hypertension=False,
                ),
            ],
        )

    # Statin at LDL 64 (normolipidemia). CTT's per-mmol/L slope is derived
    # from trials starting at higher LDL; extrapolating to primary prevention
    # in normolipidemic healthy adults is aggressive. Dampen via a profile
    # rule so healthy users with normal labs see a smaller expected benefit.
    statin = CATALOG.get("statin_5mg")
    if statin is not None:
        _replace_entry(
            "statin_5mg",
            profile_effect_rules=list(statin.profile_effect_rules)
            + [
                ProfileEffectRule(
                    multiplier=0.45,
                    bmi_categories=("normal",),
                    has_diabetes=False,
                    has_hypertension=False,
                ),
            ],
        )


_apply_annotations()


# Exercise entries with a generic mortality leg take the calibrated exercise
# category prior (Ballin 2021 RCT review, Finnish Twin Cohort, Mendelian
# randomization) rather than their unsourced item-level rows, which stay in
# priors.yaml for legacy_exercise_catalog_entries().
EXERCISE_MORTALITY_LEG_IDS = (
    "hiit_1x_week",
    "hiit_2x_week",
    "hiit_3x_week",
    "tempo_run_1x_week",
    "strength_maintenance",
)
for _item_id in EXERCISE_MORTALITY_LEG_IDS:
    _replace_entry(
        _item_id,
        conf_alpha=CATEGORY_PRIORS["exercise"].alpha,
        conf_beta=CATEGORY_PRIORS["exercise"].beta,
    )

# The exercise entries before they carried mortality legs, field for field
# where a field reaches the numbers: observed HR 1.0 with no mortality arm,
# the item-level confounding priors, the RCT tier and the old citations.
_LEGACY_EXERCISE_SOURCES: Dict[str, List[str]] = {
    "hiit_1x_week": [
        "https://pubmed.ncbi.nlm.nih.gov/26243014/",
        "https://pubmed.ncbi.nlm.nih.gov/38599681/",
    ],
    "hiit_2x_week": [
        "https://pubmed.ncbi.nlm.nih.gov/26243014/",
        "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        "https://pubmed.ncbi.nlm.nih.gov/40976973/",
    ],
    "hiit_3x_week": [
        "https://pubmed.ncbi.nlm.nih.gov/26243014/",
        "https://pubmed.ncbi.nlm.nih.gov/38599681/",
        "https://pubmed.ncbi.nlm.nih.gov/40976973/",
    ],
    "zone2_cardio_2x_week": ["https://pubmed.ncbi.nlm.nih.gov/38599681/"],
    "tempo_run_1x_week": [
        "https://pubmed.ncbi.nlm.nih.gov/26243014/",
        "https://pubmed.ncbi.nlm.nih.gov/38599681/",
    ],
    "strength_maintenance": ["https://pubmed.ncbi.nlm.nih.gov/38599681/"],
}


_LEGACY_EXERCISE_LOG_SD: Dict[str, float] = {
    "hiit_1x_week": 0.06,
    "hiit_2x_week": 0.07,
    "hiit_3x_week": 0.08,
    "zone2_cardio_2x_week": 0.05,
    "tempo_run_1x_week": 0.06,
    "strength_maintenance": 0.04,
}


def legacy_exercise_catalog_entries() -> Dict[str, CatalogEntry]:
    """The QoL-only exercise entries, for reproducing pre-mortality-leg numbers.

    Pass them as ``catalog_entries``, or call ``get_catalog(...,
    exercise_model="legacy")``, to run the old exercise model; every other
    entry is unchanged.
    """
    entries: Dict[str, CatalogEntry] = {}
    for item_id, sources in _LEGACY_EXERCISE_SOURCES.items():
        prior = INTERVENTION_PRIORS[item_id]
        entries[item_id] = replace(
            CATALOG[item_id],
            hr_observed=1.0,
            log_sd=_LEGACY_EXERCISE_LOG_SD[item_id],
            has_direct_mortality_effect=False,
            conf_alpha=prior.alpha,
            conf_beta=prior.beta,
            study_quality="rct_standard",
            study_ids=[],
            sources=list(sources),
        )
    return entries


# =============================================================================
# GENETIC EFFECT RULES
# =============================================================================
#
# Declarative CPIC-style phenotype → HR-multiplier rules applied to catalog
# items. Guarded so public builds without the genetics submodule still load.
# Multiplier semantics match ProfileEffectRule:
#     hr_adjusted = exp(log(hr) * multiplier)


def _apply_genetic_rules() -> None:
    """Attach PGx rules to the relevant catalog items."""
    try:
        from .genetics.rules import GeneticEffectRule
    except ImportError:
        return

    trazodone_rules = [
        GeneticEffectRule(
            gene="CYP2D6",
            phenotype="ultrarapid_metabolizer",
            multiplier=0.3,
            rationale="CYP2D6 UM clears trazodone too quickly; reduced benefit at standard dose.",
        ),
        GeneticEffectRule(
            gene="CYP2D6",
            phenotype="poor_metabolizer",
            multiplier=0.7,
            rationale="CYP2D6 PM retains trazodone longer; higher next-day sedation partially offsets benefit.",
        ),
    ]

    doxepin_rules = [
        GeneticEffectRule(
            gene="CYP2D6",
            phenotype="poor_metabolizer",
            multiplier=0.8,
            rationale="CYP2D6 PM: standard dose may over-sedate; lower dose retains effect.",
        ),
        GeneticEffectRule(
            gene="CYP2D6",
            phenotype="ultrarapid_metabolizer",
            multiplier=0.6,
            rationale="CYP2D6 UM: under-exposure at standard dose.",
        ),
        GeneticEffectRule(
            gene="CYP2C19",
            phenotype="poor_metabolizer",
            multiplier=0.8,
            rationale="CYP2C19 PM: slower clearance, higher exposure at standard dose.",
        ),
    ]

    attachments = {
        "trazodone_50mg": trazodone_rules,
        "doxepin_3mg": doxepin_rules,
    }
    for item_id, rules in attachments.items():
        entry = CATALOG.get(item_id)
        if entry is None:
            continue
        CATALOG[item_id] = replace(entry, genetic_effect_rules=rules)


_apply_genetic_rules()


PUBLIC_GENERIC_EXCLUDED_REASONS = {
    "aspirin_81mg": (
        "Hidden from the generic public frontier because low-dose aspirin is a "
        "risk-gated, clinician-mediated decision rather than a broad default recommendation."
    ),
    "finasteride_1.25mg": (
        "Hidden from the generic public frontier because finasteride is an "
        "indication-specific personal medication, not a broad public recommendation."
    ),
    "tadalafil_2.5mg": (
        "Hidden from the generic public frontier because tadalafil 2.5mg is "
        "indication- and population-specific, not a generic wellness intervention."
    ),
    "vitamin_d_2000": (
        "Hidden from the generic public frontier because the public model does not "
        "yet capture deficiency risk, intake, or lab status well enough to recommend it broadly."
    ),
}


def get_default_public_policy() -> PublicPolicy:
    """Return the fully resolved public policy used by the live public frontier."""
    return PublicPolicy(
        lane_specs=dict(PUBLIC_LANE_SPECS),
        condition_specs=dict(PUBLIC_CONDITION_SPECS),
        item_policy_specs={
            item_id: PublicItemPolicySpec(
                item_id=item_id,
                public_lane=entry.public_lane,
                public_condition=entry.public_condition,
                public_display_category_override=entry.public_display_category_override,
            )
            for item_id, entry in CATALOG.items()
        },
        excluded_reasons=dict(PUBLIC_GENERIC_EXCLUDED_REASONS),
    )


def _active_public_policy(policy: Optional[PublicPolicy]) -> PublicPolicy:
    return policy if policy is not None else get_default_public_policy()


def _validate_public_lane_spec(
    lane_id: str,
    raw_spec: Mapping[str, Any],
    *,
    base_spec: PublicLaneSpec,
) -> PublicLaneSpec:
    if lane_id not in PUBLIC_RECOMMENDATION_LANE_VALUES:
        raise ValueError(f"Unexpected public lane id override: {lane_id}")
    return PublicLaneSpec(
        id=lane_id,
        label=str(raw_spec.get("label", base_spec.label)),
        description=str(raw_spec.get("description", base_spec.description)),
    )


def _validate_public_threshold_rule(
    raw_rule: Mapping[str, Any],
    *,
    condition_id: str,
) -> PublicThresholdRule:
    signal = str(raw_rule["signal"])
    if signal not in PUBLIC_THRESHOLD_SIGNAL_VALUES:
        raise ValueError(
            f"Unexpected threshold signal {signal!r} in public condition override {condition_id}"
        )
    return PublicThresholdRule(
        signal=signal,
        threshold=float(raw_rule["threshold"]),
        label=str(raw_rule["label"]),
    )


def _validate_public_profile_score_rule(
    raw_rule: Mapping[str, Any],
    *,
    condition_id: str,
) -> PublicProfileScoreRule:
    field_name = str(raw_rule["field"])
    operator = str(raw_rule["operator"])
    if field_name not in PUBLIC_PROFILE_RULE_FIELDS:
        raise ValueError(
            f"Unexpected profile rule field {field_name!r} in public condition override {condition_id}"
        )
    if operator not in PUBLIC_PROFILE_RULE_OPERATORS:
        raise ValueError(
            f"Unexpected profile rule operator {operator!r} in public condition override {condition_id}"
        )
    value = raw_rule["value"]
    if operator == "in":
        value = tuple(value)
    return PublicProfileScoreRule(
        field=field_name,
        operator=operator,
        value=value,
        points=int(raw_rule["points"]),
        label=str(raw_rule["label"]),
    )


def _merge_public_condition_spec(
    condition_id: str,
    raw_override: Mapping[str, Any],
    *,
    base_spec: PublicConditionSpec,
) -> PublicConditionSpec:
    evaluation_kind = str(
        raw_override.get("evaluation_kind", base_spec.evaluation_kind)
    )
    if evaluation_kind not in PUBLIC_CONDITION_EVALUATION_KINDS:
        raise ValueError(
            f"Unexpected evaluation_kind {evaluation_kind!r} in public condition override {condition_id}"
        )

    threshold_rules = base_spec.threshold_rules
    if "threshold_rules" in raw_override:
        threshold_rules = tuple(
            _validate_public_threshold_rule(raw_rule, condition_id=condition_id)
            for raw_rule in raw_override["threshold_rules"]
        )

    profile_rules = base_spec.profile_rules
    if "profile_rules" in raw_override:
        profile_rules = tuple(
            _validate_public_profile_score_rule(raw_rule, condition_id=condition_id)
            for raw_rule in raw_override["profile_rules"]
        )

    profile_score_threshold = base_spec.profile_score_threshold
    if "profile_score_threshold" in raw_override:
        raw_threshold = raw_override["profile_score_threshold"]
        profile_score_threshold = None if raw_threshold is None else int(raw_threshold)

    return PublicConditionSpec(
        id=condition_id,
        label=str(raw_override.get("label", base_spec.label)),
        description=str(raw_override.get("description", base_spec.description)),
        evaluation_kind=evaluation_kind,
        hidden_reason=str(raw_override.get("hidden_reason", base_spec.hidden_reason)),
        threshold_rules=threshold_rules,
        profile_rules=profile_rules,
        profile_score_threshold=profile_score_threshold,
    )


def _merge_public_item_policy_spec(
    item_id: str,
    raw_override: Mapping[str, Any],
    *,
    base_spec: PublicItemPolicySpec,
) -> PublicItemPolicySpec:
    if item_id not in CATALOG:
        raise ValueError(
            f"Unknown catalog id in public item policy override: {item_id}"
        )

    public_lane = base_spec.public_lane
    if "public_lane" in raw_override:
        public_lane = raw_override["public_lane"]
    if public_lane is not None and public_lane not in PUBLIC_RECOMMENDATION_LANE_VALUES:
        raise ValueError(
            f"Unexpected public_lane {public_lane!r} in public item policy override {item_id}"
        )

    public_condition = base_spec.public_condition
    if "public_condition" in raw_override:
        public_condition = raw_override["public_condition"]
    if public_condition is not None and public_condition not in PUBLIC_CONDITION_VALUES:
        raise ValueError(
            f"Unexpected public_condition {public_condition!r} in public item policy override {item_id}"
        )

    display_category = base_spec.public_display_category_override
    if "public_display_category_override" in raw_override:
        display_category = raw_override["public_display_category_override"]
    if (
        display_category is not None
        and display_category not in PUBLIC_DISPLAY_CATEGORY_VALUES
    ):
        raise ValueError(
            "Unexpected public_display_category_override "
            f"{display_category!r} in public item policy override {item_id}"
        )

    return PublicItemPolicySpec(
        item_id=item_id,
        public_lane=public_lane,
        public_condition=public_condition,
        public_display_category_override=display_category,
    )


def load_public_policy_override(
    path: Path | str,
    *,
    base_policy: Optional[PublicPolicy] = None,
) -> PublicPolicy:
    """Load a candidate public-policy override JSON on top of the current resolved policy."""
    active_policy = _active_public_policy(base_policy)
    raw_policy = json.loads(Path(path).read_text())

    lane_specs = dict(active_policy.lane_specs)
    for lane_id, raw_spec in raw_policy.get("lanes", {}).items():
        lane_specs[lane_id] = _validate_public_lane_spec(
            lane_id,
            raw_spec,
            base_spec=lane_specs[lane_id],
        )

    condition_specs = dict(active_policy.condition_specs)
    for condition_id, raw_spec in raw_policy.get("conditions", {}).items():
        if condition_id not in condition_specs:
            raise ValueError(f"Unknown public condition override id: {condition_id}")
        condition_specs[condition_id] = _merge_public_condition_spec(
            condition_id,
            raw_spec,
            base_spec=condition_specs[condition_id],
        )

    item_policy_specs = dict(active_policy.item_policy_specs)
    for item_id, raw_spec in raw_policy.get("items", {}).items():
        base_item_spec = item_policy_specs.get(
            item_id,
            PublicItemPolicySpec(item_id=item_id),
        )
        item_policy_specs[item_id] = _merge_public_item_policy_spec(
            item_id,
            raw_spec,
            base_spec=base_item_spec,
        )

    excluded_reasons = dict(active_policy.excluded_reasons)
    for item_id, reason in raw_policy.get("excluded_reasons", {}).items():
        if item_id not in CATALOG:
            raise ValueError(
                f"Unknown catalog id in excluded_reasons override: {item_id}"
            )
        if reason in (None, ""):
            excluded_reasons.pop(item_id, None)
            continue
        excluded_reasons[item_id] = str(reason)

    return PublicPolicy(
        lane_specs=lane_specs,
        condition_specs=condition_specs,
        item_policy_specs=item_policy_specs,
        excluded_reasons=excluded_reasons,
    )


def _effective_public_item_policy(
    entry: CatalogEntry,
    policy: Optional[PublicPolicy] = None,
) -> PublicItemPolicySpec:
    active_policy = _active_public_policy(policy)
    return active_policy.item_policy_specs.get(
        entry.id,
        PublicItemPolicySpec(
            item_id=entry.id,
            public_lane=entry.public_lane,
            public_condition=entry.public_condition,
            public_display_category_override=entry.public_display_category_override,
        ),
    )


def has_meaningful_public_airway_signal(
    sleep_estimate: Optional[SleepBurdenEstimate],
    *,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Whether public sleep interventions should surface for this phenotype."""
    return evaluate_public_condition(
        _active_public_policy(policy).condition_specs["airway_signal"],
        profile=None,
        sleep_estimate=sleep_estimate,
    )


def has_meaningful_public_osa_therapy_signal(
    sleep_estimate: Optional[SleepBurdenEstimate],
    *,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Whether public PAP/oral-appliance escalation should surface for this phenotype."""
    return evaluate_public_condition(
        _active_public_policy(policy).condition_specs["osa_therapy_signal"],
        profile=None,
        sleep_estimate=sleep_estimate,
    )


def has_meaningful_public_nasal_dryness_signal(
    sleep_estimate: Optional[SleepBurdenEstimate],
    *,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Whether humidification support should surface for this phenotype."""
    return evaluate_public_condition(
        _active_public_policy(policy).condition_specs["nasal_dryness_signal"],
        profile=None,
        sleep_estimate=sleep_estimate,
    )


def has_meaningful_public_statin_signal(
    profile: Optional[Profile],
    *,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Simple public-safe gate for surfacing a generic statin discussion."""
    return evaluate_public_condition(
        _active_public_policy(policy).condition_specs["cardiometabolic_signal"],
        profile=profile,
        sleep_estimate=None,
    )


def has_meaningful_public_metformin_signal(
    profile: Optional[Profile],
    *,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Simple public-safe gate for surfacing a generic metformin discussion."""
    return evaluate_public_condition(
        _active_public_policy(policy).condition_specs["metabolic_signal"],
        profile=profile,
        sleep_estimate=None,
    )


def has_meaningful_public_glp1_signal(
    profile: Optional[Profile],
    *,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Simple public-safe gate for surfacing a generic GLP-1 discussion."""
    return evaluate_public_condition(
        _active_public_policy(policy).condition_specs["glp1_signal"],
        profile=profile,
        sleep_estimate=None,
    )


def _public_sleep_signal_value(
    signal: PublicThresholdSignal,
    sleep_estimate: SleepBurdenEstimate,
) -> float:
    airway = sleep_estimate.airway
    if signal == "sleep_breathing_burden":
        return float(sleep_estimate.component_burdens.get("breathing", 0.0))
    if airway is None:
        return 0.0
    if signal == "sleep_airway_response_signal":
        return float(airway.response_signal)
    if signal == "sleep_upper_airway_probability":
        return float(airway.upper_airway_probability)
    if signal == "sleep_nasal_inflammation_probability":
        return float(airway.nasal_inflammation_probability)
    if signal == "sleep_mucus_probability":
        return float(airway.mucus_probability)
    return 0.0


def evaluate_public_condition(
    spec: PublicConditionSpec,
    *,
    profile: Optional[Profile],
    sleep_estimate: Optional[SleepBurdenEstimate],
) -> bool:
    """Evaluate a declarative public condition against a profile/sleep phenotype."""
    if spec.evaluation_kind == "sleep_any_threshold":
        if sleep_estimate is None:
            return False
        return any(
            _public_sleep_signal_value(rule.signal, sleep_estimate) >= rule.threshold
            for rule in spec.threshold_rules
        )

    if spec.evaluation_kind == "profile_score":
        if profile is None or spec.profile_score_threshold is None:
            return False
        field_scores: dict[str, int] = {}
        for rule in spec.profile_rules:
            if rule.matches(profile):
                field_scores[rule.field] = max(
                    field_scores.get(rule.field, 0), rule.points
                )
        return sum(field_scores.values()) >= spec.profile_score_threshold

    return False


def public_recommendation_lane(
    entry: CatalogEntry,
    profile: Optional[Profile] = None,
    policy: Optional[PublicPolicy] = None,
) -> PublicRecommendationLane:
    """Top-level public product lane for this intervention."""
    del profile
    return _effective_public_item_policy(entry, policy).public_lane or entry.public_lane


def has_meaningful_public_condition_signal(
    entry: CatalogEntry,
    profile: Optional[Profile],
    sleep_estimate: Optional[SleepBurdenEstimate],
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Whether a conditional-public intervention has the needed qualifying signal."""
    public_condition = _effective_public_item_policy(entry, policy).public_condition
    if public_condition is None:
        return False
    spec = _active_public_policy(policy).condition_specs.get(public_condition)
    if spec is None:
        return False
    return evaluate_public_condition(
        spec,
        profile=profile,
        sleep_estimate=sleep_estimate,
    )


def public_display_category(
    entry: CatalogEntry, policy: Optional[PublicPolicy] = None
) -> str:
    """Generic public-facing category, separate from Max-specific stack status."""
    display_category_override = _effective_public_item_policy(
        entry,
        policy,
    ).public_display_category_override
    if display_category_override is not None:
        return display_category_override
    if entry.category.startswith("rx_"):
        return "rx"
    if entry.category.startswith("sleep_"):
        return "sleep"
    return "supplement"


_DOSE_TOKEN = re.compile(
    r"\s*\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|iu|ug)(?:\s*/\s*\w+)?\b", re.I
)
_ROUTE_WORDS = {
    "topical",
    "oral",
    "sublingual",
    "nasal",
    "inhaled",
    "intranasal",
    "transdermal",
    "subcutaneous",
}


def public_display_name(
    entry: CatalogEntry, policy: Optional[PublicPolicy] = None
) -> str:
    """Public-facing name, with dose/brand stripped for prescription items.

    Surfacing a specific dose ("rosuvastatin 5mg") or brand ("(semaglutide)") to
    a consumer is a prescribing detail; public ``rx`` items are shown as the drug
    class only and badged as prescription elsewhere. Route parentheticals such as
    "(topical)" are preserved. Non-rx names are returned unchanged.
    """
    name = entry.name
    if public_display_category(entry, policy) != "rx":
        return name

    name = _DOSE_TOKEN.sub("", name)

    def _strip_brand(match: "re.Match[str]") -> str:
        inner = match.group(1).strip().lower()
        return match.group(0) if inner in _ROUTE_WORDS else ""

    name = re.sub(r"\s*\(([^)]*)\)", _strip_brand, name)
    name = re.sub(r"\s{2,}", " ", name).strip()
    return name or entry.name


def is_publicly_rankable(
    entry: CatalogEntry,
    profile: Optional[Profile] = None,
    sleep_estimate: Optional[SleepBurdenEstimate] = None,
    policy: Optional[PublicPolicy] = None,
) -> bool:
    """Whether an entry belongs in the public ranked frontier for this phenotype."""
    lane = public_recommendation_lane(entry, policy=policy)
    if lane == "personal_only":
        return False
    if entry.id in _active_public_policy(policy).excluded_reasons:
        return False
    if lane == "conditional_public" and not has_meaningful_public_condition_signal(
        entry,
        profile,
        sleep_estimate,
        policy=policy,
    ):
        return False
    return True


def public_rankability_reason(
    entry: CatalogEntry,
    profile: Optional[Profile] = None,
    sleep_estimate: Optional[SleepBurdenEstimate] = None,
    policy: Optional[PublicPolicy] = None,
) -> Optional[str]:
    """Explain why an item is excluded from the public ranked frontier."""
    if is_publicly_rankable(
        entry, profile=profile, sleep_estimate=sleep_estimate, policy=policy
    ):
        return None
    active_policy = _active_public_policy(policy)
    effective_item_policy = _effective_public_item_policy(entry, policy)
    lane = public_recommendation_lane(entry, policy=policy)
    if entry.id in active_policy.excluded_reasons:
        return active_policy.excluded_reasons[entry.id]
    if lane == "conditional_public" and not has_meaningful_public_condition_signal(
        entry,
        profile,
        sleep_estimate,
        policy=policy,
    ):
        spec = active_policy.condition_specs.get(effective_item_policy.public_condition)
        if spec is not None:
            return spec.hidden_reason
        return (
            "Hidden from the generic public frontier unless the current profile "
            "triggers a matching conditional lane."
        )
    if effective_item_policy.public_display_category_override == "service":
        return (
            "Hidden from the generic public frontier because high-friction services "
            "are not broad default public recommendations."
        )
    if entry.category.startswith("rx_"):
        return (
            "Hidden from the generic public frontier because this prescription belongs "
            "in a clinician-mediated or condition-specific module, not the generic public lane."
        )
    if entry.category in {"supplement_current", "supplement_bought"}:
        return (
            "Hidden from the generic public frontier because this is modeled as a "
            "personal current-stack item, not a broad public recommendation."
        )
    if entry.category == "supplement_candidate":
        return (
            "Hidden from the generic public frontier because this supplement is not yet "
            "curated as a broad public recommendation."
        )
    if entry.category.startswith("sleep_"):
        return (
            "Hidden from the generic public frontier because this sleep intervention only "
            "belongs in a condition-specific pathway."
        )
    return (
        "Unpriced in the public catalog because the current estimate depends on a "
        "bundle, sunk personal setup, or other non-portable pricing assumption."
    )


def build_public_policy_spec(
    catalog_entries: Optional[Mapping[str, CatalogEntry]] = None,
    policy: Optional[PublicPolicy] = None,
) -> dict[str, list[dict[str, object]]]:
    """Serialize the public gating policy so the UI can visualize it automatically."""
    entries = catalog_entries or CATALOG
    active_policy = _active_public_policy(policy)
    items: list[dict[str, object]] = []
    lane_to_item_ids: dict[str, list[str]] = {
        lane: [] for lane in active_policy.lane_specs
    }
    condition_to_item_ids: dict[str, list[str]] = {
        condition: [] for condition in active_policy.condition_specs
    }

    for item_id, entry in entries.items():
        item_policy = _effective_public_item_policy(entry, policy)
        lane = public_recommendation_lane(entry, policy=policy)
        condition = item_policy.public_condition
        display_category = public_display_category(entry, policy=policy)
        explicitly_excluded = item_id in active_policy.excluded_reasons

        items.append(
            {
                "id": item_id,
                "name": entry.name,
                "lane": lane,
                "condition": condition,
                "display_category": display_category,
                "explicitly_excluded": explicitly_excluded,
            }
        )
        lane_to_item_ids[lane].append(item_id)
        if condition is not None:
            condition_to_item_ids[condition].append(item_id)

    lanes = []
    for lane_id, meta in active_policy.lane_specs.items():
        item_ids = sorted(lane_to_item_ids[lane_id])
        condition_ids = sorted(
            {
                str(
                    _effective_public_item_policy(
                        entries[item_id], policy
                    ).public_condition
                )
                for item_id in item_ids
                if _effective_public_item_policy(
                    entries[item_id], policy
                ).public_condition
                is not None
            }
        )
        lanes.append(
            {
                "id": lane_id,
                "label": meta.label,
                "description": meta.description,
                "item_ids": item_ids,
                "item_count": len(item_ids),
                "condition_ids": condition_ids,
            }
        )

    conditions = []
    for condition_id, meta in active_policy.condition_specs.items():
        item_ids = sorted(condition_to_item_ids[condition_id])
        if not item_ids:
            continue
        conditions.append(
            {
                "id": condition_id,
                "label": meta.label,
                "description": meta.description,
                "item_ids": item_ids,
                "item_count": len(item_ids),
                "evaluation_kind": meta.evaluation_kind,
                "score_threshold": meta.profile_score_threshold,
                "thresholds": [
                    {
                        "signal": rule.signal,
                        "label": rule.label,
                        "threshold": rule.threshold,
                    }
                    for rule in meta.threshold_rules
                ],
                "score_rules": [
                    {
                        "field": rule.field,
                        "operator": rule.operator,
                        "label": rule.label,
                        "points": rule.points,
                    }
                    for rule in meta.profile_rules
                ],
            }
        )

    items.sort(
        key=lambda item: (
            str(item["lane"]),
            str(item["display_category"]),
            str(item["name"]),
        )
    )
    return {
        "lanes": lanes,
        "conditions": conditions,
        "items": items,
    }


def blank_entry(entry: CatalogEntry) -> CatalogEntry:
    """``entry`` with nothing left but what identifies it.

    For an item that can't be valued yet. It has no effect, no harm and no
    price, and it interacts with nothing. Every field not named here takes its
    empty default, so a field added to the record later is blank as well.
    """
    return CatalogEntry(
        id=entry.id,
        name=entry.name,
        category=entry.category,
        hr_observed=1.0,
        log_sd=entry.log_sd,
        conf_alpha=entry.conf_alpha,
        conf_beta=entry.conf_beta,
        annual_cost=0.0,
        has_direct_mortality_effect=False,
        exclusive_group=entry.exclusive_group,
        notes=entry.notes,
        sources=list(entry.sources),
        study_ids=list(entry.study_ids),
        evidence_quality=entry.evidence_quality,
        study_quality=entry.study_quality,
        public_lane=entry.public_lane,
        public_condition=entry.public_condition,
        public_display_category_override=entry.public_display_category_override,
        ground_up_only=entry.ground_up_only,
    )


CATALOG_EXERCISE_MODELS = ("measured", "legacy")


def get_catalog(
    categories: Optional[List[str]] = None,
    *,
    exercise_model: str = "measured",
    include_ground_up_only: bool = False,
) -> Dict[str, CatalogEntry]:
    """Get catalog entries, optionally filtered by category.

    ``exercise_model="legacy"`` swaps in the QoL-only exercise entries
    (``legacy_exercise_catalog_entries``); the default keeps the entries with
    sourced mortality legs. Entries marked ``ground_up_only`` (null generic
    shells valued only by a ground-up spec) are left out unless
    ``include_ground_up_only`` is set.
    """
    if exercise_model not in CATALOG_EXERCISE_MODELS:
        raise ValueError(
            f"exercise_model must be one of {CATALOG_EXERCISE_MODELS}, "
            f"got {exercise_model!r}"
        )
    entries = {
        item_id: entry
        for item_id, entry in CATALOG.items()
        if include_ground_up_only or not entry.ground_up_only
    }
    if exercise_model == "legacy":
        entries.update(legacy_exercise_catalog_entries())
    if categories is None:
        return entries
    return {k: v for k, v in entries.items() if v.category in categories}


def _sample_catalog_distribution(
    dist: Distribution,
    n_simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a catalog Distribution using the entry-local RNG."""
    return dist.sample(
        n_simulations,
        random_state=int(rng.integers(0, np.iinfo(np.uint32).max)),
    )


def _summarize_qaly_draws(draws: np.ndarray) -> Dict[str, float]:
    """Return expected QALY and day summaries for one uncertain component."""
    return {
        "mean_qaly": float(np.mean(draws)),
        "ci95_qaly_low": float(np.percentile(draws, 2.5)),
        "ci95_qaly_high": float(np.percentile(draws, 97.5)),
        "mean_days": float(np.mean(draws) * 365.25),
        "ci95_days_low": float(np.percentile(draws, 2.5) * 365.25),
        "ci95_days_high": float(np.percentile(draws, 97.5) * 365.25),
        "p_positive": float(np.mean(draws > 0)),
    }


def _simulate_qol_effect_draws(
    entry: CatalogEntry,
    *,
    qol_factor: float,
    evidence_multiplier: float,
    n_simulations: int,
    rng: np.random.Generator,
    residual_mode: ResidualMode = "evidence_rule",
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> tuple[np.ndarray, np.ndarray, float, List[Dict[str, Any]]]:
    """Sample named QoL components and preserve the legacy scalar component.

    Returns the raw draws, the guarded draws, the guarded mean of the gains
    alone, and the component summaries.
    """
    from .harm_annotations import catalog_negative_qol_guard
    from .qol_annotations import general_qol_evidence_for
    from .qol_evidence import stable_seed

    raw_qol_draws = np.zeros(n_simulations)
    qol_draws = np.zeros(n_simulations)
    component_summaries: List[Dict[str, Any]] = []

    # Calibrated per-claim guard replaces the flat evidence multiplier for
    # annotated positive claims (replacement, never stacked). Negative
    # (harm-side) components: under the default harm_guard a classified
    # unsourced claim takes the harm guard (the (1 - s) * theta a benefit of
    # its tier gets, floored) when its mean retains less than the legacy flat
    # multiplier (catalog_negative_qol_guard); otherwise, for sourced and
    # unclassified claims and under "benefits_only", the legacy flat
    # multiplier applies.
    residual = apply_sleep_residual_rule(
        entry.id,
        entry.qol_annual,
        residual_mode,
        sleep_component_relief=entry.sleep_component_relief,
    )
    general_evidence = general_qol_evidence_for(
        entry.id,
        residual_mode=residual_mode,
        sleep_component_relief=entry.sleep_component_relief,
    )

    negative_evidence = catalog_negative_qol_guard(
        entry.id, evidence_multiplier, harm_guard
    )

    def _guard(raw_component: np.ndarray, component_name: str) -> np.ndarray:
        mean_component = float(np.mean(raw_component))
        if mean_component < 0 and negative_evidence is not None:
            theta = negative_evidence.transport_prior.sample(
                n_simulations,
                stable_seed(entry.id, component_name, "transport"),
            )
            return raw_component * (1.0 - negative_evidence.shrinkage) * theta
        if general_evidence is None or mean_component <= 0:
            return raw_component * evidence_multiplier
        theta = general_evidence.transport_prior.sample(
            n_simulations,
            stable_seed(entry.id, component_name, "transport"),
        )
        return raw_component * (1.0 - general_evidence.shrinkage) * theta

    gain_qaly = 0.0
    for name, annual in (
        ("qol_annual", residual),
        ("qol_penalty_annual", -entry.qol_penalty_annual),
    ):
        if annual == 0:
            continue
        raw_component = np.full(n_simulations, annual * qol_factor)
        component = _guard(raw_component, name)
        raw_qol_draws += raw_component
        qol_draws += component
        gain_qaly += max(float(np.mean(component)), 0.0)

    for effect in entry.qol_effects:
        annual_draws = _sample_catalog_distribution(
            effect.annual_qaly,
            n_simulations,
            rng,
        )
        raw_component = annual_draws * qol_factor
        component = _guard(raw_component, effect.id)
        raw_qol_draws += raw_component
        qol_draws += component
        gain_qaly += max(float(np.mean(component)), 0.0)
        annual_summary = _summarize_qaly_draws(annual_draws * evidence_multiplier)
        lifetime_summary = _summarize_qaly_draws(component)
        component_summaries.append(
            {
                "id": effect.id,
                "label": effect.label,
                "description": effect.description,
                "source": effect.source,
                "annual_mean_qaly": annual_summary["mean_qaly"],
                "annual_ci95_qaly_low": annual_summary["ci95_qaly_low"],
                "annual_ci95_qaly_high": annual_summary["ci95_qaly_high"],
                "mean_qaly": lifetime_summary["mean_qaly"],
                "ci95_qaly_low": lifetime_summary["ci95_qaly_low"],
                "ci95_qaly_high": lifetime_summary["ci95_qaly_high"],
                "mean_days": lifetime_summary["mean_days"],
                "ci95_days_low": lifetime_summary["ci95_days_low"],
                "ci95_days_high": lifetime_summary["ci95_days_high"],
                "p_positive": lifetime_summary["p_positive"],
            }
        )

    return raw_qol_draws, qol_draws, gain_qaly, component_summaries


def _entry_qol_rng(
    entry_id: str,
    random_state: Optional[int],
) -> np.random.Generator:
    """Generator for one entry's QoL-effect draws, keyed by the entry's id.

    The stream depends only on ``random_state`` and the entry id, which enters
    through a sha256 digest (``stable_seed``) and so does not depend on
    ``PYTHONHASHSEED``. It never depends on the entry's position among the
    entries simulated alongside it, so an entry's row is the same whether it
    is simulated alone, in any subset of the catalog, or in any order.
    """
    from .qol_evidence import stable_seed

    return np.random.default_rng(
        np.random.SeedSequence(
            [
                int(random_state) if random_state is not None else 0,
                stable_seed(entry_id, "catalog_qol_effects"),
            ]
        )
    )


def simulate_catalog_entry(
    entry: CatalogEntry,
    profile,
    *,
    n_simulations: int = 50_000,
    random_state: int = 42,
    pub_bias_shrinkage: float = 0.30,
    horizon_years: float = 40,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    cost_discount_rate: float = DEFAULT_COST_DISCOUNT_RATE,
    wtp: float = 200_000,
    active_interaction_tags: Optional[List[str]] = None,
    sleep_estimate: Optional[SleepBurdenEstimate] = None,
    insurance: Optional[InsuranceContext] = None,
    intervention: Optional[Intervention] = None,
    annual_qol_override: Optional[float] = None,
    annual_cost_override: Optional[float] = None,
    residual_mode: ResidualMode = "evidence_rule",
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> tuple[Dict[str, Any], np.ndarray]:
    """Simulate one catalog entry and return its row and its total-QALY draws.

    This is the per-entry body of ``simulate_catalog``, and the decision
    analyzer calls it too, so a decision without overrides has the catalog
    row's effects exactly. The returned draws are the per-simulation total QALY
    change: the mortality-and-harm draws of the vectorized simulation plus the
    QoL-effect draws plus the (deterministic) sleep QoL. ``total_qaly`` is
    their mean, and ``p_benefit``, ``p_harm``, the 95% interval (``ci_low``,
    ``ci_high``, ``total_qaly_ci95``), the 80% ``net_qaly_ci`` and the expected
    upside and downside are all computed from the same draws.

    The optional overrides describe a changed version of the entry:

    - ``intervention`` replaces ``entry.to_intervention(...)``, for example
      with a different hazard ratio. Build it from ``to_intervention`` to keep
      the entry's harm model and interaction rules.
    - ``annual_qol_override`` replaces the entry's evidence-adjusted annual QoL
      effect. The QoL draws become the constant
      ``annual_qol_override * qol_factor`` and no evidence discount is taken
      on them.
    - ``annual_cost_override`` replaces the effective annual cost that prices
      ``total_cost``, ``cost_per_qaly`` and ``gross_value``. The entry's price
      fields (``annual_cost``, ``retail_annual_cost``) are reported unchanged.

    ``residual_mode`` selects the sleep-residual rule for the entry's scalar QoL
    component, as in ``simulate_catalog``.

    ``harm_guard`` selects how unsourced harms are treated, as in
    ``simulate_catalog``. A caller-supplied ``intervention`` carries its own
    harm model, so build it with ``to_intervention(harm_guard=...)`` in the
    same mode.
    """
    from .harm_annotations import item_harm_evidence_payload, validate_harm_guard
    from .simulate import (
        _triggered_interaction_rules,
        effective_qol_factor_for_years,
        simulate_qaly_profile_vectorized,
    )

    validate_harm_guard(harm_guard)

    qaly_discount_rate = validate_qaly_discount_rate(qaly_discount_rate)
    baseline_sleep_hazard_multiplier = sleep_baseline_mortality_multiplier(
        sleep_estimate
    )
    effect_multiplier = entry.profile_effect_multiplier(profile)
    evidence_multiplier = entry.evidence_effect_multiplier()
    effective_shrinkage = entry.effective_pub_bias_shrinkage(
        fallback=pub_bias_shrinkage
    )
    if intervention is None:
        intervention = entry.to_intervention(
            pub_bias_shrinkage, profile=profile, harm_guard=harm_guard
        )
    sleep_mortality_hr_multiplier = entry.sleep_mortality_hr_multiplier(sleep_estimate)
    sleep_mortality_relief_fraction = entry.sleep_mortality_relief_fraction(
        sleep_estimate
    )
    airway_effect_multiplier = entry.airway_effect_multiplier(sleep_estimate)
    r, base_qaly_draws = simulate_qaly_profile_vectorized(
        intervention,
        profile,
        n_simulations=n_simulations,
        discount_rate=qaly_discount_rate,
        cost_discount_rate=cost_discount_rate,
        active_interaction_tags=active_interaction_tags,
        baseline_hazard_multiplier=baseline_sleep_hazard_multiplier,
        global_intervention_hr_multiplier=sleep_mortality_hr_multiplier,
        random_state=random_state,
        return_qaly_gains=True,
    )
    hr_corrected = publication_bias_correct(
        entry.hr_observed,
        shrinkage=effective_shrinkage,
    )
    harm_qaly = r.expected_harm_qalys + r.expected_interaction_harm_qalys
    mort_qaly = r.mean - harm_qaly
    qol_years = min(float(entry.qol_years), float(horizon_years))
    qol_factor = effective_qol_factor_for_years(
        r.expected_qol_weights,
        qol_years,
        r.expected_qol_factor,
    )
    if annual_qol_override is None:
        (
            raw_qol_draws,
            qol_draws,
            qol_gain_qaly,
            qol_effect_summaries,
        ) = _simulate_qol_effect_draws(
            entry,
            qol_factor=qol_factor,
            evidence_multiplier=evidence_multiplier,
            n_simulations=n_simulations,
            rng=_entry_qol_rng(entry.id, random_state),
            residual_mode=residual_mode,
            harm_guard=harm_guard,
        )
    else:
        raw_qol_draws = np.full(n_simulations, float(annual_qol_override) * qol_factor)
        qol_draws = raw_qol_draws.copy()
        qol_gain_qaly = max(float(np.mean(qol_draws)), 0.0)
        qol_effect_summaries = []
    raw_qol_qaly = float(np.mean(raw_qol_draws))
    qol_qaly = float(np.mean(qol_draws))
    raw_sleep_qol_annual = entry.raw_sleep_qol_annual(sleep_estimate)
    sleep_qol_annual = entry.sleep_qol_annual(sleep_estimate)
    raw_sleep_qol_qaly = raw_sleep_qol_annual * qol_factor
    sleep_qol_qaly = sleep_qol_annual * qol_factor
    evidence_discount_qaly = (raw_qol_qaly - qol_qaly) + (
        raw_sleep_qol_qaly - sleep_qol_qaly
    )
    total_qaly_draws = base_qaly_draws + qol_draws + sleep_qol_qaly
    total_qaly = float(np.mean(total_qaly_draws))
    total_qaly_ci95 = (
        float(np.percentile(total_qaly_draws, 2.5)),
        float(np.percentile(total_qaly_draws, 97.5)),
    )
    # 80% interval (p10, p90) of the same total-QALY draws (mortality and
    # harms + QoL + sleep QoL) whose mean is total_qaly, so the interval and
    # the point estimate describe the same quantity. A percentile interval
    # need not contain the mean: a skewed draw distribution, such as a rare
    # large harm event, can put the mean outside it. Consumed by the frontend
    # as net_qaly_ci / net_days_ci.
    if total_qaly_draws is not None and len(total_qaly_draws) > 0:
        net_qaly_ci = [
            float(np.percentile(total_qaly_draws, 10)),
            float(np.percentile(total_qaly_draws, 90)),
        ]
    else:
        net_qaly_ci = [0.0, 0.0]
    # Survival-weighted discounted cost. An item sold only inside a product
    # (NR, ubiquinol, astaxanthin, etc.) shows its share of the product's
    # price here, for comparing items. No purchase costs that share: anything
    # that prices a choice (a decision, a stack, a portfolio step) charges the
    # whole product once, through ``shared_product`` (``bundles.purchase_cost``).
    effective_cost = (
        entry.effective_annual_cost(insurance)
        if annual_cost_override is None
        else float(annual_cost_override)
    )
    total_cost = effective_cost * r.expected_discounted_cost_factor
    product = entry.shared_product() if annual_cost_override is None else None
    shared_product = None
    if product is not None:
        product_cost = float(product.annual_cost)
        if insurance is not None:
            product_cost = insurance.patient_cost(product_cost, entry.access_profile)
        shared_product = {
            "name": product.name,
            "effective_annual_cost": product_cost,
            "total_cost": product_cost * r.expected_discounted_cost_factor,
        }
    cost_per_qaly = (
        total_cost / total_qaly if total_qaly > 0 and effective_cost > 0 else None
    )
    component_breakdown = {
        "mortality_qaly": mort_qaly,
        "direct_qol_qaly": qol_qaly,
        "sleep_qol_qaly": sleep_qol_qaly,
        "direct_harm_qaly": r.expected_harm_qalys,
        "interaction_harm_qaly": r.expected_interaction_harm_qalys,
        "evidence_discount_qaly": -evidence_discount_qaly,
    }
    top_positive_component = max(
        (
            ("mortality_qaly", mort_qaly),
            ("direct_qol_qaly", qol_qaly),
            ("sleep_qol_qaly", sleep_qol_qaly),
        ),
        key=lambda item: item[1],
    )[0]
    top_negative_component = min(
        (
            ("direct_harm_qaly", r.expected_harm_qalys),
            ("interaction_harm_qaly", r.expected_interaction_harm_qalys),
            ("evidence_discount_qaly", -evidence_discount_qaly),
        ),
        key=lambda item: item[1],
    )[0]

    row = {
        "id": entry.id,
        "name": entry.name,
        "category": entry.category,
        "hr_observed": entry.hr_observed,
        # hr_corrected = publication-bias-only HR (what the literature
        # "actually shows" after naive bias correction). Kept for back-compat.
        "hr_corrected": hr_corrected,
        # hr_posterior* = HR the simulator actually applies after pub bias
        # PLUS Bayesian confounding + profile transport + evidence shrinkage.
        # This is the column a reader should compare items on.
        "hr_posterior_mean": r.posterior_hr_mean,
        "hr_posterior_median": r.posterior_hr_median,
        "hr_posterior_ci95": r.posterior_hr_ci95,
        "pub_bias_shrinkage": effective_shrinkage,
        "study_quality": entry.study_quality,
        "profile_effect_multiplier": effect_multiplier,
        "evidence_quality": entry.evidence_quality,
        "evidence_effect_multiplier": evidence_multiplier,
        "baseline_sleep_hazard_multiplier": baseline_sleep_hazard_multiplier,
        "airway_effect_multiplier": airway_effect_multiplier,
        "sleep_mortality_relief_fraction": sleep_mortality_relief_fraction,
        "sleep_mortality_hr_multiplier": sleep_mortality_hr_multiplier,
        "mort_qaly": mort_qaly,
        "harm_qaly": harm_qaly,
        "direct_harm_qaly": r.expected_harm_qalys,
        "interaction_harm_qaly": r.expected_interaction_harm_qalys,
        "raw_qol_qaly": raw_qol_qaly,
        "qol_qaly": qol_qaly,
        "residual_mode": residual_mode,
        "harm_guard": harm_guard,
        "harm_evidence": item_harm_evidence_payload(
            entry.id,
            entry.harm_effects,
            _triggered_interaction_rules(intervention, active_interaction_tags),
            negative_qol_claimed=(
                annual_qol_override is None
                and any(part < 0 for part in entry._qol_annual_parts(residual_mode))
            ),
            harm_guard=harm_guard,
            negative_qol_legacy_multiplier=evidence_multiplier,
        ),
        "qol_effects": qol_effect_summaries,
        "qol_years": qol_years,
        "raw_sleep_qol_annual": raw_sleep_qol_annual,
        "sleep_qol_annual": sleep_qol_annual,
        "raw_sleep_qol_qaly": raw_sleep_qol_qaly,
        "sleep_qol_qaly": sleep_qol_qaly,
        "evidence_discount_qaly": evidence_discount_qaly,
        "component_breakdown": component_breakdown,
        # What overlap with other items can shrink: the gains alone. Harms
        # and negative quality of life stay whole in ``total_qaly``.
        "benefit_qaly": (
            max(mort_qaly, 0.0) + qol_gain_qaly + max(sleep_qol_qaly, 0.0)
        ),
        "top_positive_component": top_positive_component,
        "top_negative_component": top_negative_component,
        "total_qaly": total_qaly,
        "days": total_qaly * 365.25,
        "total_qaly_ci95": total_qaly_ci95,
        "net_qaly_ci": net_qaly_ci,
        "ci_low": total_qaly_ci95[0] * 365.25,
        "ci_high": total_qaly_ci95[1] * 365.25,
        # Median QALY of the mortality arm — convexity-invariant
        # diagnostic. Do NOT substitute for total_qaly in ICER / net-
        # monetary-benefit calculations; CEA arithmetic requires expected
        # values, not medians. Median can hide discrete large-loss harm
        # draws and reorder the frontier vs. the mean. Surface this
        # alongside total_qaly to spot cases where the mean has material
        # Jensen-on-survival bias or heavy-tail harm exposure.
        "mortality_qaly_median": float(r.median),
        "mortality_qaly_mean": float(r.mean),
        "p_benefit": float(np.mean(total_qaly_draws > 0)),
        "p_harm": float(np.mean(total_qaly_draws < 0)),
        "expected_upside_days": float(
            np.mean(np.clip(total_qaly_draws, 0, None)) * 365.25
        ),
        "expected_downside_days": float(
            np.mean(np.clip(total_qaly_draws, None, 0)) * 365.25
        ),
        # Patient-facing price. Downstream reports read this field, so
        # insurance has to be applied here too or it never reaches the
        # published tables. A no-op when ``insurance`` is None.
        "annual_cost": (
            entry.annual_cost
            if insurance is None
            else insurance.patient_cost(entry.annual_cost, entry.access_profile)
        ),
        "retail_annual_cost": entry.annual_cost,
        "effective_annual_cost": effective_cost,
        "bundle_cost_share": entry.bundle_cost_share,
        "bundle_id": entry.bundle_id,
        "shared_product": shared_product,
        "total_cost": total_cost,
        "cost_per_qaly": cost_per_qaly,
        "expected_discounted_cost_factor": r.expected_discounted_cost_factor,
        "gross_value": total_qaly * wtp - total_cost,
    }
    return row, total_qaly_draws


def simulate_catalog(
    profile,
    n_simulations: int = 50_000,
    random_state: int = 42,
    pub_bias_shrinkage: float = 0.30,
    horizon_years: float = 40,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    cost_discount_rate: float = DEFAULT_COST_DISCOUNT_RATE,
    wtp: float = 200_000,
    categories: Optional[List[str]] = None,
    catalog_entries: Optional[Dict[str, CatalogEntry]] = None,
    active_interaction_tags: Optional[List[str]] = None,
    sleep_estimate: Optional[SleepBurdenEstimate] = None,
    insurance: Optional[InsuranceContext] = None,
    residual_mode: ResidualMode = "evidence_rule",
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> List[Dict]:
    """
    Simulate all catalog entries and return sorted results.

    Returns list of dicts with: id, name, category, hr_observed, hr_corrected,
    total_qaly, days, p_benefit, annual_cost, gross_value, cost_per_qaly.
    Rows are sorted by gross_value descending, exact ties by id. Each row comes
    from ``simulate_catalog_entry`` and depends only on its own entry and the
    arguments here, not on which other entries are simulated or their order.

    Costs and QALYs use the shared reference-case discount defaults unless
    explicitly overridden for sensitivity analysis.

    ``residual_mode="authored"`` restores duplicate sleep residuals for
    sensitivity analysis; the default uses the shared bedtime evidence rule.

    ``harm_guard="symmetric_floor"`` (default) shrinks unsourced harms (direct
    harms, interaction rules, negative QoL claims) with the same evidence
    machinery benefits get, but never below the mildest tier; ``"symmetric"``
    drops that floor; ``"benefits_only"`` reproduces the earlier
    behaviour, where only benefits were shrunk.

    ``insurance`` prices coverable items (prescriptions, DME, specialist
    devices) at expected out-of-pocket rather than cash retail. Omitting it
    leaves every price at retail, which understates the relative value of
    anything a payer would have covered.
    """
    qaly_discount_rate = validate_qaly_discount_rate(qaly_discount_rate)

    if catalog_entries is not None:
        entries = catalog_entries
        if categories is not None:
            entries = {k: v for k, v in entries.items() if v.category in categories}
    else:
        entries = get_catalog(categories)

    results = [
        simulate_catalog_entry(
            entry,
            profile,
            n_simulations=n_simulations,
            random_state=random_state,
            pub_bias_shrinkage=pub_bias_shrinkage,
            horizon_years=horizon_years,
            qaly_discount_rate=qaly_discount_rate,
            cost_discount_rate=cost_discount_rate,
            wtp=wtp,
            active_interaction_tags=active_interaction_tags,
            sleep_estimate=sleep_estimate,
            insurance=insurance,
            residual_mode=residual_mode,
            harm_guard=harm_guard,
        )[0]
        for entry in entries.values()
    ]
    results.sort(key=lambda row: (-row["gross_value"], row["id"]))
    return results
