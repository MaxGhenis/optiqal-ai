"""
Intervention Definition Module

Reads the packaged YAML intervention definitions under
``optiqal/data/interventions/``.
"""

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import yaml

from .confounding import (
    INTERVENTION_PRIORS,
    ConfoundingPrior,
    get_confounding_prior,
)

#: Directory holding the shipped intervention YAMLs. They live inside the
#: package so the engine, its tests, and the deployed model service all read
#: one copy.
INTERVENTIONS_DIR = Path(__file__).resolve().parent / "data" / "interventions"


def packaged_intervention_path(intervention_id: str) -> Path:
    """Return the packaged YAML path for ``intervention_id``."""
    return INTERVENTIONS_DIR / f"{intervention_id}.yaml"


def _copy_confounding_prior(prior: ConfoundingPrior) -> ConfoundingPrior:
    """Return a per-intervention prior without sharing mutable registry state."""
    return ConfoundingPrior(
        alpha=prior.alpha,
        beta=prior.beta,
        rationale=prior.rationale,
        calibration_sources=list(prior.calibration_sources),
    )


@dataclass
class Distribution:
    """Statistical distribution for uncertain parameters.

    For ``lognormal``, two parameterizations are supported:

    1. Raw: ``params={"log_mean": ..., "log_sd": ...}`` — stores parameters
       literally; ``sample()`` returns ``exp(Normal(log_mean, log_sd))``.
       In this mode the *median* of the sampled HR equals ``exp(log_mean)``
       and the *mean* is ``exp(log_mean + log_sd**2 / 2)``.
    2. HR-centered: ``params={"hr": h, "log_sd": s}`` — the safer option
       for catalog construction. Guarantees ``E[HR] == h`` by internally
       setting ``log_mean = log(h) - s**2 / 2``. This matches the CEA
       literature convention where reported point estimates are mean HRs.

    When both ``hr`` and ``log_mean`` are provided, ``hr`` takes precedence
    (the mean-centered form is always unambiguous). The raw form is kept so
    existing YAML files and direct ``log_mean`` callers aren't silently
    re-interpreted.

    A ``beta`` with a ``scale`` is that many times a beta, for a part of a loss. Only
    ``scale_distribution`` makes one.
    """

    type: Literal["point", "normal", "lognormal", "beta", "uniform"]
    params: Dict[str, float]

    @classmethod
    def from_dict(cls, data: Union[str, dict]) -> "Distribution":
        """Parse from YAML format (object or shorthand string)."""
        if isinstance(data, str):
            return cls._parse_shorthand(data)

        dist_type = data["type"]
        params = {}

        if dist_type == "point":
            params["value"] = data["value"]
        elif dist_type == "normal":
            params["mean"] = data["mean"]
            params["sd"] = data["sd"]
        elif dist_type == "lognormal":
            # hr-centered takes precedence when both are provided.
            if "hr" in data:
                params["hr"] = data["hr"]
            elif "log_mean" in data or "logMean" in data:
                params["log_mean"] = data.get("log_mean", data.get("logMean"))
            params["log_sd"] = data.get("log_sd", data.get("logSd"))
        elif dist_type == "beta":
            if "scale" in data:
                raise ValueError("A beta in a file has no scale: it runs from 0 to 1")
            params["alpha"] = data["alpha"]
            params["beta"] = data["beta"]
        elif dist_type == "uniform":
            params["min"] = data["min"]
            params["max"] = data["max"]

        return cls(type=dist_type, params=params)

    @classmethod
    def _parse_shorthand(cls, s: str) -> "Distribution":
        """Parse shorthand like 'Normal(-4, 2)' or 'LogNormal(-0.18, 0.08)'."""
        import re

        match = re.match(r"(\w+)\(([^)]+)\)", s)
        if not match:
            raise ValueError(f"Invalid distribution shorthand: {s}")

        dist_type = match.group(1).lower()
        args = [float(x.strip()) for x in match.group(2).split(",")]
        if len(args) != (1 if dist_type == "point" else 2):
            raise ValueError(f"Wrong number of values in distribution shorthand: {s}")

        if dist_type == "normal":
            return cls(type="normal", params={"mean": args[0], "sd": args[1]})
        elif dist_type == "lognormal":
            return cls(
                type="lognormal", params={"log_mean": args[0], "log_sd": args[1]}
            )
        elif dist_type == "beta":
            return cls(type="beta", params={"alpha": args[0], "beta": args[1]})
        elif dist_type == "uniform":
            return cls(type="uniform", params={"min": args[0], "max": args[1]})
        elif dist_type == "point":
            return cls(type="point", params={"value": args[0]})
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

    def _lognormal_params(self) -> tuple[float, float]:
        """Resolve (log_mean, log_sd) for a lognormal Distribution.

        Handles both parameterizations: raw ``log_mean`` or hr-centered.
        """
        log_sd = float(self.params["log_sd"])
        if "hr" in self.params:
            hr = float(self.params["hr"])
            if hr <= 0:
                raise ValueError(f"hr must be positive, got {hr}")
            log_mean = float(np.log(hr) - (log_sd**2) / 2.0)
        else:
            log_mean = float(self.params["log_mean"])
        return log_mean, log_sd

    def sample(
        self,
        n: int = 1,
        random_state: Optional[Union[int, np.random.Generator]] = None,
    ) -> np.ndarray:
        """Sample from the distribution."""
        rng = np.random.default_rng(random_state)

        if self.type == "point":
            return np.full(n, self.params["value"])
        elif self.type == "normal":
            return rng.normal(self.params["mean"], self.params["sd"], size=n)
        elif self.type == "lognormal":
            log_mean, log_sd = self._lognormal_params()
            return np.exp(rng.normal(log_mean, log_sd, size=n))
        elif self.type == "beta":
            draws = rng.beta(self.params["alpha"], self.params["beta"], size=n)
            return draws * self.params.get("scale", 1.0)
        elif self.type == "uniform":
            return rng.uniform(self.params["min"], self.params["max"], size=n)

    @property
    def mean(self) -> float:
        """Expected value of the distribution.

        For hr-centered lognormals this returns ``hr`` exactly (not the
        distributional mean derived from ``log_mean + log_sd**2 / 2``). That
        is the same value either way because mean-centering constructs
        ``log_mean = log(hr) - log_sd**2 / 2``, but the short-circuit avoids
        floating-point drift.
        """
        if self.type == "point":
            return self.params["value"]
        elif self.type == "normal":
            return self.params["mean"]
        elif self.type == "lognormal":
            if "hr" in self.params:
                return float(self.params["hr"])
            mu, sigma = float(self.params["log_mean"]), float(self.params["log_sd"])
            return float(np.exp(mu + sigma**2 / 2))
        elif self.type == "beta":
            a, b = self.params["alpha"], self.params["beta"]
            return a / (a + b) * self.params.get("scale", 1.0)
        elif self.type == "uniform":
            return (self.params["min"] + self.params["max"]) / 2


def immutable_draws(draws: np.ndarray) -> np.ndarray:
    """A copy that nobody can write to, or make writable again.

    Its shape and type can still be set. So who keeps one gives others a view of it.
    """
    draws = np.asarray(draws)
    return np.frombuffer(draws.tobytes(), dtype=draws.dtype)


class PairedDraws:
    """A quantity given by its draws, which stay paired with others of the same inputs.

    It stands in for a ``Distribution``. A sample is the draws as they are, so it needs
    as many simulations as there are draws. It keeps their bytes, and everybody gets an
    array of his own over them. So nobody can change what the next one gets.
    """

    type: Literal["paired"] = "paired"

    def __init__(self, draws: np.ndarray) -> None:
        self._bytes = np.asarray(draws, dtype=float).tobytes()

    @property
    def draws(self) -> np.ndarray:
        return np.frombuffer(self._bytes, dtype=float)

    def sample(
        self,
        n: int = 1,
        random_state: Optional[Union[int, np.random.Generator]] = None,
    ) -> np.ndarray:
        draws = self.draws
        if n != len(draws):
            raise ValueError(f"{len(draws)} paired draws can't give {n} samples")
        return draws

    @property
    def mean(self) -> float:
        return float(np.mean(self.draws))


@dataclass
class MechanismEffect:
    """Effect on a biological mechanism."""

    mechanism: str
    effect_size: Distribution
    direction: Literal["increase", "decrease"]
    units: Optional[str] = None
    evidence: Literal["strong", "moderate", "weak"] = "moderate"
    source: Optional[str] = None


@dataclass
class MortalityEffect:
    """Mortality effect of an intervention.

    The timing fields shape how much of the hazard-ratio effect applies at each
    time ``tau`` (years since starting): none before ``onset_delay``, a linear
    ramp to the full effect over the following ``ramp_up`` years, and, when
    ``decay_rate`` is positive, an exponential fade ``exp(-decay_rate * (tau -
    onset_delay))`` measured from onset. The simulator integrates this fraction
    over each model year (see ``simulate.mortality_effect_fraction``). All three
    default to 0, i.e. the full effect from the first day, so only declared
    timing changes results.

    ``carry_over`` is for a study of clearly different people or of another dose: the
    share of its log ratio that holds here. One draw of it per simulation multiplies the
    log ratio, beside the causal share of ``Intervention.confounding_prior``.

    ``applies_to`` says which deaths the ratio is for. ``"all_cause"`` multiplies the
    whole death rate. ``"vascular"`` multiplies the part of it that heart disease and
    stroke cause (``lifecycle.get_vascular_share``) and leaves the rest as it is. Code
    that knows only all-cause ratios calls ``Intervention.require_all_cause`` first.
    """

    hazard_ratio: Union[Distribution, PairedDraws]
    onset_delay: float = 0
    ramp_up: float = 0
    decay_rate: float = 0
    applies_to: Literal["all_cause", "vascular"] = "all_cause"
    carry_over: Optional[Distribution] = None
    # Items with the same group have one effect on deaths between them, each measured
    # against none of them. A stack counts it once (``shared_part_holders``).
    group: Optional[str] = None

    def __post_init__(self) -> None:
        if self.applies_to not in ("all_cause", "vascular"):
            raise ValueError(
                f"applies_to must be all_cause or vascular, got {self.applies_to!r}"
            )
        for name in ("onset_delay", "ramp_up", "decay_rate"):
            setattr(self, name, validate_effect_timing(name, getattr(self, name)))


def validate_effect_timing(name: str, value: Any) -> float:
    """Return a mortality timing parameter as a finite, nonnegative float."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return number


@dataclass
class HeartAttackEffect:
    """Fewer or more non-fatal heart attacks while an intervention is active.

    A ratio below 1 is a gain. The yearly rate without the intervention follows the
    person's rate of vascular death (``lifecycle.nonfatal_heart_attack_rate``).
    ``low_risk_ratio`` counts in years when that death rate is at most
    ``lifecycle.LOW_VASCULAR_DEATH_RATE``, and ``higher_risk_ratio`` in the others. From
    the heart attack on, every year of life loses ``annual_qaly_loss``. The effect is
    there as long as the intervention is active, whatever timing its mortality effect
    declares.
    """

    low_risk_ratio: Union[Distribution, PairedDraws]
    higher_risk_ratio: Union[Distribution, PairedDraws]
    annual_qaly_loss: Distribution


@dataclass(frozen=True)
class AgeBandedIncidence:
    """Annual baseline incidence (events per person-year) by sex and age band.

    ``male`` and ``female`` are ``((lower_age, rate), ...)`` with ascending
    lower ages; a band runs from its lower age up to the next band's. Ages
    below the first band take the first band's rate.
    """

    male: tuple
    female: tuple
    source: str

    def __post_init__(self) -> None:
        for sex in ("male", "female"):
            bands = getattr(self, sex)
            if not bands:
                raise ValueError(f"{sex} incidence bands must be nonempty")
            lowers = [float(lower) for lower, _ in bands]
            if lowers != sorted(lowers) or len(set(lowers)) != len(lowers):
                raise ValueError(f"{sex} incidence bands must ascend by age")
            if any(not 0 <= float(rate) <= 1 for _, rate in bands):
                raise ValueError(f"{sex} incidence rates must be in [0, 1]")

    def rates(self, ages: Any, sex: str) -> np.ndarray:
        """Baseline annual incidence at each age for ``sex``."""
        if sex not in ("male", "female"):
            raise ValueError(f"Unknown sex {sex!r}")
        bands = getattr(self, sex)
        lowers = np.array([float(lower) for lower, _ in bands])
        values = np.array([float(rate) for _, rate in bands])
        index = np.searchsorted(lowers, np.asarray(ages, dtype=float), side="right")
        return values[np.clip(index - 1, 0, len(values) - 1)]


@dataclass
class HarmEffect:
    """Direct harm from an intervention while active.

    An incident-condition harm sets ``baseline_incidence``, ``relative_risk``
    and ``chronic_annual_qaly_loss`` together: in each exposed year
    ``relative_risk`` multiplies the yearly onset chance (the baseline
    incidence at that age and sex) of a person still free of the condition,
    so the excess is the baseline incidence times ``relative_risk - 1``;
    people who develop it anyway at the baseline rate gain no excess case.
    After onset the condition costs
    ``chronic_annual_qaly_loss`` in every remaining year of life, whether or
    not the intervention continues. Onset does not change survival. See
    ``simulate.expected_incident_condition_loss``.

    ``only_when_starting`` is for a harm that a person meets once, in the first year
    of taking the item. Its event has one chance, in that year, however long the item
    is taken. A person who already takes the item isn't charged for it. That assumes
    that they have taken it for a while and don't have the harm. For one who started
    lately, or has the harm now, the item's value is too high.

    ``incidence_multiplier`` is the uncertainty of the baseline incidence: one draw
    multiplies it at every age.
    """

    id: str
    description: Optional[str] = None
    annual_qaly_loss: Optional[Distribution] = None
    event_probability: Optional[Distribution] = None
    event_qaly_loss: Optional[Distribution] = None
    max_events: int = 1
    source: Optional[str] = None
    baseline_incidence: Optional[AgeBandedIncidence] = None
    relative_risk: Optional[Distribution] = None
    chronic_annual_qaly_loss: Optional[Distribution] = None
    # Incident-condition harms with the same group are dose bands of one
    # exposure: a stack takes the highest band, not the sum
    # (``shared_part_holders``).
    dose_band_group: Optional[str] = None
    only_when_starting: bool = False
    # Set by the harm guard where the losses are a guess: the name of its random
    # numbers. Then only the mean of each loss counts, and
    # ``harm_annotations.guess_multipliers`` gives the spread.
    guess: Optional[str] = None
    incidence_multiplier: Optional[Distribution] = None
    # Set by a combination (``combination.simulate_combined_qaly``): for how many years
    # this harm is charged, or None for as long as the item is taken.
    charged_years: Optional[float] = None

    def __post_init__(self) -> None:
        incident_fields = (
            self.baseline_incidence,
            self.relative_risk,
            self.chronic_annual_qaly_loss,
        )
        if any(value is not None for value in incident_fields) and any(
            value is None for value in incident_fields
        ):
            raise ValueError(
                f"Harm {self.id}: baseline_incidence, relative_risk and "
                "chronic_annual_qaly_loss must be set together"
            )
        if self.incidence_multiplier is not None and self.relative_risk is None:
            raise ValueError(
                f"Harm {self.id}: incidence_multiplier needs an incident-condition harm"
            )
        if self.dose_band_group is not None and self.relative_risk is None:
            raise ValueError(
                f"Harm {self.id}: dose_band_group needs an incident-condition harm"
            )
        if self.only_when_starting and (
            self.event_probability is None
            or self.event_qaly_loss is None
            or self.annual_qaly_loss is not None
            or self.relative_risk is not None
        ):
            raise ValueError(
                f"Harm {self.id}: only_when_starting is for an event, with a "
                "probability and a loss and nothing else"
            )


@dataclass
class InteractionRule:
    """Stack-aware harm penalty triggered by overlapping intervention tags."""

    id: str
    requires_tags: List[str]
    minimum_matches: Optional[int] = None
    allocation: Literal["per_item", "split_across_matches"] = "per_item"
    description: Optional[str] = None
    annual_qaly_loss: Optional[Distribution] = None
    event_probability: Optional[Distribution] = None
    event_qaly_loss: Optional[Distribution] = None
    max_events: int = 1
    source: Optional[str] = None
    # As on ``HarmEffect``.
    guess: Optional[str] = None
    charged_years: Optional[float] = None

    def matches(self, tag_counts: Mapping[str, int]) -> int:
        """How many of these tags count toward the rule."""
        return sum(tag_counts.get(tag, 0) for tag in self.requires_tags)

    def is_set_off_by(self, tag_counts: Mapping[str, int]) -> bool:
        """Whether these tags, counted over everything taken, trigger the rule."""
        threshold = self.minimum_matches or len(self.requires_tags)
        return self.matches(tag_counts) >= threshold and all(
            tag_counts.get(tag, 0) > 0 for tag in self.requires_tags
        )


def scale_distribution(
    distribution: Optional[Distribution],
    factor: float,
) -> Optional[Distribution]:
    """The distribution of ``factor`` times the value, for a loss."""
    if distribution is None or factor == 1.0:
        return distribution
    params = dict(distribution.params)
    if distribution.type == "point":
        params["value"] *= factor
    elif distribution.type == "normal":
        params["mean"] *= factor
        params["sd"] *= abs(factor)
    elif distribution.type == "uniform":
        low = params["min"] * factor
        high = params["max"] * factor
        params["min"], params["max"] = min(low, high), max(low, high)
    elif distribution.type == "beta":
        params["scale"] = params.get("scale", 1.0) * factor
    elif distribution.type == "lognormal" and factor > 0:
        if "hr" in params:
            params["hr"] *= factor
        else:
            params["log_mean"] += math.log(factor)
    else:
        raise ValueError(f"Cannot scale {distribution.type} distribution by {factor}")
    return Distribution(type=distribution.type, params=params)


def allocate_interaction_rule(
    rule: InteractionRule,
    *,
    share: float,
) -> InteractionRule:
    """What an item with this share of a rule's tags bears of a shared rule.

    It bears that share of the losses. An event's chance stays whole: when it can happen
    only so often, parts of the chance don't add up to it.
    """
    if rule.allocation != "split_across_matches":
        return rule
    return replace(
        rule,
        annual_qaly_loss=scale_distribution(rule.annual_qaly_loss, share),
        event_qaly_loss=scale_distribution(rule.event_qaly_loss, share),
    )


def item_interaction_rules(
    rules: Iterable[InteractionRule],
    item_tags: Iterable[str],
    other_tags: Optional[Iterable[str]] = None,
) -> List[InteractionRule]:
    """One item's share of each rule it helps to set off beside ``other_tags``.

    An item helps when it has a tag that the rule counts. It then takes a share,
    as large as its part of the tags that count, even where the other tags are enough
    without it. A rule that counts none of its tags is not its harm, even if the item
    carries the rule.
    """
    item_counts = Counter(item_tags)
    counts = item_counts + Counter(other_tags or [])
    return [
        allocate_interaction_rule(
            rule, share=rule.matches(item_counts) / rule.matches(counts)
        )
        for rule in rules
        if rule.matches(item_counts) > 0 and rule.is_set_off_by(counts)
    ]


def rule_active_years(
    rule: InteractionRule,
    members: Iterable[Tuple[Optional[float], Iterable[str]]],
    outside: Optional[Mapping[str, int]] = None,
) -> Optional[float]:
    """How long the members keep a rule set off, or None for life.

    ``members`` are the years for which each one is taken (None for life) and its tags.
    ``outside`` counts tags from outside the stack: they last as long as the members do.
    """
    stops = [
        (np.inf if years is None else float(years), list(tags))
        for years, tags in members
    ]
    for stop in sorted({years for years, _ in stops}, reverse=True):
        counts = Counter(outside or {})
        for years, tags in stops:
            if years >= stop:
                counts.update(tags)
        if rule.is_set_off_by(counts):
            return None if stop == np.inf else stop
    return 0.0


# An item, the group, the relative risk of its dose, and the years for which it's taken.
SharedPart = Tuple[str, str, float, Optional[float]]


def shared_parts(
    item_id: str,
    harms: Iterable[HarmEffect],
    deaths_group: Optional[str],
    years: Optional[float],
) -> List[SharedPart]:
    """An item's dose bands and its effect on deaths, as far as others may share them."""
    parts = [
        (item_id, harm.dose_band_group, harm.relative_risk.mean, years)
        for harm in harms
        if harm.dose_band_group is not None
    ]
    if deaths_group is not None:
        # The items of a group have one ratio, so none of them comes first by it.
        parts.append((item_id, deaths_group, 1.0, years))
    return parts


def shared_part_holders(parts: Iterable[SharedPart]) -> Dict[str, str]:
    """By group, the one item whose part a stack counts. The others' add nothing.

    A group is one exposure (``HarmEffect.dose_band_group``) or one effect on deaths
    (``MortalityEffect.group``). The highest relative risk counts, and among equals the
    first id. The items of a group have to be taken for the same years: no item in the
    catalog needs what one of them would still bring after another has stopped.
    """
    groups: Dict[str, List[SharedPart]] = {}
    for part in parts:
        groups.setdefault(part[1], []).append(part)
    for group, held in groups.items():
        if len({years for *_, years in held}) > 1:
            raise ValueError(
                f"{', '.join(sorted(part[0] for part in held))} share {group}, so they "
                "have to be taken for the same years"
            )
    return {
        group: min(held, key=lambda part: (-part[2], part[0]))[0]
        for group, held in groups.items()
    }


@dataclass
class InterventionLineage:
    """Study- and prior-level provenance for an intervention estimate."""

    estimand: str
    model_version: Optional[str] = None
    study_ids: List[str] = field(default_factory=list)
    studies: List[Dict[str, Any]] = field(default_factory=list)
    parameter_lineage: List[Dict[str, Any]] = field(default_factory=list)
    prior_lineage: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class Intervention:
    """
    Complete intervention specification.

    Can be loaded from YAML files (shared format with TypeScript).
    """

    id: str
    name: str
    category: Literal[
        "exercise", "diet", "sleep", "stress", "substance", "medical", "social", "other"
    ]
    description: Optional[str] = None
    keywords: List[str] = field(default_factory=list)

    # Effects
    mechanisms: List[MechanismEffect] = field(default_factory=list)
    mortality: Optional[MortalityEffect] = None
    harm_model: List[HarmEffect] = field(default_factory=list)
    interaction_tags: List[str] = field(default_factory=list)
    interaction_rules: List[InteractionRule] = field(default_factory=list)

    # Evidence
    evidence_quality: Literal["high", "moderate", "low", "very-low"] = "moderate"
    primary_study_type: Optional[str] = None
    sources: List[Dict[str, Any]] = field(default_factory=list)

    # Confounding
    confounding_prior: Optional[ConfoundingPrior] = None

    # Caveats
    caveats: List[str] = field(default_factory=list)

    # Provenance
    lineage: Optional[InterventionLineage] = None

    # Fewer or more non-fatal heart attacks, beside the effect on deaths.
    heart_attacks: Optional[HeartAttackEffect] = None

    # For how many years it's taken, from now. None: for life. Its effect on deaths and the
    # risk of its harms end then. An illness that it caused goes on.
    taken_years: Optional[float] = None

    def __post_init__(self) -> None:
        groups = [harm.dose_band_group for harm in self.harm_model]
        if any(group and groups.count(group) > 1 for group in groups):
            raise ValueError(f"{self.id}: one item holds one dose of an exposure")

    def shared_parts(self) -> List[SharedPart]:
        """What it may share with other items (``shared_part_holders``)."""
        return shared_parts(
            self.id,
            self.harm_model,
            None if self.mortality is None else self.mortality.group,
            self.taken_years,
        )

    def require_all_cause(self, reader: str) -> None:
        """Stop ``reader``, which takes a hazard ratio for every death, if this isn't one.

        It would read a ratio for vascular deaths as one for all deaths, and leave out
        non-fatal heart attacks.
        """
        if self.heart_attacks is not None or (
            self.mortality is not None and self.mortality.applies_to != "all_cause"
        ):
            raise ValueError(
                f"{self.id}: {reader} knows only effects on all-cause mortality, and "
                "this one is on vascular deaths or heart attacks"
            )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Intervention":
        """Load intervention from a YAML file path.

        Shipped definitions live in :data:`INTERVENTIONS_DIR`, e.g.
        ``Intervention.from_yaml(packaged_intervention_path("walking_30min_daily"))``.
        """
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)

        return cls._from_dict(data)

    @classmethod
    def packaged(cls, intervention_id: str) -> "Intervention":
        """Load a shipped intervention by id from :data:`INTERVENTIONS_DIR`."""
        return cls.from_yaml(packaged_intervention_path(intervention_id))

    @classmethod
    def from_yaml_string(cls, yaml_str: str) -> "Intervention":
        """Load intervention from YAML string."""
        data = yaml.safe_load(yaml_str)
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict) -> "Intervention":
        """Parse from dictionary."""
        # Parse mechanisms
        mechanisms = []
        if "mechanisms" in data:
            for mech_name, mech_data in data["mechanisms"].items():
                mechanisms.append(
                    MechanismEffect(
                        mechanism=mech_name,
                        effect_size=Distribution.from_dict(mech_data["effect"]),
                        direction=mech_data["direction"],
                        units=mech_data.get("units"),
                        evidence=mech_data.get("evidence", "moderate"),
                        source=mech_data.get("source"),
                    )
                )

        # Parse mortality
        mortality = None
        if "mortality" in data:
            mort = data["mortality"]
            # Undeclared timing means the full effect from the start, the same
            # default MortalityEffect uses, so only declared timing moves results.
            mortality = MortalityEffect(
                hazard_ratio=Distribution.from_dict(mort["hazard_ratio"]),
                onset_delay=mort.get("onset_delay", 0),
                ramp_up=mort.get("ramp_up", 0),
                decay_rate=mort.get("decay_rate", 0),
                applies_to=mort.get("applies_to", "all_cause"),
            )

        harm_model = []
        if "harm_model" in data:
            for harm_data in data["harm_model"]:
                harm_model.append(
                    HarmEffect(
                        id=harm_data["id"],
                        description=harm_data.get("description"),
                        annual_qaly_loss=(
                            Distribution.from_dict(harm_data["annual_qaly_loss"])
                            if harm_data.get("annual_qaly_loss") is not None
                            else None
                        ),
                        event_probability=(
                            Distribution.from_dict(harm_data["event_probability"])
                            if harm_data.get("event_probability") is not None
                            else None
                        ),
                        event_qaly_loss=(
                            Distribution.from_dict(harm_data["event_qaly_loss"])
                            if harm_data.get("event_qaly_loss") is not None
                            else None
                        ),
                        max_events=harm_data.get("max_events", 1),
                        source=harm_data.get("source"),
                        only_when_starting=harm_data.get("only_when_starting", False),
                    )
                )

        interaction_rules = []
        if "interaction_rules" in data:
            for rule_data in data["interaction_rules"]:
                interaction_rules.append(
                    InteractionRule(
                        id=rule_data["id"],
                        requires_tags=rule_data["requires_tags"],
                        minimum_matches=rule_data.get("minimum_matches"),
                        allocation=rule_data.get("allocation", "per_item"),
                        description=rule_data.get("description"),
                        annual_qaly_loss=(
                            Distribution.from_dict(rule_data["annual_qaly_loss"])
                            if rule_data.get("annual_qaly_loss") is not None
                            else None
                        ),
                        event_probability=(
                            Distribution.from_dict(rule_data["event_probability"])
                            if rule_data.get("event_probability") is not None
                            else None
                        ),
                        event_qaly_loss=(
                            Distribution.from_dict(rule_data["event_qaly_loss"])
                            if rule_data.get("event_qaly_loss") is not None
                            else None
                        ),
                        max_events=rule_data.get("max_events", 1),
                        source=rule_data.get("source"),
                    )
                )

        # Parse confounding prior
        confounding_prior = None
        if "confounding" in data and "prior" in data["confounding"]:
            prior_data = data["confounding"]["prior"]
            prior_dist = Distribution.from_dict(prior_data)
            if prior_dist.type != "beta":
                raise ValueError("Confounding prior must be Beta distribution")
            canonical_prior = INTERVENTION_PRIORS.get(data["id"])
            if canonical_prior is not None:
                inline_parameters = (
                    prior_dist.params["alpha"],
                    prior_dist.params["beta"],
                )
                canonical_parameters = (
                    canonical_prior.alpha,
                    canonical_prior.beta,
                )
                if inline_parameters != canonical_parameters:
                    raise ValueError(
                        f"Confounding prior for {data['id']} does not match priors.yaml"
                    )
                confounding_prior = _copy_confounding_prior(canonical_prior)
            else:
                confounding_prior = ConfoundingPrior(
                    alpha=prior_dist.params["alpha"],
                    beta=prior_dist.params["beta"],
                    rationale=data["confounding"].get("rationale", ""),
                    calibration_sources=data["confounding"].get(
                        "calibration_sources", []
                    ),
                )
        elif "category" in data:
            # Use default prior for category
            confounding_prior = get_confounding_prior(
                data["category"],
                data.get("evidence", {}).get("primary_study_type"),
            )

        lineage = None
        if "lineage" in data:
            lineage_data = data["lineage"]
            lineage = InterventionLineage(
                estimand=lineage_data["estimand"],
                model_version=lineage_data.get("model_version"),
                study_ids=lineage_data.get("study_ids", []),
                studies=lineage_data.get("studies", []),
                parameter_lineage=lineage_data.get("parameter_lineage", []),
                prior_lineage=lineage_data.get("prior_lineage", []),
                notes=lineage_data.get("notes", []),
            )

        return cls(
            id=data["id"],
            name=data["name"],
            category=data["category"],
            description=data.get("description"),
            keywords=data.get("keywords", []),
            mechanisms=mechanisms,
            mortality=mortality,
            harm_model=harm_model,
            interaction_tags=data.get("interaction_tags", []),
            interaction_rules=interaction_rules,
            evidence_quality=data.get("evidence", {}).get("quality", "moderate"),
            primary_study_type=data.get("evidence", {}).get("primary_study_type"),
            sources=data.get("evidence", {}).get("sources", []),
            confounding_prior=confounding_prior,
            caveats=data.get("caveats", []),
            lineage=lineage,
        )

    def to_pathway_hrs(
        self,
        causal_fraction: float = 1.0,
        pathway_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """
        Convert mortality HR to pathway-specific HRs.

        Args:
            causal_fraction: Fraction of effect that is causal (0-1)
            pathway_weights: Weights for distributing effect across pathways

        Returns:
            Dict with cvd, cancer, other HRs
        """
        self.require_all_cause("to_pathway_hrs")
        if self.mortality is None:
            return {"cvd": 1.0, "cancer": 1.0, "other": 1.0}

        base_hr = self.mortality.hazard_ratio.mean

        # Default pathway weights from Aune et al. meta-analysis
        if pathway_weights is None:
            pathway_weights = {"cvd": 0.50, "cancer": 0.30, "other": 0.20}

        # Apply confounding adjustment
        from .confounding import adjust_hr

        adjusted_hr = adjust_hr(base_hr, causal_fraction)

        # Distribute across pathways
        log_hr = np.log(adjusted_hr)
        return {
            "cvd": np.exp(log_hr * pathway_weights["cvd"] * 2),
            "cancer": np.exp(log_hr * pathway_weights["cancer"] * 2),
            "other": np.exp(log_hr * pathway_weights["other"] * 2),
        }
