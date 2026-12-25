"""Stack-level interaction and overlap modeling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

from .catalog import CatalogEntry
from .defaults import DEFAULT_QALY_DISCOUNT_RATE, validate_qaly_discount_rate
from .harm_annotations import (
    guard_harm_effect,
    guard_interaction_rule,
    guess_multipliers,
)
from .intervention import (
    HarmEffect,
    InteractionRule,
    covered_deaths,
    rule_active_years,
)
from .lifecycle import get_mortality_rate
from .profile import Profile, get_baseline_mortality_multiplier
from .simulate import expected_event_loss, expected_incident_condition_loss
from .sleep import SLEEP_COMPONENT_BENEFIT_TAGS

# QALYs of a harm, zero or less: a mean, or one value per draw.
HarmQaly = Union[float, np.ndarray]

SLEEP_COMPONENT_RETENTION = (1.0, 0.55, 0.30, 0.15)
# Steeper within-cluster retention schedules reflect that supplements hitting the
# same biological pathway largely compete for the same upstream substrate or the
# same downstream signal. See docs/methodology.md for the calibration rationale.
BENEFIT_OVERLAP_RETENTION: Dict[str, tuple[float, ...]] = {
    **{tag: SLEEP_COMPONENT_RETENTION for tag in SLEEP_COMPONENT_BENEFIT_TAGS.values()},
    "cardiometabolic_support": (1.0, 0.70, 0.50, 0.35, 0.25),
    # Broad redox / antioxidant cluster — saturates fast past the first item
    # because endogenous antioxidant capacity (Nrf2, glutathione) has a ceiling.
    "antioxidant_support": (1.0, 0.40, 0.20, 0.10, 0.05),
    # Mitochondrial biogenesis / NAD+ pathway — strong shared mechanism.
    "mitochondrial_support": (1.0, 0.45, 0.25, 0.15, 0.10),
    # NAD+ precursor competition is even tighter (NR and NMN share the same
    # salvage pathway; stacking provides almost no additional NAD+ lift).
    "nad_precursor": (1.0, 0.25, 0.12, 0.08, 0.05),
    # Anti-inflammatory polyphenol cluster (curcumin, quercetin, EGCG,
    # luteolin, cocoa flavanols, astaxanthin, black seed oil). Shared NF-kB /
    # COX / iNOS targets; CRP reductions are not additive beyond the first item.
    "anti_inflammatory": (1.0, 0.40, 0.22, 0.12, 0.08),
    # Senolytic / autophagy cluster (fisetin, spermidine, rapamycin, quercetin
    # via senolytic pathway). Shared cellular clearance mechanism.
    "senolytic_support": (1.0, 0.45, 0.25, 0.15, 0.10),
    # Methylation / one-carbon metabolism (TMG, B12, folate, SAMe).
    "methylation_support": (1.0, 0.55, 0.35, 0.20, 0.12),
    # Neurotrophic / cognitive (Lion's Mane, cistanche, creatine cognitive
    # component, citicoline). Mechanisms partly overlap (NGF/BDNF).
    "neurotrophic_support": (1.0, 0.60, 0.40, 0.25, 0.15),
    "gut_support": (1.0, 0.60, 0.35, 0.22, 0.15),
    "performance_recovery": (1.0, 0.65, 0.42, 0.28, 0.18),
}

# Default retention schedule applied when an item has any benefit_tag at all
# but falls outside the named clusters. Previously this was 0.70 — that
# effectively let 40 loosely-tagged items stack to ~full additivity.
DEFAULT_UNNAMED_CLUSTER_RETENTION: tuple[float, ...] = (1.0, 0.70, 0.50, 0.35, 0.25)


def _retained_fraction(schedule: Tuple[float, ...], rank: int) -> float:
    return schedule[min(rank, len(schedule) - 1)]


def _baseline_survival(profile: Profile) -> np.ndarray:
    """Expected baseline survival probability at the start of each future year.

    Empty when the profile is at or beyond the modeled horizon (age 100), so a
    stack has no exposure, and no interaction penalty, without a modeled year.
    """
    # A copy, because what a caller does with it must not change the kept curve.
    return _survival_curve(
        profile.age, profile.sex, get_baseline_mortality_multiplier(profile)
    ).copy()


@lru_cache(maxsize=256)
def _survival_curve(age: int, sex: str, mortality_multiplier: float) -> np.ndarray:
    """One read-only curve per person: a search asks for it in every state."""
    ages = np.arange(age, 100)
    base_qx = np.array([get_mortality_rate(int(a), sex) for a in ages])
    base_qx = np.minimum(base_qx * mortality_multiplier, 0.99)
    survival = np.concatenate([[1.0], np.cumprod(1 - base_qx)])[: len(ages)]
    survival.setflags(write=False)
    return survival


def _active_years_curve(n_years: int, active_years: Optional[float]) -> np.ndarray:
    """Return an annual exposure curve with a possible fractional final year."""
    if active_years is None:
        return np.ones(n_years)
    active_years = float(active_years)
    if active_years <= 0:
        return np.zeros(n_years)
    curve = np.zeros(n_years)
    full_years = min(int(np.floor(active_years)), n_years)
    curve[:full_years] = 1.0
    remainder = active_years - full_years
    if remainder > 0 and full_years < n_years:
        curve[full_years] = remainder
    return curve


def _discounted_exposure_factor(
    exposure_weights: np.ndarray,
    active_years: Optional[float],
) -> float:
    """Return discounted exposure over an active duration."""
    return float(
        np.sum(
            exposure_weights * _active_years_curve(len(exposure_weights), active_years),
        )
    )


def _rule_active_years(
    rule: InteractionRule,
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    item_active_years: Optional[Dict[str, float]],
    active_years: Optional[float],
    outside: Mapping[str, int],
) -> Optional[float]:
    """How long the items keep a rule set off, or None for life.

    Tags from outside the stack count for as long as the items do.
    """
    return rule_active_years(
        rule,
        [
            (
                (item_active_years or {}).get(item_id, active_years),
                getattr(catalog_entries.get(item_id), "interaction_tags", []),
            )
            for item_id in item_ids
        ],
        outside,
    )


def _get_triggered_rules(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    outside: Mapping[str, int],
) -> Tuple[Counter, List[InteractionRule]]:
    """The interaction rules these items set off, deduplicated by rule id.

    ``outside`` counts the tags from outside the stack. They count toward a rule,
    but a rule they set off on their own is not the stack's doing.
    """
    tag_counts = Counter(outside)
    unique_rules: Dict[str, InteractionRule] = {}
    for item_id in item_ids:
        entry = catalog_entries.get(item_id)
        if entry is None:
            continue
        tag_counts.update(entry.interaction_tags)
        for rule in entry.interaction_rules:
            unique_rules.setdefault(rule.id, rule)
    return tag_counts, [
        rule
        for rule in unique_rules.values()
        if rule.is_set_off_by(tag_counts) and not rule.is_set_off_by(outside)
    ]


@lru_cache(maxsize=2**14)
def _overlap_by_year(
    schedule: Tuple[float, ...],
    members: Tuple[Tuple[str, float, Optional[float]], ...],
    exposure_weights: Tuple[float, ...],
    penalty_multiplier: float,
) -> Tuple[Tuple[str, float, float], ...]:
    """``(item, penalty, retained share)`` for each member that loses some gain.

    ``schedule`` is the share kept at each rank, and ``members`` are ``(item, gain
    in QALYs, active years)``. Each year ranks the items active in it. A search
    asks for the same members in many states, so the answers are kept.
    """
    weights = np.array(exposure_weights)
    annual_rates: Dict[str, float] = {}
    active_curves: Dict[str, np.ndarray] = {}
    for item_id, qaly, active_years in members:
        exposure = _discounted_exposure_factor(weights, active_years)
        if exposure <= 0:
            continue
        annual_rates[item_id] = qaly / exposure
        active_curves[item_id] = _active_years_curve(len(weights), active_years)

    penalties: Dict[str, float] = defaultdict(float)
    retained_weights: Dict[str, float] = defaultdict(float)
    base_weights: Dict[str, float] = defaultdict(float)
    ranked = sorted(annual_rates.items(), key=lambda member: (-member[1], member[0]))
    for year, weight in enumerate(exposure_weights):
        active = [
            (item_id, annual_rate, active_curves[item_id][year])
            for item_id, annual_rate in ranked
            if active_curves[item_id][year] > 0
        ]
        if len(active) < 2:
            continue
        for rank, (item_id, annual_rate, active_fraction) in enumerate(active):
            retained = _retained_fraction(schedule, rank)
            base = annual_rate * weight * float(active_fraction)
            penalty = base * (1.0 - retained) * penalty_multiplier
            if penalty <= 0:
                continue
            penalties[item_id] += penalty
            retained_weights[item_id] += retained * base
            base_weights[item_id] += base
    # A penalty above zero needs a base above zero.
    return tuple(
        (item_id, penalty, retained_weights[item_id] / base_weights[item_id])
        for item_id, penalty in penalties.items()
    )


def _expected_benefit_overlap_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    item_qalys: Optional[Dict[str, float]] = None,
    exposure_weights: Optional[np.ndarray] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    benefit_tag_multipliers: Optional[Dict[str, float]] = None,
) -> Tuple[float, List[dict]]:
    """Return overlap penalty for positive benefits sharing the same domain."""
    if not item_qalys:
        return 0.0, []

    groups: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for item_id in item_ids:
        entry = catalog_entries.get(item_id)
        if entry is None:
            continue
        qaly = float(item_qalys.get(item_id, 0.0))
        if qaly <= 0:
            continue
        for tag in entry.benefit_tags:
            groups[tag].append((item_id, qaly))

    item_penalties: Dict[str, tuple[float, str, float, bool]] = {}
    tag_counts: Dict[str, int] = {}
    for tag, members in groups.items():
        if len(members) < 2:
            continue
        tag_counts[tag] = len(members)
        schedule = BENEFIT_OVERLAP_RETENTION.get(tag, DEFAULT_UNNAMED_CLUSTER_RETENTION)
        penalty_multiplier = float(
            max(0.0, (benefit_tag_multipliers or {}).get(tag, 1.0))
        )
        time_aware = (
            exposure_weights is not None
            and item_active_years is not None
            and all(item_id in item_active_years for item_id, _ in members)
        )
        if time_aware:
            for item_id, penalty, retained in _overlap_by_year(
                schedule,
                tuple((*member, item_active_years[member[0]]) for member in members),
                tuple(exposure_weights.tolist()),
                penalty_multiplier,
            ):
                current = item_penalties.get(item_id)
                if current is None or penalty > current[0]:
                    item_penalties[item_id] = (penalty, tag, retained, True)
            continue

        for rank, (item_id, qaly) in enumerate(
            sorted(members, key=lambda m: (-m[1], m[0]))
        ):
            retained = _retained_fraction(schedule, rank)
            penalty = qaly * (1.0 - retained) * penalty_multiplier
            current = item_penalties.get(item_id)
            if current is None or penalty > current[0]:
                item_penalties[item_id] = (penalty, tag, retained, False)

    penalty_by_tag: Dict[str, float] = defaultdict(float)
    items_by_tag: Dict[str, List[str]] = defaultdict(list)
    retained_by_tag: Dict[str, List[float]] = defaultdict(list)
    time_aware_by_tag: Dict[str, bool] = defaultdict(bool)
    total_penalty = 0.0
    for item_id, (penalty, tag, retained, time_aware) in item_penalties.items():
        if penalty <= 0:
            continue
        total_penalty -= penalty
        penalty_by_tag[tag] += penalty
        items_by_tag[tag].append(item_id)
        retained_by_tag[tag].append(retained)
        time_aware_by_tag[tag] = time_aware_by_tag[tag] or time_aware

    details = [
        {
            "id": f"benefit_overlap:{tag}",
            "description": f"Diminishing marginal benefit within the {tag.replace('_', ' ')} domain.",
            "requires_tags": [tag],
            "matched_tag_count": tag_counts[tag],
            "penalty_qaly": -penalty_by_tag[tag],
            "item_ids": sorted(items_by_tag[tag]),
            "retained_fractions": sorted(retained_by_tag[tag], reverse=True),
            "time_aware": time_aware_by_tag[tag],
        }
        for tag in sorted(penalty_by_tag)
    ]
    return total_penalty, details


def _expected_condition_loss(
    harm: HarmEffect,
    yearly_excess_risk: np.ndarray,
    profile: Profile,
    survival: np.ndarray,
    discount: np.ndarray,
) -> float:
    """Expected loss when the harm's relative risk is ``1 + yearly_excess_risk``."""
    peak = float(np.max(yearly_excess_risk, initial=0.0))
    if peak <= 0:
        return 0.0
    ages = profile.age + np.arange(len(survival))
    return float(
        expected_incident_condition_loss(
            survival,
            yearly_excess_risk / peak,
            discount,
            harm.baseline_incidence.rates(ages, profile.sex),
            1.0 + peak,
            harm.chronic_annual_qaly_loss.mean,
        )[0]
    )


def _shared_exposure_risk(
    excess_risks: List[float], active_curves: List[np.ndarray]
) -> np.ndarray:
    """Yearly excess risk of one exposure held at its members' highest band.

    A year's curve value is the fraction of it a member is active, counted from
    its start. While several members are active the highest band applies; for
    the rest of the year, the highest band still running does.
    """
    curves = np.asarray(active_curves, dtype=float)
    # By year, members in the order they stop: each stretch between two stops takes
    # the highest band among the members that are still active.
    order = np.argsort(curves, axis=0)
    stops = np.take_along_axis(curves, order, axis=0)
    risks = np.asarray(excess_risks, dtype=float)[order]
    highest_left = np.maximum.accumulate(risks[::-1], axis=0)[::-1]
    return np.sum(np.diff(stops, axis=0, prepend=0.0) * highest_left, axis=0)


@dataclass(frozen=True)
class DoseBand:
    """One item's place in a dose-band group that its stack holds several times."""

    group: str
    item_id: str
    # Zero to one: how much of the item's harm the higher bands already cover.
    covered_share: float
    # The item's whole loss by the calculation behind the share.
    modeled_loss: float


def shared_dose_bands(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    survival: np.ndarray,
    discount: np.ndarray,
    item_active_years: Optional[Dict[str, float]] = None,
    active_years: Optional[float] = None,
) -> List[DoseBand]:
    """How much of each item's harm the other dose bands in its stack cover.

    Items sharing a ``dose_band_group`` are one exposure, and its dose band is the
    highest any active member carries that year. So each member after the highest
    is covered as far as it adds nothing to the bands above it.

    Judgment: the shares are worked out at mean relative risks and at survival
    without the items. A mean relative risk of 1 or less has nothing to cover.
    """
    groups: Dict[str, List[tuple]] = defaultdict(list)
    for item_id in dict.fromkeys(item_ids):
        entry = catalog_entries.get(item_id)
        for harm in getattr(entry, "harm_effects", None) or []:
            if harm.dose_band_group is not None:
                groups[harm.dose_band_group].append(
                    (item_id, guard_harm_effect(item_id, harm))
                )

    bands: List[DoseBand] = []
    for group, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        members.sort(key=lambda member: (-member[1].relative_risk.mean, member[0]))
        risks = [max(harm.relative_risk.mean - 1.0, 0.0) for _, harm in members]
        curves = [
            _active_years_curve(
                len(survival), (item_active_years or {}).get(item_id, active_years)
            )
            for item_id, _ in members
        ]

        def _loss(harm: HarmEffect, yearly_excess_risk: np.ndarray) -> float:
            return _expected_condition_loss(
                harm, yearly_excess_risk, profile, survival, discount
            )

        stack_loss = 0.0
        for count, (item_id, harm) in enumerate(members, start=1):
            own_loss = _loss(harm, risks[count - 1] * curves[count - 1])
            loss_without, stack_loss = (
                stack_loss,
                _loss(harm, _shared_exposure_risk(risks[:count], curves[:count])),
            )
            share = 0.0
            if own_loss > 0:
                share = float(
                    np.clip(1.0 - (stack_loss - loss_without) / own_loss, 0.0, 1.0)
                )
            # Rounding must not leave a covered harm a trace, or the reverse.
            if min(share, 1.0 - share) < 1e-9:
                share = float(round(share))
            bands.append(DoseBand(group, item_id, share, own_loss))
    return bands


def dose_band_refund_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    survival: np.ndarray,
    discount: np.ndarray,
    item_active_years: Optional[Dict[str, float]] = None,
    active_years: Optional[float] = None,
    item_dose_band_harms: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> Tuple[float, List[dict]]:
    """Expected QALYs to give back when a stack holds several dose bands of one harm.

    Each item's own value charges its band's full harm, so the share the other
    bands cover (``shared_dose_bands``) comes back.

    ``item_dose_band_harms`` is what each item was charged on average, by item and
    group: zero or less. An item never gets back more than it paid, so an item that
    gets something back needs its charge. Without the mapping, the refund is worked
    out from modeled losses.

    This is for expected values. Draws leave a covered charge out instead
    (``QalyDraws.net``).
    """
    refunds: Dict[str, float] = defaultdict(float)
    members: Dict[str, List[str]] = defaultdict(list)
    for band in shared_dose_bands(
        item_ids,
        catalog_entries,
        profile,
        survival,
        discount,
        item_active_years=item_active_years,
        active_years=active_years,
    ):
        members[band.group].append(band.item_id)
        if band.covered_share == 0:
            continue
        paid = (
            band.modeled_loss
            if item_dose_band_harms is None
            else -item_dose_band_harms[band.item_id][band.group]
        )
        refunds[band.group] += band.covered_share * paid

    details = [
        {
            "id": f"dose_band:{group}",
            "description": "One exposure charged once, at its highest dose band.",
            "requires_tags": [],
            "matched_tag_count": len(members[group]),
            "item_ids": sorted(members[group]),
            "penalty_qaly": refund,
        }
        for group, refund in refunds.items()
        if refund > 0
    ]
    return sum(refunds.values(), 0.0), details


def stack_exposure(
    profile: Profile, qaly_discount_rate: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Survival to the start of each year without the items, and its discount."""
    rate = validate_qaly_discount_rate(qaly_discount_rate)
    survival = _baseline_survival(profile)
    return survival, (1 / (1 + rate)) ** np.arange(len(survival))


@dataclass(frozen=True)
class _RuleCharge:
    """What a stack is charged for one rule: zero or less."""

    rule: InteractionRule
    expected: float
    active_years: Optional[float]
    matched_tag_count: int

    def draws(self, n_draws: int) -> HarmQaly:
        """The charge in each draw, or its expected value for a sourced rule."""
        if self.rule.guess is None:
            return self.expected
        return self.expected * guess_multipliers(self.rule.guess, n_draws)

    @property
    def details(self) -> dict:
        return {
            "id": self.rule.id,
            "description": self.rule.description,
            "requires_tags": list(self.rule.requires_tags),
            "matched_tag_count": self.matched_tag_count,
            "active_years": self.active_years,
            "penalty_qaly": self.expected,
        }


def _stack_rules(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    survival: np.ndarray,
    discount: np.ndarray,
    active_years: Optional[float],
    item_active_years: Optional[Dict[str, float]],
    extra_tags: Optional[Iterable[str]],
) -> List[_RuleCharge]:
    """The rules the stack sets off, each charged once."""
    outside = Counter(extra_tags or [])
    tag_counts, triggered_rules = _get_triggered_rules(
        item_ids, catalog_entries, outside
    )
    charges: List[_RuleCharge] = []
    for rule in map(guard_interaction_rule, triggered_rules):
        rule_years = _rule_active_years(
            rule, item_ids, catalog_entries, item_active_years, active_years, outside
        )
        exposure_curve = _active_years_curve(len(survival), rule_years)
        exposure_factor = float(np.sum(survival * discount * exposure_curve))
        penalty = 0.0
        if rule.annual_qaly_loss is not None:
            penalty -= rule.annual_qaly_loss.mean * exposure_factor
        if rule.event_probability is not None and rule.event_qaly_loss is not None:
            # Same event accounting as the per-item simulator: an event while
            # the rule is active, valued at the discount factor of its year,
            # with the first-event (or first max_events) risk counted once.
            penalty -= float(
                expected_event_loss(
                    survival,
                    exposure_curve,
                    discount,
                    rule.event_probability.mean,
                    rule.event_qaly_loss.mean,
                    rule.max_events,
                )[0]
            )

        charges.append(_RuleCharge(rule, penalty, rule_years, rule.matches(tag_counts)))

    return charges


def guessed_rule_spread(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    n_draws: int,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    active_years: Optional[float] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    extra_tags: Optional[Iterable[str]] = None,
) -> HarmQaly:
    """By how much each draw of the stack's rules differs from their expected loss.

    It averages zero. A rule that is a guess has the same draws here as on an item
    simulated with its share of the rule. The other arguments are
    ``expected_stack_interaction_qaly``'s.
    """
    spread: HarmQaly = 0.0
    for charge in _stack_rules(
        item_ids,
        catalog_entries,
        *stack_exposure(profile, qaly_discount_rate),
        active_years,
        item_active_years,
        extra_tags,
    ):
        spread = spread + (charge.draws(n_draws) - charge.expected)
    return spread


def covered_dose_shares(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    survival: np.ndarray,
    discount: np.ndarray,
    item_active_years: Optional[Dict[str, float]] = None,
    active_years: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    """By item and dose-band group, the share of a charge the stack covers, if any."""
    covered: Dict[str, Dict[str, float]] = defaultdict(dict)
    for band in shared_dose_bands(
        item_ids,
        catalog_entries,
        profile,
        survival,
        discount,
        item_active_years=item_active_years,
        active_years=active_years,
    ):
        if band.covered_share > 0:
            covered[band.item_id][band.group] = band.covered_share
    return dict(covered)


def covered_deaths_shares(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    item_active_years: Optional[Mapping[str, float]] = None,
    active_years: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    """By item and deaths group, the share of the effect that the stack has already.

    It's all of it for every item but one of a group (``intervention.covered_deaths``).
    """
    groups = {
        item_id: group
        for item_id in item_ids
        if (group := getattr(catalog_entries.get(item_id), "deaths_group", None))
    }
    covered = covered_deaths(
        (item_id, group, (item_active_years or {}).get(item_id, active_years))
        for item_id, group in groups.items()
    )
    return {item_id: {groups[item_id]: 1.0} for item_id in covered}


def stack_deaths_qaly(
    item_ids: List[str],
    item_shared_deaths: Mapping[str, Mapping[str, HarmQaly]],
    item_active_years: Mapping[str, Optional[float]],
) -> HarmQaly:
    """The effects on deaths that items of the stack share, each counted once.

    ``item_shared_deaths`` is what each item has alone, by item and group, as a mean or
    as draws. Every item needs an entry, an empty one if it shares nothing.
    ``item_active_years`` is None for an item that is taken for life.
    """
    shared = [
        (item_id, group, deaths)
        for item_id in item_ids
        for group, deaths in item_shared_deaths[item_id].items()
    ]
    covered = covered_deaths(
        (item_id, group, item_active_years[item_id]) for item_id, group, _ in shared
    )
    return sum((deaths for item_id, _, deaths in shared if item_id not in covered), 0.0)


def stack_harm_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    active_years: Optional[float] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    extra_tags: Optional[Iterable[str]] = None,
    *,
    item_dose_band_harms: Mapping[str, Mapping[str, HarmQaly]],
    n_rule_draws: Optional[int] = None,
) -> HarmQaly:
    """The harms that belong to the stack and not to one item: zero or less.

    The rules the items set off together, each charged once, and each dose-band
    exposure, charged once at its highest dose. ``item_dose_band_harms`` is what each
    item would be charged alone, by item and group, as a mean or as draws. Every item
    needs an entry, an empty one if it has no such charge, so that none is left out by
    mistake. The rules count at their expected loss, or, with ``n_rule_draws``, a rule
    that is a guess at the loss in each of that many draws. Draws give one value per
    draw. The other arguments are ``expected_stack_interaction_qaly``'s.
    """
    survival, discount = stack_exposure(profile, qaly_discount_rate)
    harm: HarmQaly = 0.0
    for charge in _stack_rules(
        item_ids,
        catalog_entries,
        survival,
        discount,
        active_years,
        item_active_years,
        extra_tags,
    ):
        harm = harm + (
            charge.expected if n_rule_draws is None else charge.draws(n_rule_draws)
        )
    covered = covered_dose_shares(
        item_ids,
        catalog_entries,
        profile,
        survival,
        discount,
        item_active_years=item_active_years,
        active_years=active_years,
    )
    for item_id in item_ids:
        for group, charge in item_dose_band_harms[item_id].items():
            harm = harm + (1.0 - covered.get(item_id, {}).get(group, 0.0)) * charge
    return harm


def expected_stack_interaction_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    active_years: Optional[float] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    extra_tags: Optional[Iterable[str]] = None,
    item_qalys: Optional[Dict[str, float]] = None,
    benefit_tag_multipliers: Optional[Dict[str, float]] = None,
    item_dose_band_harms: Optional[Mapping[str, Mapping[str, float]]] = None,
    refund_dose_bands: bool = True,
    item_shared_deaths: Optional[Mapping[str, Mapping[str, float]]] = None,
    take_off_shared_deaths: bool = False,
) -> Tuple[float, List[dict]]:
    """
    Return expected stack-level interaction QALYs and the details behind them.

    Three parts: the harm rules several items trigger together (each evaluated
    once for the whole stack), the overlap of benefits in one domain, and the
    refund for one exposure charged at several dose bands.

    ``catalog_entries`` are the catalog's own entries: the harm guard
    (``harm_annotations``) is applied here, as in the single-item estimates.
    ``item_qalys`` are the items' gains, before their harms; without them there is
    no overlap. ``item_dose_band_harms`` are the items' own mean charges for a dose
    band (``dose_band_refund_qaly``). ``refund_dose_bands=False`` is for items that
    are already charged only what the stack doesn't cover. ``extra_tags`` are
    interaction tags from outside the stack.

    ``item_shared_deaths`` are the items' mean gains through an effect on deaths that
    they share with others, by item and group. Where the stack has that effect already,
    it's no gain that could overlap. ``take_off_shared_deaths`` is for items whose values
    are added up with it: then it comes off here.
    """
    survival, discount = stack_exposure(profile, qaly_discount_rate)
    rules = _stack_rules(
        item_ids,
        catalog_entries,
        survival,
        discount,
        active_years,
        item_active_years,
        extra_tags,
    )
    harm = 0.0
    for charge in rules:
        harm += charge.expected
    details = [charge.details for charge in rules]
    if refund_dose_bands:
        refund, refund_details = dose_band_refund_qaly(
            item_ids,
            catalog_entries,
            profile,
            survival,
            discount,
            item_active_years=item_active_years,
            active_years=active_years,
            item_dose_band_harms=item_dose_band_harms,
        )
        harm += refund
        details.extend(refund_details)
    counted_twice = {
        (item_id, group): (item_shared_deaths or {}).get(item_id, {}).get(group, 0.0)
        for item_id, groups in covered_deaths_shares(
            item_ids, catalog_entries, item_active_years, active_years
        ).items()
        for group in groups
    }
    if take_off_shared_deaths:
        for (item_id, group), deaths in sorted(counted_twice.items()):
            harm -= deaths
            details.append(
                {
                    "id": f"shared_deaths:{group}",
                    "description": "One effect on deaths, counted once.",
                    "requires_tags": [],
                    "matched_tag_count": 1,
                    "item_ids": [item_id],
                    "penalty_qaly": -deaths,
                }
            )
    if item_qalys is not None and counted_twice:
        item_qalys = dict(item_qalys)
        for (item_id, _), deaths in counted_twice.items():
            if item_id in item_qalys:
                item_qalys[item_id] -= max(deaths, 0.0)
    overlap, overlap_details = _expected_benefit_overlap_qaly(
        item_ids=item_ids,
        catalog_entries=catalog_entries,
        item_qalys=item_qalys,
        exposure_weights=survival * discount,
        item_active_years=item_active_years,
        benefit_tag_multipliers=benefit_tag_multipliers,
    )
    details.extend(overlap_details)
    details.sort(key=lambda d: d["penalty_qaly"])
    return float(harm + overlap), details


def build_stack_interaction_penalty_fn(
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    *,
    active_years: Optional[float] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    extra_tags: Optional[Iterable[str]] = None,
    item_qalys: Optional[Dict[str, float]] = None,
    benefit_tag_multipliers: Optional[Dict[str, float]] = None,
    item_dose_band_harms: Optional[Mapping[str, Mapping[str, float]]] = None,
    item_shared_deaths: Optional[Mapping[str, Mapping[str, float]]] = None,
):
    """Create a callable suitable for the greedy portfolio optimizer.

    The optimizer multiplies hazard ratios, so it counts a shared effect on deaths once
    itself (``combination.stack_mortality_hr``).
    """

    def _penalty(item_ids: List[str]) -> float:
        penalty, _ = expected_stack_interaction_qaly(
            item_ids=item_ids,
            catalog_entries=catalog_entries,
            profile=profile,
            qaly_discount_rate=qaly_discount_rate,
            active_years=active_years,
            item_active_years=item_active_years,
            extra_tags=extra_tags,
            item_qalys=item_qalys,
            benefit_tag_multipliers=benefit_tag_multipliers,
            item_dose_band_harms=item_dose_band_harms,
            item_shared_deaths=item_shared_deaths,
        )
        return penalty

    return _penalty
