"""Stack-level interaction and overlap modeling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np

from .catalog import CatalogEntry
from .defaults import DEFAULT_QALY_DISCOUNT_RATE, validate_qaly_discount_rate
from .harm_annotations import guard_interaction_rule, guess_multipliers
from .intervention import (
    InteractionRule,
    rule_active_years,
    shared_part_holders,
    shared_parts,
)
from .lifecycle import annual_death_rates
from .profile import Profile, get_baseline_mortality_multiplier
from .simulate import expected_event_loss
from .sleep import SLEEP_COMPONENT_BENEFIT_TAGS

# QALYs, of a harm zero or less: a mean, or one value per draw.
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
    # Interaction penalties use lifestyle alone, without sleep or either condition.
    rates = annual_death_rates(
        profile.age, profile.sex, get_baseline_mortality_multiplier(profile)
    )
    return _survival_curve(tuple(rates.total.tolist())).copy()


@lru_cache(maxsize=256)
def _survival_curve(yearly_deaths: tuple[float, ...]) -> np.ndarray:
    """One read-only curve for each course of yearly chances of dying.

    A search asks for it in every state. Nothing else is in the key, so a curve can't be
    kept from another life table, another population or other ratios.
    """
    survival = np.concatenate([[1.0], np.cumprod(1 - np.array(yearly_deaths))])[:-1]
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


def _years_taken(
    item_ids: Iterable[str],
    catalog_entries: Mapping[str, CatalogEntry],
    item_active_years: Optional[Mapping[str, float]] = None,
    active_years: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """For how many years each item is taken, or None for life.

    A personal plan gives its own, one by one or for all items. Else they are the
    catalog's. Everything here that ends with an item asks this.
    """
    return {
        item_id: (item_active_years or {}).get(
            item_id,
            getattr(catalog_entries.get(item_id), "taken_years", None)
            if active_years is None
            else active_years,
        )
        for item_id in item_ids
    }


def _rule_active_years(
    rule: InteractionRule,
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    years: Mapping[str, Optional[float]],
    outside: Mapping[str, int],
) -> Optional[float]:
    """How long the items keep a rule set off, or None for life.

    Tags from outside the stack count for as long as the items do.
    """
    return rule_active_years(
        rule,
        [
            (
                years[item_id],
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
    years: Optional[Mapping[str, Optional[float]]] = None,
    benefit_tag_multipliers: Optional[Dict[str, float]] = None,
) -> Tuple[float, List[dict]]:
    """Return overlap penalty for positive benefits sharing the same domain.

    Where one of them stops, each year ranks those that are still taken.
    """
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
            and years is not None
            and any(years[item_id] is not None for item_id, _ in members)
        )
        if time_aware:
            for item_id, penalty, retained in _overlap_by_year(
                schedule,
                tuple((*member, years[member[0]]) for member in members),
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


def counted_parts(
    item_ids: Iterable[str],
    catalog_entries: Mapping[str, CatalogEntry],
    item_shared_parts: Optional[Mapping[str, Mapping[str, HarmQaly]]],
    item_active_years: Optional[Mapping[str, float]] = None,
    active_years: Optional[float] = None,
) -> Dict[str, str]:
    """By group, the item whose part a stack counts (``shared_part_holders``).

    ``item_shared_parts`` is what each item's own value holds of such parts, by item and
    group: a dose band's charge, or an effect on deaths. Items that share something with
    each other all need one, so that none is left out by mistake.
    """
    known = item_shared_parts or {}
    years = _years_taken(item_ids, catalog_entries, item_active_years, active_years)
    parts = [
        part
        for item_id, taken in years.items()
        if (entry := catalog_entries.get(item_id)) is not None
        for part in shared_parts(
            item_id,
            getattr(entry, "harm_effects", None) or [],
            getattr(entry, "deaths_group", None),
            taken,
        )
        if part[1] in known.get(item_id, (part[1],))
    ]
    holders = shared_part_holders(parts)
    if len(holders) < len(parts) and any(part[0] not in known for part in parts):
        raise ValueError(
            f"item_shared_parts is needed for each item that shares {sorted(holders)}"
        )
    return holders


def shared_parts_qaly(
    item_ids: Iterable[str],
    catalog_entries: Mapping[str, CatalogEntry],
    item_shared_parts: Mapping[str, Mapping[str, HarmQaly]],
    item_active_years: Optional[Mapping[str, float]] = None,
    active_years: Optional[float] = None,
) -> HarmQaly:
    """The parts that the items share, each counted once: as means or as draws."""
    holders = counted_parts(
        item_ids, catalog_entries, item_shared_parts, item_active_years, active_years
    )
    # In one order, because sums round.
    return sum(
        (item_shared_parts[holders[group]][group] for group in sorted(holders)), 0.0
    )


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
    years = _years_taken(item_ids, catalog_entries, item_active_years, active_years)
    outside = Counter(extra_tags or [])
    tag_counts, triggered_rules = _get_triggered_rules(
        item_ids, catalog_entries, outside
    )
    charges: List[_RuleCharge] = []
    for rule in map(guard_interaction_rule, triggered_rules):
        rule_years = _rule_active_years(rule, item_ids, catalog_entries, years, outside)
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


def stack_harm_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE,
    active_years: Optional[float] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    extra_tags: Optional[Iterable[str]] = None,
    *,
    item_shared_parts: Mapping[str, Mapping[str, HarmQaly]],
    n_rule_draws: Optional[int] = None,
) -> HarmQaly:
    """The harms that belong to the stack and not to one item: zero or less.

    The rules the items set off together, each charged once, and the harms that they
    share (``shared_parts_qaly``). The rules count at their expected loss, or, with
    ``n_rule_draws``, a rule that is a guess at the loss in each of that many draws.
    Draws give one value per draw. The other arguments are
    ``expected_stack_interaction_qaly``'s.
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
    return harm + shared_parts_qaly(
        item_ids, catalog_entries, item_shared_parts, item_active_years, active_years
    )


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
    item_shared_parts: Optional[Mapping[str, Mapping[str, float]]] = None,
    counted_twice: Literal["all", "losses", "nothing"] = "all",
) -> Tuple[float, List[dict]]:
    """
    Return expected stack-level interaction QALYs and the details behind them.

    Three parts: the harm rules several items trigger together (each evaluated
    once for the whole stack), the overlap of benefits in one domain, and what the
    items' own values, added up, count twice of the parts that they share.

    ``catalog_entries`` are the catalog's own entries: the harm guard
    (``harm_annotations``) is applied here, as in the single-item estimates.
    ``item_qalys`` are the items' gains, before their harms; without them there is
    no overlap. ``extra_tags`` are interaction tags from outside the stack.

    ``item_shared_parts`` are the items' own means of the parts that they share
    (``counted_parts``). A stack whose items share something needs them. What the stack
    counts at another item comes off here, with its sign, and it's no gain that could
    overlap. ``counted_twice`` says what the values that this is added to count for each
    item: ``"losses"`` where shared gains are in a joint hazard ratio
    (``combination.stack_mortality_hr``), and ``"nothing"`` where shared parts are left
    out of them.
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
    years = _years_taken(item_ids, catalog_entries, item_active_years, active_years)
    holders = counted_parts(item_ids, catalog_entries, item_shared_parts, years)
    taken_off: Dict[str, float] = {}
    item_qalys = dict(item_qalys or {})
    for item_id in years:
        for group, part in (item_shared_parts or {}).get(item_id, {}).items():
            if holders[group] == item_id:
                continue
            left = item_qalys.get(item_id, 0.0) - max(part, 0.0)
            # Sums round. The rest of an item with nothing else to it is no gain.
            item_qalys[item_id] = left if left > 1e-12 else 0.0
            if counted_twice != "nothing":
                off = part if counted_twice == "all" else min(part, 0.0)
                taken_off[group] = taken_off.get(group, 0.0) - off
    for group, qaly in taken_off.items():
        if qaly == 0.0:
            continue
        harm += qaly
        sharing = sorted(i for i in years if group in item_shared_parts[i])
        details.append(
            {
                "id": f"shared:{group}",
                "description": "Several items share this, and it counts once.",
                "requires_tags": [],
                "matched_tag_count": len(sharing),
                "item_ids": sharing,
                "penalty_qaly": qaly,
            }
        )
    overlap, overlap_details = _expected_benefit_overlap_qaly(
        item_ids=item_ids,
        catalog_entries=catalog_entries,
        item_qalys=item_qalys,
        exposure_weights=survival * discount,
        years=years,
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
    item_shared_parts: Optional[Mapping[str, Mapping[str, float]]] = None,
):
    """Create a callable suitable for the greedy portfolio optimizer.

    The optimizer multiplies hazard ratios, so it counts a shared gain in deaths once
    itself (``combination.stack_mortality_hr``). A shared loss adds up there.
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
            item_shared_parts=item_shared_parts,
            counted_twice="losses",
        )
        return penalty

    return _penalty
