"""
Intervention Combination Module

Combines multiple interventions with interaction adjustments.
Uses multiplicative hazard ratio model with overlap corrections.
"""

import math
import zlib
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from .intervention import (
    HarmEffect,
    Intervention,
    MortalityEffect,
    rule_active_years,
    shared_part_holders,
)
from .profile import (
    Profile,
    get_intervention_modifier,
)
from .simulate import SimulationResult, active_years_curve, simulate_qaly_profile

# =============================================================================
# INTERVENTION OVERLAP MATRIX
# =============================================================================

# Interventions that share mechanisms get overlap penalties
# Value represents the fraction of the weaker intervention's effect retained
# when the stronger one is already applied (1.0 = fully additive, 0.0 = fully redundant)

OVERLAP_MATRIX: Dict[Tuple[str, str], float] = {
    # Exercise interventions overlap substantially
    (
        "walking_30min_daily",
        "daily_exercise_moderate",
    ): 0.4,  # Walking is subset of moderate exercise
    ("daily_exercise_moderate", "walking_30min_daily"): 0.4,
    ("walking_30min_daily", "strength_training"): 0.8,  # Different mechanisms
    ("strength_training", "walking_30min_daily"): 0.8,
    (
        "daily_exercise_moderate",
        "strength_training",
    ): 0.7,  # Some overlap in fitness benefits
    ("strength_training", "daily_exercise_moderate"): 0.7,
    # Diet overlaps
    ("mediterranean_diet", "fish_oil_supplement"): 0.5,  # Mediterranean includes fish
    ("fish_oil_supplement", "mediterranean_diet"): 0.5,
    # Stress/mental health overlaps
    ("meditation_daily", "sleep_8_hours"): 0.8,  # Both affect stress, some overlap
    ("sleep_8_hours", "meditation_daily"): 0.8,
    # Exercise affects sleep
    ("daily_exercise_moderate", "sleep_8_hours"): 0.85,
    ("sleep_8_hours", "daily_exercise_moderate"): 0.85,
    ("walking_30min_daily", "sleep_8_hours"): 0.9,
    ("sleep_8_hours", "walking_30min_daily"): 0.9,
}


def get_overlap_factor(intervention_a: str, intervention_b: str) -> float:
    """
    Get the overlap factor between two interventions.

    Returns the fraction of intervention_b's effect retained when
    intervention_a is already applied.

    Args:
        intervention_a: ID of first intervention (already applied)
        intervention_b: ID of second intervention (being added)

    Returns:
        Overlap factor (1.0 = fully additive, 0.0 = fully redundant)
    """
    return OVERLAP_MATRIX.get((intervention_a, intervention_b), 1.0)


@dataclass
class CombinedEffect:
    """Result of combining multiple interventions."""

    combined_hr: float  # Combined hazard ratio
    individual_hrs: Dict[str, float]  # HR for each intervention
    overlap_adjustments: Dict[Tuple[str, str], float]  # Overlap penalties applied
    effective_log_hrs: Dict[str, float]  # Each one's part of log(combined_hr)

    @property
    def relative_risk_reduction(self) -> float:
        """1 - HR, the relative risk reduction."""
        return 1.0 - self.combined_hr


def _shared_parts_once(interventions: List[Intervention]) -> List[Intervention]:
    """The members, each without what the stack counts at another one of them."""
    holders = shared_part_holders(
        part for member in interventions for part in member.shared_parts()
    )

    def counts(member: Intervention, group: Optional[str]) -> bool:
        return group is None or holders[group] == member.id

    return [
        replace(
            member,
            mortality=(
                member.mortality
                if member.mortality and counts(member, member.mortality.group)
                else None
            ),
            harm_model=[
                harm
                for harm in member.harm_model
                if counts(member, harm.dose_band_group)
            ],
        )
        for member in interventions
    ]


def combine_intervention_effects(
    interventions: List[Intervention],
    profile: Optional[Profile] = None,
    apply_overlap: bool = True,
) -> CombinedEffect:
    """
    Combine multiple intervention effects using multiplicative HR model.

    The model:
    1. Start with each intervention's hazard ratio, or 1.0 where another member already
       brings the effect on deaths that they share (``MortalityEffect.group``)
    2. Apply profile-specific effect modifiers (if profile provided)
    3. Apply overlap corrections for interventions with shared mechanisms: the strongest
       gain counts whole, and a weaker one for what the stronger ones leave of it
    4. Multiply all adjusted HRs

    The order of the list makes no difference.

    Args:
        interventions: List of Intervention objects to combine
        profile: Optional demographic profile for effect modifiers
        apply_overlap: Whether to apply overlap corrections

    Returns:
        CombinedEffect with combined HR and breakdown
    """
    if not interventions:
        return CombinedEffect(
            combined_hr=1.0,
            individual_hrs={},
            overlap_adjustments={},
            effective_log_hrs={},
        )

    if len({i.id for i in interventions}) < len(interventions):
        raise ValueError("An intervention can be in a combination only once")

    # Get base HRs with profile modifiers
    individual_hrs = {}
    for intervention in interventions:
        intervention.require_all_cause("a combination")
    for intervention in _shared_parts_once(interventions):
        # The all-cause HR lives on the mortality effect; a no-mortality
        # intervention contributes a neutral 1.0.
        base_hr = (
            intervention.mortality.hazard_ratio.mean
            if intervention.mortality is not None
            else 1.0
        )

        if profile is not None:
            # Apply effect modifier
            modifier = get_intervention_modifier(profile, intervention.category)
            # Modifier adjusts the effect (log HR), not the HR directly
            # HR_modified = exp(log(HR) * modifier)
            log_hr = np.log(base_hr)
            adjusted_log_hr = log_hr * modifier
            base_hr = np.exp(adjusted_log_hr)

        individual_hrs[intervention.id] = base_hr

    # Calculate combined log HR with overlap adjustments
    overlap_adjustments = {}
    intervention_ids = sorted(
        individual_hrs, key=lambda id_: (individual_hrs[id_], id_)
    )

    # Track effective log HRs
    effective_log_hrs = {}

    for i, item_id in enumerate(intervention_ids):
        log_hr = np.log(individual_hrs[item_id])

        # Overlap is about shared gains: a harm to survival stays whole, and an
        # item without a gain takes nothing from the others.
        if apply_overlap and i > 0 and log_hr < 0:
            # Apply overlap corrections for all stronger interventions
            cumulative_overlap = 1.0
            for j in range(i):
                prev_id = intervention_ids[j]
                if individual_hrs[prev_id] >= 1.0:
                    continue
                overlap = get_overlap_factor(prev_id, item_id)
                if overlap < 1.0:
                    overlap_adjustments[(prev_id, item_id)] = overlap
                cumulative_overlap *= overlap

            log_hr *= cumulative_overlap

        effective_log_hrs[item_id] = log_hr

    # Sum log HRs
    total_log_hr = sum(effective_log_hrs.values())

    combined_hr = np.exp(total_log_hr)

    # Cap at reasonable minimum (can't reduce mortality by more than 90%)
    if combined_hr < 0.10:
        combined_hr = 0.10
        kept = np.log(combined_hr) / total_log_hr
        effective_log_hrs = {id_: v * kept for id_, v in effective_log_hrs.items()}

    return CombinedEffect(
        combined_hr=combined_hr,
        individual_hrs=individual_hrs,
        overlap_adjustments=overlap_adjustments,
        effective_log_hrs=effective_log_hrs,
    )


# =============================================================================
# COMBINED QALY SIMULATION
# =============================================================================


def combined_harm_model(interventions: List[Intervention]) -> List[HarmEffect]:
    """Every member's own harms, each for as long as the member is taken.

    An exposure counts once, at its highest dose band (``shared_part_holders``).
    """
    return [
        replace(harm, charged_years=member.taken_years)
        for member in _shared_parts_once(interventions)
        for harm in member.harm_model
    ]


@dataclass
class _StackHazard:
    """A stack's causal hazard ratio: each member's log ratio times its own causal share.

    Judgment: one random number per simulation sets every share, each at that
    quantile of the member's own prior. So members with the same prior have the same
    share, and a member's share doesn't depend on its place in the stack. A member's
    ``MortalityEffect.carry_over`` multiplies its log ratio by a draw of its own, from
    random numbers that go by its id.
    """

    members: List[Intervention]
    # The log ratios of the members who are still taken, until each year in which one of
    # them stops (None: for life).
    log_hrs_until: List[Tuple[Optional[float], Mapping[str, float]]]
    type: str = "stack"

    @property
    def changes_by_year(self) -> bool:
        return any(until is not None for until, _ in self.log_hrs_until)

    def _ratios(self, n: int, random_state: np.random.Generator) -> List[np.ndarray]:
        """The stack's ratio in each stretch of ``log_hrs_until``."""
        quantiles = random_state.uniform(size=n)
        seed = int(random_state.integers(2**32))
        shares = {}
        # In one order, because sums round.
        for member in sorted(self.members, key=lambda member: member.id):
            prior = member.confounding_prior
            share = np.ones(n) if prior is None else prior.quantile(quantiles)
            if member.mortality is not None and member.mortality.carry_over is not None:
                own = np.random.default_rng([seed, zlib.crc32(member.id.encode())])
                share = share * member.mortality.carry_over.sample(n, random_state=own)
            shares[member.id] = share
        return [
            np.exp(sum(log_hrs[id_] * shares[id_] for id_ in shares if id_ in log_hrs))
            for _, log_hrs in self.log_hrs_until
        ]

    def sample(self, n: int, random_state: np.random.Generator) -> np.ndarray:
        """The ratio while every member is taken."""
        return self._ratios(n, random_state)[0]

    def sample_by_year(
        self, n: int, random_state: np.random.Generator, n_years: int
    ) -> np.ndarray:
        """One column a year. In a year with a stop, each side counts for its part."""
        ratio, before = np.ones((n, n_years)), np.zeros(n_years)
        stretches = zip(self.log_hrs_until, self._ratios(n, random_state))
        for (until, _), stretch_ratio in stretches:
            curve = active_years_curve(n_years, until)
            ratio += (curve - before) * (stretch_ratio - 1.0)[:, None]
            before = curve
        return ratio


def simulate_combined_qaly(
    interventions: List[Intervention],
    profile: Profile,
    n_simulations: int = 5000,
    discount_rate: float = 0.03,
    apply_overlap: bool = True,
    random_state: Optional[int] = None,
) -> SimulationResult:
    """
    Simulate QALY gains from a combination of interventions.

    This creates a synthetic "combined intervention" with the combined
    hazard ratio and runs the standard simulation. Every member's part of the
    observed hazard ratio is shrunk by that member's own confounding prior. The
    limit on the combined ratio applies before that, to what was observed. So at
    the limit, one more gain with a small causal share can lower a stack's value.
    The result for more than one member gives no causal fraction, because they may
    have different ones. It also takes the mean of each member's observed ratio, where
    a single item keeps the spread around it. So a stack's gain and chance of harm
    can't be compared exactly with those of one item: beside a member that has no
    effect on mortality, an item's gain can differ from its gain alone.

    The synthetic intervention carries every member's direct harms and the
    stack's interaction harms: its interaction tags are all members' tags
    together, and each distinct interaction rule (by id) is charged once, at
    its full stack-level size, when those tags trigger it. That is the
    stack-level convention of
    :func:`optiqal.stack_interactions.expected_stack_interaction_qaly`; charging
    each carrier of a shared rule would count the one stack harm repeatedly.
    Harms that are dose bands of one exposure (``HarmEffect.dose_band_group``)
    are likewise charged once, at the band with the highest relative risk. And one
    effect on deaths that members share (``MortalityEffect.group``) counts once.

    A member's effect on deaths and its harms end when it does
    (``Intervention.taken_years``). From then on, overlap and the limit are those of
    the members that are left. The joint HR applies from the first year: members'
    onset, ramp-up and decay timing is not carried into the combined effect. The result's
    cost and quality-of-life factors are those of something taken for life.

    Args:
        interventions: List of interventions to combine
        profile: Demographic profile
        n_simulations: Number of Monte Carlo samples
        discount_rate: Annual discount rate for future QALYs
        apply_overlap: Whether to apply overlap corrections
        random_state: Random seed for reproducibility

    Returns:
        SimulationResult with combined QALY estimate
    """
    if not interventions:
        raise ValueError("Must provide at least one intervention")

    if len(interventions) == 1:
        # Single intervention - use standard simulation
        return simulate_qaly_profile(
            interventions[0],
            profile,
            n_simulations=n_simulations,
            discount_rate=discount_rate,
            random_state=random_state,
        )

    # Combine effects, for those who are still taken until each stop
    def years(member: Intervention) -> float:
        return math.inf if member.taken_years is None else member.taken_years

    log_hrs_until = [
        (
            None if stop == math.inf else stop,
            combine_intervention_effects(
                [member for member in interventions if years(member) >= stop],
                profile,
                apply_overlap=apply_overlap,
            ).effective_log_hrs,
        )
        for stop in sorted({years(member) for member in interventions})
    ]

    # The first intervention is only the template: everything that the
    # simulation reads is set below.
    combined_intervention = deepcopy(interventions[0])
    combined_intervention.id = "+".join(i.id for i in interventions)
    combined_intervention.name = " + ".join(i.name for i in interventions)
    # The simulator derives the per-pathway split from cause fractions
    # internally, so there is no separate cause_pathways field to merge.
    combined_intervention.mortality = (
        MortalityEffect(hazard_ratio=_StackHazard(interventions, log_hrs_until))
        if any(log_hrs_until[0][1].values())
        else None
    )
    combined_intervention.confounding_prior = None  # in the hazard ratio already
    combined_intervention.taken_years = None  # in the hazard ratio and the harms
    # In one order, because each harm takes the next random numbers.
    in_order = sorted(interventions, key=lambda member: member.id)
    combined_intervention.harm_model = deepcopy(combined_harm_model(in_order))
    # All members' tags together are the tag context each member sees inside
    # the stack. Rules are deduplicated by id so a rule several members carry
    # is charged once; the synthetic intervention stands for every contributor,
    # so a rule's split allocation would only shrink that single stack-level
    # charge and is set to the whole-rule "per_item" charge instead.
    combined_intervention.interaction_tags = [
        tag for member in interventions for tag in member.interaction_tags
    ]
    stack_rules = {}
    for member in in_order:
        for rule in member.interaction_rules:
            if rule.id in stack_rules:
                continue
            stack_rules[rule.id] = replace(
                deepcopy(rule),
                allocation="per_item",
                charged_years=rule_active_years(
                    rule, [(i.taken_years, i.interaction_tags) for i in interventions]
                ),
            )
    combined_intervention.interaction_rules = list(stack_rules.values())

    # Run simulation with combined intervention. combine_intervention_effects
    # already baked each intervention's profile effect-modifier into
    # combined_hr, so we skip modifier application here to avoid double-counting
    # it (and to avoid applying interventions[0]'s category modifier to the
    # whole stack). The profile is still needed for baseline mortality.
    return simulate_qaly_profile(
        combined_intervention,
        profile,
        n_simulations=n_simulations,
        discount_rate=discount_rate,
        random_state=random_state,
        apply_intervention_modifier=False,
    )


# =============================================================================
# OPTIMAL PORTFOLIO SELECTION
# =============================================================================
#
# Every greedy optimizer below scans its candidates in sorted-id order and
# replaces the incumbent best only on a strict improvement, so an exact tie
# goes to the first id in sorted order. (Scanning the candidate set directly
# let ties, and through interactions and exclusive groups the final totals,
# depend on PYTHONHASHSEED.) Each optimizer also accepts ``exclusive_groups``
# mapping an id to a mutually exclusive group: a candidate is skipped while
# another member of its group is selected, preselected members included.


def _taken_exclusive_groups(
    item_ids: List[str],
    exclusive_groups: Optional[Dict[str, str]],
) -> set[str]:
    """Exclusive groups already represented among ``item_ids``."""
    if not exclusive_groups:
        return set()
    return {
        exclusive_groups[item_id]
        for item_id in item_ids
        if exclusive_groups.get(item_id)
    }


def _blocked_by_exclusive_group(
    candidate_id: str,
    taken_groups: set[str],
    exclusive_groups: Optional[Dict[str, str]],
) -> bool:
    """Whether another member of ``candidate_id``'s group is already selected."""
    if not exclusive_groups:
        return False
    group = exclusive_groups.get(candidate_id)
    return bool(group) and group in taken_groups


def stack_mortality_hr(
    item_ids: Iterable[str],
    item_mortality_hrs: Mapping[str, float],
    mortality_groups: Optional[Mapping[str, str]] = None,
) -> float:
    """The items' hazard ratios multiplied, one effect that several share taken once.

    ``mortality_groups`` gives the group of an item that has one
    (``MortalityEffect.group``). The items of a group have the same ratio.
    """
    combined_hr = 1.0
    counted = set()
    for item_id in item_ids:
        group = (mortality_groups or {}).get(item_id)
        if group is not None:
            if group in counted:
                continue
            counted.add(group)
        combined_hr *= item_mortality_hrs.get(item_id, 1.0)
    return combined_hr


def _saturate_total_qaly(
    raw_total: float, ceiling: Optional[float], losses: float = 0.0
) -> float:
    """Soft-cap a portfolio's QALY gains at ``ceiling`` with a concave saturation.

    Uses ``saturated = ceiling * (1 - exp(-gains/ceiling))``. At small gains the
    saturation is near-linear (slope 1), and as gains → ∞ it approaches
    ``ceiling``. This encodes the biological reality that no stack of
    supplements can add unbounded QALYs — the human lifespan imposes a ceiling
    that greedy additive models don't respect.

    ``raw_total`` is net of ``losses``, the QALYs (zero or more) the portfolio's
    harms take away. The ceiling is about gains, so losses come off whole.

    When ``ceiling`` is None (or non-positive), returns ``raw_total`` unchanged.
    """
    gains = raw_total + losses
    if ceiling is None or ceiling <= 0 or gains <= 0:
        return float(raw_total)
    return float(ceiling * (1.0 - np.exp(-gains / ceiling)) - losses)


# Two stacks worth the same can differ by about 1e-16 QALYs once their parts are
# added up. This is the least the searches count: 30 microseconds of life.
SMALLEST_MARGINAL_QALY = 1e-12


def _marginal_qaly(candidate_total: float, current_total: float) -> float:
    """What a step adds to a stack, zero if it could be rounding alone."""
    marginal = candidate_total - current_total
    return marginal if abs(marginal) >= SMALLEST_MARGINAL_QALY else 0.0


def find_optimal_portfolio_with_costs(
    single_qalys: Dict[str, float],
    annual_costs: Dict[str, float],
    cost_values: Optional[Dict[str, float]] = None,
    wtp: float = 200_000,
    horizon_years: float = 40,
    max_interventions: int = 50,
    exclude: Optional[List[str]] = None,
    preselected: Optional[List[str]] = None,
    stack_interaction_penalty_fn: Optional[Callable[[List[str]], float]] = None,
    marginal_cost_value_fn: Optional[Callable[[List[str], str], float]] = None,
    total_annual_cost_fn: Optional[Callable[[List[str]], float]] = None,
    portfolio_qaly_ceiling: Optional[float] = None,
    item_mortality_hrs: Optional[Dict[str, float]] = None,
    item_qol_qalys: Optional[Dict[str, float]] = None,
    mortality_qaly_fn: Optional[Callable[[float], float]] = None,
    mortality_groups: Optional[Mapping[str, str]] = None,
    exclusive_groups: Optional[Dict[str, str]] = None,
    stack_loss_fn: Optional[Callable[[List[str]], float]] = None,
    products: Optional[Mapping[str, str]] = None,
) -> List[Dict]:
    """
    Find optimal portfolio using cost-aware greedy selection.

    When ``item_mortality_hrs``, ``item_qol_qalys`` and ``mortality_qaly_fn`` are
    supplied, a stack's mortality QALYs are computed by combining the per-item
    all-cause hazard ratios multiplicatively (one joint survival integration via
    ``mortality_qaly_fn``) and adding the non-mortality (QoL/harm) QALYs across
    items. ``mortality_groups`` names items that share one effect on deaths, which
    counts once (``stack_mortality_hr``). This avoids double-counting the shared
    baseline survival that summing per-item totals (the ``single_qalys`` fallback)
    introduces.

    At each step, adds the intervention with highest marginal net value,
    accounting for:
    - Explicit stack interaction penalties on the QALY side
    - Monetary cost vs willingness-to-pay

    When no single intervention has positive marginal net value, the ones that
    come in one of ``products`` are tried together: a product's first item pays
    for all of it, so each can lose alone while the product is worth buying.
    They are added best first, and the best point on the way is taken. Stops at
    ``max_interventions``, or when neither a single item nor a product tried
    this way has positive marginal net value. Exact ties in marginal net value
    go to the first id in sorted order, and between products to the one whose first
    available item sorts first. The search is greedy, so another stack
    may still be better. So may a set of one product's items that this order
    skips, where items interact, or harm, or need the product for longer.

    Args:
        single_qalys: Dict mapping intervention ID to single QALY gain
        annual_costs: Dict mapping intervention ID to annual recurring cost ($)
        cost_values: Dict mapping intervention ID to the cost value used in
            net value calculations (e.g. discounted lifetime cost). Defaults to
            annual_cost * horizon_years for backward compatibility.
        wtp: Willingness-to-pay per QALY ($/QALY)
        horizon_years: Planning horizon in years
        max_interventions: Maximum number of interventions added
        exclude: Intervention IDs to exclude
        preselected: Intervention IDs already selected before greedy ranking
        marginal_cost_value_fn: Optional callback returning the incremental cost
            value of adding `candidate_id` given `selected_ids`. Use for shared
            product pricing so second ingredients from the same bottle are not
            charged again.
        total_annual_cost_fn: Optional callback returning actual annual spend for
            the selected stack.
        exclusive_groups: Optional map from intervention ID to a mutually
            exclusive group. A candidate is skipped while another member of
            its group is selected, preselected members included.
        portfolio_qaly_ceiling: Optional soft cap on the selected stack's gains.
        stack_loss_fn: Callback returning the QALYs (zero or more) that the harms
            of a set of items take away, already netted in the inputs above. The
            ceiling leaves them whole, so it needs this: a net value cannot say
            how much of it is loss.
        products: Optional map from intervention ID to the product it can only
            be bought in. `marginal_cost_value_fn` and `total_annual_cost_fn`
            are then required, because only they can charge a product once: the
            item prices alone would count it for every item.

    Returns:
        List of dicts with step, added_intervention (the step's first item),
        added_interventions (all of them), marginal_qaly, marginal_net_value,
        total_qaly, total_cost_value, total_annual_cost, interaction_penalty_qaly
        and the fields these are worked out from
    """
    if portfolio_qaly_ceiling is not None and stack_loss_fn is None:
        raise ValueError("portfolio_qaly_ceiling needs stack_loss_fn")
    if products and (marginal_cost_value_fn is None or total_annual_cost_fn is None):
        raise ValueError(
            "products need marginal_cost_value_fn and total_annual_cost_fn: item "
            "prices alone would charge a product once for every item in it"
        )
    preselected = [
        item_id for item_id in (preselected or []) if item_id in single_qalys
    ]
    exclude = set(exclude or []) | set(preselected)
    available = set(single_qalys.keys()) - exclude
    cost_values = cost_values or {
        intervention_id: annual_cost * horizon_years
        for intervention_id, annual_cost in annual_costs.items()
    }
    selected: List[str] = preselected.copy()
    portfolio_path: List[Dict] = []
    penalty_cache: Dict[tuple[str, ...], float] = {}
    _hazard_aware = (
        mortality_qaly_fn is not None
        and item_mortality_hrs is not None
        and item_qol_qalys is not None
    )

    def _base_total_qaly(item_ids: List[str]) -> float:
        if _hazard_aware:
            combined_hr = stack_mortality_hr(
                item_ids, item_mortality_hrs, mortality_groups
            )
            qol_total = sum(item_qol_qalys.get(s, 0.0) for s in item_ids)
            return float(mortality_qaly_fn(combined_hr)) + qol_total
        return sum(single_qalys[s] for s in item_ids)

    def _interaction_penalty(item_ids: List[str]) -> float:
        if stack_interaction_penalty_fn is None:
            return 0.0
        key = tuple(sorted(item_ids))
        if key not in penalty_cache:
            penalty_cache[key] = float(stack_interaction_penalty_fn(item_ids))
        return penalty_cache[key]

    def _capped_qaly(raw_total: float, item_ids: List[str]) -> float:
        if portfolio_qaly_ceiling is None or stack_loss_fn is None:
            return raw_total
        return _saturate_total_qaly(
            raw_total, portfolio_qaly_ceiling, float(stack_loss_fn(item_ids))
        )

    def _total_cost_value(item_ids: List[str]) -> float:
        if marginal_cost_value_fn is None:
            return sum(cost_values.get(item_id, 0.0) for item_id in item_ids)

        total = 0.0
        running: List[str] = []
        for item_id in item_ids:
            total += float(marginal_cost_value_fn(running.copy(), item_id))
            running.append(item_id)
        return total

    def _total_annual_cost(item_ids: List[str]) -> float:
        if total_annual_cost_fn is not None:
            return float(total_annual_cost_fn(item_ids))
        return float(sum(annual_costs.get(item_id, 0.0) for item_id in item_ids))

    def _state(item_ids: List[str]) -> Dict[str, float]:
        interaction = _interaction_penalty(item_ids)
        raw_qaly = _base_total_qaly(item_ids) + interaction
        return {
            "interaction": interaction,
            "raw_qaly": raw_qaly,
            "qaly": _capped_qaly(raw_qaly, item_ids),
            "cost": _total_cost_value(item_ids),
        }

    def _net_gain(state: Dict[str, float], current: Dict[str, float]) -> float:
        return _marginal_qaly(state["qaly"], current["qaly"]) * wtp - (
            state["cost"] - current["cost"]
        )

    def _best_addition(
        candidates: Iterable[str], added: List[str], current: Dict[str, float]
    ) -> Optional[Tuple[float, List[str], Dict[str, float]]]:
        """The candidate that leaves the most net value over ``current``."""
        held = selected + added
        taken_groups = _taken_exclusive_groups(held, exclusive_groups)
        best = None
        for item_id in sorted(candidates):
            if _blocked_by_exclusive_group(item_id, taken_groups, exclusive_groups):
                continue
            state = _state(held + [item_id])
            net = _net_gain(state, current)
            if best is None or net > best[0]:
                best = (net, added + [item_id], state)
        return best

    def _best_product(
        current: Dict[str, float], room: int
    ) -> Optional[Tuple[float, List[str], Dict[str, float]]]:
        """The product items most worth buying together.

        Adds each product's items one by one, best first, and keeps the best
        point on the way. An item that adds nothing to that point is left out,
        as it would be in a step of its own.
        """
        best = None
        by_product: Dict[str, List[str]] = {}
        for item_id in sorted(available):
            if item_id in products:
                by_product.setdefault(products[item_id], []).append(item_id)
        # In the order of each product's first item ID, so ties go that way too.
        for items in by_product.values():
            left = set(items)
            added: List[str] = []
            product_best = None
            while left and len(added) < room:
                addition = _best_addition(left, added, current)
                if addition is None:
                    break
                added = addition[1]
                left.remove(added[-1])
                if product_best is None or _net_gain(addition[2], product_best[2]) > 0:
                    product_best = addition
            if product_best and (best is None or product_best[0] > best[0]):
                best = product_best
        return best

    while available and len(selected) - len(preselected) < max_interventions:
        current = _state(selected)
        best = _best_addition(available, [], current)
        if products and (best is None or best[0] <= 0):
            best = _best_product(
                current, max_interventions - (len(selected) - len(preselected))
            )
        if best is None or best[0] <= 0:
            break
        marginal_net, added, state = best

        selected.extend(added)
        available.difference_update(added)

        portfolio_path.append(
            {
                "step": len(portfolio_path) + 1,
                "added_intervention": added[0],
                "added_interventions": added,
                "marginal_qaly": _marginal_qaly(state["qaly"], current["qaly"]),
                "marginal_net_value": marginal_net,
                "marginal_interaction_qaly": (
                    state["interaction"] - current["interaction"]
                ),
                "interaction_penalty_qaly": state["interaction"],
                "total_qaly": state["qaly"],
                "total_raw_qaly": state["raw_qaly"],
                "portfolio_qaly_ceiling": portfolio_qaly_ceiling,
                "total_base_qaly": _base_total_qaly(selected),
                "marginal_cost_value": state["cost"] - current["cost"],
                "total_cost_value": state["cost"],
                "total_annual_cost": _total_annual_cost(selected),
                "preselected_interventions": preselected.copy(),
                "selected_interventions": selected.copy(),
            }
        )

    return portfolio_path


def rank_interventions_by_marginal_cost_per_qaly(
    single_qalys: Dict[str, float],
    annual_costs: Dict[str, float],
    cost_values: Optional[Dict[str, float]] = None,
    horizon_years: float = 40,
    max_interventions: int = 50,
    exclude: Optional[List[str]] = None,
    preselected: Optional[List[str]] = None,
    stack_interaction_penalty_fn: Optional[Callable[[List[str]], float]] = None,
    marginal_cost_value_fn: Optional[Callable[[List[str], str], float]] = None,
    total_annual_cost_fn: Optional[Callable[[List[str]], float]] = None,
    exclusive_groups: Optional[Dict[str, str]] = None,
    item_mortality_hrs: Optional[Dict[str, float]] = None,
    item_qol_qalys: Optional[Dict[str, float]] = None,
    mortality_qaly_fn: Optional[Callable[[float], float]] = None,
    mortality_groups: Optional[Mapping[str, str]] = None,
) -> List[Dict]:
    """
    Rank interventions by marginal cost-effectiveness without applying a WTP cutoff.

    When ``item_mortality_hrs``/``item_qol_qalys``/``mortality_qaly_fn`` are
    supplied, mortality QALYs combine multiplicatively on the hazard (one joint
    survival integration) rather than summing per-item totals, avoiding the
    shared-survival double-count.

    At each step, add the remaining intervention with the lowest positive
    marginal cost per QALY, after explicit interaction penalties and shared
    product pricing. Stop when no remaining intervention has positive marginal
    QALY. Equal ratios go to the larger marginal QALY; exact ties in both go
    to the first id in sorted order. A candidate whose ``exclusive_groups``
    group already has a selected member (preselected included) is skipped.
    """
    preselected = [
        item_id for item_id in (preselected or []) if item_id in single_qalys
    ]
    exclude = set(exclude or []) | set(preselected)
    available = set(single_qalys.keys()) - exclude
    cost_values = cost_values or {
        intervention_id: annual_cost * horizon_years
        for intervention_id, annual_cost in annual_costs.items()
    }
    selected: List[str] = preselected.copy()
    ranking: List[Dict] = []
    penalty_cache: Dict[tuple[str, ...], float] = {}
    _hazard_aware = (
        mortality_qaly_fn is not None
        and item_mortality_hrs is not None
        and item_qol_qalys is not None
    )

    def _base_total_qaly(item_ids: List[str]) -> float:
        if _hazard_aware:
            combined_hr = stack_mortality_hr(
                item_ids, item_mortality_hrs, mortality_groups
            )
            qol_total = sum(item_qol_qalys.get(s, 0.0) for s in item_ids)
            return float(mortality_qaly_fn(combined_hr)) + qol_total
        return sum(single_qalys[s] for s in item_ids)

    def _interaction_penalty(item_ids: List[str]) -> float:
        if stack_interaction_penalty_fn is None:
            return 0.0
        key = tuple(sorted(item_ids))
        if key not in penalty_cache:
            penalty_cache[key] = float(stack_interaction_penalty_fn(item_ids))
        return penalty_cache[key]

    def _total_cost_value(item_ids: List[str]) -> float:
        if marginal_cost_value_fn is None:
            return sum(cost_values.get(item_id, 0.0) for item_id in item_ids)

        total = 0.0
        running: List[str] = []
        for item_id in item_ids:
            total += float(marginal_cost_value_fn(running.copy(), item_id))
            running.append(item_id)
        return total

    def _total_annual_cost(item_ids: List[str]) -> float:
        if total_annual_cost_fn is not None:
            return float(total_annual_cost_fn(item_ids))
        return float(sum(annual_costs.get(item_id, 0.0) for item_id in item_ids))

    while available and len(ranking) < max_interventions:
        current_total_qaly = _base_total_qaly(selected) + _interaction_penalty(selected)
        current_interaction_penalty = _interaction_penalty(selected)
        current_total_cost_value = _total_cost_value(selected)
        taken_groups = _taken_exclusive_groups(selected, exclusive_groups)

        best_id = None
        best_ratio = float("inf")
        best_marginal_qaly = 0.0
        best_total_qaly = current_total_qaly
        best_interaction_penalty = current_interaction_penalty
        best_marginal_interaction = 0.0
        best_total_cost_value = current_total_cost_value
        best_marginal_cost_value = 0.0

        for int_id in sorted(available):
            if _blocked_by_exclusive_group(int_id, taken_groups, exclusive_groups):
                continue
            candidate_selected = selected + [int_id]
            candidate_base_total_qaly = _base_total_qaly(candidate_selected)
            candidate_interaction_penalty = _interaction_penalty(candidate_selected)
            candidate_total_qaly = (
                candidate_base_total_qaly + candidate_interaction_penalty
            )
            marginal_qaly = _marginal_qaly(candidate_total_qaly, current_total_qaly)
            if marginal_qaly <= 0:
                continue

            candidate_total_cost_value = _total_cost_value(candidate_selected)
            marginal_cost_value = candidate_total_cost_value - current_total_cost_value
            if marginal_cost_value <= 0:
                ratio = 0.0
            else:
                ratio = marginal_cost_value / marginal_qaly

            if ratio < best_ratio or (
                ratio == best_ratio and marginal_qaly > best_marginal_qaly
            ):
                best_id = int_id
                best_ratio = ratio
                best_marginal_qaly = marginal_qaly
                best_total_qaly = candidate_total_qaly
                best_interaction_penalty = candidate_interaction_penalty
                best_marginal_interaction = (
                    candidate_interaction_penalty - current_interaction_penalty
                )
                best_total_cost_value = candidate_total_cost_value
                best_marginal_cost_value = marginal_cost_value

        if best_id is None:
            break

        selected.append(best_id)
        available.remove(best_id)
        ranking.append(
            {
                "step": len(ranking) + 1,
                "added_intervention": best_id,
                "marginal_qaly": best_marginal_qaly,
                "marginal_cost_per_qaly": best_ratio,
                "marginal_interaction_qaly": best_marginal_interaction,
                "interaction_penalty_qaly": best_interaction_penalty,
                "total_qaly": best_total_qaly,
                "total_base_qaly": _base_total_qaly(selected),
                "marginal_cost_value": best_marginal_cost_value,
                "total_cost_value": best_total_cost_value,
                "total_annual_cost": _total_annual_cost(selected),
                "preselected_interventions": preselected.copy(),
                "selected_interventions": selected.copy(),
            }
        )

    return ranking
