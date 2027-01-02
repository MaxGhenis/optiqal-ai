"""
High-level analysis orchestrator.

Ties together catalog simulation, portfolio optimization, bundle analysis,
and decision evaluation into a single `analyze()` call.
"""

from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
)

import numpy as np

from .bundles import marginal_purchase_cost, purchase_cost, recommend_bundles
from .catalog import (
    CATALOG,
    CatalogEntry,
    get_catalog,
    profile_for_stack,
    qaly_in_stack,
    simulate_catalog,
    simulate_catalog_entry,
    total_qaly_fields,
)
from .combination import (
    _saturate_total_qaly,
    find_optimal_portfolio_with_costs,
    stack_mortality_hr,
)
from .confounding import ConfoundingPrior, publication_bias_correct
from .defaults import (
    DEFAULT_COST_DISCOUNT_RATE,
    DEFAULT_QALY_DISCOUNT_RATE,
    validate_qaly_discount_rate,
)
from .intervention import Distribution, Intervention, MortalityEffect
from .product_composition import ProductChange, UnsupportedProductChangeError
from .profile import Profile
from .simulate import (
    QalyDraws,
    effective_hr_for_mortality_qaly,
    mortality_qaly_for_combined_hr,
)
from .sleep import (
    SleepBurdenEstimate,
    SleepMetrics,
    estimate_sleep_burden,
    sleep_baseline_mortality_multiplier,
    sleep_component_overlap_multipliers,
)
from .stack_interactions import (
    HarmQaly,
    build_stack_interaction_penalty_fn,
    shared_parts_qaly,
    stack_harm_qaly,
)


@dataclass
class AnalysisConfig:
    """Configuration for a complete supplement analysis."""

    profile: Profile
    wtp: float = 200_000  # Willingness-to-pay per QALY
    horizon_years: float = 40  # Used for QoL QALY calc; mortality uses survival curves
    qaly_discount_rate: float = DEFAULT_QALY_DISCOUNT_RATE
    cost_discount_rate: float = DEFAULT_COST_DISCOUNT_RATE
    pub_bias_shrinkage: float = 0.30
    # Soft cap on total portfolio QALY gain. Absent a ceiling, greedy
    # additive models can claim multi-QALY gains from supplement stacks that
    # exceed what primary-prevention CEA literature supports. A concave
    # saturation caps the gains at ~``portfolio_qaly_ceiling`` and leaves the
    # losses whole, so it can rank an item with a harm lower than its net value
    # does. Default ~3 QALY over 40 yrs for healthy adults.
    portfolio_qaly_ceiling: Optional[float] = 3.0
    n_simulations: int = 50_000
    random_state: int = 42
    categories: Optional[List[str]] = None  # Filter catalog; None = all
    # Interaction tags of what the person takes besides the stack given to
    # ``analyze``. A tag the stack's own items carry doesn't belong here.
    active_interaction_tags: Optional[List[str]] = None
    sleep_metrics: Optional[SleepMetrics] = None
    sleep_estimate: Optional[SleepBurdenEstimate] = None

    def __post_init__(self) -> None:
        self.qaly_discount_rate = validate_qaly_discount_rate(self.qaly_discount_rate)
        if self.sleep_estimate is None and self.sleep_metrics is not None:
            self.sleep_estimate = estimate_sleep_burden(self.sleep_metrics)

    def for_stack(self, current_ids: Collection[str]) -> "AnalysisConfig":
        profile = profile_for_stack(self.profile, current_ids)
        return self if profile is self.profile else replace(self, profile=profile)

    @property
    def sleep_overlap_multipliers(self) -> Optional[Dict[str, float]]:
        if self.sleep_estimate is None:
            return None
        return sleep_component_overlap_multipliers(self.sleep_estimate)

    @property
    def sleep_baseline_hazard_multiplier(self) -> float:
        return sleep_baseline_mortality_multiplier(self.sleep_estimate)


@dataclass
class Decision:
    """A specific stack change to evaluate."""

    type: Literal["add", "drop"]
    item_id: str
    label: str  # Human-readable description, e.g. "ADD: Glycine 2g ($40/yr)"
    # For ADD: the catalog item as simulate_catalog models it, overrides on top
    # For DROP: the exact negation of the ADD with the same overrides; the
    #   item's effect is negated and cost becomes savings. What only a start brings
    #   isn't given back
    override_hr: Optional[float] = None
    override_cost: Optional[float] = None
    override_qol: Optional[float] = None
    # Product quantities do not establish the catalog's modeled exposure contrast.
    # Supplying this field returns a typed unsupported error before simulation.
    product_change: Optional[ProductChange] = None

    def __post_init__(self) -> None:
        if self.product_change is not None and not isinstance(
            self.product_change, ProductChange
        ):
            raise ValueError("product_change must be a ProductChange or None")


@dataclass
class AnalysisResult:
    """Complete analysis output."""

    config: AnalysisConfig
    item_results: List[dict]  # Per-item simulation results
    item_results_by_id: Dict[str, dict]  # Same, keyed by ID
    portfolio: List[dict]  # Greedy portfolio steps
    bundle_recommendations: List[dict]  # Bundle analysis
    decisions: Optional[List[dict]] = None  # Decision evaluations
    current_stack_ids: List[str] = field(default_factory=list)
    current_stack_annual_cost: float = 0.0
    current_stack_total_qaly: float = 0.0

    @property
    def selected_ids(self) -> List[str]:
        """IDs selected by portfolio optimizer."""
        if not self.portfolio:
            return self.current_stack_ids.copy()
        return self.portfolio[-1]["selected_interventions"]

    @property
    def total_annual_cost(self) -> float:
        if not self.portfolio:
            return self.current_stack_annual_cost
        return self.portfolio[-1]["total_annual_cost"]

    @property
    def total_qaly(self) -> float:
        if not self.portfolio:
            return self.current_stack_total_qaly
        return self.portfolio[-1]["total_qaly"]

    @property
    def total_days(self) -> float:
        return self.total_qaly * 365.25


def _decision_has_mortality_arm(entry: CatalogEntry, decision: Decision) -> bool:
    """Whether the item a decision simulates carries a direct mortality arm.

    A QoL-only catalog entry carries none, so its mortality leg is exactly zero.
    An explicit ``override_hr`` is a mortality claim about the item, so a
    non-null override restores an arm the entry does not itself have; an
    override of exactly 1.0 is still null and stays exact. DROP negates the
    ADD with the same overrides, so the same rule applies to every type.
    """
    if entry.has_direct_mortality_effect:
        return True
    return decision.override_hr is not None and decision.override_hr != 1.0


def _decision_intervention(
    entry: CatalogEntry,
    decision: Decision,
    config: AnalysisConfig,
) -> Intervention:
    """The intervention a decision simulates: the catalog's, HR override on top.

    Starting from ``entry.to_intervention`` keeps everything the catalog
    simulation carries, including the harm model and the interaction tags and
    rules. ``override_hr`` replaces the HR mean with
    ``publication_bias_correct(override_hr, config.pub_bias_shrinkage)`` and
    keeps the entry's ``log_sd`` and confounding prior. It counts whole, beside whatever
    else is taken: the entry's ``study_of_others`` and ``deaths_group`` are about the
    entry's own study.
    """
    intervention = entry.to_intervention(
        config.pub_bias_shrinkage, profile=config.profile
    )
    intervention.require_all_cause("a decision")
    if decision.override_hr is None or not _decision_has_mortality_arm(entry, decision):
        return intervention
    hazard_ratio = Distribution(
        type="lognormal",
        params={
            "hr": publication_bias_correct(
                decision.override_hr, config.pub_bias_shrinkage
            ),
            "log_sd": entry.log_sd,
        },
    )
    mortality = (
        MortalityEffect(hazard_ratio=hazard_ratio)
        if intervention.mortality is None
        else replace(
            intervention.mortality,
            hazard_ratio=hazard_ratio,
            carry_over=None,
            group=None,
        )
    )
    return replace(
        intervention,
        mortality=mortality,
        confounding_prior=ConfoundingPrior(
            alpha=entry.conf_alpha, beta=entry.conf_beta
        ),
    )


def _decision_row(label: str, row: dict) -> dict:
    """Project a ``simulate_catalog_entry`` row onto the decision output keys.

    Every probability and interval here comes from the row, which computes
    them from the same total-QALY draws whose mean is ``total_qaly``.
    ``annual_cost`` and ``total_cost`` are what the choice adds to the yearly and
    the lifetime cost, and ``net_value`` is the row's ``gross_value``.
    """
    posterior_hr = row["hr_posterior_mean"]
    return {
        "name": label,
        "mort_qaly": row["mort_qaly"],
        "posterior_hr": float(posterior_hr) if posterior_hr is not None else 1.0,
        "harm_qaly": row["harm_qaly"],
        "direct_harm_qaly": row["direct_harm_qaly"],
        "interaction_harm_qaly": row["interaction_harm_qaly"],
        "qol_qaly": row["qol_qaly"],
        "qol_years": row["qol_years"],
        "sleep_qol_annual": row["sleep_qol_annual"],
        "sleep_qol_qaly": row["sleep_qol_qaly"],
        "total_qaly": row["total_qaly"],
        "days": row["days"],
        "annual_cost": row["effective_annual_cost"],
        "total_cost": row["total_cost"],
        "cost_per_qaly": row["cost_per_qaly"],
        "net_value": row["gross_value"],
        "p_benefit": row["p_benefit"],
        "p_harm": row["p_harm"],
        "expected_upside_days": row["expected_upside_days"],
        "expected_downside_days": row["expected_downside_days"],
        "ci_low": row["ci_low"],
        "ci_high": row["ci_high"],
        "net_qaly_ci": list(row["net_qaly_ci"]),
    }


# Decision fields that change sign under DROP: every QALY, day and money
# quantity. ``posterior_hr`` and ``qol_years`` describe the item rather than
# the change and are kept.
_DROP_NEGATED_FIELDS = (
    "mort_qaly",
    "harm_qaly",
    "direct_harm_qaly",
    "interaction_harm_qaly",
    "qol_qaly",
    "sleep_qol_annual",
    "sleep_qol_qaly",
    "total_qaly",
    "days",
    "annual_cost",
    "total_cost",
    "net_value",
)


def _negate_for_drop(add_row: dict) -> dict:
    """The DROP row: the exact negation of the ADD row on the same draws.

    That ADD row is for a person who takes the item already, because only that can
    be dropped. Dropping an item forgoes its whole effect, so the total-QALY change
    is ``-X`` draw by draw, where ``X`` are the ADD draws. Every QALY, day and
    cost quantity is negated (cost becomes savings), intervals are negated
    with their endpoints swapped, P(benefit) and P(harm) swap, and expected
    upside and downside are negated and swap. The fields are transformed from
    the ADD row rather than recomputed from ``-X``, so the identity is exact
    instead of holding only up to percentile-interpolation rounding.

    ``cost_per_qaly`` is None for DROP. Savings per QALY forgone is a
    south-west-quadrant ratio whose decision rule runs the other way (dropping
    pays when it exceeds the WTP), so it is not reported as a cost per QALY
    gained; ``net_value`` carries the decision.
    """
    row = dict(add_row)
    for key in _DROP_NEGATED_FIELDS:
        row[key] = -add_row[key]
    row["p_benefit"], row["p_harm"] = add_row["p_harm"], add_row["p_benefit"]
    row["expected_upside_days"] = -add_row["expected_downside_days"]
    row["expected_downside_days"] = -add_row["expected_upside_days"]
    row["ci_low"], row["ci_high"] = -add_row["ci_high"], -add_row["ci_low"]
    low, high = add_row["net_qaly_ci"]
    row["net_qaly_ci"] = [-high, -low]
    row["cost_per_qaly"] = None
    return row


def _decision_verdict(net_value: float) -> str:
    if net_value > 0:
        return "DO IT"
    if net_value > -2000:
        return "MARGINAL"
    return "SKIP"


# From an item's id and its own draws, the changes it makes to a known stack: to its
# harms (``stack_harm_qaly``), and to the deaths that its items share an effect on.
StackChangeFn = Callable[[str, QalyDraws], Tuple[HarmQaly, HarmQaly]]


def _join_stack(
    row: dict,
    qaly_draws: QalyDraws,
    stack_harm: HarmQaly,
    stack_deaths: HarmQaly,
    wtp: float,
) -> Tuple[dict, np.ndarray]:
    """The row and draws of an item simulated without rules, joining a stack.

    ``stack_harm`` takes the place of the item's own dose-band charges, and
    ``stack_deaths`` that of an effect on deaths that it shares.
    """
    draws = qaly_draws.own().net() + stack_harm + stack_deaths
    fields = total_qaly_fields(draws)
    total_qaly, total_cost = fields["total_qaly"], row["total_cost"]
    priced = total_qaly > 0 and row["effective_annual_cost"] > 0
    own_charges = qaly_draws.dose_band_charges.values()
    mean_harm = float(np.mean(stack_harm) - sum(np.mean(own) for own in own_charges))
    own_deaths = sum(np.mean(own) for own in qaly_draws.shared_deaths.values())
    return {
        **row,
        **fields,
        "mort_qaly": row["mort_qaly"] + float(np.mean(stack_deaths) - own_deaths),
        "harm_qaly": row["harm_qaly"] + mean_harm,
        "interaction_harm_qaly": mean_harm,
        "cost_per_qaly": total_cost / total_qaly if priced else None,
        "gross_value": total_qaly * wtp - total_cost,
    }, draws


def _simulate_entry(
    entry: CatalogEntry, config: AnalysisConfig, **changes: Any
) -> Tuple[dict, QalyDraws]:
    """``simulate_catalog_entry`` with the analysis's settings."""
    settings: Dict[str, Any] = {
        "n_simulations": config.n_simulations,
        "random_state": config.random_state,
        "pub_bias_shrinkage": config.pub_bias_shrinkage,
        "horizon_years": config.horizon_years,
        "qaly_discount_rate": config.qaly_discount_rate,
        "cost_discount_rate": config.cost_discount_rate,
        "wtp": config.wtp,
        "active_interaction_tags": config.active_interaction_tags,
        "sleep_estimate": config.sleep_estimate,
    }
    return simulate_catalog_entry(entry, config.profile, **{**settings, **changes})


def _added_costs(
    row: dict, others: Iterable[str] = (), rows: Mapping[str, dict] = {}
) -> Tuple[float, float]:
    """What buying the item adds to the yearly and lifetime cost of ``others``.

    ``rows`` are the others' rows. A catalog row prices an item sold only inside
    a product at its share of the product. Nobody can buy the share: the first
    item of a product costs the whole product, and the next one costs nothing
    more a year.
    """
    item_id = row["id"]
    rows = {**rows, item_id: row}
    annual, lifetime = (
        marginal_purchase_cost(others, item_id, rows, key)
        for key in ("effective_annual_cost", "total_cost")
    )
    return annual, lifetime


def _charge_purchase(row: dict, costs: Tuple[float, float], wtp: float) -> dict:
    """The row at a yearly and a lifetime cost."""
    annual_cost, total_cost = costs
    total_qaly = row["total_qaly"]
    return {
        **row,
        "effective_annual_cost": annual_cost,
        "total_cost": total_cost,
        "cost_per_qaly": (
            total_cost / total_qaly if total_qaly > 0 and total_cost > 0 else None
        ),
        "gross_value": total_qaly * wtp - total_cost,
    }


def _evaluate_decision(
    decision: Decision,
    config: AnalysisConfig,
    entries: Mapping[str, CatalogEntry] = CATALOG,
    stack_change_fn: Optional[StackChangeFn] = None,
    stack_cost_fn: Callable[[dict], Tuple[float, float]] = _added_costs,
    current_ids: Collection[str] = (),
) -> Tuple[dict, np.ndarray]:
    """Evaluate one decision; return its row and its total-QALY draws.

    The draws are the per-simulation change in total QALYs the decision
    causes (negated for DROP); the row's point estimate is their mean and its
    probabilities and intervals describe them. ``evaluate_decisions`` describes
    the two callbacks and ``current_ids``.
    """
    entry = entries.get(decision.item_id)
    if entry is None:
        raise ValueError(f"Unknown catalog item: {decision.item_id}")
    if decision.type not in ("add", "drop"):
        raise ValueError(f"Unknown decision type: {decision.type}")
    cost_override = decision.override_cost

    intervention = _decision_intervention(entry, decision, config)
    overrides = {
        "annual_qol_override": decision.override_qol,
        "annual_cost_override": cost_override,
        # Nobody drops what they don't take.
        "already_taken": decision.type == "drop" or entry.id in current_ids,
    }
    if stack_change_fn is None:
        catalog_row, qaly_draws = _simulate_entry(
            entry, config, intervention=intervention, **overrides
        )
        draws = qaly_draws.net()
    else:
        # The stack's rules, one the item sets off alone included, are the stack harm.
        catalog_row, qaly_draws = _simulate_entry(
            entry,
            config,
            intervention=replace(intervention, interaction_rules=[]),
            **overrides,
        )
        catalog_row, draws = _join_stack(
            catalog_row,
            qaly_draws,
            *stack_change_fn(entry.id, qaly_draws),
            config.wtp,
        )
    if cost_override is None:
        catalog_row = _charge_purchase(
            catalog_row, stack_cost_fn(catalog_row), config.wtp
        )
    row = _decision_row(decision.label, catalog_row)
    if decision.type == "drop":
        row = _negate_for_drop(row)
        draws = -draws

    row["decision_type"] = decision.type
    row["item_id"] = decision.item_id
    row["label"] = decision.label
    row["verdict"] = _decision_verdict(row["net_value"])
    return row, draws


def _require_catalog_decisions(decisions: List[Decision]) -> None:
    for decision in decisions:
        if decision.product_change is not None:
            raise UnsupportedProductChangeError(decision.product_change)


def evaluate_decisions(
    decisions: List[Decision],
    config: AnalysisConfig,
    catalog_entries: Mapping[str, CatalogEntry] = CATALOG,
    stack_change_fn: Optional[StackChangeFn] = None,
    stack_cost_fn: Callable[[dict], Tuple[float, float]] = _added_costs,
    current_ids: Collection[str] = (),
) -> List[dict]:
    """
    Evaluate specific add and drop decisions.

    ADD: Simulate the item exactly as ``simulate_catalog`` does (same draws,
    harm model and interaction rules), with any overrides applied on top, and
    compute net value. With no overrides and no known stack, the row matches,
    field for field, the row ``simulate_catalog`` gives for the item's entry in
    ``catalog_entries`` (default: the shipped catalog), but for the price of an
    item sold only inside a product.
    A drop reverses the value of the item for someone already taking it.
    Cost becomes savings. Harms that only a start brings are already past.
    Dropping a statin implies current treatment even without a list of items.

    ``stack_change_fn`` gives the changes an item makes to a known stack
    (``StackChangeFn``). For the harms, these are the rules it sets off, and its
    dose-band charges as far as the stack doesn't bear them already. An effect on deaths
    that it shares with an item of the stack adds nothing. The row's ``interaction_harm_qaly`` is what
    this adds to the item's own harms on average: positive where the stack bears
    part of them. Without a known stack, it is the item's own share of the rules
    that ``config.active_interaction_tags`` sets off. How the stack's benefits overlap
    with the item's is not in a decision.

    ``stack_cost_fn`` takes the row and gives what buying the item adds to the
    stack's yearly and lifetime cost. For an item sold on its own that is its
    price, as in its catalog row. An item sold only inside a product costs the
    whole product, or nothing more a year when the stack already buys the product
    for another item. By default nothing is bought yet. ``override_cost`` is the
    item's own yearly price and replaces both.

    ``current_ids`` are the items that the person takes now. An ADD of one of those
    isn't a start either. With a current statin every decision starts without
    the survey average benefit of cholesterol treatment.

    Point estimates, P(benefit), P(harm), the 95% interval (``ci_low``,
    ``ci_high``, in days), the 80% ``net_qaly_ci`` and the expected upside and
    downside all describe the same total-QALY draws (mortality and harms, QoL,
    sleep QoL). A dose band that the stack already bears is taken out of each
    draw. A rule that the item sets off in a known stack has the same spread as on the
    item alone (``harm_annotations.guess_multipliers``).

    Returns list of dicts sorted by net_value descending. Product changes raise
    UnsupportedProductChangeError with quantity accounting before any simulation;
    even full ingredient removal needs a separately validated effect mapping.
    """
    _require_catalog_decisions(decisions)
    config = config.for_stack(current_ids)
    results = [
        _evaluate_decision(
            d, config, catalog_entries, stack_change_fn, stack_cost_fn, current_ids
        )[0]
        for d in decisions
    ]
    results.sort(key=lambda x: x["net_value"], reverse=True)
    return results


def stack_search_inputs(
    rows: List[dict],
    entries: Mapping[str, CatalogEntry],
    config: AnalysisConfig,
    current_ids: Collection[str],
) -> Dict[str, Any]:
    """What a search needs to value any set of these items (``combination``).

    Hazard-aware stacking: mortality combines multiplicatively (one joint integration),
    non-mortality (QoL/harm) QALYs add across items. Each item's effective HR is inverted
    from its own sim mort_qaly so a single-item stack reproduces the sim exactly (the raw
    posterior HR does NOT, due to Jensen over the HR/quality draws). A mortality loss maps
    to HR 1.0, so it adds. What the current stack holds, the person has started already.
    """
    config = config.for_stack(current_ids)
    person = {
        "discount_rate": config.qaly_discount_rate,
        "baseline_hazard_multiplier": config.sleep_baseline_hazard_multiplier,
    }
    single_qalys = {r["id"]: qaly_in_stack(r, current_ids) for r in rows}
    return {
        "single_qalys": single_qalys,
        "item_mortality_hrs": {
            r["id"]: effective_hr_for_mortality_qaly(
                config.profile, r["mort_qaly"], **person
            )
            for r in rows
        },
        # The penalty charges each interaction rule once, for the whole stack, so an
        # item's own share of a rule is left out.
        "item_qol_qalys": {
            r["id"]: single_qalys[r["id"]]
            - max(r["mort_qaly"], 0.0)
            - r["interaction_harm_qaly"]
            for r in rows
        },
        "mortality_qaly_fn": lambda combined_hr: mortality_qaly_for_combined_hr(
            config.profile, combined_hr, **person
        ),
        "mortality_groups": {
            r["id"]: group for r in rows for group in r["shared_deaths_qaly"]
        },
        "stack_interaction_penalty_fn": build_stack_interaction_penalty_fn(
            catalog_entries=entries,
            profile=config.profile,
            qaly_discount_rate=config.qaly_discount_rate,
            extra_tags=config.active_interaction_tags,
            item_shared_parts=_shared_parts(rows),
            item_qalys={r["id"]: r["benefit_qaly"] for r in rows},
            benefit_tag_multipliers=config.sleep_overlap_multipliers,
        ),
    }


def _shared_parts(rows: List[dict]) -> Dict[str, Dict[str, float]]:
    """By item and group, the mean of each part that the item may share."""
    return {
        r["id"]: {**r["dose_band_harm_qaly"], **r["shared_deaths_qaly"]} for r in rows
    }


def analyze(
    config: AnalysisConfig,
    current_stack: Optional[List[str]] = None,
    decisions: Optional[List[Decision]] = None,
    catalog_entries: Optional[Dict[str, CatalogEntry]] = None,
    marginal_cost_value_fn: Optional[Callable[[List[str], str], float]] = None,
    total_annual_cost_fn: Optional[Callable[[List[str]], float]] = None,
) -> AnalysisResult:
    """
    Run complete supplement analysis pipeline.

    1. Simulate all catalog entries
    2. Build optimal greedy portfolio with costs
    3. Analyze bundle recommendations
    4. Optionally evaluate specific decisions

    Args:
        config: Analysis parameters (profile, WTP, horizon, etc.)
        current_stack: Optional list of catalog IDs currently being taken.
            Used as the baseline for portfolio selection, for the harms a
            decision shares with the rest of the stack and for what it costs.
            A current statin removes the survey average treatment benefit
            from the starting risk for the whole analysis.
        decisions: Optional specific add and drop decisions to evaluate.
        catalog_entries: Optional custom catalog (default: full CATALOG). A
            decision on an item outside it reads the shipped entry.
        marginal_cost_value_fn: What an item adds to the lifetime cost of the
            items before it, as ``f(item_ids, item_id)``. By default each shared
            product is paid for once. The portfolio tries a product's items as a
            set only for the catalog's own products, not for a product that only
            this function knows.
        total_annual_cost_fn: The yearly cost of a set of items. Give both
            functions or neither. They
            also price the decisions, so they must know any item a decision
            names, and a decision's own hazard ratio doesn't change what they
            return. Its ``override_cost`` still replaces them.

    Returns:
        AnalysisResult with all outputs.
    """
    # Preflight before catalog simulation or portfolio search: product accounting
    # must not be interpreted as a new dose response or a catalog withdrawal.
    if decisions:
        _require_catalog_decisions(decisions)

    all_entries = {**CATALOG, **(catalog_entries or {})}
    if catalog_entries is not None:
        entries = catalog_entries
        if config.categories is not None:
            entries = {
                k: v for k, v in entries.items() if v.category in config.categories
            }
    else:
        entries = get_catalog(config.categories)

    if current_stack is None:
        baseline_stack: List[str] = []
    elif not isinstance(current_stack, list) or any(
        not isinstance(item_id, str) or not item_id for item_id in current_stack
    ):
        raise ValueError("current_stack must be a list of catalog IDs")
    else:
        baseline_stack = current_stack.copy()

    if len(set(baseline_stack)) != len(baseline_stack):
        raise ValueError("current_stack contains duplicate catalog IDs")

    unknown_stack_ids = [
        item_id for item_id in baseline_stack if item_id not in entries
    ]
    if unknown_stack_ids:
        raise ValueError(
            "current_stack contains unknown catalog IDs: "
            + ", ".join(unknown_stack_ids)
        )

    current_stack_groups: Dict[str, str] = {}
    for item_id in baseline_stack:
        exclusive_group = entries[item_id].exclusive_group
        if exclusive_group is None:
            continue
        conflicting_id = current_stack_groups.get(exclusive_group)
        if conflicting_id is not None:
            raise ValueError(
                "current_stack contains mutually exclusive interventions: "
                f"{conflicting_id} and {item_id}"
            )
        current_stack_groups[exclusive_group] = item_id

    # Mutually exclusive alternatives (e.g. two HIIT schedules). The optimizer
    # never selects a second member of a group, whether the first came from
    # the current stack or was selected earlier in the greedy path.
    exclusive_groups = {
        item_id: entry.exclusive_group
        for item_id, entry in entries.items()
        if entry.exclusive_group
    }

    # 1. Simulate all catalog items
    config = config.for_stack(baseline_stack)
    item_results = simulate_catalog(
        profile=config.profile,
        n_simulations=config.n_simulations,
        random_state=config.random_state,
        pub_bias_shrinkage=config.pub_bias_shrinkage,
        horizon_years=config.horizon_years,
        qaly_discount_rate=config.qaly_discount_rate,
        cost_discount_rate=config.cost_discount_rate,
        wtp=config.wtp,
        categories=None,
        catalog_entries=entries,
        active_interaction_tags=config.active_interaction_tags,
        sleep_estimate=config.sleep_estimate,
    )

    # Key by ID for lookups
    item_results_by_id = {r["id"]: r for r in item_results}

    # A set of items pays for each shared product once, unless the caller
    # prices sets its own way.
    if (marginal_cost_value_fn is None) != (total_annual_cost_fn is None):
        raise ValueError(
            "marginal_cost_value_fn and total_annual_cost_fn go together: one alone "
            "would set a yearly cost and a lifetime cost at different prices"
        )
    own_cost_value_fn, own_annual_cost_fn = marginal_cost_value_fn, total_annual_cost_fn
    if marginal_cost_value_fn is None:

        def marginal_cost_value_fn(selected: List[str], candidate: str) -> float:
            return marginal_purchase_cost(
                selected, candidate, item_results_by_id, "total_cost"
            )

    if total_annual_cost_fn is None:

        def total_annual_cost_fn(item_ids: List[str]) -> float:
            return purchase_cost(item_ids, item_results_by_id, "effective_annual_cost")

    # 2. Build greedy portfolio
    annual_costs = {r["id"]: r["effective_annual_cost"] for r in item_results}
    searched = stack_search_inputs(item_results, all_entries, config, baseline_stack)
    penalty_fn = searched["stack_interaction_penalty_fn"]
    item_qol_qalys = searched["item_qol_qalys"]
    shared_losses = {
        item_id: {group: min(part, 0.0) for group, part in parts.items()}
        for item_id, parts in _shared_parts(item_results).items()
    }
    # An item's losses, without the harms that ``_shared_harm_qaly`` charges.
    item_loss_qalys = {
        r["id"]: max(
            r["benefit_qaly"]
            - max(r["mort_qaly"], 0.0)
            - item_qol_qalys[r["id"]]
            + sum(shared_losses[r["id"]].values()),
            0.0,
        )
        for r in item_results
    }

    def _shared_harm_qaly(
        item_ids: List[str],
        shared: Mapping[str, Mapping[str, HarmQaly]],
        n_rule_draws: Optional[int] = None,
    ) -> HarmQaly:
        """The harms the stack bears once, by draw if the charges or rules are."""
        return stack_harm_qaly(
            item_ids,
            all_entries,
            config.profile,
            qaly_discount_rate=config.qaly_discount_rate,
            extra_tags=config.active_interaction_tags,
            item_shared_parts=shared,
            n_rule_draws=n_rule_draws,
        )

    def _stack_loss_qaly(item_ids: List[str]) -> float:
        """QALYs the harms of these items take away together."""
        own = sum(item_loss_qalys[item_id] for item_id in item_ids)
        return own - float(_shared_harm_qaly(item_ids, shared_losses))

    def stack_qaly(item_ids: List[str]) -> float:
        combined_hr = stack_mortality_hr(
            item_ids, searched["item_mortality_hrs"], searched["mortality_groups"]
        )
        raw_qaly = (
            searched["mortality_qaly_fn"](combined_hr)
            + sum(item_qol_qalys[item_id] for item_id in item_ids)
            + float(penalty_fn(item_ids))
        )
        return _saturate_total_qaly(
            raw_qaly, config.portfolio_qaly_ceiling, _stack_loss_qaly(item_ids)
        )

    def stack_cost(item_ids: List[str]) -> float:
        return sum(
            float(marginal_cost_value_fn(item_ids[:index], item_id))
            for index, item_id in enumerate(item_ids)
        )

    baseline_total_qaly = stack_qaly(baseline_stack)

    portfolio = find_optimal_portfolio_with_costs(
        **searched,
        annual_costs=annual_costs,
        wtp=config.wtp,
        horizon_years=config.horizon_years,
        preselected=baseline_stack,
        marginal_cost_value_fn=marginal_cost_value_fn,
        total_annual_cost_fn=total_annual_cost_fn,
        portfolio_qaly_ceiling=config.portfolio_qaly_ceiling,
        exclusive_groups=exclusive_groups,
        stack_loss_fn=_stack_loss_qaly,
        products={
            r["id"]: r["shared_product"]["name"]
            for r in item_results
            if r["shared_product"]
        },
    )

    # 3. Bundle recommendations
    selected_ids = (
        portfolio[-1]["selected_interventions"] if portfolio else baseline_stack
    )
    bundle_recs = recommend_bundles(
        selected_ids=selected_ids,
        item_results=item_results_by_id,
        stack_qaly_fn=stack_qaly,
        stack_cost_fn=stack_cost,
        stack_annual_cost_fn=total_annual_cost_fn,
        wtp=config.wtp,
    )

    # 4. Decision analysis
    decision_results = None
    if decisions:
        stack_draws = {
            item_id: (
                _simulate_entry(entries[item_id], config)[1]
                if shared_losses[item_id]
                else QalyDraws(np.zeros(config.n_simulations))
            )
            for item_id in baseline_stack
        }

        def _others(item_id: str) -> List[str]:
            return [other for other in baseline_stack if other != item_id]

        def _stack_change(
            item_id: str, own_draws: QalyDraws
        ) -> Tuple[HarmQaly, HarmQaly]:
            others = _others(item_id)
            # The decision's own draws, which an override can change.
            draws = {**stack_draws, item_id: own_draws}
            charges = {i: part.dose_band_charges for i, part in draws.items()}
            deaths = {i: part.shared_deaths for i, part in draws.items()}
            with_item, without = (
                (
                    _shared_harm_qaly(ids, charges, config.n_simulations),
                    shared_parts_qaly(ids, all_entries, deaths),
                )
                for ids in (others + [item_id], others)
            )
            return with_item[0] - without[0], with_item[1] - without[1]

        def _stack_costs(row: dict) -> Tuple[float, float]:
            others = _others(row["id"])
            annual_cost, total_cost = _added_costs(row, others, item_results_by_id)
            if own_annual_cost_fn is not None:
                annual_cost = float(own_annual_cost_fn([*others, row["id"]])) - float(
                    own_annual_cost_fn(others)
                )
            if own_cost_value_fn is not None:
                total_cost = float(own_cost_value_fn(others, row["id"]))
            return annual_cost, total_cost

        decision_results = evaluate_decisions(
            decisions,
            config,
            catalog_entries=all_entries,
            stack_change_fn=None if current_stack is None else _stack_change,
            stack_cost_fn=_stack_costs,
            current_ids=baseline_stack,
        )

    return AnalysisResult(
        config=config,
        item_results=item_results,
        item_results_by_id=item_results_by_id,
        portfolio=portfolio,
        bundle_recommendations=bundle_recs,
        decisions=decision_results,
        current_stack_ids=baseline_stack,
        current_stack_annual_cost=float(total_annual_cost_fn(baseline_stack)),
        current_stack_total_qaly=baseline_total_qaly,
    )
