"""Stack-level interaction and overlap modeling."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np

from .catalog import CatalogEntry
from .defaults import DEFAULT_QALY_DISCOUNT_RATE, validate_qaly_discount_rate
from .harm_annotations import (
    DEFAULT_HARM_GUARD,
    HarmGuardMode,
    guard_catalog_entries,
)
from .intervention import HarmEffect
from .lifecycle import get_mortality_rate
from .profile import Profile, get_baseline_mortality_multiplier
from .simulate import expected_event_loss, expected_incident_condition_loss
from .sleep import SLEEP_COMPONENT_BENEFIT_TAGS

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


# Who takes the high-retention slots in a benefit cluster.
#
# "claimed_value" (default): rank by claimed annual QALY rate alone. With a
# fixed retention schedule this is the minimum-penalty order (the largest
# claims keep the most; rearrangement inequality), so any other order can only
# raise the cluster penalty.
# "evidence_tier": rank by study-quality tier first and claimed value second,
# so a hard-endpoint RCT member (the statin, via CTT) keeps the full slot ahead
# of larger cohort-tier claims (garlic, cocoa). Because the order is the only
# thing it changes, it lowers the stack total, and it can lower the top-tier
# member's own marginal value too: putting a small high-tier item first pushes
# every larger member down one slot. Evidence quality already enters each item
# once through publication-bias shrinkage, so ranking by it here uses the same
# input twice. Kept for sensitivity runs.
OverlapOrder = Literal["evidence_tier", "claimed_value"]
OVERLAP_ORDERS: tuple[str, ...] = ("evidence_tier", "claimed_value")
DEFAULT_OVERLAP_ORDER: OverlapOrder = "claimed_value"


def evidence_tier(entry: Optional[CatalogEntry]) -> float:
    """Evidence tier of a catalog item, as the retention its tier keeps.

    One source of truth with the engine's publication-bias shrinkage:
    ``CatalogEntry.study_quality`` (set in ``catalog.STUDY_QUALITY_BY_ID``)
    maps to ``1 - STUDY_QUALITY_SHRINKAGE`` from ``priors.yaml``, and an item
    with no declared tier gets the engine's fallback shrinkage. Higher means
    stronger evidence (``rct_preregistered_hard_endpoint`` 0.90 down to
    ``animal_or_mechanistic`` 0.30).
    """
    if entry is None:
        return 0.0
    return 1.0 - float(entry.effective_pub_bias_shrinkage())


def _validate_overlap_order(overlap_order: str) -> None:
    if overlap_order not in OVERLAP_ORDERS:
        raise ValueError(
            f"Unknown overlap_order {overlap_order!r}; expected one of {OVERLAP_ORDERS}"
        )


def _retained_fraction(tag: str, rank: int) -> float:
    schedule = BENEFIT_OVERLAP_RETENTION.get(tag)
    if schedule is None:
        if rank == 0:
            return 1.0
        idx = min(rank, len(DEFAULT_UNNAMED_CLUSTER_RETENTION) - 1)
        return DEFAULT_UNNAMED_CLUSTER_RETENTION[idx]
    return schedule[min(rank, len(schedule) - 1)]


def _baseline_survival(profile: Profile) -> np.ndarray:
    """Expected baseline survival probability at the start of each future year.

    Empty when the profile is at or beyond the modeled horizon (age 100), so a
    stack has no exposure, and no interaction penalty, without a modeled year.
    """
    max_age = 100
    n_years = max_age - profile.age
    if n_years <= 0:
        return np.zeros(0)
    years = np.arange(n_years)
    ages = profile.age + years
    base_qx = np.array([get_mortality_rate(int(a), profile.sex) for a in ages])
    base_qx = np.minimum(base_qx * get_baseline_mortality_multiplier(profile), 0.99)
    survival = np.cumprod(1 - base_qx)
    return np.concatenate([[1.0], survival[:-1]])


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
    rule,
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    item_active_years: Optional[Dict[str, float]],
    fallback_active_years: Optional[float],
) -> Optional[float]:
    """Duration while enough tagged contributors remain active for a rule."""
    if not item_active_years or len(rule.requires_tags) != 1:
        return fallback_active_years
    tag = rule.requires_tags[0]
    years = [
        float(item_active_years[item_id])
        for item_id in item_ids
        if item_id in item_active_years
        and tag in getattr(catalog_entries.get(item_id), "interaction_tags", [])
    ]
    threshold = rule.minimum_matches or len(rule.requires_tags)
    if len(years) < threshold:
        return fallback_active_years
    return sorted(years, reverse=True)[threshold - 1]


def _get_triggered_rules(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    extra_tags: Optional[Iterable[str]] = None,
):
    """Collect triggered interaction rules, deduplicated by rule id."""
    tag_counts = Counter(extra_tags or [])
    unique_rules = {}

    for item_id in item_ids:
        entry = catalog_entries.get(item_id)
        if entry is None:
            continue
        for tag in entry.interaction_tags:
            tag_counts[tag] += 1
        for rule in entry.interaction_rules:
            unique_rules.setdefault(rule.id, rule)

    triggered = []
    for rule in unique_rules.values():
        threshold = rule.minimum_matches or len(rule.requires_tags)
        matches = sum(tag_counts[tag] for tag in rule.requires_tags)
        if matches >= threshold and all(
            tag_counts[tag] > 0 for tag in rule.requires_tags
        ):
            triggered.append(rule)

    return tag_counts, triggered


def _expected_benefit_overlap_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    item_qalys: Optional[Dict[str, float]] = None,
    exposure_weights: Optional[np.ndarray] = None,
    item_active_years: Optional[Dict[str, float]] = None,
    benefit_tag_multipliers: Optional[Dict[str, float]] = None,
    overlap_order: OverlapOrder = DEFAULT_OVERLAP_ORDER,
) -> Tuple[float, List[dict]]:
    """Return overlap penalty for positive benefits sharing the same domain.

    ``overlap_order`` picks who keeps the high-retention slots; see
    ``OverlapOrder``. Ties always break on item id, so the result does not
    depend on the order of ``item_ids``.
    """
    _validate_overlap_order(overlap_order)
    if not item_qalys:
        return 0.0, []

    tiers = {
        item_id: evidence_tier(catalog_entries.get(item_id)) for item_id in item_ids
    }

    def queue_key(item_id: str, value: float) -> tuple:
        if overlap_order == "claimed_value":
            return (-value, item_id)
        return (-tiers[item_id], -value, item_id)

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
        penalty_multiplier = float(
            max(0.0, (benefit_tag_multipliers or {}).get(tag, 1.0))
        )
        time_aware = (
            exposure_weights is not None
            and item_active_years is not None
            and all(item_id in item_active_years for item_id, _ in members)
        )
        if time_aware:
            annual_rates: Dict[str, float] = {}
            active_curves: Dict[str, np.ndarray] = {}
            for item_id, qaly in members:
                exposure = _discounted_exposure_factor(
                    exposure_weights,
                    item_active_years[item_id],
                )
                if exposure <= 0:
                    continue
                annual_rates[item_id] = qaly / exposure
                active_curves[item_id] = _active_years_curve(
                    len(exposure_weights),
                    item_active_years[item_id],
                )

            penalties_by_item: Dict[str, float] = defaultdict(float)
            retained_weighted_by_item: Dict[str, float] = defaultdict(float)
            base_weight_by_item: Dict[str, float] = defaultdict(float)
            for year, exposure_weight in enumerate(exposure_weights):
                active_members = [
                    (item_id, annual_rate, active_curves[item_id][year])
                    for item_id, annual_rate in annual_rates.items()
                    if active_curves[item_id][year] > 0
                ]
                if len(active_members) < 2:
                    continue
                for rank, (item_id, annual_rate, active_fraction) in enumerate(
                    sorted(active_members, key=lambda m: queue_key(m[0], m[1]))
                ):
                    retained = _retained_fraction(tag, rank)
                    base = annual_rate * float(exposure_weight) * float(active_fraction)
                    penalty = base * (1.0 - retained) * penalty_multiplier
                    if penalty <= 0:
                        continue
                    penalties_by_item[item_id] += penalty
                    retained_weighted_by_item[item_id] += retained * base
                    base_weight_by_item[item_id] += base

            for item_id, penalty in penalties_by_item.items():
                retained = (
                    retained_weighted_by_item[item_id] / base_weight_by_item[item_id]
                    if base_weight_by_item[item_id] > 0
                    else 1.0
                )
                current = item_penalties.get(item_id)
                if current is None or penalty > current[0]:
                    item_penalties[item_id] = (penalty, tag, retained, True)
            continue

        for rank, (item_id, qaly) in enumerate(
            sorted(members, key=lambda m: queue_key(m[0], m[1]))
        ):
            retained = _retained_fraction(tag, rank)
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
    risks = np.asarray(excess_risks, dtype=float)
    curves = np.asarray(active_curves, dtype=float)
    total = np.zeros(curves.shape[1])
    for year in range(curves.shape[1]):
        start = 0.0
        for end in np.unique(curves[:, year]):
            total[year] += (end - start) * np.max(
                risks[curves[:, year] >= end], initial=0.0
            )
            start = end
    return total


def dose_band_refund_qaly(
    item_ids: List[str],
    catalog_entries: Dict[str, CatalogEntry],
    profile: Profile,
    survival: np.ndarray,
    discount: np.ndarray,
    item_active_years: Optional[Dict[str, float]] = None,
    active_years: Optional[float] = None,
) -> Tuple[float, List[dict]]:
    """QALYs to give back when a stack holds several dose bands of one harm.

    Each item's own value charges its band's full harm. Items sharing a
    ``dose_band_group`` are one exposure, and its dose band is the highest any
    active member carries that year. The refund is the sum of the members'
    expected losses less the loss at that maximum, so the stack ends up charged
    for the one band it is in.

    Like the rest of this module the refund is an expected value: it uses mean
    relative risks and survival without the items, where the items' own charges
    average over sampled risks and the survival each item changes. For the
    omega-3 pair the two differ by about 1% of the lower band's harm (some
    0.00004 QALY).
    """
    groups: Dict[str, List[tuple]] = defaultdict(list)
    for item_id in dict.fromkeys(item_ids):
        entry = catalog_entries.get(item_id)
        for harm in getattr(entry, "harm_effects", None) or []:
            if harm.dose_band_group is not None:
                groups[harm.dose_band_group].append((item_id, harm))

    total = 0.0
    details: List[dict] = []
    for group, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        risks = [max(harm.relative_risk.mean - 1.0, 0.0) for _, harm in members]
        curves = [
            _active_years_curve(
                len(survival), (item_active_years or {}).get(item_id, active_years)
            )
            for item_id, _ in members
        ]
        charged = sum(
            _expected_condition_loss(harm, risk * curve, profile, survival, discount)
            for (_, harm), risk, curve in zip(members, risks, curves)
        )
        refund = charged - _expected_condition_loss(
            members[0][1],
            _shared_exposure_risk(risks, curves),
            profile,
            survival,
            discount,
        )
        if refund <= 0:
            continue
        total += refund
        details.append(
            {
                "id": f"dose_band:{group}",
                "description": "One exposure charged once, at its highest dose band.",
                "requires_tags": [],
                "matched_tag_count": len(members),
                "item_ids": sorted(item_id for item_id, _ in members),
                "penalty_qaly": refund,
            }
        )
    return total, details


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
    overlap_order: OverlapOrder = DEFAULT_OVERLAP_ORDER,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> Tuple[float, List[dict]]:
    """
    Return expected stack-level interaction QALYs and the details behind them.

    Three parts: the harm rules several items trigger together (each evaluated
    once for the whole stack), the overlap of benefits in one domain, and the
    refund for one exposure charged at several dose bands. ``overlap_order``
    ranks members of a benefit cluster by claimed value alone (default, the
    minimum-penalty queue) or by evidence tier then claimed value.

    ``catalog_entries`` are raw entries; ``harm_guard`` is applied to their
    harms here, as in the single-item estimates. Pass entries that were
    already guarded with ``harm_guard="benefits_only"``. ``item_qalys`` are
    the items' gains, before their harms.
    """
    _validate_overlap_order(overlap_order)
    catalog_entries = guard_catalog_entries(
        {i: catalog_entries[i] for i in item_ids if i in catalog_entries}, harm_guard
    )
    qaly_discount_rate = validate_qaly_discount_rate(qaly_discount_rate)
    survival = _baseline_survival(profile)
    discount = (1 / (1 + qaly_discount_rate)) ** np.arange(len(survival))

    tag_counts, triggered_rules = _get_triggered_rules(
        item_ids, catalog_entries, extra_tags
    )
    total_penalty = 0.0
    details: List[dict] = []

    for rule in triggered_rules:
        rule_years = _rule_active_years(
            rule,
            item_ids,
            catalog_entries,
            item_active_years,
            active_years,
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

        total_penalty += penalty
        details.append(
            {
                "id": rule.id,
                "description": rule.description,
                "requires_tags": list(rule.requires_tags),
                "matched_tag_count": int(
                    sum(tag_counts[tag] for tag in rule.requires_tags)
                ),
                "active_years": rule_years,
                "penalty_qaly": penalty,
            }
        )

    overlap_penalty, overlap_details = _expected_benefit_overlap_qaly(
        item_ids=item_ids,
        catalog_entries=catalog_entries,
        item_qalys=item_qalys,
        exposure_weights=survival * discount,
        item_active_years=item_active_years,
        benefit_tag_multipliers=benefit_tag_multipliers,
        overlap_order=overlap_order,
    )
    total_penalty += overlap_penalty
    details.extend(overlap_details)

    refund, refund_details = dose_band_refund_qaly(
        item_ids,
        catalog_entries,
        profile,
        survival,
        discount,
        item_active_years=item_active_years,
        active_years=active_years,
    )
    total_penalty += refund
    details.extend(refund_details)

    details.sort(key=lambda d: d["penalty_qaly"])
    return total_penalty, details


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
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
    overlap_order: OverlapOrder = DEFAULT_OVERLAP_ORDER,
):
    """Create a callable suitable for the greedy portfolio optimizer.

    ``catalog_entries`` are the raw (unguarded) entries; the stack rules'
    harms take ``harm_guard`` here, so the penalty matches the single-item
    QALYs an analysis under the same mode produced. Pass entries that were
    already guarded only with ``harm_guard="benefits_only"``.
    """
    _validate_overlap_order(overlap_order)
    guarded_entries = guard_catalog_entries(catalog_entries, harm_guard)

    def _penalty(item_ids: List[str]) -> float:
        penalty, _ = expected_stack_interaction_qaly(
            item_ids=item_ids,
            catalog_entries=guarded_entries,
            profile=profile,
            qaly_discount_rate=qaly_discount_rate,
            active_years=active_years,
            item_active_years=item_active_years,
            extra_tags=extra_tags,
            item_qalys=item_qalys,
            benefit_tag_multipliers=benefit_tag_multipliers,
            overlap_order=overlap_order,
            harm_guard="benefits_only",
        )
        return penalty

    return _penalty
