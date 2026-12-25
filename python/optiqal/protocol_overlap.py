"""One shared interaction evaluator for protocol states and exhaustive search."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import MappingProxyType
from typing import Literal, Mapping

import numpy as np

from .catalog import CATALOG, CatalogEntry
from .profile import Profile
from .sleep import SLEEP_COMPONENT_BENEFIT_TAGS
from .sleep_overlap import SleepOverlapEvaluator
from .stack_interactions import (
    covered_deaths_shares,
    covered_dose_shares,
    expected_stack_interaction_qaly,
    guessed_rule_spread,
    stack_exposure,
)

OverlapMode = Literal["component", "legacy_rank_retention"]


class ProtocolInteractionEvaluator:
    """Interactions of any set of these items, for one person.

    It keeps answers. So the person, the discount rate and the years stay as given,
    and so do the catalog's entries and dose-band harms, as they were when the
    evaluator was made.
    """

    def __init__(
        self,
        estimates_by_id: dict,
        item_active_years: dict[str, float],
        profile: Profile,
        discount_rate: float,
        overlap_mode: OverlapMode,
    ) -> None:
        if overlap_mode not in ("component", "legacy_rank_retention"):
            raise ValueError(f"Unknown overlap mode: {overlap_mode}")
        shared = sorted(
            item_id
            for item_id, estimate in estimates_by_id.items()
            if any(
                row["kind"] == "interaction"
                for row in estimate.get("harm_evidence", ())
            )
        )
        if shared:
            raise ValueError(
                f"The estimates of {', '.join(shared)} already hold a share of a stack "
                "rule, which a state charges itself. Estimate each item without "
                "active_interaction_tags."
            )
        self.mode = overlap_mode
        self._profile = profile
        self._discount_rate = discount_rate
        self._active_years = MappingProxyType(dict(item_active_years))
        dose_band_ids = frozenset(
            item_id
            for item_id, entry in CATALOG.items()
            if any(harm.dose_band_group is not None for harm in entry.harm_effects)
        )
        self._sharing_ids = dose_band_ids.union(
            item_id for item_id, entry in CATALOG.items() if entry.deaths_group
        )
        catalog = dict(CATALOG)
        for item_id in dose_band_ids:
            entry = catalog[item_id]
            catalog[item_id] = replace(
                entry, harm_effects=tuple(deepcopy(entry.harm_effects))
            )
        self.dose_band_harms = {
            item_id: {
                group: float(np.mean(charge))
                for group, charge in estimate["_qaly_draws"].dose_band_charges.items()
            }
            for item_id, estimate in estimates_by_id.items()
            if "_qaly_draws" in estimate
        }
        self.shared_deaths = {
            item_id: {
                group: float(np.mean(deaths))
                for group, deaths in estimate["_qaly_draws"].shared_deaths.items()
            }
            for item_id, estimate in estimates_by_id.items()
            if "_qaly_draws" in estimate
        }
        self._covered: dict[tuple[str, ...], Mapping[str, Mapping[str, float]]] = {}
        self.item_qalys = {}
        for item_id, estimate in estimates_by_id.items():
            legacy_qaly = estimate.get(
                "_benefit_overlap_qaly",
                estimate.get(
                    "legacy_benefit_qaly",
                    max(float(estimate.get("total_qaly", 0.0)), 0.0),
                ),
            )
            self.item_qalys[item_id] = float(
                legacy_qaly
                if overlap_mode == "legacy_rank_retention"
                else estimate.get(
                    "_non_sleep_benefit_overlap_qaly",
                    estimate.get("non_sleep_benefit_qaly", legacy_qaly),
                )
            )
        if overlap_mode == "component":
            sleep_tags = set(SLEEP_COMPONENT_BENEFIT_TAGS.values())
            # Retention remains unchanged for every non-sleep tag, but its
            # benefit scalar now contains general QoL and direct-HR mortality
            # only. The existing largest-penalty-per-item rule still applies.
            catalog = {
                item_id: replace(
                    entry,
                    benefit_tags=[
                        tag for tag in entry.benefit_tags if tag not in sleep_tags
                    ],
                )
                for item_id, entry in catalog.items()
            }
            self.sleep = SleepOverlapEvaluator(estimates_by_id, discount_rate)
        else:
            # The legacy switch ranks and retains whole items, on these tags. It
            # takes an item's gains before its losses, as the default does.
            for item_id, tags in {
                "ashwagandha_600": ["anti_inflammatory"],
                "apigenin_50": ["anti_inflammatory", "senolytic_support"],
            }.items():
                entry = catalog[item_id]
                catalog[item_id] = replace(
                    entry,
                    benefit_tags=list(dict.fromkeys([*entry.benefit_tags, *tags])),
                )
            entry = catalog["nac_1200"]
            catalog["nac_1200"] = replace(
                entry,
                benefit_tags=[
                    tag for tag in entry.benefit_tags if tag != "sleep_quality_support"
                ],
            )
            self.sleep = None
        self._catalog = catalog

    # What the kept answers rest on. For another person, rate or list of years, make
    # another evaluator.
    profile = property(lambda self: self._profile)
    discount_rate = property(lambda self: self._discount_rate)
    active_years = property(lambda self: self._active_years)

    def legacy_entry(self, item_id: str) -> CatalogEntry | None:
        """The entry whose tags order the item's draws in the legacy mode."""
        return self._catalog[item_id] if self.mode == "legacy_rank_retention" else None

    def covered_shares(self, item_ids: list[str]) -> Mapping[str, Mapping[str, float]]:
        """By item and group, the share of a dose band's harm or of an effect on deaths
        that the rest of the state brings.

        Read-only, and worked out once for each set of items that share something.
        """
        sharing = tuple(sorted(self._sharing_ids.intersection(item_ids)))
        if sharing not in self._covered:
            harms = covered_dose_shares(
                list(sharing),
                self._catalog,
                self._profile,
                *stack_exposure(self._profile, self._discount_rate),
                item_active_years=self._active_years,
            )
            deaths = covered_deaths_shares(
                list(sharing), self._catalog, self._active_years
            )
            self._covered[sharing] = MappingProxyType(
                {
                    item_id: MappingProxyType(
                        {**harms.get(item_id, {}), **deaths.get(item_id, {})}
                    )
                    for item_id in sharing
                    if item_id in harms or item_id in deaths
                }
            )
        return self._covered[sharing]

    def shared_qaly(self, item_ids: list[str]) -> float:
        """``evaluate`` for items whose draws leave out what the stack covers."""
        return self.evaluate(item_ids, details=False, added_up_whole=False)[0]

    def shared_draws(self, item_ids: list[str], n_draws: int) -> np.ndarray:
        """``shared_qaly`` in each draw: a rule that is a guess has its spread."""
        spread = guessed_rule_spread(
            item_ids,
            self._catalog,
            self._profile,
            n_draws,
            self._discount_rate,
            item_active_years=self._active_years,
        )
        return np.full(n_draws, self.shared_qaly(item_ids)) + spread

    def charged_qaly(self, item_ids: list[str]) -> float:
        """``shared_qaly`` and the averages of what items share, each counted once."""
        covered = self.covered_shares(item_ids)
        return self.shared_qaly(item_ids) + sum(
            (1.0 - covered.get(item_id, {}).get(group, 0.0)) * part
            for item_id in item_ids
            for parts in (self.dose_band_harms, self.shared_deaths)
            for group, part in parts.get(item_id, {}).items()
        )

    def evaluate(
        self,
        item_ids: list[str],
        *,
        details: bool = True,
        added_up_whole: bool = True,
    ) -> tuple[float, list[dict]]:
        """What the items' own values, added up, count wrongly, and the details.

        ``added_up_whole=False`` is for items whose draws leave out what the rest of the
        state brings already.
        """
        value, rows = expected_stack_interaction_qaly(
            item_ids=item_ids,
            catalog_entries=self._catalog,
            profile=self._profile,
            qaly_discount_rate=self._discount_rate,
            item_active_years=self._active_years,
            item_qalys=self.item_qalys,
            item_dose_band_harms=self.dose_band_harms,
            refund_dose_bands=added_up_whole,
            item_shared_deaths=self.shared_deaths,
            take_off_shared_deaths=added_up_whole,
        )
        if self.sleep is not None:
            if details:
                sleep_value, sleep_rows = self.sleep.evaluate(item_ids)
                rows.extend(sleep_rows)
            else:
                sleep_value = self.sleep.interaction_qaly(item_ids)
            value += sleep_value
        rows.sort(key=lambda row: row["penalty_qaly"])
        return value, rows if details else []
