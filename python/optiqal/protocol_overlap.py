"""One shared interaction evaluator for protocol states and exhaustive search."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import MappingProxyType
from typing import Iterable, Literal, Mapping

import numpy as np

from .cardiometabolic import (
    Member,
    RiskSetting,
    from_estimate_payload,
    shared_risk_draws,
)
from .catalog import CATALOG, CatalogEntry
from .profile import Profile, get_baseline_mortality_multiplier
from .sleep import SLEEP_COMPONENT_BENEFIT_TAGS
from .sleep_overlap import SleepOverlapEvaluator
from .stack_interactions import (
    covered_dose_shares,
    expected_stack_interaction_qaly,
    guessed_rule_spread,
    stack_exposure,
)

OverlapMode = Literal["component", "legacy_rank_retention"]
# The overlap pool that items leave when their risk factors value them.
RISK_FACTOR_POOL = "cardiometabolic_support"


class ProtocolInteractionEvaluator:
    """Interactions of any set of these items, for one person.

    It keeps answers. So the person, the discount rate and the years stay as given,
    and so do the catalog's entries and dose-band harms and the items' risk-factor
    effects, as they were when the evaluator was made.

    An item whose estimate has ``risk_factors`` gains through LDL cholesterol or blood
    pressure. Such items are valued by their combined change, and the overlap pools get
    only what the item gains in other ways.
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
        self._dose_band_ids = frozenset(
            item_id
            for item_id, entry in CATALOG.items()
            if any(harm.dose_band_group is not None for harm in entry.harm_effects)
        )
        catalog = dict(CATALOG)
        for item_id in self._dose_band_ids:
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
        self._covered: dict[tuple[str, ...], Mapping[str, Mapping[str, float]]] = {}
        self._risk_members, self._risk_setting = self._read_risk_factors(
            estimates_by_id
        )
        self._risk_qaly: dict[tuple[str, ...], float] = {}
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
        # The legacy mode orders draws by an item's tags. That stays as it is.
        self._tagged_catalog = catalog
        self._catalog = {
            **catalog,
            **{
                item_id: replace(
                    catalog[item_id],
                    benefit_tags=[
                        tag
                        for tag in catalog[item_id].benefit_tags
                        if tag != RISK_FACTOR_POOL
                    ],
                )
                for item_id in self._risk_members
            },
        }

    def _read_risk_factors(
        self, estimates_by_id: Mapping[str, Mapping]
    ) -> tuple[dict[str, Member], RiskSetting | None]:
        read = {
            item_id: from_estimate_payload(item_id, estimate["risk_factors"])
            for item_id, estimate in estimates_by_id.items()
            if estimate.get("risk_factors")
        }
        if not read:
            return {}, None
        members = {item_id: member for item_id, (member, _) in read.items()}
        # The items' own draws are taken off the stack's, so both must rest on the same.
        setting = replace(
            next(iter(read.values()))[1],
            age=self._profile.age,
            sex=self._profile.sex,
            mortality_multiplier=get_baseline_mortality_multiplier(self._profile),
            discount_rate=self._discount_rate,
        )
        if any(own != setting for _, own in read.values()):
            raise ValueError(
                "these estimates were made for different people or settings, so they "
                f"make no stack here: {sorted(read)}"
            )
        for item_id, member in members.items():
            if member.years != self._active_years.get(item_id):
                raise ValueError(
                    f"{item_id} is in the stack for other years than its estimate has"
                )
        return members, setting

    # What the kept answers rest on. For another person, rate or list of years, make
    # another evaluator.
    profile = property(lambda self: self._profile)
    discount_rate = property(lambda self: self._discount_rate)
    active_years = property(lambda self: self._active_years)

    def legacy_entry(self, item_id: str) -> CatalogEntry | None:
        """The entry whose tags order the item's draws in the legacy mode."""
        if self.mode != "legacy_rank_retention":
            return None
        return self._tagged_catalog[item_id]

    def risk_factor_draws(self, item_ids: Iterable[str]) -> np.ndarray | None:
        """What to add to these items' own draws for the risk factors they share.

        Their value from the combined change in LDL and pressure, less what each counts
        alone, simulation by simulation. None for fewer than two such items. The order
        of the items makes no difference to it.
        """
        members = [
            self._risk_members[item_id]
            for item_id in self._risk_members.keys() & set(item_ids)
        ]
        if len(members) < 2 or self._risk_setting is None:
            return None
        return shared_risk_draws(members, self._risk_setting)

    def risk_factor_qaly(self, item_ids: Iterable[str]) -> float:
        """The average of ``risk_factor_draws``. A search needs no more, so it's kept."""
        ids = tuple(sorted(self._risk_members.keys() & set(item_ids)))
        if ids not in self._risk_qaly:
            draws = self.risk_factor_draws(ids)
            self._risk_qaly[ids] = 0.0 if draws is None else float(np.mean(draws))
        return self._risk_qaly[ids]

    def covered_dose_shares(
        self, item_ids: list[str]
    ) -> Mapping[str, Mapping[str, float]]:
        """Read-only, and worked out once for each set of items with a dose band."""
        banded = tuple(sorted(self._dose_band_ids.intersection(item_ids)))
        if banded not in self._covered:
            shares = covered_dose_shares(
                list(banded),
                self._catalog,
                self._profile,
                *stack_exposure(self._profile, self._discount_rate),
                item_active_years=self._active_years,
            )
            self._covered[banded] = MappingProxyType(
                {item_id: MappingProxyType(share) for item_id, share in shares.items()}
            )
        return self._covered[banded]

    def shared_qaly(self, item_ids: list[str]) -> float:
        """``evaluate`` for items whose draws leave out what the stack covers."""
        return self.evaluate(item_ids, details=False, refund_dose_bands=False)[0]

    def shared_draws(self, item_ids: list[str], n_draws: int) -> np.ndarray:
        """``shared_qaly`` in each draw, and on average.

        A rule that is a guess has its spread. The combined change in LDL and pressure
        has a draw of its own for each simulation, which belongs to that simulation of
        the items' own draws. The rest is the same for all.
        """
        spread = guessed_rule_spread(
            item_ids,
            self._catalog,
            self._profile,
            n_draws,
            self._discount_rate,
            item_active_years=self._active_years,
        )
        shared = np.full(n_draws, self.shared_qaly(item_ids)) + spread
        risk_factors = self.risk_factor_draws(item_ids)
        if risk_factors is None:
            return shared
        return shared + (risk_factors - self.risk_factor_qaly(item_ids))

    def charged_qaly(self, item_ids: list[str]) -> float:
        """``shared_qaly`` and the average dose-band charges, each exposure once."""
        covered = self.covered_dose_shares(item_ids)
        return self.shared_qaly(item_ids) + sum(
            (1.0 - covered.get(item_id, {}).get(group, 0.0)) * charge
            for item_id in item_ids
            for group, charge in self.dose_band_harms.get(item_id, {}).items()
        )

    def evaluate(
        self,
        item_ids: list[str],
        *,
        details: bool = True,
        refund_dose_bands: bool = True,
    ) -> tuple[float, list[dict]]:
        value, rows = expected_stack_interaction_qaly(
            item_ids=item_ids,
            catalog_entries=self._catalog,
            profile=self._profile,
            qaly_discount_rate=self._discount_rate,
            item_active_years=self._active_years,
            item_qalys=self.item_qalys,
            item_dose_band_harms=self.dose_band_harms,
            refund_dose_bands=refund_dose_bands,
        )
        if self.sleep is not None:
            if details:
                sleep_value, sleep_rows = self.sleep.evaluate(item_ids)
                rows.extend(sleep_rows)
            else:
                sleep_value = self.sleep.interaction_qaly(item_ids)
            value += sleep_value
        shared_risk = self.risk_factor_qaly(item_ids)
        if shared_risk:
            value += shared_risk
            ids = sorted(self._risk_members.keys() & set(item_ids))
            rows.append(
                {
                    "id": "risk_factors:ldl_and_blood_pressure",
                    "description": (
                        "One fall in cholesterol and blood pressure, valued once for "
                        "all the items behind it."
                    ),
                    "requires_tags": [],
                    "matched_tag_count": len(ids),
                    "item_ids": ids,
                    "penalty_qaly": shared_risk,
                }
            )
        rows.sort(key=lambda row: row["penalty_qaly"])
        return value, rows if details else []
