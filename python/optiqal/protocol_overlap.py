"""One shared interaction evaluator for protocol states and exhaustive search."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from .catalog import CATALOG
from .harm_annotations import (
    DEFAULT_HARM_GUARD,
    HarmGuardMode,
    guard_catalog_entries,
)
from .profile import Profile
from .sleep import SLEEP_COMPONENT_BENEFIT_TAGS
from .sleep_overlap import SleepOverlapEvaluator
from .stack_interactions import (
    DEFAULT_OVERLAP_ORDER,
    OverlapOrder,
    _validate_overlap_order,
    expected_stack_interaction_qaly,
)

OverlapMode = Literal["component", "legacy_rank_retention"]


class ProtocolInteractionEvaluator:
    def __init__(
        self,
        estimates_by_id: dict,
        item_active_years: dict[str, float],
        profile: Profile,
        discount_rate: float,
        overlap_mode: OverlapMode,
        harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
        overlap_order: OverlapOrder = DEFAULT_OVERLAP_ORDER,
    ) -> None:
        if overlap_mode not in ("component", "legacy_rank_retention"):
            raise ValueError(f"Unknown overlap mode: {overlap_mode}")
        _validate_overlap_order(overlap_order)
        self.mode = overlap_mode
        self.overlap_order = overlap_order
        self.profile = profile
        self.discount_rate = discount_rate
        self.active_years = dict(item_active_years)
        # Stack interaction rules carry the same harm guard as item harms.
        self.harm_guard = harm_guard
        # An item held by its inputs has no value, so it interacts with nothing.
        self.catalog = guard_catalog_entries(
            {
                i: CATALOG[i]
                for i, estimate in estimates_by_id.items()
                if i in CATALOG and not estimate.get("input_status")
            },
            harm_guard,
        )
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
            self.catalog = {
                item_id: replace(
                    entry,
                    benefit_tags=[
                        tag for tag in entry.benefit_tags if tag not in sleep_tags
                    ],
                )
                for item_id, entry in self.catalog.items()
            }
            self.sleep = SleepOverlapEvaluator(estimates_by_id, discount_rate)
        else:
            # B2's legacy switch restores its catalog tag edits as well as the
            # old arithmetic. B1 sedation and B3 residuals have separate controls.
            for item_id, tags in {
                "ashwagandha_600": ["anti_inflammatory"],
                "apigenin_50": ["anti_inflammatory", "senolytic_support"],
            }.items():
                entry = self.catalog.get(item_id)
                if entry is not None:
                    self.catalog[item_id] = replace(
                        entry,
                        benefit_tags=list(dict.fromkeys([*entry.benefit_tags, *tags])),
                    )
            entry = self.catalog.get("nac_1200")
            if entry is not None:
                self.catalog["nac_1200"] = replace(
                    entry,
                    benefit_tags=[
                        tag
                        for tag in entry.benefit_tags
                        if tag != "sleep_quality_support"
                    ],
                )
            self.sleep = None
        # The non-sleep part depends only on the items that can take part in it,
        # so a search over many states reuses it (``_non_sleep_qaly``).
        self._interacting = {
            item_id
            for item_id, entry in self.catalog.items()
            if entry.interaction_tags
            or entry.interaction_rules
            or (entry.benefit_tags and self.item_qalys[item_id] > 0)
            or any(harm.dose_band_group for harm in entry.harm_effects)
        }
        self._non_sleep_values: dict[tuple[str, ...], float] = {}

    def _non_sleep(self, item_ids: list[str]) -> tuple[float, list[dict]]:
        return expected_stack_interaction_qaly(
            item_ids=item_ids,
            catalog_entries=self.catalog,
            profile=self.profile,
            qaly_discount_rate=self.discount_rate,
            item_active_years=self.active_years,
            item_qalys=self.item_qalys,
            overlap_order=self.overlap_order,
            harm_guard="benefits_only",  # self.catalog is already guarded
        )

    def _non_sleep_qaly(self, item_ids: list[str]) -> float:
        key = tuple(i for i in item_ids if i in self._interacting)
        if key not in self._non_sleep_values:
            self._non_sleep_values[key] = self._non_sleep(list(key))[0]
        return self._non_sleep_values[key]

    def evaluate(
        self, item_ids: list[str], *, details: bool = True
    ) -> tuple[float, list[dict]]:
        if not details:
            value = self._non_sleep_qaly(item_ids)
            if self.sleep is not None:
                value += self.sleep.interaction_qaly(item_ids)
            return value, []
        value, rows = self._non_sleep(item_ids)
        if self.sleep is not None:
            sleep_value, sleep_rows = self.sleep.evaluate(item_ids)
            rows.extend(sleep_rows)
            value += sleep_value
        rows.sort(key=lambda row: row["penalty_qaly"])
        return value, rows
