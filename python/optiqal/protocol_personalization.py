"""Shared access to the personalized protocol assumptions."""

from __future__ import annotations

from typing import Any

from .profile import Profile
from .protocol_ground_up import (
    ProtocolContext,
    ResolvedStackSpec,
    apply_spec_to_catalog_entry,
    build_additional_specs,
    build_specs,
    load_baseline,
    resolve_protocol_context,
    resolve_stack_spec,
    resolved_context,
)
from .protocol_ground_up import (
    load_protocol_items as _load_protocol_items,
)
from .sleep import AirwayContributorEstimate, SleepBurdenEstimate
from .sleep_residual import ResidualMode, apply_sleep_residual_rule


def load_protocol_baseline(context: ProtocolContext | None = None) -> dict[str, Any]:
    """Load the current personalized protocol baseline from health.db."""
    return load_baseline(resolve_protocol_context(context))


def load_protocol_context() -> ProtocolContext:
    """Load the canonical personalized protocol context.

    Routes through resolve_protocol_context so OPTIQAL_HEALTH_DB /
    OPTIQAL_PROTOCOL_JSON overrides apply here too (e.g. CI fixtures), instead
    of always returning the personal default.
    """
    return resolve_protocol_context()


def load_protocol_items(context: ProtocolContext | None = None) -> list[dict[str, Any]]:
    """Load the protocol inventory with local status metadata."""
    return _load_protocol_items(resolve_protocol_context(context))


def build_protocol_specs(
    baseline: dict[str, Any] | None = None,
    context: ProtocolContext | None = None,
) -> dict[str, Any]:
    """Build personalized protocol assumptions keyed by item id.

    Uses the profile that a private run of ``protocol_ground_up.main`` models: the
    BP and alcohol inputs ``load_baseline`` resolved (``baseline["profile_inputs"]``)
    are applied first, so an unknown blood pressure reaches these specs. A published
    run models the profile without the private answers.
    """
    context = resolve_protocol_context(context)
    if baseline is None:
        baseline = load_protocol_baseline(context)
    context = resolved_context(context, baseline)
    specs = dict(build_specs(baseline, context))
    specs.update(build_additional_specs(baseline, context))
    return specs


def load_protocol_profile() -> Profile:
    """The profile set in code, before any private input is applied to it.

    Neither the self-report nor health.db is in its blood-pressure and alcohol
    fields. ``resolve_protocol_profile`` applies both.
    """
    return load_protocol_context().profile


def resolve_protocol_profile(
    baseline: dict[str, Any] | None = None,
    context: ProtocolContext | None = None,
) -> Profile:
    """The profile a private run of the protocol pipeline models.

    The profile set in code with the hypertension status (or prior) and alcohol
    intake that ``load_baseline`` resolved from health.db and the self-report. A
    probability still needs separate catalog runs for each status.
    """
    context = resolve_protocol_context(context)
    if baseline is None:
        baseline = load_protocol_baseline(context)
    return resolved_context(context, baseline).profile


def apply_protocol_spec(
    *,
    item_id: str,
    base_entry: Any,
    specs: dict[str, Any],
    annual_cost: float | None = None,
):
    """Apply a personalized protocol overlay to a catalog entry when one exists.

    Raises ValueError for an item that is valued by its effect on cholesterol and blood
    pressure (``StackSpec.risk_factors``), which a catalog entry can't hold.
    """
    spec = specs.get(item_id)
    if spec is None:
        return base_entry
    return apply_spec_to_catalog_entry(base_entry, spec, annual_cost=annual_cost)


def _death_assumptions(resolved: ResolvedStackSpec) -> dict[str, Any]:
    """What an item's effect on deaths rests on: its hazard ratio or its risk factors."""
    if resolved.risk_factors is not None:
        return {
            "observed_hr": None,
            "log_sd": None,
            "confounding_prior": None,
            "risk_factors": resolved.risk_factors.payload(),
        }
    return {
        "observed_hr": resolved.observed_hr,
        "log_sd": resolved.log_sd,
        "confounding_prior": {
            "alpha": resolved.conf_alpha,
            "beta": resolved.conf_beta,
        },
    }


def protocol_metadata_from_specs(
    specs: dict[str, Any],
    *,
    residual_mode: ResidualMode = "evidence_rule",
) -> dict[str, dict[str, Any]]:
    """Export effective assumptions and retain authored residuals for sensitivity."""
    metadata: dict[str, dict[str, Any]] = {}
    for item_id, spec in specs.items():
        resolved = resolve_stack_spec(spec)
        metadata[item_id] = {
            "range_low_qaly": resolved.low_qaly,
            "range_high_qaly": resolved.high_qaly,
            "within_range": None,
            "assumptions": {
                **_death_assumptions(resolved),
                "qol_annual": apply_sleep_residual_rule(
                    item_id,
                    resolved.qol_annual,
                    residual_mode,
                    sleep_component_relief=resolved.sleep_component_relief,
                ),
                "authored_qol_annual": resolved.qol_annual,
                "qol_penalty_annual": resolved.qol_penalty_annual,
                "residual_mode": residual_mode,
                "qol_years": resolved.qol_years,
                "sleep_component_relief": dict(resolved.sleep_component_relief),
                "airway_target_weights": dict(resolved.airway_target_weights),
                "apply_profile_effect_rules": resolved.apply_profile_effect_rules,
                "model_details": resolved.model_details,
            },
            "rationale": resolved.rationale,
            "personalization": resolved.personalization,
            "ground_up_sources": list(resolved.sources),
        }
    return metadata


def protocol_sleep_estimate_from_baseline(
    baseline: dict[str, Any],
) -> SleepBurdenEstimate | None:
    """Rehydrate the shared personalized sleep estimate from baseline data."""
    derived = baseline.get("derived", {})
    component_burdens = derived.get("sleep_component_burdens")
    component_losses = derived.get("sleep_component_losses")
    if not (component_burdens and component_losses):
        return None

    airway = derived.get("sleep_airway") or {}
    return SleepBurdenEstimate(
        component_burdens={k: float(v) for k, v in component_burdens.items()},
        component_losses={k: float(v) for k, v in component_losses.items()},
        annual_qaly_loss=float(derived.get("sleep_burden_annual_qaly", 0.0)),
        mortality_signal=float(derived.get("sleep_mortality_signal", 0.0)),
        breathing_mortality_gate=float(
            derived.get("sleep_breathing_mortality_gate", 0.0)
        ),
        airway=(
            AirwayContributorEstimate(
                upper_airway_probability=float(
                    airway.get("upper_airway_probability", 0.0)
                ),
                nasal_inflammation_probability=float(
                    airway.get("nasal_inflammation_probability", 0.0)
                ),
                mucus_probability=float(airway.get("mucus_probability", 0.0)),
                response_signal=float(derived.get("airway_response_signal", 0.0)),
            )
            if airway
            else None
        ),
        component_utility_weight_ids={
            k: str(v)
            for k, v in (
                derived.get("sleep_component_utility_weight_ids") or {}
            ).items()
        },
    )
