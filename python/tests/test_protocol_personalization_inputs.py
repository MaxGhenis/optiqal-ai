"""The personalization API models the same profile as the pipeline.

``protocol_ground_up.main`` applies the blood-pressure and alcohol inputs that
``load_baseline`` resolved before it builds specs. ``build_protocol_specs``
does the same, so ``context.unknown_hypertension`` reaches its specs, and
``resolve_protocol_profile`` returns that resolved profile. All data here is
synthetic.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from optiqal.protocol_ground_up import (
    apply_profile_inputs,
    build_additional_specs,
    build_specs,
    load_baseline,
    resolve_protocol_context,
)
from optiqal.protocol_personalization import (
    build_protocol_specs,
    load_protocol_profile,
    resolve_protocol_profile,
)


def test_build_protocol_specs_matches_the_pipeline_profile():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    assert baseline["profile_inputs"]["hypertension"]["status"] == "unknown"
    applied = apply_profile_inputs(context, baseline)
    expected = dict(build_specs(baseline, applied))
    expected.update(build_additional_specs(baseline, applied))
    assert build_protocol_specs(baseline, context) == expected

    legacy = replace(context, unknown_hypertension="assume_false")
    legacy_baseline = load_baseline(legacy)
    legacy_specs = build_protocol_specs(legacy_baseline, legacy)
    unresolved = dict(build_specs(legacy_baseline, legacy))
    unresolved.update(build_additional_specs(legacy_baseline, legacy))
    assert legacy_specs == unresolved
    # The prior reaches the specs: without one the cuff has nothing to go on.
    with_prior = build_protocol_specs(baseline, context)["home_bp_cuff_yearly"]
    assert with_prior.input_status is None
    assert legacy_specs["home_bp_cuff_yearly"].input_status == "needs_input"


def test_resolve_protocol_profile_carries_the_resolved_inputs():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    resolved = resolve_protocol_profile(baseline, context)
    assert resolved.hypertension_probability == pytest.approx(
        baseline["profile_inputs"]["hypertension"]["probability"]
    )
    # load_protocol_profile stays the declared profile and reads no DB.
    assert load_protocol_profile().hypertension_probability is None
