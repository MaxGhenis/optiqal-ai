"""The personalization API models the same profile as the pipeline.

``protocol_ground_up.main`` applies the blood-pressure and alcohol inputs that
``load_baseline`` resolved before it builds specs. ``build_protocol_specs``
does the same, so an unknown blood pressure reaches its specs, and
``resolve_protocol_profile`` returns that resolved profile. All data here is
synthetic.
"""

from __future__ import annotations

import pytest

from optiqal.protocol_ground_up import (
    apply_profile_inputs,
    build_additional_specs,
    build_specs,
    load_baseline,
    resolve_protocol_context,
    update_profile,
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

    # The prior reaches the specs: against a declared "no hypertension", it
    # raises the need score semaglutide uses.
    declared = update_profile(context, hypertension_probability=0)
    signal = "cardiometabolic_signal"
    unknown = build_protocol_specs(baseline, context)["semaglutide"].model_details
    answered = build_protocol_specs(load_baseline(declared), declared)["semaglutide"]
    assert unknown[signal] > answered.model_details[signal]


def test_resolve_protocol_profile_carries_the_resolved_inputs():
    context = resolve_protocol_context(None)
    baseline = load_baseline(context)
    resolved = resolve_protocol_profile(baseline, context)
    assert resolved.hypertension_probability == pytest.approx(
        baseline["profile_inputs"]["hypertension"]["probability"]
    )
    # load_protocol_profile stays the declared profile and reads no DB.
    assert load_protocol_profile().hypertension_probability is None
