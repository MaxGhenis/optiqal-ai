"""Sleep-duration switches on the web, analyzer and benchmark paths.

Point mode must keep reproducing the pre-2026-11-29 web output after the
default digests are rebaselined, and the web path's duration SD is zero.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from optiqal import public_frontier_benchmark, web_api
from optiqal.analyzer import AnalysisConfig
from optiqal.profile import Profile
from optiqal.sleep import SleepMetrics, estimate_sleep_burden, expected_duration_burden
from optiqal.web_api import build_baseline_response

HEALTHY = {
    "weight_kg": 75,
    "height_cm": 175,
    "smoker": False,
    "has_diabetes": False,
    "has_hypertension": False,
    "activity_level": "light",
}
HIGH_RISK = {
    "weight_kg": 150,
    "height_cm": 175,
    "smoker": True,
    "has_diabetes": True,
    "has_hypertension": True,
    "activity_level": "sedentary",
    "sleep_hours_per_night": 3,
}

# SHA-256 of json.dumps(build_baseline_response(request)) before the expected
# duration burden: the PINNED_BASELINE_DIGESTS of test_web_invariants.py at
# 2ddb81e9. Those pins follow the default and get rebaselined; these stay, so
# duration_burden_mode="point" must keep reproducing the old output exactly.
POINT_MODE_BASELINE_DIGESTS = {
    "male_35_healthy_7h": (
        {"profile": {**HEALTHY, "age": 35, "sex": "male", "sleep_hours_per_night": 7}},
        "71632a1d841f0b5033349ab9234866b19604966362105a9ab81195297c4959f4",
    ),
    "female_35_healthy_7h": (
        {
            "profile": {
                **HEALTHY,
                "age": 35,
                "sex": "female",
                "sleep_hours_per_night": 7,
            }
        },
        "4810abe7d473a6cc07de201b51e9ffec11aeebb2a0837308d00a3e75c420c165",
    ),
    "male_18_healthy": (
        {"profile": {**HEALTHY, "age": 18, "sex": "male"}},
        "abe993cc7973dadb0b19cb7b652c4701f410b1b3ed80ea4ea6831934d7567086",
    ),
    "female_75_high_risk": (
        {"profile": {**HIGH_RISK, "age": 75, "sex": "female"}},
        "08c6551ede3e1bd29c96f4498104c53c914f7ea7be1f60d5490f420f65d5b381",
    ),
    "male_0_high_risk": (
        {"profile": {**HIGH_RISK, "age": 0, "sex": "male"}},
        "c5c851b1ae8bfd4b1ca06ce66d09a8a9739f818d97561ce1b055ccf6063ba36d",
    ),
    "female_100_healthy": (
        {"profile": {**HEALTHY, "age": 100, "sex": "female"}},
        "bf8643b946556aa1b16f38e323674291f900c912d6869215835a5ea82eca208f",
    ),
    "male_110_healthy": (
        {"profile": {**HEALTHY, "age": 110, "sex": "male"}},
        "e8ebbf06c6c03778b49f8ce6e0609280d67588299721481a7946a6fcb62284ee",
    ),
    "male_50_sleep_metrics": (
        {
            "profile": {
                **HEALTHY,
                "age": 50,
                "sex": "male",
                "sleep_hours_per_night": 7,
            },
            "sleep_metrics": {
                "duration_hours": 6.2,
                "spo2": 93,
                "snore_pct": 12,
                "routine_score": 60,
            },
        },
        "da33de7184deb47c889e4cf4cc0451e2c74659241f145ddd5db999f17ef7bb41",
    ),
}

SEVEN_HOUR_REQUEST = {
    "profile": {**HEALTHY, "age": 35, "sex": "male", "sleep_hours_per_night": 7}
}


def _digest(response: dict) -> str:
    return hashlib.sha256(json.dumps(response).encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(POINT_MODE_BASELINE_DIGESTS))
@pytest.mark.parametrize("prior", ["symmetric", "one_sided"])
def test_point_mode_reproduces_the_pre_change_web_baseline(name, prior):
    request, digest = POINT_MODE_BASELINE_DIGESTS[name]
    response = build_baseline_response(
        request, duration_burden_mode="point", duration_threshold_prior=prior
    )
    assert _digest(response) == digest


def _baseline_sleep_call(request, **kwargs):
    calls = []

    def capture(metrics, **call_kwargs):
        estimate = estimate_sleep_burden(metrics, **call_kwargs)
        calls.append((metrics, call_kwargs, estimate))
        return estimate

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(web_api, "estimate_sleep_burden", capture)
        build_baseline_response(request, **kwargs)
    assert len(calls) == 1
    return calls[0]


class _ConfigCapturedError(Exception):
    pass


def _frontier_config(request, **kwargs) -> AnalysisConfig:
    captured = {}

    def capture(**config_kwargs):
        captured["config"] = AnalysisConfig(**config_kwargs)
        raise _ConfigCapturedError

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(web_api, "AnalysisConfig", capture)
        with pytest.raises(_ConfigCapturedError):
            web_api.build_frontier_response(request, **kwargs)
    return captured["config"]


def test_web_duration_sd_is_zero_at_both_endpoints():
    web_burden = expected_duration_burden(7.0, 0.0)
    metrics, kwargs, estimate = _baseline_sleep_call(SEVEN_HOUR_REQUEST)
    assert metrics.duration_hours == 7.0
    assert metrics.duration_sd_hours is None
    assert kwargs == {
        "duration_burden_mode": "expected",
        "duration_threshold_prior": "symmetric",
    }
    assert estimate.component_burdens["duration"] == pytest.approx(
        web_burden, abs=1e-15
    )
    assert web_burden > 0.0

    config = _frontier_config(SEVEN_HOUR_REQUEST)
    assert config.sleep_metrics.duration_sd_hours is None
    assert config.duration_burden_mode == "expected"
    assert config.sleep_estimate.component_burdens["duration"] == pytest.approx(
        web_burden, abs=1e-15
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"duration_burden_mode": "point"}, 0.0),
        (
            {"duration_threshold_prior": "one_sided"},
            expected_duration_burden(7.0, 0.0, threshold_prior="one_sided"),
        ),
    ],
)
def test_both_endpoints_take_the_switches(kwargs, expected):
    _, call_kwargs, estimate = _baseline_sleep_call(SEVEN_HOUR_REQUEST, **kwargs)
    for key, value in kwargs.items():
        assert call_kwargs[key] == value
    assert estimate.component_burdens["duration"] == pytest.approx(expected, abs=1e-15)
    config = _frontier_config(SEVEN_HOUR_REQUEST, **kwargs)
    for key, value in kwargs.items():
        assert getattr(config, key) == value
    assert config.sleep_estimate.component_burdens["duration"] == pytest.approx(
        expected, abs=1e-15
    )


def test_analysis_config_scores_sleep_metrics_with_its_switches():
    profile = Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
    )
    metrics = SleepMetrics(duration_hours=7.0)
    default = AnalysisConfig(profile=profile, sleep_metrics=metrics)
    point = AnalysisConfig(
        profile=profile, sleep_metrics=metrics, duration_burden_mode="point"
    )
    assert default.sleep_estimate.component_burdens["duration"] == pytest.approx(
        expected_duration_burden(7.0, 0.0)
    )
    assert point.sleep_estimate.component_burdens["duration"] == 0.0
    assert point.sleep_estimate == estimate_sleep_burden(
        metrics, duration_burden_mode="point"
    )


def test_benchmark_passes_the_switches_to_the_frontier():
    scenario = public_frontier_benchmark.CANONICAL_PUBLIC_FRONTIER_SCENARIOS[0]
    seen = {}

    def capture(payload, **kwargs):
        seen.update(kwargs)
        raise _ConfigCapturedError

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            public_frontier_benchmark, "build_frontier_response_with_policy", capture
        )
        with pytest.raises(_ConfigCapturedError):
            public_frontier_benchmark.run_public_frontier_benchmark(
                (scenario,),
                duration_burden_mode="point",
                duration_threshold_prior="one_sided",
            )
    assert seen["duration_burden_mode"] == "point"
    assert seen["duration_threshold_prior"] == "one_sided"
