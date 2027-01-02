"""Pooling two made-up nights from the example person."""

from dataclasses import replace

import pytest

from optiqal.protocol_ground_up import (
    build_additional_specs,
    load_baseline,
    sleep_study_payload,
    sleep_study_subject,
)
from optiqal.sleep import (
    SleepMetrics,
    apply_sleep_study,
    estimate_sleep_burden,
    pool_sleep_studies,
)


@pytest.fixture
def pooled(made_up_person):
    return made_up_person.home_sleep_study


def test_pooled_rei_is_total_events_over_total_sleep_hours(pooled):
    assert pooled.rei == pytest.approx((36 + 96) / (6 + 8))
    assert pooled.total_sleep_hours == 14
    assert pooled.obstructive_apneas == 83
    assert pooled.hypopneas == 40
    assert pooled.central_apneas == 6
    assert pooled.mixed_apneas == 3


def test_pooled_supine_metrics_weight_by_supine_hours(pooled):
    assert pooled.supine_fraction == pytest.approx((1.5 + 5) / 14)
    assert pooled.supine_rei == pytest.approx((10 * 1.5 + 15.5 * 5) / 6.5)


def test_pooled_oxygen_uses_sleep_weighted_mean_and_minimum(pooled):
    assert pooled.mean_spo2 == pytest.approx((96 * 6 + 93 * 8) / 14)
    assert pooled.nadir_spo2 == 87


def test_pooled_record_keeps_every_night_unchanged(pooled):
    assert pooled.study_date is None
    assert pooled.study_type == "home"
    first, second = pooled.nights
    assert pool_sleep_studies([first]) is first
    assert pool_sleep_studies([second, first]).nights == (second, first)


def test_nasal_flags_pool_only_when_nights_agree(pooled):
    first, second = [
        replace(night, used_nasal_steroid=True, used_nasal_strips=True)
        for night in pooled.nights
    ]
    agreeing = pool_sleep_studies([first, second])
    assert agreeing.used_nasal_steroid is True
    assert agreeing.used_nasal_strips is True
    other = replace(second, used_nasal_steroid=False, used_nasal_strips=False)
    with pytest.raises(ValueError, match="nights disagree on used_nasal_steroid"):
        pool_sleep_studies([first, other])
    explicit = pool_sleep_studies(
        [first, other], used_nasal_steroid=False, used_nasal_strips=True
    )
    assert explicit.used_nasal_steroid is False
    assert explicit.used_nasal_strips is True
    assert explicit.nights[0].used_nasal_steroid is True


@pytest.mark.parametrize("flag", [None, False, True])
def test_unknown_nasal_flags_stay_unknown_when_pooled(pooled, flag):
    first, second = pooled.nights
    other = replace(second, used_nasal_steroid=flag, used_nasal_strips=flag)
    result = pool_sleep_studies([first, other])
    assert first.used_nasal_steroid is first.used_nasal_strips is None
    assert result.used_nasal_steroid is result.used_nasal_strips is None


def test_pooling_fails_closed_on_unpoolable_input(pooled):
    first, second = pooled.nights
    with pytest.raises(ValueError, match="at least one"):
        pool_sleep_studies([])
    with pytest.raises(ValueError, match="study_type"):
        pool_sleep_studies([first, replace(second, study_type="psg")])
    with pytest.raises(ValueError, match="total_sleep_hours"):
        pool_sleep_studies([first, replace(second, total_sleep_hours=None)])
    with pytest.raises(ValueError, match="rei"):
        pool_sleep_studies([first, replace(second, obstructive_apneas=550)])


def test_night_without_counts_contributes_rei_times_hours(pooled):
    first, second = pooled.nights
    other = replace(second, obstructive_apneas=None, rei=11.5)
    result = pool_sleep_studies([first, other])
    assert result.rei == pytest.approx((36 + 11.5 * 8) / 14)
    assert result.obstructive_apneas is None


def test_study_sleep_time_date_and_nasal_flags_are_descriptive(pooled):
    wearable = estimate_sleep_burden(
        SleepMetrics(duration_hours=6.6, recovery_score=60.0)
    )
    first = pooled.nights[0]
    other = replace(
        first,
        total_sleep_hours=None,
        study_date=None,
        used_nasal_strips=True,
        used_nasal_steroid=True,
    )
    assert apply_sleep_study(wearable, first) == apply_sleep_study(wearable, other)


def test_single_study_payload_reports_unknown_nasal_flags(pooled):
    assert sleep_study_payload(pooled.nights[0]) == {
        "date": "2022-02-10",
        "type": "home",
        "rei": 6,
        "mean_spo2": 96,
        "nadir_spo2": 89,
        "obstructive_apneas": 21,
        "hypopneas": 12,
        "supine_fraction": 0.25,
        "supine_rei": 10,
        "used_nasal_steroid": None,
        "used_nasal_strips": None,
    }


def test_pooled_payload_and_wording_name_both_nights(pooled):
    payload = sleep_study_payload(pooled)
    assert payload["pooled"] is True
    assert payload["dates"] == ["2022-02-10", "2022-02-12"]
    assert payload["rei"] == 9.4286
    assert [night["rei"] for night in payload["nights"]] == [6, 12]
    assert payload["nights"][1]["total_sleep_hours"] == 8
    assert sleep_study_subject(payload, dated=True) == (
        "Your pooled home studies (February 10, 2022 and February 12, 2022)"
    )
    assert sleep_study_subject(payload, dated=False) == "Your pooled home studies"
    first = sleep_study_payload(pooled.nights[0])
    assert sleep_study_subject(first, dated=True) == "Your February 10, 2022 home study"
    assert sleep_study_subject(first, dated=False) == "Your home study"


def test_osa_personalization_describes_the_study_the_context_carries(
    made_up_person, pooled
):
    single = replace(made_up_person, home_sleep_study=pooled.nights[0])
    specs = build_additional_specs(load_baseline(single), single)
    assert specs["apap_nightly"].personalization.startswith(
        "Your February 10, 2022 home study showed mild OSA (REI 6.0/hr). "
    )
    assert specs["oral_appliance_custom"].personalization.startswith(
        "Your home study showed mild OSA (REI 6.0/hr), so "
    )
    specs = build_additional_specs(load_baseline(made_up_person), made_up_person)
    assert specs["apap_nightly"].personalization.startswith(
        "Your pooled home studies (February 10, 2022 and February 12, 2022) showed mild OSA "
        "(REI 9.4/hr). "
    )
    assert specs["oral_appliance_custom"].personalization.startswith(
        "Your pooled home studies showed mild OSA (REI 9.4/hr), so "
    )
