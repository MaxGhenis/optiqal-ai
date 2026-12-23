"""Regression checks for snapshot sleep inputs (A1-A4)."""

import sqlite3
from dataclasses import replace

import pytest

from optiqal.protocol_ground_up import load_baseline, resolve_protocol_context
from optiqal.sleep_baseline import (
    MIN_EIGHT_NIGHTS,
    duration_for_construct,
    duration_sd_for_construct,
)


@pytest.fixture
def snapshot(tmp_path):
    # Never mutate the personal database; copy the synthetic fixture to SQLite.
    context = resolve_protocol_context(None)
    source = sqlite3.connect(f"file:{context.health_db}?mode=ro", uri=True)
    path = tmp_path / "snapshot.sqlite"
    conn = sqlite3.connect(path)
    source.backup(conn)
    source.close()
    # A historical snapshot must still have full windows when run today.
    conn.execute("UPDATE sleep_nights SET date=date(date, '-10 year')")
    conn.execute("UPDATE body_comp SET date=date(date, '-10 year')")
    conn.execute(
        "UPDATE sleep_nights SET whoop_sleep_hours=9, whoop_light_min=180, "
        "whoop_deep_min=60, whoop_rem_min=120, eight_sleep_min=390, "
        "eight_social_jetlag_min=CASE WHEN CAST(substr(date, 9, 2) AS INT)%2 "
        "THEN -60 ELSE 60 END"
    )
    conn.commit()
    yield conn, replace(context, health_db=path)
    conn.close()


def test_duration_uses_asleep_columns_and_explicit_construct(snapshot):
    conn, context = snapshot
    calibrated = load_baseline(context)
    measured = load_baseline(replace(context, duration_construct="measured"))
    assert calibrated["sleep_90d"]["whoop_sleep_h"] == 6
    assert calibrated["derived"]["measured_sleep_h_90d"] == 6.25
    # offset(6.25) = 0.80 - (1 - 34/60) * 0.25 = 0.69 h
    assert calibrated["derived"]["combined_sleep_h_90d"] == 6.94
    assert measured["derived"]["combined_sleep_h_90d"] == 6.25
    # The burden follows the construct: 0.75 h short of 7 h as measured, 0.06 h on
    # the self-report scale the 7 h threshold is on.
    burden = calibrated["derived"]["calibrated_self_report_duration_burden"]
    assert 0 < burden < calibrated["derived"]["measured_duration_burden"]
    assert calibrated["derived"]["measured_duration_burden"] == pytest.approx(
        0.5, abs=0.01
    )
    for baseline, value in (
        (calibrated, burden),
        (measured, calibrated["derived"]["measured_duration_burden"]),
    ):
        assert baseline["derived"]["sleep_component_burdens"][
            "duration"
        ] == pytest.approx(value, abs=1e-3)
    assert (
        calibrated["window_anchor_date"]
        == conn.execute("SELECT MAX(date) FROM sleep_nights").fetchone()[0]
    )
    assert calibrated["sleep_90d"]["nights"] == 91
    assert calibrated["sleep_30d"]["nights"] == 31
    assert calibrated["training_180d"]["days"] == 181
    assert calibrated["body_comp_180d"]["days"] > 0
    assert calibrated["sleep_90d"]["eight_social_jetlag"] == 60


def test_the_baseline_pairs_nights_and_reports_each_sigma(snapshot):
    from optiqal.sleep import DURATION_THRESHOLD_SD_H, duration_burden
    from optiqal.sleep_baseline import (
        DEVICE_BIAS_SD_H,
        LAUDERDALE_BIAS_SE_H,
        LAUDERDALE_CALIBRATION_BETA,
        LAUDERDALE_CALIBRATION_BETA_SE,
    )

    _, context = snapshot
    baseline = load_baseline(context)
    derived = baseline["derived"]
    sigma = derived["sleep_duration_uncertainty"]
    # Synthetic fixture: WHOOP 6.0 h and Eight 6.5 h on every one of 91 nights.
    assert sigma["paired_nights"] == sigma["nights"] == 91
    assert sigma["device_difference_whoop_minus_eight_mean_h"] == -0.5
    # Half the 0.5 h offset is less than the two devices' mean bias may be.
    device_sd = DEVICE_BIAS_SD_H / 2**0.5
    assert sigma["device_bias_sd_h"] == pytest.approx(device_sd, abs=1e-4)
    assert sigma["sampling_sd_h"] == 0
    assert derived["measured_sleep_h_90d"] == 6.25
    # offset(6.25) = 0.80 - (1 - 34/60) * 0.25 = 0.6917 h
    offset = 0.80 - (26 / 60) * 0.25
    assert sigma["self_report_offset_h"] == pytest.approx(offset, abs=1e-4)
    assert derived["calibrated_self_report_sleep_h_90d"] == 6.94
    assert derived["combined_sleep_h_90d"] == 6.94
    offset_sd = (
        LAUDERDALE_BIAS_SE_H**2 + (0.25 * LAUDERDALE_CALIBRATION_BETA_SE) ** 2
    ) ** 0.5
    # Over three SDs below 7.85 h, so the calibration's slope carries the SD.
    calibrated_sd = (
        (LAUDERDALE_CALIBRATION_BETA * device_sd) ** 2 + offset_sd**2
    ) ** 0.5
    assert sigma["self_report_offset_sd_h"] == pytest.approx(offset_sd, abs=1e-4)
    assert sigma["construct_sd_h"] == pytest.approx(calibrated_sd, abs=1e-4)
    assert sigma["threshold_sd_h"] == pytest.approx(DURATION_THRESHOLD_SD_H, abs=1e-4)
    assert sigma["total_sd_h"] == pytest.approx(
        (calibrated_sd**2 + DURATION_THRESHOLD_SD_H**2) ** 0.5, abs=1e-4
    )
    expected = duration_burden(6.25 + offset, calibrated_sd)
    assert derived["calibrated_self_report_duration_burden"] == pytest.approx(
        expected, abs=1e-4
    )
    assert derived["sleep_component_burdens"]["duration"] == pytest.approx(
        expected, abs=1e-3
    )
    # Near 7 h the hinge is convex, so averaging over the uncertainty gives
    # more burden than the point hinge at the same mean, (7 - 6.9417) / 1.5.
    point = (7.0 - (6.25 + offset)) / 1.5
    assert point < derived["calibrated_self_report_duration_burden"] < 0.5


def test_eight_breathing_and_stale_debt_are_inert_and_no_trial_is_invented(snapshot):
    conn, context = snapshot
    before = load_baseline(context)
    conn.execute(
        "UPDATE sleep_nights SET eight_breathing_score=0.01, eight_sleep_debt_min=9999"
    )
    conn.commit()
    after = load_baseline(context)
    assert after == before
    assert after["derived"]["airway_response_signal"] == 0
    assert "No dated" in after["derived"]["airway_response_note"]
    assert "airway_trial_windows" not in after


def test_sparse_eight_components_fall_back_independently(snapshot):
    conn, context = snapshot
    conn.execute(
        "UPDATE sleep_nights SET eight_sleep_min=NULL, eight_quality_score=NULL"
    )
    conn.execute(
        "UPDATE sleep_nights SET eight_sleep_min=480, eight_quality_score=0 "
        "WHERE date IN (SELECT date FROM sleep_nights ORDER BY date DESC LIMIT ?)",
        (MIN_EIGHT_NIGHTS - 1,),
    )
    conn.commit()
    baseline = load_baseline(context)
    assert baseline["sleep_90d"]["eight_sleep_h"] is None
    # Too few nights for Eight's own average, but each still counts in the
    # combined one: nine shared nights put Eight 2 h above WHOOP, and with a 1 h
    # spread between nights that moves the others by 0.87 h rather than 1 h.
    weight = 0.72 / (0.72 + 1 / 9)
    assert baseline["derived"]["measured_sleep_h_90d"] == pytest.approx(
        (9 * 7 + 82 * (6 + weight)) / 91, abs=0.005
    )
    sigma = baseline["derived"]["sleep_duration_uncertainty"]
    assert sigma["devices"] == ["whoop", "eight"]
    assert (sigma["nights"], sigma["paired_nights"]) == (91, 9)
    assert baseline["sleep_90d"]["eight_quality"] is None
    assert baseline["derived"]["sleep_component_burdens"]["quality"] == 0
    assert baseline["sleep_90d"]["eight_waso"] == 20
    conn.execute(
        "UPDATE sleep_nights SET eight_quality_score=0 "
        "WHERE date IN (SELECT date FROM sleep_nights ORDER BY date DESC LIMIT ?)",
        (MIN_EIGHT_NIGHTS,),
    )
    conn.commit()
    assert load_baseline(context)["derived"]["sleep_component_burdens"]["quality"] == 1


def test_empty_windows_preserve_none(snapshot):
    conn, context = snapshot
    conn.execute("DELETE FROM sleep_nights")
    conn.commit()
    baseline = load_baseline(context)
    assert baseline["window_anchor_date"] is None
    assert baseline["sleep_90d"]["nights"] == 0
    assert baseline["sleep_90d"]["whoop_sleep_h"] is None
    assert baseline["derived"]["combined_sleep_h_90d"] is None
    assert baseline["derived"]["measured_sleep_h_90d"] is None
    assert baseline["derived"]["sleep_component_burdens"]["duration"] == 0


def test_an_item_note_says_when_sleep_was_not_measured(snapshot):
    from optiqal.protocol_ground_up import build_specs

    conn, context = snapshot
    conn.execute("UPDATE sleep_nights SET whoop_light_min=NULL, eight_sleep_min=NULL")
    conn.commit()
    note = build_specs(load_baseline(context), context)["magnesium_200"].personalization
    assert "duration construct is not measured;" in note


def test_duration_construct_is_validated():
    assert duration_for_construct(None, "measured") is None
    with pytest.raises(ValueError, match="duration construct"):
        duration_for_construct(7, "invalid")
    with pytest.raises(ValueError, match="duration construct"):
        duration_sd_for_construct(7, 0.1, "invalid")


def test_gate_override_survives_payload_reconstruction(snapshot):
    from optiqal.protocol_ground_up import protocol_sleep_estimate_from_baseline_dict

    _, context = snapshot
    baseline = load_baseline(replace(context, breathing_mortality_gate_override=0.5))
    estimate = protocol_sleep_estimate_from_baseline_dict(baseline)
    assert baseline["derived"]["sleep_breathing_mortality_gate"] == 0.5
    assert estimate.breathing_mortality_gate == 0.5
