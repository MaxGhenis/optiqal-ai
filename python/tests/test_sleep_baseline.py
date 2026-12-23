"""The averages that a personal run reads from its wearables. Synthetic nights only."""

import random
import statistics
from dataclasses import replace
from datetime import date, timedelta

import pytest

from optiqal.protocol_ground_up import build_additional_specs, load_baseline
from optiqal.sleep_baseline import (
    MIN_NIGHTS,
    SLEEP_READINGS,
    TRAINING_READINGS,
    duration_for_construct,
    duration_sd_for_construct,
    month_averages,
)

# Each average's column, and what one night gives.
COLUMNS = {
    "whoop_sleep_h": ("whoop_light_min", lambda v: v / 60),
    "whoop_recovery": ("whoop_recovery", float),
    "whoop_spo2": ("whoop_spo2", float),
    "eight_score": ("eight_score", float),
    "eight_quality": ("eight_quality_score", float),
    "eight_routine": ("eight_routine_score", float),
    "eight_sleep_h": ("eight_sleep_min", lambda v: v / 60),
    "eight_waso": ("eight_waso_min", float),
    "eight_latency": ("eight_latency_min", float),
    "eight_social_jetlag": ("eight_social_jetlag_min", abs),
    "eight_snore_pct": ("eight_snore_pct", float),
    "avg_strain": ("whoop_strain", float),
    "avg_hrv": ("whoop_hrv", float),
    "avg_rhr": ("whoop_rhr", float),
    "high_strain_share": ("whoop_strain", lambda v: float(v >= 14)),
    "very_high_strain_share": ("whoop_strain", lambda v: float(v >= 16)),
}
# The averages with decimals, and how many. The rest are whole numbers.
DIGITS = {
    "whoop_sleep_h": 1,
    "eight_sleep_h": 1,
    "whoop_spo2": 1,
    "high_strain_share": 2,
    "very_high_strain_share": 2,
}
# Every reading's usual value, where a small change in it changes the model's results.
USUAL = {
    "whoop_light_min": 342.0,
    "whoop_recovery": 55.0,
    "whoop_spo2": 92.5,
    "eight_score": 75.0,
    "eight_quality_score": 72.0,
    "eight_routine_score": 78.0,
    "eight_sleep_min": 360.0,
    "eight_waso_min": 45.0,
    "eight_latency_min": 30.0,
    "eight_social_jetlag_min": -70.0,
    "eight_snore_pct": 10.0,
    "whoop_strain": 9.0,
    "whoop_hrv": 100.0,
    "whoop_rhr": 46.0,
}


def set_nights(conn, first, last, **values):
    """Give the nights from `first` to `last` these values."""
    conn.execute(
        f"UPDATE sleep_nights SET {', '.join(f'{name}=?' for name in values)} "
        "WHERE date BETWEEN ? AND ?",
        (*values.values(), first, last),
    )
    conn.commit()


@pytest.fixture
def snapshot(synthetic_snapshot):
    """Usual nights up to 15 July 2001: April to June are the last three full months.

    WHOOP's deep and REM sleep are 0, so its light sleep is all of its sleep. The
    private logs stay closed, as in a published run.
    """
    conn, context = synthetic_snapshot
    set_nights(conn, "", "9", whoop_deep_min=0.0, whoop_rem_min=0.0, **USUAL)
    # January to June has 40 of 181 days at 14 or more, and 11 of them at 16 or more.
    set_nights(conn, "2001-01-01", "2001-01-29", whoop_strain=14.2)
    set_nights(conn, "2001-02-01", "2001-02-11", whoop_strain=16.2)
    return conn, replace(context, read_private_logs=False)


def test_each_average_covers_its_full_months(snapshot):
    _, context = snapshot
    baseline = load_baseline(context)
    assert baseline["window_end_date"] == "2001-06-30"
    assert baseline["sleep_3_months"] == {
        "whoop_sleep_h": 5.7,
        "whoop_recovery": 55,
        "whoop_spo2": 92.5,
        "eight_score": 75,
        "eight_quality": 72,
        "eight_routine": 78,
        "eight_sleep_h": 6.0,
        "eight_waso": 45,
        "eight_latency": 30,
        "eight_social_jetlag": 70,
        "eight_snore_pct": 10,
    }
    assert baseline["training_6_months"] == {
        "avg_strain": 10,
        "avg_hrv": 100,
        "avg_rhr": 46,
        "high_strain_share": 0.22,
        "very_high_strain_share": 0.06,
    }
    # There is no other average in the file.
    assert not {
        name for name in baseline if name.startswith(("sleep", "training", "body"))
    } - {"sleep_3_months", "training_6_months"}


@pytest.mark.parametrize("latest", ["2001-05-08", "2001-05-31", "2001-06-07"])
def test_the_months_read_change_once_a_month(snapshot, latest):
    """April counts from the night of 8 May, once it has been over for seven days."""
    conn, context = snapshot
    set_nights(conn, "2001-02-01", "2001-02-28", eight_sleep_min=300.0)
    conn.execute("DELETE FROM sleep_nights WHERE date > ?", (latest,))
    conn.commit()
    baseline = load_baseline(context)
    assert baseline["window_end_date"] == "2001-04-30"
    # February's 28 nights at 5 h, and 61 at 6 h.
    assert baseline["sleep_3_months"]["eight_sleep_h"] == 5.7


def test_nights_before_the_months_do_not_count(snapshot):
    """Three months for sleep, and six for training."""
    conn, context = snapshot
    before = load_baseline(context)
    conn.executemany(
        "INSERT OR IGNORE INTO sleep_nights (date) VALUES (?)",
        [(f"2000-12-{day:02}",) for day in range(1, 32)],
    )
    double = {column: 2 * usual for column, usual in USUAL.items()}
    set_nights(conn, "2000-12-01", "2000-12-31", **double)
    sleep_only = USUAL.keys() - {"whoop_strain", "whoop_hrv", "whoop_rhr"}
    set_nights(
        conn,
        "2001-03-01",
        "2001-03-31",
        **{column: double[column] for column in sleep_only},
    )
    assert load_baseline(context) == before


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(("months", "first"), [(3, "2001-04"), (6, "2001-01")])
def test_an_average_is_that_of_the_months_with_ten_nights(
    snapshot, seed, months, first
):
    """Worked out again night by night, with each column missing nights of its own."""
    conn, _ = snapshot
    rng = random.Random(seed)
    readings = {**SLEEP_READINGS, **TRAINING_READINGS}
    assert COLUMNS.keys() == readings.keys()
    kept: dict = {column: {} for column in USUAL}
    days = [row[0] for row in conn.execute("SELECT date FROM sleep_nights")]
    for column, usual in USUAL.items():
        month_nights: dict = {}
        for day in rng.sample(days, len(days)):
            month = month_nights.setdefault(
                day[:7], [rng.choice([0, 1, 9, 10, 11, 31]), 0]
            )
            value = None
            if month[1] < month[0]:
                month[1] += 1
                value = round(usual * rng.uniform(0.6, 1.5), 1)
                if first <= day[:7] < "2001-07":
                    kept[column].setdefault(day[:7], []).append(value)
            conn.execute(
                f"UPDATE sleep_nights SET {column}=? WHERE date=?", (value, day)
            )
    averages, months_counted = month_averages(conn, "2001-07-15", months, readings)
    for name, (column, reading) in COLUMNS.items():
        counted = [month for month in kept[column].values() if len(month) >= 10]
        values = [reading(value) for month in counted for value in month]
        assert months_counted[name] == len(counted)
        if not values:
            assert averages[name] is None
            continue
        step = 1 / 10 ** DIGITS.get(name, 0)
        if name.endswith("_share") and len(counted) < 3:
            step = 0.05
        assert averages[name] / step == pytest.approx(round(averages[name] / step))
        assert averages[name] == pytest.approx(
            statistics.fmean(values), abs=0.5 * step + 1e-9
        )


@pytest.mark.parametrize("name", COLUMNS)
@pytest.mark.parametrize("nights", [1, MIN_NIGHTS - 1, MIN_NIGHTS])
def test_a_reading_counts_from_ten_nights_of_a_month(snapshot, name, nights):
    """Whatever the other readings have, and whichever nights these are."""
    conn, context = snapshot
    column, _ = COLUMNS[name]
    set_nights(conn, "", "9", **{column: None})
    missing = load_baseline(context)
    for night in range(nights):
        day = f"2001-05-{3 + 3 * night - 2 * (night == 9):02}"
        set_nights(conn, day, day, **{column: 15.0})
    # Nine nights of the month before do not add up with these.
    set_nights(conn, "2001-04-22", "2001-04-30", **{column: 90.0})
    after = load_baseline(context)
    if nights < MIN_NIGHTS:
        assert after == missing
        return
    window = "training_6_months" if name in TRAINING_READINGS else "sleep_3_months"
    assert missing[window][name] is None
    assert after[window][name] == round(COLUMNS[name][1](15.0), DIGITS.get(name))


@pytest.mark.parametrize(
    ("nights", "shares"), [(MIN_NIGHTS - 1, (0.05, 0.05)), (MIN_NIGHTS, (0.06, 0.03))]
)
def test_a_share_of_days_is_rough_until_three_months_count(snapshot, nights, shares):
    conn, context = snapshot
    set_nights(conn, "", "9", whoop_strain=None)
    for month, days in (("01", 31), ("03", nights), ("06", 30)):
        set_nights(
            conn, f"2001-{month}-01", f"2001-{month}-{days:02}", whoop_strain=9.0
        )
    # With March 4 of 71 days are at 14 or more, and 2 at 16 or more. Without it, of 61.
    set_nights(conn, "2001-06-01", "2001-06-02", whoop_strain=15.0)
    set_nights(conn, "2001-06-03", "2001-06-04", whoop_strain=17.0)
    baseline = load_baseline(context)
    training = baseline["training_6_months"]
    assert (training["high_strain_share"], training["very_high_strain_share"]) == shares
    # The interval items read these shares, and so does the text of one.
    high, very_high = shares
    assert baseline["derived"]["structured_intensity_headroom"] == pytest.approx(
        1 - (0.30 * high / 0.35 + 0.70 * very_high / 0.08), abs=1e-3
    )
    note = build_additional_specs(baseline, context)["hiit_1x_week"].personalization
    assert f"about {100 * high:.0f}% of days at >=14 strain" in note


@pytest.mark.parametrize("scale", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("nights_before", [MIN_NIGHTS, 11, 30])
def test_the_averages_change_once_a_month(snapshot, nights_before, scale):
    """A night in the middle of July waits for August, with few nights or many."""
    conn, context = snapshot
    blank = dict.fromkeys(USUAL)
    latest = date(2001, 7, 14)
    set_nights(conn, "", str(latest - timedelta(days=nights_before)), **blank)
    conn.execute("DELETE FROM sleep_nights WHERE date > ?", (str(latest),))
    conn.commit()
    before = load_baseline(context)
    conn.execute("INSERT INTO sleep_nights (date) VALUES ('2001-07-15')")
    set_nights(
        conn,
        "2001-07-15",
        "2001-07-15",
        whoop_deep_min=0.0,
        whoop_rem_min=0.0,
        **{column: scale * usual for column, usual in USUAL.items()},
    )
    assert load_baseline(context) == before


@pytest.mark.parametrize("nights", [MIN_NIGHTS, 11, 30])
def test_a_month_enters_as_a_whole(snapshot, nights):
    """June comes in with the night of 8 July. July's own nights wait for August."""
    conn, context = snapshot
    set_nights(
        conn,
        "",
        str(date(2001, 6, 30) - timedelta(days=nights)),
        **dict.fromkeys(USUAL),
    )
    conn.execute("DELETE FROM sleep_nights WHERE date > '2001-06-30'")
    conn.commit()
    june = load_baseline(context)
    assert june["window_end_date"] == "2001-05-31"
    assert set(june["sleep_3_months"].values()) == {None}
    assert set(june["training_6_months"].values()) == {None}
    # Until then a late reading of June changes nothing.
    conn.executemany(
        "INSERT INTO sleep_nights (date) VALUES (?)",
        [(f"2001-07-0{day}",) for day in range(1, 8)],
    )
    late = {column: 2 * usual for column, usual in USUAL.items()}
    set_nights(conn, "2001-06-30", "2001-06-30", **late)
    waiting = load_baseline(context)
    assert waiting == june
    set_nights(conn, "2001-06-30", "2001-06-30", **USUAL)
    conn.execute("INSERT INTO sleep_nights (date) VALUES ('2001-07-08')")
    conn.commit()
    july = load_baseline(context)
    assert july["window_end_date"] == "2001-06-30"
    assert july["sleep_3_months"]["whoop_sleep_h"] == 5.7
    for scale in (0.0, 2.0):
        set_nights(
            conn,
            "2001-07-01",
            "2001-07-08",
            **{column: scale * usual for column, usual in USUAL.items()},
        )
        assert load_baseline(context) == july


def test_every_result_follows_from_the_averages_shown(snapshot):
    """The model reads the rounded averages.

    One night of each reading moves its average by 0.4 of the average's last digit,
    so the average still rounds to the same value, and every result is the same.
    """
    conn, context = snapshot
    before = load_baseline(context)
    for name, (column, _) in COLUMNS.items():
        if column == "whoop_strain":
            continue
        nights = 181 if name in TRAINING_READINGS else 91
        step = 60 if name.endswith("_sleep_h") else 1
        off = 0.4 * nights * step / 10 ** DIGITS.get(name, 0)
        value = USUAL[column] + (-off if USUAL[column] < 0 else off)
        set_nights(conn, "2001-05-05", "2001-05-05", **{column: value})
    set_nights(conn, "2001-01-05", "2001-01-05", whoop_strain=13.8)
    set_nights(conn, "2001-02-05", "2001-02-05", whoop_strain=15.8)
    assert load_baseline(context) == before


def test_a_month_of_ten_nights_counts_as_much_as_a_full_one(snapshot):
    """The margin of error is by month, so the same averages give the same results."""
    conn, context = snapshot
    set_nights(conn, "", "9", whoop_strain=USUAL["whoop_strain"])
    before = load_baseline(context)
    for month in range(1, 7):
        last = f"2001-{month:02}-31"
        set_nights(conn, f"2001-{month:02}-11", last, **dict.fromkeys(USUAL))
    assert load_baseline(context) == before


@pytest.mark.parametrize("name", COLUMNS)
def test_the_model_reads_each_average(snapshot, name):
    """But for Eight Sleep's overall score, which only the report gives."""
    conn, context = snapshot
    before = load_baseline(context)
    column, _ = COLUMNS[name]
    set_nights(conn, "2001-01-01", "2001-06-30", **{column: 1.2 * USUAL[column]})
    after = load_baseline(context)
    assert (after["derived"] != before["derived"]) == (name != "eight_score")


def test_each_average_goes_to_its_own_place(snapshot):
    _, context = snapshot
    baseline = load_baseline(context)
    burdens = baseline["derived"]["sleep_component_burdens"]
    expected = {
        "daytime": 0.8 * (65 - 55) / 20,
        "quality": (85 - 72) / 25,
        "continuity": 0.7 * (45 - 20) / 40 + 0.3 * (30 - 20) / 30,
        "regularity": 0.7 * (85 - 78) / 25 + 0.3 * (70 - 20) / 60,
    }
    for component, burden in expected.items():
        assert burdens[component] == pytest.approx(burden, abs=1e-3)
    headroom = 1 - (0.30 * 0.22 / 0.35 + 0.70 * 0.06 / 0.08)
    fitness = 0.5 * (50 - 46) / 15 + 0.5 * (100 - 80) / 60
    for name, value in (
        ("structured_intensity_headroom", headroom),
        ("fitness_signal", fitness),
        ("hiit_headroom", headroom * (1 - 0.35 * fitness)),
    ):
        assert baseline["derived"][name] == pytest.approx(value, abs=1e-3)
    note = build_additional_specs(baseline, context)["hiit_1x_week"].personalization
    assert "avg strain 10 with about 22% of days at >=14 strain" in note


def test_duration_uses_asleep_columns_and_explicit_construct(snapshot):
    conn, context = snapshot
    set_nights(
        conn,
        "",
        "9",
        whoop_sleep_hours=9,
        whoop_light_min=180,
        whoop_deep_min=60,
        whoop_rem_min=120,
        eight_sleep_min=390,
    )
    calibrated = load_baseline(context)
    measured = load_baseline(replace(context, duration_construct="measured"))
    assert calibrated["sleep_3_months"]["whoop_sleep_h"] == 6
    assert calibrated["derived"]["measured_sleep_h"] == 6.25
    # offset(6.25) = 0.80 - (1 - 34/60) * 0.25 = 0.69 h
    assert calibrated["derived"]["combined_sleep_h"] == 6.94
    assert measured["derived"]["combined_sleep_h"] == 6.25
    # The burden follows the construct: 0.75 h short of 7 h as measured, 0.06 h on
    # the self-report scale the 7 h threshold is on.
    burden = calibrated["derived"]["calibrated_self_report_duration_burden"]
    assert 0 < burden < calibrated["derived"]["measured_duration_burden"]
    assert calibrated["derived"]["measured_duration_burden"] == pytest.approx(
        0.5, abs=0.02
    )
    for baseline, value in (
        (calibrated, burden),
        (measured, calibrated["derived"]["measured_duration_burden"]),
    ):
        assert baseline["derived"]["sleep_component_burdens"][
            "duration"
        ] == pytest.approx(value, abs=1e-3)


def test_the_baseline_reports_each_sigma(synthetic_snapshot, synthetic_sleep_durations):
    from optiqal.sleep import DURATION_THRESHOLD_SD_H, duration_burden
    from optiqal.sleep_baseline import (
        DEVICE_BIAS_SD_H,
        LAUDERDALE_BIAS_SE_H,
        LAUDERDALE_CALIBRATION_BETA,
        LAUDERDALE_CALIBRATION_BETA_SE,
        NIGHTLY_SD_H,
    )

    conn, context = synthetic_snapshot
    synthetic_sleep_durations(conn, [(6.0, 6.5)] * 91)
    baseline = load_baseline(context)
    derived = baseline["derived"]
    sigma = derived["sleep_duration_uncertainty"]
    assert sigma["devices"] == ["whoop", "eight"]
    # Half the 0.5 h between them is less than their mean error may be.
    device_sd = DEVICE_BIAS_SD_H / 2**0.5
    assert sigma["device_sd_h"] == pytest.approx(device_sd, abs=1e-4)
    # Three months that count as ten nights each.
    assert sigma["sampling_sd_h"] == pytest.approx(NIGHTLY_SD_H / 30**0.5, abs=1e-4)
    measured_variance = device_sd**2 + NIGHTLY_SD_H**2 / 30
    assert sigma["measured_sd_h"] == pytest.approx(measured_variance**0.5, abs=1e-4)
    assert derived["measured_sleep_h"] == 6.25
    # offset(6.25) = 0.80 - (1 - 34/60) * 0.25 = 0.6917 h
    offset = 0.80 - (26 / 60) * 0.25
    assert sigma["self_report_offset_h"] == pytest.approx(offset, abs=1e-4)
    assert derived["calibrated_self_report_sleep_h"] == 6.94
    assert derived["combined_sleep_h"] == 6.94
    offset_sd = (
        LAUDERDALE_BIAS_SE_H**2 + (0.25 * LAUDERDALE_CALIBRATION_BETA_SE) ** 2
    ) ** 0.5
    # Over three SDs below 7.85 h, so the calibration's slope carries the SD.
    calibrated_sd = (
        LAUDERDALE_CALIBRATION_BETA**2 * measured_variance + offset_sd**2
    ) ** 0.5
    assert sigma["self_report_offset_sd_h"] == pytest.approx(offset_sd, abs=1e-4)
    assert sigma["construct_sd_h"] == pytest.approx(calibrated_sd, abs=2e-4)
    assert sigma["threshold_sd_h"] == pytest.approx(DURATION_THRESHOLD_SD_H, abs=1e-4)
    assert sigma["total_sd_h"] == pytest.approx(
        (calibrated_sd**2 + DURATION_THRESHOLD_SD_H**2) ** 0.5, abs=2e-4
    )
    expected = duration_burden(6.25 + offset, calibrated_sd)
    assert derived["calibrated_self_report_duration_burden"] == pytest.approx(
        expected, abs=2e-4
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
    set_nights(conn, "", "9", eight_breathing_score=0.01, eight_sleep_debt_min=9999)
    after = load_baseline(context)
    assert after == before
    assert after["derived"]["airway_response_signal"] == 0
    assert "No dated" in after["derived"]["airway_response_note"]
    assert "airway_trial_windows" not in after


def test_a_component_without_an_average_charges_nothing(snapshot):
    conn, context = snapshot
    set_nights(conn, "", "9", eight_sleep_min=None, eight_quality_score=None)
    baseline = load_baseline(context)
    assert baseline["derived"]["measured_sleep_h"] == 5.7
    sigma = baseline["derived"]["sleep_duration_uncertainty"]
    assert sigma["devices"] == ["whoop"]
    assert sigma["measured_sd_h"] == round((0.6**2 + 1.26**2 / 30) ** 0.5, 4)
    assert baseline["derived"]["sleep_component_burdens"]["quality"] == 0
    assert baseline["sleep_3_months"]["eight_waso"] == 45
    set_nights(conn, "2001-05-01", "2001-05-10", eight_quality_score=0)
    assert load_baseline(context)["derived"]["sleep_component_burdens"]["quality"] == 1


@pytest.mark.parametrize("stage", ["light", "deep", "rem"])
def test_a_night_without_all_its_stages_has_no_sleep_time(snapshot, stage):
    conn, context = snapshot
    set_nights(conn, "", "9", **{f"whoop_{stage}_min": None})
    assert load_baseline(context)["sleep_3_months"]["whoop_sleep_h"] is None


@pytest.mark.parametrize(
    ("column", "component", "weight"),
    [("eight_routine_score", "regularity", 0.7), ("whoop_recovery", "daytime", 0.8)],
)
def test_a_score_that_rounds_to_zero_is_low_and_not_missing(
    snapshot, column, component, weight
):
    conn, context = snapshot
    set_nights(conn, "", "9", eight_social_jetlag_min=0.0, **{column: 0.4})
    baseline = load_baseline(context)
    assert baseline["derived"]["sleep_component_burdens"][component] == weight
    set_nights(conn, "", "9", **{column: None})
    baseline = load_baseline(context)
    assert baseline["derived"]["sleep_component_burdens"][component] == 0


def test_heart_readings_without_an_average_say_nothing_about_fitness(snapshot):
    """Each adds its own part, and a rate of 60 or a variability of 80 adds none."""
    conn, context = snapshot
    both = load_baseline(context)["derived"]["fitness_signal"]
    set_nights(conn, "", "9", whoop_rhr=None)
    variability = load_baseline(context)["derived"]["fitness_signal"]
    set_nights(conn, "", "9", whoop_rhr=USUAL["whoop_rhr"], whoop_hrv=None)
    rate = load_baseline(context)["derived"]["fitness_signal"]
    assert min(rate, variability) > 0
    assert both == pytest.approx(rate + variability, abs=2e-3)
    set_nights(conn, "", "9", whoop_rhr=None, whoop_strain=None)
    derived = load_baseline(context)["derived"]
    assert (derived["fitness_signal"], derived["hiit_headroom"]) == (0, 1)
    set_nights(conn, "", "9", whoop_rhr=60.0, whoop_hrv=80.0)
    assert load_baseline(context)["derived"]["fitness_signal"] == 0


def test_the_report_says_which_device_has_too_few_nights(snapshot):
    """Nine nights leave every line and result as no nights do."""
    from optiqal.protocol_ground_up import build_additional_specs, sleep_lines

    conn, context = snapshot
    whoop = [column for column in USUAL if column.startswith("whoop")]
    set_nights(conn, "", "9", **dict.fromkeys(whoop))
    missing = load_baseline(context)
    nine = {column: USUAL[column] for column in whoop}
    set_nights(conn, "2001-06-11", "2001-06-19", **nine)
    baseline = load_baseline(context)
    assert baseline == missing
    scores = "- Three-month Whoop recovery: too few nights; Eight Sleep score: 75"
    assert scores in sleep_lines(baseline)
    note = build_additional_specs(baseline, context)["hiit_1x_week"].personalization
    assert note.startswith("Your Whoop has too few nights to show how often you train")


def test_no_nights_at_all(snapshot):
    conn, context = snapshot
    conn.execute("DELETE FROM sleep_nights")
    conn.commit()
    baseline = load_baseline(context)
    assert baseline["window_end_date"] is None
    assert set(baseline["sleep_3_months"].values()) == {None}
    assert set(baseline["training_6_months"].values()) == {None}
    assert baseline["derived"]["combined_sleep_h"] is None
    assert baseline["derived"]["measured_sleep_h"] is None
    assert baseline["derived"]["sleep_component_burdens"]["duration"] == 0


def test_an_item_note_says_when_sleep_was_not_measured(snapshot):
    from optiqal.protocol_ground_up import build_specs

    conn, context = snapshot
    set_nights(conn, "", "9", whoop_light_min=None, eight_sleep_min=None)
    note = build_specs(load_baseline(context), context)["magnesium_200"].personalization
    assert "duration construct is unknown;" in note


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
