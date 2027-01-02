"""How the life table and the shares of the population are read from their sources."""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from optiqal import population
from optiqal.data_build import cdc_life_table, reference_people, vascular_score
from optiqal.data_build._nhanes import complete, examine
from optiqal.snapshots import SnapshotError

# Made-up people, one in each column: a healthy one, a heavy smoker who doesn't move, one
# who stopped and does an hour of sport a week, and three who don't count: too young,
# without an answer on activity, and without an examination.
DEMO = {
    "SEQN": [1, 2, 3, 4, 5, 6],
    "RIAGENDR": [2, 1, 2, 1, 1, 2],
    "RIDAGEYR": [40, 80, 61, 19, 50, 50],
    "WTMEC2YR": [10.0, 20.0, 30.0, 40.0, 50.0, 0.0],
}
BMX = {"SEQN": [1, 2, 3, 4, 5, 6], "BMXBMI": [24.9, 35.0, 30.0, 22.0, 22.0, 22.0]}
SMQ = {
    "SEQN": [1, 2, 3, 4, 5, 6],
    "SMQ020": [2, 1, 1, 2, 2, 2],
    "SMQ040": [math.nan, 2, 3, math.nan, math.nan, math.nan],
}
PAQ = {
    "SEQN": [1, 2, 3, 4, 5, 6],
    # Vigorous exercise, moderate exercise, and walking or cycling to places. 99 days and
    # 9999 minutes are "don't know".
    "PAQ650": [1, 2, 1, 2, 1, 2],
    "PAQ655": [1, math.nan, 1, math.nan, 99, math.nan],
    "PAD660": [60, math.nan, 60, math.nan, 9999, math.nan],
    "PAQ665": [2, 2, 2, 2, 2, 2],
    "PAQ670": [math.nan] * 6,
    "PAD675": [math.nan] * 6,
    "PAQ635": [1, 2, 2, 2, 2, 2],
    "PAQ640": [3, math.nan, math.nan, math.nan, math.nan, math.nan],
    "PAD645": [10, math.nan, math.nan, math.nan, math.nan, math.nan],
}


@pytest.fixture
def survey(monkeypatch, tmp_path):
    files = {"DEMO": DEMO, "BMX": BMX, "SMQ": SMQ, "PAQ": PAQ}

    for name, fields in {
        "DIQ": {"DIQ010": 2},
        "MCQ": {"MCQ160" + c: 2 for c in "BCDEF"},
        "BPX": {"BPXSY1": 120, "BPXDI1": 72},
        "BPQ": {
            "BPQ050A": [1, 2, 2, 2, 2, 2],
            "BPQ020": 2,
            "BPQ100D": [1, 2, 2, 2, 2, 2],
        },
        "TCHOL": {"LBXTC": 200},
        "HDL": {"LBDHDD": 50},
        "BIOPRO": {"LBXSCR": 1},
    }.items():
        files[name] = {"SEQN": DEMO["SEQN"], **fields}

    def read(path, format):
        assert format == "xport"
        return pd.DataFrame(files[path.stem[:-2]]).astype(float)

    monkeypatch.setattr(pd, "read_sas", read)
    return complete(examine(tmp_path, 2015))


def test_both_drugs_are_undone_before_rounding(survey):
    treated = survey.iloc[0]
    # 120 + 15 mm Hg. Total 200 / .8 = 250, less HDL 50.
    # The 50 mg/dL restored is also what the drug lowered.
    assert treated.pressure == 135
    assert treated.non_hdl == pytest.approx(5.172)
    assert treated.lowered == pytest.approx(1.293)


def test_survey_groups_and_merging(survey):
    assert survey[["weight_class", "smoke", "activity"]].values.tolist() == [
        [0, 0, 2],
        [3, 2, 0],
        [2, 1, 1],
    ]
    survey["high"] = 0
    survey["weight"] *= 100
    snapshot = reference_people.snapshot_data(pd.concat([survey, survey]), {})
    assert snapshot["count"] == 6
    assert len(snapshot["rows"]) == 3
    assert snapshot["rows"][0] == [0, 80, 3, 2, 0, 0, 0, 0, 120, 8, 60, 0, 0, 40, 800]


def test_follow_up_crosses_an_age_band(survey):
    p = survey.iloc[:1].assign(age=44, dead=1, cause=5, months=18)
    c = vascular_score.cells(p)
    assert list(c.years) == [5, 10]
    assert list(c.vascular) == [0, 10]
    assert list(c.other) == [0, 0]


def test_wrong_sign_is_removed_before_refitting():
    data = pd.DataFrame(
        dict(group=[0, 0, 0], years=[1.0, 1.0, 1.0], vascular=[10.0, 20.0, 5.0])
    )
    x = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    b, _ = vascular_score.fit(data, x, np.ones(3), "vascular", sign=np.ones(2))
    assert b == pytest.approx([math.log(20 / 7.5), 0.0])


def test_fitted_terms_and_treatment_offsets_agree_with_survival(monkeypatch, capsys):
    # Each cell has equal exposure after treatment and activity. The two
    # ages separate history from its age slope. The weighted deaths solve the
    # score equations at the original unrounded fit with penalty 50, plus two
    # deaths shifted to the high-HDL row to force the refit.
    c = pd.DataFrame(
        dict(
            group=[0] * 9 + [1] * 2,
            age=[62.5] * 9 + [77.5] * 2,
            years=10000.0,
            activity=2,
            weight_class=0,
            treated=0,
            lowered=0,
            smoke=0,
            diabetes=0,
            pressure=110,
            non_hdl=3.5,
            egfr=60,
            hdl=1.3 / 0.02586,
            known=0,
            other=100.0,
            vascular=[
                24.408,
                162.3493911,
                71.0118094,
                163.0868444,
                107.5780797,
                68.9472934,
                128.9335324,
                65.7562978,
                207.9287518,
                56.4023179,
                143.5976821,
            ],
        )
    )
    c.loc[[1, 2], "smoke"] = [2, 1]
    c.loc[3, "diabetes"] = 1
    c.loc[4, "pressure"] = 130
    c.loc[5, "non_hdl"] = 4.5
    c.loc[6, "egfr"] = 45
    c.loc[7, "hdl"] = 1.6 / 0.02586
    c.loc[[8, 10], "known"] = 1
    c.loc[[1, 2, 6, 8, 10], "activity"] = [0, 1, 3, 0, 3]
    c.loc[[3, 8, 10], "weight_class"] = [2, 1, 3]
    c.loc[[3, 4], "treated"] = 1
    c.loc[[3, 5], "lowered"] = [1, 2]
    # Construct the offsets by hand so a missing drug effect changes the fit.
    vascular_offset = np.array(
        [1, 1.4, 1.15, 0.95**3 * 0.85, 0.95**3, 0.85**2, 0.9, 1, 1.4, 1, 0.9]
    )
    c["years"] /= vascular_offset
    lifestyle = np.array(
        [1, 1.4 * 2.8, 1.15 * 1.34, 1.44, 1, 1, 0.9, 1, 1.4 * 1.11, 1, 0.9 * 2.06]
    )
    c["other"] = 0.01 * c.years * lifestyle
    c.loc[3, "other"] *= 1.33
    c.loc[8, "other"] *= 1.48 * 0.91**-0.75
    c.loc[10, "other"] *= 1.48 * 0.91**0.75
    fitted, se, other, *_ = vascular_score.fit_scores(c)
    assert np.exp(other) == pytest.approx([1.48, 0.91, 1.33])
    assert se[5] == 0
    current, former, diabetes, pressure, lipid, _, kidney, history, slope = (
        fitted.round(3)
    )
    rows = SimpleNamespace(
        **{k: v.to_numpy() for k, v in c.items()}, bmi=c.weight_class.to_numpy()
    )
    rows.non_hdl = rows.non_hdl * 2
    rows.lowered = rows.lowered * 4
    score = population.scores(rows, population.lifestyle())
    for age in (65, 75):
        vascular, rest = score.at(age)
        actual = np.log(vascular / vascular_offset)
        expected_other = lifestyle * np.exp(
            rows.known * (other[0] + other[1] * (age - 70) / 10)
            + rows.diabetes * other[2]
        )
        assert rest == pytest.approx(expected_other)
        expected = np.array(
            [0, current, former, diabetes, pressure, lipid, kidney, 0]
        ) * (1 - 0.03 * (age - 65))
        assert actual[:8] == pytest.approx(expected)
        assert actual[8] == pytest.approx(history + slope * (age - 70) / 10)

    monkeypatch.setattr(
        vascular_score, "linked", lambda *_: (c.assign(weight=1.0), len(c), len(c))
    )
    monkeypatch.setattr(vascular_score, "cells", lambda _: c)
    vascular_score.estimate(None)
    report = capsys.readouterr().out.splitlines()
    for name, ratio in [("history at 70", "2.79"), ("history per decade", "0.83")]:
        (line,) = (line for line in report if line.startswith(f"  {name}:"))
        assert line.endswith(f"= {ratio}")


def sheet(sex, ages=range(100), title=None):
    rows = [{"A": title or cdc_life_table.FILES[sex][1]}, {"A": "Age (years)"}]
    rows += [
        {"A": f"{age}–{age + 1}", "B": "0.0123456789", "G": "40.0"} for age in ages
    ]
    rows.append({"A": "100 and over", "B": "1", "G": "2.019"})
    return rows + [{"A": "SOURCE: National Center for Health Statistics"}]


def test_the_life_table_is_read_row_by_row():
    data = cdc_life_table.snapshot_data({sex: sheet(sex) for sex in ("male", "female")})
    assert data["life_expectancy_at_100"] == {"male": 2.02, "female": 2.02}
    assert list(data["life_table"]["male"]) == [str(age) for age in range(101)]
    assert set(np.unique(list(data["life_table"]["male"].values()))) == {0.012346, 1.0}


@pytest.mark.parametrize(
    "rows, message",
    [
        (sheet("female"), "the sheet isn't"),
        (sheet("male", ages=range(99)), "one by one"),
    ],
)
def test_another_table_is_refused(rows, message):
    with pytest.raises(SnapshotError, match=message):
        cdc_life_table.snapshot_data({"male": rows, "female": sheet("female")})
