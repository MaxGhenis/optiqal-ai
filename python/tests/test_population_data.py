"""How the life table and the shares of the population are read from their sources."""

import math

import numpy as np
import pandas as pd
import pytest

from optiqal.data_build import cdc_life_table, lifestyle_shares
from optiqal.population import LIFESTYLE_GROUPS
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

    def read(path, format):
        assert format == "xport"
        return pd.DataFrame(files[path.stem]).astype(float)

    monkeypatch.setattr(lifestyle_shares.pd, "read_sas", read)
    monkeypatch.setattr(
        lifestyle_shares, "ROUNDS", (("2015", tuple(files), "WTMEC2YR", 2.0),)
    )
    return lifestyle_shares.people(tmp_path)


def test_who_is_in_which_group(survey):
    """Vigorous minutes count twice: 2 x 60 and 30 on foot make 150."""
    assert survey.to_dict("records") == [
        {
            "sex": "female",
            "age": 40.0,
            "weight": 20.0,
            "group": "normal/never/moderate",
        },
        {
            "sex": "male",
            "age": 80.0,
            "weight": 40.0,
            "group": "severely_obese/current/sedentary",
        },
        {"sex": "female", "age": 61.0, "weight": 60.0, "group": "obese/former/light"},
    ]


def test_people_of_about_the_same_age_count_by_their_distance(survey):
    """The two women are 21 years apart, and their weights are 20 and 60."""
    # Everybody lives to 100 in this table, so the living of 80 and more are 90.5 old.
    immortal = {sex: dict.fromkeys(range(101), 0.0) for sex in ("male", "female")}
    shares = lifestyle_shares.snapshot_data(survey, immortal)["lifestyle_shares"]
    assert list(shares["female"]) == [str(age) for age in range(20, 90, 5)]
    near = [20 * math.exp(-((10 / 4) ** 2) / 2), 60 * math.exp(-((11 / 4) ** 2) / 2)]
    at_50 = shares["female"]["50"]
    assert at_50["normal/never/moderate"] == pytest.approx(
        near[0] / sum(near), abs=1e-6
    )
    assert at_50["obese/former/light"] == pytest.approx(near[1] / sum(near), abs=1e-6)
    for own in shares.values():
        for row in own.values():
            assert tuple(row) == tuple("/".join(group) for group in LIFESTYLE_GROUPS)
            assert sum(row.values()) == pytest.approx(1.0, abs=1e-4)
    assert lifestyle_shares.mean_age_of_the_oldest(immortal["male"]) == 90.5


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
