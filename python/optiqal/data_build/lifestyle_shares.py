"""Build the shares of weight, smoking and activity from public NHANES files.

Download the files of :data:`ROUNDS` from ``https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/
<year>/DataFiles/<name>.xpt`` into one folder and run from ``python/``::

    python -m optiqal.data_build.lifestyle_shares --source <folder>

``--check`` writes nothing. It compares the committed shares with their pinned checksum.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from optiqal.data_build._common import write_snapshot
from optiqal.snapshots import SnapshotError, data_checksum, load_snapshot, snapshot_dir

SNAPSHOT_NAME = "lifestyle_shares"
EXPECTED_DATA_SHA256 = (
    "4c0cc7dd1acb01ae155682ed0bb457e3f788dfc6e97e2e8cb515e186130d0c25"
)
# The year in the address, the names of the files, the examination weight and the years
# that a round covers.
ROUNDS = (
    ("2011", ("DEMO_G", "BMX_G", "SMQ_G", "PAQ_G"), "WTMEC2YR", 2.0),
    ("2013", ("DEMO_H", "BMX_H", "SMQ_H", "PAQ_H"), "WTMEC2YR", 2.0),
    ("2015", ("DEMO_I", "BMX_I", "SMQ_I", "PAQ_I"), "WTMEC2YR", 2.0),
    ("2017", ("P_DEMO", "P_BMX", "P_SMQ", "P_PAQ"), "WTMECPRP", 3.2),
)
WEIGHTS = ("normal", "overweight", "obese", "severely_obese")
SMOKING = ("never", "former", "current")
ACTIVITIES = ("sedentary", "light", "moderate", "active")
GROUPS = tuple(f"{w}/{s}/{a}" for w in WEIGHTS for s in SMOKING for a in ACTIVITIES)
AGES = tuple(range(20, 90, 5))
# Judgment: people of about the same age stand in for one another, with a weight that
# falls like a bell curve with this standard deviation, in years.
SMOOTHING_YEARS = 4.0
TOP_CODED_AGE = 80

PROVENANCE = {
    "source": (
        "CDC NCHS, National Health and Nutrition Examination Survey, 2011-2012, "
        "2013-2014, 2015-2016 and 2017-March 2020"
    ),
    "url": "https://wwwn.cdc.gov/nchs/nhanes/",
    "table": (
        "DEMO, BMX, SMQ and PAQ of each round; people of 20 and older with an "
        "examination weight and all three answers"
    ),
    "retrieved": "2026-12-26",
    "generator": "python -m optiqal.data_build.lifestyle_shares --source <folder>",
    "version": 1,
    "groups": (
        "body-mass index under 25, 25-30, 30-35, 35 and more / never 100 cigarettes, "
        "stopped, smokes now / minutes a week in leisure and getting about, vigorous "
        "ones counted twice: none, under 150, 150-300, 300 and more"
    ),
    "weighting": (
        "examination weights in proportion to the years of each round; smoothed over "
        "age by a bell curve with a standard deviation of 4 years"
    ),
    "top_coded_age": (
        "NHANES gives every age from 80 on as 80. These people stand at the mean age "
        "of the living over 80 in the life table"
    ),
}


def _minutes(paq: pd.DataFrame, asked: str, days: str, minutes: str) -> pd.Series:
    """Minutes a week of one kind of activity: 0 for a no, missing if it isn't clear."""
    known = paq[days].between(0, 7) & paq[minutes].between(0, 1000)
    did = (paq[days] * paq[minutes]).where(known & (paq[asked] == 1))
    return did.mask(paq[asked] == 2, 0.0)


def people(folder: Path) -> pd.DataFrame:
    """One row for each person: sex, age, weight in the average, and group."""
    rounds = []
    for _, names, weight, years in ROUNDS:
        files = [
            pd.read_sas(folder / f"{name}.xpt", format="xport").set_index("SEQN")
            for name in names
        ]
        demo, bmx, smq, paq = files
        minutes = (
            2 * _minutes(paq, "PAQ650", "PAQ655", "PAD660")
            + _minutes(paq, "PAQ665", "PAQ670", "PAD675")
            + _minutes(paq, "PAQ635", "PAQ640", "PAD645")
        )
        smokes = pd.Series(pd.NA, index=smq.index, dtype="object")
        smokes[smq["SMQ020"] == 2] = "never"
        smokes[(smq["SMQ020"] == 1) & smq["SMQ040"].isin([1, 2])] = "current"
        smokes[(smq["SMQ020"] == 1) & (smq["SMQ040"] == 3)] = "former"
        rows = pd.DataFrame(
            {
                "sex": demo["RIAGENDR"].map({1: "male", 2: "female"}),
                "age": demo["RIDAGEYR"].round(),
                "weight": demo[weight] * years,
                "bmi": bmx["BMXBMI"].reindex(demo.index),
                "smoking": smokes.reindex(demo.index),
                # The files hold some zeros as tiny numbers.
                "minutes": minutes.round(3).reindex(demo.index),
            }
        )
        rounds.append(rows[(rows["age"] >= 20) & (rows["weight"] > 0)].dropna())
    everybody = pd.concat(rounds, ignore_index=True)
    heavy = pd.cut(
        everybody["bmi"], [0, 25, 30, 35, np.inf], right=False, labels=WEIGHTS
    )
    active = pd.cut(
        everybody["minutes"], [-1, 0, 150 - 1e-9, 300 - 1e-9, np.inf], labels=ACTIVITIES
    )
    everybody["group"] = (
        heavy.astype(str) + "/" + everybody["smoking"] + "/" + active.astype(str)
    )
    return everybody[["sex", "age", "weight", "group"]]


def mean_age_of_the_oldest(rates: dict[int, float]) -> float:
    """The mean age of the living of 80 and older in a life table."""
    alive, everybody, years = 1.0, 0.0, 0.0
    for age in range(TOP_CODED_AGE, 101):
        everybody += alive
        years += alive * (age + 0.5)
        alive *= 1.0 - rates[age]
    return years / everybody


def snapshot_data(
    everybody: pd.DataFrame, life_table: dict[str, dict[int, float]]
) -> dict[str, Any]:
    """Each group's share by sex and age."""
    shares: dict[str, dict[str, dict[str, float]]] = {}
    for sex in ("male", "female"):
        own = everybody[everybody["sex"] == sex]
        oldest = mean_age_of_the_oldest(life_table[sex])
        middle = (own["age"] + 0.5).where(own["age"] < TOP_CODED_AGE, oldest)
        shares[sex] = {}
        for age in AGES:
            near = np.exp(-(((middle - (age + 0.5)) / SMOOTHING_YEARS) ** 2) / 2)
            by_group = (own["weight"] * near).groupby(own["group"]).sum()
            by_group = by_group.reindex(GROUPS, fill_value=0.0) / by_group.sum()
            shares[sex][str(age)] = {
                group: round(float(share), 6) for group, share in by_group.items()
            }
    return {"lifestyle_shares": shares}


def validate_committed_snapshot() -> None:
    snapshot = load_snapshot(SNAPSHOT_NAME)
    if data_checksum(snapshot.data) != EXPECTED_DATA_SHA256:
        raise SnapshotError(f"{snapshot.path}: data does not match the pinned checksum")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--check", action="store_true", help="validate the committed snapshot only"
    )
    action.add_argument("--source", type=Path, help="the folder with the NHANES files")
    args = parser.parse_args(argv)
    if args.source is not None:
        table = load_snapshot("cdc_life_table")
        rates = {
            sex: table.age_table("life_table", sex, maximum=1.0)
            for sex in ("male", "female")
        }
        # The table's last row is everybody of 100 and older. Nobody is followed further.
        path = write_snapshot(
            snapshot_dir() / f"{SNAPSHOT_NAME}.json",
            PROVENANCE,
            snapshot_data(people(args.source), rates),
        )
        print(f"Wrote {path}")
        return
    validate_committed_snapshot()
    print("Validated the shares of weight, smoking and activity.")


if __name__ == "__main__":
    main()
