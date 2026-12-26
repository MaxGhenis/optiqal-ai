"""The average of a person's ratio, worked out a second time for the tests.

It reads the shares from the file and goes through the years one group at a time, in
plain numbers. Where a rate reaches its limit, it searches for the average instead of
solving for it, so an error in ``optiqal.population`` can't cancel out.
"""

import json
from functools import lru_cache
from pathlib import Path

import optiqal
from optiqal.lifecycle import CDC_LIFE_TABLE
from optiqal.profile import (
    ACTIVITY_MORTALITY_RR,
    BMI_MORTALITY_RR,
    SMOKING_MORTALITY_RR,
)

SHARES = json.loads(
    (
        Path(optiqal.__file__).parent / "data" / "snapshots" / "lifestyle_shares.json"
    ).read_text()
)["data"]["lifestyle_shares"]
RATE_LIMIT = 0.99


def table_rate(age, sex):
    """The life table's rate, which stays the same from 100 on."""
    return CDC_LIFE_TABLE[sex][min(age, 100)]


def group_share(age, sex, group):
    """A group's share at an age, on a straight line between the ages of the file."""
    age = min(max(age, 20), 85)
    lower = age - age % 5
    upper = min(lower + 5, 85)
    part = (age - lower) / 5
    row = SHARES[sex]
    return (1 - part) * row[str(lower)][group] + part * row[str(upper)][group]


@lru_cache(maxsize=None)
def average_ratios(age, sex, years=131):
    """The average ratio of the people who are still alive, for each later year."""
    groups = []
    for group in SHARES[sex]["20"]:
        weight, smoking, activity = group.split("/")
        ratio = (
            BMI_MORTALITY_RR[weight]
            * SMOKING_MORTALITY_RR[smoking]
            * ACTIVITY_MORTALITY_RR[activity]
        )
        groups.append([ratio, group_share(age, sex, group)])
    averages = []
    for year in range(years):
        rate = table_rate(age + year, sex)
        everybody = sum(alive for _, alive in groups)

        def deaths(average):
            return sum(
                alive * min(rate * ratio / average, RATE_LIMIT)
                for ratio, alive in groups
            )

        average = sum(ratio * alive for ratio, alive in groups) / everybody
        if max(ratio for ratio, _ in groups) * rate / average > RATE_LIMIT:
            low, high = 0.01, average
            for _ in range(60):
                average = (low + high) / 2
                if deaths(average) > rate * everybody:
                    low = average
                else:
                    high = average
        averages.append(average)
        for group in groups:
            group[1] *= 1 - min(rate * group[0] / average, RATE_LIMIT)
    return tuple(averages)


def person_rate(age, sex, year, ratio, sleep=1.0):
    """The rate, that many years from now, of a person who is this old today."""
    rate = table_rate(age + year, sex) * sleep
    if ratio is not None:
        rate *= ratio / average_ratios(age, sex)[year]
    return min(rate, RATE_LIMIT)
