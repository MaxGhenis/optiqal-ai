"""How the people of the United States live, and the average of a ratio over them.

The life table is the average of everybody: people who smoke and people who don't, light
and heavy ones, active and inactive ones. A ratio for one person says how he compares
with a healthy person and not with that average. So the death rate divides it by the
average of the same ratio over the people of his sex and age. This module holds who
those people are, and works the average out.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

from .snapshots import load_snapshot

WEIGHTS = ("normal", "overweight", "obese", "severely_obese")
SMOKING = ("never", "former", "current")
ACTIVITIES = ("sedentary", "light", "moderate", "active")
# Weight, smoking and activity of each group.
LIFESTYLE_GROUPS = tuple(product(WEIGHTS, SMOKING, ACTIVITIES))

# Judgment: people under 20 live as those of 20 do, and people over 85 as those of 85.
# NHANES gives every age from 80 on as 80, so nothing more is known about them.
LIFESTYLE_AGES = tuple(range(20, 90, 5))

_SNAPSHOT = load_snapshot("lifestyle_shares")
# Each group's share of the people of a sex and age, by age and then by group.
LIFESTYLE_SHARES = {
    sex: np.array(
        [
            list(row.values())
            for row in _SNAPSHOT.age_rows(
                "lifestyle_shares",
                sex,
                columns=tuple("/".join(group) for group in LIFESTYLE_GROUPS),
                ages=LIFESTYLE_AGES,
                sums_to=1.0,
                tolerance=1e-4,
            ).values()
        ]
    )
    for sex in ("male", "female")
}


def lifestyle_shares(age: int, sex: str) -> np.ndarray:
    """The share of each of :data:`LIFESTYLE_GROUPS` among the people of a sex and age."""
    by_group = LIFESTYLE_SHARES[sex].T
    return np.array([np.interp(age, LIFESTYLE_AGES, shares) for shares in by_group])


def share_that_stopped(age: int, sex: str) -> float:
    """Among the people who don't smoke, the share of those who did once."""
    shares = lifestyle_shares(age, sex)
    never, former = (
        sum(s for s, group in zip(shares, LIFESTYLE_GROUPS) if group[1] == status)
        for status in ("never", "former")
    )
    return float(former / (never + former))


def average_ratio(
    ratios: tuple[float, ...], age: int, sex: str, table: np.ndarray, limit: float
) -> np.ndarray:
    """The average ratio of the people of a sex and starting age, in each later year.

    ``ratios`` has one value for each of :data:`LIFESTYLE_GROUPS`. ``table`` is the life
    table's chance of dying in each year from ``age`` on.
    """
    shares = tuple(lifestyle_shares(age, sex).tolist())
    return _average_of_the_living(ratios, shares, tuple(table.tolist()), limit)


@lru_cache(maxsize=1024)
def _average_of_the_living(
    ratios: tuple[float, ...],
    shares: tuple[float, ...],
    table: tuple[float, ...],
    limit: float,
) -> np.ndarray:
    """The average ratio over the groups, weighted by how many are still alive.

    A group's chance of dying is the table's times its own ratio over the average, up to
    ``limit``. People with a high ratio die sooner, so the average falls from year to
    year. With these averages the chances of all groups, weighted by who is still alive,
    give the table's back in every year. Where a group reaches ``limit``, the average is
    a little lower, so that the others make up for it.
    """
    ratio, alive = np.array(ratios), np.array(shares)
    averages = np.empty(len(table))
    for year, chance in enumerate(table):
        at_limit = np.zeros(len(ratio), dtype=bool)
        while True:
            everybody = alive.sum()
            if at_limit.any():
                everybody -= limit / chance * alive[at_limit].sum()
            average = np.sum((alive * ratio)[~at_limit]) / everybody
            above = chance * ratio > limit * average
            if np.array_equal(above, at_limit):
                break
            at_limit = above
        averages[year] = average
        alive = alive * (1.0 - np.minimum(chance * ratio / average, limit))
    averages.setflags(write=False)
    return averages
