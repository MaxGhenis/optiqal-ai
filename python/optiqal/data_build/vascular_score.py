"""Fit conditional Poisson models to NHANES 1999–2010 (analysis of 2026-12-29).

Run with python -m optiqal.data_build.vascular_score <folder>. Put the NHANES
XPTs in raw-1999-2010/ under that folder, except PAQ and PAQIAF in the folder
itself. Use mort_<first year>.dat for each NCHS public linked mortality file
through 2019. Sources and file names are in docs/DATA_PROVENANCE.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ._nhanes import complete, examine

NAMES = (
    "smokes now",
    "stopped",
    "diabetes",
    "pressure",
    "non-HDL",
    "HDL",
    "kidney",
    "history at 70",
    "history per decade",
)


def linked(folder, year):
    people = examine(folder, year)
    people = people[people.age.between(30, 84)]
    deaths = pd.read_fwf(
        folder / f"mort_{year}.dat",
        colspecs=[(0, 14), (14, 15), (15, 16), (16, 19), (45, 48)],
        names=["id", "eligible", "dead", "cause", "months"],
        na_values=["."],
        index_col="id",
    )
    joined = people.join(
        deaths[deaths.eligible == 1].dropna(subset=["months"]), how="inner"
    )
    used = complete(joined)
    return used, len(people), len(joined)


def cells(p):
    """Split at five-year boundaries of attained age, starting halfway through a birthday year."""
    start = p.age.to_numpy() + 0.5
    end = start + p.months.to_numpy() / 12
    bands = np.arange(30, 105, 5)
    row, band = np.nonzero(
        (start[:, None] < bands + 5) & (end[:, None] > bands) & (end > start)[:, None]
    )
    lower = bands[band]
    years = np.minimum(end[row], lower + 5) - np.maximum(start[row], lower)
    c = p.iloc[row].reset_index(drop=True)
    c["age"] = lower + 2.5
    c["group"] = 2 * band + c.female.astype(int)
    c["years"] = years * c.weight
    died = (end[row] <= lower + 5) & c.dead.eq(1)
    c["vascular"] = c.weight * (died & c.cause.isin([1, 5]))
    c["other"] = c.weight * (died & ~c.cause.isin([1, 5]))
    return c


def fit(c, x, offset, event, penalty=0, sd=None, sign=None):
    """Condition on deaths in each sex and age group, then refit without wrong signs."""
    group = c.group.to_numpy()
    observed = c[event].to_numpy()
    deaths = np.bincount(group, weights=observed)
    exposure = c.years.to_numpy() * offset
    k = x.shape[1]
    ridge = penalty * np.square(sd if sd is not None else np.ones(k))
    keep = np.ones(k, dtype=bool)
    while True:
        design = x[:, keep]
        b = np.zeros(keep.sum())
        for _ in range(20):
            expected = exposure * np.exp(design @ b)
            total = np.bincount(group, weights=expected)
            expected *= deaths[group] / total[group]
            score = design.T @ (observed - expected) - ridge[keep] * b
            # Within-group covariance times the observed number of deaths.
            sums = np.array(
                [np.bincount(group, weights=expected * v) for v in design.T]
            )
            info = (
                design.T @ (expected[:, None] * design)
                - (sums / np.where(deaths, deaths, 1)) @ sums.T
                + np.diag(ridge[keep])
            )
            step = np.linalg.solve(info, score).clip(-1, 1)
            b += step
            if np.max(abs(step)) < 1e-4:
                break
        else:
            raise RuntimeError("Fit did not converge")
        if sign is None or np.all(sign[keep] * b >= 0):
            coefs = np.zeros(k)
            se = np.zeros(k)
            coefs[keep] = b
            se[keep] = np.sqrt(np.diag(np.linalg.inv(info)))
            return coefs, se
        keep[keep] = sign[keep] * b >= 0


def fit_scores(c):
    """Fit both causes on the same follow-up cells."""
    activity = np.take([1.4, 1.15, 1.0, 0.9], c.activity)
    lifestyle = (
        activity
        * np.take([1, 1.11, 1.44, 2.06], c.weight_class)
        * np.take([1, 1.34, 2.8], c.smoke.astype(int))
    )
    offset = (
        activity * 0.95 ** (3 * c.treated.to_numpy()) * 0.85 ** c.lowered.to_numpy()
    )
    known = np.column_stack([c.known, c.known * (c.age - 70) / 10])
    fade = 1 - 0.3 * (c.age.clip(50, 90).to_numpy() - 65) / 10
    terms = np.column_stack(
        [
            c.smoke == 2,
            c.smoke == 1,
            c.diabetes,
            (c.pressure - 110).clip(lower=0) / 20,
            c.non_hdl - 3.5,
            (c.hdl.clip(20, 100) * 0.02586 - 1.3) / 0.3,
            (60 - c.egfr).clip(lower=0) / 15,
        ]
    )
    x = np.column_stack([terms * fade[:, None], known])
    b, se = fit(
        c,
        x,
        offset,
        "vascular",
        50,
        [0.4, 0.45, 0.32, 1.05, 1.0, 1.3, 0.35, 0.33, 0.4],
        np.array([1, 1, 1, 1, 1, -1, 1, 0, 0]),
    )
    other, _ = fit(c, np.column_stack([known, c.diabetes]), lifestyle, "other")
    return b, se, other, known, lifestyle


def estimate(folder: Path):
    rounds, aged, matched = zip(*(linked(folder, y) for y in range(1999, 2011, 2)))
    p = pd.concat(rounds, ignore_index=True)
    print(
        f"aged {sum(aged)} incomplete {sum(matched) - len(p)} "
        f"nolink {sum(aged) - sum(matched)} used {len(p)}"
    )
    p["weight"] /= p.weight.mean()
    c = cells(p)
    print(f"{len(p)} people, {(c.vascular > 0).sum()} vascular deaths")
    b, se, other, known, lifestyle = fit_scores(c)
    print("own score, form B, d 0.3, penalty 50")
    for i, (name, value, error) in enumerate(zip(NAMES, b, se)):
        if not error:
            print(f"  {name} dropped")
            continue
        if i >= 7:
            ratios = f"{np.exp(value):.2f}"
        else:
            ratios = ", ".join(
                f"{np.exp(value * (1 - 0.3 * (age - 65) / 10)):.2f} at {age}"
                for age in (65, 50, 85)
            )
        print(f"  {name}: {value:.3f} ({error:.3f}) = {ratios}")
    print(
        "Other deaths (history at 70, per decade, diabetes):",
        *(f"{value:.3f} = {np.exp(value):.2f}" for value in other),
    )
    for event in ("vascular", "other"):
        comparison, _ = fit(c, known, lifestyle, event)
        print(
            "Step 2 with known disease",
            event,
            *(f"{v:.2f}" for v in np.exp(comparison)),
        )
    return b, se, other


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    estimate(parser.parse_args().folder)
