"""An independent survival calculation from the survey rows and life table.

Balance deaths by proportional rescaling, then integrate individual paths by
cumulative products. No production matching or score calculation is used.
"""

from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np

from optiqal import lifecycle
from optiqal.profile import ProtocolProfile
from optiqal.snapshots import load_snapshot

DATA = load_snapshot("reference_people").data
BMI = ("normal", "overweight", "obese", "severely_obese")
ACTIVITY = ("sedentary", "light", "moderate", "active")
SMOKING = ("never", "former", "current")


def table_rate(age, sex):
    return lifecycle.CDC_LIFE_TABLE[sex][min(age, 100)]


@lru_cache(maxsize=2)
def survey(sex):
    rows = np.asarray(DATA["rows"], dtype=int)
    return rows[rows[:, 0] == int(sex == "female")]


@lru_cache(maxsize=256)
def entry(age, sex):
    rows = survey(sex)
    middle = np.where(rows[:, 1] < 80, rows[:, 1] + 0.5, DATA["oldest"][sex])
    k = np.exp(-((middle - 0.5 - np.clip(age, 20, 85)) ** 2) / 32)
    return rows, rows[:, 13] * k, rows[:, 14] * k**2


def donors(person, clinical=(5, 6, 7)):
    rows, w, squared = entry(person.age, person.sex)
    # Start with the clinical group and try the narrowest eligible subset.
    masks = [np.ones(len(w), dtype=bool)]
    for col, value in [
        (5, person.has_diabetes),
        (6, person.has_hypertension),
        (7, person.has_vascular_disease),
    ]:
        if value is not None and col in clinical:
            masks[0] &= rows[:, col] == value
    for col, value, options in [
        (3, person.smoking_status, SMOKING),
        (4, person.activity_level, ACTIVITY),
        (2, person.bmi_category, BMI),
    ]:
        if value is not None:
            keep = (
                rows[:, col] < 2
                if value == "not_current"
                else rows[:, col] == options.index(value)
            )
            masks.append(masks[-1] & keep)
    for mask in reversed(masks):
        total = w[mask].sum()
        if total and total**2 >= 100 * squared[mask].sum():
            break
    return rows[mask], w[mask] / w[mask].sum()


def _terms(rows, person=None):
    bmi, smoking, activity, diabetes = rows[:, 2:6].T
    history, bp, lipid, kidney, drug, lowered = rows[:, 7:13].T
    lipid, lowered = lipid / 2, lowered / 4
    if person:
        if person.bmi_category:
            bmi = BMI.index(person.bmi_category)
        if person.activity_level:
            activity = ACTIVITY.index(person.activity_level)
        if person.smoking_status in SMOKING:
            smoking = SMOKING.index(person.smoking_status)
        if person.systolic_bp is not None:
            bp = person.systolic_bp
            drug = 0
        if person.taking_bp_medication is not None:
            drug = int(person.taking_bp_medication)
        if person.non_hdl is not None:
            lipid = 0.02586 * person.non_hdl
        if person.non_hdl is not None or isinstance(person, ProtocolProfile):
            lowered = 0
        if person.egfr is not None:
            kidney = person.egfr
    effort = np.array([1.4, 1.15, 1, 0.9])[activity]
    log_risk = (
        0.833 * (smoking == 2)
        + 0.089 * (smoking == 1)
        + 0.85 * diabetes
        + 0.0164 * np.maximum(0, bp - 110)
        + 0.044 * (lipid - 3.5)
        + 0.629 / 15 * np.maximum(0, 60 - kidney)
    )
    vascular = effort * 0.95 ** (drug * 3) * 0.85**lowered
    other = (
        effort
        * np.array([1, 1.11, 1.44, 2.06])[bmi]
        * np.array([1, 1.34, 2.8])[smoking]
        * 1.33**diabetes
    )

    def at(age):
        fade = np.clip(2.95 - age * 0.03, 0.25, 1.45)
        decades = (age - 70) / 10
        return (
            vascular * np.exp(fade * log_risk + history * (1.027 - 0.183 * decades)),
            other * np.where(history, 1.48 * 0.91**decades, 1.0),
        )

    return at


@lru_cache(maxsize=512)
def _factors(start, sex, last):
    rows, initial, _ = entry(start, sex)
    at = _terms(rows)
    w = initial.copy()
    out = []
    for age in range(start, last + 1):
        q, v = table_rate(age, sex), lifecycle.get_vascular_share(age, sex)
        y, x = at(age)
        target = w.sum() * q * np.array([v, 1 - v])
        a, b = target / [np.sum(w * y), np.sum(w * x)]
        for _ in range(80):
            ratio = np.maximum(1, (a * y + b * x) / 0.99)
            if ratio.max() == 1:
                break
            increase = target / [np.sum(w * a * y / ratio), np.sum(w * b * x / ratio)]
            if max(abs(increase - 1)) < 1e-14:
                break
            a, b = (a, b) * increase
        else:
            raise AssertionError("Reference calibration failed")
        out.append((a, b))
        w *= 1 - np.minimum(0.99, a * y + b * x)
    return np.array(out).T


def smoking_shares(person):
    """A no to smoking: never and former, whatever the answers on pressure and diabetes."""
    if person.smoking_status != "not_current":
        return [(1.0, person.smoking_status)]
    others, v = donors(person, clinical=(7,))
    amounts = [v[others[:, 3] == i].sum() for i in (0, 1)]
    return [(a / sum(amounts), s) for a, s in zip(amounts, SMOKING) if a]


def lifestyle_factor(person):
    smoking = sum(
        share * (1, 1.34, 2.8)[SMOKING.index(s)] for share, s in smoking_shares(person)
    )
    return (
        (1, 1.11, 1.44, 2.06)[BMI.index(person.bmi_category)]
        * (1.4, 1.15, 1, 0.9)[ACTIVITY.index(person.activity_level)]
        * smoking
    )


def _groups(profile):
    rows, weights = donors(profile)
    for d, h, c in product((False, True), repeat=3):
        share = weights[(rows[:, 5] == d) & (rows[:, 6] == h) & (rows[:, 7] == c)].sum()
        if not share:
            continue
        person = replace(
            profile, has_diabetes=d, has_hypertension=h, has_vascular_disease=c
        )
        for fraction, status in smoking_shares(person):
            settled = replace(person, smoking_status=status)
            group, w = donors(settled)
            yield w * share * fraction, _terms(group, settled)


@lru_cache(maxsize=256)
def reference(profile, sleep=1.0, last=99):
    start, sex = profile.age, profile.sex
    ages = np.arange(start, last + 1)
    shares = tuple(lifecycle.get_vascular_share(a, sex) for a in ages)
    a, b = _factors(start, sex, last)
    assert profile.hypertension_probability is None
    alive = np.zeros(len(ages))
    deaths = np.zeros((2, len(ages)))
    raw = 0.0
    for weights, at in _groups(profile):
        y, x = at(ages[:, None])
        raw += np.sum(weights * (shares[0] * y[0] + (1 - shares[0]) * x[0]))
        v, o = y * a[:, None] * sleep, x * b[:, None] * sleep
        factor = np.minimum(1.0, 0.99 / np.maximum(1e-100, v + o))
        survivors = np.ones_like(factor)
        survivors[1:] = np.cumprod(1 - (v + o)[:-1] * factor[:-1], axis=0)
        survivors *= weights
        alive += survivors.sum(axis=1)
        deaths[0] += (v * factor * survivors).sum(axis=1)
        deaths[1] += (o * factor * survivors).sum(axis=1)
    return deaths / alive, raw


def person_rate(profile, year, sleep=1.0):
    return reference(profile, sleep)[0][:, year].sum()
