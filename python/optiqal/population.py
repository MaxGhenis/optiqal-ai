"""Compare each cause with the same survivors of a reference population."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .profile import (
    ACTIVITY_MORTALITY_RR,
    BMI_MORTALITY_RR,
    SMOKING_MORTALITY_RR,
    KnownLipidTreatment,
)
from .snapshots import SnapshotError, load_snapshot

WEIGHTS = ("normal", "overweight", "obese", "severely_obese")
SMOKING = ("never", "former", "current")
ACTIVITIES = ("sedentary", "light", "moderate", "active")
MIN_EFFECTIVE = 100
_DATA = load_snapshot("reference_people").data


@dataclass(frozen=True)
class People:
    age: np.ndarray
    bmi: np.ndarray
    smoke: np.ndarray
    activity: np.ndarray
    diabetes: np.ndarray
    high: np.ndarray
    known: np.ndarray
    pressure: np.ndarray
    non_hdl: np.ndarray
    egfr: np.ndarray
    treated: np.ndarray
    lowered: np.ndarray
    weight: np.ndarray
    squared: np.ndarray


def _read():
    rows = np.asarray(_DATA["rows"], dtype=float)
    maxima = [1, 80, 3, 2, 3, 1, 1, 1, 220, 21, 60, 1, 9, np.inf, np.inf]
    if (
        rows.ndim != 2
        or rows.shape[1] != len(maxima)
        or not np.isfinite(rows).all()
        or (rows < 0).any()
        or (rows > maxima).any()
        or (rows != rows.round()).any()
        or (rows[:, -2:] <= 0).any()
        or (rows[:, 1] < 20).any()
    ):
        raise SnapshotError("Invalid reference people")
    return {
        sex: People(*rows[rows[:, 0] == i, 1:].astype(int).T.copy())
        for i, sex in enumerate(("male", "female"))
    }


REFERENCE = _read()


@lru_cache(maxsize=256)
def weights(age, sex):
    """Age at entry fixes the cohort. Only deaths change its composition later."""
    p = REFERENCE[sex]
    middle = np.where(p.age == 80, _DATA["oldest"][sex], p.age + 0.5)
    near = np.exp(-0.5 * ((middle - (min(85, max(20, age)) + 0.5)) / 4) ** 2)
    return p.weight * near, p.squared * near**2


def match(profile, always=("has_hypertension", "has_diabetes", "has_vascular_disease")):
    """Keep the answers in ``always`` even if their effective count stays small."""
    p = REFERENCE[profile.sex]
    w, squared = weights(profile.age, profile.sex)
    keep = np.ones(len(w), dtype=bool)
    columns = {
        "has_hypertension": p.high,
        "has_diabetes": p.diabetes,
        "has_vascular_disease": p.known,
    }
    for answer in always:
        column, value = columns[answer], getattr(profile, answer)
        if value is not None:
            keep &= column == value
    smoking = profile.smoking_status
    optional = []
    if profile.bmi_category is not None:
        optional.append(p.bmi == WEIGHTS.index(profile.bmi_category))
    if profile.activity_level is not None:
        optional.append(p.activity == ACTIVITIES.index(profile.activity_level))
    if smoking is not None:
        optional.append(
            p.smoke != 2
            if smoking == "not_current"
            else p.smoke == SMOKING.index(smoking)
        )
    for dropped in range(len(optional) + 1):
        mask = keep.copy()
        for condition in optional[dropped:]:
            mask &= condition
        total = w[mask].sum()
        if total and total**2 >= MIN_EFFECTIVE * squared[mask].sum():
            break
    if not total:
        raise ValueError("No reference people share the clinical answers")
    return mask, w[mask] / total, dropped


def share_that_stopped(profile):
    """Former smokers among those who don't smoke now.

    Pressure and diabetes stay out of this match. They leave few people at some ages,
    and a share that jumps with such an answer can outweigh the answer's own effect.
    """
    mask, w, _ = match(profile, always=("has_vascular_disease",))
    smoking = REFERENCE[profile.sex].smoke[mask]
    return float(w[smoking == 1].sum() / w[smoking != 2].sum())


def lifestyle():
    """Include the current ratios in cache keys so a change also changes the average."""
    return tuple(
        tuple(mapping[key] for key in keys)
        for mapping, keys in (
            (BMI_MORTALITY_RR, WEIGHTS),
            (SMOKING_MORTALITY_RR, SMOKING),
            (ACTIVITY_MORTALITY_RR, ACTIVITIES),
        )
    )


@dataclass(frozen=True)
class Scores:
    vascular: np.ndarray
    offset: np.ndarray
    other: np.ndarray
    known: np.ndarray

    def at(self, age):
        # The fade stops changing, but the two disease interactions never do.
        fade = 1 - 0.3 * (np.clip(age, 50, 90) - 65) / 10
        decades = (age - 70) / 10
        return (
            self.offset
            * np.exp(fade * self.vascular + self.known * (1.027 - 0.183 * decades)),
            self.other * (1.48 * 0.91**decades) ** self.known,
        )


def scores(p, ratios, profile=None, mask=slice(None)):
    """The log coefficients are the three-decimal fit in data_build/vascular_score.py."""
    bmi, smoke, active = p.bmi[mask], p.smoke[mask], p.activity[mask]
    diabetes, known = p.diabetes[mask], p.known[mask]
    pressure, non_hdl, egfr = p.pressure[mask], p.non_hdl[mask] / 2, p.egfr[mask]
    treated, lowered = p.treated[mask], p.lowered[mask] / 4
    if profile is not None:
        if profile.bmi_category is not None:
            bmi = WEIGHTS.index(profile.bmi_category)
        if profile.activity_level is not None:
            active = ACTIVITIES.index(profile.activity_level)
        if profile.smoking_status in SMOKING:
            smoke = SMOKING.index(profile.smoking_status)
        if profile.systolic_bp is not None:
            pressure = profile.systolic_bp
        if profile.non_hdl is not None:
            non_hdl = profile.non_hdl * 0.02586
        if profile.egfr is not None:
            egfr = profile.egfr
        # A prescribed pressure drug stays in use. The cholesterol items
        # are valued separately, even if we borrow the untreated level.
        if profile.taking_bp_medication is not None or profile.systolic_bp is not None:
            treated = int(bool(profile.taking_bp_medication))
        if profile.non_hdl is not None or isinstance(profile, KnownLipidTreatment):
            lowered = 0
    weight, smoking, activity = ratios
    exercise = np.take(activity, active)
    z = (
        np.take([0.0, 0.089, 0.833], smoke)
        + 0.850 * diabetes
        + 0.328 * np.maximum(pressure - 110, 0) / 20
        + 0.044 * (non_hdl - 3.5)
        + 0.629 * np.maximum(60 - egfr, 0) / 15
    )
    return Scores(
        z,
        exercise * 0.95 ** (3 * treated) * 0.85**lowered,
        np.take(weight, bmi) * np.take(smoking, smoke) * exercise * 1.33**diabetes,
        known,
    )


def capped(y, x, limit):
    total = y + x
    factor = limit / np.maximum(total, limit)
    return y * factor, x * factor


def _balance(w, y, x, target_y, target_x, limit):
    """Solve for two multipliers so both causes balance after the common cap.

    Below the cap each cause changes only with its own multiplier. Above it,
    raising one cause displaces exactly as much of the other. This gives the
    two by two derivative with respect to the log multipliers.
    """
    mass = w.sum()
    a, b = target_y * mass / np.sum(w * y), target_x * mass / np.sum(w * x)
    for _ in range(15):
        v, o = a * y, b * x
        over = v + o > limit
        if not over.any():
            return a, b, v, o
        v, o = capped(v, o, limit)
        rv, ro = target_y * mass - np.sum(w * v), target_x * mass - np.sum(w * o)
        if max(abs(rv), abs(ro)) < 1e-14 * mass:
            return a, b, v, o
        cross = np.sum(w[over] * v[over] * o[over]) / limit
        dv = np.sum(w[~over] * v[~over]) + cross
        do = np.sum(w[~over] * o[~over]) + cross
        # When a cause is absent, only the other multiplier can change.
        if not target_x:
            a *= np.exp(rv / dv)
            continue
        if not target_y:
            b *= np.exp(ro / do)
            continue
        det = dv * do - cross**2
        a *= np.exp((rv * do + ro * cross) / det)
        b *= np.exp((ro * dv + rv * cross) / det)
    raise ArithmeticError("Could not balance deaths at the annual limit")


@lru_cache(maxsize=512)
def scales(age, sex, table, shares, ratios, limit):
    w = weights(age, sex)[0].copy()
    cohort = scores(REFERENCE[sex], ratios)
    factors = np.empty((2, len(table)))
    for t, (q, v) in enumerate(zip(table, shares)):
        y, x = cohort.at(age + t)
        a, b, vascular, other = _balance(w, y, x, q * v, q * (1 - v), limit)
        factors[:, t] = a, b
        w *= 1 - (vascular + other)
    return factors


def _clinical_groups(profile):
    """Fix the shares before a rare answer needs a wider set of donors."""
    if None not in (
        profile.has_hypertension,
        profile.has_diabetes,
        profile.has_vascular_disease,
    ):
        yield 1.0, profile
        return
    p = REFERENCE[profile.sex]
    mask, w, _ = match(profile)
    # Count joint answers so that the order of missing questions doesn't matter.
    cells = 4 * p.high[mask] + 2 * p.diabetes[mask] + p.known[mask]
    for code, share in enumerate(np.bincount(cells, weights=w)):
        if share:
            yield (
                share,
                replace(
                    profile,
                    has_hypertension=bool(code & 4),
                    has_diabetes=bool(code & 2),
                    has_vascular_disease=bool(code & 1),
                ),
            )


def _matched(profile, ratios):
    mask, w, _ = match(profile)
    p = REFERENCE[profile.sex]
    if profile.smoking_status == "not_current" and (p.smoke[mask] == 2).any():
        # Even after dropping smoking, the form's no rules out a current smoker.
        # Borrow the other answers from everyone, mixing never and former in
        # their proportions among non-smokers in the wider set.
        stopped = share_that_stopped(profile)
        for fraction, status in ((stopped, "former"), (1 - stopped, "never")):
            yield (
                fraction * w,
                scores(p, ratios, replace(profile, smoking_status=status), mask),
            )
    else:
        yield w, scores(p, ratios, profile, mask)


@lru_cache(maxsize=2048)
def personal(profile, table, shares, ratios, limit, sleep):
    age, sex = profile.age, profile.sex
    a, b = scales(age, sex, table, shares, ratios, limit)
    chance = profile.hypertension_probability
    groups = (
        [(1.0, profile)]
        if chance is None
        else [
            (
                mass,
                profile.with_hypertension(high),
            )
            for mass, high in ((chance, True), (1 - chance, False))
            if mass
        ]
    )
    # Work one year at a time to bound memory even with very few known answers.
    matches = []
    for mass, person in groups:
        for share, answered in _clinical_groups(person):
            for w, group in _matched(answered, ratios):
                matches.append((mass * share * w, group))
    vascular, other = np.zeros(len(table)), np.zeros(len(table))
    raw = 0.0
    for t, v in enumerate(shares):
        alive = 0.0
        for w, group in matches:
            y, x = group.at(age + t)
            if t == 0:
                raw += np.sum(w * (v * y + (1 - v) * x))
            vy, ox = capped(y * a[t] * sleep, x * b[t] * sleep, limit)
            alive += w.sum()
            vascular[t] += np.sum(w * vy)
            other[t] += np.sum(w * ox)
            w *= 1 - (vy + ox)
        vascular[t] /= alive
        other[t] /= alive
    vascular.setflags(write=False)
    other.setflags(write=False)
    return vascular, other, float(raw)
