"""What a change in cholesterol or blood pressure is worth.

Each item here declares what trials found it does to two measured risk factors, LDL
cholesterol and systolic blood pressure, and nothing else about its benefit. One set
of slopes turns the change into fewer vascular deaths and fewer non-fatal heart
attacks. So no item gets credit from an outcome trial of its own while another is
valued by its risk factors.

- **LDL.** It starts from the person's LDL without any of these items. What an item in
  use does is already in a measured level, so it is divided out first.
- **Blood pressure.** An item has one change for people with hypertension and one for
  people without. When it isn't known which a person is, each simulation draws it, for
  all items at once.
- **Vascular deaths** change by ``0.85 ** (LDL fall in mmol/L) * 0.95 ** (fall in mm
  Hg / 5)``. Other deaths stay as they are (``MortalityEffect.applies_to``).
- **Non-fatal heart attacks** change by slopes of their own. Each one costs quality of
  life in every later year (``HeartAttackEffect``).
- **A stack** is valued from its combined change, simulation by simulation: shares of
  LDL multiply and falls in pressure add. That value counts once, in place of what each
  item gives alone. The overlap pools (``stack_interactions``) have no part in that.

Non-fatal strokes and stent or bypass operations are left out. If the rest is right, that
makes a fall worth less here than it is. A fall counts in full from the first day, which
by itself makes it worth more.

Ratios are drawn on the log scale, and changes in LDL and pressure on their own scale.
The draws are named, so items that use one slope, or two doses of one estimate, use
the same draws.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, NamedTuple, Optional

import numpy as np

from .intervention import (
    AgeBandedIncidence,
    Distribution,
    HarmEffect,
    HeartAttackEffect,
    MortalityEffect,
    PairedDraws,
)
from .lifecycle import CONDITION_DECREMENTS, annual_death_rates
from .profile import Profile
from .simulate import (
    VascularYears,
    _hypertension_draws,
    active_years_curve,
    stable_random_seed,
    vascular_lives,
    vascular_qaly_by_year,
)

MG_DL_PER_MMOL_L = 38.67
SBP_SLOPE_MM_HG = 5.0
# All these items run with this seed. So their quality-of-life draws are the same, and
# a stack's value can be compared with theirs exactly.
RISK_FACTOR_SEED = stable_random_seed("cardiometabolic", "structured_qaly")

_Z_95 = 1.959963984540054
_Z_99 = 2.5758293035489004


def _sd(low: float, high: float, z: float = _Z_95) -> float:
    """The standard deviation behind an interval on a natural scale."""
    return (high - low) / (2.0 * z)


def _log_sd(low: float, high: float, z: float = _Z_95) -> float:
    return _sd(math.log(low), math.log(high), z)


# What is kept here is bytes. Each caller gets an array of its own over them, so nobody
# can change what the next one gets: not the numbers, and not their shape or type.


@lru_cache(maxsize=128)
def _normal_bytes(name: str, n: int) -> bytes:
    generator = np.random.default_rng(stable_random_seed("cardiometabolic", name))
    return generator.normal(size=n).tobytes()


def _normal_draws(name: str, n: int) -> np.ndarray:
    """Standard normal draws that belong to ``name``."""
    return np.frombuffer(_normal_bytes(name, n), dtype=float)


@dataclass(frozen=True)
class RiskSlope:
    """The risk ratio for one step down in a risk factor. ``ratio`` is the median."""

    name: str
    ratio: float
    log_sd: float

    def draws(self, n: int) -> np.ndarray:
        return np.exp(
            math.log(self.ratio) + self.log_sd * _normal_draws(f"slope:{self.name}", n)
        )


@dataclass(frozen=True)
class RiskSlopes:
    """Per 1 mmol/L lower LDL, and per 5 mm Hg lower systolic pressure."""

    ldl_death: RiskSlope
    ldl_attack_low_risk: RiskSlope
    ldl_attack_higher_risk: RiskSlope
    sbp_death: RiskSlope
    sbp_attack: RiskSlope


# LDL: Cholesterol Treatment Trialists 2012 (27 statin trials, PMC3437972). Deaths are
# those of people without vascular disease. The heart attacks are the non-fatal ones of
# all participants (appendix, webfigure 3) at a 5-year risk of 5-10% (low risk) and of
# 10-20%, with 99% intervals. The group under 5% had 0.46 (0.28 to 0.76), from 117 heart
# attacks. It isn't used, which is the more careful choice.
# Pressure: Blood Pressure Lowering Treatment Trialists 2021 (PMC8102467, figure 3):
# cardiovascular death and ischaemic heart disease, for all participants.
SLOPES = RiskSlopes(
    ldl_death=RiskSlope("ldl_death", 0.85, _log_sd(0.77, 0.95)),
    ldl_attack_low_risk=RiskSlope(
        "ldl_attack_low_risk", 0.60, _log_sd(0.49, 0.74, _Z_99)
    ),
    ldl_attack_higher_risk=RiskSlope(
        "ldl_attack_higher_risk", 0.73, _log_sd(0.65, 0.83, _Z_99)
    ),
    sbp_death=RiskSlope("sbp_death", 0.95, _log_sd(0.92, 0.99)),
    sbp_attack=RiskSlope("sbp_attack", 0.92, _log_sd(0.89, 0.95)),
)


@dataclass(frozen=True)
class Fall:
    """How much a risk factor falls: its centre and standard deviation."""

    centre: float
    sd: float

    def scaled(self, share: float) -> Fall:
        return Fall(self.centre * share, self.sd * share)


NO_FALL = Fall(0.0, 0.0)


@dataclass(frozen=True)
class RiskFactorEffect:
    """What trials found an item does to LDL and systolic pressure.

    ``evidence`` names the estimate. Two items with the same name are two doses of
    one estimate, so they take the same draws and their doses add up.
    """

    evidence: str
    # The share of LDL that it takes away.
    ldl_share: Fall = NO_FALL
    # A fall of so many mg/dL. Below zero is a rise.
    ldl_mg_dl: Fall = NO_FALL
    # The fall in its place when LDL without any of these items is above ``ldl_split``
    # (mg/dL). What else is in the stack makes no difference to that.
    ldl_mg_dl_above: Optional[Fall] = None
    ldl_split: Optional[float] = None
    # mm Hg.
    sbp_with_hypertension: Fall = NO_FALL
    sbp_without_hypertension: Fall = NO_FALL
    # The falls in pressure are in proportion to the dose, up to the one that they were
    # measured at. None: the item holds what the trials gave.
    dose_mg: Optional[float] = None
    full_dose_mg: Optional[float] = None

    def __post_init__(self) -> None:
        if self.ldl_share != NO_FALL and self.ldl_mg_dl != NO_FALL:
            raise ValueError(f"{self.evidence}: LDL falls by a share or by an amount")
        if (self.ldl_split is None) != (self.ldl_mg_dl_above is None):
            raise ValueError(
                f"{self.evidence}: a second fall needs the LDL it starts at"
            )
        # ``ldl_without_items`` counts on it.
        if (
            self.ldl_mg_dl_above is not None
            and self.ldl_mg_dl_above.centre < self.ldl_mg_dl.centre
        ):
            raise ValueError(
                f"{self.evidence}: the fall must be larger above the split"
            )
        if (self.dose_mg is None) != (self.full_dose_mg is None):
            raise ValueError(f"{self.evidence}: a dose needs the full dose beside it")

    @property
    def changes_ldl(self) -> bool:
        return any(
            fall not in (None, NO_FALL)
            for fall in (self.ldl_share, self.ldl_mg_dl, self.ldl_mg_dl_above)
        )

    @property
    def changes_pressure(self) -> bool:
        return NO_FALL != self.sbp_with_hypertension or (
            NO_FALL != self.sbp_without_hypertension
        )

    def payload(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RiskFactorEffect:
        return cls(
            **{
                name: Fall(**value) if isinstance(value, Mapping) else value
                for name, value in payload.items()
            }
        )


def _magnesium(dose_mg: float) -> RiskFactorEffect:
    """Trials with a median dose of 365 mg a day (PMC12529988, figure 4).

    Judgment: the fall is in proportion to the dose, up to 365 mg, though the trials
    showed no effect of the dose.
    """
    return RiskFactorEffect(
        evidence="magnesium",
        sbp_with_hypertension=Fall(2.96, _sd(0.38, 5.53)),
        sbp_without_hypertension=Fall(0.59, _sd(-0.37, 1.54)),
        dose_mg=dose_mg,
        full_dose_mg=365.0,
    )


# Ried 2013 (PMID 23590705), table 4A, prints LDL by the average level that a trial
# started from: +3.51 mg/dL (-2.57 to 9.59) at or below 130 mg/dL and -9.05 (-15.19 to
# -2.91) above it. The lower group holds Gardner 2007 (PMID 17325296), with 46% of its
# weight, and that trial took only people with an LDL of 130 to 190. So it is in the upper
# group here. The rest is the paper's: the trials' figures (figure 4) and the pooling
# (DerSimonian-Laird), which give the paper's own numbers for its own groups.
GARLIC_LDL_SPLIT = 130.0
GARLIC_LDL_UP_TO_SPLIT = Fall(-0.48, _sd(-8.79, 7.83))
GARLIC_LDL_ABOVE_SPLIT = Fall(8.09, _sd(1.88, 14.29))

# How much LDL rosuvastatin 5 mg takes off, for this path and for the public catalog's
# ratio (``study_differences.STEPS``). Cochrane 2014 (PMC6463960), analysis 3.2: 39.12%
# (37.12 to 41.11) in the 9 placebo-controlled trials, with 762 people. The review's
# headline figure, 41.3%, isn't used, because 16 of its 25 trials had no control group.
# Law 2003 (PMC162260), table 2, has 38%. Second reader: Claude (Optiqal coordinating
# session), 2026-12-25, checked against the printed total.
ROSUVASTATIN_5MG_LDL_SHARE = 0.3912

RISK_FACTOR_EFFECTS: dict[str, RiskFactorEffect] = {
    # The interval above is 1.0 point of the spread. Registered judgment: the rest, for
    # differences between people.
    "statin_5mg": RiskFactorEffect(
        evidence="rosuvastatin_5mg", ldl_share=Fall(ROSUVASTATIN_5MG_LDL_SHARE, 0.03)
    ),
    # LDL: see above. Registered judgments: the group of Gardner 2007, and that a limit
    # between trials holds for a person. Pressure: Ried 2016 (PMID 26764326), table 3,
    # the newest review with a figure for each group: 8.7 ± 2.2 and 1.5 ± 1.9. The ± is
    # taken as half of a 95% interval (docs/methodology.md).
    "garlic_1200": RiskFactorEffect(
        evidence="garlic",
        ldl_mg_dl=GARLIC_LDL_UP_TO_SPLIT,
        ldl_mg_dl_above=GARLIC_LDL_ABOVE_SPLIT,
        ldl_split=GARLIC_LDL_SPLIT,
        sbp_with_hypertension=Fall(8.7, _sd(6.5, 10.9)),
        sbp_without_hypertension=Fall(1.5, _sd(-0.4, 3.4)),
    ),
    # Pressure: Cochrane 2017 (PMC6478304), analysis 2.1. LDL: Tokede 2011 (PMID
    # 21559039).
    "cocoa_flavanols_500": RiskFactorEffect(
        evidence="cocoa_flavanols",
        ldl_mg_dl=Fall(5.90, _sd(1.32, 10.47)),
        sbp_with_hypertension=Fall(4.00, _sd(1.30, 6.71)),
        sbp_without_hypertension=Fall(0.65, _sd(-0.84, 2.13)),
    ),
    # The first one holds 400 mg, whatever its id says.
    "magnesium_200": _magnesium(400.0),
    "magnesium_citrate_150": _magnesium(150.0),
    # PMID 32434539.
    "egcg_400": RiskFactorEffect(
        evidence="green_tea", ldl_mg_dl=Fall(4.55, _sd(2.80, 6.31))
    ),
}


# ---------------------------------------------------------------------------
# Changes in the two risk factors
# ---------------------------------------------------------------------------


def _check_ldl(ldl: float) -> None:
    """Zero is allowed. The error doesn't repeat the level, because errors get logged."""
    if not 0.0 <= ldl < math.inf:
        raise ValueError("an LDL level must be a number from zero up")


def _is_above_split(ldl: float, effect: RiskFactorEffect) -> bool:
    """The small allowance keeps rounding from deciding it."""
    return effect.ldl_split is not None and ldl > effect.ldl_split + 1e-9


def _amount(effect: RiskFactorEffect, above: bool) -> Fall:
    return effect.ldl_mg_dl_above if above else effect.ldl_mg_dl


def _left_of_ldl(ldl: float, share: float, amount: float) -> float:
    """The part of LDL that is left after a fall by a share or by so many mg/dL."""
    return 1.0 if ldl == 0.0 else max(1.0 - share - amount / ldl, 0.0)


def ldl_with_items(ldl: float, effects: Sequence[RiskFactorEffect]) -> float:
    """LDL (mg/dL) with the items, at the centre of every effect.

    Judgment: a fall of so many mg/dL is a share of the LDL without the items. So all
    falls multiply, their order makes no difference, and LDL can't fall below zero.
    """
    _check_ldl(ldl)
    return ldl * math.prod(
        _left_of_ldl(
            ldl,
            effect.ldl_share.centre,
            _amount(effect, _is_above_split(ldl, effect)).centre,
        )
        for effect in effects
    )


def ldl_without_items(measured: float, in_use: Sequence[RiskFactorEffect]) -> float:
    """The LDL (mg/dL) at which these items would leave the measured level.

    It takes the centre of every effect. Two levels can fit an effect that is larger
    above some LDL: with 125 mg/dL measured, garlic may have changed 124.5 a little or
    have taken 8 mg/dL off 133. The lower one counts then (judgment). No level can fit an
    item that adds to LDL and a measured level below what it adds. That is refused, and
    the error doesn't repeat the level.
    """
    _check_ldl(measured)
    if measured == 0.0:
        return measured
    above = [False] * len(in_use)
    while True:
        ldl = _solve_ldl(
            measured,
            [effect.ldl_share.centre for effect in in_use],
            [
                _amount(effect, is_above).centre
                for effect, is_above in zip(in_use, above)
            ],
        )
        # A larger fall means more LDL without it, so this ends.
        now = [_is_above_split(ldl, effect) for effect in in_use]
        if now == above:
            break
        above = now
    if ldl == 0.0 or not math.isclose(
        ldl_with_items(ldl, in_use), measured, rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ValueError("no LDL level without the items in use fits the measured one")
    return ldl


def _solve_ldl(
    measured: float, shares: Sequence[float], amounts: Sequence[float]
) -> float:
    """The LDL that falls by these shares and amounts bring to ``measured``."""
    after_shares = measured / math.prod(1.0 - share for share in shares)
    amounts = [amount for amount in amounts if amount]
    if len(amounts) < 2:
        return max(after_shares + sum(amounts), 0.0)
    low, high = 0.0, after_shares + sum(max(amount, 0.0) for amount in amounts)
    for _ in range(100):
        middle = 0.5 * (low + high)
        left = middle * math.prod(_left_of_ldl(middle, 0.0, a) for a in amounts)
        if left < after_shares:
            low = middle
        else:
            high = middle
    return high


def _draw(fall: Fall, name: str, n: int) -> np.ndarray:
    return fall.centre + fall.sd * _normal_draws(name, n)


def ldl_fall_draws(
    ldl: float, effects: Sequence[RiskFactorEffect], n: int
) -> np.ndarray:
    """How far LDL (mg/dL) falls with all these items together, from ``ldl``."""
    _check_ldl(ldl)
    if ldl == 0.0:
        return np.zeros(n)
    left = np.ones(n)
    for effect in effects:
        if not effect.changes_ldl:
            continue
        name = f"{effect.evidence}:ldl"
        amount = _amount(effect, _is_above_split(ldl, effect))
        fall = _draw(effect.ldl_share, name, n) + _draw(amount, name, n) / ldl
        left = left * np.clip(1.0 - fall, 0.0, None)
    return ldl * (1.0 - left)


def _pressure_effects(
    effects: Sequence[RiskFactorEffect],
    hypertension: float | None,
) -> list[tuple[RiskFactorEffect, float]]:
    """Each estimate that changes pressure once, and the part of its fall that counts.

    The doses of one estimate add up, and together they get its whole fall at most.
    """
    once: dict[str, tuple[RiskFactorEffect, float]] = {}
    for effect in effects:
        if not effect.changes_pressure:
            continue
        if hypertension is None:
            raise ValueError(
                "A pressure effect needs a hypertension status or probability."
            )
        if effect.dose_mg is None or effect.full_dose_mg is None:
            once[effect.evidence] = effect, 1.0
        else:
            _, before = once.get(effect.evidence, (effect, 0.0))
            share = min(before + effect.dose_mg / effect.full_dose_mg, 1.0)
            once[effect.evidence] = effect, share
    return list(once.values())


def sbp_fall_draws(
    hypertension: float | None, effects: Sequence[RiskFactorEffect], n: int
) -> np.ndarray:
    """How far systolic pressure (mm Hg) falls with all these items together.

    ``hypertension`` is the chance of it. Each simulation has it or not, and that is the
    same one for every item.
    """
    fall = np.zeros(n)
    pressure = _pressure_effects(effects, hypertension)
    if not pressure:
        return fall
    has_it = _hypertension_draws(hypertension, n)
    for effect, share in pressure:
        yes = _draw(effect.sbp_with_hypertension, f"{effect.evidence}:sbp+", n)
        no = _draw(effect.sbp_without_hypertension, f"{effect.evidence}:sbp-", n)
        fall = fall + share * np.where(has_it, yes, no)
    return fall


def central_falls(
    ldl: float, hypertension: float | None, effects: Sequence[RiskFactorEffect]
) -> tuple[float, float]:
    """The falls in LDL (mg/dL) and pressure (mm Hg) at the centre of every effect.

    With an unknown status the fall in pressure is the average of its two centres.
    """
    return ldl - ldl_with_items(ldl, effects), sum(
        share
        * (
            hypertension * effect.sbp_with_hypertension.centre
            + (1.0 - hypertension) * effect.sbp_without_hypertension.centre
        )
        for effect, share in _pressure_effects(effects, hypertension)
    )


# ---------------------------------------------------------------------------
# From the changes to risk
# ---------------------------------------------------------------------------


class RatioDraws(NamedTuple):
    """Risk ratios of vascular death and of a non-fatal heart attack, by draw."""

    death: np.ndarray
    attack_low_risk: np.ndarray
    attack_higher_risk: np.ndarray


def ratio_draws(
    ldl: float,
    hypertension: float | None,
    effects: Sequence[RiskFactorEffect],
    n: int,
    slopes: RiskSlopes = SLOPES,
) -> RatioDraws:
    ldl_steps = ldl_fall_draws(ldl, effects, n) / MG_DL_PER_MMOL_L
    sbp_steps = sbp_fall_draws(hypertension, effects, n) / SBP_SLOPE_MM_HG
    by_pressure = slopes.sbp_attack.draws(n) ** sbp_steps
    return RatioDraws(
        death=slopes.ldl_death.draws(n) ** ldl_steps
        * slopes.sbp_death.draws(n) ** sbp_steps,
        attack_low_risk=slopes.ldl_attack_low_risk.draws(n) ** ldl_steps * by_pressure,
        attack_higher_risk=slopes.ldl_attack_higher_risk.draws(n) ** ldl_steps
        * by_pressure,
    )


def central_death_ratio(ldl_fall_mg_dl: float, sbp_fall_mm_hg: float) -> float:
    """The ratio for vascular death at the middle of both slopes."""
    return SLOPES.ldl_death.ratio ** (
        ldl_fall_mg_dl / MG_DL_PER_MMOL_L
    ) * SLOPES.sbp_death.ratio ** (sbp_fall_mm_hg / SBP_SLOPE_MM_HG)


@dataclass(frozen=True)
class RiskFactorPerson:
    """What these items need to know about a person."""

    # mg/dL, without any of these items.
    ldl: float
    profile: Profile
    # As in the lab report. None: not measured, so ``ldl`` is the US average.
    ldl_measured: Optional[float] = None
    # Exercise doses and the levels before treatment both depend on this list.
    items_in_use: tuple[str, ...] = ()
    # Percent. None: not measured.
    hba1c: Optional[float] = None
    glucose: Optional[float] = None
    triglycerides: Optional[float] = None
    creatinine: Optional[float] = None
    vitamin_d: Optional[float] = None

    @property
    def risk_items(self) -> tuple[str, ...]:
        return tuple(i for i in self.items_in_use if i in RISK_FACTOR_EFFECTS)

    @property
    def hypertension(self) -> float | None:
        return self.profile.expected_hypertension

    def __post_init__(self) -> None:
        for level in (self.ldl, self.ldl_measured):
            if level is not None:
                _check_ldl(level)


@dataclass(frozen=True)
class RiskFactorPlan:
    """One item's effect on one person's risk factors."""

    effect: RiskFactorEffect
    person: RiskFactorPerson

    def mortality(self, n: int) -> MortalityEffect:
        return MortalityEffect(
            hazard_ratio=PairedDraws(self._ratios(n).death), applies_to="vascular"
        )

    def heart_attacks(self, n: int) -> HeartAttackEffect:
        ratios = self._ratios(n)
        return HeartAttackEffect(
            low_risk_ratio=PairedDraws(ratios.attack_low_risk),
            higher_risk_ratio=PairedDraws(ratios.attack_higher_risk),
            annual_qaly_loss=Distribution(
                "point", {"value": CONDITION_DECREMENTS["heart_disease"]}
            ),
        )

    def _ratios(self, n: int) -> RatioDraws:
        return ratio_draws(self.person.ldl, self.person.hypertension, [self.effect], n)

    def payload(self) -> dict[str, Any]:
        """What the item changes, in numbers that JSON keeps exactly."""
        person = self.person
        ldl_fall, sbp_fall = central_falls(
            person.ldl, person.hypertension, [self.effect]
        )
        return {
            "effect": self.effect.payload(),
            "ldl_without_items": person.ldl,
            "ldl_assumed": person.ldl_measured is None,
            "items_in_use": list(person.risk_items),
            "hypertension_probability": person.hypertension,
            "ldl_fall_mg_dl": ldl_fall,
            "sbp_fall_mm_hg": sbp_fall,
            "vascular_death_ratio": central_death_ratio(ldl_fall, sbp_fall),
        }


# ---------------------------------------------------------------------------
# Several items together
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskSetting:
    """Everything besides the items that a stack's value depends on."""

    ldl: float
    profile: Profile
    hazard_multiplier: float
    discount_rate: float
    n_draws: int
    slopes: RiskSlopes = SLOPES
    heart_attack_annual_loss: float = CONDITION_DECREMENTS["heart_disease"]

    def __post_init__(self) -> None:
        _check_ldl(self.ldl)


class Member(NamedTuple):
    """An item of a stack, and the years that it is taken (None: for life)."""

    item_id: str
    effect: RiskFactorEffect
    years: Optional[float]


# What an estimate calls the fields of its ``RiskSetting``. The other two are the same
# for everybody.
_NAMES_IN_ESTIMATE = {
    "ldl": "ldl_without_items",
    "hazard_multiplier": "hazard_multiplier",
    "discount_rate": "discount_rate",
    "n_draws": "n_draws",
}


def estimate_payload(
    plan: RiskFactorPlan, setting: RiskSetting, years: float
) -> dict[str, Any]:
    """Keep the item settings. The caller supplies the private person separately."""
    if plan.person.profile != setting.profile or plan.person.ldl != setting.ldl:
        raise ValueError("The item and its risk setting must describe the same person.")
    return {
        **plan.payload(),
        "age": setting.profile.age,
        "sex": setting.profile.sex,
        **{name: getattr(setting, field) for field, name in _NAMES_IN_ESTIMATE.items()},
        "active_years": years,
    }


def from_estimate_payload(
    item_id: str, payload: Mapping[str, Any], person: RiskFactorPerson
) -> tuple[Member, RiskSetting]:
    profile = person.profile
    if (
        payload["age"] != profile.age
        or payload["sex"] != profile.sex
        or payload["hypertension_probability"] != person.hypertension
        or payload["ldl_without_items"] != person.ldl
        or payload["ldl_assumed"] != (person.ldl_measured is None)
        or tuple(payload["items_in_use"]) != person.risk_items
    ):
        raise ValueError("These estimates describe different people.")
    return (
        Member(
            item_id,
            RiskFactorEffect.from_payload(payload["effect"]),
            payload["active_years"],
        ),
        RiskSetting(
            profile=profile,
            **{field: payload[name] for field, name in _NAMES_IN_ESTIMATE.items()},
        ),
    )


def _each_item_once(members: Iterable[Member]) -> tuple[Member, ...]:
    """In the order of their names. An item that is named twice counts once."""
    once: dict[str, Member] = {}
    for member in members:
        if once.setdefault(member.item_id, member) != member:
            raise ValueError(f"{member.item_id} is in the stack in two versions")
    return tuple(once[item_id] for item_id in sorted(once))


def _active_sets(
    members: Sequence[Member], n_years: int
) -> dict[tuple[RiskFactorEffect, ...], np.ndarray]:
    """For each set of items that are taken at once, the part of each year it lasts.

    A last year can be a part of a year, counted from its start.
    """
    curves = np.array([active_years_curve(n_years, member.years) for member in members])
    lasts: dict[tuple[RiskFactorEffect, ...], np.ndarray] = {}
    for year in range(n_years):
        start = 0.0
        for stop in sorted(set(curves[:, year]) - {0.0}):
            active = tuple(
                member.effect
                for member, curve in zip(members, curves[:, year])
                if curve >= stop
            )
            lasts.setdefault(active, np.zeros(n_years))[year] += stop - start
            start = stop
    return lasts


# At 40,000 simulations one answer takes 0.3 MB.
@lru_cache(maxsize=64)
def _risk_bytes(
    members: tuple[Member, ...], setting: RiskSetting, life: VascularYears, seed: int
) -> bytes:
    """The answers are kept.

    Each rests on its arguments and the constants of this file. ``life`` has what the
    model's tables say about each year, so an answer from other tables is never used.
    """
    n, n_years = setting.n_draws, len(life.death_rates)
    if not members or n_years == 0:
        draws = np.zeros(n)
    else:
        low_risk = life.by_draw("low_risk")
        death, attack = np.ones((n, n_years)), np.ones((n, n_years))
        for active, lasts in _active_sets(members, n_years).items():
            ratios = ratio_draws(
                setting.ldl,
                setting.profile.expected_hypertension,
                active,
                n,
                setting.slopes,
            )
            years = np.flatnonzero(lasts)
            death[:, years] += (ratios.death - 1.0)[:, None] * lasts[years]
            attack[:, years] += (
                np.where(
                    low_risk[..., years],
                    ratios.attack_low_risk[:, None],
                    ratios.attack_higher_risk[:, None],
                )
                - 1.0
            ) * lasts[years]
        draws = vascular_qaly_by_year(
            life,
            death_ratio=death,
            heart_attack_ratio=attack,
            heart_attack_annual_loss=setting.heart_attack_annual_loss,
            discount_rate=setting.discount_rate,
            random_state=seed,
        )
    return draws.tobytes()


def risk_draws(members: Iterable[Member], setting: RiskSetting) -> np.ndarray:
    """What these items are worth together through LDL and pressure, by simulation.

    One item gives the draws that the engine gives it, before harms. In each simulation
    all items take the same slopes and quality of life, and an item the same fall. An item
    that adds nothing, because another one covers it, leaves every draw as it is.
    """
    rates = annual_death_rates(
        setting.profile.age,
        setting.profile.sex,
        setting.profile,
        setting.hazard_multiplier,
    )
    kept = _risk_bytes(
        _each_item_once(members),
        setting,
        vascular_lives(
            rates, setting.profile, setting.hazard_multiplier, setting.n_draws
        ),
        RISK_FACTOR_SEED,
    )
    return np.frombuffer(kept, dtype=float)


# ---------------------------------------------------------------------------
# What a statin does besides
# ---------------------------------------------------------------------------

DIABETES_HARM_ID = "new_diabetes"
MUSCLE_HARM_ID = "muscle_symptoms"
# US adults aged 18-79 in 2017 (Benoit 2019, PMC6557467), per person-year.
DIABETES_INCIDENCE = 0.0060
DIABETES_INCIDENCE_LOG_SD = _log_sd(4.9, 7.3)
# In the statin trials 62% of new diabetes was in the top quarter of baseline glucose
# (CTT 2024, PMID 38554713): 0.62 / 0.25 times the average there, 0.38 / 0.75 times it
# elsewhere. Judgment: an HbA1c from 5.7% up stands for that quarter.
PREDIABETES_HBA1C = 5.7
DIABETES_HBA1C = 6.5


def diabetes_incidence_multiplier(hba1c: Optional[float]) -> float:
    """How a person's chance of new diabetes compares with the US average."""
    if hba1c is None:
        return 1.0
    return 2.48 if hba1c >= PREDIABETES_HBA1C else 0.51


def has_diabetes(person: RiskFactorPerson) -> bool:
    """Declared, or an HbA1c in the diabetes range."""
    return person.profile.has_diabetes or (
        person.hba1c is not None and person.hba1c >= DIABETES_HBA1C
    )


def statin_harms(person: RiskFactorPerson) -> tuple[HarmEffect, ...]:
    """New diabetes, unless the person has it, and muscle symptoms.

    Registered judgments: both sizes start from zero. The trials' extra diabetes comes
    from a small rise in HbA1c (0.06%) that takes some people over a limit, and what it
    does to blood vessels is in the trials' vascular results already. People with
    muscle symptoms stop or change the drug.
    """
    muscle = HarmEffect(
        id=MUSCLE_HARM_ID,
        description="Muscle symptoms that end when the drug is stopped or changed.",
        event_probability=Distribution("point", {"value": 0.018}),
        event_qaly_loss=Distribution("uniform", {"min": 0.0, "max": 0.01}),
        max_events=1,
        only_when_starting=True,
        source=(
            "US label of rosuvastatin (DailyMed setid "
            "325a5d0e-9a72-4015-9fcd-1655fb504cee): myalgia in 3.1% on 5 mg and in "
            "1.3% on placebo. The size of the loss is a registered judgment."
        ),
    )
    if has_diabetes(person):
        return (muscle,)
    rate = ((18, DIABETES_INCIDENCE * diabetes_incidence_multiplier(person.hba1c)),)
    diabetes = HarmEffect(
        id=DIABETES_HARM_ID,
        description="Diabetes that starts because of the statin.",
        baseline_incidence=AgeBandedIncidence(
            male=rate,
            female=rate,
            source=(
                "Benoit 2019 (PMC6557467): 6.0 new cases per 1,000 US adults a year "
                "(4.9 to 7.3), and CTT 2024 (PMID 38554713) for the share of new "
                "cases by baseline glucose"
            ),
        ),
        incidence_multiplier=Distribution(
            "lognormal", {"log_mean": 0.0, "log_sd": DIABETES_INCIDENCE_LOG_SD}
        ),
        relative_risk=Distribution(
            "lognormal", {"log_mean": math.log(1.10), "log_sd": _log_sd(1.04, 1.16)}
        ),
        chronic_annual_qaly_loss=Distribution(
            "uniform", {"min": 0.0, "max": CONDITION_DECREMENTS["diabetes"]}
        ),
        source=(
            "CTT 2024 (PMID 38554713): rate ratio 1.10 (1.04 to 1.16) for low or "
            "moderate doses. The yearly loss, from 0 to the average loss with "
            "diabetes, is a registered judgment."
        ),
    )
    return (diabetes, muscle)
