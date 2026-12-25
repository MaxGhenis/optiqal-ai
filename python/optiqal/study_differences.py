"""Which study an item's ratio of deaths comes from, and why others differ from it.

Where randomized trials have counted deaths, one rule holds for every item:

1. The item takes the ratio of the newest pool of trials that covers the large ones, or of
   the only trial, with its interval. It does so on either side of 1, and whether or not
   the result is significant. A large trial (10,000 people or more) that came after the
   pool is added by its precision (``LATER_TRIALS``).
2. The usual discount applies, the same for more deaths as for fewer.
3. If the trials' people were clearly different, or the dose more than twice or less than
   half, only a share of the log ratio counts, drawn evenly from 0 to 1
   (``CatalogEntry.study_of_others``).
4. The effect runs for the years in which the item is taken, like its other harms and its
   cost.
5. A single trial inside the pool changes no value. The item's text names it where it
   matters.

``CatalogEntry.deaths_study`` marks the study that carries the value, and ``wrong_ratios``
finds each item whose ratio or spread isn't that study's. No reason excuses that. An item
that cites cohorts alone may claim less than they found, but never more, and never the
other way.

Every other ratio that an item cites needs a reason in ``WHY_IT_DIFFERS``, and the list of
judgments (``data/ratchets/known_judgment_atoms.yaml``) shows both numbers with it.

This reads the catalog, as the public path does. A personal run scales three of the ratios
to the person's own need (``protocol_ground_up.scaled_deaths``): vitamin D's by the level,
and omega-3's by the blood fats. It has a ratio of its own for the statin and a few others.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .catalog import CATALOG, CatalogEntry
from .evidence import RATIO_ESTIMATE_TYPES, StudyRow, load_studies

# A difference up to this share of the item's ratio is rounding.
ROUNDING = 0.01
DEATHS = "all_cause_mortality"
POOL_OF_TRIALS = "meta_analysis_rcts"
RANDOMIZED = frozenset(
    {POOL_OF_TRIALS, "rct_preregistered_hard_endpoint", "rct_standard"}
)
# A 95% interval is this many standard deviations wide.
_WIDTH_95 = 2 * 1.959963984540054


@dataclass(frozen=True)
class LaterTrial:
    """A large trial of deaths that an item's pool lacks.

    ``data/evidence/studies.yaml`` takes a number only from an abstract. This one may be
    from the paper itself, so ``where`` says where it stands.
    """

    name: str
    value: float
    ci_low: float
    ci_high: float
    source: str
    where: str


STRENGTH = LaterTrial(
    name="STRENGTH, 13,078 people, 4 g a day",
    value=1.13,
    ci_low=0.97,
    ci_high=1.31,
    source="https://pmc.ncbi.nlm.nih.gov/articles/PMC7667577/",
    where="Table 2, all-cause death: 373 and 333 deaths",
)
LATER_TRIALS: Dict[str, Tuple[LaterTrial, ...]] = {
    "omega3_clo": (STRENGTH,),
    "omega3_epa_2g": (STRENGTH,),
}

_VITAL_HEART_EVENTS = (
    "This is VITAL's ratio for heart attacks, strokes and deaths from them. For deaths "
    "from any cause it found 1.02, and it's inside the pool that the model takes."
)
_VITAL_OMEGA3_DEATHS = "One of the trials inside the pool, in adults at usual risk."
_OMEGA3_POOL = (
    "This pool carries the value. It ends before STRENGTH, a trial of 13,078 people at 4 g "
    "a day, which found 1.13 (0.97 to 1.31). Added by its precision, that makes 0.98."
)

# (item, study) -> why the item's ratio is another one, in a sentence or two that a
# reader can check. "It was written so" isn't a reason.
WHY_IT_DIFFERS: Dict[Tuple[str, str], str] = {
    ("tadalafil_2.5mg", "anderson2016_pde5_mortality"): (
        "Weaker than the cohort. Its men had type 2 diabetes, those who were prescribed "
        "a drug for erections may well have been the healthier ones, and no trial backs "
        "the figure."
    ),
    ("aspirin_81mg", "mcneil2018_aspree_mortality"): (
        "One of the trials inside the pool, in people of about 70 and older. Its authors "
        "didn't expect the result and ask for caution. Over a longer follow-up the ratio "
        "was 1.06 (0.99 to 1.14)."
    ),
    ("glucosamine_sulfate_750", "li2020_glucosamine_mortality"): (
        "The model has no effect. People who choose to take glucosamine differ from "
        "others in ways that a cohort can't take out, and no trial has tested it for "
        "deaths."
    ),
    ("glucosamine_sulfate_750", "suissa2022_glucosamine_selection_bias"): (
        "The model has no effect. This review shows how the way the cohorts were picked "
        "can make a true ratio of 1.0 look like 0.82."
    ),
    ("magnesium_citrate_150", "fang2016_magnesium_mortality"): (
        "The model has no effect. The studies are of magnesium in food, which comes with "
        "a healthier diet, and the model means a capsule on top of a normal intake."
    ),
    ("omega3_clo", "manson2019_vital_cvd"): _VITAL_HEART_EVENTS,
    ("omega3_clo", "manson2019_vital_omega3_mortality"): _VITAL_OMEGA3_DEATHS,
    ("omega3_clo", "abdelhamid2020_omega3_mortality"): _OMEGA3_POOL,
    ("omega3_clo", "aung2018_omega3_vascular"): (
        "This is a ratio for heart attacks, strokes and heart procedures and not for "
        "deaths."
    ),
    ("omega3_epa_2g", "manson2019_vital_cvd"): _VITAL_HEART_EVENTS,
    ("omega3_epa_2g", "manson2019_vital_omega3_mortality"): _VITAL_OMEGA3_DEATHS,
    ("omega3_epa_2g", "abdelhamid2020_omega3_mortality"): _OMEGA3_POOL,
    ("omega3_epa_2g", "bhatt2019_reduceit_primary"): (
        "This is a ratio for heart events and not for deaths, at twice the dose, in "
        "people with high triglycerides and heart disease or diabetes."
    ),
    ("statin_5mg", "ctt2010_ldl_vascular"): (
        "This is the ratio for heart attacks, strokes and heart procedures. Statins "
        "prevent fewer deaths than those."
    ),
    ("statin_5mg", "ctt2012_ldl_low_risk_mortality"): (
        "This pool carries the value. Its ratio is for each 1 mmol/L less LDL. Rosuvastatin "
        "5 mg lowers LDL by about 41% (Cochrane 2014), which is 1.36 mmol/L from a level of "
        "3.3, and 0.91 to the power of 1.36 is 0.88."
    ),
    ("traditional_sauna_4x_week", "laukkanen2015_sauna_scd"): (
        "The model has no effect. The study is one cohort of Finnish men, compared by how "
        "often they went, and men in better health may go more often. The ratio is for "
        "sudden cardiac death alone."
    ),
    ("vitamin_d_2000", "bjelakovic2014_vitamin_d3_mortality"): (
        "An older pool, mostly of women over 70. The model takes the newer one, which also "
        "holds the large trials VITAL and D-Health."
    ),
    ("vitamin_d_2000", "manson2019_vital_vitamin_d_mortality"): (
        "One of the trials inside the pool, at the model's dose."
    ),
    ("vitamin_d_2000", "neale2022_dhealth_mortality"): (
        "One of the trials inside the pool, in Australians of 60 and older."
    ),
    ("vitamin_k2", "geleijnse2004_k2_mortality"): (
        "A hundredth weaker than the middle third of this cohort, and well short of its "
        "top third (0.74). The study is of K2 in food and the model means a capsule."
    ),
}


@dataclass(frozen=True)
class StudyDifference:
    """An item's ratio of deaths beside that of one study that it cites."""

    study: str
    endpoint: str
    carries_the_value: bool
    model: float
    estimate: float
    ci_low: float
    ci_high: float
    how: str
    reason: str

    def payload(self) -> Dict[str, Any]:
        return asdict(self)


def how_it_differs(model: float, low: float, estimate: float, high: float) -> str:
    """Where the item's ratio lies: inside the study's interval, outside, or across 1."""
    if (model - 1.0) * (estimate - 1.0) < 0:
        return "in the other direction"
    return "inside the interval" if low <= model <= high else "outside the interval"


def cited_ratios(
    entry: CatalogEntry, studies_by_id: Mapping[str, StudyRow]
) -> List[StudyRow]:
    """The studies an item cites that give a ratio, of deaths or of anything else."""
    rows = (studies_by_id.get(study_id) for study_id in entry.study_ids)
    return [row for row in rows if row and row.estimate.type in RATIO_ESTIMATE_TYPES]


def differing_studies(
    entry: CatalogEntry, studies_by_id: Mapping[str, StudyRow]
) -> List[StudyRow]:
    """Those whose ratio isn't the item's."""

    def share(row: StudyRow) -> float:
        difference = abs(row.estimate.value - entry.hr_observed)
        return difference / (entry.hr_observed or 1.0)

    # Rounded, because 1.0 and 0.99 are 0.01 apart and a float has more.
    return [
        row
        for row in cited_ratios(entry, studies_by_id)
        if round(share(row), 9) > ROUNDING
    ]


def _log_spread(low: float, high: float) -> float:
    return (math.log(high) - math.log(low)) / _WIDTH_95


def ratio_from_studies(
    row: StudyRow, steps: float = 1.0, later: Iterable[LaterTrial] = ()
) -> Tuple[float, float]:
    """The ratio, and the spread of its log, that a study gives an item.

    ``steps`` is how many of the study's own steps the item takes. Later trials are added
    by their precision, one over the square of the spread.
    """
    parts = [(row.estimate.value, row.estimate.ci_low, row.estimate.ci_high)]
    parts += [(trial.value, trial.ci_low, trial.ci_high) for trial in later]
    weights = [_log_spread(low, high) ** -2 for _, low, high in parts]
    total = sum(weights)
    log_ratio = sum(w * math.log(p[0]) for w, p in zip(weights, parts)) / total
    return math.exp(steps * log_ratio), steps * total**-0.5


def _why_wrong(
    entry: CatalogEntry,
    studies_by_id: Mapping[str, StudyRow],
    later: Iterable[LaterTrial],
) -> Optional[str]:
    """What is wrong with an item's ratio of deaths beside its studies, if anything."""
    deaths = [r for r in cited_ratios(entry, studies_by_id) if r.endpoint == DEATHS]
    trials = {row.id: row for row in deaths if row.design in RANDOMIZED}
    marked = getattr(entry, "deaths_study", None)
    if marked is None:
        if trials:
            return f"no study of {sorted(trials)} is marked as carrying the value"
        claimed = math.log(entry.hr_observed)
        for row in deaths:
            found = math.log(row.estimate.value)
            if claimed * found < 0 or abs(claimed) > abs(found):
                return f"{entry.hr_observed:g} claims more than {row.id}, a cohort"
        return None
    if marked not in trials:
        return f"{marked} is no cited randomized study of deaths"
    pools = [row.id for row in trials.values() if row.design == POOL_OF_TRIALS]
    if pools and marked not in pools:
        return f"{marked} carries the value, though the item cites the pool {pools[0]}"
    if not entry.has_direct_mortality_effect:
        return f"the ratio of {marked} doesn't count"
    ratio, spread = ratio_from_studies(trials[marked], entry.deaths_study_steps, later)
    typed = (entry.hr_observed, entry.log_sd)
    if typed != (round(ratio, 2), round(spread, 3)):
        return f"{typed} isn't {marked}'s ratio and spread ({ratio:.2f}, {spread:.3f})"
    return None


def wrong_ratios(
    catalog: Optional[Mapping[str, CatalogEntry]] = None,
    studies: Optional[Iterable[StudyRow]] = None,
) -> Dict[str, str]:
    """Items whose ratio of deaths isn't what their studies give, and what is wrong.

    No reason excuses one: change the item, or the study that it takes.
    """
    catalog = CATALOG if catalog is None else catalog
    rows = {row.id: row for row in (load_studies() if studies is None else studies)}
    found = {
        item_id: _why_wrong(entry, rows, LATER_TRIALS.get(item_id, ()))
        for item_id, entry in catalog.items()
    }
    return {item_id: why for item_id, why in found.items() if why}


def study_differences(
    catalog: Optional[Mapping[str, CatalogEntry]] = None,
    studies: Optional[Iterable[StudyRow]] = None,
    reasons: Optional[Mapping[Tuple[str, str], str]] = None,
) -> Dict[str, List[StudyDifference]]:
    """Every item whose ratio isn't that of a study it cites, with the reason for each.

    Raises an error where a reason is missing or empty, where one is left over, and
    where an item's ratio isn't what its studies give (``wrong_ratios``).
    """
    catalog = CATALOG if catalog is None else catalog
    reasons = WHY_IT_DIFFERS if reasons is None else reasons
    rows = {row.id: row for row in (load_studies() if studies is None else studies)}
    if wrong := wrong_ratios(catalog, rows.values()):
        raise ValueError(
            f"No reason excuses a ratio of deaths that its study doesn't give: {wrong}"
        )
    differing = {
        item_id: differing_studies(entry, rows) for item_id, entry in catalog.items()
    }
    pairs = {(item, row.id) for item, found in differing.items() for row in found}
    if missing := sorted(p for p in pairs if not reasons.get(p, "").strip()):
        raise ValueError(f"WHY_IT_DIFFERS has no reason for {missing}")
    if left_over := sorted(set(reasons) - pairs):
        raise ValueError(f"WHY_IT_DIFFERS has a reason for no difference: {left_over}")
    return {
        item_id: [
            StudyDifference(
                study=row.id,
                endpoint=row.endpoint,
                carries_the_value=(
                    row.id == getattr(catalog[item_id], "deaths_study", None)
                ),
                model=catalog[item_id].hr_observed,
                estimate=row.estimate.value,
                ci_low=row.estimate.ci_low,
                ci_high=row.estimate.ci_high,
                how=how_it_differs(
                    catalog[item_id].hr_observed,
                    row.estimate.ci_low,
                    row.estimate.value,
                    row.estimate.ci_high,
                ),
                reason=reasons[item_id, row.id].strip(),
            )
            for row in found
        ]
        for item_id, found in differing.items()
        if found
    }
