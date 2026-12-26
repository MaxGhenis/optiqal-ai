"""Which study an item's ratio of deaths comes from, and why others differ from it.

Where randomized trials have counted deaths, one rule holds:

1. The item takes the ratio, with its interval, of the newest systematic review that (a)
   looked for all randomized trials of the item that counted deaths, in people and at
   doses like the item's, and (b) holds every trial of 10,000 people or more that was
   known when it searched. A later trial of that size is added by its precision
   (``LATER_TRIALS``). A figure that the abstract doesn't give is taken from the paper,
   with its place (``POOLS_FROM_PAPERS``). An item without such a review takes its only
   large trial. All this holds on either side of 1, and whether or not the result is
   significant.
2. The usual discount applies, the same for more deaths as for fewer.
3. Where the trials can't say whether their ratio holds for the item's people or dose,
   only a share of the log ratio counts, drawn evenly from 0 to 1
   (``CatalogEntry.study_of_others``).
4. The effect runs for the years in which the item is taken, like its other harms and its
   cost.
5. A single trial inside the pool changes no value. The item's text names it where it
   matters.

``CatalogEntry.deaths_study`` marks the study that carries the value, and ``wrong_ratios``
finds each item whose ratio or spread isn't that study's. No reason excuses that. The rule
doesn't reach these:

- ``HEART_EVENTS_AS_DEATHS``: three items take a ratio of heart events as one of deaths.
- ``NO_STUDY_OF_DEATHS``: these claim an effect on deaths and cite no study of deaths.
- Items that cite cohorts alone. They may claim less than those found, but never more, and
  never the other way. A cohort of something else than the item (``OTHER_EXPOSURES``)
  carries no claim.

Every other ratio that an item cites needs a reason in ``WHY_IT_DIFFERS``, and the list of
judgments (``data/ratchets/known_judgment_atoms.yaml``) shows both numbers with it.

This reads the catalog, as the public path does. A personal run scales three of the ratios
to the person's own need (``protocol_ground_up.scaled_deaths``): vitamin D's by a measured
level, and omega-3's by the blood fats. It values the statin by its fall in LDL and a ratio
for vascular deaths (``cardiometabolic``), and not by the ratio here. It has a ratio of its
own for a few others.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from .cardiometabolic import ROSUVASTATIN_5MG_LDL_SHARE
from .catalog import CATALOG, CatalogEntry
from .evidence import RATIO_ESTIMATE_TYPES, StudyRow, load_studies

# Studies give their ratios to two decimals, and an item's is compared at that precision.
DECIMALS = 2
DEATHS = "all_cause_mortality"
POOL_OF_TRIALS = "meta_analysis_rcts"
RANDOMIZED = frozenset(
    {POOL_OF_TRIALS, "rct_preregistered_hard_endpoint", "rct_standard"}
)
_SECOND_READER = "Claude (Optiqal coordinating session), 2026-12-25"


@dataclass(frozen=True)
class PaperFigure:
    """A ratio of deaths from any cause that a study's abstract doesn't give.

    ``data/evidence/studies.yaml`` takes a number only from an abstract. This one is from
    the paper itself, so ``where`` says where it stands, and ``read_by`` who checked it
    there. The interval is a 95% one.
    """

    name: str
    measure: str
    value: float
    ci_low: float
    ci_high: float
    source: str
    where: str
    read_by: str = _SECOND_READER
    # How many of the pool's own steps the trial's people took, where the pool's ratio is
    # for each step.
    steps: float = 1.0


POOLS_FROM_PAPERS: Dict[str, PaperFigure] = {
    "laferriere2023_aspirin_mortality": PaperFigure(
        name=(
            "Laferriere 2023: 14 trials, 167,587 people without heart disease, searched "
            "up to March 2023"
        ),
        measure="risk ratio",
        value=0.97,
        ci_low=0.93,
        ci_high=1.01,
        source="https://pmc.ncbi.nlm.nih.gov/articles/PMC10774080/",
        where='Results, "Other clinical events"',
    ),
    "khan2021_omega3_mortality": PaperFigure(
        name=(
            "Khan 2021: 24 trials that counted deaths, 140,983 people, searched up to "
            "June 7, 2021"
        ),
        measure="rate ratio",
        value=0.97,
        ci_low=0.93,
        ci_high=1.02,
        source="https://pmc.ncbi.nlm.nih.gov/articles/PMC8413259/",
        where="Results, first paragraph on outcomes",
    ),
}
# By item: the trials of 10,000 people or more that came after its pool.
LATER_TRIALS: Dict[str, Tuple[PaperFigure, ...]] = {
    "statin_5mg": (
        PaperFigure(
            name=(
                "HOPE-3, rosuvastatin 10 mg against placebo in 12,705 people without "
                "heart disease"
            ),
            measure="risk ratio, worked out here from the numbers of deaths",
            value=0.93,
            ci_low=0.81,
            ci_high=1.08,
            source="https://pmc.ncbi.nlm.nih.gov/articles/PMC7590109/",
            where=(
                'Table A3, "All-Cause Mortality": 334 of 6,361 people and 357 of 6,344. '
                "LDL was 0.90 mmol/L (34.6 mg/dL) lower: "
                "https://www.phri.ca/wp-content/uploads/2020/04/HOPE3-results-2016MAR29.pdf"
            ),
            steps=0.90,
        ),
    ),
}
# By item: how many of its study's own steps it takes, and why. Only these take another
# number than one.
STEPS: Dict[str, Tuple[float, str]] = {
    "statin_5mg": (
        round(3.3 * ROSUVASTATIN_5MG_LDL_SHARE, 2),
        "The pool's ratio is for each 1 mmol/L less LDL. Rosuvastatin 5 mg lowers LDL by "
        "39.1% against placebo (Cochrane 2014), which is 1.29 mmol/L from a level of 3.3.",
    ),
}
# These take a ratio of heart attacks, strokes and deaths from them as one of all deaths.
HEART_EVENTS_AS_DEATHS = frozenset(
    {"semaglutide", "empagliflozin", "cocoa_flavanols_500"}
)
# These claim an effect on deaths and cite no study of deaths. Nothing here defends it.
NO_STUDY_OF_DEATHS = frozenset(
    {
        "17a_estradiol",
        "acarbose_50mg",
        "alpha_lipoic_acid_300",
        "apigenin_50",
        "ashwagandha_600",
        "astaxanthin_12",
        "berberine_500",
        "black_seed_oil_1g",
        "boron_3",
        "broccoli_seed_200",
        "cistanche_200",
        "collagen_22g",
        "creatine_5g",
        "curcumin_250",
        "egcg_400",
        "ergothioneine_5",
        "fisetin_100",
        "fisetin_100_unbundled",
        "garlic_1200",
        "ghk_cu",
        "ginger_400",
        "hiit_1x_week",
        "hiit_2x_week",
        "hiit_3x_week",
        "hyaluronic_acid_120",
        "lions_mane_1g",
        "lithium_1mg_orotate",
        "lithium_5mg",
        "lutein_zeaxanthin",
        "luteolin_100",
        "luteolin_100_unbundled",
        "lycopene_15",
        "magnesium_200",
        "melatonin_300mcg",
        "metformin_500mg",
        "nac_1200",
        "nmn_500",
        "nr_300",
        "nr_300_unbundled",
        "pqq_20",
        "prebiotics",
        "pterostilbene_50",
        "quercetin_500",
        "rapamycin_5mg_wk",
        "spermidine_10",
        "sulforaphane_20_extra",
        "tempo_run_1x_week",
        "tmg_1g",
        "ubiquinol_50",
        "ubiquinol_50_unbundled",
        "urolithin_a_500",
        "vitamin_c_500_extra",
        "zinc_carnosine_75",
    }
)
# Cohorts of something else than the item, here of a nutrient in food where the item is a
# capsule.
OTHER_EXPOSURES = frozenset(
    {"geleijnse2004_k2_mortality", "fang2016_magnesium_mortality"}
)

_VITAL_HEART_EVENTS = (
    "This is VITAL's ratio for heart attacks, strokes and deaths from them. For deaths "
    "from any cause it found 1.02, and it's inside the pool that the model takes."
)
_VITAL_OMEGA3_DEATHS = "One of the trials inside the pool, in adults at usual risk."

# (item, study) -> why the item's ratio is another one, in a sentence or two that a
# reader can check. "It was written so" isn't a reason.
WHY_IT_DIFFERS: Dict[Tuple[str, str], str] = {
    ("tadalafil_2.5mg", "anderson2016_pde5_mortality"): (
        "Weaker than the cohort, and a guess. Its men had type 2 diabetes and took a drug "
        "of this class on demand, not a low dose every day. Those who were prescribed one "
        "may well have been the healthier ones, and no trial backs the figure."
    ),
    ("aspirin_81mg", "mcneil2018_aspree_mortality"): (
        "One of the trials inside the pool, in people of about 70 and older. Its authors "
        "didn't expect the result and ask for caution. Over a longer follow-up the ratio "
        "was 1.06 (0.99 to 1.14)."
    ),
    ("aspirin_81mg", "mahmoud2019_aspirin_primary_mortality"): (
        "An older pool, of 11 trials. The model takes the newest one that looked for all "
        "trials and holds the large ones, with 14 trials."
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
    ("omega3_epa_2g", "manson2019_vital_cvd"): _VITAL_HEART_EVENTS,
    ("omega3_epa_2g", "manson2019_vital_omega3_mortality"): _VITAL_OMEGA3_DEATHS,
    ("omega3_epa_2g", "bhatt2019_reduceit_primary"): (
        "This is a ratio for heart events and not for deaths, at twice the dose, in "
        "people with high triglycerides and heart disease or diabetes."
    ),
    ("statin_5mg", "ctt2010_ldl_vascular"): (
        "This is the ratio for heart attacks, strokes and heart procedures. Statins "
        "prevent fewer deaths than those."
    ),
    ("statin_5mg", "ctt2012_ldl_low_risk_mortality"): (
        "This pool carries the value. Its ratio is for each 1 mmol/L less LDL. HOPE-3, a "
        "later trial, is added by its precision, and the ratio stays 0.91. Rosuvastatin 5 "
        "mg takes off about 1.29 mmol/L, and 0.91 to the power of 1.29 is 0.89."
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
        "The model has no effect. The study is of K2 in food, which comes with other parts "
        "of the diet, and the model means a capsule."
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
    """Those whose ratio isn't the item's, at the precision that studies report."""
    return [
        row
        for row in cited_ratios(entry, studies_by_id)
        if round(row.estimate.value, DECIMALS) != round(entry.hr_observed, DECIMALS)
    ]


def _log_spread(low: float, high: float, level: float = 0.95) -> float:
    """The standard deviation of the log ratio behind an interval at this level."""
    width = 2.0 * NormalDist().inv_cdf(0.5 + level / 2.0)
    return (math.log(high) - math.log(low)) / width


def ratio_from_studies(
    study: Union[StudyRow, PaperFigure],
    steps: float = 1.0,
    later: Iterable[PaperFigure] = (),
) -> Tuple[float, float]:
    """The ratio, and the spread of its log, that a study gives an item.

    ``steps`` is how many of the study's own steps the item takes. Later trials are added
    by their precision, one over the square of the spread, each per step of the study.
    """
    parts = [(p.value, p.ci_low, p.ci_high, 0.95, p.steps) for p in later]
    if isinstance(study, PaperFigure):
        parts.append((study.value, study.ci_low, study.ci_high, 0.95, study.steps))
    else:
        found = study.estimate
        parts.append((found.value, found.ci_low, found.ci_high, found.ci_level, 1.0))
    logs = [math.log(value) / own for value, _, _, _, own in parts]
    weights = [
        (_log_spread(low, high, level) / own) ** -2
        for _, low, high, level, own in parts
    ]
    total = sum(weights)
    log_ratio = sum(w * log for w, log in zip(weights, logs)) / total
    return math.exp(steps * log_ratio), steps * total**-0.5


def _why_cohorts_do_not_carry_it(
    entry: CatalogEntry, cohorts: Iterable[StudyRow]
) -> Optional[str]:
    """What is wrong with an item's ratio where it cites no trial of deaths."""
    claimed = math.log(entry.hr_observed) if entry.has_direct_mortality_effect else 0.0
    if claimed == 0.0:
        return None
    own = [row for row in cohorts if row.id not in OTHER_EXPOSURES]
    if not own and entry.id not in HEART_EVENTS_AS_DEATHS | NO_STUDY_OF_DEATHS:
        return f"{entry.hr_observed:g} claims an effect on deaths without a study of it"
    for row in own:
        found = math.log(row.estimate.value)
        if claimed * found < 0 or abs(claimed) > abs(found):
            return f"{entry.hr_observed:g} claims more than {row.id}, a cohort"
    return None


def _why_wrong(
    entry: CatalogEntry,
    studies_by_id: Mapping[str, StudyRow],
    later: Iterable[PaperFigure],
) -> Optional[str]:
    """What is wrong with an item's ratio of deaths beside its studies, if anything."""
    deaths = [r for r in cited_ratios(entry, studies_by_id) if r.endpoint == DEATHS]
    trials = {row.id: row for row in deaths if row.design in RANDOMIZED}
    marked = getattr(entry, "deaths_study", None)
    others = getattr(entry, "study_of_others", None)
    if others is not None and not (marked and others.strip()):
        return "study_of_others needs a reason, and a study that it is about"
    if marked is None:
        if trials:
            return f"no study of {sorted(trials)} is marked as carrying the value"
        return _why_cohorts_do_not_carry_it(entry, deaths)
    study = trials.get(marked) or POOLS_FROM_PAPERS.get(marked)
    if study is None:
        return f"{marked} is no randomized study of deaths that the item can take"
    pools = [row.id for row in trials.values() if row.design == POOL_OF_TRIALS]
    if pools and marked not in pools and marked not in POOLS_FROM_PAPERS:
        return f"{marked} carries the value, though the item cites the pool {pools[0]}"
    if not entry.has_direct_mortality_effect:
        return f"the ratio of {marked} doesn't count"
    steps, _ = STEPS.get(entry.id, (1.0, ""))
    ratio, spread = ratio_from_studies(study, steps, later)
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
