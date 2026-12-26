"""Which harms have a source, and how much of an unsourced harm counts.

Benefit claims are shrunk for weak evidence (``qol_evidence``). Shrinking a harm
can flatter the intervention, so a harm whose size comes from a primary source
counts in full. That argument fails for a harm that is itself an authored guess:
shrinking the guessed benefit while keeping the guessed harm whole biases every
such item negative.

Each harm is classified (``HarmEvidence.basis``):

- ``primary_source_figure``: every magnitude comes from a primary source (trial
  adverse-event rate, label table, meta-analysis figure, utility catalogue).
  Sourced.
- ``registered_judgment``: how often it happens comes from a primary source, and the
  size of the loss is a stated range that starts from zero. That range already allows
  for a guess that is too high, so the harm counts in full too. It has a class of its
  own, ``registered``.
- ``cited_not_quantified``: a source is cited, but it does not give the modeled
  magnitude. Unsourced.
- ``fallback_disability_weight``: the magnitude is an authored fraction of a
  fallback disability weight. Unsourced.
- ``authored_guess``: no source for the magnitude. Unsourced.

An unsourced harm keeps ``UNSOURCED_HARM_GUARD``'s share of its loss, 67.5%: what
an authored benefit keeps with the best grade of evidence. The share is the same
for every item. Tying it to the item's own grade would discount harms hardest
where the evidence is thinnest, and thin evidence that something works is no
evidence that it is safe.

The guard scales losses only (``annual_qaly_loss``, ``event_qaly_loss``,
``chronic_annual_qaly_loss``), never an event probability, so ``max_events``
keeps its meaning and the expected loss scales exactly.

An unsourced harm is a guess, so its draws are spread evenly from no loss to twice
the share that counts (``guess_multipliers``), whatever spread its author gave it.
Their mean is 67.5% of the mean that the author wrote.
Judgment: shrinking that spread with the mean made a guess look precise. A harm has
one such draw for all of its losses: a direct harm, a stack rule, or all of an
item's negative quality-of-life claims together. The draw has random numbers of its
own, which go by the harm's name alone. So it moves no other draw, and a stack
rule has the same one whichever item carries it. The draws of a sourced harm are the
author's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np

from .intervention import HarmEffect, InteractionRule, scale_distribution
from .qol_evidence import QolEvidence, stable_seed

HarmBasis = Literal[
    "primary_source_figure",
    "registered_judgment",
    "cited_not_quantified",
    "fallback_disability_weight",
    "authored_guess",
]
HARM_BASES: Tuple[HarmBasis, ...] = (
    "primary_source_figure",
    "registered_judgment",
    "cited_not_quantified",
    "fallback_disability_weight",
    "authored_guess",
)
HarmKind = Literal["direct", "interaction", "negative_qol"]

# Judgment: what the mildest study-quality shrinkage leaves (90%) times the mean
# of the prior that authored benefits take (0.75). The category is a label: the
# ``authored_shaded`` anchor reads no category prior.
UNSOURCED_HARM_GUARD = QolEvidence(
    study_quality="rct_objective_endpoint",
    category="general_vitality",
    anchor="authored_shaded",
)


@dataclass(frozen=True)
class HarmEvidence:
    """Evidence classification for one harm term."""

    basis: HarmBasis
    note: str
    sources: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.basis not in HARM_BASES:
            raise ValueError(f"Unknown harm evidence basis {self.basis!r}")
        if not self.note.strip():
            raise ValueError("HarmEvidence needs a note")
        if self.counts_in_full and not self.sources:
            raise ValueError("A harm that counts in full must name its primary sources")

    @property
    def sourced(self) -> bool:
        return self.basis == "primary_source_figure"

    @property
    def counts_in_full(self) -> bool:
        return self.basis in ("primary_source_figure", "registered_judgment")

    @property
    def classification(self) -> str:
        if self.basis == "registered_judgment":
            return "registered"
        return "sourced" if self.sourced else "unsourced"


def _authored(note: str, *sources: str) -> HarmEvidence:
    return HarmEvidence(basis="authored_guess", note=note, sources=tuple(sources))


def _cited(note: str, *sources: str) -> HarmEvidence:
    return HarmEvidence(basis="cited_not_quantified", note=note, sources=tuple(sources))


_OMEGA3_AF_NOTE = (
    "Every magnitude is a primary-source figure: AF hazard ratio by dose band "
    "from the Gencer 2021 RCT meta-analysis, baseline AF incidence by age and "
    "sex from the Kjerpeseth 2021 Norwegian registry, and the AF EQ-5D-3L "
    "decrement from the Hvidberg 2023 US catalogue."
)
_OMEGA3_AF_SOURCES = (
    "https://pubmed.ncbi.nlm.nih.gov/34612056/",
    "https://pubmed.ncbi.nlm.nih.gov/32820014/",
    "https://pubmed.ncbi.nlm.nih.gov/37330973/",
)

_FINASTERIDE_LABEL = (
    "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm"
    "?setid=6f904709-65aa-44ce-b144-b4c8a0416e36"
)
_SEXUAL_FUNCTION_WEIGHT_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC27357/"

_NEXT_DAY_SOMNOLENCE_NOTE = (
    "Authored annual loss for next-day somnolence; no cited source gives the "
    "modeled magnitude. Utility lineage anchors it to a fallback function weight."
)

# --------------------------------------------------------------------------
# Direct harms: (item_id, harm_id) -> evidence. Every catalog HarmEffect must
# appear here (tests/test_harm_guard.py checks completeness).
# --------------------------------------------------------------------------
DIRECT_HARM_EVIDENCE: Dict[Tuple[str, str], HarmEvidence] = {
    ("finasteride_1.25mg", "first_year_sexual_side_effects"): _cited(
        "The label gives the chance (3.8% of men in the first year, 2.1% on placebo) "
        "and Stolk 2000 the weight (0.11 a year). Neither says how long the side "
        "effects last. Judgment: up to a year, any length as likely. The label's chance "
        "counts those that will last too, so a few cases count twice in that year.",
        _FINASTERIDE_LABEL,
        _SEXUAL_FUNCTION_WEIGHT_SOURCE,
    ),
    ("finasteride_1.25mg", "persistent_sexual_side_effects"): _cited(
        "The label puts new cases of each sexual side effect at 0.3% or less by the "
        "fifth year and lists lasting ones without a rate. It doesn't say how many men "
        "have one that lasts. Judgment: a chance of 0 to 0.3%, any as likely, which can "
        "be too high or too low, at the weight of Stolk 2000 (0.11 a year), for as long "
        "as the drug is taken.",
        _FINASTERIDE_LABEL,
        _SEXUAL_FUNCTION_WEIGHT_SOURCE,
    ),
    ("tadalafil_2.5mg", "headache_or_hypotension"): _authored(
        "Authored event probability and per-event loss; no cited source."
    ),
    ("trazodone_50mg", "daytime_sedation"): _authored(
        "Authored annual loss (no source); utility lineage anchors it to a "
        "fallback function weight."
    ),
    ("doxepin_3mg", "antihistamine_hangover"): _authored(
        "Authored annual loss for low-dose doxepin hangover; no cited source."
    ),
    ("daridorexant_25mg", "next_day_somnolence"): _authored(_NEXT_DAY_SOMNOLENCE_NOTE),
    ("lemborexant_5mg", "next_day_somnolence"): _authored(_NEXT_DAY_SOMNOLENCE_NOTE),
    ("suvorexant_10mg", "next_day_somnolence"): _authored(_NEXT_DAY_SOMNOLENCE_NOTE),
    ("mouth_tape_nightly", "mouth_tape_irritation_or_fragmentation"): _authored(
        "Authored annual loss for skin irritation or sleep fragmentation; no "
        "cited source."
    ),
    ("aspirin_81mg", "bleeding"): _cited(
        "ASPREE gives the rate: 8.6 major bleeds a year for every 1,000 on aspirin, 6.2 "
        "on placebo, at about 70 and older. The loss per bleed (0.06 QALYs) is authored.",
        "https://pubmed.ncbi.nlm.nih.gov/30221597/",
    ),
    ("semaglutide", "ongoing_gi_side_effects"): _authored(
        "Authored annual GI loss charged for every active year; no cited "
        "source gives the modeled magnitude."
    ),
    ("semaglutide", "gallbladder_or_pancreatitis"): _authored(
        "Authored event probability and per-event loss; no cited source."
    ),
    ("creatine_5g", "gi_water_weight_lab_noise"): _cited(
        "The cited meta-analysis (PMID 41199218) reports a serum-creatinine "
        "mean difference, not a QALY loss; the annual loss is authored.",
        "https://bmcnephrol.biomedcentral.com/articles/10.1186/s12882-025-04558-6",
    ),
    ("curcumin_250", "rare_liver_injury"): _authored(
        "Authored event probability and per-event loss; no cited source."
    ),
    ("melatonin_300mcg", "residual_sedation"): _authored(
        "Authored annual loss for residual sedation; no cited source."
    ),
    ("egcg_400", "liver_injury"): _authored(
        "Authored event probability and per-event loss; no cited source."
    ),
    ("ashwagandha_600", "sedation_or_emotional_blunting"): _cited(
        "NCCIH safety summary is cited; it gives no incidence or QALY loss, so "
        "the annual loss is authored.",
        "https://www.nccih.nih.gov/health/ashwagandha",
    ),
    ("ashwagandha_600", "gi_intolerance"): _cited(
        "LiverTox is cited; it gives no GI-intolerance incidence or QALY loss, "
        "so the event probability and loss are authored.",
        "https://www.ncbi.nlm.nih.gov/books/NBK548536/",
    ),
    ("ashwagandha_600", "thyroid_overactivation"): _cited(
        "The cited RCT (PMID 28829155, 50 subclinical-hypothyroid patients, 8 "
        "weeks) shows thyroid indices normalizing, not a thyrotoxicosis "
        "incidence; the event probability and loss are authored.",
        "https://pubmed.ncbi.nlm.nih.gov/28829155/",
    ),
    ("ashwagandha_600", "rare_liver_injury"): _cited(
        "LiverTox is cited for case reports; it gives no incidence, so the "
        "event probability and loss are authored.",
        "https://www.ncbi.nlm.nih.gov/books/NBK548536/",
    ),
    ("hbot_60sessions", "barotrauma_or_oxygen_toxicity"): _authored(
        "Authored event probability and per-event loss; no cited source."
    ),
    ("bpc157_cycle", "gray_market_peptide_quality_risk"): _authored(
        "Authored annual loss for gray-market product quality; no cited source."
    ),
    ("tb500_cycle", "gray_market_tb500_quality_risk"): _authored(
        "Authored annual loss for gray-market product quality; no cited source."
    ),
    ("omega3_clo", "atrial_fibrillation"): HarmEvidence(
        basis="primary_source_figure",
        note=_OMEGA3_AF_NOTE + " Dose band <=1 g/d: HR 1.12 (1.03-1.22).",
        sources=_OMEGA3_AF_SOURCES,
    ),
    ("omega3_epa_2g", "atrial_fibrillation"): HarmEvidence(
        basis="primary_source_figure",
        note=_OMEGA3_AF_NOTE
        + " Dose band >1 g/d: HR 1.49 (1.04-2.15), against no omega-3. In a stack"
        " with omega3_clo the lower band's harm is taken back out, because the"
        " two bands do not add up.",
        sources=_OMEGA3_AF_SOURCES,
    ),
}

# --------------------------------------------------------------------------
# Stack interaction rules: rule_id -> evidence. A rule is charged once per
# stack and deduplicated by id.
# --------------------------------------------------------------------------
INTERACTION_RULE_EVIDENCE: Dict[str, HarmEvidence] = {
    "sedation_stack": _authored(
        "Unsourced judgment of additive next-day sedation across stacked sedatives."
    ),
    "bleeding_stack": _authored(
        "Authored event probability and loss for stacked antiplatelet items; no "
        "cited source."
    ),
    "duplicate_vitamin_d": _authored(
        "Authored annual loss for duplicated vitamin D sources; no cited source."
    ),
}

# --------------------------------------------------------------------------
# Negative quality-of-life claims: item_id -> evidence. Covers every catalog
# entry and every ground-up spec with a QoL loss: a negative ``qol_annual``, a
# ``qol_penalty_annual`` beside a gain, or a negative named effect.
# --------------------------------------------------------------------------
NEGATIVE_QOL_EVIDENCE: Dict[str, HarmEvidence] = {
    "rapamycin_5mg_wk": _authored(
        "Authored annual disutility for immunosuppression and side effects; no "
        "cited source gives the magnitude."
    ),
    "acarbose_50mg": HarmEvidence(
        basis="fallback_disability_weight",
        note=(
            "Negative utility is an authored fraction of an IBS fallback "
            "disability weight for GI burden."
        ),
    ),
    "aspirin_81mg": _authored(
        "Authored annual disutility; no cited source gives the magnitude."
    ),
    "17a_estradiol": _authored(
        "Authored annual disutility; the catalog notes there are no human data."
    ),
    "statin_5mg": _authored(
        "Authored annual disutility for statin side effects; no cited source "
        "gives the magnitude."
    ),
    "berberine_500": HarmEvidence(
        basis="fallback_disability_weight",
        note=(
            "Negative utility is an authored fraction of an IBS fallback "
            "disability weight for GI burden."
        ),
    ),
    "semaglutide": _authored(
        "Ground-up spec charges authored lean-mass and off-label penalty rates; "
        "no cited source gives their magnitude."
    ),
    # Any of these can be what makes a declared routine three sessions a week.
    **{
        item_id: _authored(
            "Ground-up spec charges an authored recovery loss for a third weekly "
            "interval session; no cited source gives the magnitude."
        )
        for item_id in (
            "hiit_1x_week",
            "hiit_2x_week",
            "hiit_3x_week",
            "tempo_run_1x_week",
        )
    },
}


# --------------------------------------------------------------------------
# Direct harms that only the ground-up spec of an item charges (``StackSpec``'s
# ``harm_effects``), and not its catalog entry.
# --------------------------------------------------------------------------
SPEC_HARM_EVIDENCE: Dict[Tuple[str, str], HarmEvidence] = {
    ("statin_5mg", "new_diabetes"): HarmEvidence(
        basis="registered_judgment",
        note=(
            "Rate ratio 1.10 (1.04-1.16) from the CTT 2024 meta-analysis on the US "
            "incidence of 6.0 per 1,000 a year (4.9-7.3). The yearly loss is drawn "
            "from zero up to the average loss with diabetes: in the trials a small rise "
            "in HbA1c took people over a limit, and its effect on blood vessels is in "
            "their vascular results already."
        ),
        sources=(
            "https://pubmed.ncbi.nlm.nih.gov/38554713/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6557467/",
        ),
    ),
    ("statin_5mg", "muscle_symptoms"): HarmEvidence(
        basis="registered_judgment",
        note=(
            "Myalgia in 3.1% on rosuvastatin 5 mg and in 1.3% on placebo (US label). "
            "The loss is drawn from 0 to 0.01 QALYs: people stop or change the drug."
        ),
        sources=(
            "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=325a5d0e-9a72-4015-9fcd-1655fb504cee",
        ),
    ),
}


def direct_harm_evidence(item_id: str, harm_id: str) -> Optional[HarmEvidence]:
    key = (item_id, harm_id)
    return DIRECT_HARM_EVIDENCE.get(key, SPEC_HARM_EVIDENCE.get(key))


def interaction_rule_evidence(rule_id: str) -> Optional[HarmEvidence]:
    return INTERACTION_RULE_EVIDENCE.get(rule_id)


def negative_qol_evidence(item_id: str) -> Optional[HarmEvidence]:
    return NEGATIVE_QOL_EVIDENCE.get(item_id)


def harm_guard(evidence: Optional[HarmEvidence]) -> Optional[QolEvidence]:
    """The guard a harm takes, or None if it counts in full.

    Every path reads the rule here. An unclassified harm (``evidence`` None)
    counts in full; tests keep that set empty.
    """
    if evidence is None or evidence.counts_in_full:
        return None
    return UNSOURCED_HARM_GUARD


def harm_multiplier(evidence: Optional[HarmEvidence]) -> float:
    """Mean share of a harm's loss that counts."""
    guard = harm_guard(evidence)
    return 1.0 if guard is None else guard.multiplier_mean


@lru_cache(maxsize=32)
def _guess_bytes(name: str, n_draws: int) -> bytes:
    rng = np.random.default_rng(stable_seed("guessed loss", name))
    return ((2.0 * rng.permutation(n_draws) + 1.0) / max(n_draws, 1)).tobytes()


def guess_multipliers(name: str, n_draws: int) -> np.ndarray:
    """What each draw of the guess called ``name`` multiplies its mean loss by.

    The numbers are the middles of ``n_draws`` equal slices of 0 to 2, in random
    order. So they average 1, whatever ``n_draws`` is, and no draw is a gain. The
    order goes by the name and not by a run's ``random_state``, as the draws of the
    quality-of-life transport priors do. The array can't be written to.
    """
    return np.frombuffer(_guess_bytes(name, n_draws), dtype=float)


def negative_qol_guess(item_id: str) -> str:
    """The name of the guess behind an item's negative quality-of-life claims."""
    return f"negative_qol:{item_id}"


def _guard_losses(harm: Any, evidence: Optional[HarmEvidence], name: str) -> Any:
    """``harm`` with its losses shrunk and marked as a guess, if it is one."""
    if harm_guard(evidence) is None:
        return harm
    multiplier = harm_multiplier(evidence)
    changes: Dict[str, Any] = {
        "guess": name,
        "annual_qaly_loss": scale_distribution(harm.annual_qaly_loss, multiplier),
        "event_qaly_loss": scale_distribution(harm.event_qaly_loss, multiplier),
    }
    if getattr(harm, "chronic_annual_qaly_loss", None) is not None:
        changes["chronic_annual_qaly_loss"] = scale_distribution(
            harm.chronic_annual_qaly_loss, multiplier
        )
    return replace(harm, **changes)


def guard_harm_effect(item_id: str, harm: HarmEffect) -> HarmEffect:
    """``harm`` shrunk and drawn as a guess if unsourced, else the same object."""
    evidence = direct_harm_evidence(item_id, harm.id)
    return _guard_losses(harm, evidence, f"harm:{item_id}:{harm.id}")


def guard_interaction_rule(rule: InteractionRule) -> InteractionRule:
    """``rule`` shrunk and drawn as a guess if unsourced, else the same object."""
    return _guard_losses(rule, interaction_rule_evidence(rule.id), f"rule:{rule.id}")


def guarded_harm_effects(item_id: str, harms: Iterable[HarmEffect]) -> List[HarmEffect]:
    return [guard_harm_effect(item_id, harm) for harm in harms]


def guarded_interaction_rules(
    rules: Iterable[InteractionRule],
) -> List[InteractionRule]:
    return [guard_interaction_rule(rule) for rule in rules]


def _payload_row(
    harm_id: str,
    kind: HarmKind,
    evidence: Optional[HarmEvidence],
    multiplier: float,
) -> Dict[str, Any]:
    return {
        "id": harm_id,
        "kind": kind,
        "classification": (
            "unclassified" if evidence is None else evidence.classification
        ),
        "basis": None if evidence is None else evidence.basis,
        "multiplier": round(multiplier, 6),
        "sources": [] if evidence is None else list(evidence.sources),
        "note": "" if evidence is None else evidence.note,
    }


def item_harm_evidence_payload(
    item_id: str,
    harms: Iterable[HarmEffect],
    rules: Iterable[InteractionRule] = (),
    *,
    negative_qol_claimed: bool = False,
) -> List[Dict[str, Any]]:
    """One row per harm: its evidence and the share of its loss that counts."""
    rows = []
    for harm in harms:
        evidence = direct_harm_evidence(item_id, harm.id)
        rows.append(
            _payload_row(harm.id, "direct", evidence, harm_multiplier(evidence))
        )
    for rule in rules:
        evidence = interaction_rule_evidence(rule.id)
        rows.append(
            _payload_row(rule.id, "interaction", evidence, harm_multiplier(evidence))
        )
    if negative_qol_claimed:
        evidence = negative_qol_evidence(item_id)
        rows.append(
            _payload_row(
                "negative_qol_annual",
                "negative_qol",
                evidence,
                harm_multiplier(evidence),
            )
        )
    return rows
