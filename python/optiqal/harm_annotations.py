"""Evidence classification and the evidence guard for harms.

Benefit claims pass through the QoL evidence guard (``qol_evidence``):
study-quality shrinkage times a transport prior. Harm terms used to pass
through untouched, on the argument that shrinking a harm flatters the
intervention. That argument holds for a harm whose size comes from a primary
source. It fails for a harm that is itself an authored guess: shrinking the
guessed benefit while keeping the guessed harm at face value biases every such
item negative.

This module makes the evidence behind each harm explicit data and applies the
same skepticism to unsourced harms that a benefit of the same tier gets.

Classification (``HarmEvidence.basis``):

- ``primary_source_figure``: every magnitude parameter comes from a primary
  source (trial adverse-event rate, label table, meta-analysis figure, utility
  catalogue). Sourced. Never shrunk.
- ``cited_not_quantified``: a source is cited, but it does not give the
  modeled magnitude. Unsourced.
- ``fallback_disability_weight``: the magnitude is an authored fraction of a
  fallback disability weight. Unsourced.
- ``authored_guess``: no source for the magnitude. Unsourced.

Guard (``harm_guard="symmetric_floor"``, the default): an unsourced harm's
loss is multiplied by the mean retained fraction ``(1 - s) * theta`` of a
``QolEvidence`` built from the item's own QoL tier and category
(``GENERAL_QOL_EVIDENCE`` first, then ``SLEEP_RELIEF_EVIDENCE``), or from the
harm's declared fallback tier when the item has none. Harm magnitudes are
authored numbers, so they use the ``authored_shaded`` anchor, the one the repo
uses for authored benefit means. The multiplier lies in [0, 1], so the guard
shrinks a harm toward zero and never flips its sign.

The guard scales loss magnitudes only (``annual_qaly_loss``,
``event_qaly_loss``, ``chronic_annual_qaly_loss``), never an event
probability, so ``max_events`` keeps its meaning and the expected loss scales
exactly. It is deterministic and consumes no random draws: the simulator's
harm draws become exactly ``m`` times the unguarded draws.

The multiplier has a floor: an unsourced harm never retains less than the
mildest tier gives (x0.675 with the ``authored_shaded`` anchor). Thin evidence
that something works is no evidence that it is safe. Without the floor
(``harm_guard="symmetric"``), the weaker an item's benefit evidence, the harder
its harms are discounted: mouth tape, BPC-157 and TB-500 harms keep x0.225.

``harm_guard="benefits_only"`` reproduces the previous behaviour exactly:
every harm input is returned unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

from .intervention import HarmEffect, InteractionRule, scale_distribution
from .preventive_items import FLU_QALD_URL, FLU_VACCINE_ID, FLU_VACCINE_REVIEW_URL
from .qol_annotations import GENERAL_QOL_EVIDENCE, SLEEP_RELIEF_EVIDENCE
from .qol_evidence import (
    QOL_STUDY_QUALITY_SHRINKAGE,
    QolClaimCategory,
    QolEvidence,
    QolStudyQuality,
)

HarmGuardMode = Literal["symmetric", "symmetric_floor", "benefits_only"]
HARM_GUARD_MODES: Tuple[HarmGuardMode, ...] = (
    "symmetric",
    "symmetric_floor",
    "benefits_only",
)
DEFAULT_HARM_GUARD: HarmGuardMode = "symmetric_floor"

HarmBasis = Literal[
    "primary_source_figure",
    "cited_not_quantified",
    "fallback_disability_weight",
    "authored_guess",
]
HARM_BASES: Tuple[HarmBasis, ...] = (
    "primary_source_figure",
    "cited_not_quantified",
    "fallback_disability_weight",
    "authored_guess",
)
HarmKind = Literal["direct", "interaction", "negative_qol"]

# Judgment: a harm whose item has no QoL evidence tier takes the mildest tier,
# so the guard never shrinks it more than a harm on an RCT-graded item would
# be. Its category only labels the lineage; the authored_shaded anchor does
# not read the category prior.
DEFAULT_HARM_STUDY_QUALITY: QolStudyQuality = "rct_objective_endpoint"
DEFAULT_HARM_CATEGORY: QolClaimCategory = "general_vitality"


def validate_harm_guard(mode: str) -> HarmGuardMode:
    """Return ``mode`` if it is a known harm-guard mode, else raise."""
    if mode not in HARM_GUARD_MODES:
        raise ValueError(
            f"Unknown harm_guard {mode!r}; expected one of {HARM_GUARD_MODES}"
        )
    return mode  # type: ignore[return-value]


@dataclass(frozen=True)
class HarmEvidence:
    """Evidence classification for one harm term."""

    basis: HarmBasis
    note: str
    sources: Tuple[str, ...] = field(default_factory=tuple)
    fallback_study_quality: Optional[QolStudyQuality] = None
    fallback_category: Optional[QolClaimCategory] = None

    def __post_init__(self) -> None:
        if self.basis not in HARM_BASES:
            raise ValueError(f"Unknown harm evidence basis {self.basis!r}")
        if not self.note.strip():
            raise ValueError("HarmEvidence needs a note")
        if (
            self.fallback_study_quality is not None
            and self.fallback_study_quality not in QOL_STUDY_QUALITY_SHRINKAGE
        ):
            raise ValueError(
                f"Unknown fallback study quality {self.fallback_study_quality!r}"
            )
        if self.basis == "primary_source_figure" and not self.sources:
            raise ValueError("A sourced harm must name its primary sources")

    @property
    def sourced(self) -> bool:
        return self.basis == "primary_source_figure"

    @property
    def classification(self) -> str:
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

_NEXT_DAY_SOMNOLENCE_NOTE = (
    "Authored annual loss for next-day somnolence; no cited source gives the "
    "modeled magnitude. Utility lineage anchors it to a fallback function weight."
)

# --------------------------------------------------------------------------
# Direct harms: (item_id, harm_id) -> evidence. Every catalog HarmEffect must
# appear here (tests/test_harm_guard.py checks completeness).
# --------------------------------------------------------------------------
DIRECT_HARM_EVIDENCE: Dict[Tuple[str, str], HarmEvidence] = {
    ("finasteride_1.25mg", "sexual_or_mood_side_effects"): _authored(
        "Authored annual loss charged every active year; no source gives the "
        "modeled magnitude. Utility lineage maps it to fallback sexual-function "
        "and stress weights."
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
    ("aspirin_81mg", "bleeding"): _authored(
        "Calibrated event probability has no cited source in the code and the "
        "per-event QALY loss is authored."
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
        + " Increment over omega3_clo: the step from the <=1 g/d band (HR 1.12,"
        " 1.03-1.22) to the >1 g/d band (HR 1.49, 1.04-2.15), i.e. RR 1.49 / 1.12"
        " on the incidence on CLO.",
        sources=_OMEGA3_AF_SOURCES,
    ),
    (FLU_VACCINE_ID, "post_vaccination_fever"): HarmEvidence(
        basis="primary_source_figure",
        note=(
            "Both magnitudes are primary-source figures: excess fever per "
            "vaccination 2.3% - 1.5% from the Demicheli 2018 Cochrane review of "
            "healthy adults, and 0.34 QALD per adult acute respiratory illness "
            "episode from the Fragaszy 2018 Flu Watch EQ-5D table. Judgment: a "
            "post-vaccination fever costs one ARI episode (likely an overstatement)."
        ),
        sources=(FLU_VACCINE_REVIEW_URL, FLU_QALD_URL),
    ),
}

# --------------------------------------------------------------------------
# Stack interaction rules: rule_id -> evidence. A rule is charged once per
# stack and deduplicated by id, so its tier cannot depend on which item
# carries it. Judgment: each rule declares the mildest tier, so a stack harm is
# never shrunk more than any member item's own harm would be.
# --------------------------------------------------------------------------
INTERACTION_RULE_EVIDENCE: Dict[str, HarmEvidence] = {
    "sedation_stack": HarmEvidence(
        basis="authored_guess",
        note="Unsourced judgment of additive next-day sedation across stacked sedatives.",
        fallback_study_quality=DEFAULT_HARM_STUDY_QUALITY,
        fallback_category="sleep_symptom",
    ),
    "bleeding_stack": HarmEvidence(
        basis="authored_guess",
        note="Authored event probability and loss for stacked antiplatelet items; no cited source.",
        fallback_study_quality=DEFAULT_HARM_STUDY_QUALITY,
        fallback_category=DEFAULT_HARM_CATEGORY,
    ),
    "duplicate_vitamin_d": HarmEvidence(
        basis="authored_guess",
        note="Authored annual loss for duplicated vitamin D sources; no cited source.",
        fallback_study_quality=DEFAULT_HARM_STUDY_QUALITY,
        fallback_category="metabolic_symptom",
    ),
}

# --------------------------------------------------------------------------
# Negative quality-of-life claims: item_id -> evidence. Covers every catalog
# entry with qol_annual < 0 and every ground-up spec with a QoL loss, netted
# or carried in ``qol_penalty_annual``.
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
    "hiit_3x_week": _authored(
        "Ground-up spec charges an authored recovery loss for the sessions "
        "added while sleep is poor; no cited source gives the magnitude."
    ),
}


def direct_harm_evidence(item_id: str, harm_id: str) -> Optional[HarmEvidence]:
    return DIRECT_HARM_EVIDENCE.get((item_id, harm_id))


def interaction_rule_evidence(rule_id: str) -> Optional[HarmEvidence]:
    return INTERACTION_RULE_EVIDENCE.get(rule_id)


def negative_qol_evidence(item_id: str) -> Optional[HarmEvidence]:
    return NEGATIVE_QOL_EVIDENCE.get(item_id)


def _item_tier(
    item_id: Optional[str],
) -> Tuple[Optional[QolStudyQuality], Optional[QolClaimCategory]]:
    if item_id is None:
        return None, None
    for table in (GENERAL_QOL_EVIDENCE, SLEEP_RELIEF_EVIDENCE):
        annotation = table.get(item_id)
        if annotation is not None:
            return annotation.study_quality, annotation.category
    return None, None


def _retention(study_quality: QolStudyQuality) -> float:
    return 1.0 - QOL_STUDY_QUALITY_SHRINKAGE[study_quality]


def harm_qol_evidence(
    item_id: Optional[str],
    evidence: Optional[HarmEvidence],
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> Optional[QolEvidence]:
    """The QoL evidence guard an unsourced harm takes, or None if sourced.

    ``item_id`` None means a stack-level rule: only the harm's own declared
    tier applies. Unclassified harms (``evidence`` None) also return None, so
    they pass through unshrunk; the completeness test keeps that set empty.
    Under ``symmetric_floor`` a tier that retains less than the mildest tier
    is replaced by the mildest tier. The guard returned does not depend on
    ``benefits_only``; callers skip it in that mode.
    """
    if evidence is None or evidence.sourced:
        return None
    study_quality, category = _item_tier(item_id)
    if study_quality is None:
        study_quality = evidence.fallback_study_quality or DEFAULT_HARM_STUDY_QUALITY
        category = evidence.fallback_category or DEFAULT_HARM_CATEGORY
    if harm_guard == "symmetric_floor" and _retention(study_quality) < _retention(
        DEFAULT_HARM_STUDY_QUALITY
    ):
        study_quality = DEFAULT_HARM_STUDY_QUALITY
    return QolEvidence(
        study_quality=study_quality,
        category=category,
        anchor="authored_shaded",
        note=evidence.note,
        sources=tuple(evidence.sources),
    )


def harm_guard_multiplier(
    item_id: Optional[str],
    evidence: Optional[HarmEvidence],
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> float:
    """Mean retained fraction of a harm's loss under ``harm_guard``."""
    validate_harm_guard(harm_guard)
    if harm_guard == "benefits_only":
        return 1.0
    guard = harm_qol_evidence(item_id, evidence, harm_guard)
    return 1.0 if guard is None else float(guard.multiplier_mean)


def _scale_losses(harm: Any, multiplier: float) -> Any:
    if multiplier == 1.0:
        return harm
    changes = {
        "annual_qaly_loss": scale_distribution(harm.annual_qaly_loss, multiplier),
        "event_qaly_loss": scale_distribution(harm.event_qaly_loss, multiplier),
    }
    if getattr(harm, "chronic_annual_qaly_loss", None) is not None:
        changes["chronic_annual_qaly_loss"] = scale_distribution(
            harm.chronic_annual_qaly_loss, multiplier
        )
    return replace(harm, **changes)


def guard_harm_effect(
    item_id: str,
    harm: HarmEffect,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> HarmEffect:
    """Return ``harm`` with its losses shrunk if unsourced (same object at m=1)."""
    multiplier = harm_guard_multiplier(
        item_id, direct_harm_evidence(item_id, harm.id), harm_guard
    )
    return _scale_losses(harm, multiplier)


def guard_interaction_rule(
    rule: InteractionRule,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> InteractionRule:
    """Return ``rule`` with its losses shrunk if unsourced (same object at m=1)."""
    multiplier = harm_guard_multiplier(
        None, interaction_rule_evidence(rule.id), harm_guard
    )
    return _scale_losses(rule, multiplier)


def guarded_harm_effects(
    item_id: str,
    harms: Iterable[HarmEffect],
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> List[HarmEffect]:
    return [guard_harm_effect(item_id, harm, harm_guard) for harm in harms]


def guarded_interaction_rules(
    rules: Iterable[InteractionRule],
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> List[InteractionRule]:
    return [guard_interaction_rule(rule, harm_guard) for rule in rules]


def guard_catalog_entry(entry: Any, harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD):
    """Return a catalog entry whose harm terms carry the harm guard.

    ``benefits_only`` returns ``entry`` itself, so the old path sees the very
    same objects.
    """
    validate_harm_guard(harm_guard)
    if harm_guard == "benefits_only":
        return entry
    return replace(
        entry,
        harm_effects=guarded_harm_effects(entry.id, entry.harm_effects, harm_guard),
        interaction_rules=guarded_interaction_rules(
            entry.interaction_rules, harm_guard
        ),
    )


def guard_catalog_entries(
    entries: Dict[str, Any],
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> Dict[str, Any]:
    validate_harm_guard(harm_guard)
    if harm_guard == "benefits_only":
        return entries
    return {
        item_id: guard_catalog_entry(entry, harm_guard)
        for item_id, entry in entries.items()
    }


def negative_qol_guard(
    item_id: str,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> Tuple[bool, Optional[QolEvidence]]:
    """How a negative QoL claim is guarded.

    Returns ``(applies, evidence)``. ``applies`` is False under
    ``benefits_only`` or for an unclassified claim: the caller keeps its legacy
    handling. When it applies, ``evidence`` is the guard for an unsourced claim
    or None for a sourced one (multiplier 1).
    """
    validate_harm_guard(harm_guard)
    evidence = negative_qol_evidence(item_id)
    if harm_guard == "benefits_only" or evidence is None:
        return False, None
    return True, harm_qol_evidence(item_id, evidence, harm_guard)


def catalog_negative_qol_guard(
    item_id: str,
    legacy_multiplier: float,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
) -> Optional[QolEvidence]:
    """The harm guard a catalog negative QoL claim takes, or None for legacy.

    The catalog path has always shrunk every negative QoL claim by the item's
    flat evidence-grade multiplier (``legacy_multiplier``, 1.0 at "high" down
    to 0.5 at "very-low"). The harm guard can only add skepticism to that,
    never remove it: the claim takes the harm guard only when the guard's
    mean retained fraction is below the legacy multiplier, and otherwise
    keeps the legacy multiplier. So a sourced claim (harm multiplier 1) and
    every claim under ``benefits_only`` keep their legacy value exactly, and
    no guard mode charges a negative claim more than ``benefits_only`` does.
    The two shrinkages never stack: whichever retains less applies, the way
    the benefit guard replaces the grade multiplier on positive claims.
    """
    applies, evidence = negative_qol_guard(item_id, harm_guard)
    if not applies or evidence is None:
        return None
    if evidence.multiplier_mean < float(legacy_multiplier):
        return evidence
    return None


def _payload_row(
    harm_id: str,
    kind: HarmKind,
    item_id: Optional[str],
    evidence: Optional[HarmEvidence],
    harm_guard: HarmGuardMode,
    legacy_multiplier: Optional[float] = None,
) -> Dict[str, Any]:
    guard = harm_qol_evidence(item_id, evidence, harm_guard)
    multiplier = harm_guard_multiplier(item_id, evidence, harm_guard)
    row = {
        "id": harm_id,
        "kind": kind,
        "classification": (
            "unclassified" if evidence is None else evidence.classification
        ),
        "basis": None if evidence is None else evidence.basis,
        "study_quality": None if guard is None else guard.study_quality,
        "category": None if guard is None else guard.category,
        "anchor": None if guard is None else guard.anchor,
        "multiplier": round(multiplier, 6),
        "harm_guard": harm_guard,
        "sources": [] if evidence is None else list(evidence.sources),
        "note": "" if evidence is None else evidence.note,
    }
    if legacy_multiplier is not None:
        # Catalog negative QoL: report the multiplier actually applied and
        # which rule set it (see catalog_negative_qol_guard).
        applied = catalog_negative_qol_guard(item_id, legacy_multiplier, harm_guard)
        row["multiplier"] = round(
            float(legacy_multiplier) if applied is None else applied.multiplier_mean,
            6,
        )
        row["multiplier_rule"] = "legacy_grade" if applied is None else "harm_guard"
        row["legacy_multiplier"] = round(float(legacy_multiplier), 6)
    return row


def item_harm_evidence_payload(
    item_id: str,
    harms: Iterable[HarmEffect],
    rules: Iterable[InteractionRule] = (),
    *,
    negative_qol_claimed: bool = False,
    harm_guard: HarmGuardMode = DEFAULT_HARM_GUARD,
    negative_qol_legacy_multiplier: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Per-item transparency rows: each harm, its classification, multiplier.

    ``negative_qol_legacy_multiplier`` is the catalog path's flat grade
    multiplier for a negative QoL claim; with it the negative-QoL row reports
    the multiplier actually applied (``catalog_negative_qol_guard``). The
    ground-up path has no legacy multiplier and leaves it None.
    """
    validate_harm_guard(harm_guard)
    rows = [
        _payload_row(
            harm.id,
            "direct",
            item_id,
            direct_harm_evidence(item_id, harm.id),
            harm_guard,
        )
        for harm in harms
    ]
    rows.extend(
        _payload_row(
            rule.id,
            "interaction",
            None,
            interaction_rule_evidence(rule.id),
            harm_guard,
        )
        for rule in rules
    )
    if negative_qol_claimed:
        rows.append(
            _payload_row(
                "negative_qol_annual",
                "negative_qol",
                item_id,
                negative_qol_evidence(item_id),
                harm_guard,
                negative_qol_legacy_multiplier,
            )
        )
    return rows
