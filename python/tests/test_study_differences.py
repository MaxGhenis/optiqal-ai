"""An item's ratio of deaths is the one that its study gives."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import optiqal.protocol_ground_up as pg
import optiqal.study_differences as study_differences_module
from optiqal import AnalysisConfig, Decision
from optiqal.analyzer import evaluate_decisions
from optiqal.catalog import (
    CATALOG,
    PUBLIC_GENERIC_EXCLUDED_REASONS,
    public_recommendation_lane,
    simulate_catalog_entry,
)
from optiqal.combination import simulate_combined_qaly
from optiqal.evidence import StudyEstimate, load_studies
from optiqal.intervention import Distribution, Intervention, MortalityEffect
from optiqal.lifecycle import get_mortality_rate, get_quality_weight
from optiqal.profile import Profile
from optiqal.ratchets import generate_known_judgment_atoms, write_ratchets
from optiqal.simulate import simulate_qaly_profile_vectorized
from optiqal.study_differences import (
    CLAIMS_FROM_COHORTS,
    HEART_EVENTS_AS_DEATHS,
    NO_STUDY_OF_DEATHS,
    POOLS_FROM_PAPERS,
    STEPS,
    WHY_IT_DIFFERS,
    PaperFigure,
    differing_studies,
    how_it_differs,
    ratio_from_study,
    study_differences,
    wrong_ratios,
)
from optiqal.web_api import build_frontier_response

FINASTERIDE, ASPIRIN, VITAMIN_D = "finasteride_1.25mg", "aspirin_81mg", "vitamin_d_2000"
STUDIES = {row.id: row for row in load_studies()}
PCPT = "thompson2013_pcpt_survival"
# item -> its ratio, the spread of its log, and whether only a share of it counts.
# By hand: a 95% interval is 3.92 spreads wide. PCPT: (ln 1.08 - ln 0.97) / 3.92 = 0.0274.
# Aspirin: (ln 1.01 - ln 0.93) / 3.92 = 0.0211. Omega-3: (ln 1.02 - ln 0.95) / 3.92 =
# 0.0181. Vitamin D: (ln 1.00 - ln 0.92) / 3.92 = 0.0213.
FROM_TRIALS = {
    FINASTERIDE: (1.02, 0.0274, True),
    ASPIRIN: (0.97, 0.0211, False),
    "omega3_clo": (0.98, 0.0181, False),
    "omega3_epa_2g": (0.98, 0.0181, False),
    VITAMIN_D: (0.96, 0.0213, True),
    # See ``test_the_statins_ratio_by_hand``.
    "statin_5mg": (0.8854, 0.0182, False),
}


def _man(age):
    return Profile(
        age=age,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="moderate",
    )


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def test_every_ratio_of_deaths_is_the_one_its_study_gives():
    assert wrong_ratios() == {}
    marked = {i for i, entry in CATALOG.items() if entry.deaths_study}
    assert marked == set(FROM_TRIALS)
    for item_id, (ratio, spread, shared) in FROM_TRIALS.items():
        entry = CATALOG[item_id]
        assert (entry.hr_observed, entry.log_sd) == (ratio, spread)
        assert bool(entry.study_of_others) is shared


def test_every_difference_has_a_reason_that_a_reader_can_check():
    found = study_differences()
    assert {(i, row.study) for i, rows in found.items() for row in rows} == set(
        WHY_IT_DIFFERS
    )
    for rows in found.values():
        for row in rows:
            assert len(row.reason.split()) > 8, row
            assert row.reason.endswith("."), row
    # A reader sees the model's ratio as a study gives one.
    assert {row.model for row in found["statin_5mg"]} == {0.89}


@pytest.mark.parametrize("reason", [None, "", "  \n"])
def test_a_missing_or_empty_reason_fails(reason):
    pair = ("tadalafil_2.5mg", "anderson2016_pde5_mortality")
    reasons = {**WHY_IT_DIFFERS, pair: reason}
    if reason is None:
        del reasons[pair]
    with pytest.raises(ValueError, match="no reason for .*tadalafil_2.5mg"):
        generate_known_judgment_atoms(difference_reasons=reasons)


def test_a_reason_for_no_difference_fails():
    reasons = {**WHY_IT_DIFFERS, ("tadalafil_2.5mg", "x"): "A leftover."}
    with pytest.raises(ValueError, match="reason for no difference"):
        study_differences(reasons=reasons)


@pytest.mark.parametrize("item_id", FROM_TRIALS)
@pytest.mark.parametrize(
    "change",
    [
        lambda e: {"hr_observed": 0.93},
        lambda e: {"hr_observed": 1.14},
        lambda e: {"hr_observed": 1.0, "has_direct_mortality_effect": False},
        lambda e: {"hr_observed": round(e.hr_observed + 0.0001, 4)},
        lambda e: {"hr_observed": round(e.hr_observed - 0.0001, 4)},
        # An interval that isn't the study's.
        lambda e: {"log_sd": round(e.log_sd + 0.0001, 4)},
        lambda e: {"log_sd": 0.0},
        lambda e: {"has_direct_mortality_effect": False},
        # No mark, or one on a study that can't carry it.
        lambda e: {"deaths_study": None},
        lambda e: {"deaths_study": "li2020_glucosamine_mortality"},
        # The study's ratio for another number of its steps.
        lambda e: {
            "hr_observed": round(e.hr_observed**2, 4),
            "log_sd": round(2 * e.log_sd, 4),
        },
        # A share without a reason.
        lambda e: {"study_of_others": " "},
    ],
)
def test_no_reason_excuses_another_ratio(item_id, change, tmp_path, monkeypatch):
    """Not in the check, and not in the script that writes the list."""
    entry = CATALOG[item_id]
    monkeypatch.setitem(CATALOG, item_id, replace(entry, **change(entry)))
    assert set(wrong_ratios()) == {item_id}
    with pytest.raises(ValueError, match="No reason excuses"):
        write_ratchets(directory=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("claimed", [0.93, 1.0, 1.02, 1.1])
@pytest.mark.parametrize("found", [0.93, 1.02, 1.1])
def test_the_check_reads_the_study_in_both_directions(claimed, found):
    row = replace(
        STUDIES[PCPT],
        estimate=StudyEstimate("HR", found, found / 1.055, found * 1.055),
    )
    # 2 ln 1.055 / 3.92 = 0.0273.
    entry = replace(CATALOG[FINASTERIDE], hr_observed=claimed, log_sd=0.0273)
    wrong = wrong_ratios({FINASTERIDE: entry}, [row])
    assert bool(wrong) is (claimed != found)


def test_a_trial_inside_a_pool_can_not_carry_the_value():
    aspree = STUDIES["mcneil2018_aspree_mortality"]
    entry = replace(
        CATALOG[ASPIRIN], hr_observed=1.14, log_sd=0.0624, deaths_study=aspree.id
    )
    assert "cites the pool" in wrong_ratios({ASPIRIN: entry})[ASPIRIN]
    # Alone it could.
    assert wrong_ratios({ASPIRIN: entry}, [aspree]) == {}


@pytest.mark.parametrize("item_id, cohort_id", sorted(CLAIMS_FROM_COHORTS))
def test_an_item_with_a_registered_cohort_may_claim_less_and_never_more(
    item_id, cohort_id
):
    entry, found = CATALOG[item_id], STUDIES[cohort_id].estimate.value
    assert found <= entry.hr_observed < 1.0
    for claimed, fails in (
        (found - 0.01, True),
        (found, False),
        (0.97, False),
        (1.02, True),
    ):
        wrong = wrong_ratios({item_id: replace(entry, hr_observed=claimed)})
        assert bool(wrong) is fails, claimed


@pytest.mark.parametrize(
    "item_id, study_id",
    [
        # Another item's cohort, cohorts of the nutrient in food, and one of the item
        # itself that nobody registered.
        ("apigenin_50", "anderson2016_pde5_mortality"),
        ("vitamin_k2", "geleijnse2004_k2_mortality"),
        ("magnesium_citrate_150", "fang2016_magnesium_mortality"),
        ("glucosamine_sulfate_750", "li2020_glucosamine_mortality"),
    ],
)
def test_no_other_cohort_carries_a_claim(item_id, study_id, monkeypatch):
    """Not even with exactly the cohort's ratio."""
    monkeypatch.setattr(study_differences_module, "NO_STUDY_OF_DEATHS", frozenset())
    entry = replace(
        CATALOG[item_id],
        hr_observed=STUDIES[study_id].estimate.value,
        has_direct_mortality_effect=True,
        study_ids=[study_id],
    )
    claim = "claims an effect on deaths without a study of it"
    assert claim in wrong_ratios({item_id: entry})[item_id]
    # Registered, it would.
    pair = frozenset({(item_id, study_id)})
    monkeypatch.setattr(study_differences_module, "CLAIMS_FROM_COHORTS", pair)
    assert wrong_ratios({item_id: entry}) == {}


def test_a_ratio_of_one_with_a_spread_is_an_effect_on_deaths():
    """An item without a study of deaths has none at all."""
    k2 = CATALOG["vitamin_k2"]
    assert k2.hr_observed == 1.0 and k2.log_sd > 0.0
    spread = replace(k2, has_direct_mortality_effect=True)
    assert "without a study of it" in wrong_ratios({k2.id: spread})[k2.id]
    row, _ = simulate_catalog_entry(spread, _man(60), n_simulations=2_000)
    assert row["mort_qaly"] != 0.0
    without = [entry for entry in CATALOG.values() if entry.hr_observed == 1.0]
    assert k2 in without
    for entry in without:
        assert entry.to_intervention(profile=_man(60)).mortality is None, entry.id


def test_an_item_can_not_claim_an_effect_on_deaths_from_a_study_of_something_else():
    """Here a trial's ratio of heart deaths."""
    aspree = STUDIES["mcneil2018_aspree_mortality"]
    row = replace(aspree, endpoint="cardiovascular_mortality")
    entry = replace(CATALOG["statin_5mg"], study_ids=[row.id], deaths_study=None)
    claim = "without a study of it"
    assert claim in wrong_ratios({entry.id: entry}, [row])[entry.id]
    assert claim in wrong_ratios({entry.id: entry}, [])[entry.id]
    none = replace(entry, hr_observed=1.0, has_direct_mortality_effect=False)
    assert wrong_ratios({entry.id: none}, [row]) == {}


def test_the_items_that_the_rule_leaves_out_are_listed_by_name(monkeypatch):
    """Those, and no others."""
    from_cohorts = {item_id for item_id, _ in CLAIMS_FROM_COHORTS}
    listed = HEART_EVENTS_AS_DEATHS | NO_STUDY_OF_DEATHS | from_cohorts
    assert len(listed) == 3 + 53 + 2
    for name in ("HEART_EVENTS_AS_DEATHS", "NO_STUDY_OF_DEATHS", "CLAIMS_FROM_COHORTS"):
        monkeypatch.setattr(study_differences_module, name, frozenset())
    wrong = wrong_ratios()
    assert set(wrong) == listed
    assert all("without a study of it" in why for why in wrong.values())
    for item_id in HEART_EVENTS_AS_DEATHS:
        (study_id,) = CATALOG[item_id].study_ids
        assert STUDIES[study_id].endpoint != "all_cause_mortality"


def test_an_interval_counts_at_its_own_level():
    """A 99% interval is 5.15 spreads wide."""
    row = STUDIES[PCPT]
    _, narrow = ratio_from_study(row)
    wide = replace(row, estimate=replace(row.estimate, ci_level=0.99))
    assert narrow == pytest.approx(math.log(1.08 / 0.97) / 3.92, rel=1e-3)
    assert ratio_from_study(wide)[1] == pytest.approx(
        math.log(1.08 / 0.97) / 5.152, rel=1e-3
    )
    # So such a study's spread isn't that of a 95% one.
    assert wrong_ratios({FINASTERIDE: CATALOG[FINASTERIDE]}, [wide])


def test_a_difference_of_a_hundredth_needs_a_reason():
    """Studies report two decimals."""
    row = replace(
        STUDIES["anderson2016_pde5_mortality"],
        estimate=StudyEstimate("HR", 1.01, 0.9, 1.1),
    )
    item_id = "glucosamine_sulfate_750"
    for ratio, differs in ((1.0, True), (1.01, False), (1.014, False), (1.02, True)):
        entry = replace(CATALOG[item_id], hr_observed=ratio, study_ids=[row.id])
        assert bool(differing_studies(entry, {row.id: row})) is differs


def test_the_statins_ratio_by_hand():
    """0.91 (0.88 to 0.93) for each mmol/L, over 39.12% of 3.3 mmol/L, which is 1.29096."""
    pool = POOLS_FROM_PAPERS[CATALOG["statin_5mg"].deaths_study]
    steps, _ = STEPS["statin_5mg"]
    assert steps == pytest.approx(1.29096)
    # ln 0.91 = -0.09431, times 1.29096 is -0.12175. The spread is 0.01410 a step.
    by_hand = (math.exp(-0.12175), 0.01410 * 1.29096)
    assert ratio_from_study(pool, steps) == pytest.approx(by_hand, abs=2e-5)
    # The older pool, of people without vascular disease alone, has the same ratio.
    low_risk = STUDIES["ctt2012_ldl_low_risk_mortality"]
    ratio, spread = ratio_from_study(low_risk, steps)
    assert ratio == pytest.approx(by_hand[0], abs=2e-5)
    assert spread == pytest.approx(0.0435, abs=1e-4)


def test_a_pool_whose_figure_is_in_the_paper_can_carry_the_value(monkeypatch):
    marked = {i: CATALOG[i].deaths_study for i in FROM_TRIALS if i != FINASTERIDE}
    assert set(POOLS_FROM_PAPERS) == set(marked.values())
    figure = PaperFigure(
        "x", "risk ratio", 0.90, 0.80, 1.01, "https://x", "Table 1", "A second reader"
    )
    monkeypatch.setitem(POOLS_FROM_PAPERS, marked[ASPIRIN], figure)
    assert set(wrong_ratios()) == {ASPIRIN}


def test_the_share_for_other_people_is_in_the_list_of_judgments():
    reasons = {entry.id: entry.reason for entry in generate_known_judgment_atoms()}
    shared = {i for i, (_, _, share) in FROM_TRIALS.items() if share}
    assert {i for i, entry in CATALOG.items() if entry.study_of_others} == shared
    for item_id in shared:
        reason = reasons[f"catalog:{item_id}:study_of_others"]
        assert CATALOG[item_id].study_of_others in reason


@pytest.mark.parametrize(
    "model, interval, how",
    [
        (0.88, (0.36, 0.54, 0.80), "outside the interval"),
        (0.88, (0.85, 0.91, 0.97), "inside the interval"),
        (0.97, (0.97, 0.99, 1.02), "inside the interval"),
        (0.93, (0.97, 1.02, 1.08), "in the other direction"),
        (1.14, (0.93, 0.98, 1.02), "in the other direction"),
        # Inside the interval too, but the direction matters more.
        (0.98, (0.93, 1.04, 1.18), "in the other direction"),
        (1.0, (0.82, 0.85, 0.89), "outside the interval"),
        (1.0, (0.97, 1.02, 1.08), "inside the interval"),
    ],
)
def test_how_a_ratio_differs(model, interval, how):
    assert how_it_differs(model, *interval) == how


# ---------------------------------------------------------------------------
# What the ratio does
# ---------------------------------------------------------------------------


def _loss_by_hand(age, ratio, years):
    """Expected QALYs lost by ``ratio`` times the deaths in the first ``years`` years.

    Each year counts at its start, at 3% less a year, up to 100.
    """
    alive, treated, lost = 1.0, 1.0, 0.0
    for year in range(100 - age):
        now = age + year
        lost += (alive - treated) * get_quality_weight(now) / 1.03**year
        chance = get_mortality_rate(now, "male")
        alive *= 1.0 - chance
        treated *= 1.0 - min(chance * (ratio if year < years else 1.0), 0.99)
    return lost


def _deaths_alone(entry, age, n=20_000):
    entry = replace(entry, harm_effects=[], interaction_rules=[], qol_annual=0.0)
    row, _ = simulate_catalog_entry(entry, _man(age), n_simulations=n)
    return row


@pytest.mark.parametrize("age", [40, 60])
def test_finasterides_deaths_by_hand(age):
    """Half of a discounted 1.02, for 15 years, in a man of average risk."""
    entry = CATALOG[FINASTERIDE]
    prior = entry.conf_alpha / (entry.conf_alpha + entry.conf_beta)
    corrected = entry.corrected_hr_observed(0.3, _man(age))
    ratio = math.exp(math.log(corrected) * prior * 0.5)
    row = _deaths_alone(entry, age)
    # This man's risk isn't quite average, and 20,000 draws leave some noise.
    assert row["mort_qaly"] == pytest.approx(-_loss_by_hand(age, ratio, 15), rel=0.25)
    assert row["mort_qaly"] < 0.0
    whole = _deaths_alone(replace(entry, study_of_others=None), age)
    assert whole["mort_qaly"] == pytest.approx(2 * row["mort_qaly"], rel=0.1)
    for_life = _deaths_alone(replace(entry, stops_after_qol_years=False), age)
    assert for_life["mort_qaly"] < 1.5 * row["mort_qaly"]


def test_everything_about_finasteride_ends_after_its_years():
    entry = CATALOG[FINASTERIDE]
    row, _ = simulate_catalog_entry(entry, _man(40), n_simulations=2_000)
    for_life, _ = simulate_catalog_entry(
        replace(entry, stops_after_qol_years=False), _man(40), n_simulations=2_000
    )
    factor = sum(1 / 1.03**year for year in range(15))
    assert row["total_cost"] == pytest.approx(entry.annual_cost * factor, rel=0.03)
    assert for_life["total_cost"] > 1.5 * row["total_cost"]
    assert for_life["harm_qaly"] < 1.3 * row["harm_qaly"] < 0.0
    # The hair is worth the same: it ended after 15 years before, too.
    assert for_life["qol_qaly"] == pytest.approx(row["qol_qaly"], rel=0.01)


def test_the_share_is_drawn_evenly_and_apart_from_everything_else():
    entry = replace(CATALOG["statin_5mg"], harm_effects=[], qol_annual=0.0)
    whole = entry.to_intervention(profile=_man(60))
    assert whole.mortality.carry_over is None
    shared = replace(entry, study_of_others="Made up.").to_intervention(
        profile=_man(60)
    )
    assert shared.mortality.carry_over == Distribution(
        "uniform", {"min": 0.0, "max": 1.0}
    )

    def gains(intervention):
        return simulate_qaly_profile_vectorized(
            intervention,
            _man(60),
            n_simulations=20_000,
            random_state=3,
            return_qaly_gains=True,
        )[1].net()

    def given(share):
        carry_over = Distribution("point", {"value": share})
        return gains(
            replace(whole, mortality=replace(whole.mortality, carry_over=carry_over))
        )

    one, none = gains(whole), given(0.0)
    # All of it is as without a share, draw by draw, and none of it is no effect.
    assert np.array_equal(given(1.0), one)
    assert np.allclose(none, 0.0, atol=1e-12)
    shares = gains(shared) / one
    assert np.quantile(shares, [0.1, 0.5, 0.9]) == pytest.approx(
        [0.1, 0.5, 0.9], abs=0.03
    )


def test_a_stack_takes_a_members_share_too():
    def member(item_id, carry_over):
        return Intervention(
            id=item_id,
            name=item_id,
            category="medical",
            mortality=MortalityEffect(
                Distribution("point", {"value": 0.8}), carry_over=carry_over
            ),
        )

    share = Distribution("uniform", {"min": 0.0, "max": 1.0})

    def mean(first, second):
        members = [member("a", first), member("b", second)]
        return simulate_combined_qaly(
            members, _man(60), n_simulations=20_000, random_state=5
        ).mean

    both, one, none = mean(None, None), mean(share, None), mean(share, share)
    assert both > one > none > 0.0
    assert none == pytest.approx(both / 2, rel=0.06)
    assert one == pytest.approx(0.75 * both, rel=0.06)


def test_a_ratio_that_a_decision_gives_counts_whole():
    """The share is about the item's own study."""
    config = AnalysisConfig(profile=_man(60), n_simulations=2_000)

    def deaths(ratio, **changes):
        entry = replace(CATALOG[VITAMIN_D], **changes)
        decision = Decision("add", VITAMIN_D, "x", override_hr=ratio)
        return evaluate_decisions([decision], config, {VITAMIN_D: entry})[0][
            "mort_qaly"
        ]

    assert deaths(0.8) == pytest.approx(deaths(0.8, study_of_others=None))
    assert deaths(None) < 0.7 * deaths(None, study_of_others=None)


def test_aspirins_bleeding_rate_is_that_of_its_trial():
    """ASPREE: 8.6 and 6.2 major bleeds a year for every 1,000."""
    (bleeding,) = CATALOG[ASPIRIN].harm_effects
    assert bleeding.event_probability.mean == pytest.approx(0.0024)


# ---------------------------------------------------------------------------
# A personal run
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def personal():
    """The personal path's inputs, all made up."""
    context = replace(pg.resolve_protocol_context(None), profile=_man(40))
    baseline = pg.load_baseline(context)
    specs = dict(pg.build_specs(baseline, context))
    specs.update(pg.build_additional_specs(baseline, context))
    return context, baseline, specs


@pytest.mark.parametrize(
    "item_id, fields",
    [
        (
            FINASTERIDE,
            (
                "hr_observed",
                "log_sd",
                "qol_annual",
                "qol_years",
                "conf_alpha",
                "conf_beta",
            ),
        ),
        (ASPIRIN, ("hr_observed", "log_sd")),
    ],
)
def test_both_paths_read_one_definition(item_id, fields, personal, monkeypatch):
    spec = personal[2][item_id]
    names = {"hr_observed": "observed_hr"}
    moved = {name: getattr(CATALOG[item_id], name) + 1.0 for name in fields}
    for entry in (CATALOG[item_id], replace(CATALOG[item_id], **moved)):
        monkeypatch.setitem(CATALOG, item_id, entry)
        resolved = pg.resolve_stack_spec(spec)
        for name in fields:
            value = getattr(resolved, names.get(name, name))
            assert value == getattr(entry, name), name


@pytest.mark.parametrize("item_id", ["omega3_clo", "omega3_epa_2g", VITAMIN_D])
def test_a_persons_need_scales_the_catalogs_ratio(item_id, monkeypatch):
    for ratio in (CATALOG[item_id].hr_observed, 0.5):
        entry = replace(CATALOG[item_id], hr_observed=ratio)
        monkeypatch.setitem(CATALOG, item_id, entry)
        scaled = pg.scaled_deaths(item_id, 0.5)
        assert scaled["observed_hr"] == pytest.approx(math.sqrt(ratio))
        assert scaled["log_sd"] == pytest.approx(entry.log_sd / 2)
    monkeypatch.undo()
    context = replace(pg.resolve_protocol_context(None), profile=_man(40))
    baseline = pg.load_baseline(context)

    def spec_deaths():
        specs = dict(pg.build_specs(baseline, context))
        specs.update(pg.build_additional_specs(baseline, context))
        return math.log(specs[item_id].observed_hr), specs[item_id].log_sd

    before, spread = spec_deaths()
    entry = replace(
        CATALOG[item_id],
        hr_observed=CATALOG[item_id].hr_observed ** 2,
        log_sd=3 * CATALOG[item_id].log_sd,
    )
    monkeypatch.setitem(CATALOG, item_id, entry)
    after = spec_deaths()
    assert after == (pytest.approx(2 * before), pytest.approx(3 * spread))
    assert before != 0.0 != spread


@pytest.mark.parametrize("labs", [{}, {"Vitamin D": None}], ids=["measured", "not"])
def test_a_personal_report_shows_the_study_behind_each_ratio_of_deaths(labs):
    context = replace(pg.resolve_protocol_context(None), profile=_man(40))
    baseline = pg.load_baseline(context)
    labs = {**baseline["labs"], **labs}
    need = {"vitamin_d_need": pg.vitamin_d_need(labs)}
    derived = {**baseline["derived"], **need}
    baseline = {**baseline, "labs": labs, "derived": derived}
    specs = dict(pg.build_specs(baseline, context))
    specs.update(pg.build_additional_specs(baseline, context))
    shown = {
        item_id: pg.estimate_item(
            {"id": item_id, "name": "x"}, specs[item_id], baseline, context
        )["sources"]
        for item_id in FROM_TRIALS
    }
    for item_id, sources in shown.items():
        study = CATALOG[item_id].deaths_study
        if study in POOLS_FROM_PAPERS:
            link = POOLS_FROM_PAPERS[study].source
        else:
            link = f"https://pubmed.ncbi.nlm.nih.gov/{STUDIES[study].pmid}/"
        # The statin's ratio here is another one, for vascular deaths.
        assert (link in sources) is (item_id != "statin_5mg"), item_id
        assert len(sources) == len(set(sources)), item_id
    assert "https://pubmed.ncbi.nlm.nih.gov/22607822/" in shown["statin_5mg"]
    # The older pool of vitamin D isn't the one that the model takes.
    assert not any("37111028" in link for link in shown[VITAMIN_D])


def test_both_omega3_products_take_one_scale(personal):
    """Else the second one would add, or take away, a rest of the deaths."""
    first, second = (personal[2][i] for i in ("omega3_clo", "omega3_epa_2g"))
    for field in ("observed_hr", "log_sd", "conf_alpha", "conf_beta", "qol_years"):
        assert getattr(first, field) == getattr(second, field) is not None, field


def test_what_finasteride_is_made_of_at_60(personal):
    """Its text says that the deaths take back about two thirds of the hair's value."""
    context, baseline, specs = personal
    spec = specs[FINASTERIDE]
    assert "of 60 they take back about two thirds" in spec.personalization
    at_60 = replace(context, profile=_man(60))
    item = {"id": FINASTERIDE, "name": "x"}
    estimate = pg.estimate_item(item, spec, baseline, at_60)
    share = -estimate["mortality_qaly"] / estimate["general_qol_qaly"]
    assert share == pytest.approx(2 / 3, abs=0.05)


def test_finasteride_is_worth_about_the_same_on_both_paths(personal):
    context, baseline, specs = personal
    row, _ = simulate_catalog_entry(
        CATALOG[FINASTERIDE], _man(40), n_simulations=20_000
    )
    item = {"id": FINASTERIDE, "name": "x"}
    estimate = pg.estimate_item(item, specs[FINASTERIDE], baseline, context)
    # The public path takes 10% and 5% off the ratio first, for publication bias and the
    # grade, and counts the risk of dying in the hair's years.
    assert row["qol_qaly"] == pytest.approx(estimate["general_qol_qaly"], rel=0.04)
    assert row["mort_qaly"] == pytest.approx(
        0.855 * estimate["mortality_qaly"], rel=0.15
    )
    assert row["qol_years"] == estimate["assumptions"]["qol_years"] == 15


def test_the_personal_share_goes_with_the_catalogs_own_ratio(personal, monkeypatch):
    class SimulatedError(Exception):
        pass

    def simulate(intervention, *_, **__):
        raise SimulatedError(intervention)

    monkeypatch.setattr(pg, "simulate_qaly_profile_vectorized", simulate)

    def share(item_id, **changes):
        spec = replace(personal[2][item_id], **changes)
        with pytest.raises(SimulatedError) as raised:
            pg.simulate_structured_qaly(spec, item_id, profile=_man(40))
        entry = pg.apply_spec_to_catalog_entry(CATALOG[item_id], spec)
        carry_over = raised.value.args[0].mortality.carry_over
        assert entry.carry_over() == carry_over
        return carry_over

    assert share(FINASTERIDE) == CATALOG[FINASTERIDE].carry_over() is not None
    assert share(FINASTERIDE, observed_hr=0.9) is None
    # A measured level of vitamin D scales the ratio instead.
    assert share(VITAMIN_D) is None
    assert share(VITAMIN_D, observed_hr=None, log_sd=None) is not None


# ---------------------------------------------------------------------------
# What the public calculator can say about the items that changed
# ---------------------------------------------------------------------------

CHANGED = (
    FINASTERIDE,
    ASPIRIN,
    VITAMIN_D,
    "omega3_clo",
    "omega3_epa_2g",
    "vitamin_k2",
)
REQUEST = {
    "profile": {
        "age": 72,
        "sex": "male",
        "weight_kg": 95.0,
        "height_cm": 175.0,
        "smoker": False,
        "has_diabetes": False,
        "has_hypertension": True,
        "activity_level": "sedentary",
        "sleep_hours_per_night": 6.5,
    },
    "current_stack_ids": ["hiit_2x_week"],
    "n_simulations": 200,
}


def test_the_public_answer_has_no_trace_of_their_values(monkeypatch):
    """Not in a row of their own, and not in another item's."""
    assert {public_recommendation_lane(CATALOG[i]) for i in CHANGED} == {
        "personal_only"
    }
    hidden = {FINASTERIDE, ASPIRIN, VITAMIN_D}
    assert hidden <= set(PUBLIC_GENERIC_EXCLUDED_REASONS)
    before = build_frontier_response(REQUEST)
    assert not {row["id"] for row in before["items"]} & set(CHANGED)
    for item_id in CHANGED:
        entry = replace(
            CATALOG[item_id],
            hr_observed=0.5,
            has_direct_mortality_effect=True,
            qol_annual=0.5,
        )
        monkeypatch.setitem(CATALOG, item_id, entry)
    assert build_frontier_response(REQUEST) == before


@pytest.mark.parametrize("item_id", CHANGED)
def test_a_request_can_not_name_one_as_taken(item_id):
    with pytest.raises(ValueError, match="non-public"):
        build_frontier_response({**REQUEST, "current_stack_ids": [item_id]})
