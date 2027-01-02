"""A mortality effect on vascular deaths only, and fewer non-fatal heart attacks.

All-cause effects and the harm path keep the numbers they had before both.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import optiqal
from optiqal import catalog, combination, lifecycle, simulate, snapshots
from optiqal.analyzer import AnalysisConfig, Decision, evaluate_decisions
from optiqal.catalog import CATALOG, CatalogEntry, simulate_catalog_entry
from optiqal.combination import combine_intervention_effects, simulate_combined_qaly
from optiqal.confounding import ConfoundingPrior
from optiqal.data_build import vascular_death_shares
from optiqal.intervention import (
    AgeBandedIncidence,
    Distribution,
    HarmEffect,
    HeartAttackEffect,
    InteractionRule,
    Intervention,
    MortalityEffect,
    PairedDraws,
)
from optiqal.profile import Profile
from optiqal.simulate import (
    SimulationResult,
    condition_loss_by_year,
    expected_incident_condition_loss,
    population_average_profile,
    simulate_qaly,
    simulate_qaly_profile,
    simulate_qaly_profile_vectorized,
)

PERSON = Profile(
    age=50,
    sex="male",
    bmi_category="normal",
    smoking_status="never",
    has_diabetes=False,
    activity_level="moderate",
)
N = 400


def point(value):
    return Distribution("point", {"value": value})


def item(ratio=0.8, applies_to="vascular", **fields):
    ratio = ratio if not isinstance(ratio, float) else point(ratio)
    return Intervention(
        id="made_up",
        name="Made up",
        category="medical",
        mortality=MortalityEffect(hazard_ratio=ratio, applies_to=applies_to),
        **fields,
    )


def run(intervention, profile=PERSON, **settings_):
    settings_ = {"n_simulations": N, "random_state": 5, **settings_}
    return simulate_qaly_profile_vectorized(
        intervention, profile, return_qaly_gains=True, **settings_
    )


# ---------------------------------------------------------------------------
# The share of deaths that is vascular
# ---------------------------------------------------------------------------


def test_the_shares_are_the_cdc_counts_of_2024():
    shares = {
        sex: {age: round(share, 3) for age, share in own.items()}
        for sex, own in lifecycle.VASCULAR_DEATH_SHARES.items()
    }
    assert shares == {
        "male": {
            30: 0.067,
            40: 0.143,
            50: 0.243,
            60: 0.280,
            70: 0.285,
            80: 0.293,
            90: 0.353,
        },
        "female": {
            30: 0.078,
            40: 0.135,
            50: 0.184,
            60: 0.205,
            70: 0.230,
            80: 0.267,
            90: 0.348,
        },
    }
    vascular_death_shares.validate_committed_snapshot()


@pytest.mark.parametrize("sex", ["male", "female"])
def test_the_share_runs_straight_between_the_middles_of_the_age_groups(sex):
    at = lifecycle.VASCULAR_DEATH_SHARES[sex]

    def share(age):
        return lifecycle.get_vascular_share(age, sex)

    assert share(45) == pytest.approx((at[40] + at[50]) / 2)
    assert share(42.5) == pytest.approx(0.75 * at[40] + 0.25 * at[50])
    assert share(0) == share(30) == at[30]
    assert share(90) == share(99) == at[90]


def report_text(deaths):
    """Table 1 of the report as pdftotext gives it, with other tables around."""
    names = {
        "all_causes": "… All causes . . . . ",
        "heart": "1 Diseases of heart . . . . (I00–I09,I11,I13,I20–I51)",
        "stroke": "5 Cerebrovascular diseases . . (I60–I69)",
    }
    lines = []
    for origins in ("All races, all origins", "White, non-Hispanic"):
        for sex, counts in deaths.items():
            for group, name in vascular_death_shares.AGE_GROUPS.items():
                lines.append(f"          {origins}, {sex}, {name}")
                lines += [
                    f"{label}    {count[group]:,}   12.3    1,456.7"
                    for label, count in ((names[c], counts[c]) for c in names)
                ]
        # Another group of people has other numbers.
        deaths = {
            sex: {c: {g: 7 for g in own} for c, own in counts.items()}
            for sex, counts in deaths.items()
        }
    return "\n".join(lines) + "\n"


def test_the_generator_writes_the_committed_file(tmp_path, monkeypatch):
    committed = lifecycle.load_snapshot("vascular_death_shares")
    source = tmp_path / "report.txt"
    text = report_text(committed.data["deaths_2024"])
    source.write_text(text)
    monkeypatch.setattr(vascular_death_shares, "snapshot_dir", lambda: tmp_path)
    vascular_death_shares.main(["--source", str(source)])
    written = tmp_path / "vascular_death_shares.json"
    assert written.read_bytes() == committed.path.read_bytes()
    source.write_text(text.replace("Cerebrovascular", "Other", 1))
    with pytest.raises(vascular_death_shares.SnapshotError, match="Cerebrovascular"):
        vascular_death_shares.main(["--source", str(source)])


def test_a_changed_count_stops_the_import(tmp_path, monkeypatch):
    path = lifecycle.load_snapshot("vascular_death_shares").path
    changed = json.loads(Path(path).read_text())
    changed["data"]["deaths_2024"]["male"]["heart"]["45-54"] += 1
    (tmp_path / path.name).write_text(json.dumps(changed))
    monkeypatch.setattr(snapshots, "snapshot_dir", lambda: tmp_path)
    with pytest.raises(snapshots.SnapshotError, match="sha256"):
        snapshots.load_snapshot("vascular_death_shares")


def test_heart_attacks_follow_vascular_deaths_as_in_the_ctt_trials():
    """1.33% a year against 1.47% of vascular deaths, at every rate."""
    at = np.array([0.0, 0.001, 0.003, 0.010, 0.058, 0.2])
    rates = lifecycle.nonfatal_heart_attack_rate(at)
    np.testing.assert_allclose(rates, at * 1.33 / 1.47)
    # The five risk groups by themselves, in % a year: heart attacks and deaths.
    groups = [(0.17, 0.20), (0.67, 0.59), (1.12, 1.23), (1.77, 1.92), (3.27, 3.69)]
    ratios = [attacks / deaths for attacks, deaths in groups]
    assert min(ratios) < lifecycle.NONFATAL_ATTACKS_PER_VASCULAR_DEATH < max(ratios)


# ---------------------------------------------------------------------------
# An all-cause effect stays as it was, to the last bit
# ---------------------------------------------------------------------------


def old_policy_gains(base_qx, policy_hr, exposure, fraction, quality, discount, base):
    """``_simulate_reversible_policy`` as it was before vascular ratios."""
    effect_curve = exposure * fraction
    excess = (policy_hr - 1.0)[:, None]
    policy_multiplier = 1.0 + effect_curve[None, :] * excess
    policy_qx = np.clip(base_qx[None, :] * policy_multiplier, 0.0, 0.99)
    survival = np.cumprod(1 - policy_qx, axis=1)
    survival = np.concatenate(
        [np.ones((survival.shape[0], 1)), survival[:, :-1]], axis=1
    )
    return np.sum(survival * quality * discount[None, :], axis=1) - base


def old_engine(ratio, profile, multiplier, hazard, years, seed, n=N):
    """The gains of a lognormal all-cause ratio, as the engine worked them out."""
    quality_rng, hr_rng, causal_rng, _ = simulate._spawn_generators(seed, 4)
    ages = profile.age + np.arange(100 - profile.age)
    base_qx = lifecycle.annual_death_rates(
        profile.age,
        profile.sex,
        profile,
        hazard,
    ).total
    base_quality = np.array([lifecycle.get_quality_weight(int(a)) for a in ages])
    offsets = quality_rng.normal(0, lifecycle.QUALITY_WEIGHT_STD, n)
    quality = np.clip(base_quality[None, :] + offsets[:, None], 0.1, 1.0)
    discount = (1 / (1 + 0.03)) ** np.arange(len(ages))
    causal = ConfoundingPrior(2.0, 3.0).sample(n, causal_rng)
    ratios = np.exp(causal * np.log(ratio.sample(n, hr_rng)))
    if multiplier != 1.0:
        ratios = np.clip(ratios * multiplier, 1e-6, None)
    alive = np.cumprod(1 - base_qx)
    alive = np.concatenate([[1.0], alive[:-1]])
    base = np.sum(alive[None, :] * quality * discount[None, :], axis=1)
    curve = simulate.active_years_curve(len(ages), years)
    return old_policy_gains(
        base_qx, ratios, curve, np.ones(len(ages)), quality, discount, base
    )


@pytest.mark.parametrize("multiplier", [1.0, 0.96])
@pytest.mark.parametrize("years", [None, 7.5])
@pytest.mark.parametrize("declared", [{}, {"applies_to": "all_cause"}])
def test_an_all_cause_effect_gives_what_it_gave_before(multiplier, years, declared):
    profile = replace(PERSON, bmi_category="obese", smoking_status="former")
    ratio = Distribution("lognormal", {"hr": 0.88, "log_sd": 0.1})
    intervention = Intervention(
        id="made_up",
        name="Made up",
        category="medical",
        mortality=MortalityEffect(hazard_ratio=ratio, **declared),
        confounding_prior=ConfoundingPrior(2.0, 3.0),
    )
    result, draws = run(
        intervention,
        profile,
        global_intervention_hr_multiplier=multiplier,
        baseline_hazard_multiplier=1.1,
        active_years=years,
    )
    before = old_engine(ratio, profile, multiplier, 1.1, years, 5)
    np.testing.assert_array_equal(draws.net(), before)
    assert result.mean == float(np.mean(before))
    assert result.expected_heart_attack_qalys == 0.0
    assert result.posterior_hr_mean is not None


def test_a_vascular_ratio_of_one_gives_exactly_nothing():
    for ratio in (1.0, PairedDraws(np.ones(N))):
        effect = HeartAttackEffect(point(1.0), point(1.0), point(0.1))
        result, draws = run(item(ratio, heart_attacks=effect))
        assert not draws.net().any()
        assert result.mean == result.continuation_adjusted_mean == 0.0
        assert result.one_year_mean == result.expected_heart_attack_qalys == 0.0
        assert result.prob_positive == result.prob_negative == 0.0


@pytest.mark.parametrize("multiplier", [1.0, 0.95])
@pytest.mark.parametrize("ratio", [0.7, 1.3])
def test_a_share_of_one_at_every_age_is_the_all_cause_case(
    monkeypatch, multiplier, ratio
):
    monkeypatch.setattr(lifecycle, "get_vascular_share", lambda age, sex: 1.0)
    ratio = Distribution("lognormal", {"hr": ratio, "log_sd": 0.2})
    fields = {
        "global_intervention_hr_multiplier": multiplier,
        "annual_persistence": 0.9,
        "active_years": 12.25,
    }
    prior = ConfoundingPrior(2.0, 3.0)
    vascular, vascular_draws = run(item(ratio, confounding_prior=prior), **fields)
    every, every_draws = run(
        item(ratio, "all_cause", confounding_prior=prior), **fields
    )
    np.testing.assert_allclose(
        vascular_draws.net(), every_draws.net(), rtol=0, atol=1e-12
    )
    for name in ("continuation_adjusted_mean", "one_year_mean", "life_years_gained"):
        assert getattr(vascular, name) == pytest.approx(getattr(every, name), abs=1e-12)


def test_a_vascular_ratio_changes_only_the_vascular_part_of_each_year():
    """By hand, for one life and one ratio, with a better-sleep multiplier beside it."""
    ratio, sleep, years = 0.6, 0.9, 3
    person = population_average_profile(97, "female")
    _, draws = run(item(ratio), person, global_intervention_hr_multiplier=sleep)
    quality = simulate._quality_draws(
        np.array([lifecycle.get_quality_weight(age) for age in (97, 98, 99)]),
        simulate.QUALITY_WEIGHT_STD,
        N,
        simulate._spawn_generators(5, 1)[0],
    )
    gain, with_item, without = np.zeros(N), 1.0, 1.0
    for year in range(years):
        age = 97 + year
        gain += (with_item - without) * quality[:, year] / 1.03**year
        rate = lifecycle.get_mortality_rate(age, "female")
        share = lifecycle.get_vascular_share(age, "female")
        without *= 1 - rate
        with_item *= 1 - rate * sleep * ((1 - share) + share * ratio)
    np.testing.assert_allclose(draws.net(), gain, rtol=0, atol=1e-14)


def split(ratio, applies_to="vascular", sleep=1.0, timing=None, age=50, **fields):
    effect = item(ratio, applies_to)
    if timing:
        effect = replace(effect, mortality=replace(effect.mortality, **timing))
    person = population_average_profile(age, "male")
    result, _ = run(effect, person, global_intervention_hr_multiplier=sleep, **fields)
    return (
        result.cvd_contribution,
        result.cancer_contribution,
        result.other_contribution,
    )


def split_by_hand(ratio, sleep, effect_by_year, age=50, person=None):
    """The deaths that each of the two ratios changes, year by year."""
    vascular = other = 0.0
    alive = 1.0
    rates = lifecycle.annual_death_rates(age, "male", person)
    for year, effect in enumerate(effect_by_year):
        rate, share = rates.total[year], rates.vascular_share[year]
        asked = effect * (share * ratio * sleep + (1 - share) * sleep - 1)
        # Survival stops at 99% a year. What is over that changes no deaths.
        done = min(1.0, (0.99 / rate - 1) / asked) if asked > 0 else 1.0
        vascular += alive * rate * effect * done * share * abs(1 - ratio * sleep)
        other += alive * rate * effect * done * (1 - share) * abs(1 - sleep)
        alive *= 1 - rate
    return vascular / (vascular + other), 0.0, other / (vascular + other)


HIGHEST_RISK = {
    "bmi_category": "severely_obese",
    "smoking_status": "current",
    "activity_level": "sedentary",
    "has_diabetes": True,
    "has_vascular_disease": True,
    "has_hypertension": True,
    "systolic_bp": 175,
    "egfr": 30,
    "non_hdl": 180,
}


def split_at_the_highest_risk(ratio, sleep=1.0, age=96, **fields):
    person = replace(population_average_profile(age, "male"), **HIGHEST_RISK)
    result, _ = run(
        item(ratio), person, global_intervention_hr_multiplier=sleep, **fields
    )
    return (
        result.cvd_contribution,
        result.cancer_contribution,
        result.other_contribution,
    )


def test_a_death_rate_at_its_limit_has_no_parts():
    """At 96 a person with these risks is over the limit already."""
    assert split_at_the_highest_risk(1.3, active_years=1.0) == (0.0, 0.0, 0.0)
    assert split_at_the_highest_risk(1.3, sleep=1.1) == (0.0, 0.0, 0.0)
    # A fall starts from the limit, and is a change.
    assert split_at_the_highest_risk(0.7) == (1.0, 0.0, 0.0)


def test_a_year_that_reaches_the_limit_counts_by_what_it_changed():
    """From 80 on: first a full rise, then the rest of the way to 99%, then nothing."""
    person = replace(population_average_profile(80, "male"), **HIGHEST_RISK)
    own = lifecycle.annual_death_rates(80, "male", person)
    rates = own.total
    risen = [
        rate * (1.4 * (1 + 0.5 * own.vascular_share[year]))
        for year, rate in enumerate(rates)
    ]
    assert risen[0] < 0.99 == rates[-1]
    assert any(rate < 0.99 < after for rate, after in zip(rates, risen))
    expected = split_by_hand(1.5, 1.4, [1.0] * 20, 80, person)
    assert split_at_the_highest_risk(1.5, 1.4, age=80) == pytest.approx(
        expected, abs=1e-12
    )


@pytest.mark.parametrize("sleep", [0.95, 1.1])
@pytest.mark.parametrize(
    "fields, effect_by_year",
    [
        ({}, [1.0] * 50),
        # Only the years with the item count, and a last year counts by its part.
        ({"active_years": 1.0}, [1.0]),
        ({"active_years": 2.5}, [1.0, 1.0, 0.5]),
        # And only from when the effect starts.
        (
            {"active_years": 20.0, "timing": {"onset_delay": 5.0}},
            [0.0] * 5 + [1.0] * 15,
        ),
    ],
)
def test_the_reported_parts_are_those_of_the_survival_curve(
    fields, effect_by_year, sleep
):
    """A vascular ratio of 0.8 beside a ratio for all deaths, by hand."""
    # At the ratio of 1.1 one part falls and the other rises. Each counts by its size.
    expected = split_by_hand(0.8, sleep, effect_by_year)
    assert split(0.8, sleep=sleep, **fields) == pytest.approx(expected)


def test_the_reported_parts_are_nothing_when_nothing_changes():
    # One year at 40, where 14% of deaths are vascular: 0.143 x 0.24 against 0.857 x 0.05.
    first_year = split(0.8, sleep=0.95, age=40, active_years=1.0)
    assert first_year[0] == pytest.approx(0.445, abs=1e-3)
    # Nobody is followed past 100.
    assert split(0.8, sleep=0.95, age=100) == (0.0, 0.0, 0.0)
    # More vascular deaths and no others: all of the change is vascular.
    assert split(1.3) == (1.0, 0.0, 0.0)
    assert split(1.0) == (0.0, 0.0, 0.0)
    assert split(0.8, sleep=0.95, active_years=0.0) == (0.0, 0.0, 0.0)
    # A declared ratio of 1 is the same as draws that are all 1.
    ones = PairedDraws(np.ones(N))
    assert split(1.0, sleep=0.95) == pytest.approx(split(ones, sleep=0.95))
    assert split(1.0, sleep=0.95)[0] == pytest.approx(
        split_by_hand(1.0, 0.95, [1.0] * 50)[0]
    )
    # An all-cause ratio keeps the split it had.
    assert sum(split(0.8, "all_cause")) == pytest.approx(1.0)
    assert min(split(0.8, "all_cause")) > 0


# ---------------------------------------------------------------------------
# Whoever reads a hazard ratio honours a vascular one, or stops
# ---------------------------------------------------------------------------


def test_every_simulate_function_honours_a_vascular_ratio():
    prior = {"confounding_prior": None}
    vascular, every = item(0.7, **prior), item(0.7, "all_cause", **prior)
    values = {
        "simulate_qaly": lambda what: simulate_qaly(
            what, 50, "male", N, random_state=5
        ),
        "simulate_qaly_profile": lambda what: simulate_qaly_profile(
            what, PERSON, N, random_state=5
        ),
        "simulate_combined_qaly": lambda what: simulate_combined_qaly(
            [what], PERSON, N, random_state=5
        ),
    }
    unknown = population_average_profile(50, "male")
    for name, value in values.items():
        person = unknown if name == "simulate_qaly" else PERSON
        assert value(vascular).mean == run(vascular, person)[0].mean, name
        assert 0 < value(vascular).mean < 0.5 * value(every).mean, name
        assert value(vascular).posterior_hr_mean is None, name
        assert value(vascular).cvd_contribution == 1.0, name
    # A new one has to be added above, or to a test that it stops.
    public = {
        name
        for module in (optiqal, simulate, combination, catalog)
        for name in vars(module)
        if name.startswith("simulate_")
    }
    entry_points = {"simulate_qaly_profile_vectorized", "simulate_catalog"}
    assert public == {*values, *entry_points, "simulate_catalog_entry"}


@pytest.mark.parametrize(
    "effect",
    [
        item(0.7),
        item(
            0.7,
            "all_cause",
            heart_attacks=HeartAttackEffect(point(0.7), point(0.7), point(0.1)),
        ),
    ],
    ids=["vascular deaths", "heart attacks"],
)
def test_code_that_knows_only_all_cause_ratios_stops(effect):
    other = replace(item(0.9, "all_cause"), id="other")
    readers = [
        lambda: combine_intervention_effects([other, effect]),
        lambda: simulate_combined_qaly([other, effect], PERSON, N),
        lambda: effect.to_pathway_hrs(),
        lambda: simulate_catalog_entry(
            CATALOG["statin_5mg"], PERSON, n_simulations=N, intervention=effect
        ),
    ]
    for reader in readers:
        with pytest.raises(ValueError, match="only effects on all-cause mortality"):
            reader()


def test_the_catalog_has_only_all_cause_ratios():
    for entry in CATALOG.values():
        entry.to_intervention(profile=PERSON).require_all_cause("a test")


def test_the_decision_analyzer_stops_at_a_vascular_ratio(monkeypatch):
    """It reads the ratio of an entry as one for all deaths."""
    entry = CATALOG["statin_5mg"]
    config = AnalysisConfig(profile=PERSON, n_simulations=N)
    decisions = [Decision("add", entry.id, "ADD", override_hr=0.9)]
    assert evaluate_decisions(decisions, config)
    monkeypatch.setattr(
        type(entry), "to_intervention", lambda self, *args, **settings_: item(0.7)
    )
    with pytest.raises(ValueError, match="a decision .*only effects on all-cause"):
        evaluate_decisions(decisions, config)


def test_a_ratio_needs_a_known_reach():
    with pytest.raises(ValueError, match="all_cause or vascular"):
        MortalityEffect(point(0.9), applies_to="cardiac")
    text = """
id: made_up
name: Made up
category: medical
mortality:
  applies_to: vascular
  hazard_ratio: {type: point, value: 0.7}
"""
    assert Intervention.from_yaml_string(text).mortality.applies_to == "vascular"
    plain = text.replace("  applies_to: vascular\n", "")
    assert Intervention.from_yaml_string(plain).mortality.applies_to == "all_cause"


@pytest.mark.parametrize(
    "kind, last_old_one, new",
    [
        (Intervention, "heart_attacks", ["taken_years"]),
        (HarmEffect, "incidence_multiplier", ["charged_years"]),
        (InteractionRule, "guess", ["charged_years"]),
        (MortalityEffect, "applies_to", ["carry_over", "group"]),
        (SimulationResult, "expected_heart_attack_qalys", []),
        (
            CatalogEntry,
            "public_display_category_override",
            [
                "deaths_study",
                "study_of_others",
                "stops_after_qol_years",
                "deaths_group",
            ],
        ),
    ],
)
def test_new_fields_come_after_the_old_ones(kind, last_old_one, new):
    """Else a call by position would put an old value under a new name."""
    names = [field.name for field in fields(kind)]
    assert names[names.index(last_old_one) + 1 :] == new


def test_a_call_by_position_means_what_it_meant():
    harm = HarmEffect(id="made_up", annual_qaly_loss=point(0.1))
    by_position = Intervention("x", "X", "medical", None, [], [], None, [harm])
    assert by_position.harm_model == [harm]


def test_paired_draws_are_not_resampled():
    given = np.array([0.7, 0.9])
    draws = PairedDraws(given)
    # Later changes to the array that it was made from make no difference to it.
    given[0] = 5.0
    with pytest.raises(ValueError, match="read-only"):
        draws.sample(2)[0] = 5.0
    np.testing.assert_array_equal(
        draws.sample(2, np.random.default_rng(1)), draws.draws, strict=True
    )
    # Nor does another shape or type of a sample.
    sample = draws.sample(2)
    sample.shape, sample.dtype = (1, 2), np.int64
    draws.draws.dtype = np.int64
    assert isinstance(draws.sample(2).base, bytes)
    np.testing.assert_array_equal(draws.sample(2), [0.7, 0.9], strict=True)
    assert draws.mean == pytest.approx(0.8)
    with pytest.raises(ValueError, match="2 paired draws can't give 3"):
        draws.sample(3)


# ---------------------------------------------------------------------------
# Conditions that an item makes rarer
# ---------------------------------------------------------------------------


def old_condition_loss(survival, exposure, discount, incidence, risk, loss):
    """``expected_incident_condition_loss`` as it was before the form by year."""
    survival = np.atleast_2d(np.asarray(survival, dtype=float))
    exposure = np.atleast_2d(np.asarray(exposure, dtype=float))
    discount = np.asarray(discount, dtype=float)[None, :]
    incidence = np.clip(np.asarray(incidence, dtype=float), 0.0, 1.0)[None, :]
    risk = np.asarray(risk, dtype=float).reshape(-1, 1)
    loss = np.clip(np.asarray(loss, dtype=float), 0.0, None).reshape(-1)
    excess_hazard = np.clip(exposure, 0.0, 1.0) * np.clip(
        incidence * (risk - 1.0), 0.0, None
    )
    free_without = np.cumprod(1.0 - incidence, axis=1)
    free_with = np.cumprod(1.0 - np.clip(incidence + excess_hazard, 0.0, 1.0), axis=1)
    excess_prevalence = np.clip(free_without - free_with, 0.0, None)
    n_draws = max(survival.shape[0], excess_prevalence.shape[0], loss.shape[0])
    excess_prevalence = np.broadcast_to(excess_prevalence, (n_draws, survival.shape[1]))
    return loss * np.sum(discount * survival * excess_prevalence, axis=1)


@st.composite
def conditions(draw, risks):
    n_years = draw(st.integers(1, 12))
    n_draws = draw(st.integers(1, 5))
    parts = st.floats(0, 1)

    def row(values):
        return np.array(draw(st.lists(values, min_size=n_years, max_size=n_years)))

    survival = np.cumprod(1 - 0.2 * row(parts))
    many = st.lists(risks, min_size=n_draws, max_size=n_draws)
    return (
        survival,
        row(parts),
        0.97 ** np.arange(n_years),
        row(parts),
        np.array(draw(many)),
        draw(st.floats(-0.1, 1)),
    )


@settings(max_examples=150, deadline=None)
@given(conditions(st.floats(0, 5)))
def test_the_harm_path_gives_the_same_bits_as_before(case):
    now = expected_incident_condition_loss(*case)
    np.testing.assert_array_equal(now, old_condition_loss(*case))
    assert (now >= 0).all()


@settings(max_examples=150, deadline=None)
@given(conditions(st.floats(0, 5)), st.data())
def test_the_harm_path_reads_every_shape_as_before(case, data):
    """Risks in a row or a table count one by one, and never by year."""
    survival, exposure, discount, incidence, risk, loss = case
    shape = data.draw(
        st.sampled_from([(1, -1), (-1, 1), (-1,), (1, 1, -1)]), label="shape"
    )
    # Survival, exposure and loss can have a row per simulation.
    if data.draw(st.booleans(), label="rows"):
        rows = np.linspace(1.0, 0.7, len(risk))
        survival, loss = survival * rows[:, None], loss * rows
        exposure = np.tile(exposure, (len(risk), 1))
    case = survival, exposure, discount, incidence, risk.reshape(shape), loss
    now = expected_incident_condition_loss(*case)
    np.testing.assert_array_equal(now, old_condition_loss(*case))
    assert now.shape == risk.shape


def by_year(case, *, signed):
    """The form by year, with the incidence in one row and each risk in a column."""
    survival, exposure, discount, incidence, risk, loss = case
    return condition_loss_by_year(
        survival,
        exposure,
        discount,
        incidence[None, :],
        risk[:, None],
        loss,
        signed=signed,
    )


@settings(max_examples=150, deadline=None)
@given(conditions(st.floats(0, 5)))
def test_the_form_by_year_agrees_with_the_harm_path_on_harms(case):
    harms = expected_incident_condition_loss(*case)
    np.testing.assert_array_equal(by_year(case, signed=False), harms)
    signed, above_one = by_year(case, signed=True), case[4] >= 1
    np.testing.assert_allclose(signed[above_one], harms[above_one], atol=1e-14)


@settings(max_examples=150, deadline=None)
@given(conditions(st.floats(0, 0.999)))
def test_a_ratio_below_one_is_a_gain_in_the_signed_form(case):
    survival, exposure, _, incidence, _, loss = case
    signed = by_year(case, signed=True)
    assert (signed <= 1e-15).all()
    assert not expected_incident_condition_loss(*case).any()
    if min(survival[0], exposure[0], incidence[0], loss) > 0.01:
        assert (signed < 0).all()


def test_risks_and_incidences_can_have_a_row_per_draw():
    survival, discount = np.linspace(1, 0.8, 6), 0.97 ** np.arange(6)
    exposure, incidence = np.ones(6), np.linspace(0.01, 0.02, 6)
    risks = np.array([0.6, 1.4])
    case = survival, exposure, discount, incidence, risks, 0.1
    np.testing.assert_array_equal(
        condition_loss_by_year(
            survival,
            exposure,
            discount,
            incidence[None, :],
            np.tile(risks[:, None], 6),
            0.1,
            signed=True,
        ),
        by_year(case, signed=True),
    )
    rows = condition_loss_by_year(
        survival,
        exposure,
        discount,
        incidence * np.array([[1.0], [2.0]]),
        np.array([[1.4]]),
        0.1,
        signed=False,
    )
    singles = [
        expected_incident_condition_loss(
            survival, exposure, discount, incidence * times, 1.4, 0.1
        )[0]
        for times in (1.0, 2.0)
    ]
    np.testing.assert_allclose(rows, singles, atol=1e-16)
    # A row of risks could stand for years or for simulations, so it has to say which.
    with pytest.raises(ValueError, match="must be tables"):
        condition_loss_by_year(*case, signed=True)


def test_heart_attacks_take_the_ratio_for_the_risk_of_the_year():
    """A 40-year-old crosses the limit later, so both ratios have a part."""
    person = population_average_profile(40, "male")
    rates = lifecycle.annual_death_rates(40, "male")
    low = np.array(simulate.vascular_years(rates).low_risk)
    assert low[0] and not low[-1] and (np.diff(low.astype(int)) <= 0).all()

    def gain(low_ratio, higher_ratio, **fields):
        effect = HeartAttackEffect(point(low_ratio), point(higher_ratio), point(0.1))
        result, draws = run(item(1.0, heart_attacks=effect), person, **fields)
        assert draws.net() == pytest.approx(result.expected_heart_attack_qalys)
        return result.expected_heart_attack_qalys

    assert gain(0.7, 1.0) > 0 > gain(1.3, 1.0)
    assert gain(1.0, 0.7) > 0
    # Until the limit, only the first ratio is there.
    until = float(np.argmin(low))
    assert gain(1.0, 0.7, active_years=until) == 0.0
    assert gain(0.7, 1.0, active_years=until) == pytest.approx(
        gain(0.7, 1.0), abs=1e-15
    )


def test_the_uncertainty_of_an_incidence_multiplies_it():
    rate = ((18, 0.006),)
    harm = HarmEffect(
        id="made_up_condition",
        baseline_incidence=AgeBandedIncidence(male=rate, female=rate, source="none"),
        relative_risk=point(1.1),
        chronic_annual_qaly_loss=point(0.05),
    )
    plain = run(item(1.0, harm_model=[harm]))[1].net()
    doubled = replace(harm, incidence_multiplier=point(2.0))
    double_rate = ((18, 0.012),)
    twice = AgeBandedIncidence(male=double_rate, female=double_rate, source="none")
    np.testing.assert_allclose(
        run(item(1.0, harm_model=[doubled]))[1].net(),
        run(item(1.0, harm_model=[replace(harm, baseline_incidence=twice)]))[1].net(),
        atol=1e-16,
    )
    assert (run(item(1.0, harm_model=[doubled]))[1].net() < plain).all()
    with pytest.raises(ValueError, match="needs an incident-condition harm"):
        HarmEffect(id="x", incidence_multiplier=point(1.0))
