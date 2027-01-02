"""Keep each use of the life table exact, including where the baselines differ."""

import ast
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from population_reference import reference, table_rate

from optiqal import cardiometabolic as cm
from optiqal import lifecycle, simulate, sleep_overlap, stack_interactions, web_api
from optiqal.intervention import Intervention
from optiqal.profile import Profile

PERSON = Profile(
    age=45,
    sex="female",
    bmi_category="obese",
    smoking_status="current",
    activity_level="sedentary",
    has_diabetes=True,
    has_hypertension=True,
)
SLEEP = 1.07643
ROOT = Path(__file__).resolve().parents[2]


def check_rates(rates, age, sex, profile, sleep=1.0, last_age=99):
    ages = range(age, last_age + 1)
    assert np.array_equal(rates.ages, list(ages))
    if profile is None:
        total = np.array([min(0.99, table_rate(a, sex) * sleep) for a in ages])
        vascular = total * np.array(
            [lifecycle.get_vascular_share(a, sex) for a in ages]
        )
        other = total - vascular
    else:
        (vascular, other), _ = reference(profile, max(sleep, 0.0), last_age)
    np.testing.assert_allclose(rates.vascular, vascular, rtol=1e-12)
    np.testing.assert_allclose(rates.other, other, rtol=1e-12)
    np.testing.assert_allclose(rates.total, vascular + other, rtol=1e-12)
    np.testing.assert_allclose(
        rates.vascular, rates.total * rates.vascular_share, rtol=1e-12
    )


@pytest.mark.parametrize(
    "age,sleep", [(25, SLEEP), (45, SLEEP), (95, 0.4), (65, -0.5), (100, 1.0)]
)
def test_rates_by_cause(age, sleep):
    p = replace(PERSON, age=age)
    rates = lifecycle.annual_death_rates(age, p.sex, p, sleep)
    if age < 100:
        check_rates(rates, age, p.sex, p, sleep)
    else:
        assert rates.total.size == 0


@pytest.fixture
def seen(monkeypatch):
    """Read the rates before survival, discounting or rounding can hide a difference."""
    original = lifecycle.annual_death_rates
    calls = []

    def record(*args, **kwargs):
        rates = original(*args, **kwargs)
        calls.append(rates)
        return rates

    for module in (lifecycle, simulate, cm, sleep_overlap, stack_interactions, web_api):
        monkeypatch.setattr(module, "annual_death_rates", record)
    return calls


def test_unadjusted_simulation_and_precomputed_tables(seen, monkeypatch):
    item = Intervention(id="example", name="Example", category="medical")
    simulate.simulate_qaly(item, 55, "male", n_simulations=2, random_state=1)
    # The script adds its own import path. Keep that change local to this test.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    script = runpy.run_path(str(ROOT / "scripts/precompute_baselines.py"))
    script["calculate_life_expectancy"](55, "male", max_age=88)
    script["calculate_remaining_qalys"](55, "male", max_age=88)
    simulation, life, qalys = seen
    check_rates(simulation, 55, "male", None)
    check_rates(life, 55, "male", None, last_age=87)
    check_rates(qalys, 55, "male", None, last_age=87)
    # The committed file is what the script gives today.
    committed = json.loads(
        (ROOT / "python" / "optiqal" / "data" / "baselines.json").read_text()
    )
    assert json.loads(json.dumps(script["precompute_baselines"]())) == committed


def test_sleep_overlap_counts_sleep_but_interaction_penalties_do_not(seen):
    qx, _, _ = sleep_overlap._mortality_arrays(PERSON, SLEEP, 0.03)
    (sleep_rates,) = seen
    check_rates(sleep_rates, 45, "female", PERSON, SLEEP)
    assert np.array_equal(qx, sleep_rates.total)

    alive = stack_interactions._baseline_survival(PERSON)
    _, interaction_rates = seen
    check_rates(interaction_rates, 45, "female", PERSON)
    assert np.array_equal(
        alive, np.r_[1.0, np.cumprod(1 - interaction_rates.total)[:-1]]
    )


def test_combined_ratio_counts_sleep_until_its_own_horizon(seen):
    simulate.mortality_qaly_for_combined_hr(
        PERSON, 0.9, baseline_hazard_multiplier=SLEEP, max_age=103
    )
    (rates,) = seen
    check_rates(rates, 45, "female", PERSON, SLEEP, last_age=102)


def test_lifecycle_uses_the_supplied_ratio_and_stops_early(seen):
    model = lifecycle.LifecycleModel(
        80, "male", baseline_mortality_multiplier=4.8, max_age=112
    )
    result = model.calculate(lifecycle.PathwayHRs(1.0, 1.0, 1.0))
    (rates,) = seen
    check_rates(rates, 80, "male", None, 4.8, last_age=111)
    alive = 1.0
    qalys = 0.0
    for year, rate in enumerate(rates.total):
        qalys += alive * lifecycle.get_quality_weight(80 + year) * (1 / 1.03**year)
        alive *= 1 - rate
        if alive < 0.001:
            break
    assert year + 1 < len(rates.total)
    assert result.baseline_qalys == result.intervention_qalys == qalys


def test_the_web_uses_the_same_ratio_and_average_for_each_sex(seen, monkeypatch):
    monkeypatch.setattr(web_api, "sleep_baseline_mortality_multiplier", lambda _: SLEEP)
    web_api.build_baseline_response(
        {
            "profile": {
                "age": 45,
                "sex": "other",
                "weight_kg": 94,
                "height_cm": 170,
                "smoker": True,
                "activity_level": "sedentary",
                "has_diabetes": True,
                "has_hypertension": True,
                "sleep_hours_per_night": 5.5,
            }
        }
    )
    male, female = (rates for rates in seen if len(rates.ages) > 1)
    check_rates(
        male,
        45,
        "male",
        replace(PERSON, sex="male", has_vascular_disease=False),
        SLEEP,
        last_age=110,
    )
    check_rates(
        female,
        45,
        "female",
        replace(PERSON, has_vascular_disease=False),
        SLEEP,
        last_age=110,
    )


def test_item_and_stack_use_the_same_rates_for_deaths_and_attacks(seen):
    member = cm.Member("statin_5mg", cm.RISK_FACTOR_EFFECTS["statin_5mg"], 10)
    plan = cm.RiskFactorPlan(member.effect, cm.RiskFactorPerson(140.0, PERSON))
    item = Intervention(
        id=member.item_id,
        name="Statin",
        category="medical",
        mortality=plan.mortality(2),
        heart_attacks=plan.heart_attacks(2),
    )
    with (
        patch.object(
            simulate,
            "_simulate_reversible_policy",
            wraps=simulate._simulate_reversible_policy,
        ) as policy,
        patch.object(
            simulate, "_heart_attack_gains", wraps=simulate._heart_attack_gains
        ) as attacks,
    ):
        simulate.simulate_qaly_profile_vectorized(
            item,
            PERSON,
            n_simulations=2,
            random_state=cm.RISK_FACTOR_SEED,
            active_years=member.years,
            baseline_hazard_multiplier=SLEEP,
            apply_intervention_modifier=False,
        )
    (rates,) = seen
    check_rates(rates, 45, "female", PERSON, SLEEP)
    ratios = np.exp(np.log(item.mortality.hazard_ratio.draws))
    expected = 1 + rates.vascular_share * (ratios[:, None] - 1)
    assert policy.called
    for call in policy.call_args_list:
        total, applied = call.args[:2]
        assert np.array_equal(total, rates.total)
        assert np.array_equal(applied, expected)

    setting = cm.RiskSetting(140.0, PERSON, SLEEP, 0.03, 2)
    with patch.object(cm, "_risk_bytes", wraps=cm._risk_bytes) as cache:
        cm.risk_draws([member], setting)
    _, stacked = seen
    check_rates(stacked, 45, "female", PERSON, SLEEP)
    life = cache.call_args.args[2]
    assert attacks.call_args.args[0] == life
    assert np.array_equal(life.death_rates, rates.total)
    assert np.array_equal(life.vascular_shares, rates.vascular_share)
    assert np.array_equal(life.heart_attack_rates, rates.vascular * (1.33 / 1.47))
    assert np.array_equal(life.low_risk, rates.vascular <= 0.003)


def test_only_annual_death_rates_uses_the_life_table_and_vascular_share():
    """A new caller of either lookup would bypass a person's future cause split."""
    lookups = {"get_mortality_rate", "get_vascular_share"}
    names = lookups | {"CDC_LIFE_TABLE", "VASCULAR_DEATH_SHARES"}
    violations = []
    folders = ("python/optiqal", "python/scripts", "scripts")
    for path in (p for folder in folders for p in (ROOT / folder).rglob("*.py")):
        source = path.read_text()
        if not any(name in source for name in names):
            continue
        tree = ast.parse(source)
        if path == Path(lifecycle.__file__):
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in lookups | {
                    "annual_death_rates"
                }:
                    node.body = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.alias) and node.asname:
                name = node.name
            else:
                continue
            if name in names:
                violations.append((path.relative_to(ROOT), node.lineno, name))
    assert not violations


def test_known_lipid_treatment_alone_changes_the_starting_rate():
    from optiqal.profile import KnownLipidTreatment

    for kind, expected in ((Profile, 443.28), (KnownLipidTreatment, 488.33)):
        person = kind(65, "male", None, None, None, activity_level=None)
        rates = lifecycle.annual_death_rates(65, "male", person)
        assert rates.vascular[0] * 100000 == pytest.approx(expected, abs=0.01)
