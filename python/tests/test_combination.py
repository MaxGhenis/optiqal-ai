"""Tests for intervention combination module."""

import itertools
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, "python")

from optiqal.catalog import CATALOG
from optiqal.combination import (
    _StackHazard,
    combine_intervention_effects,
    find_optimal_portfolio_with_costs,
    get_overlap_factor,
    rank_interventions_by_marginal_cost_per_qaly,
    simulate_combined_qaly,
)
from optiqal.confounding import ConfoundingPrior
from optiqal.intervention import Distribution, Intervention, MortalityEffect
from optiqal.profile import Profile


def _point_intervention(id_: str, hr: float) -> Intervention:
    """Minimal intervention carrying a point all-cause mortality HR."""
    return Intervention(
        id=id_,
        name=id_,
        category="lifestyle",
        description="",
        keywords=[],
        mechanisms=[],
        mortality=MortalityEffect(
            hazard_ratio=Distribution(type="point", params={"value": hr})
        ),
    )


def _profile() -> Profile:
    return Profile(
        age=40,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="light",
    )


class TestOverlapFactors:
    """Test overlap factor lookup."""

    def test_known_overlap(self):
        """Walking and exercise have known overlap."""
        overlap = get_overlap_factor("walking_30min_daily", "daily_exercise_moderate")
        assert overlap == 0.4

    def test_symmetric_overlap(self):
        """Overlap should be symmetric."""
        ab = get_overlap_factor("walking_30min_daily", "daily_exercise_moderate")
        ba = get_overlap_factor("daily_exercise_moderate", "walking_30min_daily")
        assert ab == ba

    def test_no_overlap_returns_one(self):
        """Non-overlapping interventions return 1.0."""
        overlap = get_overlap_factor("mediterranean_diet", "meditation_daily")
        assert overlap == 1.0

    def test_diet_supplement_overlap(self):
        """Mediterranean diet and fish oil have overlap."""
        overlap = get_overlap_factor("mediterranean_diet", "fish_oil_supplement")
        assert overlap == 0.5


class TestMarginalCostEffectivenessRanking:
    """Test threshold-free marginal cost-effectiveness ordering."""

    def test_orders_by_lowest_marginal_cost_per_qaly_first(self):
        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={"a": 1.0, "b": 0.5, "c": 0.2},
            annual_costs={"a": 100_000, "b": 10_000, "c": 1_000},
            cost_values={"a": 100_000, "b": 10_000, "c": 1_000},
        )

        assert [step["added_intervention"] for step in ranking] == ["c", "b", "a"]
        assert ranking[0]["marginal_cost_per_qaly"] == pytest.approx(5_000)
        assert ranking[1]["marginal_cost_per_qaly"] == pytest.approx(20_000)
        assert ranking[2]["marginal_cost_per_qaly"] == pytest.approx(100_000)

    def test_shared_product_zero_marginal_cost_moves_second_item_up(self):
        def marginal_cost_value(selected_ids, candidate_id):
            if candidate_id == "b" and "a" in selected_ids:
                return 0.0
            return {"a": 1_000.0, "b": 1_000.0, "c": 30_000.0}[candidate_id]

        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={"a": 0.1, "b": 0.05, "c": 0.2},
            annual_costs={"a": 100, "b": 100, "c": 100},
            cost_values={"a": 1_000, "b": 1_000, "c": 30_000},
            marginal_cost_value_fn=marginal_cost_value,
        )

        assert [step["added_intervention"] for step in ranking] == ["a", "b", "c"]
        assert ranking[1]["marginal_cost_per_qaly"] == pytest.approx(0.0)

    def test_stops_when_remaining_marginal_qaly_is_nonpositive(self):
        def stack_penalty(item_ids):
            return -0.2 if set(item_ids) == {"a", "b"} else 0.0

        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={"a": 0.1, "b": 0.05},
            annual_costs={"a": 100, "b": 100},
            cost_values={"a": 100, "b": 100},
            stack_interaction_penalty_fn=stack_penalty,
        )

        assert [step["added_intervention"] for step in ranking] == ["a"]

    def test_respects_exclusive_groups(self):
        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={"hiit_1": 0.01, "hiit_2": 0.02, "c": 0.005},
            annual_costs={"hiit_1": 0, "hiit_2": 0, "c": 100},
            cost_values={"hiit_1": 0, "hiit_2": 0, "c": 100},
            exclusive_groups={"hiit_1": "hiit", "hiit_2": "hiit"},
        )

        assert [step["added_intervention"] for step in ranking] == ["hiit_2", "c"]

    def test_preselected_state_changes_conditional_ranking(self):
        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={"a": 0.10, "b": 0.06, "c": 0.03},
            annual_costs={"a": 100, "b": 500, "c": 50},
            cost_values={"a": 100, "b": 500, "c": 50},
            preselected=["a"],
        )

        assert [step["added_intervention"] for step in ranking] == ["c", "b"]
        assert ranking[0]["preselected_interventions"] == ["a"]
        assert ranking[0]["selected_interventions"] == ["a", "c"]

    def test_preselected_exclusive_group_blocks_other_members(self):
        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={"traz": 0.02, "dora": 0.03, "mel": 0.01},
            annual_costs={"traz": 100, "dora": 1000, "mel": 20},
            cost_values={"traz": 100, "dora": 1000, "mel": 20},
            preselected=["traz"],
            exclusive_groups={"traz": "insomnia", "dora": "insomnia"},
        )

        assert [step["added_intervention"] for step in ranking] == ["mel"]

    def test_preselected_stack_uses_max_additions_not_total_size(self):
        ranking = rank_interventions_by_marginal_cost_per_qaly(
            single_qalys={
                "base1": 0.01,
                "base2": 0.01,
                "base3": 0.01,
                "a": 0.05,
                "b": 0.02,
            },
            annual_costs={"base1": 10, "base2": 10, "base3": 10, "a": 50, "b": 20},
            cost_values={"base1": 10, "base2": 10, "base3": 10, "a": 50, "b": 20},
            preselected=["base1", "base2", "base3"],
            max_interventions=2,
        )

        assert [step["added_intervention"] for step in ranking] == ["b", "a"]
        assert ranking[-1]["selected_interventions"] == [
            "base1",
            "base2",
            "base3",
            "b",
            "a",
        ]


class TestCostAwarePortfolioWithPreselectedState:
    def test_preselected_stack_uses_max_additions_not_total_size(self):
        portfolio = find_optimal_portfolio_with_costs(
            single_qalys={
                "base1": 0.01,
                "base2": 0.01,
                "base3": 0.01,
                "a": 0.05,
                "b": 0.02,
            },
            annual_costs={"base1": 10, "base2": 10, "base3": 10, "a": 50, "b": 20},
            cost_values={"base1": 10, "base2": 10, "base3": 10, "a": 50, "b": 20},
            wtp=10_000,
            preselected=["base1", "base2", "base3"],
            max_interventions=2,
        )

        assert [step["added_intervention"] for step in portfolio] == ["a", "b"]
        assert portfolio[-1]["selected_interventions"] == [
            "base1",
            "base2",
            "base3",
            "a",
            "b",
        ]


@pytest.mark.parametrize("effect", [0.0, 1e-11, -1e-11])
def test_a_search_adds_an_item_only_for_an_effect_of_its_own(effect):
    """A harm that the stack already covers is charged and given back, which can
    leave 1e-17 QALYs over. That isn't a reason to add a free item."""
    charge, rule = 0.03, 0.01
    inputs = dict(
        single_qalys={"held": 0.3, "covered": effect - charge},
        annual_costs={"held": 0.0, "covered": 0.0},
        preselected=["held"],
        stack_interaction_penalty_fn=lambda ids: (
            -rule + charge if "covered" in ids else -rule
        ),
    )
    for search in (
        find_optimal_portfolio_with_costs,
        rank_interventions_by_marginal_cost_per_qaly,
    ):
        steps = search(**inputs)
        added = [step["added_intervention"] for step in steps]
        assert added == (["covered"] if effect > 0 else [])


class TestPortfolioQalyCeiling:
    """Soft-cap total portfolio QALY via concave saturation."""

    def test_no_ceiling_is_additive(self):
        """Without a ceiling, total_qaly equals the raw additive sum."""
        portfolio = find_optimal_portfolio_with_costs(
            single_qalys={"a": 1.0, "b": 1.0, "c": 1.0},
            annual_costs={"a": 10, "b": 10, "c": 10},
            cost_values={"a": 10, "b": 10, "c": 10},
            wtp=100_000,
            portfolio_qaly_ceiling=None,
        )
        assert portfolio[-1]["total_qaly"] == pytest.approx(3.0, abs=1e-9)
        assert portfolio[-1]["total_raw_qaly"] == pytest.approx(3.0, abs=1e-9)

    def test_ceiling_saturates_total(self):
        """With a ceiling of 2.0, three 1-QALY items saturate below additive total."""
        portfolio = find_optimal_portfolio_with_costs(
            single_qalys={"a": 1.0, "b": 1.0, "c": 1.0},
            annual_costs={"a": 10, "b": 10, "c": 10},
            cost_values={"a": 10, "b": 10, "c": 10},
            wtp=100_000,
            portfolio_qaly_ceiling=2.0,
            stack_loss_fn=lambda ids: 0.0,
        )
        last = portfolio[-1]
        # Saturation: 2 * (1 - exp(-3/2)) ≈ 2 * 0.777 ≈ 1.55
        assert 1.5 < last["total_qaly"] < 1.6
        assert last["total_raw_qaly"] == pytest.approx(3.0, abs=1e-9)

    def test_ceiling_preserves_ordering(self):
        """Ceiling should not change which item is picked first."""
        portfolio = find_optimal_portfolio_with_costs(
            single_qalys={"low": 0.1, "high": 1.0, "mid": 0.5},
            annual_costs={"low": 5, "high": 50, "mid": 25},
            cost_values={"low": 5, "high": 50, "mid": 25},
            wtp=100_000,
            portfolio_qaly_ceiling=1.0,
            stack_loss_fn=lambda ids: 0.0,
        )
        assert portfolio[0]["added_intervention"] == "high"

    def test_ceiling_leaves_losses_whole(self):
        """Only the gains saturate, also for a harm inside an item that gains."""

        def total(harm):
            return find_optimal_portfolio_with_costs(
                single_qalys={"mixed": 1.0 - harm, "last": 0.5},
                annual_costs={"mixed": 0, "last": 0},
                preselected=["mixed"],
                portfolio_qaly_ceiling=1.0,
                stack_loss_fn=lambda ids: harm if "mixed" in ids else 0.0,
            )[-1]["total_qaly"]

        assert total(0.0) == pytest.approx(1.0 - np.exp(-1.5))
        assert total(0.0) - total(0.2) == pytest.approx(0.2)

    def test_a_ceiling_needs_the_losses(self):
        """A net value cannot say how much of it is loss."""
        with pytest.raises(ValueError, match="stack_loss_fn"):
            find_optimal_portfolio_with_costs(
                single_qalys={"mixed": 0.8},
                annual_costs={"mixed": 0},
                portfolio_qaly_ceiling=1.0,
            )

    @pytest.mark.parametrize("fish_oil_first", [False, True])
    def test_overlap_leaves_a_mortality_harm_whole(self, fish_oil_first):
        """Two items that share a mechanism, one of them made up to raise deaths."""

        def item(item_id, hazard_ratio):
            return Intervention(
                id=item_id,
                name=item_id,
                category="diet",
                mortality=MortalityEffect(
                    hazard_ratio=Distribution("point", {"value": hazard_ratio})
                ),
            )

        diet, fish_oil = "mediterranean_diet", "fish_oil_supplement"
        overlap = get_overlap_factor(diet, fish_oil)
        assert overlap < 1.0

        def combined(diet_hr, fish_oil_hr):
            pair = [item(diet, diet_hr), item(fish_oil, fish_oil_hr)]
            return combine_intervention_effects(pair[::-1] if fish_oil_first else pair)

        harmed = combined(1.0, 1.21)
        assert harmed.combined_hr == pytest.approx(1.21)
        assert harmed.overlap_adjustments == {}
        assert combined(0.8, 1.21).combined_hr == pytest.approx(0.8 * 1.21)
        assert combined(0.8, 1.0).combined_hr == pytest.approx(0.8)
        # Between two gains, the weaker one shrinks, whichever comes first.
        assert combined(0.8, 0.9).combined_hr == pytest.approx(0.8 * 0.9**overlap)
        assert combined(0.9, 0.8).combined_hr == pytest.approx(0.8 * 0.9**overlap)

    @pytest.mark.parametrize("apply_overlap", [True, False])
    def test_a_simulated_stack_counts_a_shared_gain_once(self, apply_overlap):
        """The weaker of two that overlap counts for its share, in any order."""
        walking, exercise = "walking_30min_daily", "daily_exercise_moderate"
        kept = get_overlap_factor(walking, exercise) if apply_overlap else 1.0

        def qaly(ids, ratios, **settings):
            pair = [_point_intervention(*member) for member in zip(ids, ratios)]
            return simulate_combined_qaly(
                pair, _profile(), n_simulations=50, random_state=1, **settings
            ).mean

        expected = qaly(("a", "b"), (0.9**kept, 0.8))
        for ids, ratios in (
            ((walking, exercise), (0.9, 0.8)),
            ((exercise, walking), (0.8, 0.9)),
        ):
            assert qaly(ids, ratios, apply_overlap=apply_overlap) == pytest.approx(
                expected
            )

    def test_ceiling_marginal_value_declines(self):
        """Each added item contributes less QALY under saturation."""
        from optiqal.combination import _saturate_total_qaly

        # Starting from 0, adding 1.0 raw adds ~0.63 saturated at ceiling 1.
        delta_first = _saturate_total_qaly(1.0, 1.0) - _saturate_total_qaly(0.0, 1.0)
        # Adding a second raw QALY on top adds much less.
        delta_second = _saturate_total_qaly(2.0, 1.0) - _saturate_total_qaly(1.0, 1.0)
        assert delta_first > delta_second
        # At saturation, marginal contribution is near zero.
        delta_tenth = _saturate_total_qaly(10.0, 1.0) - _saturate_total_qaly(9.0, 1.0)
        assert delta_tenth < 1e-3


def test_portfolio_combines_mortality_multiplicatively_not_additively():
    """Mortality QALYs must combine on the hazard scale (one joint survival
    integration), not by summing per-item QALYs, which double-counts the shared
    baseline survival and overstates a stack's total.
    """
    item_hrs = {"a": 0.7, "b": 0.7}
    item_qol = {"a": 0.0, "b": 0.0}

    # Toy deterministic integrator: monotone and sub-additive in (1 - HR), as a
    # real survival integral is. Joint HR 0.49 < additive (0.7 + 0.7 effect).
    def mort_fn(combined_hr: float) -> float:
        return 10.0 * (1.0 - combined_hr)

    single = {"a": mort_fn(0.7), "b": mort_fn(0.7)}  # 3.0 each; additive sum 6.0

    result = find_optimal_portfolio_with_costs(
        single,
        {"a": 0.0, "b": 0.0},
        wtp=100_000,
        horizon_years=40,
        item_mortality_hrs=item_hrs,
        item_qol_qalys=item_qol,
        mortality_qaly_fn=mort_fn,
    )

    selected = {step["added_intervention"] for step in result}
    assert selected == {"a", "b"}
    final_total = result[-1]["total_base_qaly"]
    assert final_total == pytest.approx(mort_fn(0.7 * 0.7))  # joint HR 0.49 -> 5.1
    assert final_total < single["a"] + single["b"]  # strictly below additive 6.0


class TestCombineInterventionEffects:
    """combine_intervention_effects / simulate_combined_qaly used to crash on
    every real Intervention (they referenced intervention.hazard_ratio_mean and
    .cause_pathways, which do not exist — the HR is on intervention.mortality).
    These guard the corrected attribute access."""

    def test_combine_runs_and_combines_protective_hrs(self):
        ivs = [
            _point_intervention("exercise", 0.85),
            _point_intervention("diet", 0.90),
        ]
        combined = combine_intervention_effects(ivs, _profile())
        # Joint HR is below either single HR but no lower than the 0.10 floor.
        assert combined.combined_hr < 0.85
        assert combined.combined_hr >= 0.10
        assert set(combined.individual_hrs) == {"exercise", "diet"}

    def test_combine_handles_no_mortality_intervention(self):
        ivs = [
            _point_intervention("exercise", 0.85),
            Intervention(
                id="neutral",
                name="neutral",
                category="lifestyle",
                description="",
                keywords=[],
                mechanisms=[],
                mortality=None,
            ),
        ]
        combined = combine_intervention_effects(ivs, _profile())
        # The mortality-free item contributes a neutral 1.0, so the joint HR
        # equals the single protective HR.
        assert combined.individual_hrs["neutral"] == pytest.approx(1.0)
        assert combined.combined_hr == pytest.approx(0.85, abs=1e-6)

    def test_simulate_combined_qaly_runs_end_to_end(self):
        ivs = [
            _point_intervention("exercise", 0.85),
            _point_intervention("diet", 0.90),
        ]
        result = simulate_combined_qaly(ivs, _profile(), n_simulations=200)
        # Two protective interventions should yield a positive expected gain.
        assert result.mean > 0
        assert result.life_years_gained > 0

    def test_single_intervention_matches_standard_sim(self):
        iv = _point_intervention("exercise", 0.85)
        combined = simulate_combined_qaly([iv], _profile(), n_simulations=200)
        assert combined.mean > 0

    def test_combined_qaly_does_not_double_apply_profile_modifier(self):
        """combine_intervention_effects bakes each item's profile effect-
        modifier into combined_hr; simulate_combined_qaly must NOT let
        simulate_qaly_profile re-apply it. Uses category 'exercise' (modifier
        1.20 on a sedentary profile) so the double-application is visible —
        earlier tests used 'lifestyle' (modifier 1.0), where the bug was a
        no-op."""
        from copy import deepcopy

        from optiqal.simulate import simulate_qaly_profile

        prof = Profile(
            age=40,
            sex="male",
            bmi_category="normal",
            smoking_status="never",
            has_diabetes=False,
            has_hypertension=False,
            activity_level="sedentary",
        )
        a = _point_intervention("ex1", 0.85)
        a.category = "exercise"
        b = _point_intervention("ex2", 0.90)
        b.category = "exercise"

        combined = combine_intervention_effects([a, b], prof)

        # Rebuild the same synthetic combined intervention the function uses,
        # then simulate it applying the modifier exactly once vs. twice. Point
        # HRs with no confounding prior plus a shared seed (the engine samples
        # person-level quality offsets) make these deterministic.
        synth = deepcopy(a)
        synth.mortality = MortalityEffect(
            hazard_ratio=Distribution(
                type="point", params={"value": combined.combined_hr}
            )
        )
        once = simulate_qaly_profile(
            synth,
            prof,
            n_simulations=100,
            apply_confounding=False,
            random_state=0,
            apply_intervention_modifier=False,
        )
        twice = simulate_qaly_profile(
            synth,
            prof,
            n_simulations=100,
            apply_confounding=False,
            random_state=0,
            apply_intervention_modifier=True,
        )
        # The exercise modifier is non-unity here, so once != twice.
        assert abs(once.mean - twice.mean) > 1e-4

        result = simulate_combined_qaly([a, b], prof, n_simulations=100, random_state=0)
        # simulate_combined_qaly must match the single-application result.
        assert result.mean == pytest.approx(once.mean, rel=1e-9)


def _with_share(id_: str, hr: float, share: float | None) -> Intervention:
    """A point hazard ratio whose causal share is (almost) exactly ``share``."""
    prior = share and ConfoundingPrior(1e8 * share, 1e8 * (1.0 - share))
    return replace(_point_intervention(id_, hr), confounding_prior=prior)


def _no_mortality(id_: str) -> Intervention:
    return replace(_point_intervention(id_, 1.0), mortality=None)


class TestEveryMemberKeepsItsOwnPrior:
    """The combination used to take the first member's prior for all of them."""

    @staticmethod
    def _mean(members):
        return simulate_combined_qaly(
            members, _profile(), n_simulations=64, random_state=3
        ).mean

    def test_each_part_is_shrunk_by_its_own_prior(self):
        members = [
            _no_mortality("none"),
            _with_share("strength", 0.85, 1 / 6),
            _with_share("statin", 0.80, 0.9),
            _with_share("harm", 1.10, 0.5),
            _with_share("trial", 0.95, None),
        ]
        causal = 0.85 ** (1 / 6) * 0.80**0.9 * 1.10**0.5 * 0.95
        expected = self._mean([_point_intervention("one", causal), _no_mortality("x")])
        for order in itertools.permutations(members):
            assert self._mean(list(order)) == pytest.approx(expected, rel=1e-3)

    def test_offsetting_ratios_with_other_priors_do_not_cancel(self):
        gain, harm = _with_share("a", 0.8, 0.9), _with_share("b", 1 / 0.8, 0.1)
        assert self._mean([gain, harm]) == self._mean([harm, gain]) > 0.0

    def test_members_with_one_prior_have_one_share(self):
        """In every simulation, so that two opposite ratios cancel exactly."""
        prior = ConfoundingPrior(1.2, 6.0)
        gain, harm = (
            replace(_point_intervention(id_, hr), confounding_prior=prior)
            for id_, hr in (("gain", 0.8), ("harm", 1 / 0.8))
        )
        assert self._mean([gain, harm]) == pytest.approx(0.0, abs=1e-12)

    def test_the_share_varies_between_simulations(self):
        prior = ConfoundingPrior(1.2, 6.0)
        member = replace(_point_intervention("a", 0.5), confounding_prior=prior)
        pair = [member, _no_mortality("x")]
        alone, both = (
            simulate_combined_qaly(m, _profile(), n_simulations=20000, random_state=3)
            for m in ([member], pair)
        )
        for one, other in zip(alone.ci95, both.ci95):
            assert other == pytest.approx(one, rel=0.1, abs=0.01)
        assert both.ci95[1] > 2 * both.mean

    def test_members_with_other_priors_have_high_shares_together(self):
        """In the simulations where one share is high, so is the other."""
        low, high = (
            replace(_with_share(item_id, hr, 0.5), confounding_prior=prior)
            for item_id, hr, prior in (
                ("a", 0.8, ConfoundingPrior(2.0, 8.0)),
                ("b", 0.6, ConfoundingPrior(8.0, 2.0)),
            )
        )
        log_hrs = {"a": np.log(0.8), "b": np.log(0.6)}
        first, second, both = (
            np.log(
                _StackHazard(members, [(None, log_hrs)]).sample(
                    500, np.random.default_rng(3)
                )
            )
            for members in ([low], [high], [high, low])
        )
        assert (np.argsort(first) == np.argsort(second)).all()
        assert both == pytest.approx(first + second)

    def test_a_member_can_be_in_a_stack_only_once(self):
        member = _with_share("a", 0.8, 0.5)
        with pytest.raises(ValueError, match="only once"):
            self._mean([member, member])

    def test_the_limit_is_spread_over_every_member(self):
        """0.3 x 0.2 x 1.3 is 0.078, so each part shrinks alike, the harm's too."""
        hrs, shares = (0.3, 0.2, 1.3), (0.2, 0.5, 0.9)
        members = [
            _with_share(f"m{i}", *pair) for i, pair in enumerate(zip(hrs, shares))
        ]
        kept = np.log(0.10) / np.log(np.prod(hrs))
        causal = np.exp(kept * np.dot(shares, np.log(hrs)))
        assert self._mean(members) == pytest.approx(
            self._mean([_point_intervention("one", causal), _no_mortality("x")]),
            rel=1e-3,
        )

    def test_the_limit_applies_to_the_observed_ratio(self):
        """Five of 0.5 come to 0.03, and the limit is 0.10."""
        members = [_with_share(f"m{i}", 0.5, 0.2 + 0.1 * i) for i in range(5)]
        combined = combine_intervention_effects(members, _profile())
        assert combined.combined_hr == 0.10
        parts = combined.effective_log_hrs.values()
        assert sum(parts) == pytest.approx(np.log(0.10))
        causal = _point_intervention("one", 0.10**0.4)
        assert self._mean(members) == pytest.approx(
            self._mean([causal, _no_mortality("x")]), rel=1e-3
        )

    @pytest.mark.parametrize(
        "pair",
        [
            ("zone2_cardio_2x_week", "strength_maintenance"),
            ("statin_5mg", "strength_maintenance"),
            ("statin_5mg", "hiit_2x_week"),
        ],
    )
    def test_the_order_of_catalog_items_does_not_matter(self, pair):
        first, second = (CATALOG[i].to_intervention(profile=_profile()) for i in pair)
        assert self._mean([first, second]) == pytest.approx(
            self._mean([second, first]), rel=1e-12
        )

    def test_an_item_without_a_mortality_effect_adds_no_mortality_gain(self):
        zone2, strength = (
            CATALOG[i].to_intervention(profile=_profile())
            for i in ("zone2_cardio_2x_week", "strength_maintenance")
        )
        alone = simulate_combined_qaly(
            [strength], _profile(), n_simulations=20000, random_state=3
        ).mean
        for stack in ([zone2, strength], [strength, zone2]):
            both = simulate_combined_qaly(
                stack, _profile(), n_simulations=20000, random_state=3
            )
            assert both.mean == pytest.approx(alone, rel=0.05)
            assert both.causal_fraction_mean is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_products_need_both_cost_callbacks():
    """Item prices alone would charge a product once for every item in it."""
    values = {"a": 0.003, "b": 0.003}
    prices = dict.fromkeys(values, 596.0)
    products = dict.fromkeys(values, "Capsule")

    def marginal(held, item_id):
        return 0.0 if held else 596.0

    for callbacks in ({}, {"marginal_cost_value_fn": marginal}):
        with pytest.raises(ValueError, match="products need"):
            find_optimal_portfolio_with_costs(
                values, prices, wtp=100_000, products=products, **callbacks
            )
    path = find_optimal_portfolio_with_costs(
        values,
        prices,
        wtp=100_000,
        products=products,
        marginal_cost_value_fn=marginal,
        total_annual_cost_fn=lambda held: 596.0 if held else 0.0,
    )
    assert path[-1]["total_annual_cost"] == path[-1]["total_cost_value"] == 596.0


def test_a_product_step_leaves_out_an_item_that_adds_nothing():
    """A gain too small to count in a step of its own doesn't count here either."""
    values = {"a": 1.0, "b": 5e-13, "c": 1.0}

    def cost(held):
        return 150.0 if held else 0.0

    (step,) = find_optimal_portfolio_with_costs(
        values,
        dict.fromkeys(values, 0.0),
        wtp=100.0,
        products=dict.fromkeys(values, "Capsule"),
        marginal_cost_value_fn=lambda held, i: cost([*held, i]) - cost(held),
        total_annual_cost_fn=cost,
    )
    assert step["added_interventions"] == ["a", "c"]


def test_a_step_reports_the_interaction_it_adds():
    """Three items that lose 0.01 times the square of their number."""
    values = {"a": 0.3, "b": 0.2, "c": 0.2}
    products = {"b": "Capsule", "c": "Capsule"}

    def cost(held):
        return 25.0 if {"b", "c"} & set(held) else 0.0

    first, second = find_optimal_portfolio_with_costs(
        values,
        dict.fromkeys(values, 0.0),
        wtp=100.0,
        products=products,
        marginal_cost_value_fn=lambda held, i: cost([*held, i]) - cost(held),
        total_annual_cost_fn=cost,
        stack_interaction_penalty_fn=lambda ids: -0.01 * len(ids) ** 2,
    )
    assert second["added_interventions"] == ["b", "c"]
    assert first["marginal_interaction_qaly"] == pytest.approx(-0.01)
    assert second["marginal_interaction_qaly"] == pytest.approx(-0.09 + 0.01)


def test_equal_products_go_in_the_order_of_their_first_item():
    products = {"a": "Z", "b": "Z", "x": "A", "y": "A"}

    def cost(held):
        return 5.0 * len({products[i] for i in held})

    path = find_optimal_portfolio_with_costs(
        dict.fromkeys(products, 3.0),
        dict.fromkeys(products, 0.0),
        wtp=1.0,
        max_interventions=2,
        products=products,
        marginal_cost_value_fn=lambda held, i: cost([*held, i]) - cost(held),
        total_annual_cost_fn=cost,
    )
    assert path[0]["added_interventions"] == ["a", "b"]
