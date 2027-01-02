"""Tests for the end-to-end analyzer."""

from dataclasses import replace

import numpy as np
import pytest

from optiqal import (
    BUNDLES,
    CATALOG,
    AnalysisConfig,
    AnalysisResult,
    Decision,
    Profile,
    analyze,
    format_full_report,
    serialize_item_results,
)
from optiqal.analyzer import evaluate_decisions
from optiqal.catalog import (
    OMEGA3_AF_DOSE_BAND_GROUP,
    CatalogEntry,
    simulate_catalog_entry,
)
from optiqal.intervention import Distribution, InteractionRule
from optiqal.sleep import SleepBurdenEstimate, SleepMetrics
from optiqal.stack_interactions import expected_stack_interaction_qaly


@pytest.fixture
def config():
    return AnalysisConfig(
        profile=Profile(
            age=37,
            sex="male",
            bmi_category="normal",
            smoking_status="never",
            has_diabetes=False,
            has_hypertension=False,
            activity_level="light",
        ),
        n_simulations=5_000,  # Fewer for speed in tests
    )


class TestAnalyze:
    def test_qaly_discount_default_matches_app(self, config):
        assert config.qaly_discount_rate == pytest.approx(0.03)

    def test_analysis_config_has_no_complexity_penalty(self, config):
        assert not hasattr(config, "complexity_cost_per_item")
        assert not hasattr(config, "complexity_free_slots")

    def test_qaly_discount_sensitivity_rate_allowed(self):
        config = AnalysisConfig(
            profile=Profile(
                age=37,
                sex="male",
                bmi_category="normal",
                smoking_status="never",
                has_diabetes=False,
                has_hypertension=False,
                activity_level="light",
            ),
            qaly_discount_rate=0.015,
        )

        assert config.qaly_discount_rate == pytest.approx(0.015)

    def test_negative_qaly_discount_rejected(self):
        with pytest.raises(ValueError, match="nonnegative"):
            AnalysisConfig(
                profile=Profile(
                    age=37,
                    sex="male",
                    bmi_category="normal",
                    smoking_status="never",
                    has_diabetes=False,
                    has_hypertension=False,
                    activity_level="light",
                ),
                qaly_discount_rate=-0.01,
            )

    def test_analysis_config_derives_sleep_estimate_from_metrics(self):
        config = AnalysisConfig(
            profile=Profile(
                age=37,
                sex="male",
                bmi_category="normal",
                smoking_status="never",
                has_diabetes=False,
                has_hypertension=False,
                activity_level="light",
            ),
            sleep_metrics=SleepMetrics(
                duration_hours=6.4,
                recovery_score=52.0,
                sleep_quality_score=76.0,
                waso_min=18.0,
                routine_score=68.0,
                social_jetlag_min=55.0,
                latency_min=23.0,
                breathing_score=0.75,
                spo2=95.0,
                snore_pct=4.0,
                sleep_debt_min=70.0,
            ),
        )

        assert config.sleep_estimate is not None
        assert config.sleep_estimate.annual_qaly_loss > 0
        assert config.sleep_overlap_multipliers is not None
        assert config.sleep_overlap_multipliers["sleep_duration_support"] < 1.0

    def test_basic_analysis(self, config):
        result = analyze(config)
        assert isinstance(result, AnalysisResult)
        assert len(result.item_results) > 40
        assert len(result.portfolio) > 0
        assert len(result.selected_ids) > 0

    def test_item_results_structure(self, config):
        result = analyze(config)
        r = result.item_results[0]
        assert "id" in r
        assert "name" in r
        assert "total_qaly" in r
        assert "harm_qaly" in r
        assert "days" in r
        assert "gross_value" in r
        assert "annual_cost" in r
        assert "sleep_qol_qaly" in r
        assert "component_breakdown" in r
        assert "top_positive_component" in r
        assert "top_negative_component" in r

    def test_portfolio_stops_at_positive(self, config):
        result = analyze(config)
        for step in result.portfolio:
            assert step["marginal_net_value"] > 0

    def test_bundle_recommendations(self, config):
        # Vitamin D comes in a product, so the stack has that product to weigh.
        result = analyze(config, current_stack=["vitamin_d_2000"])
        assert len(result.bundle_recommendations) > 0
        for b in result.bundle_recommendations:
            assert "bundle_name" in b
            assert "worth_it" in b
            assert "net_value" in b

    def test_category_filter(self, config):
        config.categories = ["rx_current"]
        result = analyze(config)
        for r in result.item_results:
            assert r["category"] == "rx_current"

    def test_selected_ids_property(self, config):
        result = analyze(config)
        ids = result.selected_ids
        assert isinstance(ids, list)
        assert all(isinstance(i, str) for i in ids)

    def test_total_cost_property(self, config):
        result = analyze(config)
        assert result.total_annual_cost >= 0

    def test_total_days_property(self, config):
        result = analyze(config)
        assert result.total_days > 0

    def test_custom_catalog_interaction_penalty_affects_portfolio(self, config):
        sedation_rule = InteractionRule(
            id="sedation_stack",
            requires_tags=["sedating"],
            minimum_matches=2,
            description="Custom sedation penalty.",
            annual_qaly_loss=Distribution(type="point", params={"value": 0.01}),
        )
        custom_catalog = {
            "sleep_a": CatalogEntry(
                id="sleep_a",
                name="Sleep A",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.005,
                interaction_tags=["sedating"],
                interaction_rules=[sedation_rule],
            ),
            "sleep_b": CatalogEntry(
                id="sleep_b",
                name="Sleep B",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.005,
                interaction_tags=["sedating"],
                interaction_rules=[sedation_rule],
            ),
        }

        result = analyze(config, catalog_entries=custom_catalog)

        assert len(result.item_results) == 2
        assert len(result.selected_ids) == 1
        assert result.selected_ids[0] in custom_catalog

    def test_product_cost_callbacks_flow_through_analyze(self, config):
        custom_catalog = {
            "a": CatalogEntry(
                id="a",
                name="A",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=100,
                qol_annual=0.003,
            ),
            "b": CatalogEntry(
                id="b",
                name="B",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=100,
                qol_annual=0.0015,
            ),
        }

        def marginal_cost_value_fn(selected, candidate):
            if candidate == "b" and "a" in selected:
                return 0.0
            return 4_000.0

        def total_annual_cost_fn(selected):
            return 100.0 if selected else 0.0

        result = analyze(
            config,
            catalog_entries=custom_catalog,
            marginal_cost_value_fn=marginal_cost_value_fn,
            total_annual_cost_fn=total_annual_cost_fn,
        )

        assert result.selected_ids == ["a", "b"]
        assert result.total_annual_cost == pytest.approx(100.0)

    def test_current_stack_is_the_portfolio_baseline(self, config):
        custom_catalog = {
            "a": CatalogEntry(
                id="a",
                name="A",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.003,
            ),
            "b": CatalogEntry(
                id="b",
                name="B",
                category="supplement_candidate",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.002,
            ),
        }

        result = analyze(
            config,
            current_stack=["a"],
            catalog_entries=custom_catalog,
        )

        assert result.portfolio[0]["added_intervention"] == "b"
        assert result.portfolio[0]["preselected_interventions"] == ["a"]
        assert result.selected_ids == ["a", "b"]

    def test_current_stack_uses_effective_annual_cost_without_additions(self, config):
        custom_catalog = {
            "bundled": CatalogEntry(
                id="bundled",
                name="Bundled",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                bundle_cost_share=100,
                qol_annual=0.003,
            )
        }

        result = analyze(
            config,
            current_stack=["bundled"],
            catalog_entries=custom_catalog,
        )

        assert result.portfolio == []
        assert result.selected_ids == ["bundled"]
        assert result.total_annual_cost == pytest.approx(100.0)
        assert result.total_qaly > 0
        assert result.total_days == pytest.approx(result.total_qaly * 365.25)

    @pytest.mark.parametrize("ceiling", [None, 3.0, 0.1])
    def test_overlap_shrinks_benefits_and_never_harms(self, config, ceiling):
        """An item's harm is charged in full beside an overlapping item.

        Overlap used to be taken on the net value, so a harm shrank the
        overlap charge and could turn it into a credit.
        """

        def item(item_id, qol, harm=0.0):
            return CatalogEntry(
                id=item_id,
                name=item_id,
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=qol,
                qol_penalty_annual=harm,
                benefit_tags=["methylation_support"],
            )

        config = replace(config, portfolio_qaly_ceiling=ceiling)

        def stack(harm):
            entries = {"a": item("a", 0.004), "b": item("b", 0.003, harm)}
            result = analyze(config, current_stack=["a", "b"], catalog_entries=entries)
            rows = {row["id"]: row for row in result.item_results}
            singles = rows["a"]["total_qaly"] + rows["b"]["total_qaly"]
            return rows, result.total_qaly, result.total_qaly - singles

        clean, clean_total, clean_overlap = stack(0.0)
        harmed, harmed_total, harmed_overlap = stack(0.002)
        assert clean_overlap < 0.0
        assert harmed["b"]["benefit_qaly"] == clean["b"]["benefit_qaly"]
        assert harmed["b"]["total_qaly"] < clean["b"]["total_qaly"]
        assert harmed_overlap == pytest.approx(clean_overlap, abs=1e-9)
        assert harmed_total - clean_total == pytest.approx(
            harmed["b"]["total_qaly"] - clean["b"]["total_qaly"], abs=1e-9
        )

    def test_a_stack_keeps_an_item_mortality_loss(self, config):
        entry = replace(CATALOG["garlic_1200"], hr_observed=1.2, qol_annual=0.0)
        entries = {"garlic_1200": entry}
        result = analyze(config, current_stack=["garlic_1200"], catalog_entries=entries)
        assert result.item_results[0]["mort_qaly"] < 0.0
        assert result.current_stack_total_qaly == pytest.approx(
            result.item_results[0]["total_qaly"], abs=1e-12
        )

    @pytest.mark.parametrize("ceiling", [None, 0.1])
    @pytest.mark.parametrize("outside", [0, 1, 2, 3, 5])
    @pytest.mark.parametrize("size", [2, 3])
    def test_a_stack_pays_for_a_shared_rule_once(self, config, outside, size, ceiling):
        """Three antiplatelet items set the bleeding rule off, in or out of the stack.

        The stack is charged for the rule once if it is what sets it off, and
        not at all if the items outside it already do.
        """
        ids = ["garlic_1200", "ginger_400", "curcumin_250"][:size]
        config = replace(
            config,
            n_simulations=400,
            portfolio_qaly_ceiling=ceiling,
            active_interaction_tags=["bleeding_stack"] * outside,
        )
        entries = {item_id: CATALOG[item_id] for item_id in ids}

        def total(config):
            return analyze(
                config, current_stack=ids, catalog_entries=entries
            ).current_stack_total_qaly

        quiet = {
            item_id: replace(entry, interaction_rules=[])
            for item_id, entry in entries.items()
        }
        without = analyze(
            config, current_stack=ids, catalog_entries=quiet
        ).current_stack_total_qaly
        rule = expected_stack_interaction_qaly(
            ["garlic_1200", "ginger_400", "curcumin_250"], CATALOG, config.profile
        )[0]
        assert rule < 0.0
        sets_it_off = outside < 3 <= outside + size
        assert total(config) - without == pytest.approx(
            rule if sets_it_off else 0.0, abs=1e-9
        )

    @pytest.mark.parametrize("ceiling", [None, 1.0])
    @pytest.mark.parametrize(
        "ids, charged",
        [
            (["garlic_1200", "ginger_400", "curcumin_250"], "curcumin_250"),
            (["omega3_epa_2g", "omega3_clo"], "omega3_epa_2g"),
            (["omega3_clo", "omega3_epa_2g"], "omega3_epa_2g"),
        ],
    )
    def test_a_shared_harm_costs_the_same_added_or_already_there(
        self, config, ids, charged, ceiling
    ):
        """The optimizer's last step lands on the value of the stack it makes.

        ``charged`` is the item whose own harm the stack pays: curcumin's rare
        liver injury, or the higher omega-3 dose. The bleeding rule comes on top,
        once.
        """
        config = replace(config, n_simulations=400, portfolio_qaly_ceiling=ceiling)
        entries = {i: replace(CATALOG[i], qol_annual=0.03) for i in ids}
        quiet = {
            i: replace(entry, harm_effects=[], interaction_rules=[])
            for i, entry in entries.items()
        }

        def whole(entries):
            return analyze(config, current_stack=ids, catalog_entries=entries)

        added = analyze(config, current_stack=ids[:-1], catalog_entries=entries)
        assert added.selected_ids == ids and len(added.portfolio) == 1
        stack = whole(entries)
        assert added.total_qaly == pytest.approx(
            stack.current_stack_total_qaly, abs=1e-12
        )
        loss = stack.item_results_by_id[charged]["direct_harm_qaly"]
        assert loss < 0.0
        if charged == "curcumin_250":
            rule = expected_stack_interaction_qaly(ids, CATALOG, config.profile)[0]
            assert rule < 0.0
            loss += rule
        assert stack.current_stack_total_qaly - whole(
            quiet
        ).current_stack_total_qaly == pytest.approx(loss, abs=1e-9)

    def test_a_decision_pays_only_for_the_harm_it_adds_to_a_known_stack(self, config):
        """Cod liver oil on top of high-dose EPA leaves the stack in the high band."""
        config = replace(config, n_simulations=400)
        clo, epa = "omega3_clo", "omega3_epa_2g"
        entries = {item_id: CATALOG[item_id] for item_id in (clo, epa)}

        def decide(kind, item_id, stack):
            result = analyze(
                config,
                current_stack=stack,
                decisions=[Decision(type=kind, item_id=item_id, label=item_id)],
                catalog_entries=entries,
            )
            return result.decisions[0], result.item_results_by_id

        alone, rows = decide("add", clo, None)
        assert alone["harm_qaly"] == rows[clo]["direct_harm_qaly"] < 0.0
        added, _ = decide("add", clo, [epa])
        assert added["harm_qaly"] == pytest.approx(0.0, abs=1e-12)
        # Its effect on deaths is there already too, so only its quality of life is new.
        assert added["mort_qaly"] == pytest.approx(0.0, abs=1e-12) != alone["mort_qaly"]
        assert added["total_qaly"] == pytest.approx(
            alone["total_qaly"] - alone["harm_qaly"] - alone["mort_qaly"], abs=1e-12
        )
        assert added["net_value"] == pytest.approx(
            added["total_qaly"] * config.wtp - added["total_cost"]
        )
        # Nor does one with another effect on deaths, which counts and changes the charge.
        longer = Decision(type="add", item_id=clo, label=clo, override_hr=0.9)
        (row,) = analyze(
            config, current_stack=[epa], decisions=[longer], catalog_entries=entries
        ).decisions
        assert row["harm_qaly"] == pytest.approx(0.0, abs=1e-12)
        assert row["direct_harm_qaly"] != added["direct_harm_qaly"]
        dropped, _ = decide("drop", clo, [clo, epa])
        assert dropped["total_qaly"] == -added["total_qaly"]
        # High-dose EPA beside cod liver oil adds the step between the bands.
        stepped, _ = decide("add", epa, [clo])
        assert stepped["harm_qaly"] == pytest.approx(
            rows[epa]["direct_harm_qaly"] - rows[clo]["direct_harm_qaly"], abs=1e-12
        )

    @pytest.mark.parametrize("bare", [False, True])
    def test_a_covered_harm_leaves_no_trace_in_a_decision(self, config, bare):
        """Beside high-dose EPA, cod liver oil's rhythm risk is already there.

        So every field of the decision, its probabilities and intervals included,
        is the one for cod liver oil without that risk. ``bare`` leaves the risk as
        the item's only effect: nothing is left to win or lose.
        """
        config = replace(config, n_simulations=400)
        clo, epa = "omega3_clo", "omega3_epa_2g"
        entries = {item_id: CATALOG[item_id] for item_id in (clo, epa)}
        if bare:
            entries[clo] = replace(
                CATALOG[clo],
                has_direct_mortality_effect=False,
                qol_annual=0.0,
                qol_effects=[],
            )
        safe = {**entries, clo: replace(entries[clo], harm_effects=[])}

        def decide(kind, entries):
            stack = [epa] if kind == "add" else [clo, epa]
            (row,) = analyze(
                config,
                current_stack=stack,
                decisions=[Decision(kind, item_id=clo, label="x")],
                catalog_entries=entries,
            ).decisions
            return row

        for kind in ("add", "drop"):
            covered, without = decide(kind, entries), decide(kind, safe)
            assert covered["direct_harm_qaly"] != 0.0 == without["direct_harm_qaly"]
            assert covered["harm_qaly"] == pytest.approx(0.0, abs=1e-15)
            for field in (
                "total_qaly",
                "p_benefit",
                "p_harm",
                "ci_low",
                "ci_high",
                "net_qaly_ci",
                "expected_upside_days",
                "expected_downside_days",
                "net_value",
            ):
                assert covered[field] == without[field]
            if bare:
                assert covered["p_benefit"] == covered["p_harm"] == 0.0

    def test_an_item_with_another_ratio_is_charged_anew(self, config):
        """The ratio changes how long the person lives, and so the item's harm."""
        clo = "omega3_clo"
        change = Decision("drop", item_id=clo, label="x", override_hr=0.5)
        in_the_stack, alone = (
            analyze(
                replace(config, n_simulations=400),
                current_stack=stack,
                decisions=[change],
                catalog_entries={clo: CATALOG[clo]},
            ).decisions[0]
            for stack in ([clo], None)
        )
        for field in ("total_qaly", "p_benefit", "p_harm", "ci_low", "ci_high"):
            assert in_the_stack[field] == pytest.approx(alone[field], abs=1e-12), field

    @pytest.mark.parametrize("effect", [0.0, 1e-25, -1e-25, 1e-6, -1e-6])
    @pytest.mark.parametrize("kind", ["add", "drop"])
    def test_the_sign_of_an_effect_beside_a_covered_harm(self, config, kind, effect):
        """The smallest effect counts in full, but isn't a chance of benefit or harm.

        The stack also sets off a rule that the item has no part in. Its loss is far
        larger than the effect, so adding it and taking it off would hide the sign.
        """
        clo, epa, sedative = "omega3_clo", "omega3_epa_2g", "trazodone_50mg"
        entries = {item_id: CATALOG[item_id] for item_id in (clo, epa, sedative)}
        entries[clo] = replace(CATALOG[clo], has_direct_mortality_effect=False)
        result = analyze(
            replace(config, n_simulations=400, active_interaction_tags=["sedating"]),
            current_stack=[epa, sedative] if kind == "add" else [clo, epa, sedative],
            decisions=[Decision(kind, item_id=clo, label="x", override_qol=effect)],
            catalog_entries=entries,
        )
        (row,) = result.decisions
        change = -effect if kind == "drop" else effect
        counts = abs(change) > 1e-9
        assert row["p_benefit"] == (counts and change > 0)
        assert row["p_harm"] == (counts and change < 0)
        assert np.sign(row["total_qaly"]) == np.sign(change)

    def test_a_higher_dose_adds_its_draws_less_the_lower_ones(self, config):
        config = replace(config, n_simulations=400)
        clo, epa = "omega3_clo", "omega3_epa_2g"
        entries = {
            item_id: replace(
                CATALOG[item_id], has_direct_mortality_effect=False, qol_annual=0.0
            )
            for item_id in (clo, epa)
        }
        (row,) = analyze(
            config,
            current_stack=[clo],
            decisions=[Decision(type="add", item_id=epa, label="x")],
            catalog_entries=entries,
        ).decisions
        low, high = (
            simulate_catalog_entry(entries[item_id], config.profile, n_simulations=400)[
                1
            ].dose_band_charges[OMEGA3_AF_DOSE_BAND_GROUP]
            for item_id in (clo, epa)
        )
        step = high - low
        assert row["harm_qaly"] == pytest.approx(step.mean())
        assert row["p_harm"] == np.mean(step < 0)
        assert row["ci_low"] == pytest.approx(np.percentile(step, 2.5) * 365.25)

    def test_a_known_stack_replaces_the_share_of_a_rule(self, config):
        """The item's own share of a rule goes, its spread with it."""
        ids = ["trazodone_50mg", "doxepin_3mg"]
        tags = ["sedating"]
        config = replace(config, n_simulations=400)
        quiet = {i: replace(CATALOG[i], interaction_rules=[]) for i in ids}
        entries = {i: CATALOG[i] for i in ids}

        def add(entries, stack):
            return analyze(
                replace(config, active_interaction_tags=tags),
                current_stack=stack,
                decisions=[Decision(type="add", item_id=ids[0], label="x")],
                catalog_entries=entries,
            ).decisions[0]

        rule = expected_stack_interaction_qaly(
            ids[:1], CATALOG, config.profile, extra_tags=tags
        )[0]
        assert rule < 0.0
        charged, without = add(entries, []), add(quiet, [])
        assert charged["interaction_harm_qaly"] == pytest.approx(rule)
        # The whole rule is a guess like the item's share of it: it is drawn between
        # nothing and twice its mean, and so widens the interval.
        assert without["ci_low"] + 2 * rule * 365.25 < charged["ci_low"]
        assert charged["ci_low"] < without["ci_low"] + rule * 365.25
        assert without["ci_high"] + rule * 365.25 < charged["ci_high"]
        assert charged["ci_high"] < without["ci_high"]

    def test_a_rule_an_item_sets_off_alone_is_charged_once(self, config):
        """Made up: one product that holds two sedatives."""
        config = replace(config, n_simulations=400)
        entry = replace(
            CATALOG["trazodone_50mg"], interaction_tags=["sedating", "sedating"]
        )

        def total(entry, kind):
            result = analyze(
                config,
                current_stack=[],
                decisions=[Decision(type=kind, item_id=entry.id, label="x")],
                catalog_entries={entry.id: entry},
            )
            return result.decisions[0]["total_qaly"]

        rule = expected_stack_interaction_qaly(
            [entry.id], {entry.id: entry}, config.profile
        )[0]
        assert rule < 0.0
        change = total(entry, "add") - total(
            replace(entry, interaction_rules=[]), "add"
        )
        assert change == pytest.approx(rule)

    def test_better_sleep_does_not_hide_the_deaths_an_item_causes(self, config):
        """The stack's cap leaves a mortality loss whole beside a sleep gain."""
        sleep = SleepBurdenEstimate(
            component_burdens={"duration": 1.0},
            component_losses={"duration": 0.01},
            annual_qaly_loss=0.01,
            mortality_signal=1.0,
        )
        config = replace(
            config, n_simulations=400, sleep_estimate=sleep, portfolio_qaly_ceiling=0.1
        )

        def analyzed(hazard_ratio):
            entry = replace(
                CATALOG["trazodone_50mg"],
                hr_observed=hazard_ratio,
                log_sd=0.001,
                has_direct_mortality_effect=True,
                harm_effects=[],
                qol_annual=0.0,
                sleep_component_relief={"duration": 1.0},
            )
            result = analyze(
                config,
                current_stack=[entry.id],
                catalog_entries={entry.id: entry},
            )
            return result.item_results[0], result.current_stack_total_qaly

        harmful, total = analyzed(1.04)
        neutral, neutral_total = analyzed(1.0)
        assert harmful["mort_qaly"] > 0.0
        loss = harmful["benefit_qaly"] - harmful["total_qaly"]
        assert loss == pytest.approx(
            neutral["total_qaly"] - harmful["total_qaly"], rel=0.05
        )
        assert loss > 0.0
        assert neutral_total - total == pytest.approx(loss, rel=0.05)

    def test_a_decision_reads_the_catalog_the_stack_was_analyzed_with(self, config):
        entry = replace(CATALOG["garlic_1200"], annual_cost=1.0, qol_annual=0.02)
        result = analyze(
            replace(config, n_simulations=400),
            decisions=[Decision(type="add", item_id="garlic_1200", label="x")],
            catalog_entries={"garlic_1200": entry},
        )
        (decision,), (row,) = result.decisions, result.item_results
        assert decision["annual_cost"] == row["effective_annual_cost"] == 1.0
        for field in ("total_qaly", "total_cost", "p_benefit"):
            assert decision[field] == row[field]

    def test_a_decision_pays_for_a_rule_the_item_sets_off(self, config):
        ids = ["garlic_1200", "ginger_400", "curcumin_250"]
        config = replace(config, n_simulations=400)

        def add(stack):
            return analyze(
                config,
                current_stack=stack,
                decisions=[Decision(type="add", item_id=ids[2], label="curcumin")],
                catalog_entries={item_id: CATALOG[item_id] for item_id in ids},
            ).decisions[0]

        rule = expected_stack_interaction_qaly(ids, CATALOG, config.profile)[0]
        assert add(ids[:1])["interaction_harm_qaly"] == 0.0
        assert add(ids[:2])["interaction_harm_qaly"] == pytest.approx(rule)

    def test_current_stack_rejects_unknown_and_duplicate_ids(self, config):
        custom_catalog = {
            "a": CatalogEntry(
                id="a",
                name="A",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.003,
            )
        }

        with pytest.raises(ValueError, match="duplicate"):
            analyze(
                config,
                current_stack=["a", "a"],
                catalog_entries=custom_catalog,
            )

        with pytest.raises(ValueError, match="unknown"):
            analyze(
                config,
                current_stack=["missing"],
                catalog_entries=custom_catalog,
            )

    def test_current_stack_rejects_mutually_exclusive_ids(self, config):
        custom_catalog = {
            item_id: CatalogEntry(
                id=item_id,
                name=item_id.upper(),
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=qol_annual,
                exclusive_group="mode",
            )
            for item_id, qol_annual in (("a", 0.003), ("b", 0.002))
        }

        with pytest.raises(ValueError, match="mutually exclusive"):
            analyze(
                config,
                current_stack=["a", "b"],
                catalog_entries=custom_catalog,
            )

    def test_current_stack_blocks_exclusive_alternative_additions(self, config):
        custom_catalog = {
            "a": CatalogEntry(
                id="a",
                name="A",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.001,
                exclusive_group="mode",
            ),
            "b": CatalogEntry(
                id="b",
                name="B",
                category="supplement_candidate",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.003,
                exclusive_group="mode",
            ),
            "c": CatalogEntry(
                id="c",
                name="C",
                category="supplement_candidate",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=0,
                qol_annual=0.002,
            ),
        }

        result = analyze(
            config,
            current_stack=["a"],
            catalog_entries=custom_catalog,
        )

        assert result.selected_ids == ["a", "c"]
        assert all(step["added_intervention"] != "b" for step in result.portfolio)

    def test_current_stack_baseline_cost_uses_callback(self, config):
        custom_catalog = {
            "bundled": CatalogEntry(
                id="bundled",
                name="Bundled",
                category="supplement_current",
                hr_observed=1.0,
                log_sd=0.05,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=100,
                qol_annual=0.003,
            )
        }

        result = analyze(
            config,
            current_stack=["bundled"],
            catalog_entries=custom_catalog,
            marginal_cost_value_fn=lambda selected, _: 0.0 if selected else 500.0,
            total_annual_cost_fn=lambda selected: 25.0 if selected else 0.0,
        )

        assert result.portfolio == []
        assert result.total_annual_cost == pytest.approx(25.0)


class TestDecisions:
    def test_add_decision(self, config):
        result = analyze(
            config,
            decisions=[
                Decision("add", "glycine_2g", "ADD: Glycine 2g ($40/yr)"),
            ],
        )
        assert result.decisions is not None
        assert len(result.decisions) == 1
        d = result.decisions[0]
        assert d["decision_type"] == "add"
        assert d["verdict"] in ("DO IT", "MARGINAL", "SKIP")
        assert "net_value" in d
        assert "days" in d
        assert "ci_low" in d
        assert "ci_high" in d

    def test_drop_decision(self, config):
        result = analyze(
            config,
            decisions=[
                Decision("drop", "collagen_22g", "DROP: Collagen 22g (saves $360/yr)"),
            ],
        )
        d = result.decisions[0]
        assert d["annual_cost"] < 0  # Savings
        assert d["decision_type"] == "drop"

    def test_a_decision_is_to_add_or_to_drop(self, config):
        """A changed item isn't one: its row would be the item's whole value."""
        change = Decision("adjust", "melatonin_300mcg", "x", override_cost=0)
        with pytest.raises(ValueError, match="Unknown decision type: adjust"):
            analyze(config, decisions=[change])

    def test_multiple_decisions_sorted(self, config):
        result = analyze(
            config,
            decisions=[
                Decision("add", "glycine_2g", "ADD: Glycine"),
                Decision("drop", "collagen_22g", "DROP: Collagen"),
                Decision("add", "apigenin_50", "ADD: Apigenin"),
            ],
        )
        assert len(result.decisions) == 3
        # Should be sorted by net_value descending
        values = [d["net_value"] for d in result.decisions]
        assert values == sorted(values, reverse=True)

    def test_a_decision_on_an_ingredient_pays_for_its_own_years(self, config):
        """An overridden hazard ratio changes how long the capsule is bought."""
        riskier = Decision("add", "nr_300", "ADD: NR", override_hr=1.5)
        entries = {"nr_300": CATALOG["nr_300"]}
        config = replace(config, n_simulations=400)
        result = analyze(config, decisions=[riskier], catalog_entries=entries)
        cost = result.decisions[0]["total_cost"]
        assert cost == pytest.approx(
            evaluate_decisions([riskier], config)[0]["total_cost"]
        )
        usual = result.item_results_by_id["nr_300"]["shared_product"]["total_cost"]
        assert 0.0 < cost < usual - 1.0

    def test_unknown_item_raises(self, config):
        with pytest.raises(ValueError, match="Unknown"):
            analyze(
                config,
                decisions=[Decision("add", "nonexistent_item", "ADD: Nothing")],
            )


class TestReport:
    def test_format_full_report(self, config):
        result = analyze(config, current_stack=["vitamin_d_2000"])
        report = format_full_report(result)
        assert isinstance(report, str)
        assert "OPTIQAL" in report
        assert "GREEDY PORTFOLIO" in report
        assert "EXCLUDED" in report
        assert "BY CATEGORY" in report
        assert "BUNDLE" in report
        for step in result.portfolio:
            assert f"${step['total_annual_cost']:>6,.0f}/yr  marginal=" in report
        # The item table and the excluded list price an ingredient at the share
        # its gross value counts, and both say so.
        assert report.count("* Sold only inside a product.") == 2
        for row in result.item_results:
            if row["shared_product"]:
                price = f"{row['effective_annual_cost']:.0f}"
                lines = [
                    line
                    for line in report.splitlines()
                    if f" {row['name']} " in line and line.endswith(" *")
                ]
                assert lines and all(f"{price:>6}" in line for line in lines)

    def test_the_json_rows_carry_the_price_the_value_counts(self, config):
        """An ingredient used to be free in them, beside a value net of its share."""
        config = replace(config, n_simulations=200)
        ids = ["nr_300", "creatine_5g", "apap_nightly"]
        entries = {item_id: CATALOG[item_id] for item_id in ids}
        result = analyze(config, catalog_entries=entries)
        rows = serialize_item_results(
            result.item_results,
            effective_results_by_id=result.item_results_by_id,
            catalog_entries=entries,
            selected_ids=[],
            category_labels={},
            status_labels={},
            evidence_confidence_for_entry=lambda entry: "",
        )
        by_id = {row["id"]: row for row in rows}
        for item_id in ids:
            counted = result.item_results_by_id[item_id]["effective_annual_cost"]
            assert by_id[item_id]["effective_annual_cost"] == round(counted, 2) > 0
        assert by_id["nr_300"]["annual_cost"] == 0
        assert by_id["nr_300"]["shared_product"] == "Blueprint Essential Capsules"
        assert by_id["creatine_5g"]["shared_product"] is None

    def test_report_with_decisions(self, config):
        result = analyze(
            config,
            decisions=[
                Decision("add", "glycine_2g", "ADD: Glycine 2g"),
                Decision("drop", "collagen_22g", "DROP: Collagen 22g"),
            ],
        )
        report = format_full_report(result)
        assert "DECISION ANALYSIS" in report
        assert "RECOMMENDATION SUMMARY" in report
        assert "DO IT" in report or "MARGINAL" in report or "SKIP" in report


class TestReportSerialization:
    def test_serialize_item_results_supports_enrichment(self):
        entry = CatalogEntry(
            id="sleep_item",
            name="Sleep Item",
            category="sleep_candidate",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=120,
            qol_annual=0.003,
            notes="Test note",
            sources=["https://example.com"],
        )

        rows = serialize_item_results(
            [{"id": "sleep_item"}],
            effective_results_by_id={
                "sleep_item": {
                    "id": "sleep_item",
                    "hr_corrected": 0.99,
                    "days": 2.25,
                    "p_benefit": 0.7,
                    "p_harm": 0.1,
                    "gross_value": 800.4,
                    "harm_qaly": 0.0002,
                    "direct_harm_qaly": 0.0001,
                    "interaction_harm_qaly": 0.0,
                    "raw_qol_qaly": 0.0015,
                    "qol_qaly": 0.0012,
                    "raw_sleep_qol_annual": 0.0005,
                    "sleep_qol_annual": 0.0004,
                    "raw_sleep_qol_qaly": 0.001,
                    "sleep_qol_qaly": 0.0008,
                    "evidence_discount_qaly": 0.0005,
                    "component_breakdown": {
                        "mortality_qaly": 0.0,
                        "direct_qol_qaly": 0.0012,
                        "sleep_qol_qaly": 0.0008,
                        "direct_harm_qaly": 0.0001,
                        "interaction_harm_qaly": 0.0,
                        "evidence_discount_qaly": -0.0005,
                    },
                    "top_positive_component": "direct_qol_qaly",
                    "top_negative_component": "evidence_discount_qaly",
                    "sleep_mortality_relief_fraction": 0.15,
                    "sleep_mortality_hr_multiplier": 0.995,
                    "cost_per_qaly": 123456.7,
                    "qaly_source": "ground_up",
                    "range_low_qaly": 0.001,
                    "range_high_qaly": 0.003,
                    "within_range": True,
                    "ground_up_rationale": "because",
                    "ground_up_personalization": "for profile",
                    "ground_up_sources": ["https://ground-up.example"],
                }
            },
            catalog_entries={"sleep_item": entry},
            selected_ids=["sleep_item"],
            category_labels={"sleep_candidate": "Sleep interventions"},
            status_labels={"sleep_candidate": "watching"},
            evidence_confidence_for_entry=lambda _entry: "medium",
            row_enricher=lambda row: row.update({"db_product": "DB Item"}),
        )

        assert len(rows) == 1
        row = rows[0]
        assert row["name"] == "Sleep Item"
        assert row["category_label"] == "Sleep interventions"
        assert row["status"] == "watching"
        assert row["in_portfolio"] is True
        assert row["cost_per_qaly"] == 123457
        assert row["db_product"] == "DB Item"
        assert row["component_breakdown"]["evidence_discount_qaly"] == -0.0005
        assert row["top_positive_component"] == "direct_qol_qaly"
        assert row["top_negative_component"] == "evidence_discount_qaly"


class TestBundles:
    def test_bundles_defined(self):
        assert len(BUNDLES) >= 4
        assert "blueprint_essential_capsules" in BUNDLES

    def test_bundle_items_in_catalog(self):
        for bundle in BUNDLES.values():
            for item_id in bundle.item_ids:
                assert item_id in CATALOG, (
                    f"Bundle {bundle.id} references unknown item {item_id}"
                )


def test_current_statin_changes_the_starting_risk_for_other_items_too(config):
    from optiqal.profile import KnownLipidTreatment

    config = replace(config, n_simulations=64)
    before = KnownLipidTreatment(**vars(config.profile))
    current = ["statin_5mg"]
    for item in ("statin_5mg", "hiit_1x_week"):
        entry = CATALOG[item]
        expected, _ = simulate_catalog_entry(entry, before, n_simulations=64)
        actual, _ = simulate_catalog_entry(
            entry, config.profile, n_simulations=64, current_ids=current
        )
        assert actual["mort_qaly"] == expected["mort_qaly"]
        decision = Decision("add", item, item)
        assert evaluate_decisions(
            [decision], config, current_ids=current
        ) == evaluate_decisions(
            [decision], replace(config, profile=before), current_ids=current
        )
    taken, _ = simulate_catalog_entry(
        CATALOG["statin_5mg"], config.profile, n_simulations=64, already_taken=True
    )
    (dropped,) = evaluate_decisions([Decision("drop", "statin_5mg", "stop")], config)
    assert dropped["total_qaly"] == -taken["total_qaly"]
    assert (
        taken["mort_qaly"]
        == simulate_catalog_entry(CATALOG["statin_5mg"], before, n_simulations=64)[0][
            "mort_qaly"
        ]
    )
