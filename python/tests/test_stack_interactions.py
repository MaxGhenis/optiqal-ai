"""Tests for stack-level interaction penalties."""

from dataclasses import replace

import pytest

from optiqal import CATALOG, Profile
from optiqal.catalog import (
    DUPLICATE_VITAMIN_D_RULE,
    SEDATION_STACK_RULE,
    CatalogEntry,
    simulate_catalog_entry,
)
from optiqal.harm_annotations import guard_interaction_rule
from optiqal.intervention import (
    Distribution,
    InteractionRule,
    item_interaction_rules,
)
from optiqal.protocol_ground_up import triggered_interaction_rules
from optiqal.stack_interactions import (
    expected_stack_interaction_qaly,
    stack_exposure,
)


def _profile() -> Profile:
    return Profile(
        age=39,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="light",
    )


def test_bleeding_stack_penalty_triggers_once():
    penalty, details = expected_stack_interaction_qaly(
        item_ids=["omega3_clo", "garlic_1200", "ginger_400"],
        catalog_entries=CATALOG,
        profile=_profile(),
    )

    assert penalty < 0
    assert [detail["id"] for detail in details] == ["bleeding_stack"]


@pytest.mark.parametrize("age", [100, 105, 120])
def test_stack_penalty_is_zero_without_a_modeled_year(age):
    """No exposure without modeled years: the engine integrates to age 100, so
    a profile at or past it has no year in which an interaction can cost
    anything. The survival helper used to return one phantom year there, which
    charged two sedating items the same -0.0015 QALYs at age 105 as at age 99.
    """
    sedating_pair = ["daridorexant_25mg", "doxepin_3mg"]

    def penalty_at(profile_age):
        return expected_stack_interaction_qaly(
            item_ids=sedating_pair,
            catalog_entries=CATALOG,
            profile=replace(_profile(), age=profile_age),
        )

    last_year_penalty, _ = penalty_at(99)
    assert last_year_penalty < 0

    penalty, details = penalty_at(age)
    assert penalty == 0
    assert details and all(detail["penalty_qaly"] == 0 for detail in details)


def test_duplicate_vitamin_d_penalty_uses_extra_tags():
    penalty, details = expected_stack_interaction_qaly(
        item_ids=["vitamin_d_2000"],
        catalog_entries=CATALOG,
        profile=_profile(),
        extra_tags=["vitamin_d"],
    )

    assert penalty < 0
    assert [detail["id"] for detail in details] == ["duplicate_vitamin_d"]


def test_a_rule_set_off_outside_the_stack_is_not_its_doing():
    penalty, details = expected_stack_interaction_qaly(
        item_ids=["vitamin_d_2000"],
        catalog_entries=CATALOG,
        profile=_profile(),
        extra_tags=["vitamin_d"] * 2,
    )
    assert (penalty, details) == (0.0, [])


def test_stack_penalty_uses_rule_active_year_window():
    sedation_rule = InteractionRule(
        id="full_size_rule",
        requires_tags=["sedating"],
        minimum_matches=2,
        annual_qaly_loss=Distribution(type="point", params={"value": 0.01}),
    )
    catalog = {
        "a": CatalogEntry(
            id="a",
            name="A",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            interaction_tags=["sedating"],
            interaction_rules=[sedation_rule],
        ),
        "b": CatalogEntry(
            id="b",
            name="B",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            interaction_tags=["sedating"],
            interaction_rules=[sedation_rule],
        ),
    }

    penalty, details = expected_stack_interaction_qaly(
        item_ids=["a", "b"],
        catalog_entries=catalog,
        profile=_profile(),
        item_active_years={"a": 1.0, "b": 4.0},
    )

    assert details[0]["active_years"] == 1.0
    assert penalty == pytest.approx(-0.01, rel=0.05)


@pytest.mark.parametrize(
    "years, outside, expected",
    [
        # The outside source is there throughout, so one more keeps the rule going.
        ({"vitamin_d_2000": 1.0}, 1, 1.0),
        ({"vitamin_d_2000": 1.0, "omega3_clo": 4.0}, 1, 4.0),
        ({"vitamin_d_2000": 1.0, "omega3_clo": 4.0}, 0, 1.0),
        ({"vitamin_d_2000": 1.0, "omega3_clo": None}, 1, None),
        (None, 1, None),
    ],
)
def test_a_rule_lasts_as_long_as_the_items_keep_it_set_off(years, outside, expected):
    ids = list(years or ["vitamin_d_2000"])
    given_years = years and {i: y for i, y in years.items() if y is not None}
    tagged = {
        i: replace(CATALOG[i], interaction_tags=["vitamin_d"], harm_effects=[])
        for i in ids
    }
    penalty, (row,) = expected_stack_interaction_qaly(
        ids,
        tagged,
        _profile(),
        item_active_years=given_years,
        extra_tags=["vitamin_d"] * outside,
    )
    assert row["id"] == "duplicate_vitamin_d"
    assert row["active_years"] == expected
    if expected == 1.0:
        loss = guard_interaction_rule(DUPLICATE_VITAMIN_D_RULE).annual_qaly_loss.mean
        assert penalty == pytest.approx(-loss)


def test_a_rule_with_two_tags_lasts_until_one_kind_is_gone():
    rule = InteractionRule(
        id="pair",
        requires_tags=["x", "y"],
        annual_qaly_loss=Distribution("point", {"value": 0.01}),
    )
    entry = replace(CATALOG["vitamin_d_2000"], interaction_rules=[rule])
    catalog = {
        "x1": replace(entry, id="x1", interaction_tags=["x"]),
        "x2": replace(entry, id="x2", interaction_tags=["x"]),
        "y": replace(entry, id="y", interaction_tags=["y"]),
    }
    _, (row,) = expected_stack_interaction_qaly(
        list(catalog),
        catalog,
        _profile(),
        item_active_years={"x1": 9.0, "x2": 7.0, "y": 3.0},
    )
    assert row["active_years"] == 3.0
    # An item without years of its own is taken as long as the stack.
    _, (row,) = expected_stack_interaction_qaly(
        list(catalog),
        catalog,
        _profile(),
        active_years=4.0,
        item_active_years={"x1": 9.0},
    )
    assert row["active_years"] == 4.0


@pytest.mark.parametrize("path", ["catalog", "personal"])
def test_an_item_is_charged_only_for_a_rule_it_helps_to_set_off(path):
    """Two sedatives set the rule off; ashwagandha carries it but isn't one."""

    def shares(item_id, tags):
        entry = CATALOG[item_id]
        if path == "personal":
            return triggered_interaction_rules(item_id, tuple(tags))
        return item_interaction_rules(
            entry.interaction_rules, entry.interaction_tags, tags
        )

    sedatives = ["sedating"] * 2
    assert CATALOG["ashwagandha_600"].interaction_rules == [SEDATION_STACK_RULE]
    assert shares("ashwagandha_600", sedatives) == []
    (share,) = shares("trazodone_50mg", sedatives)
    whole = SEDATION_STACK_RULE.annual_qaly_loss.mean
    assert share.annual_qaly_loss.mean == pytest.approx(whole / 3)
    assert shares("trazodone_50mg", []) == []
    if path == "catalog":
        row = simulate_catalog_entry(
            CATALOG["ashwagandha_600"],
            _profile(),
            n_simulations=50,
            active_interaction_tags=sedatives,
        )[0]
        assert row["interaction_harm_qaly"] == 0.0


def test_no_item_sets_off_a_rule_by_itself():
    """The site's ranking and the personal run add a stack's rules to each item's
    own value, which would count such a rule twice."""
    for entry in CATALOG.values():
        assert not item_interaction_rules(
            entry.interaction_rules, entry.interaction_tags
        )


def test_benefit_overlap_penalty_shrinks_same_domain_items():
    catalog = {
        "a": CatalogEntry(
            id="a",
            name="A",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
        "b": CatalogEntry(
            id="b",
            name="B",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
    }

    penalty, details = expected_stack_interaction_qaly(
        item_ids=["a", "b"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"a": 0.04, "b": 0.03},
    )

    assert penalty == pytest.approx(-0.0135)
    assert [detail["id"] for detail in details] == [
        "benefit_overlap:sleep_quality_support"
    ]
    assert details[0]["matched_tag_count"] == 2
    assert details[0]["item_ids"] == ["b"]


def test_disjoint_sleep_components_do_not_overlap():
    catalog = {
        "a": CatalogEntry(
            id="a",
            name="A",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
        "b": CatalogEntry(
            id="b",
            name="B",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_regularity_support"],
        ),
    }

    penalty, details = expected_stack_interaction_qaly(
        item_ids=["a", "b"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"a": 0.04, "b": 0.03},
    )

    assert penalty == pytest.approx(0.0)
    assert details == []


def test_benefit_overlap_multiplier_can_reduce_penalty():
    catalog = {
        "a": CatalogEntry(
            id="a",
            name="A",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
        "b": CatalogEntry(
            id="b",
            name="B",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
    }

    penalty, _ = expected_stack_interaction_qaly(
        item_ids=["a", "b"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"a": 0.04, "b": 0.03},
        benefit_tag_multipliers={"sleep_quality_support": 0.5},
    )

    assert penalty == pytest.approx(-0.00675)


@pytest.mark.parametrize("part_year", [0.0, 0.5])
def test_benefit_overlap_respects_shared_active_window(part_year):
    catalog = {
        "short": CatalogEntry(
            id="short",
            name="Short high-intensity benefit",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
        "long": CatalogEntry(
            id="long",
            name="Long lower-intensity benefit",
            category="supplement_current",
            hr_observed=1.0,
            log_sd=0.05,
            conf_alpha=1.0,
            conf_beta=1.0,
            annual_cost=0,
            benefit_tags=["sleep_quality_support"],
        ),
    }

    old_penalty, _ = expected_stack_interaction_qaly(
        item_ids=["short", "long"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"short": 0.05, "long": 0.04},
    )
    new_penalty, details = expected_stack_interaction_qaly(
        item_ids=["short", "long"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"short": 0.05, "long": 0.04},
        item_active_years={"short": 1.0, "long": 10.0 + part_year},
    )

    assert old_penalty == pytest.approx(-0.018)
    # They overlap in the first year only. The longer item loses the same share
    # of what it gives in that year, which is the year's part of its ten years
    # or more of life lived, discounted.
    survival, discount = stack_exposure(_profile(), 0.03)
    weights = survival * discount
    long = weights[:10].sum() + part_year * weights[10]
    assert new_penalty == pytest.approx(-0.018 * weights[0] / long)
    assert abs(new_penalty) > 0.0018
    assert details[0]["time_aware"] is True
    assert details[0]["item_ids"] == ["long"]
    assert details[0]["retained_fractions"] == pytest.approx([0.55])

    # An item that only overlaps, part of a year included, loses its share of it all.
    penalty, details = expected_stack_interaction_qaly(
        item_ids=["short", "long"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"short": 0.001, "long": 0.4},
        item_active_years={"short": 1.0 + part_year, "long": 10.0},
    )
    assert details[0]["item_ids"] == ["short"]
    assert penalty == pytest.approx(-0.45 * 0.001)

    # Each year ranks by what the items give in it. The short one gives more a year,
    # so it keeps its gain when the long one adds up to more.
    _, details = expected_stack_interaction_qaly(
        item_ids=["short", "long"],
        catalog_entries=catalog,
        profile=_profile(),
        item_qalys={"short": 0.05, "long": 0.06},
        item_active_years={"short": 1.0, "long": 10.0 + part_year},
    )
    assert details[0]["item_ids"] == ["long"]


class TestMechanismClusters:
    """Exercise the mechanism-cluster diminishing-returns schedules."""

    def test_nad_precursor_cluster_has_steep_retention(self):
        """NR and NMN should not stack — shared NAD+ salvage pathway."""
        from optiqal.stack_interactions import BENEFIT_OVERLAP_RETENTION

        schedule = BENEFIT_OVERLAP_RETENTION["nad_precursor"]
        # First item full benefit, second item retains <= 30% (shared pathway).
        assert schedule[0] == 1.0
        assert schedule[1] <= 0.30

    def test_anti_inflammatory_cluster_exists(self):
        from optiqal.stack_interactions import BENEFIT_OVERLAP_RETENTION

        # Must have an anti-inflammatory cluster so polyphenols don't stack.
        assert "anti_inflammatory" in BENEFIT_OVERLAP_RETENTION
        schedule = BENEFIT_OVERLAP_RETENTION["anti_inflammatory"]
        assert schedule[1] <= 0.50

    def test_polyphenol_stacking_penalized(self):
        """Three polyphenols should produce a nonzero overlap penalty."""
        catalog = {
            "a": CatalogEntry(
                id="a",
                name="Curcumin-like",
                category="supplement_current",
                hr_observed=0.95,
                log_sd=0.1,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=40,
                benefit_tags=["anti_inflammatory"],
            ),
            "b": CatalogEntry(
                id="b",
                name="Quercetin-like",
                category="supplement_current",
                hr_observed=0.95,
                log_sd=0.1,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=60,
                benefit_tags=["anti_inflammatory"],
            ),
            "c": CatalogEntry(
                id="c",
                name="Apigenin-like",
                category="supplement_current",
                hr_observed=0.95,
                log_sd=0.1,
                conf_alpha=1.0,
                conf_beta=1.0,
                annual_cost=76,
                benefit_tags=["anti_inflammatory"],
            ),
        }
        penalty, details = expected_stack_interaction_qaly(
            item_ids=list(catalog),
            catalog_entries=catalog,
            profile=_profile(),
            item_qalys={"a": 0.05, "b": 0.04, "c": 0.03},
        )
        assert penalty < 0
        # Expected tagged cluster is the dominant overlap source.
        cluster_details = [
            d for d in details if d["id"] == "benefit_overlap:anti_inflammatory"
        ]
        assert len(cluster_details) == 1
        assert cluster_details[0]["matched_tag_count"] == 3

    def test_catalog_polyphenols_carry_anti_inflammatory_tag(self):
        """Curcumin, quercetin and EGCG retain the non-sleep benefit cluster."""
        for item_id in ("curcumin_250", "quercetin_500", "egcg_400"):
            entry = CATALOG.get(item_id)
            assert entry is not None, item_id
            assert "anti_inflammatory" in entry.benefit_tags, item_id

    def test_catalog_nad_precursors_tagged(self):
        for item_id in ("nr_300", "nmn_500"):
            entry = CATALOG.get(item_id)
            assert entry is not None, item_id
            assert "nad_precursor" in entry.benefit_tags, item_id
