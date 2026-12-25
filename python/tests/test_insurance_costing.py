"""Tests for insurance-aware costing.

Every ``annual_cost`` in the catalog is a cash retail price. That is correct
for supplements, which no payer covers, and wrong for prescriptions and DME.
Pricing both at retail systematically favours cash-pay supplements over
clinical interventions in the $/QALY ranking, because only the supplements
were ever priced right. These tests pin the conversion from sticker price to
expected out-of-pocket cost.
"""

from __future__ import annotations

import contextlib
import copy
import json
import pickle
from dataclasses import replace

import pytest

from optiqal.catalog import (
    CATALOG,
    COVERABLE_TIERS,
    DC_MEDICAID_MANAGED_CARE,
    UNINSURED,
    AccessProfile,
    InsuranceContext,
    get_catalog,
    simulate_catalog,
    simulate_catalog_entry,
)
from optiqal.profile import Profile


def _profile() -> Profile:
    return Profile(
        age=39,
        sex="male",
        bmi_category="normal",
        smoking_status="never",
        has_diabetes=False,
        has_hypertension=False,
        activity_level="active",
    )


# --- the conversion itself -------------------------------------------------


def test_no_insurance_context_leaves_every_price_at_retail():
    """Retail is the item's own price, or its share of the product it comes in."""
    for entry in get_catalog().values():
        assert entry.effective_annual_cost(None) == pytest.approx(
            float(entry.annual_cost or entry.bundle_cost_share)
        )


def test_uninsured_context_matches_no_context():
    """UNINSURED is the explicit spelling of "price everything at retail"."""
    for entry in get_catalog().values():
        assert entry.effective_annual_cost(UNINSURED) == pytest.approx(
            entry.effective_annual_cost(None)
        )


@pytest.mark.parametrize("tier", sorted(COVERABLE_TIERS))
def test_medicaid_reduces_cost_for_coverable_tiers(tier):
    """A payer with no cost sharing must reduce, not raise, a covered price."""
    access = AccessProfile(tier=tier, coverage_outlook="likely")
    retail = 1000.0
    out_of_pocket = DC_MEDICAID_MANAGED_CARE.patient_cost(retail, access)
    assert 0 < out_of_pocket < retail


@pytest.mark.parametrize("tier", ["behavioral", "otc", "cash_pay"])
def test_uncoverable_tiers_always_cost_sticker(tier):
    """Supplements are OTC. No payer covers them, so insurance changes nothing."""
    access = AccessProfile(tier=tier, coverage_outlook="likely")
    assert DC_MEDICAID_MANAGED_CARE.patient_cost(500.0, access) == 500.0


def test_coverage_outlook_orders_expected_cost():
    """Better coverage outlook must never cost more than a worse one."""
    costs = [
        DC_MEDICAID_MANAGED_CARE.patient_cost(
            1000.0, AccessProfile(tier="dme_rx", coverage_outlook=outlook)
        )
        for outlook in ("likely", "mixed", "unlikely", "na")
    ]
    assert costs == sorted(costs), costs


def test_an_item_without_a_coverage_estimate_is_never_covered():
    """Whatever a plan's rates say about ``na``, which means that there is none."""
    plan = InsuranceContext("A plan", cost_share=0.2, denial_rate={"na": 0.0})
    for tier in sorted(COVERABLE_TIERS):
        access = AccessProfile(tier=tier, coverage_outlook="na")
        assert plan.patient_cost(100.0, access) == 100.0


def test_an_outlook_the_plan_does_not_name_is_not_covered():
    plan = InsuranceContext("A plan", cost_share=0.2, denial_rate={"likely": 0.1})
    named, other = (
        AccessProfile(tier="generic_rx", coverage_outlook=outlook)
        for outlook in ("likely", "mixed")
    )
    assert plan.patient_cost(100.0, named) == pytest.approx(28.0)
    assert plan.patient_cost(100.0, other) == 100.0


def test_na_outlook_falls_back_to_full_retail():
    """An unclassified item must not get a silent discount."""
    access = AccessProfile(tier="dme_rx", coverage_outlook="na")
    assert DC_MEDICAID_MANAGED_CARE.patient_cost(800.0, access) == 800.0


def test_zero_and_free_items_stay_free():
    access = AccessProfile(tier="dme_rx", coverage_outlook="likely")
    assert DC_MEDICAID_MANAGED_CARE.patient_cost(0.0, access) == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.2, float("nan"), float("inf"), "0.2", None])
def test_a_share_outside_0_to_1_is_refused(bad):
    """A malformed share must not produce a negative or inflated cost."""
    with pytest.raises(ValueError, match="cost_share must be a share") as refused:
        InsuranceContext(name="wild", cost_share=bad)
    assert repr(bad) not in str(refused.value)  # the plan is private
    with pytest.raises(ValueError, match=r"denial_rate\['likely'\] must be a share"):
        InsuranceContext(name="wild", cost_share=0.2, denial_rate={"likely": bad})


@pytest.mark.parametrize("rates", [{0.321: "likely"}, {"Likely 0.321": 0.5}])
def test_a_rate_for_no_known_outlook_is_refused_without_repeating_it(rates):
    with pytest.raises(ValueError, match="no coverage outlook") as refused:
        InsuranceContext(name="wild", cost_share=0.2, denial_rate=rates)
    assert "0.321" not in str(refused.value)


_INVENTED = {"likely": 0.123, "mixed": 0.432}

# Every way to change a dict, a list or an object, inherited methods included.
_CHANGES = [
    *(
        lambda rates, kind=kind, name=name, values=values: getattr(kind, name)(
            rates, *values
        )
        for kind in (dict, list, set)
        for name in dir(kind)
        for values in ((), (_INVENTED,), ("likely",), ("likely", 0.123), (0, 0.123))
    ),
    *(
        lambda rates, name=name, values=values: getattr(rates, name)(*values)
        for name in ("__init__", "__setitem__", "__ior__", "__iadd__", "__setstate__")
        for values in ((_INVENTED,), ("likely", 0.123), (0, 0.123))
    ),
    lambda rates: object.__setattr__(rates, "likely", 0.123),
    lambda rates: vars(rates).update(_INVENTED),
]


class _Grabber:
    """Tries to change whatever a comparison or a merge hands it."""

    def grab(self, other):
        for change in _CHANGES:
            with contextlib.suppress(Exception):
                change(other)
        return self

    __eq__ = __ne__ = __lt__ = __gt__ = __ror__ = __radd__ = grab
    __hash__ = None


@pytest.mark.parametrize("plan", [UNINSURED, DC_MEDICAID_MANAGED_CARE])
def test_nobody_can_change_a_plans_rates(plan):
    before = json.dumps(plan.denial_rate)
    by_comparison = [
        lambda rates: rates == _Grabber(),
        lambda rates: rates < _Grabber(),
        lambda rates: rates | _Grabber(),
        lambda rates: rates + _Grabber(),
    ]
    for change in (*_CHANGES, *by_comparison):
        with contextlib.suppress(Exception):
            change(plan.denial_rate)
        assert json.dumps(plan.denial_rate) == before
    assert all(type(pair) is tuple for pair in (plan.denial_rate, *plan.denial_rate))
    assert copy.deepcopy(plan) == pickle.loads(pickle.dumps(plan)) == plan
    rates = dict(plan.denial_rate)
    own = replace(plan, name="made-up plan", denial_rate=rates)
    rates["likely"] = 0.123
    assert own.denial_rate == plan.denial_rate


# --- effect on the ranking -------------------------------------------------


def test_apap_gets_cheaper_under_medicaid_and_supplements_do_not():
    """The whole point: covered DME repriced, cash-pay supplements untouched."""
    catalog = get_catalog()
    apap = catalog["apap_nightly"]
    mix_active = catalog["caakg_2000"]

    assert apap.effective_annual_cost(DC_MEDICAID_MANAGED_CARE) < (
        apap.effective_annual_cost(UNINSURED)
    )
    assert mix_active.effective_annual_cost(DC_MEDICAID_MANAGED_CARE) == pytest.approx(
        mix_active.effective_annual_cost(UNINSURED)
    )


def test_simulate_catalog_threads_insurance_through_to_cost():
    """simulate_catalog must actually use the insurance context it is given."""
    profile = _profile()
    retail = {r["id"]: r for r in simulate_catalog(profile, n_simulations=2_000)}
    covered = {
        r["id"]: r
        for r in simulate_catalog(
            profile, n_simulations=2_000, insurance=DC_MEDICAID_MANAGED_CARE
        )
    }
    assert (
        covered["apap_nightly"]["annual_cost"] < retail["apap_nightly"]["annual_cost"]
    )
    assert (
        covered["apap_nightly"]["effective_annual_cost"]
        < (retail["apap_nightly"]["effective_annual_cost"])
    )
    # The sticker price is still reported, so the discount stays auditable.
    assert (
        covered["apap_nightly"]["retail_annual_cost"]
        == (retail["apap_nightly"]["retail_annual_cost"])
    )
    # QALYs are a clinical quantity and must not move when only price changes.
    assert covered["apap_nightly"]["days"] == pytest.approx(
        retail["apap_nightly"]["days"]
    )


def test_a_plan_that_covers_a_product_cuts_its_price():
    """Made up: no plan covers a supplement capsule."""
    plan = InsuranceContext(cost_share=0.25, denial_rate={"likely": 0.2})
    entry = replace(
        CATALOG["nr_300"],
        access_profile=AccessProfile(tier="generic_rx", coverage_outlook="likely"),
    )
    cash, covered = (
        simulate_catalog_entry(
            entry, _profile(), n_simulations=64, insurance=insurance
        )[0]["shared_product"]
        for insurance in (None, plan)
    )
    for key in ("effective_annual_cost", "total_cost"):
        assert covered[key] == pytest.approx((0.8 * 0.25 + 0.2) * cash[key])


def test_supplement_prices_are_untouched_end_to_end():
    """A cash-pay supplement must cost the same under any insurance context."""
    profile = _profile()
    retail = {r["id"]: r for r in simulate_catalog(profile, n_simulations=2_000)}
    covered = {
        r["id"]: r
        for r in simulate_catalog(
            profile, n_simulations=2_000, insurance=DC_MEDICAID_MANAGED_CARE
        )
    }
    for item_id in ("caakg_2000", "glucosamine_sulfate_750", "l_theanine_200"):
        assert covered[item_id]["annual_cost"] == pytest.approx(
            retail[item_id]["annual_cost"]
        ), item_id


def test_qalys_are_invariant_to_insurance_across_the_catalog():
    profile = _profile()
    retail = {r["id"]: r for r in simulate_catalog(profile, n_simulations=2_000)}
    covered = {
        r["id"]: r
        for r in simulate_catalog(
            profile, n_simulations=2_000, insurance=DC_MEDICAID_MANAGED_CARE
        )
    }
    for item_id, row in retail.items():
        assert covered[item_id]["days"] == pytest.approx(row["days"]), item_id
