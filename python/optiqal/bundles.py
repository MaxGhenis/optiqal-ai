"""
Product bundle definitions.

Maps catalog item IDs to purchasable products, enabling bundle-vs-separate
cost analysis. Items with annual_cost=0 in the catalog are typically bundled.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Dict, List

# Yearly price of a daily serving: package price / 30 servings * 365, rounded.
# Essential Capsules, Advanced Antioxidants and Longevity Mix are $49 each,
# bought once, in the US store on 2026-12-22
# (https://blueprint.bryanjohnson.com/collections/all-products); a subscription
# takes 5% to 15% off any of them. NAC+Ginger+Curcumin is no longer in that
# store: its $27 is an older price with no source on record.
# ``catalog.BUNDLE_ALLOCATIONS`` splits the same yearly prices across the
# ingredients.


@dataclass(frozen=True)
class Bundle:
    """A purchasable product containing multiple catalog items."""

    id: str
    name: str
    annual_cost: float  # USD/yr
    item_ids: tuple  # CatalogEntry IDs in this bundle (tuple for frozen)

    @property
    def monthly_cost(self) -> float:
        return self.annual_cost / 12


BUNDLES: Dict[str, Bundle] = {}


def _add(bundle: Bundle) -> None:
    BUNDLES[bundle.id] = bundle


_add(
    Bundle(
        "blueprint_essential_capsules",
        "Blueprint Essential Capsules",
        596,
        (
            "vitamin_d_2000",
            "nr_300",
            "fisetin_100",
            "boron_3",
            "lithium_1mg_orotate",
            "spermidine_10",
            "luteolin_100",
            "broccoli_seed_200",
            "ubiquinol_50",
        ),
    )
)
_add(
    Bundle(
        "blueprint_advanced_antioxidants",
        "Blueprint Advanced Antioxidants",
        596,
        (
            "vitamin_k2",
            "lutein_zeaxanthin",
            "astaxanthin_12",
            "lycopene_15",
        ),
    )
)
_add(
    Bundle(
        "blueprint_longevity_mix",
        "Blueprint Longevity Mix",
        596,
        (
            "caakg_2000",
            "taurine_500_topup",
            "creatine_5g",
            "glycine_2g",
            "l_lysine_1000",
            "glucosamine_sulfate_750",
            "glutathione_250",
            "hyaluronic_acid_120",
            "l_theanine_200",
            "magnesium_citrate_150",
            "vitamin_c_500_extra",
        ),
    )
)
_add(
    Bundle(
        "blueprint_nac_ginger_curcumin",
        "Blueprint NAC+Ginger+Curcumin",
        329,
        (
            "nac_1200",
            "ginger_400",
            "curcumin_250",
        ),
    )
)


def shared_product_costs(
    item_ids: Iterable[str],
    rows: Mapping[str, Mapping[str, Any]],
    key: str,
) -> dict[str, float]:
    """Cost of each shared product a set of items needs, charged once.

    ``rows`` maps an item to its result row. A row's ``shared_product`` is the
    product that supplies the item (``None``: it is bought on its own), with a
    ``name`` and the product's whole price under the same ``key`` as the row's
    own. A product is bought for as long as the longest-modeled item it
    supplies, so dropping one saves nothing while another needs it for as long.
    """
    costs: dict[str, float] = {}
    for item_id in item_ids:
        product = rows[item_id].get("shared_product")
        if product:
            name = str(product["name"])
            costs[name] = max(costs.get(name, 0.0), float(product[key]))
    return costs


def marginal_purchase_cost(
    selected: Iterable[str],
    candidate: str,
    rows: Mapping[str, Mapping[str, Any]],
    key: str,
) -> float:
    """What buying ``candidate`` adds to the cost of the ``selected`` items."""
    product = rows[candidate].get("shared_product")
    if not product:
        return float(rows[candidate].get(key) or 0.0)
    paid = shared_product_costs(selected, rows, key).get(str(product["name"]), 0.0)
    return max(float(product[key]) - paid, 0.0)


def purchase_cost(
    item_ids: Iterable[str],
    rows: Mapping[str, Mapping[str, Any]],
    key: str,
    *,
    held: Iterable[str] = (),
) -> float:
    """What buying a set of items costs: own prices, plus each product once.

    With ``held``, it is what the set adds to the cost of those items, which are
    paid for already, products included. Summed exactly, so the same purchases cost
    the same in any order, and a change that buys nothing else costs exactly 0.
    """
    held = list(held)
    item_ids = [item_id for item_id in item_ids if item_id not in held]
    paid = shared_product_costs(held, rows, key)
    products = shared_product_costs([*held, *item_ids], rows, key)
    return math.fsum(
        [
            *(
                float(rows[item_id].get(key) or 0.0)
                for item_id in item_ids
                if not rows[item_id].get("shared_product")
            ),
            *(cost - paid.get(name, 0.0) for name, cost in products.items()),
        ]
    )


def recommend_bundles(
    selected_ids: List[str],
    item_results: Dict[str, dict],
    stack_qaly_fn: Callable[[List[str]], float],
    stack_cost_fn: Callable[[List[str]], float],
    stack_annual_cost_fn: Callable[[List[str]], float],
    wtp: float = 200_000,
) -> List[dict]:
    """
    Say whether each product the selected items need is worth its price.

    A product is weighed the way the portfolio weighs any purchase: the value
    of the whole selection, less the value of the selection without the items
    the product supplies, against the cost the same change saves. An item with
    a price of its own is bought on its own, so no product supplies it. A
    product's other ingredients come with it and are not weighed, harms included.

    Args:
        selected_ids: IDs of items selected by portfolio optimizer
        item_results: Per-item simulation results keyed by ID
        stack_qaly_fn: Total QALYs of a set of items
        stack_cost_fn: Discounted lifetime cost of a set of items
        stack_annual_cost_fn: Yearly cost of a set of items
        wtp: Willingness-to-pay per QALY ($/QALY)

    Returns:
        List of dicts with bundle analysis, sorted by net value
    """
    results = []
    for bundle in BUNDLES.values():
        supplied = [
            item_id
            for item_id in selected_ids
            if (item_results[item_id].get("shared_product") or {}).get("name")
            == bundle.name
        ]
        if not supplied:
            continue
        rest = [item_id for item_id in selected_ids if item_id not in supplied]
        value = (stack_qaly_fn(list(selected_ids)) - stack_qaly_fn(rest)) * wtp
        total_cost = stack_cost_fn(list(selected_ids)) - stack_cost_fn(rest)
        net = value - total_cost
        results.append(
            {
                "bundle_id": bundle.id,
                "bundle_name": bundle.name,
                "annual_cost": stack_annual_cost_fn(list(selected_ids))
                - stack_annual_cost_fn(rest),
                "total_cost": total_cost,
                "selected_items": supplied,
                "n_selected": len(supplied),
                "n_total": len(bundle.item_ids),
                "combined_value": value,
                "net_value": net,
                "worth_it": net > 0,
            }
        )

    results.sort(key=lambda x: x["net_value"], reverse=True)
    return results
