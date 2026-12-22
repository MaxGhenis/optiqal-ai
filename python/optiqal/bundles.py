"""
Product bundle definitions.

Maps catalog item IDs to purchasable products, enabling bundle-vs-separate
cost analysis. Items with annual_cost=0 in the catalog are typically bundled.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Dict, List

# Yearly price of a daily serving: package price / 30 servings * 365, rounded.
# Package prices, US store, checked 2026-12-22
# (https://blueprint.bryanjohnson.com/collections/all-products): Essential
# Capsules $49, Advanced Antioxidants $49, Longevity Mix $49 ($44.10 with 10%
# off for autoship, the price used here). NAC+Ginger+Curcumin $27 is the price
# this file already carried. ``catalog.BUNDLE_ALLOCATIONS`` splits the same
# yearly prices across the ingredients.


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
        537,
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
    supplies, so dropping one ingredient saves nothing while another needs it.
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
) -> float:
    """What buying a set of items costs: own prices, plus each product once."""
    item_ids = list(item_ids)
    own = sum(
        float(rows[item_id].get(key) or 0.0)
        for item_id in item_ids
        if not rows[item_id].get("shared_product")
    )
    return own + sum(shared_product_costs(item_ids, rows, key).values())


def get_item_to_bundle_map() -> Dict[str, str]:
    """Return mapping from catalog item ID to bundle ID."""
    result = {}
    for bundle in BUNDLES.values():
        for item_id in bundle.item_ids:
            result[item_id] = bundle.id
    return result


def recommend_bundles(
    selected_ids: List[str],
    item_results: Dict[str, dict],
    horizon_years: float = 40,
) -> List[dict]:
    """
    Analyze which bundles are worth buying given selected items.

    For each bundle, computes:
    - Which selected items it contains
    - Combined value of those items before any price: the bundle's own price
      is what is weighed against it
    - Whether the bundle is worth buying vs cost

    Args:
        selected_ids: IDs of items selected by portfolio optimizer
        item_results: Per-item simulation results keyed by ID
        horizon_years: Planning horizon for total cost

    Returns:
        List of dicts with bundle analysis, sorted by net value
    """
    selected_set = set(selected_ids)
    results = []

    for bundle in BUNDLES.values():
        overlap = [iid for iid in bundle.item_ids if iid in selected_set]
        if not overlap:
            continue

        value_sum = sum(
            item_results[iid]["gross_value"] + item_results[iid]["total_cost"]
            for iid in overlap
            if iid in item_results
        )
        total_cost = bundle.annual_cost * horizon_years
        net = value_sum - total_cost
        worth_it = value_sum > total_cost

        results.append(
            {
                "bundle_id": bundle.id,
                "bundle_name": bundle.name,
                "annual_cost": bundle.annual_cost,
                "total_cost": total_cost,
                "selected_items": overlap,
                "n_selected": len(overlap),
                "n_total": len(bundle.item_ids),
                "combined_value": value_sum,
                "net_value": net,
                "worth_it": worth_it,
            }
        )

    results.sort(key=lambda x: x["net_value"], reverse=True)
    return results
