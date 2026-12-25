"""Product mappings must not make standalone sleep items disappear by row order."""

import os
import shutil
import sqlite3
from dataclasses import replace
from itertools import permutations

from optiqal.catalog import CATALOG
from optiqal.protocol_ground_up import (
    item_price,
    load_baseline,
    product_name,
    resolve_protocol_context,
)
from optiqal.sleep_stack import select_sleep_stack_universe


def test_catalog_mapping_row_order_preserves_sleep_stack_universe():
    """A separate glycine bottle cannot rename the entire Longevity Mix bundle."""
    rows = (
        ("glycine_2g", "Glycine 2g (NOW)"),
        ("creatine_5g", "Standalone creatine"),
        ("hyaluronic_acid_120", "Blueprint Longevity Mix"),
    )
    state_ids = [
        "glycine_2g",
        "creatine_5g",
        "hyaluronic_acid_120",
        "l_theanine_200",
        "caakg_2000",
        "trazodone_50mg",
    ]
    protocol_items = [{"id": item_id, "status": "taking"} for item_id in state_ids]
    first_result = None

    for order in permutations(rows):
        # Exercise actual SQLite insertion/iteration order without a disk DB.
        with sqlite3.connect(":memory:") as conn:
            conn.execute(
                "CREATE TABLE catalog_product_mappings "
                "(catalog_id TEXT, product_name TEXT)"
            )
            conn.executemany(
                "INSERT INTO catalog_product_mappings VALUES (?, ?)", order
            )
            baseline = {
                "supplying_products": dict(
                    conn.execute(
                        "SELECT catalog_id, product_name FROM catalog_product_mappings"
                    )
                )
            }

        supplying = {i: product_name(i, 0.0, baseline) for i in state_ids}
        assert supplying["glycine_2g"] == "Glycine 2g (NOW)"
        assert supplying["creatine_5g"] == "Standalone creatine"
        assert supplying["l_theanine_200"] == "Blueprint Longevity Mix"
        assert supplying["caakg_2000"] == "Blueprint Longevity Mix"

        # Only the mix has a price that its items share.
        products = {i: item_price(i, 0.0, baseline)[1] for i in state_ids}
        assert {i for i, product in products.items() if product} == {
            i for i, name in supplying.items() if name == "Blueprint Longevity Mix"
        }
        estimates = {i: {"_supplying_product": supplying[i]} for i in state_ids}
        result = select_sleep_stack_universe(protocol_items, estimates)
        assert result[0] == ["glycine_2g", "trazodone_50mg"]
        if first_result is None:
            first_result = result
        else:
            assert result == first_result


def test_a_product_on_record_for_an_item_outside_the_catalog_is_not_kept(tmp_path):
    """The baseline goes into the output file, and nothing prices by such a row."""
    database = tmp_path / "health.db"
    shutil.copy(os.environ["OPTIQAL_HEALTH_DB"], database)
    context = replace(resolve_protocol_context(None), health_db=database)
    before = load_baseline(context)["supplying_products"]
    with sqlite3.connect(database) as conn:
        conn.execute(
            "INSERT INTO catalog_product_mappings (catalog_id, product_name) "
            "VALUES ('made_up_item', 'Made-up product')"
        )
    assert load_baseline(context)["supplying_products"] == before
    assert before and before.keys() <= CATALOG.keys()
