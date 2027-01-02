"""What a published file may say about prices and private questions, read afresh.

``main`` compares its files with this right before it writes them
(``publishing.check_published``). A new process works it out from the source files: the
price list and the protocol file, and the list of products in the health database. So it
shares no value with the run that made the files, and a value changed there can't be
compared with itself. The new process is given no private answer, and it clears them and
closes the private logs as a published run does.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import protocol_ground_up as pgu
from .profile import Profile
from .publishing import (
    CHECKED_BASELINE_PARTS,
    UnsourcedOutputError,
    public_profile_answers,
    without_private_inputs,
)
from .self_report import PERSON_ENV


def read_public_sources(context: pgu.ProtocolContext) -> dict[str, Any]:
    """``public_sources`` for this context's files and public profile, from a new process."""
    request = {
        "protocol_json": str(context.protocol_json),
        "health_db": str(context.health_db) if context.health_db else None,
        "profile": public_profile_answers(context.profile),
    }
    package = str(Path(__file__).resolve().parents[1])
    path = os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH")]))
    # Without the current folder, where any file could pass for a module.
    environment = {**os.environ, "PYTHONPATH": path, "PYTHONSAFEPATH": "1"}
    environment.pop(PERSON_ENV, None)
    done = subprocess.run(
        [sys.executable, "-c", "from optiqal.public_sources import main; main()"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env=environment,
    )
    if done.returncode:
        # Its own message may repeat something from the health database.
        raise UnsourcedOutputError(
            "the public sources can't be read, so nothing was written"
        )
    return json.loads(done.stdout)


def public_sources(request: dict[str, Any]) -> dict[str, Any]:
    """The words about insurance, the prices, an unanswered profile and its baseline."""
    context = without_private_inputs(
        pgu.ProtocolContext(
            output_json=Path(os.devnull),
            output_md=Path(os.devnull),
            protocol_json=Path(request["protocol_json"]),
            health_db=Path(request["health_db"]) if request["health_db"] else None,
            profile=Profile(**request["profile"]),
        )
    )
    baseline = pgu.load_baseline(context)
    context = pgu.apply_profile_inputs(context, baseline)
    specs = pgu.build_specs(baseline, context)
    specs.update(pgu.build_additional_specs(baseline, context))
    prices = {}
    for item in pgu.load_protocol_items(context):
        item_id = item["id"]
        price, product, is_estimate = pgu.item_price(
            item_id, item["annual_cost"], baseline
        )
        years = pgu.resolve_stack_spec(specs[item_id], pgu.CATALOG[item_id]).qol_years

        def lifetime(yearly: float | None, years: float = years) -> float:
            return round(pgu.modeled_total_cost(yearly, years), 2)

        prices[item_id] = {
            "annual_cost": price,
            "sticker_annual_cost": price,
            "patient_annual_cost": price,
            "price_is_estimate": is_estimate,
            "modeled_total_cost": lifetime(price),
            "shared_product": product
            and {
                "name": product.name,
                "sticker_annual_cost": product.annual_cost,
                "annual_cost": product.annual_cost,
                "modeled_total_cost": lifetime(product.annual_cost),
            },
        }
    prior = pgu.hypertension_prevalence_prior(context.profile.age, context.profile.sex)
    return {
        "cost_perspective": pgu.cost_perspective_payload(context.insurance),
        "prices": prices,
        "resolved": vars(context.profile),
        "profile": {
            **public_profile_answers(context.profile),
            "genetic_profile": None,
            "systolic_bp": None,
            "egfr": None,
            "non_hdl": None,
            "has_vascular_disease": None,
            "has_hypertension": None,
            "hypertension_probability": prior["probability"],
            "taking_bp_medication": None,
            "alcohol_drinks_per_week": None,
        },
        "listed_items": sorted(pgu.listed_item_ids(context)),
        "baseline_parts": [name for name in baseline if not name.startswith("_")],
        "baseline": {name: baseline[name] for name in CHECKED_BASELINE_PARTS},
    }


def main() -> None:
    json.dump(public_sources(json.load(sys.stdin)), sys.stdout)
