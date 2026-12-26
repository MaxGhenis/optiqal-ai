"""Write the home page's example ranking, from the model.

The page shows ``src/lib/home-example.json``. Run this from ``python/``:

    uv run --all-extras python scripts/build_home_example.py
    uv run --all-extras python scripts/build_home_example.py --live

A merge to ``main`` publishes the page, but the site's calculator keeps the model that
was deployed last. While that is an older one than this repository's, use ``--live``:
the example is then the calculator's own answer. Before the next model deploy, run it
without ``--live``; ``scripts/deploy-vercel.mjs production`` refuses to start until
then. From then on ``tests/test_home_example.py`` fails when the model no longer gives
these numbers.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

from optiqal.web_api import build_frontier_response

LIVE = "https://optiqal.ai/api/frontier"
OUT = Path(__file__).resolve().parents[2] / "src/lib/home-example.json"

# Made up. The page describes the person with these words.
PERSON = "A mostly sedentary 60-year-old man with high blood pressure (92 kg, 176 cm)"
REQUEST = {
    "profile": {
        "age": 60,
        "sex": "male",
        "weight_kg": 92,
        "height_cm": 176,
        "smoker": False,
        "has_diabetes": False,
        "has_hypertension": True,
        "activity_level": "sedentary",
        "sleep_hours_per_night": 7,
    },
    # As the analysis form sends it, with nothing else filled in about sleep.
    "sleep_metrics": {"duration_hours": 7},
}
STEPS = 3


def home_example() -> dict[str, Any]:
    """The first steps that this repository's model gives this person."""
    return example_from(build_frontier_response(REQUEST))


def live_example() -> dict[str, Any]:
    """The same from the calculator on the live site, with where and when."""
    request = urllib.request.Request(
        LIVE,
        data=json.dumps(REQUEST).encode(),
        headers={"content-type": "application/json", "user-agent": "optiqal-example"},
    )
    with urllib.request.urlopen(request, timeout=120) as answer:
        example = example_from(json.load(answer))
    taken_from = f"{LIVE} on {date.today().isoformat()}"
    return {"taken_from": taken_from, "request": REQUEST, **example}


def example_from(response: dict[str, Any]) -> dict[str, Any]:
    """The rows that the page shows of one answer."""
    items = {item["id"]: item for item in response["items"]}
    rows = []
    for step in response["frontier"][:STEPS]:
        item = items[step["added_intervention"]]
        low, high = item["net_days_ci"]
        rows.append(
            {
                "name": step["added_name"],
                "category": item["display_category"],
                "days": step["marginal_days"],
                # Without a range, every simulation gave the same number, and a chance
                # of 100% would say more than the model knows.
                "p_benefit": None if low == high else item["p_benefit"],
                "annual_cost": item["annual_cost"],
            }
        )
    return {"person": PERSON, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="ask the live calculator")
    example = live_example() if parser.parse_args().live else home_example()
    OUT.write_text(json.dumps(example, indent=2) + "\n")
