"""Write the home page's example ranking, from the model.

The page shows ``src/lib/home-example.json``. ``tests/test_home_example.py`` fails
when the model no longer gives these numbers. Then run, from ``python/``:

    uv run --all-extras python scripts/build_home_example.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from optiqal.web_api import build_frontier_response

OUT = Path(__file__).resolve().parents[2] / "src/lib/home-example.json"

# Made up. The page describes the person with these words.
PERSON = "A 60-year-old man with high blood pressure who is mostly sedentary"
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
    """The first steps that the site's own ranking gives this person."""
    response = build_frontier_response(REQUEST)
    items = {item["id"]: item for item in response["items"]}
    rows = []
    for step in response["frontier"][:STEPS]:
        item = items[step["added_intervention"]]
        rows.append(
            {
                "name": step["added_name"],
                "category": item["display_category"],
                "days": step["marginal_days"],
                "p_benefit": item["p_benefit"],
                "annual_cost": item["annual_cost"],
            }
        )
    return {"person": PERSON, "rows": rows}


if __name__ == "__main__":
    OUT.write_text(json.dumps(home_example(), indent=2) + "\n")
