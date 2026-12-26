"""Build the vascular death counts from a saved CDC answer.

The counts are the national 2019 rows of data.cdc.gov dataset ezfr-g6hf, added up
over the twelve months. Save the answer of :data:`QUERY_URL` as a file and run from
``python/``::

    python -m optiqal.data_build.vascular_death_shares --source <file>

``--check`` writes nothing. It compares the committed counts with their pinned
checksum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from optiqal.data_build._common import write_snapshot
from optiqal.snapshots import SnapshotError, data_checksum, load_snapshot, snapshot_dir

SNAPSHOT_NAME = "vascular_death_shares"
EXPECTED_DATA_SHA256 = (
    "7a4a4be2912f34221f689d05103ca0dfed364e9da318e14703b4c90789af7d0b"
)
QUERY_URL = (
    "https://data.cdc.gov/resource/ezfr-g6hf.json?$select=agegroup,count(*) as months,"
    "sum(allcause) as allcause,sum(diseases_of_heart_i00_i09) as heart,"
    "sum(cerebrovascular_diseases) as stroke"
    "&$where=date_of_death_year=2019 and hhsregion='United States'&$group=agegroup"
)
# The adult age groups, as the dataset names them.
AGE_GROUPS = {
    "15-24": "15-24 years",
    "25-34": "25-34 years",
    "35-44": "35-44 years",
    "45-54": "45-54 years",
    "55-64": "55-64 years",
    "65-74": "65-74 years",
    "75-84": "75-84 years",
    "85+": "85 years and over",
}
PROVENANCE = {
    "source": (
        "CDC NCHS, AH Monthly Provisional Counts of Deaths by Age Group and HHS "
        "region for Select Causes of Death, 2019-2021"
    ),
    "url": "https://data.cdc.gov/resource/ezfr-g6hf",
    "table": (
        "ezfr-g6hf; rows of hhsregion 'United States' for 2019, both sexes, added up "
        "over 12 months"
    ),
    "retrieved": "2026-12-25",
    "generator": "python -m optiqal.data_build.vascular_death_shares --source <file>",
    "version": 1,
    "query": QUERY_URL,
    "causes": (
        "heart is heart disease (ICD-10 I00-I09, I11, I13, I20-I51) and stroke is "
        "cerebrovascular disease (I60-I69), as the underlying cause"
    ),
    "status": "provisional counts, analysed by CDC on 2021-08-25",
}


def snapshot_data(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The counts by age group and cause from the rows of the CDC answer."""
    by_group = {row["agegroup"]: row for row in rows}
    counts: dict[str, dict[str, int]] = {"all_causes": {}, "heart": {}, "stroke": {}}
    for group, name in AGE_GROUPS.items():
        row = by_group[name]
        if int(row["months"]) != 12:
            raise SnapshotError(f"{name}: {row['months']} months, and a year has 12")
        for cause, field in (
            ("all_causes", "allcause"),
            ("heart", "heart"),
            ("stroke", "stroke"),
        ):
            counts[cause][group] = int(row[field])
    return {"deaths_2019": counts}


def validate_committed_snapshot() -> None:
    snapshot = load_snapshot(SNAPSHOT_NAME)
    if data_checksum(snapshot.data) != EXPECTED_DATA_SHA256:
        raise SnapshotError(f"{snapshot.path}: data does not match the pinned checksum")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--check", action="store_true", help="validate the committed snapshot only"
    )
    action.add_argument("--source", type=Path, help="a saved answer of the CDC query")
    args = parser.parse_args(argv)
    if args.source is not None:
        rows = json.loads(args.source.read_text(encoding="utf-8"))
        path = write_snapshot(
            snapshot_dir() / f"{SNAPSHOT_NAME}.json", PROVENANCE, snapshot_data(rows)
        )
        print(f"Wrote {path}")
        return
    validate_committed_snapshot()
    print("Validated the vascular death counts against their checksum.")


if __name__ == "__main__":
    main()
