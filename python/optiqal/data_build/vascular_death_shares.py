"""Build the vascular death counts from the text of a CDC report.

Download the report at :data:`PROVENANCE`'s address, turn it into text with
``pdftotext -layout`` and run from ``python/``::

    python -m optiqal.data_build.vascular_death_shares --source <text file>

``--check`` writes nothing. It compares the committed counts with their pinned
checksum.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Optional, Sequence

from optiqal.data_build._common import write_snapshot
from optiqal.snapshots import SnapshotError, data_checksum, load_snapshot, snapshot_dir

SNAPSHOT_NAME = "vascular_death_shares"
EXPECTED_DATA_SHA256 = (
    "dd881771c5fb293d292d0fdf55a633d74ca9b7472142e941376d81de4d37421b"
)
# The adult age groups for which the report lists both causes, as it names them.
AGE_GROUPS = {
    "25-34": "25–34",
    "35-44": "35–44",
    "45-54": "45–54",
    "55-64": "55–64",
    "65-74": "65–74",
    "75-84": "75–84",
    "85+": "85 and older",
}
CAUSES = {
    "all_causes": "All causes",
    "heart": "Diseases of heart",
    "stroke": "Cerebrovascular diseases",
}
PROVENANCE = {
    "source": (
        "Tejada-Vera, Bastian and Miniño, Deaths: Leading Causes for 2024, NVSR 75(7), "
        "22 September 2026"
    ),
    "url": "https://www.cdc.gov/nchs/data/nvsr/nvsr75/nvsr75-07.pdf",
    "table": "Table 1; all races, all origins, by sex and age group",
    "retrieved": "2026-12-25",
    "generator": (
        "python -m optiqal.data_build.vascular_death_shares --source <text file>"
    ),
    "version": 1,
    "causes": (
        "heart is heart disease (ICD-10 I00-I09, I11, I13, I20-I51) and stroke is "
        "cerebrovascular disease (I60-I69), as the underlying cause"
    ),
    "status": "final data",
}


def snapshot_data(text: str) -> dict[str, Any]:
    """The counts by sex, cause and age group from the report's text."""
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for sex in ("male", "female"):
        counts[sex] = {cause: {} for cause in CAUSES}
        for group, name in AGE_GROUPS.items():
            head = re.search(
                rf"^\s*All races, all origins, {sex}, {name}\s*$", text, re.M
            )
            if head is None:
                raise SnapshotError(f"no table for {sex}, {name}")
            rest = text[head.end() :]
            following = re.search(r"^\s*(All races|White|Black), ", rest, re.M)
            rows = rest[: following.start()] if following else rest
            for cause, label in CAUSES.items():
                # The rank, the cause, its codes, and then deaths, percent and rate.
                row = re.search(
                    rf"{label}\b.*?([\d,]+)\s+[\d.]+\s+[\d,.]+\s*$", rows, re.M
                )
                if row is None:
                    raise SnapshotError(f"no row {label!r} for {sex}, {name}")
                counts[sex][cause][group] = int(row[1].replace(",", ""))
    return {"deaths_2024": counts}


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
    action.add_argument("--source", type=Path, help="the report's text")
    args = parser.parse_args(argv)
    if args.source is not None:
        path = write_snapshot(
            snapshot_dir() / f"{SNAPSHOT_NAME}.json",
            PROVENANCE,
            snapshot_data(args.source.read_text(encoding="utf-8")),
        )
        print(f"Wrote {path}")
        return
    validate_committed_snapshot()
    print("Validated the vascular death counts against their checksum.")


if __name__ == "__main__":
    main()
