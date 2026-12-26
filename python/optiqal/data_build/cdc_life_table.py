"""Build the life-table snapshot from the spreadsheets of the CDC.

Download ``Table02.xlsx`` (males) and ``Table03.xlsx`` (females) of United States Life
Tables, 2024 from :data:`SPREADSHEETS` into one folder and run from ``python/``::

    python -m optiqal.data_build.cdc_life_table --source <folder>

``--check`` writes nothing. It compares the committed table with its pinned checksum.
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from typing import Any, Optional, Sequence
from xml.etree import ElementTree

from optiqal.data_build._common import write_snapshot
from optiqal.snapshots import SnapshotError, data_checksum, load_snapshot, snapshot_dir

SNAPSHOT_NAME = "cdc_life_table"
EXPECTED_DATA_SHA256 = (
    "fe608c5a9db6bdb8a25734b1fa5f66baeb89b2d48f0844756cd33b0ef25707c5"
)
SPREADSHEETS = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/75-05/"
FILES = {
    "male": ("Table02.xlsx", "Table 2. Life table for males: United States, 2024"),
    "female": ("Table03.xlsx", "Table 3. Life table for females: United States, 2024"),
}
EXPECTED_AGES = tuple(range(101))
PROVENANCE = {
    "source": (
        "Arias, Xu and Tejada-Vera, United States Life Tables, 2024, NVSR 75(5), "
        "25 August 2026"
    ),
    "url": "https://www.cdc.gov/nchs/data/nvsr/nvsr75/nvsr75-05.pdf",
    "table": (
        "Table 2 (males) and Table 3 (females): probability of dying qx by single "
        "year of age, and life expectancy at 100"
    ),
    "retrieved": "2026-12-25",
    "generator": "python -m optiqal.data_build.cdc_life_table --source <folder>",
    "version": 1,
    "spreadsheets": SPREADSHEETS,
    "status": "final data",
    "rounding": "qx to the six decimals that the report prints, life expectancy to two",
}
_XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_rows(path: Path) -> list[dict[str, str]]:
    """The first sheet's rows as text, by the letter of the column."""
    with zipfile.ZipFile(path) as book:
        strings = [
            "".join(part.text or "" for part in item.iter(f"{_XML}t"))
            for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{_XML}row"):
        cells = {}
        for cell in row:
            value = cell.find(f"{_XML}v")
            if value is None or value.text is None:
                continue
            is_string = cell.get("t") == "s"
            column = re.sub(r"\d", "", cell.get("r", ""))
            cells[column] = strings[int(value.text)] if is_string else value.text
        rows.append(cells)
    return rows


def snapshot_data(rows_by_sex: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """The chances of dying by sex and age, and the years left at 100."""
    table: dict[str, dict[str, float]] = {}
    at_100: dict[str, float] = {}
    for sex, (_, title) in FILES.items():
        rows = rows_by_sex[sex]
        if rows[0].get("A", "").strip() != title:
            raise SnapshotError(f"{sex}: the sheet isn't {title!r}")
        table[sex] = {}
        for row in rows[1:]:
            # "40-41", with a dash of any kind, or "100 and over".
            age = re.match(r"(\d+)\s*(\D\s*\d+|and \w+)$", row.get("A", "").strip())
            if age is None:
                continue
            table[sex][age[1]] = round(float(row["B"]), 6)
            if age[1] == "100":
                at_100[sex] = round(float(row["G"]), 2)
        if tuple(map(int, table[sex])) != EXPECTED_AGES:
            raise SnapshotError(f"{sex}: the ages aren't 0 to 100, one by one")
    return {"life_table": table, "life_expectancy_at_100": at_100}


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
    action.add_argument("--source", type=Path, help="the folder with both spreadsheets")
    args = parser.parse_args(argv)
    if args.source is not None:
        rows = {sex: read_rows(args.source / name) for sex, (name, _) in FILES.items()}
        path = write_snapshot(
            snapshot_dir() / f"{SNAPSHOT_NAME}.json", PROVENANCE, snapshot_data(rows)
        )
        print(f"Wrote {path}")
        return
    validate_committed_snapshot()
    print("Validated the life table of 2024.")


if __name__ == "__main__":
    main()
