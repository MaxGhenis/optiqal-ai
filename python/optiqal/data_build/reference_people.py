"""Build the reference sample from the 2011–March 2020 public NHANES XPT files.

Download DEMO, BMX, SMQ, PAQ, DIQ, MCQ, BPX, BPQ, TCHOL, HDL and BIOPRO
for G, H, I and P_ (BPXO for the last round). See docs/DATA_PROVENANCE.md.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from optiqal.data_build._common import snapshot_payload
from optiqal.data_build._nhanes import complete, examine
from optiqal.snapshots import SnapshotError, data_checksum, load_snapshot, snapshot_dir

EXPECTED_DATA_SHA256 = (
    "9f908cf0bc3d301b59a48589b9276b3386d9e1256d71c17df23ddf39a52eb943"
)
PROVENANCE = {
    "source": "CDC NCHS, NHANES 2011–2012, 2013–2014, 2015–2016, 2017–March 2020",
    "url": "https://wwwn.cdc.gov/nchs/nhanes/",
    "table": "DEMO, BMX, SMQ, PAQ, DIQ, MCQ, BPX (BPXO), BPQ, TCHOL, HDL, BIOPRO. Complete adults aged 20 or older.",
    "retrieved": "2026-12-29",
    "generator": "python -m optiqal.data_build.reference_people --source <folder>",
    "version": 1,
    "columns": "female, age, BMI group, smoking, activity, diabetes, hypertension, vascular history, untreated systolic mm Hg, untreated non-HDL in half mmol/L, eGFR up to 60, BP medication, cholesterol fall in quarter mmol/L, sum of weights, sum of squared weights",
}


def people(folder):
    rounds = []
    for year in (2011, 2013, 2015, 2017):
        p = complete(examine(folder, year))
        high = (p.sbp >= 130) | (p.dbp >= 80) | (p.treated == 1)
        p["high"] = high.where(high | p.dbp.notna())
        p["weight"] *= 3.2 if year == 2017 else 2
        rounds.append(p.dropna(subset=["high"]))
    return pd.concat(rounds, ignore_index=True)


def snapshot_data(p, oldest):
    groups = p[
        [
            "female",
            "age",
            "weight_class",
            "smoke",
            "activity",
            "diabetes",
            "high",
            "known",
        ]
    ].astype(int)
    groups["pressure"] = (p.pressure / 10).round().astype(int) * 10
    groups["non_hdl"] = (2 * p.non_hdl).round().astype(int)
    groups["egfr"] = (p.egfr.clip(upper=60) / 15).round().astype(int) * 15
    groups["treated"] = p.treated.astype(int)
    groups["lowered"] = (4 * p.lowered).round().astype(int)
    # The second moment preserves the effective sample size through merging.
    keys = list(groups)
    groups["weight"] = p.weight / 100
    groups["squared"] = groups.weight**2
    rows = groups.groupby(keys, as_index=False).sum().round().astype(int)
    if (rows.weight <= 0).any():
        raise ValueError("Lost an examination weight")
    return {"count": len(p), "oldest": oldest, "rows": rows.values.tolist()}


def mean_age_of_the_oldest(rates):
    alive, everybody, years = 1.0, 0.0, 0.0
    for age in range(80, 101):
        everybody += alive
        years += alive * (age + 0.5)
        alive *= 1.0 - rates[age]
    return years / everybody


def validate_committed_snapshot():
    snapshot = load_snapshot("reference_people")
    if data_checksum(snapshot.data) != EXPECTED_DATA_SHA256:
        raise SnapshotError(f"{snapshot.path}: data does not match the pinned checksum")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source", type=Path)
    action.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        validate_committed_snapshot()
        return
    table = load_snapshot("cdc_life_table")
    oldest = {
        sex: mean_age_of_the_oldest(table.age_table("life_table", sex, maximum=1.0))
        for sex in ("male", "female")
    }
    data = snapshot_data(people(args.source), oldest)
    payload = snapshot_payload(PROVENANCE, data)
    # Keep the public file small and one group to a line for review.
    output = (
        json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
            "],[", "],\n["
        )
        + "\n"
    )
    path = snapshot_dir() / "reference_people.json"
    path.write_text(output, encoding="utf-8")
    print(
        data["count"],
        len(data["rows"]),
        path.stat().st_size,
        payload["provenance"]["sha256_of_data"],
    )


if __name__ == "__main__":
    main()
