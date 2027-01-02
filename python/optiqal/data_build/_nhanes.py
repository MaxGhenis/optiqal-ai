"""Common examination and questionnaire definitions for the fit and reference sample."""

from pathlib import Path

import numpy as np
import pandas as pd

from optiqal import risk_measurements as limits


def _minutes(p, asked, days, minutes):
    known = p[days].between(0, 7) & p[minutes].between(0, 1000)
    return (p[days] * p[minutes]).where(known & p[asked].eq(1)).mask(p[asked].eq(2), 0)


def _activity(p, individual):
    if individual is None:
        return (
            2 * _minutes(p, "PAQ650", "PAQ655", "PAD660")
            + _minutes(p, "PAQ665", "PAQ670", "PAD675")
            + _minutes(p, "PAQ635", "PAQ640", "PAD645")
        ).round(1)
    # Through 2006 each leisure activity has its own row, over the last 30 days.
    i = individual
    valid = i.PADTIMES.between(0, 400) & i.PADDURAT.between(0, 900) & i.PADLEVEL.notna()
    rec = (
        (i.PADTIMES * i.PADDURAT * np.where(i.PADLEVEL == 2, 2, 1) * 7 / 30)
        .where(valid)
        .groupby(level=0)
        .sum(min_count=1)
        .reindex(p.index)
    )
    none = p.PAD200.between(2, 3) & p.PAD320.between(2, 3)
    rec = rec.mask(rec.isna() & none, 0)
    frequency = p.PAQ050U.map({1: 7, 2: 1}).fillna(7 / 30)
    valid = p.PAQ050Q.between(0, 400) & p.PAD080.between(0, 600) & p.PAQ050U.notna()
    travel = (
        (p.PAQ050Q * p.PAD080 * frequency)
        .where(valid & p.PAD020.eq(1))
        .mask(p.PAD020.isin([2, 3]), 0)
    )
    return rec.round(1) + travel.round(1)


def examine(folder: Path, year: int) -> pd.DataFrame:
    """Read a round. The survey number is used only to join its files."""
    suffix = "" if year == 1999 else "_" + chr(ord("A") + (year - 1999) // 2)

    def read(name):
        root = (
            folder
            if year >= 2011 or name.startswith("PAQ")
            else folder / "raw-1999-2010"
        )
        stem = "P_" + name if year == 2017 else name + suffix
        return pd.read_sas(root / f"{stem}.xpt", format="xport").set_index("SEQN")

    demo = read("DEMO")
    weight = demo["WTMECPRP" if year == 2017 else "WTMEC2YR"]
    demo = demo[(demo.RIDAGEYR >= 20) & (weight > 1e-10)]
    p = pd.DataFrame(
        dict(
            age=demo.RIDAGEYR,
            female=demo.RIAGENDR.map({1: 0, 2: 1}),
            weight=weight.loc[demo.index],
        )
    )
    p["bmi"] = read("BMX").BMXBMI
    sm = read("SMQ")
    p["smoke"] = (
        sm.SMQ040.map({1: 2, 2: 2, 3: 1}).where(sm.SMQ020 == 1).mask(sm.SMQ020 == 2, 0)
    )
    p["minutes"] = _activity(read("PAQ"), read("PAQIAF") if year < 2007 else None)
    p["diabetes"] = read("DIQ").DIQ010.map({1: 1, 2: 0, 3: 0})
    history = read("MCQ")[["MCQ160" + c for c in "BCDEF"]]
    p["known"] = (
        history.eq(1).any(axis=1).astype(float).where(history.isin([1, 2]).any(axis=1))
    )
    bp = read("BPXO" if year == 2017 else "BPX")
    for field, part in [("sbp", "SY"), ("dbp", "DI")]:
        values = bp.filter(regex=f"^BPXO?{part}[1-4]$")
        p[field] = values.where(values > 1e-10).mean(axis=1)
    q = read("BPQ")
    tx = q.BPQ050A.map({1: 1, 2: 0})
    p["treated"] = tx.mask(tx.isna() & q.BPQ020.isin([1, 2]), 0)
    p["statin"] = q.BPQ100D.eq(1).astype(float).reindex(p.index, fill_value=0)
    if year < 2005:
        lipid = read("LAB13" if year == 1999 else "L13")
        bio = read("LAB18" if year == 1999 else "L40")
        p["tc"] = lipid.LBXTC
    else:
        lipid = read("HDL")
        bio = read("BIOPRO")
        p["tc"] = read("TCHOL").LBXTC
    p["hdl"] = (
        lipid[[c for c in ("LBDHDL", "LBXHDD", "LBDHDD") if c in lipid]]
        .bfill(axis=1)
        .iloc[:, 0]
    )
    cr = bio["LBXSCR" if "LBXSCR" in bio else "LBDSCR"]
    if year == 1999:
        cr = 0.147 + 1.013 * cr
    if year == 2005:
        cr = -0.016 + 0.978 * cr
    p["creatinine"] = cr
    # The analysis tables kept six significant figures.
    if year < 2011:
        for field in ("weight", "sbp", "creatinine"):
            p[field] = p[field].map(lambda x: float(f"{x:.6g}"))
    r = p.creatinine / np.where(p.female, 0.7, 0.9)
    p["egfr"] = (
        142
        * np.minimum(r, 1) ** np.where(p.female, -0.241, -0.302)
        * np.maximum(r, 1) ** -1.2
        * 0.9938**p.age
        * np.where(p.female, 1.012, 1)
    ).clip(*limits.EGFR)
    p["weight_class"] = np.digitize(p.bmi, [25, 30, 35])
    p["activity"] = np.digitize(p.minutes, [0.01, 150, 300])
    return p


def complete(p):
    p = p.dropna(
        subset=[
            "age",
            "female",
            "weight",
            "bmi",
            "smoke",
            "minutes",
            "diabetes",
            "known",
            "treated",
            "tc",
            "hdl",
            "sbp",
            "egfr",
        ]
    ).copy()
    total = p.tc.clip(*limits.TOTAL_CHOLESTEROL)
    untreated = total / np.where(p.statin, 0.8, 1.0)
    p["non_hdl"] = (untreated - p.hdl.clip(*limits.HDL)) * 0.02586
    p["lowered"] = (untreated - total) * 0.02586
    p["pressure"] = p.sbp.clip(*limits.SYSTOLIC) + limits.BP_DRUG_FALL * p.treated
    return p
