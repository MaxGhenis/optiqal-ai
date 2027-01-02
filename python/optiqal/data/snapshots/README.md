# Runtime data snapshots

These committed files are the only source for the data blocks of `optiqal.lifecycle`
and `optiqal.population`. Each runtime snapshot has this shape:

```json
{
  "provenance": {
    "source": "...",
    "url": "...",
    "table": "...",
    "retrieved": "YYYY-MM-DD",
    "generator": "python -m optiqal.data_build.<module>",
    "version": 1,
    "sha256_of_data": "..."
  },
  "data": {}
}
```

The loader checks required provenance, the canonical data checksum, finite
non-negative runtime values, rate bounds, table shape, and numeric age order.
Do not render snapshot JSON with sorted keys: lexicographic sorting would put
age 100 before age 15 and fail the intentional monotonic-age check.

## Files and status

| File | Runtime blocks | Status |
| --- | --- | --- |
| `cdc_life_table.json` | `CDC_LIFE_TABLE` | The published US life table of 2024, males and females, by single year of age. |
| `reference_people.json` | `REFERENCE` | NHANES 2011 to March 2020. The 2026-12-29 build merges 21,652 adults into 20,440 weighted rows without survey numbers. The column order is in provenance. |
| `cause_fractions.json` | `CAUSE_FRACTIONS` | Transcribed approximation. No saved CDC WONDER query or export survives. |
| `meps_quality_weights.json` | `QUALITY_WEIGHTS`, `QUALITY_WEIGHT_STD`, `CONDITION_DECREMENTS` | Generated from the committed calibration; age 95 is separately labeled authored. |
| `vascular_death_shares.json` | `VASCULAR_DEATH_SHARES` | Deaths of 2024 by cause, sex and age group, from the text of a CDC report. |

## Regenerate or validate

From `python/`, after `uv sync`:

```bash
uv run python -m optiqal.data_build.meps_quality_weights
uv run python -m optiqal.data_build.cause_fractions
uv run python -m optiqal.data_build.cdc_life_table --source <folder>
uv run python -m optiqal.data_build.vascular_death_shares --source <text file>
uv run python -m optiqal.data_build.reference_people --source <folder>
```

Each module also takes `--check`, which writes nothing and exits non-zero on
drift. For MEPS that compares the committed bytes with a rebuild; for the others
it validates the pinned checksums:

```bash
uv run python -m optiqal.data_build.meps_quality_weights --check
uv run python -m optiqal.data_build.cdc_life_table --check
uv run python -m optiqal.data_build.cause_fractions --check
uv run python -m optiqal.data_build.vascular_death_shares --check
uv run python -m optiqal.data_build.reference_people --check
```

The MEPS command regenerates its snapshot from
`optiqal/data/meps/quality_weight_calibration.json`. The cause-fraction
command validates a pinned checksum and prints manual source-refresh steps. It doesn't
fetch or rewrite its historically transcribed values. The other three rebuild their
snapshots from files that one downloads first. Each module says which, and none of them
fetches anything. When the full
`fetch_meps.py` data-acquisition workflow is run in an environment with its
download and parquet tooling, it also rewrites the MEPS runtime snapshot after
updating the calibration artifact.

Changing a transcribed runtime value is a behavior change: update the source
evidence, snapshot, pinned checksum, dated behavior fixture, and downstream
goldens together in a dedicated number-changing PR.

The reference sample uses compact JSON with one group per line. Its weights and
squared weights support matching and effective counts. See
[Data provenance](../../../../docs/DATA_PROVENANCE.md#reference-people)
for units, coding and the separate NHANES 1999–2010 fit in
`optiqal/data_build/vascular_score.py`.
