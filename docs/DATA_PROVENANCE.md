# Data provenance

This document records the source, location, and consumer of each data asset the
Optiqal Python engine depends on, and flags the assets whose provenance is
incomplete. Every entry below was verified against the file it describes.

## Summary

| Asset | Source | Location | Consumed by | Provenance |
| --- | --- | --- | --- | --- |
| Life table | CDC NCHS, *United States Life Tables, 2024*, NVSR 75(5), Tables 2 and 3 | `python/optiqal/data/snapshots/cdc_life_table.json` | lifecycle | Generated from the published spreadsheets |
| Reference people | CDC NCHS, NHANES 2011 to March 2020, public files | `python/optiqal/data/snapshots/reference_people.json` | `python/optiqal/population.py` | Generated from the public files |
| Cause fractions | Transcribed approximation attributed to CDC WONDER 2021; no saved query or export | `python/optiqal/data/snapshots/cause_fractions.json` | Three-pathway calculator and approximate attribution of all-cause effects | Historical query absent |
| Vascular death counts | CDC NCHS, *Deaths: Leading Causes for 2024*, NVSR 75(7), Table 1 | `python/optiqal/data/snapshots/vascular_death_shares.json` | Two-cause survival and vascular item effects | Generated from the report's text |
| MEPS quality weights | Committed AHRQ MEPS 2019–2022 calibration, SF-12→EQ-5D (Franks 2004), plus an authored age-95 anchor | `python/optiqal/data/snapshots/meps_quality_weights.json`; calibration artifact in `python/optiqal/data/meps/` | lifecycle | Generated from calibration; authored value labeled |
| Disability weights | Haagsma et al. (GBD-style), ECDC PDF | `python/optiqal/reference_case.py` | reference-case utilities | Documented in code |
| `baselines.json` | Derived from the life-table and quality-weight snapshots | `python/optiqal/data/baselines.json` | lifecycle, `scripts/precompute_baselines.py` | Derived |
| `condition_joint_distribution.json` | Comment said "from MEPS"; no embedded source | Removed at `9bbbabaa` | nothing (its only reader, `markov.py`, was deleted) | Gap closed by removal |
| Raw MEPS parquet (5 files) | AHRQ MEPS Full-Year Consolidated | Removed at `9bbbabaa`; `fetch_meps.py` re-downloads on demand | nothing at runtime | Gap closed by removal |

---

## Runtime snapshot pattern

`python/optiqal/lifecycle.py` contains no lifecycle data tables. It loads four
committed JSON snapshots through `python/optiqal/snapshots.py` at import, and
`python/optiqal/population.py` loads a fifth. Three of them
retain the public names `CDC_LIFE_TABLE`, `CAUSE_FRACTIONS`, `QUALITY_WEIGHTS`,
`QUALITY_WEIGHT_STD`, and `CONDITION_DECREMENTS`. The fourth gives
`VASCULAR_DEATH_SHARES`, and the fifth `REFERENCE`.

Every snapshot has a `provenance` block (`source`, `url`, `table`, `retrieved`,
`generator`, and schema `version`) and a `data` block. It also carries the sha256
of a canonical serialization of `data`, in which every numeric leaf is rendered as
a float: the loader reads all numbers through `float()`, so `1` and `1.0` are one
value to the engine and must be one checksum. The loader names the file and raises
at import for a missing or malformed file, incomplete provenance, checksum drift,
NaN/Infinity, a float literal that overflows to infinity during parsing, a
negative or out-of-range runtime value, non-monotone age keys, or an age table
or age-row table that has lost or gained an anchor. `lifecycle.py` pins all three
age sets explicitly as `LIFE_TABLE_AGES` (0 to 100), `QUALITY_WEIGHT_AGES`
(8 ages), and `CAUSE_FRACTION_AGES` (6 ages), so a snapshot that drops a row fails
at import rather than being clamped or interpolated across the hole. The
cause-fraction pin is not redundant with the row-sum check: dropping a whole age
leaves every remaining row summing to 1.0. The dated fixture
`python/tests/fixtures/lifecycle_constants_2026-09-04.json` proves that the cause
fractions and quality weights equal the former literals at absolute tolerance `1e-12`.

Run the commands from `python/` after `uv sync`:

```bash
uv run python -m optiqal.data_build.meps_quality_weights
uv run python -m optiqal.data_build.cause_fractions
uv run python -m optiqal.data_build.cdc_life_table --check
uv run python -m optiqal.data_build.vascular_death_shares --check
uv run python -m optiqal.data_build.reference_people --check
```

The MEPS command rewrites its snapshot from the committed calibration artifact.
The cause-fraction command validates a pinned checksum and prints manual
source-refresh steps; it does not claim an automatic fetch or rewrite values
whose derivation is absent. The last three rebuild their snapshots from files that
one downloads first (`--source`); each module says which. Each snapshot repeats its
command in `provenance.generator`.

All five accept `--check`, which writes nothing and exits non-zero on drift; for
MEPS that compares the committed bytes against a rebuild. Use it to audit the
snapshots without regenerating them.

## Life table

- **Source.** Arias, Xu and Tejada-Vera, *United States Life Tables, 2024*, NVSR 75(5),
  25 August 2026, final data: Table 2 (males) and Table 3 (females), the column `qx` by
  single year of age. The values come from the report's spreadsheets and are rounded to
  the six decimals that it prints.
- **From 100 on.** The tables end with one row for everybody of 100 and older, in which
  all die. The web baseline goes to 110, or to ten years past the person's age if that is
  later. So from 100 on, the engine's table has one chance for every year, such that the years left at 100 are those of the tables (2.02 and 2.28) if
  the year of death counts half: 0.397 for men and 0.360 for women. That is a judgment. It
  is the table's chance: a person's own still changes with the average of those alive. The
  web page counts in full every year that a person starts, so it shows half a year more.
- **What it replaced.** Until December 2026 the engine used values for 22 ages without a
  source. Between 20 and 95 they were 0.78 to 1.25 times those of 2024: mostly too high
  from 45 to 80, and too low from 85 on.
- **Consumer and determinism.** `lifecycle.annual_death_rates` reads one value for each
  whole age. Nothing is interpolated.

## Fit of the vascular score

The 2026-12-29 build uses [CDC NHANES](https://wwwn.cdc.gov/nchs/nhanes/)
and the [NCHS public linked mortality files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm)
through 2019. Run `python -m optiqal.data_build.vascular_score <folder>`
from `python/` to print the fitted coefficients and standard errors. The engine
uses the published precision in [the equations](methodology.md#what-goes-into-the-ratios).

- Use 1999–2000 through 2009–2010 (no suffix, then B through F). In
  `raw-1999-2010/` put DEMO, BMX, SMQ, DIQ, MCQ, BPQ, BPX and the laboratory
  XPTs. The labs are LAB13 and LAB18 in 1999, L13 and L40 in 2001 and 2003,
  then TCHOL, HDL and BIOPRO. Put PAQ and, through 2005, PAQIAF in the parent
  folder beside each mortality file named `mort_<first year>.dat`.
- Join by survey number within round. Use eligible links with exam follow-up
  in months. Death codes 001 and 005 are vascular. Use ages 30–84, two-year
  examination weights rescaled to mean one, and six significant figures for
  weights, mean pressure and creatinine as in the original fit. Split follow-up
  at five-year boundaries of attained age, starting halfway through the first
  year of age. Condition the Poisson likelihood on deaths by sex and age band.
  Fit at each band's midpoint with an activity and treatment offset, a ridge
  penalty of 50 on standardized terms, then drop wrong signs and refit.
  Fit other deaths without penalty with the lifestyle ratio as an offset.
  CDC advises weights made for all four years when 1999–2002 are pooled. The original
  fit used the two-year examination weights. We kept them to reproduce that fit.
- Creatinine in mg/dL is adjusted to 0.147 + 1.013 times the reading in 1999
  and −0.016 + 0.978 times in 2005. Use the 2021 creatinine equation for
  eGFR. The fit bounds total cholesterol at 130–320 mg/dL, HDL at 20–100,
  systolic pressure at 90–200 mm Hg and eGFR at 15–140 before treatment corrections.

## Reference people

The 2026-12-29 build uses the public NHANES files for 2011–2012, 2013–2014,
2015–2016 and 2017–March 2020. Download the XPT files from
`https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<name>.xpt`.
Use DEMO, BMX, SMQ, PAQ, DIQ, MCQ, BPQ, BPX, TCHOL, HDL and BIOPRO with suffix
G, H, I and then prefix P_ (BPXO in the last round). Run
`python -m optiqal.data_build.reference_people --source <folder>`.

- Include examined adults aged 20 and up with complete inputs. Diabetes is a
  reported diagnosis, with borderline counted as no. Any report of heart
  failure, coronary disease, angina, heart attack or stroke counts as known
  disease. Without a yes, at least one no is required. High pressure means
  a systolic mean of at least 130, a diastolic mean of at least 80, or
  pressure medication. Use positive exam readings. A skipped drug question
  counts as no for cholesterol and, with a known diagnosis answer, for pressure.
- BMI breaks are 25, 30 and 35. Smoking is never 100 cigarettes, former or
  current. Weekly leisure and transport minutes are grouped at zero, 150
  and 300, with vigorous minutes doubled. Work and sitting are excluded.
  Through 2005 the fit sums individual leisure activities over 30 days and
  converts leisure and transport to weekly minutes.
- Multiply exam weights by 2, 2, 2 and 3.2 years respectively. Divide these
  by 100 for storage. Round untreated pressure to 10 mm Hg, non-HDL to half
  mmol/L, eGFR to 15 up to 60 and drug-related cholesterol reduction to
  a quarter mmol/L. Merge identical rows and round both the sum of weights and
  the sum of their squares to integers. This gives 20,440 rows from 21,652
  people, without survey numbers. Column order is in the snapshot.
- At each starting age use a Gaussian weight with standard deviation four
  years. Compare midpoints, holding the target at ages 20 and 85 outside
  that range. Age 80 includes everyone older and stands at the mean age of
  survivors from 80 in the life table. Squared weights take the square of
  the age adjustment. The engine recalculates both averages as people die.

- **The average of the ratio for sleep hours.** The engine doesn't use this number: it shows
  what is left out by not dividing by it. It is 1.016 in 2011-2012 and in 2013-2014, and
  1.010 in 2015-2016 and in 2017-March 2020, for people of 25 and older. We took the hours
  from the sleep questionnaire of the same rounds (`SLQ_G`, `SLQ_H`, `SLQ_I` and `P_SLQ`):
  hours at night on weekdays or workdays (`SLD010H` in the first two rounds, `SLD012` in the
  others), and in the last round five parts of these to two of the weekend's (`SLD013`).
  People without an answer don't count. Each person's ratio is the engine's own for hours
  alone, `exp(ln 1.5 × 0.30 × 0.40 × duration_burden(hours))` with the values in `sleep.py`,
  which is 1.05 at most. The average is weighted by the examination weights.

## Cause-of-death fractions

- **Runtime source.** The values are transcribed verbatim from the legacy
  `CAUSE_FRACTIONS` introduced in Optiqal commit `5e472e22`, where they were
  labeled only “CDC WONDER 2021.” No saved query, export, table identifier,
  retrieval date, population filters, or exact cause definitions survive.
- **History evidence.** Ages 40–80 are numerically identical to What Nut's
  hand-authored “CDC WONDER, 2021 US mortality data (approximate)” values. Two
  What Nut locations hold those values and both citations are true. The origin is
  `CAUSE_FRACTIONS_BY_AGE` in `src/whatnut/lifecycle_pathways.py` at What Nut
  commit `c67a7232` (2025-12-20, the day before Optiqal's `5e472e22`), which
  carries that header as a comment. What Nut later mirrored the same values into
  `src/whatnut/data/cause_fractions.yaml` at commit `0ff87e2` (2026-02-20) under
  the same header; the two What Nut spellings are numerically identical, so the
  YAML is a mirror of the constant and not a second source. Against either, the
  Optiqal age-90 row is `0.45/0.12/0.43` versus What Nut's `0.45/0.10/0.45`.
  Adaptation is likely given that similarity and the module's “Based on whatnut
  methodology” header, but similarity is evidence, not proof of inheritance.
- **Status.** The runtime table now has one checksum-pinned snapshot and cannot
  drift from `lifecycle.py`. It remains a transcribed approximation, not a
  source-validated CDC WONDER result. The validator refuses to invent the lost
  query and prints the query parameters and raw export a future replacement must
  commit.
- **Use today.** `get_cause_fraction` interpolates over the snapshot.
  `LifecycleModel` uses the fractions to mix three supplied pathway ratios.
  `simulate.py` uses them to estimate the shares of an all-cause effect
  attributed to those pathways after computing survival.

## Vascular death counts

- **Source.** Tejada-Vera, Bastian and Miniño, *Deaths: Leading Causes for 2024*,
  NVSR 75(7), 22 September 2026, final data: Table 1, all races and origins, by sex and
  age group. Heart disease is ICD-10 I00-I09, I11, I13 and I20-I51, and stroke is
  I60-I69, as the underlying cause.
- **How it is made.** `python/optiqal/data_build/vascular_death_shares.py` builds the
  snapshot from the report's text, as `pdftotext -layout` gives it (`--source <file>`),
  and stops when a table or a cause is missing. `--check` compares the committed counts
  with their pinned checksum.
- **Consumer and determinism.** `lifecycle.VASCULAR_DEATH_SHARES` is heart disease plus
  stroke over all deaths, for each sex in seven age groups, set at the middle of the
  group. `get_vascular_share` runs straight between those ages. People under 30 have the
  share of the group of 25 to 34, because the report doesn't list strokes for everybody
  under 25. These sex-specific shares split the life table into two causes
  for survival on both the public and personal paths. For men at 90 the share
  is (101,985 + 22,999) / 354,272, or 35.28% before personal adjustments.

## MEPS quality weights (SF-12 → EQ-5D)

- **Source.** AHRQ Medical Expenditure Panel Survey (MEPS) Full-Year Consolidated
  Files. SF-12 PCS/MCS scores are mapped to EQ-5D utility using the **Franks et
  al. 2004 (Med Care)** regression. The mapping formula and the per-year AHRQ
  download URLs are documented in `python/optiqal/data/meps/fetch_meps.py`
  (e.g. HC-233 for 2022, HC-209 for 2019).
- **Sample.** The calibration artifact
  `python/optiqal/data/meps/quality_weight_calibration.json` records the pooled
  sample as `n = 66786`, broken down by age band and by condition. It was built
  from survey years **2019–2022** (the fetch script lists 2017–2022 as
  available). The raw parquet for those years is no longer committed; see
  "Removals" below.
- **What the runtime uses.** `meps_quality_weights.json` contains seven age
  anchors derived from `by_age.mean`, `QUALITY_WEIGHT_STD` derived from
  `within_age_std`, and six condition decrements derived from
  `by_condition.*.decrement`, each rounded to three decimals exactly as the old
  engine did. The age-95 quality weight (`0.75`) has no MEPS row and is explicitly
  recorded as an authored extrapolation transcribed from the legacy engine.
- **Provenance chain.** `fetch_meps.py` downloads/processes AHRQ data, applies the
  Franks 2004 mapping, and writes `quality_weight_calibration.json`; it now also
  invokes the snapshot writer. Independently, the regenerate command above reads
  the committed calibration and rewrites the runtime snapshot. The snapshot pins
  the calibration artifact's exact byte checksum. The model reads only the small
  validated snapshot at runtime.
- **Retrieval caveat.** Repository history records when the calibration and fetch
  code were committed, not when the AHRQ files were originally downloaded. The
  snapshot's `retrieved` date is when PR E inspected the committed artifact and
  verified its source URLs; it does not assert an unrecorded original fetch date.
- **Provenance status.** The manual transcription/drift gap is closed. Derived
  values regenerate from the committed calibration, and the one authored value
  is separated from the MEPS claim. A full network/parquet refresh through
  `fetch_meps.py` remains a separate data-acquisition workflow; it needs
  `requests` and `pyarrow`, which are not project dependencies (see the
  regeneration command under "Raw MEPS parquet" below).

## Disability weights

- **Source.** GBD-style disability weights for acute episodes, attributed in code
  to **Haagsma et al.** The `source_url` for each weight points to the ECDC PDF
  `Haagsma-PopHealthMetrics-2014-Disability-weights.pdf`.
- **Location.** `python/optiqal/reference_case.py`, in the
  `PUBLIC_HEALTH_UTILITY_WEIGHTS` dict of `UtilityWeight` entries (each carries
  `value`, `instrument="gbd_disability_weight"`, `source_url`, `citation`,
  `population`, and `lower`/`upper` bounds).
- **Citation in code.** The `citation` field reads "Haagsma et al. 2015, Assessing
  disability weights based on the responses of 30,660 people from four European
  countries, Table 3" with `population="30,660 respondents from four European
  countries"`. Note the document year is recorded inconsistently: the linked PDF
  filename says **2014** while the citation text and entry ids say **2015**. The
  underlying study is the same; flagging only so the year is not over-asserted.
- **Reference cases.** The same module defines the US Second Panel and NICE
  reference cases (`US_SECOND_PANEL_REFERENCE_CASE`, `NICE_REFERENCE_CASE`), each
  with `source_urls` (JAMA Second Panel, BMJ, NICE PMG36, etc.) and discount-rate
  assumptions.
- **Provenance status.** Documented in code (per-weight source URL, citation, and
  population present).

## `baselines.json`

- **What it is.** Pre-tabulated remaining life expectancy and remaining-QALY
  values for ages 0–100, by sex, used to replace runtime interpolation with O(1)
  lookups.
- **Source / generator.** Derived data, **not** a primary source. Generated by
  `scripts/precompute_baselines.py`, which imports `python/optiqal/lifecycle.py`
  (now backed by the snapshots above) and writes the JSON. Nobody's
  weight, smoking or activity is in it: it is for the average person.
- **Location.** `python/optiqal/data/baselines.json`, written by the generator.
  `scripts/prepare-model-deploy.mjs` copies the whole `python/optiqal` tree into
  `.model-service/optiqal/`, so the deployed model service reads the same file.
  The `public/precomputed/baselines.json` twin and its `.vercel` static mirror
  went with the TypeScript engine in rebuild PR B.
- **Consumers.** `python/optiqal/lifecycle.py` and
  `scripts/precompute_baselines.py`.
- **Determinism.** Pure life-table arithmetic, no RNG.
- **Provenance status.** Reproducible as derived output from the committed
  snapshots.

---

## Removals (rebuild PR B, 2026-09-04)

Both provenance gaps this document previously listed as action items were closed
by deleting the assets rather than by sourcing them. The removal commit is
`9bbbabaa` ("Remove the raw MEPS parquet and the unsourced condition joint
distribution") on `rebuild/b-deletion`. **Git history was not rewritten**: the
blobs remain reachable from every commit before that one, exactly as the earlier
recommendation in this file asked. The repository stops carrying them forward
only from `9bbbabaa` on.

### 1. `condition_joint_distribution.json` — removed, not sourced

The file held a joint distribution of six conditions (diabetes, hypertension,
heart disease, stroke, cancer, arthritis) across age bins. Its only reader was
`_load_joint_distribution` in `python/optiqal/markov.py`, deleted in the
preceding commit `12e73eab`. The JSON itself carried no `source`, `generator`,
or `version` key, no script in the repository produced it, and the "from MEPS"
claim in `markov.py` could not be checked against the artifact. Nothing derived
from it reached a served number: `web_api.build_baseline_response` and
`build_frontier_response` never imported `markov`.

Nothing regenerates it, because nothing needs it. Should a future PR want a
condition joint distribution, it has to be built from the MEPS microdata by a
committed generator that embeds `source`, `generated` and input years, mirroring
the pattern the snapshots in `python/optiqal/data/snapshots/` already use.

### 2. Raw MEPS parquet — removed, regenerated on demand

`python/optiqal/data/meps/` held four AHRQ MEPS Full-Year Consolidated files
(`meps_2019.parquet` … `meps_2022.parquet`, 50 MB) plus `meps_combined.parquet`
(1.7 MB), committed without git-LFS. The four year files were read at runtime
only by `python/optiqal/population.py`, which no module imported and which was
deleted in `12e73eab`; `meps_combined.parquet` was written and read only by
`fetch_meps.py`.

Kept in place: `fetch_meps.py`, `quality_weight_calibration.json` (a few KB), and
the runtime snapshot `python/optiqal/data/snapshots/meps_quality_weights.json`,
whose provenance block pins the calibration artifact's byte checksum. The model
reads only that snapshot, so no loaded value changed.

`.gitignore` now carries `python/optiqal/data/meps/*.parquet`, so re-running the
fetch restores the local download cache without recommitting the binaries.

**Regeneration.** From `python/`:

```bash
uv run --with requests --with pyarrow python optiqal/data/meps/fetch_meps.py
```

The two `--with` packages are not project dependencies, so plain `uv sync` plus
`uv run python optiqal/data/meps/fetch_meps.py` fails at `import requests`, and
pandas has no parquet engine for the cache files without `pyarrow`. They are kept
out of `pyproject.toml` because nothing at runtime or in CI needs them.

`download_meps_file` looks for `meps_<year>.parquet` next to the script and
downloads the year's zip from the AHRQ URL in `MEPS_FILES` when it is absent, so
this rebuilds the cache from the network, rewrites
`quality_weight_calibration.json` and `meps_combined.parquet`, and calls
`write_quality_weight_snapshot` to refresh the runtime snapshot. It needs network
access and the `pandas` Stata reader. To audit the committed snapshot without
touching the network or rewriting anything:

```bash
uv run python -m optiqal.data_build.meps_quality_weights --check
```
