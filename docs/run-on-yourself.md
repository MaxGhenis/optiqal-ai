# Run Optiqal on yourself

With Python 3.11 or later and the dependencies in `python/pyproject.toml` installed,
start in the repository root and try the made-up example.

```sh
cd python
python -m optiqal --person examples/made-up-person.json
```

Read `examples/made-up-results.md` for the report or `examples/made-up-results.json`
for the numbers. Running again replaces those files.

## Make your own copy

Copy [the person](../python/examples/made-up-person.json) and
[the item list](../python/examples/made-up-items.json) together to a private folder
outside the repository. Replace the example answers and items. Each path in the person
file is absolute or relative to that file. Use separate files for the inputs and the
two outputs, in directories that already exist.

- In `profile`, supply `sex` (`female` or `male` for the life table) and either
  `age` (whole years, 18–99) or `birth_date` (`YYYY-MM-DD`). Optiqal computes age
  again on each run. The report can show age, sex, `bmi_category`, `smoking_status`,
  `has_diabetes` and `activity_level`.
- Use JSON numbers and `true` or `false`. Omit optional answers you don't know.
  In `self_reported_routine`, give each training habit either `sessions_per_week`
  or `share_of_workouts` (0 to 1, requires a workout log). Use US standard drinks for
  `alcohol_drinks_per_week`. Profile answers take priority over the routine and logs.
  Use `hypertension_probability` of 0 for a known absence of hypertension.
- For `sleep_studies`, give a list of nights with `study_type` (`home` or `psg`)
  and `rei` in events per hour. To pool nights, give `total_sleep_hours` for each
  and use one test type. Omit the list if you have no studies.
- Choose `cash_price` or `dc_medicaid_managed_care` for `insurance`.
- Set `health_db` to `null` to run without measurements. A SQLite file must have
  the `sleep_nights` and `bloodwork` columns shown in [the test setup](../python/tests/conftest.py).
- Point `protocol_json` at your item list. Use catalog IDs and a status of `taking`,
  `testing`, `considering`, `watching` or `stopped`. The model also evaluates
  unlisted catalog items as `watching`. Only `taking` and `testing` count as in use.
  Choose `output_json` and `output_md` for the reports.

## Choose what goes into the report

All three switches start off. The public report can still show the six profile fields
above, listed items, statuses, times and product groupings, wearable averages and
selected labs with dates. Review both files before sharing.

For a **private report**, set `publish_personal_inputs` to `true` to use the routine,
private profile answers, logs and insurance. Only in this mode can
`publish_bp_readings` include mean readings and dates, or `publish_sleep_studies`
use studies in the model and include them in the output. Keep these files private.

From `python/`, run `python -m optiqal --person /path/to/person.json`. You can also
set `OPTIQAL_PERSON` to the file path and run `python -m optiqal`. The command-line
path takes precedence.
