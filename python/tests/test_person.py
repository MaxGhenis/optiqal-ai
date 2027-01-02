"""The file boundary must reject a wrong kind before it can affect a report."""

import json
from dataclasses import fields
from datetime import date

import pytest

from optiqal import protocol_ground_up as pg
from optiqal.catalog import DC_MEDICAID_MANAGED_CARE
from optiqal.profile import Profile
from optiqal.public_sources import public_sources
from optiqal.publishing import public_profile_answers, without_private_inputs
from optiqal.self_report import (
    PERSON_ENV,
    PERSON_FIELDS,
    DeclaredDose,
    SelfReportedRoutine,
    load_person,
)
from optiqal.sleep import SleepStudyResult

NUMBERS = {
    "profile.age",
    "profile.hypertension_probability",
    "profile.alcohol_drinks_per_week",
    "profile.systolic_bp",
    "profile.non_hdl",
    "profile.egfr",
    "self_reported_routine.alcohol_drinks_per_week",
    "self_reported_routine.hypertension_probability",
    *(
        f"self_reported_routine.{habit}.{field}"
        for habit in ("strength", "intervals")
        for field in ("sessions_per_week", "share_of_workouts", "minutes_per_session")
    ),
    *(
        f"sleep_studies.0.{field}"
        for field in (
            "rei",
            "mean_spo2",
            "nadir_spo2",
            "total_sleep_hours",
            "obstructive_apneas",
            "hypopneas",
            "central_apneas",
            "mixed_apneas",
            "supine_fraction",
            "supine_rei",
        )
    ),
}
DATES = {"profile.birth_date", "sleep_studies.0.study_date"}
SWITCHES = {"publish_personal_inputs", "publish_bp_readings", "publish_sleep_studies"}
BOOLEANS = SWITCHES | {
    "profile.has_diabetes",
    "profile.has_hypertension",
    "profile.taking_bp_medication",
    "profile.has_vascular_disease",
    "self_reported_routine.taking_bp_medication",
    "sleep_studies.0.used_nasal_steroid",
    "sleep_studies.0.used_nasal_strips",
}
CHOICES = {
    "profile.sex",
    "profile.bmi_category",
    "profile.activity_level",
    "profile.smoking_status",
    "insurance",
    "sleep_studies.0.study_type",
    "self_reported_routine.source",
    "profile.genetic_profile.phenotypes.CYP2D6",
    "profile.genetic_profile.phenotypes.CYP2C19",
}
OBJECTS = {
    "profile",
    "self_reported_routine",
    "self_reported_routine.strength",
    "self_reported_routine.intervals",
    "sleep_studies",
    "sleep_studies.0",
    "profile.genetic_profile",
    "profile.genetic_profile.phenotypes",
}
PATHS = {"health_db", "protocol_json", "output_json", "output_md"}
ALL_FIELDS = NUMBERS | DATES | BOOLEANS | CHOICES | OBJECTS | PATHS


def test_every_answer_has_a_kind():
    assert {key.split(".")[0] for key in ALL_FIELDS} == PERSON_FIELDS
    for prefix, cls in (
        ("profile", Profile),
        ("self_reported_routine", SelfReportedRoutine),
        ("self_reported_routine.strength", DeclaredDose),
        ("self_reported_routine.intervals", DeclaredDose),
        ("sleep_studies.0", SleepStudyResult),
    ):
        names = {field.name for field in fields(cls)}
        if cls is SleepStudyResult:
            names.remove("nights")
        if cls is Profile:
            names.add("birth_date")
        assert {f"{prefix}.{name}" for name in names} == {
            key for key in ALL_FIELDS if key.rpartition(".")[0] == prefix
        }


def _set(path, key, value):
    data = json.loads(path.read_text())
    parts = key.split(".")
    parent = data
    for part in parts[:-1]:
        parent = parent[0] if part == "0" else parent.setdefault(part, {})
    if parts[-1] == "birth_date":
        del parent["age"]
    if parts[-1] == "share_of_workouts":
        del parent["sessions_per_week"]
    parent[0 if parts[-1] == "0" else parts[-1]] = value
    path.write_text(json.dumps(data))


def _refused(path, key, value):
    _set(path, key, value)
    field = key.rsplit(".", 1)[-1]
    with pytest.raises(ValueError) as error:
        load_person(path)
    assert (field if field != "0" else "sleep_studies") in str(error.value)
    assert "private-text" not in str(error.value)
    assert error.value.__cause__ is error.value.__context__ is None


@pytest.mark.parametrize("key", sorted(ALL_FIELDS))
def test_text_in_every_field_is_checked_by_kind(person_file, key):
    value = "private-text"
    if key in PATHS:
        value += "\0"
    _refused(person_file(), key, value)


@pytest.mark.parametrize("key", sorted(NUMBERS))
def test_numbers_refuse_out_of_range_and_coercible_values(person_file, key):
    for bad in [-1, True, "1", float("inf"), float("nan")]:
        _refused(person_file(), key, bad)


@pytest.mark.parametrize("key", sorted(BOOLEANS))
def test_booleans_are_strict(person_file, key):
    for bad in [0, 1, "false"]:
        _refused(person_file(), key, bad)


@pytest.mark.parametrize("key", sorted(DATES))
@pytest.mark.parametrize(
    "bad", ["2024-02-30", "20240229", "2024-W09-4", "3000-01-01", 20240229]
)
def test_dates_need_real_calendar_days(person_file, key, bad):
    _refused(person_file(), key, bad)


@pytest.mark.parametrize(
    "key",
    sorted(
        PATHS
        | SWITCHES
        | {
            "profile.sex",
            "profile.age",
            "sleep_studies.0.rei",
            "sleep_studies.0.study_type",
            "insurance",
        }
    ),
)
def test_required_values_and_switches_do_not_accept_null(person_file, key):
    if key != "health_db":
        _refused(person_file(), key, None)
    _refused(person_file(), key, [])


@pytest.mark.parametrize(
    "key,value",
    [
        ("profile.age", 17),
        ("profile.age", 100),
        ("profile.systolic_bp", 59),
        ("profile.systolic_bp", 301),
        ("sleep_studies.0.hypopneas", 10**400),
        ("profile.age", 46.0),
        ("profile.hypertension_probability", 1.1),
        ("self_reported_routine.hypertension_probability", 1.1),
        ("self_reported_routine.strength.share_of_workouts", 1.2),
        ("self_reported_routine.intervals.minutes_per_session", 0),
        ("sleep_studies.0.total_sleep_hours", 0),
        ("sleep_studies.0.total_sleep_hours", 25),
        ("sleep_studies.0.mean_spo2", 101),
        ("sleep_studies.0.nadir_spo2", 99),
        ("sleep_studies.0.supine_fraction", 1.5),
        ("sleep_studies.0.rei", 400),
        ("sleep_studies.0.supine_rei", 400),
        *(
            (f"sleep_studies.0.{key}", 1.5)
            for key in (
                "obstructive_apneas",
                "central_apneas",
                "mixed_apneas",
                "hypopneas",
            )
        ),
    ],
)
def test_number_ranges_and_counts(person_file, key, value):
    _refused(person_file(), key, value)


def test_birth_date_is_resolved_per_run(person_file):
    path = person_file(profile={"birth_date": "1992-09-21", "sex": "female"})
    assert load_person(path, today=date(2024, 9, 20)).profile.age == 31
    assert load_person(path, today=date(2024, 9, 21)).profile.age == 32
    assert load_person(path, today=date(2024, 9, 21)).profile.activity_level is None
    assert "birth_date" not in vars(load_person(path).profile)


@pytest.mark.parametrize("changes", [{}, {"age": 42, "birth_date": "1992-09-21"}])
def test_age_is_required_once(person_file, changes):
    with pytest.raises(ValueError, match="age or birth_date"):
        load_person(person_file(profile={"sex": "male", **changes}))


@pytest.mark.parametrize(
    "key",
    [
        "private-text",
        "profile.private-text",
        "self_reported_routine.private-text",
        "sleep_studies.0.nights",
    ],
)
def test_unknown_fields_never_repeat_the_key_or_value(person_file, key):
    path = person_file()
    _set(path, key, "private-text")
    with pytest.raises(ValueError) as error:
        load_person(path)
    assert "private-text" not in str(error.value)


def test_no_file_stops_before_any_model_work(monkeypatch, capsys):
    monkeypatch.delenv(PERSON_ENV)
    with pytest.raises(SystemExit) as error:
        pg.cli([])
    assert error.value.code == 2
    assert (
        capsys.readouterr().err
        == "Provide a person file with --person FILE or set OPTIQAL_PERSON.\n"
    )
    with pytest.raises(ValueError, match="--person"):
        pg.load_baseline()


def test_cli_wins_over_environment_and_paths_follow_the_file(person_file, monkeypatch):
    seen = []
    monkeypatch.setattr(pg, "main", seen.append)
    path = person_file(insurance="dc_medicaid_managed_care")
    pg.cli(["--person", str(path)])
    pg.cli([])
    explicit, environment = seen
    assert explicit.insurance == DC_MEDICAID_MANAGED_CARE
    assert explicit.output_json.parent == explicit.output_md.parent == path.parent
    assert environment == pg.resolve_protocol_context()
    assert explicit != environment


def test_paths_cannot_overwrite_inputs(person_file):
    path = person_file(output_json="person.json")
    with pytest.raises(ValueError, match="output_json"):
        load_person(path)


def test_private_phenotypes_and_plan_stay_private(person_file):
    profile = {
        "age": 52,
        "sex": "male",
        "genetic_profile": {"phenotypes": {"CYP2D6": "poor_metabolizer"}},
    }
    context = load_person(
        person_file(profile=profile, insurance="dc_medicaid_managed_care")
    )
    assert (
        context.profile.genetic_profile.phenotypes
        == profile["genetic_profile"]["phenotypes"]
    )
    public = without_private_inputs(context)
    assert public.profile.genetic_profile is None
    assert public.insurance.name == "cash_price"


def test_example_runs_without_a_database(made_up_person, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("no database was supplied")

    monkeypatch.setattr(pg.sqlite3, "connect", unexpected)
    context = without_private_inputs(made_up_person)
    baseline = pg.load_baseline(context)
    assert baseline["latest_lab_date"] is None
    assert not baseline["derived"]["sleep_study"]
    context = pg.apply_profile_inputs(context, baseline)
    specs = pg.build_specs(baseline, context) | pg.build_additional_specs(
        baseline, context
    )
    items = {item["id"]: item for item in pg.load_protocol_items(context)}
    assert items.keys() <= specs.keys()
    assert set(pg.active_state_item_ids(list(items.values()))) == {
        "vitamin_d_2000",
        "nasal_strips_nightly",
    }
    monkeypatch.setattr(pg, "N_SIMULATIONS", 64)
    assert (
        pg.estimate_item(
            items["vitamin_d_2000"], specs["vitamin_d_2000"], baseline, context
        )["id"]
        == "vitamin_d_2000"
    )
    sources = public_sources(
        {
            "health_db": None,
            "protocol_json": str(context.protocol_json),
            "profile": public_profile_answers(context.profile),
        }
    )
    assert set(sources["listed_items"]) == {
        "vitamin_d_2000",
        "creatine_5g",
        "nasal_strips_nightly",
    }


def test_inconsistent_study_never_repeats_a_date_or_count(person_file):
    path = person_file()
    night = json.loads(path.read_text())["sleep_studies"][0]
    night["hypopneas"] = 2345
    with pytest.raises(ValueError, match="rei") as error:
        load_person(person_file(sleep_studies=[night]))
    assert "2345" not in str(error.value)
    assert night["study_date"] not in str(error.value)


def test_duplicate_switch_is_refused(person_file):
    path = person_file()
    path.write_text(path.read_text()[:-1] + ',"publish_personal_inputs": true}')
    with pytest.raises(ValueError, match="publish_personal_inputs"):
        load_person(path)


def test_duplicate_answer_names_only_the_field(person_file):
    path = person_file()
    path.write_text('{"profile":{"age": 20, "age": "private-text"}}')
    with pytest.raises(ValueError, match="age") as error:
        load_person(path)
    assert "private-text" not in str(error.value)


def test_unreadable_path_is_not_repeated(tmp_path):
    with pytest.raises(ValueError, match="person") as error:
        load_person(tmp_path / "private-text")
    assert "private-text" not in str(error.value)
