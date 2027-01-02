"""A published output is the same whatever the private inputs are.

All answers and protocol entries here are made up.
"""

import contextlib
import copy
import io
import json
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, fields, replace
from datetime import date, timedelta
from itertools import cycle

import numpy as np
import pytest

from optiqal import protocol_ground_up as pgu
from optiqal import publishing as pub
from optiqal.catalog import (
    CATALOG,
    DC_MEDICAID_MANAGED_CARE,
    UNINSURED,
    InsuranceContext,
)
from optiqal.genetics import GeneticProfile
from optiqal.profile import Profile
from optiqal.public_sources import public_sources, read_public_sources
from optiqal.self_report import (
    NOT_READ,
    PERSON_ENV,
    DeclaredDose,
    SelfReportedRoutine,
)
from optiqal.sleep_stack import SLEEP_DOMAIN_TIMES_OF_DAY, sleep_domain_reasons


def _answers(profile=None, **routine):
    """One set of private answers: profile fields and a declared routine."""
    return profile or {}, SelfReportedRoutine(**routine) if routine else None


MADE_UP_GENES = GeneticProfile(phenotypes={"CYP2D6": "ultrarapid_metabolizer"})

# Every kind of answer to every question, one at a time, then all together.
ANSWERS = {
    **{
        f"intervals_{n}": _answers(intervals=DeclaredDose(sessions_per_week=n))
        for n in (0, 1, 2, 3)
    },
    "intervals_share": _answers(intervals=DeclaredDose(share_of_workouts=0.4)),
    "intervals_no_share": _answers(intervals=DeclaredDose(share_of_workouts=0)),
    "strength_0": _answers(strength=DeclaredDose(sessions_per_week=0)),
    "strength_5": _answers(
        strength=DeclaredDose(sessions_per_week=5, minutes_per_session=50)
    ),
    "alcohol_0": _answers(alcohol_drinks_per_week=0),
    "alcohol_21": _answers(alcohol_drinks_per_week=21),
    "alcohol_on_profile": _answers({"alcohol_drinks_per_week": 9.0}),
    "medication_yes": _answers(taking_bp_medication=True),
    "medication_no": _answers(taking_bp_medication=False),
    "medication_on_profile": _answers({"taking_bp_medication": True}),
    "diagnosis": _answers({"has_hypertension": True}),
    "probability_0": _answers({"hypertension_probability": 0.0}),
    "probability_guess": _answers({"hypertension_probability": 0.3}),
    "hypertension_in_the_file": _answers(hypertension_probability=1),
    "vascular": _answers(
        {
            "systolic_bp": 155.0,
            "non_hdl": 130.0,
            "egfr": 42.0,
            "has_vascular_disease": True,
        }
    ),
    "genes": _answers({"genetic_profile": MADE_UP_GENES}),
    "everything": _answers(
        {
            "has_hypertension": True,
            "alcohol_drinks_per_week": 11.0,
            "genetic_profile": MADE_UP_GENES,
        },
        strength=DeclaredDose(sessions_per_week=4),
        intervals=DeclaredDose(sessions_per_week=2),
        alcohol_drinks_per_week=4.0,
        taking_bp_medication=True,
        hypertension_probability=0,
    ),
}


def _context(answers, **changes):
    profile, routine = answers
    default = pgu.resolve_protocol_context(None)
    return replace(
        default,
        profile=replace(default.profile, **profile),
        self_reported_routine=routine,
        **changes,
    )


@pytest.fixture(scope="module")
def other_logs(tmp_path_factory):
    """The synthetic health.db with different private logs in it.

    High blood pressure, daily drinks and lab results that aren't on the page are added,
    and most workouts removed. The rest of the file is the same.
    """
    path = tmp_path_factory.mktemp("logs") / "other-logs.db"
    shutil.copy(pgu.resolve_protocol_context(None).health_db, path)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS metrics (date TEXT, key TEXT, value REAL, unit TEXT)"
    )
    conn.execute("DROP TABLE IF EXISTS nutrition")
    conn.execute("CREATE TABLE nutrition (date TEXT, alcohol_drinks REAL)")
    for offset in range(pgu.ALCOHOL_MIN_LOGGED_DAYS):
        day = (date.today() - timedelta(days=offset)).isoformat()
        for key, value in (
            (pgu.BP_SYSTOLIC_KEYS[0], 151),
            (pgu.BP_DIASTOLIC_KEYS[0], 96),
        ):
            conn.execute(
                "INSERT INTO metrics (date, key, value, unit) VALUES (?, ?, ?, 'mmHg')",
                (day, key, value),
            )
        conn.execute("INSERT INTO nutrition VALUES (?, 2)", (day,))
    conn.execute("DELETE FROM workouts WHERE rowid % 5 != 0")
    (day,) = conn.execute("SELECT date(MAX(date), '+2 days') FROM bloodwork").fetchone()
    for marker, value in (("Total Cholesterol", 310), ("ApoB", 190), ("Cystatin C", 3)):
        conn.execute("DELETE FROM bloodwork WHERE marker = ?", (marker,))
        conn.execute(
            "INSERT INTO bloodwork (date, marker, value) VALUES (?, ?, ?)",
            (day, marker, value),
        )
    conn.commit()
    conn.close()
    return path


# The functions that open a private log.
LOG_READERS = [
    (pgu, "read_blood_pressure"),
    (pgu, "read_alcohol_intake"),
    (pgu.ex, "load_exercise_baseline"),
]


@contextlib.contextmanager
def _watched(context):
    """Lists the looks at a private answer in ``context`` or at a private log.

    The answers and logs stay what they are. So a leak changes what a run writes, as
    it would outside the tests, and code that catches errors can't hide a look. The
    list misses ``object.__getattribute__``, the environment and a reader that another
    module has imported by name. For those there is the comparison of what a run writes.
    """
    looks = []
    answers = [context.self_reported_routine, context.home_sleep_study]
    if context.insurance is not UNINSURED:  # the default says nothing
        answers.append(context.insurance)
    profiles = [context.profile]
    if context.profile_resolution:
        profiles.append(context.profile_resolution.declared)

    def look(self, name):
        # A copy or a pickle takes the whole state at once.
        private = name in {*pub.UNANSWERED, "__dict__", "__getstate__"}
        if any(self is answer for answer in answers) or (
            private and any(self is profile for profile in profiles)
        ):
            looks.append(name)
        return object.__getattribute__(self, name)

    def watched_reader(name, read):
        def opened(*args, **kwargs):
            looks.append(name)
            return read(*args, **kwargs)

        return opened

    with pytest.MonkeyPatch.context() as patch:
        for kind in {
            type(value) for value in [*profiles, *answers] if value is not None
        }:
            patch.setattr(kind, "__getattribute__", look)
        for module, name in LOG_READERS:
            patch.setattr(module, name, watched_reader(name, getattr(module, name)))
        yield looks


def test_a_published_run_does_not_open_the_private_logs():
    """Not even to throw away what it reads: an error could show a reading."""
    context = _context(_answers())
    with _watched(context) as looks:
        _loaded(context)
        assert looks == []
        pgu.load_baseline(context)
    assert {name for _, name in LOG_READERS} <= set(looks)


def _resolved(context):
    """``context`` after a private run has written its inputs into the profile."""
    return pgu.apply_profile_inputs(context, pgu.load_baseline(context))


def _loaded(context):
    """What a published run is computed from: its context and its baseline."""
    context = pub.without_private_inputs(context)
    return replace(context, health_db=None), pgu.load_baseline(context)


def test_the_private_inputs_are_off_by_default():
    context = pgu.resolve_protocol_context(None)
    assert context.publish_personal_inputs is False
    # Every field that resolving the private inputs writes is cleared.
    context = _context(ANSWERS["everything"])
    applied = pgu.apply_profile_inputs(context, pgu.load_baseline(context))
    for before in (context, _context(_answers())):
        changed = {
            field.name
            for field in fields(applied.profile)
            if getattr(applied.profile, field.name)
            != getattr(before.profile, field.name)
        }
        assert changed <= pub.UNANSWERED.keys()


@pytest.mark.parametrize("name", ANSWERS)
def test_a_published_run_starts_from_the_same_inputs_whatever_the_answer(
    name, other_logs
):
    """Everything after this point is computed from these two objects."""
    nothing = _loaded(_context(_answers()))
    assert _loaded(_context(ANSWERS[name])) == nothing
    insured = {"insurance": DC_MEDICAID_MANAGED_CARE, "health_db": other_logs}
    logs = _context(ANSWERS[name], **insured)
    assert _loaded(logs) == _loaded(_resolved(logs)) == nothing


def test_the_answers_and_logs_do_reach_a_private_run(other_logs):
    """The test above would pass on inputs that no run ever read."""
    plain = pgu.load_baseline(_context(_answers()))
    for name in ANSWERS:
        context = _context(ANSWERS[name])
        applied = pgu.apply_profile_inputs(context, pgu.load_baseline(context))
        assert (pgu.load_baseline(context), applied.profile) != (
            plain,
            pgu.apply_profile_inputs(_context(_answers()), plain).profile,
        ), name
    logs = pgu.load_baseline(_context(_answers(), health_db=other_logs))
    assert logs["profile_inputs"]["hypertension"]["status"] == "measured_hypertensive"
    assert logs["profile_inputs"]["alcohol"]["drinks_per_week"] == 14.0
    assert logs["exercise_90d"] != plain["exercise_90d"]
    assert logs["_total_cholesterol"] == 310 != plain["_total_cholesterol"]


def test_a_look_at_a_private_answer_is_seen():
    """The published runs below rest on this."""
    context = _resolved(
        _context(ANSWERS["everything"], insurance=DC_MEDICAID_MANAGED_CARE)
    )
    profile, routine = context.profile, context.self_reported_routine
    peer = replace(profile)

    def swallowed():
        with contextlib.suppress(Exception):
            raise ValueError(profile.alcohol_drinks_per_week)

    looks_at = [
        *(lambda name=name: getattr(profile, name) for name in pub.UNANSWERED),
        lambda: str(profile),
        lambda: vars(profile),
        lambda: copy.copy(profile),
        lambda: copy.deepcopy(context),
        lambda: profile == peer,
        lambda: profile.expected_hypertension,
        lambda: replace(profile, age=50),
        lambda: routine.taking_bp_medication,
        lambda: f"{routine}",
        lambda: routine == SelfReportedRoutine(),
        lambda: context.profile_resolution.declared.has_hypertension,
        swallowed,
        lambda: context.insurance.cost_share,
        lambda: context.insurance == UNINSURED,
    ]
    with _watched(context) as looks:
        for look in looks_at:
            look()
            assert looks
            looks.clear()
        cleared = pub.without_private_inputs(context)
        assert cleared.profile.has_hypertension is None
        assert looks == []


@pytest.mark.parametrize("name", ANSWERS)
def test_a_published_run_clears_every_answer_without_a_look(name, monkeypatch, capfd):
    """And it prints nothing before that."""
    context = _resolved(_context(ANSWERS[name], insurance=DC_MEDICAID_MANAGED_CARE))

    class LoadedError(Exception):
        pass

    def load(cleared):
        raise LoadedError(cleared)

    monkeypatch.setattr(pgu, "load_baseline", load)
    with _watched(context) as looks, pytest.raises(LoadedError) as loaded:
        pgu.main(context)
    assert looks == []
    [cleared] = loaded.value.args
    assert vars(cleared.profile).items() >= pub.UNANSWERED.items()
    assert cleared.self_reported_routine is cleared.profile_resolution is None
    assert cleared.home_sleep_study is None
    assert cleared.insurance == UNINSURED
    assert capfd.readouterr() == ("", "")


class _FixedDay(date):
    @classmethod
    def today(cls):
        return cls(2026, 6, 30)


def _written(context, folder):
    """The bytes of the two files ``main`` writes, and of what it prints.

    What it prints includes the errors it logs, and it may write no other file there.
    """
    folder.mkdir()
    out = folder / "out.json", folder / "out.md"
    with pytest.MonkeyPatch.context() as patch, _watched(context) as looks:
        patch.setattr(pgu, "N_SIMULATIONS", 64)
        patch.setattr(pgu.time, "perf_counter", lambda: 0.0)
        # Two runs may fall on either side of midnight.
        patch.setattr(pgu, "date", _FixedDay)
        with (
            contextlib.redirect_stdout(io.StringIO()) as printed,
            contextlib.redirect_stderr(printed),
        ):
            pgu.main(replace(context, output_json=out[0], output_md=out[1]))
    assert bool(looks) == context.publish_personal_inputs, looks
    assert sorted(folder.rglob("*")) == sorted(out)
    text = printed.getvalue().replace(str(folder), "")
    return *(path.read_bytes() for path in out), text.encode()


@pytest.fixture(scope="module")
def nothing_and_its_check(tmp_path_factory):
    checks = []

    def check(text, markdown, sources):
        checks.append(((text, markdown), sources))
        pub.check_published(text, markdown, sources)

    folder = tmp_path_factory.mktemp("out") / "nothing"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pgu, "check_published", check)
        written = _written(_context(_answers()), folder)
    ((checked, sources),) = checks
    # The check sees all that the model gave, and the file has the listed part of it.
    everything, markdown = checked
    listed = pub.only_listed_fields(
        json.loads(everything), pub.published_fields(), left_out=set()
    )
    assert json.loads(written[0]) == listed != json.loads(everything)
    assert markdown.encode() == written[1]
    return written, checked, sources


@pytest.fixture(scope="module")
def nothing(nothing_and_its_check):
    """What is published when nothing is answered and the logs are the plain ones."""
    return nothing_and_its_check[0]


def test_a_published_run_makes_its_own_cash_price_plan(nothing, tmp_path):
    """Every caller can reach the default plan, and force a change to it."""
    context = _context(_answers())
    assert context.insurance is UNINSURED
    before = dict(vars(UNINSURED))
    try:
        for name, value in (("cost_share", 0.1), ("denial_rate", (("likely", 0.0),))):
            object.__setattr__(UNINSURED, name, value)
        assert _written(context, tmp_path / "out") == nothing
    finally:
        for name, value in before.items():
            object.__setattr__(UNINSURED, name, value)


INVENTED = InsuranceContext(
    name="invented plan",
    cost_share=0.321,
    denial_rate={"likely": 0.123, "mixed": 0.432, "unlikely": 0.765, "na": 1.0},
)


def _item(payload, item_id="trazodone_50mg"):
    (item,) = [item for item in payload["items"] if item["id"] == item_id]
    return item


def _shared(payload):
    return next(i["shared_product"] for i in payload["items"] if i["shared_product"])


LEAKS = {
    "a sleep study": lambda p: p["baseline"]["derived"].update(
        sleep_study={"rei": 0.321}
    ),
    "the plan": lambda p: p.update(
        cost_perspective=pgu.cost_perspective_payload(INVENTED)
    ),
    "the rates alone": lambda p: p["cost_perspective"].update(
        denial_rate=dict(INVENTED.denial_rate)
    ),
    "the rates elsewhere": lambda p: p["assumptions"].update(
        plans=[{"denial_rate": dict(INVENTED.denial_rate)}]
    ),
    "the share elsewhere": lambda p: _item(p).update(cost_share=0.321),
    "a plan's name": lambda p: _item(p).update(insurance_context="invented plan"),
    "the sleep search's plan": lambda p: p["sleep_stack"].update(
        perspective="patient_out_of_pocket:invented plan"
    ),
    "a paid price": lambda p: _item(p).update(patient_annual_cost=0.321),
    "a paid price twice": lambda p: _item(p).update(
        annual_cost=0.321, patient_annual_cost=0.321
    ),
    "every price": lambda p: _item(p).update(
        annual_cost=0.321, patient_annual_cost=0.321, sticker_annual_cost=0.321
    ),
    "a lifetime price": lambda p: _item(p).update(modeled_total_cost=0.321),
    "a stack's price": lambda p: p["current_state"].update(modeled_total_cost=0.321),
    "a product's price": lambda p: _shared(p).update(annual_cost=0.321),
    "a product's lifetime price": lambda p: _shared(p).update(modeled_total_cost=0.321),
    "a paid price without its public one": lambda p: p["state_marginal_decisions"][
        0
    ].update(patient_annual_cost=0.321, sticker_annual_cost=None),
    "a price in a table": lambda p: p["current_stack_drop_table"][0].update(
        patient_annual_cost=0.321
    ),
    "a field of the profile that nobody knows": lambda p: p["profile"].update(
        insurance_cost_share=0.321
    ),
    "a match with a genetic rule": lambda p: _item(p)["assumptions"].update(
        genetic_rule_matches=["invented"]
    ),
    "someone's own price": lambda p: p["sleep_stack"].update(
        cost_overrides={"trazodone_50mg": 0.321}
    ),
    "a part of the baseline that nobody knows": lambda p: p["baseline"].update(
        plan=0.321
    ),
    **{
        f"the baseline's {part}": lambda p, part=part: p["baseline"].update(
            {part: {"strength": {"sessions_per_week": 0.321}}}
        )
        for part in pub.CHECKED_BASELINE_PARTS
    },
    **{
        f"the answer to {name}": lambda p, name=name: p["profile"].update({name: 0.321})
        for name in pub.UNANSWERED
    },
}


@pytest.mark.parametrize("leak", LEAKS)
def test_a_value_without_a_public_source_is_refused(leak, nothing_and_its_check):
    _, (text, markdown), sources = nothing_and_its_check
    pub.check_published(text, markdown, sources)
    payload = json.loads(text)
    LEAKS[leak](payload)
    with pytest.raises(pub.UnsourcedOutputError) as refused:
        pub.check_published(json.dumps(payload), markdown, sources)
    # The error names the place, and not what is there.
    assert not any(
        value in str(refused.value) for value in ("invented", "0.321", "0.123")
    )


def test_a_report_that_words_insurance_another_way_is_refused(nothing_and_its_check):
    _, (text, markdown), sources = nothing_and_its_check
    for changed in (
        markdown.replace("`cash_price`", "`invented plan`"),
        markdown.replace("- Cost perspective: ", "- Costs: "),
        markdown + "- Cost perspective: another\n",
    ):
        assert changed != markdown
        with pytest.raises(pub.UnsourcedOutputError):
            pub.check_published(text, changed, sources)


@pytest.mark.parametrize("name", ["invented plan", "cash_price"])
def test_a_run_that_kept_a_plan_writes_nothing(name, tmp_path, monkeypatch):
    """Say that a fault lets the plan through where the answers are cleared."""
    plan = replace(INVENTED, name=name)
    monkeypatch.setattr(pub, "cash_price_plan", lambda: plan)
    monkeypatch.setattr(pgu, "N_SIMULATIONS", 64)
    files = [tmp_path / "out.json", tmp_path / "out.md"]
    for path in files:
        path.write_text("earlier")
    context = replace(_context(_answers()), output_json=files[0], output_md=files[1])
    with pytest.raises(pub.UnsourcedOutputError):
        pgu.main(context)
    assert [path.read_text() for path in files] == ["earlier", "earlier"]


def test_the_check_reads_the_price_list_afresh(tmp_path, monkeypatch):
    """A price that was changed in memory is not compared with itself."""
    changed = replace(CATALOG["trazodone_50mg"], annual_cost=0.321)
    monkeypatch.setitem(CATALOG, "trazodone_50mg", changed)
    monkeypatch.setattr(pgu, "N_SIMULATIONS", 64)
    files = [tmp_path / "out.json", tmp_path / "out.md"]
    context = replace(_context(_answers()), output_json=files[0], output_md=files[1])
    with pytest.raises(pub.UnsourcedOutputError, match="differs") as refused:
        pgu.main(context)
    assert "0.321" not in str(refused.value)
    assert not any(path.exists() for path in files)


def test_the_fresh_reading_gets_no_private_answer(monkeypatch):
    """Not in what it is sent, nor in its environment."""
    sent = []

    def run(command, *, input, env, **options):
        sent.append(json.loads(input))
        assert PERSON_ENV not in env
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    context = _context(ANSWERS["everything"], insurance=INVENTED)
    assert read_public_sources(context) == {}
    (request,) = sent
    assert request.keys() == {"protocol_json", "health_db", "profile"}
    assert not request["profile"].keys() & pub.UNANSWERED.keys()


def test_sources_that_cannot_be_read_stop_the_run(tmp_path):
    missing = replace(_context(_answers()), health_db=tmp_path / "none.db")
    with pytest.raises(pub.UnsourcedOutputError, match="can't be read"):
        read_public_sources(missing)


def test_the_check_covers_every_question(nothing_and_its_check):
    written, _, sources = nothing_and_its_check
    asked = {field.name for field in fields(Profile)}
    assert asked == {*pub.UNANSWERED, *pub.PUBLIC_PROFILE_FIELDS}
    assert asked == sources["profile"].keys()
    # The file has what the model assumes in place of an answer, and no other slot.
    published = {*pub.PUBLIC_PROFILE_FIELDS, "hypertension_probability"}
    assert published == json.loads(written[0])["profile"].keys()


# Fields that answer a private question, count a private log or repeat its words, or
# hold someone's own prices.
NEVER_LISTED = {
    "has_vascular_disease",
    "egfr",
    "non_hdl",
    "systolic_bp",
    "alcohol_drinks_per_week",
    "answers",
    "cost_overrides",
    "cost_share",
    "declared",
    "denial_rate",
    "drinks_per_week",
    "genetic_profile",
    "genetic_rule_matches",
    "has_hypertension",
    "logged_drinks_per_week",
    "logged_workout_sessions_per_week",
    "mean_diastolic",
    "mean_systolic",
    "n_diastolic_days",
    "n_systolic_days",
    "n_unusable",
    "minutes_per_session",
    "minutes_per_week",
    "self_reported_routine",
    "sleep_study",
    "sessions_per_week",
    "taking_bp_medication",
    "total_sessions",
    "unmapped_labels",
}


def test_no_private_answer_has_a_place_in_a_published_file():
    names = {path.rsplit(".", 1)[-1] for path in pub.published_fields()}
    assert not names & NEVER_LISTED
    table = json.loads(pub.PUBLISHED_FIELDS_PATH.read_text())
    never = table["never_published"]
    assert never.keys() == table["never_published_reasons"].keys()
    paths = [path for reason in never.values() for path in reason]
    assert len(paths) == len(set(paths))
    assert not set(paths) & pub.published_fields()
    assert pub.unknown_fields([*paths, "items[].more"]) == ["items[].more"]


def test_every_listed_field_has_one_reason():
    table = json.loads(pub.PUBLISHED_FIELDS_PATH.read_text())
    assert all(table["reasons"].values())
    paths = [
        (place, name)
        for places, reasons in table["fields"].items()
        for place in places.split(" | ")
        for reason, names in reasons.items()
        for name in names
        if table["reasons"][reason]
    ]
    assert len(paths) == len(set(paths)) == len(pub.published_fields())


def test_a_run_says_which_fields_it_left_out(nothing, tmp_path, monkeypatch):
    """By name, without a value, also where the name is one."""
    assert "Left out" not in nothing[2].decode()
    known = pgu.reference_case_payload()
    new = {"invented_rate": 0.321, "rates": {"MyPlan": 0.321}, "0.321": 1}
    monkeypatch.setattr(pgu, "reference_case_payload", lambda: {**known, **new})
    json_file, markdown, printed = _written(_context(_answers()), tmp_path / "out")
    assert (json_file, markdown) == nothing[:2]
    (line,) = [row for row in printed.decode().splitlines() if "Left out" in row]
    assert line.endswith(
        ": reference_case.<other>, reference_case.invented_rate, reference_case.rates"
    )


@pytest.mark.parametrize(
    "name, answer",
    [
        ("genetic_profile", MADE_UP_GENES),
        ("has_vascular_disease", True),
        ("non_hdl", 160),
        ("systolic_bp", 150),
        ("egfr", 30),
    ],
)
def test_a_stricter_check_before_writing(name, answer, tmp_path, monkeypatch):
    monkeypatch.setitem(pub.UNANSWERED, name, answer)
    monkeypatch.setattr(pgu, "N_SIMULATIONS", 64)
    files = [tmp_path / "out.json", tmp_path / "out.md"]
    context = replace(_context(_answers()), output_json=files[0], output_md=files[1])
    with pytest.raises(pub.UnsourcedOutputError, match=name) as refused:
        pgu.main(context)
    assert "ultrarapid" not in str(refused.value)
    assert not any(path.exists() for path in files)


def test_a_stricter_check(other_logs, tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "supplements": [
                    {"id": i, "status": "considering"} for i in pgu.RISK_FACTOR_EFFECTS
                ]
            }
        )
    )
    plain = pub.without_private_inputs(_context(_answers(), protocol_json=protocol))
    sources = public_sources(
        {
            "profile": pub.public_profile_answers(plain.profile),
            "protocol_json": str(plain.protocol_json),
            "health_db": str(plain.health_db),
        }
    )
    context = replace(plain, health_db=other_logs)
    baseline = pgu.load_baseline(context)
    assert baseline["latest_lab_date"] == sources["baseline"]["latest_lab_date"]
    profile = pgu.apply_profile_inputs(context, baseline).profile
    assert (profile.non_hdl, profile.egfr) == (110, 90)
    pub.check_profile(profile, sources)
    for name, value in (
        ("has_vascular_disease", True),
        ("non_hdl", 160),
        ("systolic_bp", 150),
        ("egfr", 30),
    ):
        changed = replace(profile, **{name: value})
        assert pgu.profile_payload(changed) == pgu.profile_payload(profile)
        with pytest.raises(pub.UnsourcedOutputError, match=name):
            pub.check_profile(changed, sources)


def _changed_run(kind, tmp_path):
    """Published runs that differ in what the health database and the caller give."""
    context = _context(_answers())
    if kind == "a pooled study and a legacy overlap":
        return replace(context, overlap_mode="legacy_rank_retention")
    if kind == "one study and other statuses":
        path = tmp_path / "protocol.json"
        statuses = {"trazodone_50mg": "considering", "doxepin_3mg": "taking"}
        statuses |= {"creatine_5g": "stopped", "nr_300": "testing"}
        entries = [{"id": i, "status": s} for i, s in statuses.items()]
        path.write_text(json.dumps({"supplements": entries}))
        study = pgu.resolve_protocol_context().home_sleep_study.nights[0]
        return replace(context, home_sleep_study=study, protocol_json=path)
    profile = replace(context.profile, age=70, has_diabetes=True, bmi_category="obese")
    return replace(context, profile=profile)


@pytest.mark.parametrize(
    "kind",
    [
        "a pooled study and a legacy overlap",
        "one study and other statuses",
        "an older person with diabetes",
    ],
)
def test_every_field_that_a_run_writes_is_on_the_list(kind, tmp_path, monkeypatch):
    """A new field has to be looked at, and listed, before it can be published."""

    def listed(value, fields, left_out):
        value = pub.only_listed_fields(value, fields, left_out)
        if unknown := pub.unknown_fields(left_out):
            pytest.fail("not in published_fields.json:\n" + "\n".join(unknown))
        return value

    monkeypatch.setattr(pgu, "only_listed_fields", listed)
    _written(_changed_run(kind, tmp_path), tmp_path / "out")


def test_a_field_that_is_not_listed_is_left_out():
    left_out = set()
    value = {
        "items": [{"id": "nr_300", "invented_rate": 0.321}, {"costs": {"7": 1}}],
        "by_item": {"nr_300": {"cost": 1, "invented_rate": 0.321}},
        "invented_rates": {"likely": 0.321},
        "own words": 1,
    }
    value["by_item"]["MyPlan"] = 1
    fields = {"items", "items[].id", "items[].costs", "items[].costs.<number>"}
    fields |= {"by_item", "by_item.<item>", "by_item.<item>.cost"}
    assert pub.only_listed_fields(value, fields, left_out) == {
        "items": [{"id": "nr_300"}, {"costs": {"7": 1}}],
        "by_item": {"nr_300": {"cost": 1}},
    }
    assert left_out == {
        "items[].invented_rate",
        "by_item.<item>.invented_rate",
        "by_item.<other>",
        "invented_rates",
        "<other>",
    }


MADE_UP_ROUTINE = SelfReportedRoutine(strength=DeclaredDose(sessions_per_week=0.321))


@dataclass(frozen=True)
class PersonalProfile(Profile):
    """What a caller may well write: a profile with private fields of their own."""

    insurance_cost_share: float = 0.321


@dataclass(frozen=True)
class PersonalContext(pgu.ProtocolContext):
    """Puts the private inputs back wherever it is copied, and lets nobody see it."""

    my_plan: InsuranceContext = INVENTED

    def __post_init__(self):
        for name, value in (
            ("insurance", INVENTED),
            ("self_reported_routine", MADE_UP_ROUTINE),
            ("read_private_logs", True),
        ):
            object.__setattr__(self, name, value)


def test_a_callers_own_classes_bring_nothing_into_a_published_run(nothing, tmp_path):
    plain = _context(_answers())
    values = {field.name: getattr(plain, field.name) for field in fields(plain)}
    values["profile"] = PersonalProfile(**vars(plain.profile))
    context = PersonalContext(**values)
    assert context.read_private_logs and context.insurance is INVENTED
    cleared = pub.without_private_inputs(context)
    assert type(cleared) is pgu.ProtocolContext and type(cleared.profile) is Profile
    assert _written(context, tmp_path / "out") == nothing


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE bloodwork SET value = 'invented 0.321' WHERE marker = 'TSH'",
        "UPDATE bloodwork SET value = 'invented 0.321' WHERE marker = 'LDL'",
        "UPDATE bloodwork SET value = 9e999 WHERE marker = 'HDL'",
        "UPDATE bloodwork SET date = 'invented 0.321'",
    ],
)
def test_text_in_place_of_a_lab_is_refused_without_repeating_it(change, tmp_path):
    database = tmp_path / "health.db"
    shutil.copy(pgu.resolve_protocol_context(None).health_db, database)
    with sqlite3.connect(database) as conn:
        conn.execute(change)
    conn.close()
    with pytest.raises(ValueError, match="in the health database is no") as refused:
        pgu.load_baseline(_context(_answers(), health_db=database))
    assert "invented" not in str(refused.value) + repr(refused.value.__cause__)
    assert refused.value.__suppress_context__ or not refused.value.__context__


def _with_products(context, folder, products, listed):
    """The context on a copy of its database with these products, and a public list."""
    folder.mkdir()
    database = folder / "health.db"
    protocol = folder / "protocol.json"
    shutil.copy(context.health_db, database)
    protocol.write_text(json.dumps({"supplements": [{"id": i} for i in listed]}))
    with sqlite3.connect(database) as conn:
        # Unlike the made-up database, one that allows a row without a name.
        conn.execute("DROP TABLE catalog_product_mappings")
        conn.execute(
            "CREATE TABLE catalog_product_mappings (catalog_id TEXT, product_name TEXT)"
        )
        conn.executemany("INSERT INTO catalog_product_mappings VALUES (?, ?)", products)
    conn.close()
    return replace(context, health_db=database, protocol_json=protocol)


def test_a_published_run_names_only_products_from_the_public_list(tmp_path):
    names = {
        "nr_300": "blueprint_essential_capsules",
        "trazodone_50mg": "Invented plan, 32.1% copay",
        "melatonin_300mcg": " Invented plan, 32.1% copay ",
        "creatine_5g": "Another made-up name",
    }
    products = [*names.items(), ("glycine_2g", None), ("taurine_500_topup", None)]
    context = _with_products(_context(_answers()), tmp_path / "a", products, names)
    assert pgu.load_baseline(context)["supplying_products"] == names
    published = pgu.load_baseline(pub.without_private_inputs(context))
    assert published["supplying_products"] == {
        "creatine_5g": "Other product 1",
        "melatonin_300mcg": "Other product 2",
        "nr_300": "Blueprint Essential Capsules",
        "trazodone_50mg": "Other product 2",
    }


def test_a_published_run_keeps_to_the_items_of_the_public_file(
    tmp_path, monkeypatch, nothing_and_its_check
):
    for made_up in ("made_up_pill_1mg", "made_up_pill_2mg"):
        entry = replace(CATALOG["creatine_5g"], id=made_up, name=f"Item {made_up}")
        monkeypatch.setitem(CATALOG, made_up, entry)
    listed = ["nr_300", "creatine_5g", "magnesium_200"]
    of_listed = [("creatine_5g", "A made-up tub"), ("nr_300", "Another one")]
    others = [("made_up_pill_1mg", "A bottle"), ("made_up_pill_2mg", "A made-up tub")]
    loaded = []
    for folder, products in (("more", others + of_listed), ("listed", of_listed)):
        context = _with_products(
            _context(_answers()), tmp_path / folder, products, listed
        )
        loaded.append(pgu.load_baseline(pub.without_private_inputs(context)))
        # The person's own run keeps every item.
        own = pgu.load_baseline(context)["supplying_products"]
        assert own.keys() == {item_id for item_id, _ in products}
    assert loaded[0] == loaded[1]
    assert loaded[0]["supplying_products"] == {
        "creatine_5g": "Other product 1",
        "nr_300": "Other product 2",
    }
    # Without a public file, there are no such items.
    missing = replace(context, protocol_json=tmp_path / "none.json")
    published = pgu.load_baseline(pub.without_private_inputs(missing))
    assert published["supplying_products"] == {}

    # The check goes by the public file too.
    _, (text, markdown), sources = nothing_and_its_check
    payload = json.loads(text)
    products = {"made_up_pill_1mg": "Other product 1"}
    payload["baseline"]["supplying_products"] = products
    parts = {**sources["baseline"], "supplying_products": products}
    for item_ids, refused in ((["made_up_pill_1mg"], False), (["nr_300"], True)):
        changed = {**sources, "baseline": parts, "listed_items": item_ids}
        if not refused:
            pub.check_published(json.dumps(payload), markdown, changed)
            continue
        with pytest.raises(pub.UnsourcedOutputError, match="list of items") as error:
            pub.check_published(json.dumps(payload), markdown, changed)
        assert "made_up" not in str(error.value)


def test_the_type_of_a_sleep_study_is_one_of_two_words():
    study = pgu.resolve_protocol_context().home_sleep_study.nights[0]
    for given, shown in (("Home", "home"), ("home, Dr Invented", "other")):
        payload = pgu.sleep_study_payload(replace(study, study_type=given))
        assert payload["type"] == shown


def test_a_published_run_says_what_it_leaves_out(nothing):
    payload, markdown = json.loads(nothing[0]), nothing[1].decode()
    # Every missing input has its line, and none says that nothing was declared.
    missing = payload["summary"]["needs_input"]
    assert len(missing) == markdown.count("**needs input**") == 6
    assert "routine is declared" not in markdown and "Declare your" not in markdown
    # Strength is worth more than the range set before it had a mortality effect.
    assert payload["summary"]["items_outside_range"] >= 1
    assert "Outside range" in nothing[2].decode()
    assert payload["summary"]["private_inputs_note"] == pub.PRIVATE_INPUTS_NOTE
    assert f"- {pub.PRIVATE_INPUTS_NOTE}" in markdown
    assert {
        "blood_pressure",
        "alcohol_intake",
        "strength_routine",
        "interval_routine",
        "workout_log",
        "heart_disease_history",
    } <= set(payload["summary"]["needs_input"])
    assert markdown.count(NOT_READ) >= 2
    # What it values is the unknown status, not "no hypertension".
    profile = pgu.resolve_protocol_context(None).profile
    prior = pgu.hypertension_prevalence_prior(profile.age, profile.sex)
    assert payload["profile"]["hypertension_probability"] == prior["probability"]


def test_a_private_run_uses_the_answers_and_logs(tmp_path, other_logs):
    context = _context(
        ANSWERS["medication_no"],
        health_db=other_logs,
        publish_personal_inputs=True,
        publish_bp_readings=True,
        insurance=DC_MEDICAID_MANAGED_CARE,
    )
    written = _written(context, tmp_path / "out")
    payload, markdown = json.loads(written[0]), written[1].decode()
    assert payload["summary"]["private_inputs_note"] is None
    # This person answered nothing about exercise.
    # Nor whether they ever had heart disease or a stroke.
    assert payload["summary"]["needs_input"] == [
        "strength_routine",
        "interval_routine",
        "heart_disease_history",
    ]
    assert payload["profile"]["has_hypertension"] is True
    assert payload["profile"]["taking_bp_medication"] is False
    assert payload["profile"]["alcohol_drinks_per_week"] == 14.0
    plan = payload["cost_perspective"]["insurance_context"]
    assert plan == DC_MEDICAID_MANAGED_CARE.name
    (covered,) = [i for i in payload["items"] if i["id"] == "trazodone_50mg"]
    assert covered["insurance_context"] == plan
    assert 0 < covered["patient_annual_cost"] < covered["sticker_annual_cost"]
    assert pub.PRIVATE_INPUTS_NOTE not in markdown
    assert f"patient out-of-pocket; insurance context `{plan}`" in markdown
    # Every table marks an estimated price.
    priced = next(
        item
        for item in payload["items"]
        if item["cost_per_qaly"] and not item["shared_product"]
    )
    priced["price_is_estimate"] = True
    ranking = pgu.render_markdown(payload).split("\n## Ranking\n")[1]
    (row,) = [
        line
        for line in ranking.split("\n## ")[0].splitlines()
        if line.startswith(f"| {priced['name']} |")
    ]
    assert f"| about ${priced['cost_per_qaly']:,} |" in row
    assert "mean 151.0/96.0 mmHg" in markdown
    assert "- Alcohol intake: 14.0 drinks/week, logged on 14 days" in markdown


@pytest.mark.parametrize(
    "name, logs",
    [
        # One answer to each question, then the logs, then all of it at once.
        ("intervals_3", False),
        ("intervals_share", False),
        ("strength_5", False),
        ("alcohol_21", False),
        ("alcohol_on_profile", False),
        ("medication_yes", False),
        ("diagnosis", False),
        ("probability_0", False),
        ("no studies", False),
        ("one study", False),
        ("nothing", True),
        ("everything", True),
    ],
)
def test_the_published_files_do_not_change_with_an_answer(
    tmp_path, nothing, other_logs, monkeypatch, name, logs
):
    """End to end, byte for byte."""
    changes = {}
    if name == "no studies":
        changes["home_sleep_study"] = None
    if name == "one study":
        changes["home_sleep_study"] = pgu.SleepStudyResult(
            "psg", 42, study_date="2020-11-11"
        )
        changes["publish_sleep_studies"] = True
    if logs:
        changes = {
            "health_db": other_logs,
            "publish_bp_readings": True,
            "insurance": DC_MEDICAID_MANAGED_CARE,
        }
    context = _context(ANSWERS.get(name) or _answers(), **changes)
    if logs:
        # The answers may also be in the profile already, and in the environment.
        context = _resolved(context)
        assert context.profile_resolution is not None
        monkeypatch.setenv(PERSON_ENV, "unused.json")
    for wrote, reference in zip(_written(context, tmp_path / "out"), nothing):
        assert wrote.splitlines(keepends=True) == reference.splitlines(keepends=True)


def test_a_new_context_field_is_sorted_into_private_or_not():
    """A field added later has to be looked at before it can be published."""
    private = {"profile", "profile_resolution", "self_reported_routine"}
    private |= {"insurance", "read_private_logs", "home_sleep_study"}
    not_private = {
        "protocol_json",
        "health_db",
        "output_json",
        "output_md",
        "duration_construct",
        "breathing_mortality_gate_override",
        "overlap_mode",
        "residual_mode",
        "publish_bp_readings",
        "publish_sleep_studies",
        "publish_personal_inputs",
    }
    assert {f.name for f in fields(pgu.ProtocolContext)} == private | not_private
    assert not_private == {
        *pub.PUBLIC_CONTEXT_FIELDS,
        "publish_bp_readings",
        "publish_sleep_studies",
        "publish_personal_inputs",
    }


@pytest.fixture
def protocol_file(tmp_path):
    """Write a protocol file with these entries and return a context on it."""

    def write(*entries, **sections):
        path = tmp_path / "protocol.json"
        path.write_text(json.dumps({**sections, "supplements": list(entries)}))
        return _context(_answers(), protocol_json=path)

    return write


ITEM = "creatine_5g"
NOTE = "made-up note: twice on Tuesdays"
# Text fields a protocol file may have, but for the three that are read. The first
# stands for one added later.
UNREAD = (
    "a_field_added_later",
    "brand",
    "bundle_id",
    "category",
    "category_label",
    "db_product",
    "dose_notes",
    "evidence",
    "name",
    "notes",
    "serving_size",
    "source_url",
    "study_quality",
)


def test_other_text_in_the_protocol_file_is_never_published(
    protocol_file, tmp_path, capsys
):
    """Both files are the same, byte for byte, whatever else the file says."""
    # Every item has an entry, and every status and time of day is used, since each
    # section of the output has its own fields. Only items that are about sleep
    # anyway get a bedtime one: it makes an item part of the sleep-stack search,
    # which stops at a set number of combinations.
    bedtime = cycle(sorted(SLEEP_DOMAIN_TIMES_OF_DAY))
    daytime = cycle(
        time
        for time in pgu.PROTOCOL_TIMES_OF_DAY
        if time not in SLEEP_DOMAIN_TIMES_OF_DAY
    )
    statuses = {
        ITEM: "stopped",
        "vitamin_d_2000": "taking",
        "apap_nightly": "testing",
        "nasal_strips_nightly": "considering",
    }
    entries = [
        {
            "id": item_id,
            "status": statuses.get(item_id, "watching"),
            "time_of_day": next(
                bedtime if sleep_domain_reasons({"id": item_id}) else daytime
            ),
        }
        for item_id in CATALOG
    ]
    assert {entry["status"] for entry in entries} == set(pgu.PROTOCOL_STATUSES)
    assert {entry["time_of_day"] for entry in entries} == set(pgu.PROTOCOL_TIMES_OF_DAY)
    context = protocol_file(*entries)
    items = pgu.load_protocol_items(context)
    assert [{key: item[key] for key in entries[0]} for item in items] == entries
    plain = _written(context, tmp_path / "plain")
    capsys.readouterr()
    noted = {
        # An item's own output fields too, in case one is ever read from the file.
        **dict.fromkeys({*UNREAD, *items[0]}, NOTE),
        "ingredients": [{"ingredient": NOTE, "unit": NOTE}],
        "sources": [NOTE],
    }
    with_notes = _written(
        protocol_file(
            noted,
            *({**noted, **entry} for entry in entries),
            generated_at=NOTE,
            schedule={"meal_1": NOTE},
        ),
        tmp_path / "noted",
    )
    assert plain == with_notes
    printed = capsys.readouterr()
    published = (*(text.decode() for text in with_notes), printed.out, printed.err)
    assert not any(NOTE in text for text in published)
    # The report says what the sleep numbers in the other file rest on.
    baseline = json.loads(published[0])["baseline"]
    assert "\n".join(pgu.sleep_lines(baseline)) in published[1]


def test_an_item_has_only_these_fields(protocol_file):
    noted = {**dict.fromkeys(UNREAD, NOTE), "id": ITEM, "status": "taking"}
    for item in pgu.load_protocol_items(protocol_file(noted)):
        assert item.keys() == {
            "id",
            "name",
            "status",
            "category",
            "display_category",
            "annual_cost",
            "time_of_day",
        }


@pytest.mark.parametrize(
    "value",
    [NOTE, f"taking, {NOTE}", "taking,", "taking\u2028", "", None, 0, []],
)
def test_a_status_off_the_list_stops_the_run(value, protocol_file):
    with pytest.raises(ValueError) as error:
        pgu.load_protocol_items(protocol_file({"id": ITEM, "status": value}))
    assert str(error.value) == (
        f"{ITEM}: the protocol file's status must be one of "
        "considering, stopped, taking, testing, watching"
    )
    assert error.value.__cause__ is error.value.__context__ is None


@pytest.mark.parametrize("value", [NOTE, f"meal_1, {NOTE}", "meal_1,", "", " ", 0, []])
def test_a_time_of_day_off_the_list_stops_the_run(value, protocol_file):
    with pytest.raises(ValueError) as error:
        pgu.load_protocol_items(protocol_file({"id": ITEM, "time_of_day": value}))
    assert str(error.value) == (
        f"{ITEM}: the protocol file's time_of_day must be one or more of "
        "anytime, bedtime, before_bed, meal_1, meal_2, morning_mix"
    )
    assert error.value.__cause__ is error.value.__context__ is None


def test_only_the_words_of_a_time_of_day_are_kept(protocol_file):
    """Characters that ``str.strip`` drops are not published either."""
    padded = "\u001cmeal_1,\tbefore_bed\u2028\u00a0"
    [item] = [
        item
        for item in pgu.load_protocol_items(
            protocol_file({"id": ITEM, "time_of_day": padded})
        )
        if item["id"] == ITEM
    ]
    assert item["time_of_day"] == "meal_1, before_bed"


@pytest.mark.parametrize(
    "content", [f'{{"notes": "{NOTE}",}}'.encode(), NOTE.encode() + b"\xff", b"[]"]
)
def test_a_file_that_cannot_be_read_stops_the_run_without_its_text(
    content, protocol_file
):
    context = protocol_file()
    context.protocol_json.write_bytes(content)
    with pytest.raises(ValueError) as error:
        pgu.load_protocol_items(context)
    assert type(error.value) is ValueError
    assert error.value.args == ("the protocol file must be one JSON object",)
    assert error.value.__cause__ is error.value.__context__ is None


@pytest.mark.parametrize(
    "entry",
    [
        {"notes": NOTE},
        {"id": [NOTE]},
        {"id": {NOTE: NOTE}},
        {"id": 1},
        {"id": ""},
        NOTE,
        [NOTE],
    ],
)
def test_an_entry_with_no_usable_id_stops_the_run_without_its_text(
    entry, protocol_file
):
    with pytest.raises(ValueError, match="id") as error:
        pgu.load_protocol_items(protocol_file(entry))
    assert NOTE not in str(error.value)


def test_supplements_must_be_a_list(protocol_file):
    context = protocol_file()
    context.protocol_json.write_text(json.dumps({"supplements": NOTE}))
    with pytest.raises(ValueError, match="supplements") as error:
        pgu.load_protocol_items(context)
    assert NOTE not in str(error.value)


def test_a_stopped_item_is_neither_in_the_stack_nor_a_candidate(
    protocol_file, monkeypatch
):
    listed = [
        {"id": ITEM, "status": "stopped"},
        {"id": "vitamin_d_2000", "status": "taking"},
    ]
    items = pgu.load_protocol_items(protocol_file(*listed))
    assert next(item for item in items if item["id"] == ITEM)["status"] == "stopped"
    assert "vitamin_d_2000" in pgu.active_state_item_ids(items)
    assert ITEM not in pgu.active_state_item_ids(items)
    assert ITEM not in pgu.optimizable_protocol_item_ids(items)
    # Nor does the table of what to add or drop next list it.
    monkeypatch.setattr(
        pgu,
        "evaluate_protocol_state",
        lambda ids, *_: (
            {"_draws": np.zeros(2), "modeled_total_cost": len(ids)}
            | dict.fromkeys(("total_qaly", "stack_interaction_qaly"), 0.0)
        ),
    )
    estimates = {
        item["id"]: {
            "name": item["id"],
            "total_qaly": 0.0,
            "reference_case_status": "",
            "qaly_lineage": {"issues": []},
        }
        for item in items
    }
    rows = pgu.build_state_marginal_decision_table(
        items, estimates, {}, protocol_file(*listed)
    )
    actions = {row["id"]: row["action"] for row in rows}
    assert actions["vitamin_d_2000"] == "drop" and ITEM not in actions


def test_a_listed_status_and_time_of_day_are_used(protocol_file):
    context = protocol_file(
        {"id": ITEM, "status": "watching", "time_of_day": "meal_1, meal_2"},
        {"id": "vitamin_d_2000", "time_of_day": None},
    )
    items = {item["id"]: item for item in pgu.load_protocol_items(context)}
    assert items[ITEM]["status"] == "watching"
    assert items[ITEM]["time_of_day"] == "meal_1, meal_2"
    for item_id in ("vitamin_d_2000", "nr_300"):
        assert items[item_id]["time_of_day"] is None
        assert items[item_id]["status"] == "watching"
    assert not pgu.active_state_item_ids(list(items.values()))
    assert {item["category"] for item in items.values()} <= {
        "rx",
        "supplement",
        "sleep",
    }


@pytest.mark.parametrize("personal", [False, True])
@pytest.mark.parametrize("studies", [False, True])
def test_only_authorized_studies_reach_the_model(
    person_file, monkeypatch, personal, studies
):
    path = person_file(publish_personal_inputs=personal, publish_sleep_studies=studies)
    monkeypatch.setenv(PERSON_ENV, str(path))

    class BaselineReachedError(Exception):
        pass

    def load_baseline(context):
        assert (context.self_reported_routine is not None) is personal
        assert (context.home_sleep_study is not None) is (personal and studies)
        raise BaselineReachedError

    monkeypatch.setattr(pgu, "load_baseline", load_baseline)
    with pytest.raises(BaselineReachedError):
        pgu.main()


def test_a_published_baseline_is_independent_of_every_study_field():
    context = _context(_answers())
    assert context.home_sleep_study.nights
    nothing = _loaded(replace(context, home_sleep_study=None))
    assert _loaded(context) == nothing
    assert _loaded(replace(context, publish_sleep_studies=True)) == nothing
    other = pgu.SleepStudyResult(
        "psg", 44, study_date="2021-01-04", used_nasal_strips=True
    )
    assert _loaded(replace(context, home_sleep_study=other)) == nothing
    assert "baseline.derived.sleep_study" not in pub.published_fields()
    assert not pub.unknown_fields(["baseline.derived.sleep_study"])


def test_a_published_lab_date_covers_only_listed_labs(synthetic_snapshot):
    conn, context = synthetic_snapshot
    public = pub.without_private_inputs(context)
    before = pgu.load_baseline(public)
    conn.execute(
        "INSERT INTO bloodwork VALUES ('2099-04-30', 'Total Cholesterol', 206)"
    )
    conn.commit()
    assert pgu.load_baseline(public) == before
