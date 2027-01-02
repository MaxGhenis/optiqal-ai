"""Item texts describe the item, or quote the inputs they were given.

No text may state an age or a lab as fact, and a missing lab takes a reference
value.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from dataclasses import replace

import pytest

from optiqal import protocol_ground_up as pg
from optiqal.catalog import CATALOG

STATED_FACT = re.compile(
    r"\b\d{2}[- ]years?[- ]old\b"
    r"|\byou(?: are|'re) (?:now )?(?:\d|young|old)"
    r"|\b(?:at|aged?|at age) \d{2}\b(?! months)"
    r"|\bat your age\b|\bcurrent use reveals\b|\bI \w+ed\b"
    r"|\b(?:LDL|HbA1c|HDL|triglycerides|creatinine|eGFR) (?:is |of |at )?\d"
    r"|\byou already (?:have|get|run|take|train)\b"
    r"|\balready (?:good|favorable|getting|in the nonsevere)\b"
    r"|\bcurrently owned\b"
    r"|\b(?:still clearly below target|a live issue|an active problem|confirmed mild OSA)\b"
    r"|(?-i:\bNone\b)",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def specs():
    context = pg.resolve_protocol_context(None)
    baseline = pg.load_baseline(context)
    built = pg.build_specs(baseline, context)
    built.update(pg.build_additional_specs(baseline, context))
    return built


def _stated(texts):
    return {
        item_id: match.group(0)
        for item_id, *item_texts in texts
        for text in item_texts
        if text and (match := STATED_FACT.search(text))
    }


def test_no_item_text_states_an_age_or_a_lab_as_fact(specs):
    texts = [(i, spec.personalization, spec.rationale) for i, spec in specs.items()]
    assert _stated(texts) == {}


def test_catalog_notes_are_generic():
    assert _stated((i, entry.notes) for i, entry in CATALOG.items()) == {}
    assert not [i for i, e in CATALOG.items() if re.search(r"\bMax\b", e.notes or "")]


@pytest.mark.parametrize(
    "rei, finding, appliance",
    [
        (None, "No home sleep study", "a backup to PAP"),
        (1.0, "showed no OSA (REI 1.0/hr)", "little for an oral appliance to treat"),
        # The words fit the number that is printed.
        (4.96, "showed mild OSA (REI 5.0/hr)", "a concrete option"),
        (9.0, "showed mild OSA (REI 9.0/hr)", "a concrete option"),
        (20.0, "showed moderate OSA (REI 20.0/hr)", "a concrete option"),
        (30.0, "showed severe OSA (REI 30.0/hr)", "PAP comes first"),
    ],
)
def test_the_sleep_apnea_texts_follow_the_study(rei, finding, appliance):
    study = {"rei": rei, "date": "2026-01-02"}
    assert finding in pg.pap_personalization(study, 0.4)
    assert finding in (text := pg.oral_appliance_personalization(study, 0.4))
    assert appliance in text
    # An appliance can still have a value then, and this says what it goes by.
    basis = "a sleep burden from the study and any wearable data, and by an upper-"
    assert (basis in text) is (rei == 1.0)
    assert (basis in pg.pap_personalization(study, 0.4)) is (rei is not None)


def test_vitamin_d_text_follows_the_level():
    assert "No 25(OH)D level" in pg.vitamin_d_personalization(None)
    assert "replete" in pg.vitamin_d_personalization(45.0)
    low = pg.vitamin_d_personalization(14.0)
    assert "14.0 ng/mL" in low and "replete" not in low


def test_the_report_says_when_a_typical_level_stands_in_for_a_lab():
    names = "LDL HDL Triglycerides HbA1c eGFR Creatinine".split() + ["Vitamin D"]
    known = {"latest_lab_date": "2026-01-02", "labs": dict.fromkeys(names, 90.0)}
    assert "typical" not in pg.render_lab_line(known)
    assert (
        pg.lipid_need_text(pg.resolved_context(None, known).person)
        == "your lipid need from LDL before treatment and measured triglycerides"
    )
    missing = {**known, "labs": {**known["labs"], "LDL": None}}
    line = pg.render_lab_line(missing)
    assert "the model takes LDL as 116 mg/dL, typical for US adults" in line
    assert "triglycerides as" not in line
    assert "typical US level" in pg.lipid_need_text(
        pg.resolved_context(None, missing).person
    )


def test_missing_labs_take_the_reference_level():
    assert pg.lab_or_reference(None, "LDL") == 116.0
    assert pg.lab_or_reference(90, "LDL") == 90.0
    # Unmeasured kidney function changes nothing.
    assert pg.REFERENCE_LABS["eGFR"] == 80.0
    assert pg.REFERENCE_LABS["Creatinine"] == 1.1


@pytest.mark.parametrize(
    "level, need", [(45.0, 0.0), (30.0, 0.0), (20.0, 0.5), (10.0, 1.0), (4.0, 1.0)]
)
def test_the_need_for_vitamin_d_follows_a_measured_level(level, need):
    assert pg.vitamin_d_need(level) == need


def test_a_level_of_vitamin_d_that_nobody_measured_is_not_a_replete_one(tmp_path):
    """Without one, the item is the catalog's own: its ratio, with its share."""
    delete = "DELETE FROM bloodwork WHERE marker = 'Vitamin D'"
    update = "UPDATE bloodwork SET value = 30 WHERE marker = 'Vitamin D'"

    def deaths(statement):
        context = _on_a_copy(tmp_path, statement)
        baseline = pg.load_baseline(context)
        context = pg.apply_profile_inputs(context, baseline)
        spec = pg.build_specs(baseline, context)["vitamin_d_2000"]
        simulated = pg.simulate_structured_qaly(
            spec, "vitamin_d_2000", person=context.person
        )
        return baseline["derived"]["vitamin_d_need"], spec, simulated["mortality_qaly"]

    need, spec, missing = deaths(delete)
    assert need is None and spec.observed_hr is None and spec.log_sd is None
    need, spec, replete = deaths(update)
    entry = CATALOG["vitamin_d_2000"]
    assert need == 0.0 and spec.log_sd == pytest.approx(0.05 * entry.log_sd)
    # Half of the effect on average, against 5% of it.
    assert missing == pytest.approx(10 * replete, rel=0.15)


def _on_a_copy(tmp_path, statement, *values):
    """The default context on a copy of the made-up health database, changed."""
    context = replace(
        pg.resolve_protocol_context(None),
        health_db=tmp_path / "health.db",
        output_json=tmp_path / "out.json",
        output_md=tmp_path / "out.md",
    )
    shutil.copy(pg.resolve_protocol_context(None).health_db, context.health_db)
    with sqlite3.connect(context.health_db) as conn:
        conn.execute(statement, values)
    conn.close()
    return context


def test_the_cardio_need_takes_the_reference_level_for_a_missing_lab(tmp_path):
    """The same need as for a person measured at that level."""

    def need(sql, *values):
        baseline = pg.load_baseline(_on_a_copy(tmp_path, sql, *values))
        return baseline["derived"]["cardio_need"]

    for name in ("LDL", "Triglycerides"):
        level = pg.REFERENCE_LABS[name]
        missing = need("DELETE FROM bloodwork WHERE marker = ?", name)
        update = "UPDATE bloodwork SET value = ? WHERE marker = ?"
        # The reference is already untreated. The lab reflects garlic and cocoa.
        measured = (level + 0.48) * (1 - 5.90 / level) if name == "LDL" else level
        assert missing == need(update, measured, name)
        assert missing < need(update, 1.5 * level, name)


@pytest.mark.parametrize("name", sorted(pg.REFERENCE_LABS))
def test_a_missing_lab_counts_as_its_reference_level(name, tmp_path):
    """In everything that the baseline derives, and not only in the constant."""
    delete = "DELETE FROM bloodwork WHERE marker = ?"
    update = "UPDATE bloodwork SET value = ? WHERE marker = ?"
    missing = pg.load_baseline(_on_a_copy(tmp_path, delete, name))
    level = pg.REFERENCE_LABS[name]
    if name == "LDL":
        level = (level + 0.48) * (1 - 5.90 / level)
    at_reference = pg.load_baseline(_on_a_copy(tmp_path, update, level, name))
    assert missing["labs"][name] is None
    assert missing["derived"] == at_reference["derived"]


def test_a_later_row_without_a_value_does_not_hide_an_earlier_lab(tmp_path):
    before = pg.load_baseline()
    after = pg.load_baseline(
        _on_a_copy(tmp_path, "INSERT INTO bloodwork VALUES ('2099-01-01', 'LDL', NULL)")
    )
    assert after["labs"] == before["labs"] and before["labs"]["LDL"] is not None
    assert after["latest_lab_date"] == before["latest_lab_date"]


def test_the_reasons_follow_the_labs(tmp_path):
    def specs(context):
        baseline = pg.load_baseline(context)
        return {
            **pg.build_specs(baseline, context),
            **pg.build_additional_specs(baseline, context),
        }

    measured = pg.resolve_protocol_context(None)
    without = _on_a_copy(tmp_path, "DELETE FROM bloodwork WHERE marker = 'LDL'")
    by_need = {"omega3_epa_2g", "omega3_clo"}
    by_ldl = {"statin_5mg", "cocoa_flavanols_500", "garlic_1200", "egcg_400"}
    for context, need, ldl in (
        (measured, "your lipid need", "Your LDL cholesterol was measured as"),
        (without, "typical US", "Your LDL cholesterol is not measured"),
    ):
        texts = specs(context)
        for item_ids, phrase in ((by_need, need), (by_ldl, ldl)):
            for item_id in item_ids:
                assert phrase in texts[item_id].personalization, item_id
    # These don't depend on an answer or a lab, so they are true for anyone.
    for item_id in ("metformin_500mg", "empagliflozin", "berberine_500"):
        text = texts[item_id].personalization
        assert "starting risk" in text, item_id
        assert "no extra trial benefit" in text, item_id


def test_a_person_without_a_sleep_study_gets_a_report(tmp_path, monkeypatch):
    monkeypatch.setattr(pg, "N_SIMULATIONS", 64)
    context = replace(
        pg.resolve_protocol_context(None),
        home_sleep_study=None,
        output_json=tmp_path / "out.json",
        output_md=tmp_path / "out.md",
    )
    pg.main(context)
    payload = json.loads(context.output_json.read_text())
    assert payload["baseline"]["derived"]["sleep_study"] == {}
    texts = {item["id"]: item["personalization"] for item in payload["items"]}
    for item_id in ("apap_nightly", "oral_appliance_custom"):
        assert "No home sleep study is on record" in texts[item_id]


@pytest.mark.parametrize("kept", [None, "LDL"])
def test_the_report_is_written_without_labs(tmp_path, monkeypatch, kept):
    monkeypatch.setattr(pg, "N_SIMULATIONS", 64)
    context = _on_a_copy(tmp_path, "DELETE FROM bloodwork WHERE marker IS NOT ?", kept)
    pg.main(context)
    payload = json.loads(context.output_json.read_text())
    texts = [(i["id"], i["personalization"], i["rationale"]) for i in payload["items"]]
    assert _stated(texts) == {}
    labs = payload["baseline"]["labs"]
    assert {name for name, value in labs.items() if value is not None} == {kept} - {
        None
    }
    (line,) = [
        line
        for line in context.output_md.read_text().splitlines()
        if line.startswith("- Latest labs")
    ]
    if kept is None:
        assert line == (
            "- Latest labs: none on record. **needs input**; the model takes LDL as 116 "
            "mg/dL and triglycerides as 110 mg/dL, typical for US adults"
        )
    else:
        assert f"LDL {labs['LDL']}, HDL not on record" in line
    assert "None" not in line
    details = [
        item["assumptions"].get("model_details") or {} for item in payload["items"]
    ]
    details = [each for each in details if "a1c" in each]
    # The model assumes both, and a file must not show them as measured.
    assert details and all(each["a1c"] is each["glucose"] is None for each in details)
    assert "lipid_labs" in payload["summary"]["needs_input"]
