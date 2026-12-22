"""What a ground-up run publishes from the protocol file.

``main`` writes to a public site's data folder by default. Item statuses and times
of day are published from the protocol file, and no other text in it may be. All
values are synthetic.
"""

import json
from dataclasses import replace

import pytest

from optiqal import protocol_ground_up as pgu
from optiqal.catalog import CATALOG


def _written(context, folder):
    """The bytes of the two files ``main`` writes."""
    folder.mkdir()
    out = folder / "out.json", folder / "out.md"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pgu, "N_SIMULATIONS", 64)
        patch.setattr(pgu.time, "perf_counter", lambda: 0.0)
        pgu.main(replace(context, output_json=out[0], output_md=out[1]))
    return tuple(path.read_bytes() for path in out)


@pytest.fixture
def protocol_file(tmp_path):
    """Write a protocol file with these entries and return a context on it."""

    def write(*entries, **sections):
        path = tmp_path / "protocol.json"
        path.write_text(json.dumps({**sections, "supplements": list(entries)}))
        return replace(pgu.resolve_protocol_context(None), protocol_json=path)

    return write


ITEM = "creatine_5g"
NOTE = "made-up note: twice on Tuesdays"
# Text fields a protocol file may have, but for the three that are read.
UNREAD = (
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
    entry = {"id": ITEM, "status": "taking", "time_of_day": "meal_1"}
    # An item's own output fields too, in case one is ever read from the file.
    [item] = [
        item
        for item in pgu.load_protocol_items(protocol_file(entry))
        if item["id"] == ITEM
    ]
    assert {key: item[key] for key in entry} == entry
    noted = {
        **dict.fromkeys({*UNREAD, *item} - entry.keys(), NOTE),
        "ingredients": [{"ingredient": NOTE, "unit": NOTE}],
        "sources": [NOTE],
    }
    # Every item has notes, since each section of the output has its own fields.
    entries = [{**noted, "id": item_id} for item_id in (*CATALOG, NOTE)]
    entries.append({**noted, **entry})
    plain = _written(protocol_file(entry), tmp_path / "plain")
    capsys.readouterr()
    with_notes = _written(
        protocol_file(*entries, generated_at=NOTE, schedule={"meal_1": NOTE}),
        tmp_path / "noted",
    )
    assert plain == with_notes
    printed = capsys.readouterr()
    published = (*(text.decode() for text in with_notes), printed.out, printed.err)
    assert not any(NOTE in text for text in published)


@pytest.mark.parametrize("value", [NOTE, f"taking, {NOTE}", "taking,", "", None, 0, []])
def test_a_status_off_the_list_stops_the_run(value, protocol_file):
    with pytest.raises(ValueError) as error:
        pgu.load_protocol_items(protocol_file({"id": ITEM, "status": value}))
    assert str(error.value) == (
        f"{ITEM}: the protocol file's status must be one of "
        "considering, taking, testing, watching"
    )
    assert error.value.__cause__ is error.value.__context__ is None


@pytest.mark.parametrize("value", [NOTE, f"meal_1, {NOTE}", "meal_1,", "", 0, []])
def test_a_time_of_day_off_the_list_stops_the_run(value, protocol_file):
    with pytest.raises(ValueError) as error:
        pgu.load_protocol_items(protocol_file({"id": ITEM, "time_of_day": value}))
    assert str(error.value) == (
        f"{ITEM}: the protocol file's time_of_day must be one or more of "
        "anytime, bedtime, before_bed, meal_1, meal_2, morning_mix"
    )
    assert error.value.__cause__ is error.value.__context__ is None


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
        category = CATALOG[item_id].category
        assert items[item_id]["status"] == pgu.status_for_category(category)
