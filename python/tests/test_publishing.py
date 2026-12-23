"""What a ground-up run publishes from the protocol file.

``main`` writes to a public site's data folder by default. Item statuses and times
of day are published from the protocol file, and no other text in it may be. Every
protocol entry here is made up.
"""

import json
from dataclasses import replace
from itertools import cycle

import pytest

from optiqal import protocol_ground_up as pgu
from optiqal.catalog import CATALOG
from optiqal.sleep_stack import SLEEP_DOMAIN_TIMES_OF_DAY, sleep_domain_reasons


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
    entries = [
        {
            "id": item_id,
            "status": pgu.status_for_category(item.category),
            "time_of_day": next(
                bedtime if sleep_domain_reasons({"id": item_id}) else daytime
            ),
        }
        for item_id, item in CATALOG.items()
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
    assert "\n".join(pgu.sleep_duration_lines(baseline)) in published[1]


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


@pytest.mark.parametrize("value", [NOTE, f"taking, {NOTE}", "taking,", "", None, 0, []])
def test_a_status_off_the_list_stops_the_run(value, protocol_file):
    with pytest.raises(ValueError) as error:
        pgu.load_protocol_items(protocol_file({"id": ITEM, "status": value}))
    assert str(error.value) == (
        f"{ITEM}: the protocol file's status must be one of "
        "considering, taking, testing, watching"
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
