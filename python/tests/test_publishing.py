"""What a ground-up run publishes from the protocol file.

``main`` writes to a public site's data folder by default. The protocol file is
the public list of what a person takes: its items, statuses and times of day are
published, and any other text in it must not be. All values are synthetic.
"""

import json
from dataclasses import replace

import pytest

from optiqal import protocol_ground_up as pgu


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


NOTE = "made-up note: twice on Tuesdays"
# Every text field the site's protocol file has, but for the three that are read.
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


def test_text_in_the_protocol_file_is_never_published(protocol_file, tmp_path):
    """Both files are the same, byte for byte, whatever else the file says."""
    entry = {"id": "strength_maintenance", "status": "taking", "time_of_day": "meal_1"}
    # An item's own output fields too, in case one is ever read from the file.
    [item] = [
        item
        for item in pgu.load_protocol_items(protocol_file(entry))
        if item["id"] == entry["id"]
    ]
    assert {key: item[key] for key in entry} == entry
    unread = {*UNREAD, *item, "a_new_field"} - entry.keys()
    noted = {
        **dict.fromkeys(unread, NOTE),
        "ingredients": [{"ingredient": NOTE, "unit": NOTE}],
        "sources": [NOTE],
        **entry,
    }
    not_an_item = {**noted, "id": NOTE}
    plain = _written(protocol_file(entry), tmp_path / "plain")
    with_notes = _written(
        protocol_file(noted, not_an_item, generated_at=NOTE, schedule={"meal_1": NOTE}),
        tmp_path / "noted",
    )
    assert plain == with_notes
    assert not any(NOTE.encode() in text for text in with_notes)


@pytest.mark.parametrize("key", ["status", "time_of_day"])
def test_the_protocol_file_takes_only_listed_values(key, protocol_file):
    context = protocol_file({"id": "creatine_5g", key: f"meal_1, {NOTE}"})
    with pytest.raises(ValueError, match=f"creatine_5g: .*{key}") as error:
        pgu.load_protocol_items(context)
    assert "note" not in str(error.value)


def test_a_listed_status_and_time_of_day_are_used(protocol_file):
    context = protocol_file(
        {"id": "creatine_5g", "status": "watching", "time_of_day": "meal_1, meal_2"}
    )
    items = {item["id"]: item for item in pgu.load_protocol_items(context)}
    assert items["creatine_5g"]["status"] == "watching"
    assert items["creatine_5g"]["time_of_day"] == "meal_1,meal_2"
    assert items["vitamin_d_2000"]["time_of_day"] is None
