"""What calls share can be read and copied, and nobody can change it."""

import copy
import json
import pickle
from dataclasses import asdict

import pytest

from optiqal.catalog import UNINSURED
from optiqal.read_only import ReadOnlyDict


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.__setitem__("a", 2),
        lambda d: d.__delitem__("a"),
        lambda d: d.__ior__({"a": 2}),
        lambda d: d.update(a=2),
        lambda d: d.setdefault("b", 2),
        lambda d: d.pop("a"),
        lambda d: d.popitem(),
        lambda d: d.clear(),
    ],
)
def test_every_way_to_change_it_is_refused(change):
    kept = ReadOnlyDict(a=1)
    with pytest.raises(TypeError, match="read-only"):
        change(kept)
    assert kept == {"a": 1}


def test_it_copies_pickles_and_goes_to_json():
    kept = ReadOnlyDict(a=1)
    for again in (
        copy.copy(kept),
        copy.deepcopy(kept),
        pickle.loads(pickle.dumps(kept)),
    ):
        assert again == kept and type(again) is ReadOnlyDict
    assert json.loads(json.dumps(kept)) == kept
    assert dict(kept) | {"a": 2} == {"a": 2}
    rates = asdict(UNINSURED)["denial_rate"]
    assert rates == UNINSURED.denial_rate and rates is not UNINSURED.denial_rate
