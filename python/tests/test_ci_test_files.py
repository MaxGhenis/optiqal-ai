"""CI splits the suite into parts. Together they must run every test file once."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "python" / "scripts" / "ci_test_files.py"
spec = importlib.util.spec_from_file_location("ci_test_files", SCRIPT)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def test_the_parts_cover_every_test_file_exactly_once():
    listed = Counter(name for part in ci.PARTS for name in ci.files_for(part))
    tests = ROOT / "python" / "tests"
    every = {path.relative_to(tests).as_posix() for path in tests.rglob("test_*.py")}
    assert set(listed) | set(ci.LOCAL_ONLY) == every
    assert not set(listed) & set(ci.LOCAL_ONLY)
    assert set(listed.values()) == {1}


def test_a_nested_file_runs_even_when_it_shares_a_name(tmp_path, monkeypatch):
    (tmp_path / "subset").mkdir()
    for name in ("test_a.py", "test_sleep_items.py", "subset/test_sleep_items.py"):
        (tmp_path / name).touch()
    monkeypatch.setattr(ci, "TESTS", tmp_path)
    assert ci.files_for("rest") == ["subset/test_sleep_items.py", "test_a.py"]


def test_the_workflow_runs_every_part():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    parts = workflow["jobs"]["python"]["strategy"]["matrix"]["part"]
    assert sorted(parts) == sorted(ci.PARTS)


def test_an_unknown_part_is_an_error():
    with pytest.raises(ValueError, match="part must be one of"):
        ci.files_for("everything")
