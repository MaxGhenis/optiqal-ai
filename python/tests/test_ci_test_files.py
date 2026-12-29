"""CI splits the suite into parts. Together they must run every test file once."""

import ast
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
    listed = Counter(name for part in ci.FILE_PARTS for name in ci.files_for(part))
    tests = ROOT / "python" / "tests"
    every = {path.relative_to(tests).as_posix() for path in tests.rglob("test_*.py")}
    assert set(listed) | set(ci.LOCAL_ONLY) == every
    assert not set(listed) & set(ci.LOCAL_ONLY)
    assert set(listed.values()) == {1}


def test_a_nested_file_runs_even_when_it_shares_a_name(tmp_path, monkeypatch):
    (tmp_path / "subset").mkdir()
    for name in ("test_a.py", "test_publishing.py", "subset/test_publishing.py"):
        (tmp_path / name).touch()
    monkeypatch.setattr(ci, "TESTS", tmp_path)
    assert ci.files_for("rest") == ["subset/test_publishing.py", "test_a.py"]


def test_a_test_with_its_own_part_is_left_out_of_its_files_part():
    test = "tests/test_publishing.py::test_the_published_files_do_not_change_with_an_answer"
    assert ci.arguments_for("publishing-answers") == [test]
    assert ci.arguments_for("publishing") == [
        "tests/test_publishing.py",
        f"--deselect={test}[",
    ]
    every = [argument for part in ci.PARTS for argument in ci.arguments_for(part)]
    assert sum(argument.startswith("--") for argument in every) == len(ci.SINGLE_TESTS)


@pytest.mark.parametrize("test", ci.SINGLE_TESTS.values())
def test_a_test_with_its_own_part_runs_once_for_each_parameter(test):
    # It is left out of its file's part by the "[" of its parameters. Without them it
    # would run in both parts.
    file, name = test.split("::")
    (function,) = (
        node
        for node in ast.parse((ci.TESTS / file).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    marks = [ast.unparse(decorator) for decorator in function.decorator_list]
    assert any(mark.startswith("pytest.mark.parametrize(") for mark in marks)


def test_the_workflow_runs_every_part():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    parts = workflow["jobs"]["python"]["strategy"]["matrix"]["part"]
    assert sorted(parts) == sorted(ci.PARTS)


def test_an_unknown_part_is_an_error():
    with pytest.raises(ValueError, match="part must be one of"):
        ci.files_for("everything")
