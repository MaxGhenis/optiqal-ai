"""Frozen-value and fail-closed tests for the central prior registry."""

from __future__ import annotations

import ast
import inspect
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from optiqal.cardiometabolic import RISK_FACTOR_EFFECTS
from optiqal.catalog import EVIDENCE_EFFECT_MULTIPLIERS, EXERCISE_ITEM_IDS
from optiqal.confounding import (
    CATEGORY_PRIORS,
    EVIDENCE_ADJUSTMENTS,
    INTERVENTION_PRIORS,
    PROTOCOL_INTERVENTION_PRIORS,
    SAME_EFFECT_AS,
    STUDY_QUALITY_SHRINKAGE,
    ConfoundingPrior,
)
from optiqal.intervention import INTERVENTIONS_DIR, Intervention
from optiqal.priors import load_priors
from optiqal.protocol_ground_up import StackSpec, make_spec
from optiqal.qol_evidence import (
    AUTHORED_RESIDUAL_OPTIMISM_PRIOR,
    QOL_STUDY_QUALITY_SHRINKAGE,
    QOL_TRANSPORT_PRIORS,
)

PYTHON_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path(__file__).with_name("fixtures") / "priors_2026-09-04.json"
SHIPPED_INTERVENTIONS = INTERVENTIONS_DIR


def _beta_values(rows: dict) -> dict[str, list[float]]:
    return {key: [row["alpha"], row["beta"]] for key, row in rows.items()}


def _runtime_beta_values(rows: dict) -> dict[str, list[float]]:
    return {key: [prior.alpha, prior.beta] for key, prior in rows.items()}


def _literal_projection(priors: dict) -> dict:
    qol = priors["qol_transport"]
    authored = qol["authored_residual_optimism"]
    return {
        "version": priors["version"],
        "confounding": {
            section: _beta_values(priors["confounding"][section])
            for section in (
                "categories",
                "interventions",
                "protocol_interventions",
            )
        },
        "evidence_adjustments": {
            key: row["alpha_multiplier"]
            for key, row in priors["evidence_adjustments"].items()
        },
        "study_quality_retention": {
            key: row["retention"]
            for key, row in priors["study_quality_shrinkage"].items()
        },
        "qol_transport": {
            "study_quality_retention": {
                key: row["retention"]
                for key, row in qol["study_quality_shrinkage"].items()
            },
            "categories": _beta_values(qol["categories"]),
            "authored_residual_optimism": [authored["alpha"], authored["beta"]],
        },
        "evidence_effect_multipliers": {
            key: row["multiplier"]
            for key, row in priors["evidence_effect_multipliers"].items()
        },
    }


# Catalog prior rows added after the 2026-09-04 fixture was frozen. The fixture
# is never edited to admit them: everything else must still equal it exactly,
# and every extra row must be declared here.
POST_FREEZE_INTERVENTION_PRIORS = frozenset(
    {"l_theanine_200_bedtime", "eight_sleep_pod6_upgrade"}
)

# Rows deleted after the freeze, from both item tables: exercise items take the
# exercise category's prior.
DELETED_SINCE_FREEZE = EXERCISE_ITEM_IDS
# From the protocol table only: these items are valued by what trials found they do to
# cholesterol and blood pressure, so on that path there is no hazard ratio to shrink.
PROTOCOL_ROWS_DELETED_SINCE_FREEZE = frozenset(RISK_FACTOR_EFFECTS) - {
    "magnesium_citrate_150"  # It never had a row.
}

# Personal rows deleted after the freeze: the item takes the catalog's own prior.
# Finasteride's, a mean share of 0.11 without a source, dates from when its ratio was 1.0.
DELETED_PERSONAL_SINCE_FREEZE = frozenset({"finasteride_1.25mg"})

# Rows deleted after the freeze, from both item tables: the item has another one's effect
# on deaths, and so its prior.
TAKES_THE_PRIOR_OF = {"omega3_epa_2g": "omega3_clo"}


def _frozen_priors() -> dict:
    """The frozen rows, less the declared deletions."""
    priors = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for section in ("interventions", "protocol_interventions"):
        for key in (*DELETED_SINCE_FREEZE, *TAKES_THE_PRIOR_OF):
            del priors["confounding"][section][key]
    for key in PROTOCOL_ROWS_DELETED_SINCE_FREEZE | DELETED_PERSONAL_SINCE_FREEZE:
        del priors["confounding"]["protocol_interventions"][key]
    return priors


def _without_post_freeze_rows(priors: dict) -> dict:
    trimmed = deepcopy(priors)
    for key in POST_FREEZE_INTERVENTION_PRIORS:
        trimmed["confounding"]["interventions"].pop(key)
    return trimmed


def test_loaded_priors_equal_frozen_fixture() -> None:
    expected = _frozen_priors()
    loaded = load_priors()
    added = set(loaded["confounding"]["interventions"]) - set(
        expected["confounding"]["interventions"]
    )
    assert added == POST_FREEZE_INTERVENTION_PRIORS
    assert _without_post_freeze_rows(loaded) == expected


def test_runtime_tables_equal_frozen_fixture() -> None:
    expected = _literal_projection(_frozen_priors())
    confounding = expected["confounding"]
    assert SAME_EFFECT_AS == TAKES_THE_PRIOR_OF
    for section in ("interventions", "protocol_interventions"):
        for key, other in TAKES_THE_PRIOR_OF.items():
            confounding[section][key] = confounding[section][other]
    assert _runtime_beta_values(CATEGORY_PRIORS) == confounding["categories"]
    assert {
        key: value
        for key, value in _runtime_beta_values(INTERVENTION_PRIORS).items()
        if key not in POST_FREEZE_INTERVENTION_PRIORS
    } == confounding["interventions"]
    assert (
        _runtime_beta_values(PROTOCOL_INTERVENTION_PRIORS)
        == confounding["protocol_interventions"]
    )
    assert EVIDENCE_ADJUSTMENTS == expected["evidence_adjustments"]
    assert STUDY_QUALITY_SHRINKAGE == {
        key: round(1.0 - retention, 12)
        for key, retention in expected["study_quality_retention"].items()
    }

    qol = expected["qol_transport"]
    assert QOL_STUDY_QUALITY_SHRINKAGE == {
        key: round(1.0 - retention, 12)
        for key, retention in qol["study_quality_retention"].items()
    }
    assert _runtime_beta_values(QOL_TRANSPORT_PRIORS) == qol["categories"]
    assert [
        AUTHORED_RESIDUAL_OPTIMISM_PRIOR.alpha,
        AUTHORED_RESIDUAL_OPTIMISM_PRIOR.beta,
    ] == qol["authored_residual_optimism"]
    assert EVIDENCE_EFFECT_MULTIPLIERS == expected["evidence_effect_multipliers"]


def test_runtime_prior_metadata_comes_from_registry() -> None:
    priors = load_priors()
    for section, runtime in (
        ("categories", CATEGORY_PRIORS),
        ("interventions", INTERVENTION_PRIORS),
    ):
        for key, prior in runtime.items():
            row = priors["confounding"][section][TAKES_THE_PRIOR_OF.get(key, key)]
            assert prior.rationale == row.get("rationale", "")
            assert prior.calibration_sources == row.get("calibration_sources", [])


def test_load_priors_is_cached() -> None:
    assert load_priors() is load_priors()


def _write_modified_priors(tmp_path: Path, mutate) -> Path:
    data = deepcopy(load_priors())
    mutate(data)
    path = tmp_path / "priors.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.update({"unknown": {}}), "unknown keys"),
        (
            lambda data: data["confounding"]["categories"]["exercise"].update(
                {"unknown": 1}
            ),
            "unknown keys",
        ),
        (
            lambda data: data["confounding"]["interventions"].update(
                {"unknown_item": {"alpha": 1, "beta": 1, "source": "Unknown"}}
            ),
            "unknown keys",
        ),
        (
            lambda data: data["confounding"]["protocol_interventions"].update(
                {"unknown_item": {"alpha": 1, "beta": 1, "source": "Unknown"}}
            ),
            "unknown keys",
        ),
        (
            lambda data: data["confounding"]["categories"]["exercise"].update(
                {"alpha": 0}
            ),
            "alpha must be positive",
        ),
        (
            lambda data: data["confounding"]["categories"]["exercise"].update(
                {"beta": math.nan}
            ),
            "beta must be finite",
        ),
        (
            lambda data: data["study_quality_shrinkage"]["rct_standard"].update(
                {"retention": 1.01}
            ),
            "retention must be in",
        ),
        (
            lambda data: data["evidence_adjustments"]["rct"].update(
                {"alpha_multiplier": math.inf}
            ),
            "alpha_multiplier must be finite",
        ),
        (
            lambda data: data["evidence_effect_multipliers"]["low"].update(
                {"multiplier": -0.1}
            ),
            "multiplier must be positive",
        ),
        (
            lambda data: data["confounding"].pop("categories"),
            "missing keys",
        ),
    ],
)
def test_load_priors_rejects_malformed_values(
    tmp_path: Path, mutate, message: str
) -> None:
    path = _write_modified_priors(tmp_path, mutate)
    with pytest.raises(ValueError, match=message):
        load_priors(path)


def test_shipped_yaml_priors_resolve_to_registry() -> None:
    paths = sorted(SHIPPED_INTERVENTIONS.glob("*.yaml"))
    assert paths, f"no intervention YAMLs under {SHIPPED_INTERVENTIONS}"
    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data["id"] not in INTERVENTION_PRIORS:
            continue
        intervention = Intervention.from_yaml(path)
        prior = intervention.confounding_prior
        canonical = INTERVENTION_PRIORS[data["id"]]
        assert prior is not canonical
        assert prior is not None
        assert (prior.alpha, prior.beta) == (canonical.alpha, canonical.beta)
        assert prior.rationale == canonical.rationale
        assert prior.calibration_sources == canonical.calibration_sources


def test_known_yaml_prior_must_match_registry() -> None:
    yaml_text = """
id: walking_30min_daily
name: Walking
category: exercise
confounding:
  prior: {type: beta, alpha: 99, beta: 1}
"""
    with pytest.raises(ValueError, match="does not match priors.yaml"):
        Intervention.from_yaml_string(yaml_text)


def test_known_id_without_inline_prior_keeps_category_fallback() -> None:
    intervention = Intervention.from_yaml_string(
        """
id: quit_smoking
name: Quit smoking
category: substance
"""
    )
    prior = intervention.confounding_prior
    category = CATEGORY_PRIORS["substance"]
    assert prior is not None
    assert (prior.alpha, prior.beta) == (category.alpha, category.beta)


def test_arbitrary_yaml_can_keep_an_inline_prior() -> None:
    intervention = Intervention.from_yaml_string(
        """
id: user_supplied_item
name: User supplied item
category: other
confounding:
  prior: {type: beta, alpha: 2.5, beta: 7.5}
  rationale: User supplied
  calibration_sources: [User source]
"""
    )
    prior = intervention.confounding_prior
    assert prior is not None
    assert (prior.alpha, prior.beta) == (2.5, 7.5)
    assert prior.rationale == "User supplied"
    assert prior.calibration_sources == ["User source"]


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    )


def _parameter_order(target) -> list[str]:
    """Positional parameter names of a callable, for resolving positional args."""
    return [
        name
        for name, parameter in inspect.signature(target).parameters.items()
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]


#: Call sites where a numeric literal would reintroduce a hand-set Beta prior into
#: runtime code. ``None`` guards every argument; a set guards only those parameters,
#: because ``make_spec`` and ``StackSpec`` legitimately take numeric literals for
#: observed_hr, log_sd, qol_annual and the rest.
_PRIOR_BEARING_CALLS: dict[str, frozenset[str] | None] = {
    "ConfoundingPrior": None,
    "make_spec": frozenset({"conf_alpha", "conf_beta"}),
    "StackSpec": frozenset({"conf_alpha", "conf_beta"}),
}
_POSITIONAL_NAMES = {
    "ConfoundingPrior": _parameter_order(ConfoundingPrior),
    "make_spec": _parameter_order(make_spec),
    "StackSpec": _parameter_order(StackSpec),
}


def _guarded_literal_arguments(node: ast.Call, function_name: str) -> bool:
    """Whether this call passes a numeric literal in a prior-bearing position."""
    guarded = _PRIOR_BEARING_CALLS[function_name]
    positional = _POSITIONAL_NAMES[function_name]

    for index, argument in enumerate(node.args):
        if isinstance(argument, ast.Starred):
            continue
        name = positional[index] if index < len(positional) else None
        if guarded is not None and name not in guarded:
            continue
        if _is_numeric_literal(argument):
            return True

    for keyword in node.keywords:
        if guarded is not None and keyword.arg not in guarded:
            continue
        if _is_numeric_literal(keyword.value):
            return True

    return False


def test_no_numeric_literal_prior_constructors_in_runtime_code() -> None:
    """Beta parameters must reach runtime objects through priors.yaml, not literals.

    ConfoundingPrior is guarded on every argument. make_spec and StackSpec carry the
    protocol pipeline's per-item priors alongside genuinely literal fields, so only
    their conf_alpha and conf_beta are guarded, by name for keywords and by
    signature position for positional arguments.
    """
    violations = []
    for path in sorted((PYTHON_ROOT / "optiqal").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else None
            )
            if function_name not in _PRIOR_BEARING_CALLS:
                continue
            if _guarded_literal_arguments(node, function_name):
                violations.append(
                    f"{path.relative_to(PYTHON_ROOT)}:{node.lineno} ({function_name})"
                )
    assert not violations, "numeric prior literals: " + ", ".join(violations)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("ConfoundingPrior(alpha=1.2, beta=6.0)", True),
        ("ConfoundingPrior(1.2, 6.0)", True),
        ("ConfoundingPrior(alpha=row['alpha'], beta=row['beta'])", False),
        ("make_spec('x', observed_hr=0.9, log_sd=0.1)", False),
        ("make_spec('x', observed_hr=0.9, conf_alpha=2.0)", True),
        ("make_spec('x', observed_hr=0.9, conf_beta=-4.0)", True),
        ("make_spec('x', conf_alpha=prior['alpha'])", False),
        ("StackSpec(item_id='x', observed_hr=0.9, qol_annual=0.003)", False),
        ("StackSpec(item_id='x', conf_alpha=2.5, conf_beta=4.0)", True),
    ],
)
def test_prior_literal_guard_recognizes_its_call_shapes(
    source: str, expected: bool
) -> None:
    """The guard is only worth having if it fires on the shapes it claims to catch."""
    call = ast.parse(source, mode="eval").body
    assert isinstance(call, ast.Call)
    name = call.func.id
    assert _guarded_literal_arguments(call, name) is expected


def test_mortality_tier_keys_match_the_study_quality_vocabulary():
    """The loader's pinned tier set and confounding.StudyQuality must not drift apart."""
    from typing import get_args

    from optiqal import confounding, priors

    assert priors._MORTALITY_STUDY_QUALITY_KEYS == set(
        get_args(confounding.StudyQuality)
    )
    assert set(confounding.STUDY_QUALITY_SHRINKAGE) == set(
        get_args(confounding.StudyQuality)
    )
