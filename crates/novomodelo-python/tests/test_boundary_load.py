"""Python-parity tests for the date-driven boundary policy load.

`Study.train` and `novomodelo.run.run` both route a configured `policy.boundary`
through the same `apply_training_policy_mode` boundary block the CLI's
`novomodelo run` uses, but report it on the `novomodelo` logger in the binding's
own wording rather than the CLI's aligned summary block. This module is the
first Python-level coverage of that path: a self-boundary load (a case pointed
at its own freshly trained policy) proves the report reaches a Python caller,
and a renamed-hydro load proves the reject surface does too.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_boundary_load.py -v
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import shutil

import pytest
from test_policy_load_validation import (
    _copy_case_with_renamed_hydro,
    _restamp_policy_version,
)

_REPO_ROOT = pathlib.Path(__file__).parents[3]
VALID_CASE = str(_REPO_ROOT / "examples" / "1dtoy")

_UNDATED_PRICED_STATE_DATE = -(2**31)


def _set_boundary_policy(
    case_dir: pathlib.Path,
    source_policy_dir: pathlib.Path,
    *,
    strict: bool | None = None,
    cut_set: str | None = None,
) -> None:
    """Point `case_dir`'s `config.json` at `source_policy_dir` as a boundary
    source, merging into whatever `policy` block the case already declares.
    """
    config_path = case_dir / "config.json"
    config = json.loads(config_path.read_text())
    policy = config.get("policy", {})
    boundary: dict[str, object] = {"path": str(source_policy_dir)}
    if strict is not None:
        boundary["strict"] = strict
    if cut_set is not None:
        boundary["cut_set"] = cut_set
    policy["boundary"] = boundary
    config["policy"] = policy
    config_path.write_text(json.dumps(config))


def test_boundary_cut_set_all_loads_every_source_cut_active(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`policy.boundary.cut_set = all` loads every cut of a source pool its
    `level1` selection deactivated cuts of as active; the default `active`
    loads the flags as written.
    """
    import novomodelo.run

    source_output = tmp_path / "source"
    novomodelo.run.run(
        VALID_CASE,
        output_dir=str(source_output),
        config_overrides={
            "training.cut_selection": {
                "selection": {"method": "level1", "check_frequency": 1}
            },
            "training.stopping_rules": [{"type": "iteration_limit", "limit": 4}],
            "simulation.enabled": False,
        },
    )

    target_case = tmp_path / "target"
    shutil.copytree(VALID_CASE, target_case)
    stages_path = target_case / "stages.json"
    stages = json.loads(stages_path.read_text())
    stages["stages"] = stages["stages"][:2]
    stages_path.write_text(json.dumps(stages))

    def logged_counts(cut_set: str | None) -> tuple[int, int]:
        _set_boundary_policy(target_case, source_output / "policy", cut_set=cut_set)
        caplog.clear()
        caplog.set_level(logging.INFO, logger="novomodelo")
        novomodelo.run.run(
            str(target_case),
            output_dir=str(tmp_path / f"target_output_{cut_set}"),
            config_overrides={
                "training.stopping_rules": [{"type": "iteration_limit", "limit": 1}],
                "simulation.enabled": False,
            },
        )
        logged = "\n".join(
            r.getMessage() for r in caplog.records if r.name == "novomodelo"
        )
        counts = re.search(
            r"boundary cuts: (\d+) loaded from .* \((\d+) active", logged
        )
        assert counts, (
            f"expected the boundary cut counts in the novomodelo log: {logged}"
        )
        return int(counts.group(1)), int(counts.group(2))

    cuts, active = logged_counts(None)
    assert active < cuts, "power: the source must have deactivated a boundary cut"
    assert logged_counts("all") == (cuts, cuts)


def test_boundary_load_reports_source_date_and_reconciliation(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A compatible self-boundary load reports the source, priced date, and
    cut count, then the reconciliation summary, on the `novomodelo` logger.
    """
    import novomodelo.run

    source_output = tmp_path / "source"
    novomodelo.run.run(VALID_CASE, output_dir=str(source_output))
    source_policy_dir = source_output / "policy"
    assert source_policy_dir.exists(), (
        f"expected a policy checkpoint at {source_policy_dir}"
    )

    target_case = tmp_path / "target"
    shutil.copytree(VALID_CASE, target_case)
    _set_boundary_policy(target_case, source_policy_dir)

    target_output = tmp_path / "target_output"
    caplog.clear()
    caplog.set_level(logging.INFO, logger="novomodelo")
    novomodelo.run.run(str(target_case), output_dir=str(target_output))

    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "novomodelo")
    assert str(source_policy_dir) in logged, (
        f"expected the source path in the novomodelo log: {logged}"
    )
    priced_at = re.search(r"priced at (\d{4}-\d{2}-\d{2})", logged)
    assert priced_at, (
        f"expected a 'priced at <date>' clause in the novomodelo log: {logged}"
    )
    counts = re.search(
        r"boundary cuts: (\d+) loaded from .* \((\d+) active, priced at", logged
    )
    assert counts, (
        f"expected the loaded and active cut counts in the novomodelo log: {logged}"
    )
    assert counts.group(1) == counts.group(2), (
        f"every cut of a source run without cut selection is active: {logged}"
    )
    assert "boundary reconciliation:" in logged, (
        "expected the unchanged reconciliation summary line in the novomodelo "
        f"log: {logged}"
    )
    assert logged.index("boundary cuts:") < logged.index("boundary reconciliation:"), (
        "the source/date/count line must precede the reconciliation summary"
    )

    reconciliation_path = target_output / "training" / "boundary_reconciliation.json"
    assert reconciliation_path.is_file(), (
        f"expected {reconciliation_path} to be written"
    )
    envelope = json.loads(reconciliation_path.read_text(encoding="utf-8"))
    assert envelope["boundary_date"] == priced_at.group(1), (
        f"{reconciliation_path.name}: boundary_date {envelope['boundary_date']!r} "
        f"must equal the logged priced-at date {priced_at.group(1)!r}"
    )
    assert envelope["report"]["reconciled"] is True, (
        f"{reconciliation_path.name}: expected report.reconciled to be True, "
        f"got {envelope['report']['reconciled']!r}"
    )


def test_boundary_load_strict_accepts_a_faithful_self_boundary(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A self-boundary load under `policy.boundary.strict = True` is not a
    superset of itself, so it loads cleanly and still reports the
    reconciliation summary on the `novomodelo` logger.
    """
    import novomodelo.run

    source_output = tmp_path / "strict_source"
    novomodelo.run.run(VALID_CASE, output_dir=str(source_output))
    source_policy_dir = source_output / "policy"
    assert source_policy_dir.exists(), (
        f"expected a policy checkpoint at {source_policy_dir}"
    )

    target_case = tmp_path / "strict_target"
    shutil.copytree(VALID_CASE, target_case)
    _set_boundary_policy(target_case, source_policy_dir, strict=True)

    caplog.clear()
    caplog.set_level(logging.INFO, logger="novomodelo")
    novomodelo.run.run(
        str(target_case), output_dir=str(tmp_path / "strict_target_output")
    )

    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "novomodelo")
    assert "boundary reconciliation:" in logged, (
        f"expected the reconciliation summary line in the novomodelo log: {logged}"
    )


def test_boundary_load_rejects_a_mismatched_source(tmp_path: pathlib.Path) -> None:
    """A source checkpoint naming a different hydro raises `ValidationError`,
    naming the offending hydro in the message.
    """
    import novomodelo.errors
    import novomodelo.run

    source_output = tmp_path / "source"
    novomodelo.run.run(VALID_CASE, output_dir=str(source_output))
    source_policy_dir = source_output / "policy"

    mismatched_hydro_id = 77
    target_case = tmp_path / "mismatched_target"
    target_case.mkdir()
    _copy_case_with_renamed_hydro(
        pathlib.Path(VALID_CASE), target_case, new_hydro_id=mismatched_hydro_id
    )
    _set_boundary_policy(target_case, source_policy_dir)

    with pytest.raises(
        novomodelo.errors.ValidationError, match="boundary cut error"
    ) as exc_info:
        novomodelo.run.run(
            str(target_case), output_dir=str(tmp_path / "mismatched_output")
        )

    assert str(mismatched_hydro_id) in str(exc_info.value), (
        f"expected the reject message to name hydro {mismatched_hydro_id}: "
        f"{exc_info.value}"
    )


def test_boundary_load_rejects_an_undated_checkpoint_with_validation_error(
    tmp_path: pathlib.Path,
) -> None:
    """A boundary source whose every pool carries the undated sentinel is
    refused with `ValidationError` once the run applies its policy mode.
    """
    import novomodelo
    import novomodelo.errors
    import novomodelo.results
    import novomodelo.run

    source_output = tmp_path / "source"
    novomodelo.run.run(VALID_CASE, output_dir=str(source_output))

    loaded = novomodelo.results.load_policy(str(source_output))
    for stage in loaded["stage_cuts"]:
        stage["priced_state_date"] = _UNDATED_PRICED_STATE_DATE
    undated_output = tmp_path / "undated"
    novomodelo.write_policy_checkpoint(
        str(undated_output / "policy"),
        loaded["stage_cuts"],
        loaded["metadata"],
        loaded["stage_bases"],
        loaded["stage_states"],
    )

    target_case = tmp_path / "target"
    shutil.copytree(VALID_CASE, target_case)
    _set_boundary_policy(target_case, undated_output / "policy")

    with pytest.raises(
        novomodelo.errors.ValidationError,
        match=(
            "boundary cut error: configuration validation error: "
            "boundary policy checkpoint at .* "
            "carries no priced_state_date on any pool"
        ),
    ):
        novomodelo.run.run(str(target_case), output_dir=str(tmp_path / "target_output"))


def test_boundary_load_rejects_a_source_written_by_another_version(
    tmp_path: pathlib.Path,
) -> None:
    """A self-boundary source restamped to record another novomodelo version is
    refused with `PolicyIncompatibleError`, naming both versions (the
    same-version self-boundary is
    `test_boundary_load_reports_source_date_and_reconciliation`).
    """
    import novomodelo
    import novomodelo.errors
    import novomodelo.run

    source_output = tmp_path / "source"
    novomodelo.run.run(VALID_CASE, output_dir=str(source_output))
    source_policy_dir = source_output / "policy"

    other_version = _restamp_policy_version(source_policy_dir)

    target_case = tmp_path / "target"
    shutil.copytree(VALID_CASE, target_case)
    _set_boundary_policy(target_case, source_policy_dir)

    with pytest.raises(
        novomodelo.errors.PolicyIncompatibleError,
        match=f"written by novomodelo {other_version}",
    ) as exc_info:
        novomodelo.run.run(str(target_case), output_dir=str(tmp_path / "target_output"))

    assert novomodelo.__version__ in str(exc_info.value), (
        f"expected the running version in the message: {exc_info.value}"
    )
