"""CLI-vs-Python output file-set equality gate.

Every output file the CLI write path produces must also be produced by the
Python bindings write path -- the Python-parity hard rule stated in this
project's `CLAUDE.md`: "every output file the CLI writes must also be written
by the Python bindings." The existing `test_*_parity.py` / `test_outputs.py`
suite checks per-file byte/column parity one file at a time; none of them
asserts that neither write path gains or loses a file the other does not.
This module closes that gap: it runs both write paths end-to-end on each case
and asserts the two output trees contain the exact same SET of relative file
paths. The equality gate compares file SETS ONLY -- never bytes, never
columns, since content parity is already covered by the `test_*_parity.py`
suite and duplicating it here would be dead coverage.

`novomodelo-python` is excluded from the cargo workspace (it needs a Python
interpreter to build), so `cargo test --workspace` never runs this gate; it
runs in novomodelo-python's own test job, e.g.:

    maturin develop --release --manifest-path crates/novomodelo-python/Cargo.toml
    pytest crates/novomodelo-python/tests/test_cli_python_file_set_parity.py -v

The fixture case (`examples/deterministic/d28-decomp-weekly-monthly`) ships
training and simulation both enabled with 5 simulated scenarios, so a single
run exercises the surface most prone to drift between the two hand-maintained
write paths: `scenario_summary.parquet`, the reshaped `paths.parquet`, the
per-entity simulation Parquet files (buses/costs/hydros/thermals/
hydro_bus_generation), and the Hive-partitioned `scenario_id=NNNN/` layout.
The recursive walk (`_output_compare.relative_files`) reads that layout by
listing the directory tree directly (`Path.rglob`), never through a pyarrow
hive-partition dataset inference: `scenario_id` is both the Hive partition key
AND an in-file Int32 column, so `pyarrow.dataset`'s schema-merging would raise
on the collision. A plain directory walk has no such ambiguity.

The second case (`examples/deterministic/d57-fpha-zero-turbine-capacity`) has
one plant that requests FPHA but has no turbine capacity. It is here to check
that both write paths list that plant under the `no_turbine_capacity` key of
`training/hydro_models.json`, with the same `frozen_turbining` row.

The third case (`examples/deterministic/d59-parameter-sum-useful-volume-floor`)
declares a generic constraint with a parameter-sum coefficient on a
useful-volume term and a `per_unit` slack, and its simulation writes a
generic-violation partition. It is here to check that both write paths emit
the `generic_constraints/` echo files and the
`simulation/violations/generic/` partition.

The fourth case (`examples/deterministic/d60-stage-outflow-volume-cap`)
declares a stage outflow-volume constraint, and its simulation writes a
generic-violation partition.

The fifth case (`boundary`) is a trimmed copy of `dual_calendar_boundary` whose
`policy.boundary` loads a policy trained on the same deck. It is here to check
that both write paths emit `training/boundary_reconciliation.json`, which no
other case writes.

The sixth case (`forward_export`) is a copy of `examples/1dtoy` with three
iterations and `exports.forward_passes` set to iterations 1 and 2. It is here to
check that both write paths emit the forward-pass export, which only a run with
that key writes.

The seventh case (`statistics`) is a copy of `examples/1dtoy` with
`exports.statistics` on for the simulation and the forward passes. It is here to
check that both write paths emit the two statistics trees.
`test_statistics_output_parity.py` compares their bytes.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil

import pyarrow.parquet as pq
import pytest
from _post_study_decks import build_self_boundary_case

from _novomodelo_cli import resolve_cli_binary, run_cli
from _output_compare import relative_files

_REPO_ROOT = pathlib.Path(__file__).parents[3]
D28_CASE = _REPO_ROOT / "examples" / "deterministic" / "d28-decomp-weekly-monthly"
D57_CASE = _REPO_ROOT / "examples" / "deterministic" / "d57-fpha-zero-turbine-capacity"
D59_CASE = (
    _REPO_ROOT / "examples" / "deterministic" / "d59-parameter-sum-useful-volume-floor"
)
D60_CASE = _REPO_ROOT / "examples" / "deterministic" / "d60-stage-outflow-volume-cap"
TOY_CASE = _REPO_ROOT / "examples" / "1dtoy"

_SCENARIO_PARTITION_RE = re.compile(r"scenario_id=(\d{4})")

_ECHO_FILES = (
    "generic_constraints/rows.parquet",
    "generic_constraints/terms.parquet",
    "generic_constraints/data_reads.parquet",
)

# The per-entity simulation subdirectories D28 (training + simulation, 5
# scenarios) populates. With scenario_summary.parquet, paths.parquet and the
# Hive scenario_id=NNNN/ partitions asserted below, they are the drift-prone
# surface.
_EXPECTED_SIMULATION_ENTITY_DIRS = (
    "buses",
    "costs",
    "hydros",
    "thermals",
    "hydro_bus_generation",
)


def _file_set_diff_message(
    cli_root: pathlib.Path,
    py_root: pathlib.Path,
    cli_files: set[str],
    py_files: set[str],
) -> str:
    """Build a diff-naming message for a CLI-vs-Python file-set mismatch."""
    only_cli = sorted(cli_files - py_files)
    only_py = sorted(py_files - cli_files)
    lines = [
        "CLI and Python output file sets diverge "
        "(the Python-parity hard rule requires them equal):"
    ]
    if only_cli:
        lines.append(f"  present in CLI output ({cli_root}) but missing from Python:")
        lines.extend(f"    {name}" for name in only_cli)
    if only_py:
        lines.append(f"  present in Python output ({py_root}) but missing from CLI:")
        lines.extend(f"    {name}" for name in only_py)
    return "\n".join(lines)


@pytest.fixture(scope="module")
def d28_cli_output(
    tmp_path_factory: pytest.TempPathFactory, cli_binary: pathlib.Path
) -> pathlib.Path:
    """Run D28 (training + simulation enabled) through the compiled CLI binary."""
    assert D28_CASE.is_dir(), f"the D28 fixture must exist at {D28_CASE}"
    output_dir = tmp_path_factory.mktemp("d28_cli_out")
    run_cli(D28_CASE, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def d28_python_output(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Run D28 through the module-level Python bindings entry point."""
    import novomodelo.run

    assert D28_CASE.is_dir(), f"the D28 fixture must exist at {D28_CASE}"
    output_dir = tmp_path_factory.mktemp("d28_python_out")
    novomodelo.run.run(str(D28_CASE), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module")
def d57_cli_output(
    tmp_path_factory: pytest.TempPathFactory, cli_binary: pathlib.Path
) -> pathlib.Path:
    """Run D57 (one zero-turbine-capacity FPHA plant) through the compiled CLI binary."""
    assert D57_CASE.is_dir(), f"the D57 fixture must exist at {D57_CASE}"
    output_dir = tmp_path_factory.mktemp("d57_cli_out")
    run_cli(D57_CASE, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def d57_python_output(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Run D57 through the module-level Python bindings entry point."""
    import novomodelo.run

    assert D57_CASE.is_dir(), f"the D57 fixture must exist at {D57_CASE}"
    output_dir = tmp_path_factory.mktemp("d57_python_out")
    novomodelo.run.run(str(D57_CASE), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module")
def d59_cli_output(
    tmp_path_factory: pytest.TempPathFactory, cli_binary: pathlib.Path
) -> pathlib.Path:
    """Run D59 (a parameter-sum useful-volume floor) through the compiled CLI binary."""
    assert D59_CASE.is_dir(), f"the D59 fixture must exist at {D59_CASE}"
    output_dir = tmp_path_factory.mktemp("d59_cli_out")
    run_cli(D59_CASE, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def d59_python_output(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Run D59 through the module-level Python bindings entry point."""
    import novomodelo.run

    assert D59_CASE.is_dir(), f"the D59 fixture must exist at {D59_CASE}"
    output_dir = tmp_path_factory.mktemp("d59_python_out")
    novomodelo.run.run(str(D59_CASE), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module")
def d60_cli_output(
    tmp_path_factory: pytest.TempPathFactory, cli_binary: pathlib.Path
) -> pathlib.Path:
    """Run D60 (a stage outflow-volume constraint) through the compiled CLI binary."""
    assert D60_CASE.is_dir(), f"the D60 fixture must exist at {D60_CASE}"
    output_dir = tmp_path_factory.mktemp("d60_cli_out")
    run_cli(D60_CASE, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def d60_python_output(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Run D60 through the module-level Python bindings entry point."""
    import novomodelo.run

    assert D60_CASE.is_dir(), f"the D60 fixture must exist at {D60_CASE}"
    output_dir = tmp_path_factory.mktemp("d60_python_out")
    novomodelo.run.run(str(D60_CASE), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module")
def boundary_case(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Build the self-boundary case both write paths run."""
    return build_self_boundary_case(tmp_path_factory.mktemp("boundary_case"))


@pytest.fixture(scope="module")
def boundary_cli_output(
    tmp_path_factory: pytest.TempPathFactory,
    boundary_case: pathlib.Path,
    cli_binary: pathlib.Path,
) -> pathlib.Path:
    """Run the self-boundary case through the compiled CLI binary."""
    output_dir = tmp_path_factory.mktemp("boundary_cli_out")
    run_cli(boundary_case, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def boundary_python_output(
    tmp_path_factory: pytest.TempPathFactory, boundary_case: pathlib.Path
) -> pathlib.Path:
    """Run the self-boundary case through the module-level Python bindings entry point."""
    import novomodelo.run

    output_dir = tmp_path_factory.mktemp("boundary_python_out")
    novomodelo.run.run(str(boundary_case), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module")
def forward_export_case(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Copy 1dtoy with three iterations and the forward-pass export on."""
    case_dir = tmp_path_factory.mktemp("forward_export_case")
    shutil.copytree(TOY_CASE, case_dir, dirs_exist_ok=True)
    config_path = case_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
    config["exports"] = {
        "forward_passes": {"iterations": {"method": "list", "values": [1, 2]}}
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return case_dir


@pytest.fixture(scope="module")
def forward_export_cli_output(
    tmp_path_factory: pytest.TempPathFactory,
    forward_export_case: pathlib.Path,
    cli_binary: pathlib.Path,
) -> pathlib.Path:
    """Run the forward-pass export case through the compiled CLI binary."""
    output_dir = tmp_path_factory.mktemp("forward_export_cli_out")
    run_cli(forward_export_case, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def forward_export_python_output(
    tmp_path_factory: pytest.TempPathFactory, forward_export_case: pathlib.Path
) -> pathlib.Path:
    """Run the forward-pass export case through the module-level Python bindings entry point."""
    import novomodelo.run

    output_dir = tmp_path_factory.mktemp("forward_export_python_out")
    novomodelo.run.run(str(forward_export_case), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module")
def statistics_case(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Copy 1dtoy with the forward-pass export and both statistics trees on."""
    case_dir = tmp_path_factory.mktemp("statistics_case")
    shutil.copytree(TOY_CASE, case_dir, dirs_exist_ok=True)
    config_path = case_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training"]["selection"]["forward_passes"] = 2
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
    config["simulation"]["selection"]["num_scenarios"] = 8
    config["exports"] = {
        "forward_passes": {"iterations": {"method": "list", "values": [1, 2]}},
        "statistics": {"simulation": True, "forward_passes": True},
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return case_dir


@pytest.fixture(scope="module")
def statistics_cli_output(
    tmp_path_factory: pytest.TempPathFactory,
    statistics_case: pathlib.Path,
    cli_binary: pathlib.Path,
) -> pathlib.Path:
    """Run the statistics case through the compiled CLI binary."""
    output_dir = tmp_path_factory.mktemp("statistics_cli_out")
    run_cli(statistics_case, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def statistics_python_output(
    tmp_path_factory: pytest.TempPathFactory, statistics_case: pathlib.Path
) -> pathlib.Path:
    """Run the statistics case through the module-level Python bindings entry point."""
    import novomodelo.run

    output_dir = tmp_path_factory.mktemp("statistics_python_out")
    novomodelo.run.run(str(statistics_case), output_dir=str(output_dir))
    return output_dir


@pytest.mark.parametrize(
    "case", ["d28", "d57", "d59", "d60", "boundary", "forward_export", "statistics"]
)
def test_cli_python_output_file_sets_are_equal(
    case: str, request: pytest.FixtureRequest
) -> None:
    """The CLI and Python write paths produce the exact same set of output files.

    Compares only the SET of relative file paths -- never bytes or columns,
    which the existing `test_*_parity.py` suite already covers per-file. An
    output added to one write path but not the other (the failure mode this
    gate exists to catch -- see `test_missing_python_output_file_fails_the_gate`
    for a live demonstration) fails here with the exact missing/extra
    filename named in the assertion message.
    """
    cli_output: pathlib.Path = request.getfixturevalue(f"{case}_cli_output")
    py_output: pathlib.Path = request.getfixturevalue(f"{case}_python_output")
    cli_files = relative_files(cli_output)
    py_files = relative_files(py_output)
    assert cli_files == py_files, _file_set_diff_message(
        cli_output, py_output, cli_files, py_files
    )


def test_zero_turbine_case_lists_the_plant_on_both_paths(
    d57_cli_output: pathlib.Path, d57_python_output: pathlib.Path
) -> None:
    """Both write paths list D57's zero-turbine-capacity plant in hydro_models.json.

    Non-vacuity check for the D57 file-set case: the plant must reach the
    `no_turbine_capacity` key of `training/hydro_models.json` on the CLI and
    on the Python path alike. Its `frozen_turbining` row must list both study
    stages without capacity and no dropped floor on both paths as well.
    """
    expected = [{"hydro_id": 0, "name": "H0-Degenerate"}]
    expected_frozen = [
        {
            "hydro_id": 0,
            "name": "H0-Degenerate",
            "no_capacity_stage_ids": [0, 1],
            "partial_capacity_stage_ids": [],
            "dropped_floors": [],
        }
    ]
    for root in (d57_cli_output, d57_python_output):
        summary = json.loads((root / "training" / "hydro_models.json").read_text())
        assert summary["no_turbine_capacity"] == expected, (
            f"unexpected no_turbine_capacity in {root}"
        )
        assert summary["frozen_turbining"] == expected_frozen, (
            f"unexpected frozen_turbining in {root}"
        )


def test_generic_constraint_case_writes_the_echo_and_the_violations_on_both_paths(
    d59_cli_output: pathlib.Path, d59_python_output: pathlib.Path
) -> None:
    """Both write paths emit D59's generic-constraint echo and violation partition.

    Non-vacuity check for the D59 file-set case: without these two paths on
    both sides, the file-set equality test would pass on a case that never
    reached the generic-constraint outputs.
    """
    expected = (
        *_ECHO_FILES,
        "simulation/violations/generic/scenario_id=0000/data.parquet",
    )
    for root in (d59_cli_output, d59_python_output):
        files = relative_files(root)
        for rel in expected:
            assert rel in files, f"D59 output {root} is missing {rel}"


def test_stage_volume_case_echoes_the_declared_coefficient_on_both_paths(
    d60_cli_output: pathlib.Path, d60_python_output: pathlib.Path
) -> None:
    """Both write paths emit D60's echo and violation partition, with the declared coefficient.

    Non-vacuity check for the D60 file-set case: the echo must label the
    stage-volume term `hydro_outflow_volume` and carry the coefficient as
    declared, not multiplied by the block duration.
    """
    expected = (
        *_ECHO_FILES,
        "simulation/violations/generic/scenario_id=0000/data.parquet",
    )
    for root in (d60_cli_output, d60_python_output):
        files = relative_files(root)
        for rel in expected:
            assert rel in files, f"D60 output {root} is missing {rel}"
        terms = pq.read_table(root / "generic_constraints/terms.parquet")
        columns = terms.to_pydict()
        assert columns["variable_kind"] == ["hydro_outflow_volume"] * 3, root
        assert columns["coefficient"] == [1.0] * 3, root


def test_boundary_case_writes_the_reconciliation_file_on_both_paths(
    boundary_cli_output: pathlib.Path, boundary_python_output: pathlib.Path
) -> None:
    """Both write paths emit the self-boundary case's reconciliation file.

    Non-vacuity check for the boundary file-set case: without this path on
    both sides, the file-set equality test would pass on a case that never
    applied a boundary.
    """
    expected = "training/boundary_reconciliation.json"
    for root in (boundary_cli_output, boundary_python_output):
        assert expected in relative_files(root), (
            f"boundary output {root} is missing {expected}"
        )


def test_forward_export_case_writes_the_export_on_both_paths(
    forward_export_cli_output: pathlib.Path,
    forward_export_python_output: pathlib.Path,
) -> None:
    """Both write paths emit the forward-pass export of the key-on case.

    Non-vacuity check for the forward-export file-set case: without these
    paths on both sides, the file-set equality test would pass on a case that
    never wrote the export.
    """
    expected = (
        "training/forward_passes/metadata.json",
        "training/dictionaries/forward_passes.csv",
        "training/forward_passes/summary/iteration=0001/data.parquet",
        "training/forward_passes/summary/iteration=0002/data.parquet",
    )
    costs_glob = (
        "training/forward_passes/costs/iteration=0001/forward_pass=*/data.parquet"
    )
    for root in (forward_export_cli_output, forward_export_python_output):
        files = relative_files(root)
        for rel in expected:
            assert rel in files, f"forward-export output {root} is missing {rel}"
        assert list(root.glob(costs_glob)), (
            f"forward-export output {root} has no file matching {costs_glob}"
        )


def test_statistics_case_writes_both_statistics_trees_on_both_paths(
    statistics_cli_output: pathlib.Path,
    statistics_python_output: pathlib.Path,
) -> None:
    """Both write paths emit the simulation and forward-pass statistics trees.

    Non-vacuity check for the statistics file-set case: without these paths on
    both sides, the file-set equality test would pass on a case that never
    wrote a statistics tree.
    """
    expected = (
        "simulation/statistics/_SUCCESS",
        "simulation/statistics/metadata.json",
        "simulation/statistics/scenario_summary.parquet",
        "training/forward_passes/statistics/_SUCCESS",
        "training/forward_passes/statistics/metadata.json",
        "training/forward_passes/statistics/summary/iteration=0001/data.parquet",
        "training/forward_passes/statistics/summary/iteration=0002/data.parquet",
    )
    for root in (statistics_cli_output, statistics_python_output):
        files = relative_files(root)
        for rel in expected:
            assert rel in files, f"statistics output {root} is missing {rel}"


def test_case_exercises_the_drift_prone_output_surface(
    d28_python_output: pathlib.Path,
) -> None:
    """D28 genuinely produces the outputs most prone to CLI/Python drift.

    Non-vacuity check for the gate above: training + simulation with 5
    scenarios must produce the scenario cost summary, the reshaped per-
    scenario path table, at least one file per per-entity simulation
    subdirectory, and multiple `scenario_id=NNNN/` Hive partitions. Without
    this, a case that happened to skip the drift-prone surface would make the
    file-set equality test pass vacuously.
    """
    files = relative_files(d28_python_output)

    assert "simulation/scenario_summary.parquet" in files
    assert "simulation/paths.parquet" in files

    for entity in _EXPECTED_SIMULATION_ENTITY_DIRS:
        entity_files = {f for f in files if f.startswith(f"simulation/{entity}/")}
        assert entity_files, f"expected at least one simulation/{entity}/ output file"

    partition_ids = {
        match.group(1) for f in files if (match := _SCENARIO_PARTITION_RE.search(f))
    }
    assert len(partition_ids) >= 2, (
        f"expected multiple scenario_id=NNNN/ partitions; got {sorted(partition_ids)}"
    )


def test_missing_python_output_file_fails_the_gate(
    d28_cli_output: pathlib.Path,
    d28_python_output: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """A file missing from the Python write path makes the gate fail, by name.

    Proves the failure signal this gate exists to produce: copies the Python
    output tree to a scratch directory (never mutating the shared fixture),
    deletes one arbitrary file -- standing in for an output added to one
    write path but never mirrored to the other -- and asserts the SAME
    equality check `test_cli_python_output_file_sets_are_equal` uses now
    raises, with the removed file's name in the message.
    """
    scratch = tmp_path / "python_output_missing_one_file"
    shutil.copytree(d28_python_output, scratch)

    cli_files = relative_files(d28_cli_output)
    py_files_before = relative_files(scratch)
    removed = sorted(py_files_before)[0]
    (scratch / removed).unlink()
    py_files_after = relative_files(scratch)
    assert removed not in py_files_after

    with pytest.raises(AssertionError, match=re.escape(removed)):
        assert cli_files == py_files_after, _file_set_diff_message(
            d28_cli_output, scratch, cli_files, py_files_after
        )


def test_resolve_cli_binary_not_required_skips_when_absent(
    tmp_path: pathlib.Path,
) -> None:
    """When required=False, a missing binary raises pytest.Skipped."""
    with pytest.raises(pytest.skip.Exception):
        resolve_cli_binary(tmp_path, required=False)


def test_resolve_cli_binary_required_fails_when_absent(tmp_path: pathlib.Path) -> None:
    """When required=True, a missing binary raises pytest.Failed with build guidance."""
    with pytest.raises(
        pytest.fail.Exception, match=r"cargo build --release -p novomodelo-cli"
    ):
        resolve_cli_binary(tmp_path, required=True)
