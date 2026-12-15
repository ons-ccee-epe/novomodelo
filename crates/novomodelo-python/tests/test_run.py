"""Integration tests for novomodelo.run.run() Python wrapper.

These tests verify that the full solve lifecycle (load -> train -> simulate ->
write) can be invoked from Python, with the GIL released during computation.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_run.py

Note: each test that invokes run() writes to a temporary directory created by
pytest's tmp_path fixture. The 1dtoy case is small enough that tests complete
in a few seconds.
"""

import json
import pathlib
import shutil

import pytest

VALID_CASE = "examples/1dtoy"
D28_EXTERNAL_INFLOW_CASE = "examples/deterministic/d28-decomp-weekly-monthly"
D56_EXTERNAL_AUTHORITATIVE_CASE = "examples/deterministic/d56-external-authoritative"
D12_PAR_ANNUAL_CASE = "examples/deterministic/d12-par-annual"
MISSING_CASE = "/tmp/nonexistent_novomodelo_case_xzy123"


def test_run_1dtoy_succeeds(tmp_path: pathlib.Path) -> None:
    """run() returns a dict with converged, iterations, and lower_bound keys."""
    import novomodelo.run

    result = novomodelo.run.run(VALID_CASE, output_dir=str(tmp_path))

    assert isinstance(result, dict), "run() must return a dict"
    assert isinstance(result["converged"], bool), "converged must be bool"
    assert isinstance(result["iterations"], int), "iterations must be int"
    assert result["iterations"] > 0, "iterations must be > 0"
    assert isinstance(result["lower_bound"], float), "lower_bound must be float"
    assert isinstance(result["output_dir"], str), "output_dir must be str"


def test_run_1dtoy_creates_output(tmp_path: pathlib.Path) -> None:
    """After run(), the output directory contains training/_SUCCESS."""
    import novomodelo.run

    novomodelo.run.run(VALID_CASE, output_dir=str(tmp_path))

    success_marker = tmp_path / "training" / "_SUCCESS"
    assert success_marker.exists(), "training/_SUCCESS must exist after run()"

    convergence = tmp_path / "training" / "convergence.parquet"
    assert convergence.exists(), "training/convergence.parquet must exist after run()"


def test_run_d56_external_authoritative_converges(tmp_path: pathlib.Path) -> None:
    """run() accepts a sigma=0 External load/inflow deck with no seasonal-stats
    twins and reaches numeric convergence (lower_bound == upper_bound), mirroring
    the CLI's behavior on the same deck and the deck-level Rust regression
    (`d56_external_authoritative_loads_and_converges`).

    d56's config declares only an `iteration_limit` stopping rule, so the
    returned `converged` flag stays False even at a 0% gap (no `gap` or
    `bound_stalling` rule can trigger) — this asserts the numeric
    convergence the deck actually demonstrates instead.
    """
    import novomodelo.run

    result = novomodelo.run.run(
        D56_EXTERNAL_AUTHORITATIVE_CASE, output_dir=str(tmp_path)
    )

    assert result["iterations"] >= 1, "d56 training must run at least one iteration"

    lower_bound = result["lower_bound"]
    upper_bound = result["upper_bound"]
    assert lower_bound is not None and upper_bound is not None, (
        "d56 training must report both bounds"
    )
    assert abs(lower_bound - upper_bound) < 1e-6, (
        "d56 is a sigma=0 deck: lower_bound and upper_bound must match to "
        f"within 1e-6, got lower_bound={lower_bound} upper_bound={upper_bound}"
    )

    success_marker = tmp_path / "training" / "_SUCCESS"
    assert success_marker.exists(), "training/_SUCCESS must exist after run()"


def test_run_replay_selection_simulates_each_external_scenario_once(
    tmp_path: pathlib.Path,
) -> None:
    """simulation.selection.method = "replay" simulates every member of the
    external inflow library once, so the count is the library size."""
    import pyarrow.parquet as pq

    import novomodelo.results
    import novomodelo.run

    case = tmp_path / "case"
    shutil.copytree(D28_EXTERNAL_INFLOW_CASE, case)
    config_path = case / "config.json"
    config = json.loads(config_path.read_text())
    config["simulation"]["selection"] = {"method": "replay"}
    config_path.write_text(json.dumps(config))
    library = pq.read_table(case / "scenarios" / "external_inflow_scenarios.parquet")
    library_size = len(set(library["scenario_id"].to_pylist()))
    output_dir = tmp_path / "out"

    result = novomodelo.run.run(case, output_dir=str(output_dir))

    assert result["simulation"] == {
        "n_scenarios": library_size,
        "completed": library_size,
        "failed": 0,
    }
    costs = novomodelo.results.load_simulation(output_dir)["costs"]
    assert {row["scenario_id"] for row in costs} == set(range(library_size))


def test_run_accepts_a_supplied_opening_tree_with_historical_residuals_stages(
    tmp_path: pathlib.Path,
) -> None:
    """A study that supplies its opening tree from a file runs although its
    historical_residuals stages have no inflow history to build a library from."""
    import novomodelo.run

    one_iteration = {
        "training.stopping_rules": [{"type": "iteration_limit", "limit": 1}],
        "simulation.enabled": False,
    }
    case = tmp_path / "case"
    shutil.copytree(VALID_CASE, case)
    export = tmp_path / "export"
    novomodelo.run.run(
        case,
        output_dir=str(export),
        config_overrides={**one_iteration, "exports.stochastic": True},
    )
    shutil.copy(
        export / "stochastic" / "noise_openings.parquet",
        case / "scenarios" / "noise_openings.parquet",
    )
    stages_path = case / "stages.json"
    stages = json.loads(stages_path.read_text())
    for stage in stages["stages"]:
        stage["sampling_method"] = "historical_residuals"
    stages_path.write_text(json.dumps(stages))

    result = novomodelo.run.run(
        case,
        output_dir=str(tmp_path / "out"),
        config_overrides={
            **one_iteration,
            "training.scenario_source.openings": {"source": "file"},
        },
    )

    assert result["iterations"] == 1


def test_run_simulation_disabled_by_config(tmp_path: pathlib.Path) -> None:
    """run() with config_overrides disabling simulation returns result['simulation'] as None."""
    import novomodelo.run

    result = novomodelo.run.run(
        VALID_CASE,
        output_dir=str(tmp_path),
        config_overrides={"simulation": {"enabled": False}},
    )

    assert result["simulation"] is None, (
        "simulation must be None when config.simulation.enabled is False"
    )


def test_run_nonexistent_raises(tmp_path: pathlib.Path) -> None:
    """run() raises OSError when the case directory does not exist."""
    import novomodelo.run

    with pytest.raises(OSError):
        novomodelo.run.run(MISSING_CASE, output_dir=str(tmp_path))


def test_run_threads_parameter(tmp_path: pathlib.Path) -> None:
    """run() with threads=2 succeeds — verifies rayon thread pool integration."""
    import novomodelo.run

    result = novomodelo.run.run(VALID_CASE, output_dir=str(tmp_path), threads=2)

    assert isinstance(result["converged"], bool), "converged must be bool"
    assert result["iterations"] > 0, "iterations must be > 0"


def test_run_rejects_threads_zero(tmp_path: pathlib.Path) -> None:
    """run() raises ValueError when threads=0."""
    import novomodelo.run

    with pytest.raises(ValueError, match="threads"):
        novomodelo.run.run(VALID_CASE, output_dir=str(tmp_path), threads=0)


def _read_metadata_seed(output_dir: pathlib.Path) -> object:
    """Read configuration.seed from training/metadata.json."""
    import json

    meta_path = output_dir / "training" / "metadata.json"
    with meta_path.open() as f:
        meta = json.load(f)
    return meta["configuration"]["seed"]


def test_run_config_overrides_none_matches_default(tmp_path: pathlib.Path) -> None:
    """config_overrides=None reproduces today's behavior exactly (no-op)."""
    import novomodelo.run

    result = novomodelo.run.run(
        VALID_CASE, output_dir=str(tmp_path), config_overrides=None
    )

    assert result["iterations"] > 0, "iterations must be > 0 with no overrides"


def test_run_config_overrides_seed_changes_metadata(tmp_path: pathlib.Path) -> None:
    """An override of training.tree_seed is persisted to metadata as the seed."""
    import novomodelo.run

    novomodelo.run.run(
        VALID_CASE,
        output_dir=str(tmp_path),
        config_overrides={"training.tree_seed": 7},
    )

    seed = _read_metadata_seed(tmp_path)
    assert seed == 7, f"effective config seed must be 7, got {seed!r}"


def test_run_config_overrides_typo_raises_value_error(tmp_path: pathlib.Path) -> None:
    """A typo override key is rejected via deny_unknown_fields → ValueError."""
    import novomodelo.run

    with pytest.raises(ValueError):
        novomodelo.run.run(
            VALID_CASE,
            output_dir=str(tmp_path),
            config_overrides={"trainning.tree_seed": 7},
        )


def test_run_config_overrides_unsupported_value_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """A value with no JSON representation is rejected before the merge."""
    import novomodelo.run

    with pytest.raises(ValueError):
        novomodelo.run.run(
            VALID_CASE,
            output_dir=str(tmp_path),
            config_overrides={"training.tree_seed": {1, 2, 3}},
        )


def test_run_dict_keys_stable(tmp_path: pathlib.Path) -> None:
    """run() returns exactly the public 11-key dict with the full simulation block.

    Guards the single-execution-path reimplementation: the public surface of
    novomodelo.run.run (its return-dict key set and the simulation sub-dict) must be
    byte-for-byte the same as before the collapse onto the Study lifecycle.
    """
    import novomodelo.run

    result = novomodelo.run.run(VALID_CASE, output_dir=str(tmp_path))

    expected_keys = {
        "converged",
        "iterations",
        "lower_bound",
        "upper_bound",
        "gap_percent",
        "total_time_ms",
        "output_dir",
        "simulation",
        "stochastic",
        "hydro_models",
        "provenance",
    }
    assert set(result.keys()) == expected_keys, (
        f"run() dict key set must be exactly {expected_keys}, got {set(result.keys())}"
    )

    assert result["simulation"] == {
        "n_scenarios": 100,
        "completed": 100,
        "failed": 0,
    }, "simulation block must report all 100 scenarios completed"


def test_correlation_source_is_reported_for_an_estimated_correlation(
    tmp_path: pathlib.Path,
) -> None:
    """An estimated correlation reports its source in both dicts and the file."""
    import json

    import novomodelo.run

    out = tmp_path / "estimated"
    result = novomodelo.run.run(D12_PAR_ANNUAL_CASE, output_dir=str(out))
    written = json.loads((out / "training/model_provenance.json").read_text())[
        "inflow"
    ]["correlation_source"]
    provenance, stochastic = result["provenance"], result["stochastic"]
    assert provenance is not None
    assert stochastic is not None
    assert provenance["correlation_source"] == "estimated"
    assert stochastic["correlation_source"] == "estimated"
    assert written == "estimated"


def test_openings_override_without_source_names_the_missing_tag(
    tmp_path: pathlib.Path,
) -> None:
    """An openings block without its source tag is refused, naming the tag."""
    import novomodelo.run

    with pytest.raises(ValueError, match=r"`source`"):
        novomodelo.run.run(
            VALID_CASE,
            output_dir=str(tmp_path),
            config_overrides={"training.scenario_source.openings": {}},
        )
