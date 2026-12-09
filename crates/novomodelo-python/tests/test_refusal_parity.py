"""Table-driven parity between `novomodelo.io.validate` and `novomodelo.run.run` refusals.

One table, mirrored from `crates/novomodelo-cli/tests/refusal_parity.rs`: rows are
added in both files together, each with one of the three outcomes
(`BracketedRefusal`, `PlainRefusal`, `Warning`). The checker is not changed by
row additions.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_refusal_parity.py -v
"""

from __future__ import annotations

import json
import logging
import pathlib
import shutil
from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = pathlib.Path(__file__).parents[3]


def _row(
    *,
    name: str,
    base_case: str,
    mutate: Callable[[pathlib.Path], None],
    outcome: str,
    fragment: str,
    kind: str | None = None,
    error_class_name: str | None = None,
) -> Any:
    return pytest.param(
        base_case, mutate, outcome, kind, fragment, error_class_name, id=name
    )


def _edit_json(path: pathlib.Path, edit: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    edit(value)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _negative_travel_time(case: pathlib.Path) -> None:
    def edit(hydros: Any) -> None:
        hydros["hydros"][0]["travel_time_hours"] = -1.0

    _edit_json(case / "system" / "hydros.json", edit)


def _release_before_downstream_entry(case: pathlib.Path) -> None:
    def edit(hydros: Any) -> None:
        hydros["hydros"][1]["entry_stage_id"] = 1

    _edit_json(case / "system" / "hydros.json", edit)


def _pumping_endpoint_exits_while_station_active(case: pathlib.Path) -> None:
    def edit(hydros: Any) -> None:
        hydros["hydros"][1]["exit_stage_id"] = 1

    _edit_json(case / "system" / "hydros.json", edit)


def _duplicate_january_season(case: pathlib.Path) -> None:
    def edit(stages: Any) -> None:
        stages["season_definitions"]["seasons"].append(
            {
                "id": 16,
                "label": "January bis",
                "month_start": 1,
                "day_start": 1,
                "month_end": 1,
                "day_end": 31,
            }
        )

    _edit_json(case / "stages.json", edit)


def _set_constraint_expression(case: pathlib.Path, expression: str) -> None:
    def edit(constraints: Any) -> None:
        constraints["constraints"][0]["expression"] = expression

    _edit_json(case / "constraints" / "generic_constraints.json", edit)


def _repeat_generic_constraint_block_argument(case: pathlib.Path) -> None:
    _set_constraint_expression(case, "thermal_generation(0, 0, 0)")


def _stage_volume_term_with_a_block_argument(case: pathlib.Path) -> None:
    _set_constraint_expression(case, "hydro_outflow_volume(0, 0)")


def _stage_volume_term_beside_a_per_block_term(case: pathlib.Path) -> None:
    _set_constraint_expression(case, "hydro_outflow_volume(0) + thermal_generation(0)")


def _stage_volume_constraint_with_a_per_block_parameter(case: pathlib.Path) -> None:
    (case / "constraints" / "generic_parameters.json").write_text(
        json.dumps(
            {
                "scalar_parameters": [
                    {
                        "id": 1,
                        "name": "block_weight",
                        "kind": "per_stage_block",
                        "block_values": [
                            [stage, block, 1.0]
                            for stage in range(4)
                            for block in range(2)
                        ],
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _set_constraint_expression(case, "@block_weight * hydro_outflow_volume(0)")


def _stage_volume_constraint_with_a_block_bounds_row(case: pathlib.Path) -> None:
    schema = pa.schema(
        [
            pa.field("constraint_id", pa.int32(), nullable=False),
            pa.field("stage_id", pa.int32(), nullable=False),
            pa.field("block_id", pa.int32()),
            pa.field("bound_lower", pa.float64()),
            pa.field("bound_upper", pa.float64()),
        ]
    )
    table = pa.table(
        {
            "constraint_id": [1, 1, 1],
            "stage_id": [0, 1, 2],
            "block_id": [0, None, None],
            "bound_lower": [36.0, None, 64.8],
            "bound_upper": [36.0, 10.8, None],
        },
        schema=schema,
    )
    pq.write_table(
        table,
        case / "constraints" / "generic_constraint_bounds.parquet",
        compression="none",
    )


def _stage_volume_constraint_reading_hydro_availability(case: pathlib.Path) -> None:
    _set_constraint_expression(case, "hydro_outflow_volume(0) <= hydro_availability(0)")


def _stage_volume_constraint_reading_a_bus_load_without_a_block(
    case: pathlib.Path,
) -> None:
    _set_constraint_expression(case, "hydro_outflow_volume(0) <= bus_load_value(0)")


def _misspelled_hydro_bounds_column(case: pathlib.Path) -> None:
    schema = pa.schema(
        [
            pa.field("hydro_id", pa.int32(), nullable=False),
            pa.field("stage_id", pa.int32(), nullable=False),
            pa.field("max_turbined_m3", pa.float64()),
        ]
    )
    table = pa.table(
        {"hydro_id": [0], "stage_id": [0], "max_turbined_m3": [10.0]}, schema=schema
    )
    (case / "constraints").mkdir(exist_ok=True)
    pq.write_table(
        table, case / "constraints" / "hydro_bounds.parquet", compression="none"
    )


def _incomplete_bus_deficit_override_key(case: pathlib.Path) -> None:
    schema = pa.schema(
        [
            pa.field("bus_id", pa.int32(), nullable=False),
            pa.field("stage_id", pa.int32(), nullable=False),
            pa.field("block_id", pa.int32()),
            pa.field("segment_index", pa.int32(), nullable=False),
            pa.field("depth_mw", pa.float64()),
        ]
    )
    table = pa.table(
        {
            "bus_id": [0],
            "stage_id": [1],
            "block_id": [None],
            "segment_index": [0],
            "depth_mw": [5.0],
        },
        schema=schema,
    )
    pq.write_table(
        table,
        case / "constraints" / "penalty_overrides_bus_deficit.parquet",
        compression="none",
    )


def _set_policy_path(case: pathlib.Path, policy_path: str) -> None:
    def edit(config: Any) -> None:
        config.setdefault("policy", {})["path"] = policy_path

    _edit_json(case / "config.json", edit)


def _empty_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "")


def _current_directory_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, ".")


def _parent_directory_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "..")


def _output_directory_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, str(case / "output"))


def _climbing_back_into_the_output_directory_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "../output")


def _unrecognized_file_in_the_policy_directory(case: pathlib.Path) -> None:
    policy_dir = case / "output" / "policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / "notes.txt").write_text("kept by the user")


def _simulation_family_child_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "simulation/costs/policy")


def _simulation_solver_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "simulation/solver")


def _simulation_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "simulation")


def _training_policy_path(case: pathlib.Path) -> None:
    _set_policy_path(case, "training")


def _historical_forward_scheme(case: pathlib.Path) -> None:
    def edit(config: Any) -> None:
        config["training"]["scenario_source"]["inflow"] = {"scheme": "historical"}

    _edit_json(case / "config.json", edit)


def _time_limit_only_stopping_rules(case: pathlib.Path) -> None:
    def edit(config: Any) -> None:
        config["training"]["stopping_rules"] = [{"type": "time_limit", "seconds": 600}]

    _edit_json(case / "config.json", edit)


def _train_one_iteration(case: pathlib.Path) -> None:
    _train_iterations(case, 1)


def _train_iterations(case: pathlib.Path, limit: int) -> None:
    import novomodelo.run

    def edit(config: Any) -> None:
        config["training"]["stopping_rules"] = [
            {"type": "iteration_limit", "limit": limit}
        ]
        config["simulation"]["enabled"] = False

    _edit_json(case / "config.json", edit)
    novomodelo.run.run(str(case), output_dir=str(case / "output"))


def _restamp_policy_version(policy_dir: pathlib.Path) -> None:
    import novomodelo

    manifest = policy_dir / "manifest.bin"
    data = manifest.read_bytes()
    running = novomodelo.__version__.encode()
    assert data.count(running) == 1, "the running version must occur once"
    other = (b"8" if running.startswith(b"9") else b"9") + running[1:]
    manifest.write_bytes(data.replace(running, other))


def _set_policy_mode(case: pathlib.Path, mode: str) -> None:
    def edit(config: Any) -> None:
        config.setdefault("policy", {})["mode"] = mode

    _edit_json(case / "config.json", edit)


def _empty_stopping_rules(case: pathlib.Path) -> None:
    def edit(config: Any) -> None:
        config["training"]["stopping_rules"] = []

    _edit_json(case / "config.json", edit)


def _select_simulation_only(case: pathlib.Path) -> None:
    def edit(config: Any) -> None:
        config["training"]["enabled"] = False
        config["simulation"]["enabled"] = True
        config["simulation"]["selection"] = {"method": "sampled", "num_scenarios": 1}

    _edit_json(case / "config.json", edit)


def _warm_start_policy_from_another_version(case: pathlib.Path) -> None:
    _train_one_iteration(case)
    _restamp_policy_version(case / "output" / "policy")
    _set_policy_mode(case, "warm_start")


def _resume_policy_from_another_version(case: pathlib.Path) -> None:
    _train_one_iteration(case)
    _restamp_policy_version(case / "output" / "policy")
    _set_policy_mode(case, "resume")


def _resume_without_the_trial_state_history(case: pathlib.Path) -> None:
    _train_one_iteration(case)
    _set_policy_mode(case, "resume")
    _set_cut_selection(case, {"selection": {"method": "level1", "check_frequency": 1}})


def _resume_from_a_partial_policy(case: pathlib.Path) -> None:
    """A resume that fails in-band leaves the partial policy in `policy.partial`;
    the healthy deck then resumes from it."""
    import novomodelo.errors
    import novomodelo.run

    healthy = {
        file: (case / file).read_bytes()
        for file in ("system/thermals.json", "constraints/generic_constraints.json")
    }
    _train_one_iteration(case)

    def resume_two_iterations(config: Any) -> None:
        config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]

    def disable_slack(constraints: Any) -> None:
        constraints["constraints"][0]["slack"] = {"enabled": False}

    def raise_thermal_minimum(thermals: Any) -> None:
        thermals["thermals"][0]["generation"]["min_mw"] = 20.0

    _edit_json(case / "config.json", resume_two_iterations)
    _set_policy_mode(case, "resume")
    _edit_json(case / "constraints" / "generic_constraints.json", disable_slack)
    _edit_json(case / "system" / "thermals.json", raise_thermal_minimum)
    with pytest.raises(novomodelo.errors.SolverError):
        novomodelo.run.run(str(case), output_dir=str(case / "output"))
    for file, data in healthy.items():
        (case / file).write_bytes(data)
    _set_policy_path(case, "policy.partial")


def _resume_over_a_changed_boundary(case: pathlib.Path) -> None:
    """A two-stage study interrupted over the `policy.boundary` of a longer run
    resumes over the policy of a shorter one, whose terminal rows differ."""

    def set_boundary(path: str) -> None:
        def edit(config: Any) -> None:
            config.setdefault("policy", {})["boundary"] = {"path": path}

        _edit_json(case / "config.json", edit)

    def truncate(stages: Any) -> None:
        del stages["stages"][2:]

    def resume_two_iterations(config: Any) -> None:
        config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]

    _train_iterations(case, 4)
    (case / "output" / "policy").rename(case / "boundary_source")
    _train_iterations(case, 2)
    (case / "output" / "policy").rename(case / "boundary_changed")
    _edit_json(case / "stages.json", truncate)
    set_boundary("boundary_source")
    _train_iterations(case, 1)
    set_boundary("boundary_changed")
    _set_policy_mode(case, "resume")
    _edit_json(case / "config.json", resume_two_iterations)


def _simulation_only_policy_from_another_version(case: pathlib.Path) -> None:
    _train_one_iteration(case)
    _restamp_policy_version(case / "output" / "policy")
    _select_simulation_only(case)


def _warm_start_without_a_policy_directory(case: pathlib.Path) -> None:
    _set_policy_mode(case, "warm_start")


def _simulation_only_policy_with_unused_stored_bases(case: pathlib.Path) -> None:
    thermals = case / "system" / "thermals.json"

    def add_third_thermal(document: Any) -> None:
        document["thermals"].append(
            {
                "id": 2,
                "name": "UTE3",
                "operational_start_date": "2020-01-01",
                "bus_id": 0,
                "generation": {"min_mw": 0.0, "max_mw": 15.0},
                "cost_per_mwh": 20.0,
            }
        )

    _edit_json(thermals, add_third_thermal)
    _train_one_iteration(case)
    original = _REPO_ROOT / "examples" / "1dtoy" / "system" / "thermals.json"
    shutil.copy(original, thermals)
    _select_simulation_only(case)


def _set_cut_selection(case: pathlib.Path, cut_selection: dict[str, Any]) -> None:
    def edit(config: Any) -> None:
        config["training"]["cut_selection"] = cut_selection

    _edit_json(case / "config.json", edit)


def _removed_selection_method_lml1(case: pathlib.Path) -> None:
    _set_cut_selection(case, {"selection": {"method": "lml1"}})


def _removed_selection_method_domination(case: pathlib.Path) -> None:
    _set_cut_selection(case, {"selection": {"method": "domination"}})


def _tie_tolerance_under_level1(case: pathlib.Path) -> None:
    _set_cut_selection(case, {"selection": {"method": "level1", "tie_tolerance": 1e-9}})


def _zero_selection_check_frequency(case: pathlib.Path) -> None:
    _set_cut_selection(case, {"selection": {"method": "level1", "check_frequency": 0}})


def _lookback_window_below_the_check_frequency(case: pathlib.Path) -> None:
    _set_cut_selection(
        case,
        {
            "selection": {
                "method": "level1",
                "check_frequency": 2,
                "lookback_iterations": 1,
            }
        },
    )


def _negative_row_activity_tolerance(case: pathlib.Path) -> None:
    _set_cut_selection(case, {"row_activity_tolerance": -1})


def _null_row_activity_tolerance(case: pathlib.Path) -> None:
    _set_cut_selection(case, {"row_activity_tolerance": None})


def _violation_tolerance_below_the_solver_tolerance(case: pathlib.Path) -> None:
    _set_cut_selection(
        case, {"selection": {"method": "dynamic", "violation_tolerance": 1e-10}}
    )


def _violation_tolerance_below_the_simulation_solver_tolerance(
    case: pathlib.Path,
) -> None:
    def edit(config: Any) -> None:
        config["simulation"]["solver"] = {"primal_feasibility_tolerance": 1e-7}

    _edit_json(case / "config.json", edit)
    _set_cut_selection(
        case, {"selection": {"method": "dynamic", "violation_tolerance": 1e-8}}
    )


def _active_row_cap_with_dynamic_selection(case: pathlib.Path) -> None:
    _set_cut_selection(
        case, {"selection": {"method": "dynamic"}, "max_active_per_stage": 8}
    )


def _active_row_cap_with_enumerated_training(case: pathlib.Path) -> None:
    def enumerated(config: Any) -> None:
        config["training"]["selection"] = {"method": "enumerated"}

    _one_opening_per_stage(case)
    _edit_json(case / "config.json", enumerated)
    _set_cut_selection(case, {"max_active_per_stage": 8})


def _lognormal_3p(case: pathlib.Path) -> None:
    def edit(config: Any) -> None:
        config["modeling"]["inflow_residual"] = {"distribution": "lognormal_3p"}

    _edit_json(case / "config.json", edit)


def _one_opening_per_stage(case: pathlib.Path) -> None:
    def edit(stages: Any) -> None:
        for stage in stages["stages"]:
            stage["num_openings"] = 1

    _edit_json(case / "stages.json", edit)


def _lognormal_3p_with_a_historical_training_scheme(case: pathlib.Path) -> None:
    _lognormal_3p(case)

    def edit(config: Any) -> None:
        config["training"].setdefault("scenario_source", {})["inflow"] = {
            "scheme": "historical"
        }

    _edit_json(case / "config.json", edit)


def _lognormal_3p_with_a_historical_residuals_stage(case: pathlib.Path) -> None:
    _lognormal_3p(case)

    def edit(stages: Any) -> None:
        stages["stages"][0]["sampling_method"] = "historical_residuals"

    _edit_json(case / "stages.json", edit)


def _lognormal_3p_with_enumerated_training(case: pathlib.Path) -> None:
    _lognormal_3p(case)
    _one_opening_per_stage(case)

    def edit(config: Any) -> None:
        config["training"]["selection"] = {"method": "enumerated"}

    _edit_json(case / "config.json", edit)


def _lognormal_3p_with_enumerated_simulation(case: pathlib.Path) -> None:
    _lognormal_3p(case)
    _one_opening_per_stage(case)

    def edit(config: Any) -> None:
        config["simulation"]["selection"] = {"method": "enumerated"}

    _edit_json(case / "config.json", edit)


def _dynamic_simulation_over_deactivated_cuts(case: pathlib.Path) -> None:
    """A `level1` run deactivates cuts; a `dynamic` simulation of the default
    `simulation.cut_set = all` cannot read them."""
    _set_cut_selection(case, {"selection": {"method": "level1", "check_frequency": 1}})
    _train_iterations(case, 4)
    _select_simulation_only(case)
    _set_cut_selection(case, {"selection": {"method": "dynamic"}})


def _dynamic_simulation_over_deactivated_boundary_cuts(case: pathlib.Path) -> None:
    """A `level1` run deactivates cuts; a `dynamic` simulation of the default
    `simulation.cut_set = all` cannot read the rows of a two-stage study's
    `policy.boundary`, which that run's pool 1 supplies."""
    _set_cut_selection(case, {"selection": {"method": "level1", "check_frequency": 1}})
    _train_iterations(case, 4)
    (case / "output" / "policy").rename(case / "boundary_source")

    def truncate(stages: Any) -> None:
        del stages["stages"][2:]

    def edit(config: Any) -> None:
        config["simulation"]["enabled"] = True
        config["simulation"]["selection"] = {"method": "sampled", "num_scenarios": 1}
        config.setdefault("policy", {})["boundary"] = {"path": "boundary_source"}

    _edit_json(case / "stages.json", truncate)
    _set_cut_selection(case, {"selection": {"method": "dynamic"}})
    _edit_json(case / "config.json", edit)


def _unknown_simulation_cut_set(case: pathlib.Path) -> None:
    def edit(config: Any) -> None:
        config["simulation"]["cut_set"] = "every"

    _edit_json(case / "config.json", edit)


def _fpha_geometry_short_of_storage_range(case: pathlib.Path) -> None:
    def edit(hydros: Any) -> None:
        hydros["hydros"][0]["reservoir"]["max_storage_hm3"] = 250.0

    _edit_json(case / "system" / "hydros.json", edit)


def _write_legacy_initial_conditions(case: pathlib.Path) -> None:
    legacy = {
        "storage": [{"hydro_id": 0, "value_hm3": 83.222}],
        "filling_storage": [],
    }
    (case / "initial_conditions.json").write_text(
        json.dumps(legacy, indent=2), encoding="utf-8"
    )


def _missing_boundary_file(case: pathlib.Path) -> None:
    (case / "boundary_conditions.json").unlink()


def _boundary_file_beside_legacy_file(case: pathlib.Path) -> None:
    _write_legacy_initial_conditions(case)


def _post_study_calendars_with_legacy_files(case: pathlib.Path) -> None:
    def edit(stages: Any) -> None:
        stages["post_study_thermal_stages"] = [
            {"id": 4, "start_date": "2024-05-01", "end_date": "2024-06-01"}
        ]

    _missing_boundary_file(case)
    _write_legacy_initial_conditions(case)
    _edit_json(case / "stages.json", edit)


def _boundary_conditions_unknown_field(case: pathlib.Path) -> None:
    def edit(boundary: Any) -> None:
        boundary["storage"] = []

    _edit_json(case / "boundary_conditions.json", edit)


ROWS = [
    _row(
        name="travel_time_negative",
        base_case="deterministic/d44-travel-time-substage",
        mutate=_negative_travel_time,
        outcome="BracketedRefusal",
        kind="InvalidValue",
        fragment="travel_time_hours must be finite and >= 0.0",
        error_class_name="ValidationError",
    ),
    _row(
        name="travel_time_release_before_downstream_entry",
        base_case="deterministic/d44-travel-time-substage",
        mutate=_release_before_downstream_entry,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="has not reached Operating status there",
        error_class_name="ValidationError",
    ),
    _row(
        name="pumping_station_active_after_endpoint_exit",
        base_case="deterministic/d35-pumping-commissioning",
        mutate=_pumping_endpoint_exits_while_station_active,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="is not Operating there",
        error_class_name="ValidationError",
    ),
    _row(
        name="season_overlap_within_one_level",
        base_case="deterministic/d30-multi-resolution-monthly-quarterly",
        mutate=_duplicate_january_season,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="overlap within one resolution level",
        error_class_name="ValidationError",
    ),
    _row(
        name="generic_constraint_repeated_block_argument",
        base_case="deterministic/d13-generic-constraint",
        mutate=_repeat_generic_constraint_block_argument,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="repeated block argument in variable",
        error_class_name="ValidationError",
    ),
    _row(
        name="stage_volume_term_with_a_block_argument",
        base_case="deterministic/d60-stage-outflow-volume-cap",
        mutate=_stage_volume_term_with_a_block_argument,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="does not accept a block argument",
        error_class_name="ValidationError",
    ),
    _row(
        name="stage_volume_term_beside_a_per_block_term",
        base_case="deterministic/d60-stage-outflow-volume-cap",
        mutate=_stage_volume_term_beside_a_per_block_term,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="cannot appear beside a stage-volume term",
        error_class_name="ValidationError",
    ),
    _row(
        name="stage_volume_constraint_with_a_per_block_parameter",
        base_case="deterministic/d60-stage-outflow-volume-cap",
        mutate=_stage_volume_constraint_with_a_per_block_parameter,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="takes no coefficient or bound that varies by block",
        error_class_name="ValidationError",
    ),
    _row(
        name="stage_volume_constraint_with_a_block_bounds_row",
        base_case="deterministic/d60-stage-outflow-volume-cap",
        mutate=_stage_volume_constraint_with_a_block_bounds_row,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="takes one row per stage with a null block_id",
        error_class_name="ValidationError",
    ),
    _row(
        name="stage_volume_constraint_reading_hydro_availability",
        base_case="deterministic/d60-stage-outflow-volume-cap",
        mutate=_stage_volume_constraint_reading_hydro_availability,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="`hydro_availability(0)` cannot appear beside a stage-volume term",
        error_class_name="ValidationError",
    ),
    _row(
        name="stage_volume_constraint_reading_a_bus_load_without_a_block",
        base_case="deterministic/d60-stage-outflow-volume-cap",
        mutate=_stage_volume_constraint_reading_a_bus_load_without_a_block,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="`bus_load_value(0)` cannot appear beside a stage-volume term",
        error_class_name="ValidationError",
    ),
    _row(
        name="input_parquet_with_a_misspelled_column",
        base_case="1dtoy",
        mutate=_misspelled_hydro_bounds_column,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment='unknown column "max_turbined_m3"; did you mean "max_turbined_m3s"?',
        error_class_name="ValidationError",
    ),
    _row(
        name="bus_deficit_override_incomplete_key",
        base_case="deterministic/d63-stage-varying-deficit",
        mutate=_incomplete_bus_deficit_override_key,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="lists segment_index [0] but the bus has 2 deficit segment(s)",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_empty",
        base_case="1dtoy",
        mutate=_empty_policy_path,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="names the output directory or one of its ancestors",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_current_directory",
        base_case="1dtoy",
        mutate=_current_directory_policy_path,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="names the output directory or one of its ancestors",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_parent_directory",
        base_case="1dtoy",
        mutate=_parent_directory_policy_path,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="names the output directory or one of its ancestors",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_naming_the_output_directory",
        base_case="1dtoy",
        mutate=_output_directory_policy_path,
        outcome="PlainRefusal",
        fragment="names the output directory or one of its ancestors",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_climbing_back_into_the_output_directory",
        base_case="1dtoy",
        mutate=_climbing_back_into_the_output_directory_policy_path,
        outcome="PlainRefusal",
        fragment="names the output directory or one of its ancestors",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_directory_holding_an_unrecognized_file",
        base_case="1dtoy",
        mutate=_unrecognized_file_in_the_policy_directory,
        outcome="PlainRefusal",
        fragment="is not part of a checkpoint",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_inside_a_simulation_family_directory",
        base_case="1dtoy",
        mutate=_simulation_family_child_policy_path,
        outcome="PlainRefusal",
        fragment="lies inside simulation/costs, which a run removes whole",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_naming_the_simulation_solver_directory",
        base_case="1dtoy",
        mutate=_simulation_solver_policy_path,
        outcome="PlainRefusal",
        fragment="names simulation/solver, which holds files a run writes",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_containing_a_cleared_directory",
        base_case="1dtoy",
        mutate=_simulation_policy_path,
        outcome="PlainRefusal",
        fragment="contains simulation/costs, which a run removes whole",
        error_class_name="ValidationError",
    ),
    _row(
        name="policy_path_containing_the_training_solver_directory",
        base_case="1dtoy",
        mutate=_training_policy_path,
        outcome="PlainRefusal",
        fragment="contains training/solver, which holds files a run writes",
        error_class_name="ValidationError",
    ),
    _row(
        name="historical_forward_scheme_without_inflow_history",
        base_case="1dtoy",
        mutate=_historical_forward_scheme,
        outcome="PlainRefusal",
        fragment="no valid historical windows found",
        error_class_name="ValidationError",
    ),
    _row(
        name="stopping_rules_without_iteration_limit_rule",
        base_case="deterministic/d01-thermal-dispatch",
        mutate=_time_limit_only_stopping_rules,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="field training.stopping_rules: must contain an iteration_limit rule",
        error_class_name="ValidationError",
    ),
    _row(
        name="empty_stopping_rules",
        base_case="deterministic/d01-thermal-dispatch",
        mutate=_empty_stopping_rules,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="field training.stopping_rules: must contain an iteration_limit rule",
        error_class_name="ValidationError",
    ),
    _row(
        name="warm_start_policy_from_another_version",
        base_case="1dtoy",
        mutate=_warm_start_policy_from_another_version,
        outcome="PlainRefusal",
        fragment="policy was written by",
        error_class_name="PolicyIncompatibleError",
    ),
    _row(
        name="resume_policy_from_another_version",
        base_case="1dtoy",
        mutate=_resume_policy_from_another_version,
        outcome="PlainRefusal",
        fragment="policy was written by",
        error_class_name="PolicyIncompatibleError",
    ),
    _row(
        name="resume_without_the_trial_state_history",
        base_case="1dtoy",
        mutate=_resume_without_the_trial_state_history,
        outcome="PlainRefusal",
        fragment=(
            "resume needs the trial-state history of "
            "training.cut_selection.selection.method = level1"
        ),
        error_class_name="PolicyIncompatibleError",
    ),
    _row(
        name="resume_from_a_partial_policy",
        base_case="deterministic/d13-generic-constraint",
        mutate=_resume_from_a_partial_policy,
        outcome="PlainRefusal",
        fragment="resume needs a whole checkpoint",
        error_class_name="PolicyIncompatibleError",
    ),
    _row(
        name="resume_over_a_changed_boundary",
        base_case="1dtoy",
        mutate=_resume_over_a_changed_boundary,
        outcome="PlainRefusal",
        fragment=(
            "resume needs the policy.boundary and modeling.cost_scale_factor "
            "the interrupted run used"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="simulation_only_policy_from_another_version",
        base_case="1dtoy",
        mutate=_simulation_only_policy_from_another_version,
        outcome="PlainRefusal",
        fragment="policy was written by",
        error_class_name="PolicyIncompatibleError",
    ),
    _row(
        name="warm_start_without_a_policy_directory",
        base_case="1dtoy",
        mutate=_warm_start_without_a_policy_directory,
        outcome="PlainRefusal",
        fragment="Policy directory not found",
        error_class_name="ValidationError",
    ),
    _row(
        name="simulation_only_policy_with_unused_stored_bases",
        base_case="1dtoy",
        mutate=_simulation_only_policy_with_unused_stored_bases,
        outcome="Warning",
        fragment="stored bases not used",
    ),
    _row(
        name="removed_selection_method_lml1",
        base_case="1dtoy",
        mutate=_removed_selection_method_lml1,
        outcome="BracketedRefusal",
        kind="ParseError",
        fragment=(
            "the row-selection method `lml1` was removed: use `level1` "
            "(key `training.cut_selection.selection.method`)"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="removed_selection_method_domination",
        base_case="1dtoy",
        mutate=_removed_selection_method_domination,
        outcome="BracketedRefusal",
        kind="ParseError",
        fragment=(
            "the row-selection method `domination` was removed: use `level1` "
            "(key `training.cut_selection.selection.method`)"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="removed_tie_tolerance_key",
        base_case="1dtoy",
        mutate=_tie_tolerance_under_level1,
        outcome="BracketedRefusal",
        kind="ParseError",
        fragment=(
            "the key `tie_tolerance` was removed: `level1` compares row values "
            "exactly; delete the key (`training.cut_selection.selection`)"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="zero_selection_check_frequency",
        base_case="1dtoy",
        mutate=_zero_selection_check_frequency,
        outcome="BracketedRefusal",
        kind="ParseError",
        fragment="training.cut_selection.selection.check_frequency must be >= 1 (got 0)",
        error_class_name="ValidationError",
    ),
    _row(
        name="lookback_window_below_the_check_frequency",
        base_case="1dtoy",
        mutate=_lookback_window_below_the_check_frequency,
        outcome="PlainRefusal",
        fragment=(
            "cut_selection config error: cut_selection.lookback_iterations (1) "
            "must be >= cut_selection.check_frequency (2)"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="negative_row_activity_tolerance",
        base_case="1dtoy",
        mutate=_negative_row_activity_tolerance,
        outcome="PlainRefusal",
        fragment=(
            "cut_selection config error: cut_selection.row_activity_tolerance "
            "must be finite and >= 0 (got -1)"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="violation_tolerance_below_the_solver_tolerance",
        base_case="1dtoy",
        mutate=_violation_tolerance_below_the_solver_tolerance,
        outcome="PlainRefusal",
        fragment=(
            "training.cut_selection.selection.violation_tolerance (0.0000000001) "
            "is a relative factor and must be at least the primal feasibility "
            "tolerance of the backward solver profile"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="active_row_cap_with_dynamic_selection",
        base_case="1dtoy",
        mutate=_active_row_cap_with_dynamic_selection,
        outcome="PlainRefusal",
        fragment=(
            "training.cut_selection.max_active_per_stage is inadmissible with the "
            "dynamic cut selection method; a lazy solve takes its candidates from "
            "the active rows and dynamic runs no selection pass, so an evicted row "
            "never returns — remove the cap, or use the `level1` method"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="active_row_cap_with_enumerated_training",
        base_case="1dtoy",
        mutate=_active_row_cap_with_enumerated_training,
        outcome="PlainRefusal",
        fragment=(
            "training.cut_selection.max_active_per_stage is inadmissible under "
            "enumerated forward traversal; enumerated traversal records no binding "
            "activity, so the cap would evict by generation order alone — remove "
            "the cap, or use sampled forward selection"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="lognormal_3p_with_an_external_training_scheme",
        base_case="deterministic/d28-decomp-weekly-monthly",
        mutate=_lognormal_3p,
        outcome="PlainRefusal",
        fragment='training.scenario_source.inflow.scheme = "external"',
        error_class_name="ValidationError",
    ),
    _row(
        name="lognormal_3p_with_a_historical_training_scheme",
        base_case="deterministic/d26-estimated-par2",
        mutate=_lognormal_3p_with_a_historical_training_scheme,
        outcome="PlainRefusal",
        fragment='training.scenario_source.inflow.scheme = "historical"',
        error_class_name="ValidationError",
    ),
    _row(
        name="lognormal_3p_with_a_historical_residuals_stage",
        base_case="deterministic/d26-estimated-par2",
        mutate=_lognormal_3p_with_a_historical_residuals_stage,
        outcome="PlainRefusal",
        fragment='stages[].sampling_method = "historical_residuals" (stage 0)',
        error_class_name="ValidationError",
    ),
    _row(
        name="lognormal_3p_with_enumerated_training",
        base_case="1dtoy",
        mutate=_lognormal_3p_with_enumerated_training,
        outcome="PlainRefusal",
        fragment='training.selection.method = "enumerated"',
        error_class_name="ValidationError",
    ),
    _row(
        name="lognormal_3p_with_enumerated_simulation",
        base_case="1dtoy",
        mutate=_lognormal_3p_with_enumerated_simulation,
        outcome="PlainRefusal",
        fragment='simulation.selection.method = "enumerated"',
        error_class_name="ValidationError",
    ),
    _row(
        name="dynamic_simulation_over_deactivated_cuts",
        base_case="1dtoy",
        mutate=_dynamic_simulation_over_deactivated_cuts,
        outcome="PlainRefusal",
        fragment=(
            "training.cut_selection.selection.method = dynamic cannot simulate "
            "simulation.cut_set = all over this policy: pool"
        ),
        error_class_name="PolicyIncompatibleError",
    ),
    _row(
        name="dynamic_simulation_over_deactivated_boundary_cuts",
        base_case="1dtoy",
        mutate=_dynamic_simulation_over_deactivated_boundary_cuts,
        outcome="PlainRefusal",
        fragment=(
            "training.cut_selection.selection.method = dynamic cannot simulate "
            "simulation.cut_set = all over this policy: the policy.boundary pool holds"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="unknown_simulation_cut_set",
        base_case="1dtoy",
        mutate=_unknown_simulation_cut_set,
        outcome="BracketedRefusal",
        kind="SchemaViolation",
        fragment="`simulation.cut_set`: unknown variant `every`, expected `all` or `active`",
        error_class_name="ValidationError",
    ),
    _row(
        name="violation_tolerance_below_the_simulation_solver_tolerance",
        base_case="1dtoy",
        mutate=_violation_tolerance_below_the_simulation_solver_tolerance,
        outcome="PlainRefusal",
        fragment=(
            "training.cut_selection.selection.violation_tolerance (0.00000001) "
            "is a relative factor and must be at least the primal feasibility "
            "tolerance of the simulation solver profile (0.0000001); raise it, "
            "or omit it to use each phase's solver tolerance"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="null_row_activity_tolerance",
        base_case="1dtoy",
        mutate=_null_row_activity_tolerance,
        outcome="BracketedRefusal",
        kind="ParseError",
        fragment="invalid type: null, expected f64",
        error_class_name="ValidationError",
    ),
    _row(
        name="fpha_geometry_short_of_storage_range",
        base_case="deterministic/d07-fpha-computed",
        mutate=_fpha_geometry_short_of_storage_range,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="does not cover its storage range",
        error_class_name="ValidationError",
    ),
    _row(
        name="boundary_file_missing",
        base_case="1dtoy",
        mutate=_missing_boundary_file,
        outcome="BracketedRefusal",
        kind="FileNotFound",
        fragment="not found in case directory",
        error_class_name="ValidationError",
    ),
    _row(
        name="boundary_file_sets_mixed",
        base_case="1dtoy",
        mutate=_boundary_file_beside_legacy_file,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment="is present together with the deprecated",
        error_class_name="ValidationError",
    ),
    _row(
        name="post_study_calendars_with_legacy_files",
        base_case="1dtoy",
        mutate=_post_study_calendars_with_legacy_files,
        outcome="BracketedRefusal",
        kind="BusinessRuleViolation",
        fragment=(
            "declares a post_study_* list, but the case reads its boundary data "
            "from the deprecated"
        ),
        error_class_name="ValidationError",
    ),
    _row(
        name="boundary_conditions_unknown_field",
        base_case="1dtoy",
        mutate=_boundary_conditions_unknown_field,
        outcome="BracketedRefusal",
        kind="ParseError",
        fragment="unknown field",
        error_class_name="ValidationError",
    ),
]


def _reported_tail(
    text: str, fragment: str, anchor: str, marker: str | None = None
) -> str | None:
    for line in text.splitlines():
        if fragment in line and (marker is None or marker in line):
            start = line.find(anchor)
            return None if start < 0 else line[start:].rstrip()
    return None


def _parity_violations(
    outcome: str,
    kind: str | None,
    fragment: str,
    error_class: type[BaseException] | None,
    validate_result: dict[str, Any],
    run_error: BaseException | None,
    run_warnings: str,
) -> list[str]:
    anchor = f"[{kind}]" if outcome == "BracketedRefusal" else fragment
    violations: list[str] = []
    if outcome == "Warning":
        if not validate_result["valid"]:
            violations.append("validate reported the case invalid, expected valid")
        if run_error is not None:
            violations.append(f"run raised {run_error!r}, expected no error")
        validate_text = "\n".join(w["message"] for w in validate_result["warnings"])
        run_text = run_warnings
        run_marker: str | None = "warning:"
    else:
        if validate_result["valid"]:
            violations.append("validate reported the case valid, expected invalid")
        if error_class is None or not isinstance(run_error, error_class):
            violations.append(f"run raised {run_error!r}, expected {error_class}")
        validate_text = "\n".join(e["message"] for e in validate_result["errors"])
        run_text = "" if run_error is None else str(run_error)
        run_marker = None

    validate_tail = _reported_tail(validate_text, fragment, anchor)
    run_tail = _reported_tail(run_text, fragment, anchor, run_marker)
    if validate_tail is None:
        violations.append(
            f"validate reported no line containing {fragment!r} from {anchor!r}"
        )
    if run_tail is None:
        violations.append(
            f"run reported no line containing {fragment!r} from {anchor!r}"
        )
    if validate_tail is not None and run_tail is not None and validate_tail != run_tail:
        violations.append(
            "validate and run reported different lines: "
            f"validate {validate_tail!r}, run {run_tail!r}"
        )
    return violations


@pytest.mark.parametrize(
    ("base_case", "mutate", "outcome", "kind", "fragment", "error_class_name"), ROWS
)
def test_validate_and_run_report_identically(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    base_case: str,
    mutate: Callable[[pathlib.Path], None],
    outcome: str,
    kind: str | None,
    fragment: str,
    error_class_name: str | None,
) -> None:
    """`validate` and `run` report the row's refusal or warning with the same line."""
    import novomodelo.errors
    import novomodelo.io
    import novomodelo.run

    case = tmp_path / "case"
    shutil.copytree(_REPO_ROOT / "examples" / base_case, case)
    mutate(case)

    out = case / "output"

    validate_result = novomodelo.io.validate(str(case), output_dir=str(out))
    run_error: BaseException | None
    try:
        novomodelo.run.run(str(case), output_dir=str(out))
        run_error = None
    except Exception as exc:
        run_error = exc
    run_warnings = "\n".join(
        r.getMessage()
        for r in caplog.records
        if r.name == "novomodelo" and r.levelno == logging.WARNING
    )
    error_class = (
        getattr(novomodelo.errors, error_class_name) if error_class_name else None
    )

    assert (
        _parity_violations(
            outcome,
            kind,
            fragment,
            error_class,
            validate_result,
            run_error,
            run_warnings,
        )
        == []
    )


_BRACKETED_LINE = (
    '[InvalidValue] system/hydros.json: Hydro "UHE1" (id=0): '
    "travel_time_hours must be finite and >= 0.0, got -1"
)
_PLAIN_LINE = "V2.1: seasonless historical stages for hydro 3"
_WARNING_LINE = "stored basis is stale"


def _invalid(*messages: str) -> dict[str, Any]:
    return {
        "valid": False,
        "errors": [{"kind": "ConstraintError", "message": m} for m in messages],
        "warnings": [],
    }


def _valid(*messages: str) -> dict[str, Any]:
    return {
        "valid": True,
        "errors": [],
        "warnings": [
            {
                "kind": "ScenarioStatistics",
                "message": m,
                "file": "policy/manifest.bin",
                "entity": "basis 2",
            }
            for m in messages
        ],
    }


_HOLDS = [
    pytest.param(
        "BracketedRefusal",
        "InvalidValue",
        "travel_time_hours must be finite",
        _invalid(f"constraint violation: {_BRACKETED_LINE}"),
        ValueError(f"constraint violation: {_BRACKETED_LINE}"),
        "",
        id="BracketedRefusal",
    ),
    pytest.param(
        "PlainRefusal",
        None,
        "V2.1: seasonless historical stage",
        _invalid(f"stages.json: stochastic error: insufficient data: {_PLAIN_LINE}"),
        ValueError(f"stochastic error: insufficient data: {_PLAIN_LINE}"),
        "",
        id="PlainRefusal",
    ),
    pytest.param(
        "Warning",
        None,
        _WARNING_LINE,
        _valid(_WARNING_LINE),
        None,
        f"policy validation warning: {_WARNING_LINE}",
        id="Warning",
    ),
]

_MISMATCHES = [
    pytest.param(
        "BracketedRefusal",
        "InvalidValue",
        "travel_time_hours must be finite",
        _invalid(f"constraint violation: {_BRACKETED_LINE}"),
        ValueError(
            'constraint violation: Hydro "UHE1" (id=0): '
            "travel_time_hours must be finite"
        ),
        "",
        ("run reported no line",),
        id="BracketedRefusal",
    ),
    pytest.param(
        "PlainRefusal",
        None,
        "V2.1: seasonless historical stage",
        _invalid(f"stages.json: stochastic error: insufficient data: {_PLAIN_LINE}"),
        ValueError(
            "stochastic error: insufficient data: "
            "V2.1: seasonless historical stages for hydro 4"
        ),
        "",
        ("reported different lines",),
        id="PlainRefusal",
    ),
    pytest.param(
        "Warning",
        None,
        _WARNING_LINE,
        _valid(),
        ValueError("boom"),
        f"policy validation warning: {_WARNING_LINE}",
        ("run raised", "validate reported no line"),
        id="Warning",
    ),
]


@pytest.mark.parametrize(
    ("outcome", "kind", "fragment", "validate_result", "run_error", "run_warnings"),
    _HOLDS,
)
def test_parity_check_holds_for_each_outcome_shape(
    outcome: str,
    kind: str | None,
    fragment: str,
    validate_result: dict[str, Any],
    run_error: BaseException | None,
    run_warnings: str,
) -> None:
    """A matching validate/run pair of each shape yields no violation."""
    assert (
        _parity_violations(
            outcome,
            kind,
            fragment,
            ValueError,
            validate_result,
            run_error,
            run_warnings,
        )
        == []
    )


@pytest.mark.parametrize(
    (
        "outcome",
        "kind",
        "fragment",
        "validate_result",
        "run_error",
        "run_warnings",
        "expected",
    ),
    _MISMATCHES,
)
def test_parity_check_flags_each_outcome_shape_mismatch(
    outcome: str,
    kind: str | None,
    fragment: str,
    validate_result: dict[str, Any],
    run_error: BaseException | None,
    run_warnings: str,
    expected: tuple[str, ...],
) -> None:
    """A mismatched validate/run pair of each shape names the broken rule."""
    violations = _parity_violations(
        outcome,
        kind,
        fragment,
        ValueError,
        validate_result,
        run_error,
        run_warnings,
    )
    for needle in expected:
        assert any(needle in v for v in violations), violations
