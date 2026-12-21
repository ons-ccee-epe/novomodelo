use std::collections::BTreeMap;
use std::path::Path;

use arrow::datatypes::{Float64Type, Int32Type};
use novomodelo_core::System;
use novomodelo_io::Config;
use novomodelo_io::config::{
    SimulationRowSet, SimulationSelection, StoppingRuleConfig, TrainingSelection,
};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadKind, check_full_fcf_load};
use novomodelo_sddp::policy::orchestration::{CheckpointParams, write_checkpoint};
use novomodelo_sddp::simulation::{
    SimulationBusResult, SimulationCostResult, SimulationHydroResult, SimulationThermalResult,
};
use novomodelo_sddp::{Phase, SolverProfiles, StudySetup, TrainingResult};
use novomodelo_solver::ActiveSolver;
use tempfile::TempDir;

use super::{assert_trained, list_selection};
use crate::common::branching_deck::{FOUR_REE, branching_deck, tree_paths};
use crate::common::export_tree::{iteration_file, pass_file, primitive_column, read_table};
use crate::common::row_layout::optional;
use crate::common::{StubComm, fresh_system_and_setup_with, simulate_policy};

const K: u32 = 2;
/// Two drivers may reach different optimal vertices, so primals agree when `|a - b| <= PRIMAL_REL_TOL * max(1, |b|)`.
const PRIMAL_REL_TOL: f64 = 1e-6;

fn setup_on(deck: &Path, limit: u32, configure: impl FnOnce(&mut Config)) -> (System, StudySetup) {
    fresh_system_and_setup_with(deck, |config| {
        config.training.selection = Some(TrainingSelection::Enumerated {});
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit { limit }]);
        configure(config);
    })
}

fn train_simulation_profiled(setup: &mut StudySetup) -> TrainingResult {
    let profiles = SolverProfiles {
        forward: Phase::Simulation.profile(),
        ..SolverProfiles::default()
    };
    let mut solver = ActiveSolver::new().unwrap();
    let outcome = setup
        .train_with_solver_profiles(&mut solver, &StubComm, 1, ActiveSolver::new, profiles)
        .unwrap();
    assert_trained(outcome)
}

fn bits_equal(exported: f64, simulated: f64) -> bool {
    exported.to_bits() == simulated.to_bits()
}

fn within_primal_tolerance(exported: f64, simulated: f64) -> bool {
    (exported - simulated).abs() <= PRIMAL_REL_TOL * simulated.abs().max(1.0)
}

type Column<T> = (&'static str, fn(&T) -> Option<f64>);

fn assert_columns_agree<T>(
    out: &Path,
    family: &str,
    forward_pass: u32,
    simulated: &[&T],
    columns: &[Column<T>],
    agree: fn(f64, f64) -> bool,
) {
    let file = pass_file(out, family, K + 1, forward_pass);
    let table = read_table(&file);
    for (name, value) in columns {
        let exported = primitive_column::<Float64Type>(&table, name);
        assert_eq!(
            exported.len(),
            simulated.len(),
            "{}: column {name}: row count",
            file.display()
        );
        assert!(
            !exported.is_empty(),
            "{}: column {name}: no rows compared",
            file.display()
        );
        for (row, (exported, simulated)) in exported.iter().zip(simulated).enumerate() {
            let simulated = value(simulated);
            let agreed = match (exported, simulated) {
                (Some(exported), Some(simulated)) => agree(exported, simulated),
                (None, None) => true,
                _ => false,
            };
            assert!(
                agreed,
                "{}: column {name}, row {row}: exported {exported:?} ({:x?}), simulated {simulated:?} ({:x?})",
                file.display(),
                exported.map(f64::to_bits),
                simulated.map(f64::to_bits)
            );
        }
    }
}

#[test]
fn enumerated_forward_rows_agree_with_the_checkpoint_simulation() {
    let deck = branching_deck(FOUR_REE);
    let checkpoint = TempDir::new().unwrap();
    let out = TempDir::new().unwrap();

    let (system_a, mut setup_a) = setup_on(deck.path(), K, |_| {});
    let result_a = train_simulation_profiled(&mut setup_a);
    let policy_dir = checkpoint.path().join(&setup_a.policy_path);
    let params = CheckpointParams {
        max_iterations: setup_a.loop_params.max_iterations,
        forward_passes: setup_a.loop_params.forward_passes,
        seed: setup_a.loop_params.seed,
    };
    write_checkpoint(&policy_dir, &setup_a, &system_a, &result_a, &params).unwrap();

    let (system_b, mut setup_b) = setup_on(deck.path(), K + 1, |config| {
        config.exports.forward_passes = Some(list_selection(vec![K + 1]));
    });
    setup_b.enable_forward_pass_export(&system_b, out.path());
    train_simulation_profiled(&mut setup_b);

    let (system_s, mut setup_s) = setup_on(deck.path(), K, |config| {
        config.simulation.enabled = true;
        config.simulation.selection = Some(SimulationSelection::Enumerated {});
        config.simulation.cut_set = SimulationRowSet::Active;
    });
    let (fcf, result_s) = check_full_fcf_load(
        FullFcfLoadKind::SimulationOnly,
        &policy_dir,
        &system_s,
        &setup_s,
        &mut |_| {},
    )
    .unwrap()
    .into_simulation_policy();
    setup_s.replace_fcf(fcf);
    let mut scenarios = simulate_policy(&mut setup_s, &result_s);
    scenarios.sort_by_key(|scenario| scenario.scenario_id);

    let paths = read_table(&iteration_file(out.path(), "paths", K + 1));
    let mut exported_nodes: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
    let passes = primitive_column::<Int32Type>(&paths, "forward_pass").values();
    let nodes = primitive_column::<Int32Type>(&paths, "node_id").values();
    for (&pass, &node) in passes.iter().zip(nodes.iter()) {
        exported_nodes.entry(pass).or_default().push(node);
    }
    let summary = read_table(&iteration_file(out.path(), "summary", K + 1));
    let summary_passes = primitive_column::<Int32Type>(&summary, "forward_pass").values();
    let summary_cost =
        primitive_column::<Float64Type>(&summary, "discounted_immediate_cost").values();
    let summary_costs: BTreeMap<i32, f64> = summary_passes
        .iter()
        .copied()
        .zip(summary_cost.iter().copied())
        .collect();
    assert_eq!(
        exported_nodes.len(),
        tree_paths() as usize,
        "exported passes"
    );
    assert_eq!(summary_costs.len(), tree_paths() as usize, "summary rows");
    assert_eq!(
        scenarios.len(),
        tree_paths() as usize,
        "simulated scenarios"
    );

    for (&pass, nodes) in &exported_nodes {
        let forward_pass = u32::try_from(pass).unwrap();
        let scenario = &scenarios[forward_pass as usize];
        let simulated_nodes: Vec<i32> = scenario
            .stages
            .iter()
            .map(|stage| stage.node_id.0)
            .collect();
        assert_eq!(
            *nodes, simulated_nodes,
            "forward pass {pass}: node ids against scenario {}",
            scenario.scenario_id
        );

        assert!(
            bits_equal(summary_costs[&pass], scenario.total_cost),
            "forward pass {pass}: summary cost {} ({:#018x}), simulated {} ({:#018x})",
            summary_costs[&pass],
            summary_costs[&pass].to_bits(),
            scenario.total_cost,
            scenario.total_cost.to_bits()
        );
        assert!(
            scenario.total_cost > 0.0,
            "forward pass {pass}: a zero cost proves no agreement"
        );

        let stages = &scenario.stages;
        let costs: Vec<&SimulationCostResult> =
            stages.iter().flat_map(|stage| &stage.costs).collect();
        assert_columns_agree(
            out.path(),
            "costs",
            forward_pass,
            &costs,
            &[
                ("total_cost", |row| optional(row.total_cost)),
                ("immediate_cost", |row| optional(row.immediate_cost)),
            ],
            bits_equal,
        );
        let hydros: Vec<&SimulationHydroResult> =
            stages.iter().flat_map(|stage| &stage.hydros).collect();
        assert_columns_agree(
            out.path(),
            "hydros",
            forward_pass,
            &hydros,
            &[
                ("turbined_m3s", |row| optional(row.turbined_m3s)),
                ("spillage_m3s", |row| optional(row.spillage_m3s)),
                ("storage_final_hm3", |row| optional(row.storage_final_hm3)),
                ("generation_mw", |row| optional(row.generation_mw)),
            ],
            within_primal_tolerance,
        );
        let thermals: Vec<&SimulationThermalResult> =
            stages.iter().flat_map(|stage| &stage.thermals).collect();
        assert_columns_agree(
            out.path(),
            "thermals",
            forward_pass,
            &thermals,
            &[("generation_mw", |row| optional(row.generation_mw))],
            within_primal_tolerance,
        );
        let buses: Vec<&SimulationBusResult> =
            stages.iter().flat_map(|stage| &stage.buses).collect();
        assert_columns_agree(
            out.path(),
            "buses",
            forward_pass,
            &buses,
            &[
                ("deficit_mw", |row| optional(row.deficit_mw)),
                ("excess_mw", |row| optional(row.excess_mw)),
            ],
            within_primal_tolerance,
        );
    }
}
