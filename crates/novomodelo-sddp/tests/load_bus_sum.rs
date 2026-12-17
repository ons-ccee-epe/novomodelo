//! The load-balance right-hand side of a bus carrying a series load and two modelled loads is the
//! left fold, in load order, of the fixed center and the per-load floored draws, scaled by the
//! row's own scale.

#![cfg(feature = "test-support")]
#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::ops::Range;

use novomodelo_io::config::SimulationSelection;
use novomodelo_sddp::StudySetup;
use novomodelo_sddp::indexer::{BlockIdx, BusSys};
use novomodelo_sddp::setup::NodePos;
use novomodelo_sddp::test_support::{
    capture_patched_node_template_at, node_opening_noise, oracle_initial_state,
};

use common::in_code_studies::{SHARED_BUS_FIXED_LOAD_MW, shared_bus_load_study};
use common::{build_setup_in_code, run_simulation};

const OPENINGS: usize = 3;

fn load_noise_range(setup: &StudySetup) -> Range<usize> {
    let dims = setup.inputs.stochastic.class_dimensions();
    assert_eq!(dims.n_loads, 2, "loads 2 and 3 are the noise members");
    dims.load_range()
}

fn expected_rhs(setup: &StudySetup, stage: usize, block: usize, etas: [f64; 2]) -> f64 {
    let normal = setup.inputs.stochastic.normal();
    let term = |member: usize| {
        (normal.mean(stage, member) + normal.std(stage, member) * etas[member]).max(0.0)
            * normal.block_factor(stage, member, block)
    };
    let mut acc = SHARED_BUS_FIXED_LOAD_MW;
    acc += term(0);
    acc += term(1);
    acc
}

fn assert_bus_rows_match(setup: &StudySetup, pos: NodePos, raw: &[f64], label: &str) {
    let range = load_noise_range(setup);
    let etas = [raw[range.start], raw[range.start + 1]];
    let stage = setup.inputs.node_graph.nodes[pos].stage.0;
    let geom = &setup.inputs.stage_data.stage_templates.geometry_per_stage[stage];
    let patched = capture_patched_node_template_at(setup, pos, raw, &oracle_initial_state(setup));
    for block in 0..geom.n_blks {
        let row = geom.load_balance_row(BusSys::new(0), BlockIdx::new(block));
        let expected = expected_rhs(setup, stage, block, etas) * patched.row_scale[row];
        assert_eq!(
            patched.row_lower[row].to_bits(),
            expected.to_bits(),
            "{label} node={pos} block={block} row_lower: got {} want {expected}",
            patched.row_lower[row]
        );
        assert_eq!(
            patched.row_upper[row].to_bits(),
            expected.to_bits(),
            "{label} node={pos} block={block} row_upper: got {} want {expected}",
            patched.row_upper[row]
        );
    }
}

fn sweep_every_opening(correlated: bool) -> usize {
    let (system, config) = shared_bus_load_study(correlated, OPENINGS);
    let setup = build_setup_in_code(system, &config);
    let range = load_noise_range(&setup);
    let mut openings_with_distinct_draws = 0;
    for pos in (0..setup.inputs.node_graph.nodes.len()).map(NodePos) {
        let openings = setup.inputs.node_graph.nodes[pos].openings.len;
        assert_eq!(openings, OPENINGS);
        for opening in 0..openings {
            let raw = node_opening_noise(&setup, pos, opening);
            if raw[range.start].to_bits() != raw[range.start + 1].to_bits() {
                openings_with_distinct_draws += 1;
            }
            assert_bus_rows_match(
                &setup,
                pos,
                &raw,
                &format!("correlated={correlated} opening={opening}"),
            );
        }
    }
    openings_with_distinct_draws
}

#[test]
fn a_mixed_bus_writes_the_left_fold_of_its_loads() {
    sweep_every_opening(false);
}

#[test]
fn correlated_loads_on_one_bus_write_the_left_fold_of_their_draws() {
    assert!(
        sweep_every_opening(true) > 0,
        "loads 2 and 3 draw the same eta in every opening, so the sum cannot tell them apart"
    );
}

#[test]
fn the_floor_applies_per_load_not_per_bus() {
    let (system, config) = shared_bus_load_study(false, 1);
    let setup = build_setup_in_code(system, &config);
    let range = load_noise_range(&setup);
    let normal = setup.inputs.stochastic.normal();
    for pos in (0..setup.inputs.node_graph.nodes.len()).map(NodePos) {
        let stage = setup.inputs.node_graph.nodes[pos].stage.0;
        let geom = &setup.inputs.stage_data.stage_templates.geometry_per_stage[stage];
        let mut raw = node_opening_noise(&setup, pos, 0);
        raw[range.start] = -20.0;
        raw[range.start + 1] = 1.0;

        let unfloored_second = normal.mean(stage, 0) + normal.std(stage, 0) * -20.0;
        assert!(
            unfloored_second < 0.0,
            "the second load's term must be negative before its floor"
        );
        assert_bus_rows_match(&setup, pos, &raw, "floor");

        let patched =
            capture_patched_node_template_at(&setup, pos, &raw, &oracle_initial_state(&setup));
        for block in 0..geom.n_blks {
            let row = geom.load_balance_row(BusSys::new(0), BlockIdx::new(block));
            let third = (normal.mean(stage, 1) + normal.std(stage, 1) * 1.0).max(0.0)
                * normal.block_factor(stage, 1, block);
            let floor_on_the_sum = (SHARED_BUS_FIXED_LOAD_MW
                + (unfloored_second * normal.block_factor(stage, 0, block))
                + third)
                .max(0.0)
                * patched.row_scale[row];
            assert_ne!(
                patched.row_lower[row].to_bits(),
                floor_on_the_sum.to_bits(),
                "node={pos} block={block}: the row must not equal the floor applied to the sum"
            );
        }
    }
}

#[test]
fn per_load_results_fold_to_the_bus_load_of_every_block() {
    let (system, mut config) = shared_bus_load_study(false, OPENINGS);
    config.simulation.enabled = true;
    config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 3 });
    let mut setup = build_setup_in_code(system, &config);
    let scenarios = run_simulation(&mut setup, 1);
    assert!(!scenarios.is_empty());
    for scenario in &scenarios {
        assert!(!scenario.stages.is_empty());
        for stage in &scenario.stages {
            let n_blks = stage.buses.len();
            assert_eq!(stage.loads.len(), 3 * n_blks);
            for (block, bus) in stage.buses.iter().enumerate() {
                let load = |index: usize| &stage.loads[index * n_blks + block];
                let ids: Vec<i32> = (0..3).map(|index| load(index).load_id).collect();
                assert_eq!(ids, [1, 2, 3]);
                assert_eq!(
                    load(0).load_mw.to_bits(),
                    SHARED_BUS_FIXED_LOAD_MW.to_bits()
                );
                let mut folded = load(0).load_mw;
                folded += load(1).load_mw;
                folded += load(2).load_mw;
                assert_eq!(
                    folded.to_bits(),
                    bus.load_mw.to_bits(),
                    "scenario={} stage={} block={block}: got {folded} want {}",
                    scenario.scenario_id,
                    stage.stage_id,
                    bus.load_mw
                );
                for index in 0..3 {
                    assert_eq!(load(index).stage_id, bus.stage_id);
                    assert_eq!(load(index).block_id, bus.block_id);
                }
            }
        }
    }
}
