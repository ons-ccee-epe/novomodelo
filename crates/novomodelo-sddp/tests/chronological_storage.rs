//! Solved per-block storage of the `chronological_storage` and `parallel_storage`
//! fixture decks, which differ only in `block_mode`: a chronological stage chains
//! storage from block to block and its blocks differ, a parallel stage holds
//! storage and evaporation constant across its blocks.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::path::PathBuf;

use common::row_layout;
use novomodelo_io::test_support::column_classes::{
    HYDRO_COLUMN_CLASSES, NullException, is_named_null,
};

/// derived: the decks' `boundary_conditions.json` `storage_hm3` of hydro 0.
const INITIAL_STORAGE_HM3: f64 = 100.0;
const N_BLOCKS: usize = 3;
const N_STAGES: usize = 2;

struct Block {
    storage_initial: f64,
    storage_final: f64,
    evaporation: f64,
}

fn deck_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * 1.0_f64.max(a.abs()).max(b.abs())
}

fn constant_across(blocks: &[Block], field: impl Fn(&Block) -> f64) -> bool {
    blocks
        .iter()
        .all(|block| close(field(block), field(&blocks[0])))
}

fn solved_blocks(deck: &str) -> Vec<Vec<Vec<Block>>> {
    let (_setup, mut results) = common::parity_hash::train_and_simulate_at_dir(
        &deck_dir(deck),
        novomodelo_solver::ActiveSolver::new,
    );
    assert!(!results.is_empty(), "{deck}: no simulated scenario");
    results.sort_by_key(|scenario| scenario.scenario_id);
    results
        .into_iter()
        .map(|mut scenario| {
            assert_eq!(scenario.stages.len(), N_STAGES, "{deck}: stages");
            scenario.stages.sort_by_key(|stage| stage.stage_id);
            scenario
                .stages
                .into_iter()
                .map(|stage| {
                    let hydros = &stage.hydros;
                    let mut present: Vec<_> = row_layout::hydro_block_rows(hydros, 0)
                        .map(|row| row.block_id)
                        .collect();
                    present.sort();
                    assert!(
                        present.into_iter().eq((0..N_BLOCKS)
                            .map(|b| Some(u32::try_from(b).expect("block index fits u32")))),
                        "{deck}: stage {} must have one row per block 0..{N_BLOCKS}",
                        stage.stage_id
                    );
                    (0..N_BLOCKS)
                        .map(|b| {
                            let block = u32::try_from(b).expect("block index fits u32");
                            Block {
                                storage_initial: row_layout::hydro_value_at_block(
                                    hydros,
                                    0,
                                    block,
                                    |row| row.storage_initial_hm3,
                                ),
                                storage_final: row_layout::hydro_value_at_block(
                                    hydros,
                                    0,
                                    block,
                                    |row| row.storage_final_hm3,
                                ),
                                evaporation: row_layout::hydro_value_at_block(
                                    hydros,
                                    0,
                                    block,
                                    |row| row.evaporation_m3s,
                                ),
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn chronological_storage_deck_chains_each_blocks_storage_through_the_stage() {
    let scenarios = solved_blocks("chronological_storage");

    assert!(
        scenarios.iter().flatten().any(|blocks| {
            !constant_across(blocks, |b| b.storage_final)
                && !constant_across(blocks, |b| b.evaporation)
        }),
        "no stage has blocks with differing final storage and evaporation"
    );

    for (s, stages) in scenarios.iter().enumerate() {
        assert!(
            close(stages[0][0].storage_initial, INITIAL_STORAGE_HM3),
            "scenario {s}: stage 0 block 0 must start at the initial storage"
        );
        for (t, blocks) in stages.iter().enumerate() {
            for b in 1..N_BLOCKS {
                assert!(
                    close(blocks[b].storage_initial, blocks[b - 1].storage_final),
                    "scenario {s} stage {t}: block {b} must start where block {} ended",
                    b - 1
                );
            }
        }
        assert!(
            close(
                stages[1][0].storage_initial,
                stages[0][N_BLOCKS - 1].storage_final
            ),
            "scenario {s}: stage 1 must start where stage 0's last block ended"
        );
    }
}

#[test]
fn parallel_storage_deck_holds_storage_and_evaporation_across_blocks() {
    let scenarios = solved_blocks("parallel_storage");

    for (s, stages) in scenarios.iter().enumerate() {
        for (t, blocks) in stages.iter().enumerate() {
            assert!(
                constant_across(blocks, |b| b.storage_initial),
                "scenario {s} stage {t}: storage_initial differs across blocks"
            );
            assert!(
                constant_across(blocks, |b| b.storage_final),
                "scenario {s} stage {t}: storage_final differs across blocks"
            );
            assert!(
                constant_across(blocks, |b| b.evaporation),
                "scenario {s} stage {t}: evaporation differs across blocks"
            );
        }
        assert!(
            stages[0]
                .iter()
                .all(|block| close(block.storage_initial, INITIAL_STORAGE_HM3)),
            "scenario {s}: stage 0 must start at the initial storage"
        );
        assert!(
            stages[1]
                .iter()
                .zip(&stages[0])
                .all(|(next, prev)| close(next.storage_initial, prev.storage_final)),
            "scenario {s}: stage 1 must start where stage 0 ended"
        );
    }
}

/// derived: with 20 hm3 stored and a 50 m3/s turbine, the plant empties inside the
/// horizon, so a thermal at 50 per `MWh` prices the water it burns above zero.
fn scarce_water_deck(deck: &str, into: &std::path::Path) -> PathBuf {
    fn copy(from: &std::path::Path, to: &std::path::Path) {
        std::fs::create_dir_all(to).expect("create dir");
        for entry in std::fs::read_dir(from).expect("read dir") {
            let entry = entry.expect("entry");
            let target = to.join(entry.file_name());
            if entry.file_type().expect("type").is_dir() {
                copy(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).expect("copy");
            }
        }
    }
    let dir = into.join(deck);
    copy(&deck_dir(deck), &dir);
    let path = dir.join("boundary_conditions.json");
    let text = std::fs::read_to_string(&path).expect("read boundary");
    let scarce = text.replace("100.0", "20.0");
    assert_ne!(text, scarce, "{deck}: boundary storage not found");
    std::fs::write(&path, scarce).expect("write boundary");
    dir
}

/// derived: every non-key column is non-null on a row exactly where its class
/// holds, and the hydro's constant-productivity stages have no tailrace trio.
#[test]
fn solved_hydros_hold_each_column_on_its_row() {
    let named_nulls: Vec<NullException> = ["tailrace_flow_m3s", "tailrace_level_m", "net_head_m"]
        .into_iter()
        .flat_map(|column| {
            (0..2).map(move |stage_id| NullException {
                column,
                entity_id: 0,
                stage_id,
            })
        })
        .collect();

    let scratch = tempfile::TempDir::new().expect("tempdir");
    for (deck, chronological, scarce) in [
        ("chronological_storage", true, false),
        ("parallel_storage", false, false),
        ("chronological_storage", true, true),
        ("parallel_storage", false, true),
    ] {
        let dir = if scarce {
            scarce_water_deck(deck, &scratch.path().join(format!("{chronological}")))
        } else {
            deck_dir(deck)
        };
        let (_setup, results) = common::parity_hash::train_and_simulate_at_dir(
            &dir,
            novomodelo_solver::ActiveSolver::new,
        );
        let (mut checked, mut nonzero_storage, mut nonzero_water_value) = (0, false, false);
        for stage in results.iter().flat_map(|scenario| &scenario.stages) {
            let stage_id = i32::try_from(stage.stage_id).expect("stage id fits i32");
            let rows: Vec<_> = stage
                .hydros
                .iter()
                .filter(|row| row.hydro_id == 0)
                .collect();
            assert_eq!(
                rows.len(),
                N_BLOCKS + 1,
                "{deck}: a stage row and a row per block"
            );
            assert_eq!(rows[0].block_id, None, "{deck}: the stage row comes first");
            if chronological {
                let (first, last) = (rows[1], rows[N_BLOCKS]);
                assert_eq!(
                    rows[0].storage_initial_hm3.map(f64::to_bits),
                    first.storage_initial_hm3.map(f64::to_bits),
                    "{deck}: S0 is block 0's initial storage"
                );
                assert_eq!(
                    rows[0].storage_final_hm3.map(f64::to_bits),
                    last.storage_final_hm3.map(f64::to_bits),
                    "{deck}: SK is the last block's final storage"
                );
            }
            for row in rows {
                let stage_row = row.block_id.is_none();
                let object = serde_json::to_value(row).expect("row serializes");
                for (name, class) in HYDRO_COLUMN_CLASSES {
                    let Some(value) = object.get(*name) else {
                        continue;
                    };
                    if matches!(
                        *name,
                        "scenario_id" | "stage_id" | "node_id" | "block_id" | "hydro_id"
                    ) {
                        continue;
                    }
                    let expected = class.held(stage_row, chronological)
                        && !is_named_null(&named_nulls, name, 0, stage_id);
                    assert_eq!(
                        !value.is_null(),
                        expected,
                        "{deck} stage {stage_id} stage_row={stage_row}: column {name}"
                    );
                    checked += 1;
                    if *name == "water_value_per_hm3" {
                        nonzero_water_value |= value.as_f64().is_some_and(|v| v != 0.0);
                    }
                    if *name == "storage_initial_hm3" || *name == "storage_final_hm3" {
                        nonzero_storage |= value.as_f64().is_some_and(|v| v != 0.0);
                    }
                }
            }
        }
        assert!(checked > 0, "{deck}: no column checked");
        assert!(nonzero_storage, "{deck}: every storage is zero");
        if scarce {
            assert!(nonzero_water_value, "{deck}: every water value is zero");
        }
    }
}
