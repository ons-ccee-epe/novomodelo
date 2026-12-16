//! A load declared by a deterministic series and the same load declared by a seasonal model with
//! a zero standard deviation train, simulate and hash alike under one opening.

#![cfg(feature = "test-support")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::path::Path;

use novomodelo_sddp::StudySetup;
use novomodelo_solver::ActiveSolver;
use serde_json::json;

use common::copy_case_with_stage_field;
use common::parity_hash::{compute_parity_hash, train_and_simulate_at_dir};
use common::parquet_fixtures::write_seasonal_stats;

fn active_cut_count(setup: &StudySetup) -> usize {
    (0..setup.fcf.pools.len())
        .map(|pool| setup.fcf.active_cuts(pool).count())
        .sum()
}

#[test]
fn a_zero_deviation_model_matches_its_series_bit_for_bit() {
    let d33 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/deterministic/d33-per-stage-block-counts");
    let series_case = copy_case_with_stage_field(&d33, "num_openings", &json!(1));
    let model_case = copy_case_with_stage_field(&d33, "num_openings", &json!(1));

    let series_system =
        novomodelo_io::load_case(series_case.path()).expect("the series case must load");
    assert!(series_system.load_models().is_empty());
    assert!(!series_system.load_series().is_empty());
    let rows: Vec<_> = series_system
        .load_series()
        .iter()
        .map(|row| (row.load_id.0, row.stage_id, row.value_mw, 0.0))
        .collect();

    let series_file = model_case.path().join("system/load_series.parquet");
    std::fs::remove_file(&series_file)
        .unwrap_or_else(|e| panic!("remove {}: {e}", series_file.display()));
    write_seasonal_stats(
        &model_case
            .path()
            .join("scenarios/load_seasonal_stats.parquet"),
        "load_id",
        "mean_mw",
        "std_mw",
        &rows,
    );
    let model_system =
        novomodelo_io::load_case(model_case.path()).expect("the model case must load");
    assert!(!model_system.load_models().is_empty());
    assert!(model_system.load_series().is_empty());

    let (series_setup, series_results) =
        train_and_simulate_at_dir::<ActiveSolver, _>(series_case.path(), ActiveSolver::new);
    let (model_setup, model_results) =
        train_and_simulate_at_dir::<ActiveSolver, _>(model_case.path(), ActiveSolver::new);

    for (label, setup) in [("series", &series_setup), ("model", &model_setup)] {
        assert_eq!(
            setup.inputs.stochastic.class_dimensions().n_loads,
            0,
            "the {label} copy must carry no load noise member"
        );
        assert!(
            active_cut_count(setup) >= 1,
            "the {label} copy must train at least one active cut"
        );
    }

    let series_hash = compute_parity_hash(&series_setup, series_results);
    let model_hash = compute_parity_hash(&model_setup, model_results);
    assert_eq!(
        series_hash, model_hash,
        "series hash {series_hash} differs from zero-deviation model hash {model_hash}"
    );
}
