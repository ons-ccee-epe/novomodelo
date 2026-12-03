use std::collections::BTreeSet;
use std::fs;
use std::num::TryFromIntError;
use std::path::{Path, PathBuf};

use arrow::array::AsArray;
use arrow::datatypes::{DataType, Float64Type, Int32Type};
use arrow::record_batch::RecordBatch;
use novomodelo_io::config::{StoppingRuleConfig, TrainingSelection};
use novomodelo_sddp::forward::ForwardPassRecord;
use novomodelo_sddp::simulation::SimulationCostResult;
use novomodelo_sddp::{SimulationScenarioResult, SimulationStageResult};
use novomodelo_solver::ActiveSolver;
use tempfile::TempDir;

use super::{iteration_table, list_selection, row_count};
use crate::common::branching_deck::{FOUR_REE, branching_deck, tree_paths};
use crate::common::export_tree::read_table;
use crate::common::{StubComm, fresh_system_and_setup_with};

const EXPORTED_ITERATION: u32 = 2;
const EXPORT_ROOT: &str = "training/forward_passes";

fn run_teed(case: &Path, selection: TrainingSelection) -> (TempDir, Vec<ForwardPassRecord>) {
    let out = TempDir::new().unwrap();
    let (system, mut setup) = fresh_system_and_setup_with(case, |config| {
        config.exports.forward_passes = Some(list_selection(vec![EXPORTED_ITERATION]));
        config.training.selection = Some(selection);
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: EXPORTED_ITERATION,
        }]);
    });
    setup.enable_forward_pass_export(&system, out.path());
    let tee = setup
        .tee_forward_pass_export()
        .expect("the export is enabled, so the tee starts");
    let mut solver = ActiveSolver::new().unwrap();
    let outcome = setup
        .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
        .unwrap();
    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    let mut records = std::mem::take(&mut *tee.lock().unwrap());
    records.sort_by_key(|record| record.forward_pass);
    (out, records)
}

fn int32(value: impl TryInto<i32, Error = TryFromIntError>) -> i32 {
    value.try_into().unwrap()
}

fn assert_f64_column(
    file: &Path,
    batch: &RecordBatch,
    column: &str,
    kernel: impl IntoIterator<Item = Option<f64>>,
) {
    let written: Vec<Option<u64>> = batch
        .column_by_name(column)
        .unwrap_or_else(|| panic!("{}: no column {column}", file.display()))
        .as_primitive::<Float64Type>()
        .iter()
        .map(|value| value.map(f64::to_bits))
        .collect();
    let kernel: Vec<Option<u64>> = kernel
        .into_iter()
        .map(|value| value.map(f64::to_bits))
        .collect();
    assert_eq!(
        written.len(),
        kernel.len(),
        "{}: column {column}: row count",
        file.display()
    );
    if let Some(row) = written.iter().zip(&kernel).position(|(w, k)| w != k) {
        panic!(
            "{}: column {column}, row {row}: written {:x?}, kernel {:x?}",
            file.display(),
            written[row],
            kernel[row]
        );
    }
}

fn assert_i32_column(
    file: &Path,
    batch: &RecordBatch,
    column: &str,
    kernel: impl IntoIterator<Item = Option<i32>>,
) {
    let written: Vec<Option<i32>> = batch
        .column_by_name(column)
        .unwrap_or_else(|| panic!("{}: no column {column}", file.display()))
        .as_primitive::<Int32Type>()
        .iter()
        .collect();
    let kernel: Vec<Option<i32>> = kernel.into_iter().collect();
    assert_eq!(written, kernel, "{}: column {column}", file.display());
}

fn assert_summary(out: &Path, records: &[ForwardPassRecord]) {
    let file = iteration_table(out, "summary", EXPORTED_ITERATION);
    let summary = read_table(&file);
    assert_i32_column(
        &file,
        &summary,
        "forward_pass",
        records
            .iter()
            .map(|record| Some(int32(record.forward_pass))),
    );
    assert_f64_column(
        &file,
        &summary,
        "discounted_immediate_cost",
        records.iter().map(|record| Some(record.result.total_cost)),
    );
    assert_f64_column(
        &file,
        &summary,
        "probability",
        records.iter().map(|record| record.probability),
    );
}

fn assert_paths(out: &Path, records: &[ForwardPassRecord]) {
    let file = iteration_table(out, "paths", EXPORTED_ITERATION);
    let paths = read_table(&file);
    let rows: Vec<_> = records
        .iter()
        .flat_map(|record| {
            record
                .result
                .stages
                .iter()
                .zip(&record.draws)
                .map(move |(stage, draws)| (record.forward_pass, stage, draws))
        })
        .collect();
    assert_i32_column(
        &file,
        &paths,
        "forward_pass",
        rows.iter().map(|(pass, ..)| Some(int32(*pass))),
    );
    assert_i32_column(
        &file,
        &paths,
        "stage_id",
        rows.iter().map(|(_, stage, _)| Some(int32(stage.stage_id))),
    );
    assert_i32_column(
        &file,
        &paths,
        "node_id",
        rows.iter().map(|(_, stage, _)| Some(stage.node_id.0)),
    );
    assert_i32_column(
        &file,
        &paths,
        "inflow_draw_id",
        rows.iter().map(|(_, _, draws)| draws.inflow.map(int32)),
    );
    assert_i32_column(
        &file,
        &paths,
        "load_draw_id",
        rows.iter().map(|(_, _, draws)| draws.load.map(int32)),
    );
    assert_i32_column(
        &file,
        &paths,
        "ncs_draw_id",
        rows.iter().map(|(_, _, draws)| draws.ncs.map(int32)),
    );
}

fn pass_file(out: &Path, family: &str, forward_pass: u32) -> PathBuf {
    out.join(EXPORT_ROOT)
        .join(family)
        .join(format!("iteration={EXPORTED_ITERATION:04}"))
        .join(format!("forward_pass={forward_pass:04}"))
        .join("data.parquet")
}

fn cost_field(row: &SimulationCostResult, column: &str) -> f64 {
    match column {
        "total_cost" => row.total_cost,
        "immediate_cost" => row.immediate_cost,
        "future_cost" => row.future_cost,
        "discount_factor" => row.discount_factor,
        "thermal_cost" => row.thermal_cost,
        "anticipated_thermal_cost" => row.anticipated_thermal_cost,
        "contract_cost" => row.contract_cost,
        "deficit_cost" => row.deficit_cost,
        "excess_cost" => row.excess_cost,
        "storage_violation_cost" => row.storage_violation_cost,
        "filling_target_cost" => row.filling_target_cost,
        "hydro_violation_cost" => row.hydro_violation_cost,
        "outflow_violation_below_cost" => row.outflow_violation_below_cost,
        "outflow_violation_above_cost" => row.outflow_violation_above_cost,
        "turbined_violation_cost" => row.turbined_violation_cost,
        "generation_violation_cost" => row.generation_violation_cost,
        "evaporation_violation_cost" => row.evaporation_violation_cost,
        "withdrawal_violation_cost" => row.withdrawal_violation_cost,
        "fpha_violation_cost" => row.fpha_violation_cost,
        "inflow_penalty_cost" => row.inflow_penalty_cost,
        "generic_violation_cost" => row.generic_violation_cost,
        "spillage_cost" => row.spillage_cost,
        "turbined_cost" => row.turbined_cost,
        "curtailment_cost" => row.curtailment_cost,
        "exchange_cost" => row.exchange_cost,
        "pumping_cost" => row.pumping_cost,
        other => panic!("costs column `{other}` has no SimulationCostResult field mapping"),
    }
}

fn assert_family_values(out: &Path, records: &[ForwardPassRecord]) {
    for record in records {
        let stages = &record.result.stages;

        let file = pass_file(out, "costs", record.forward_pass);
        let costs = read_table(&file);
        let schema = costs.schema();
        for field in schema
            .fields()
            .iter()
            .filter(|field| *field.data_type() == DataType::Float64)
        {
            assert_f64_column(
                &file,
                &costs,
                field.name(),
                stages
                    .iter()
                    .flat_map(|stage| &stage.costs)
                    .map(|row| Some(cost_field(row, field.name()))),
            );
        }

        let file = pass_file(out, "hydros", record.forward_pass);
        let hydros = read_table(&file);
        let entries = || stages.iter().flat_map(|stage| &stage.hydros);
        assert_f64_column(
            &file,
            &hydros,
            "storage_final_hm3",
            entries().map(|row| Some(row.storage_final_hm3)),
        );
        assert_f64_column(
            &file,
            &hydros,
            "turbined_m3s",
            entries().map(|row| Some(row.turbined_m3s)),
        );
        assert_f64_column(
            &file,
            &hydros,
            "water_value_per_hm3",
            entries().map(|row| Some(row.water_value_per_hm3)),
        );

        let file = pass_file(out, "buses", record.forward_pass);
        let buses = read_table(&file);
        let entries = || stages.iter().flat_map(|stage| &stage.buses);
        assert_f64_column(
            &file,
            &buses,
            "deficit_mw",
            entries().map(|row| Some(row.deficit_mw)),
        );
        assert_f64_column(
            &file,
            &buses,
            "spot_price",
            entries().map(|row| Some(row.spot_price)),
        );
    }
}

fn family_rows(family: &str, result: &SimulationScenarioResult) -> usize {
    let summed =
        |len: fn(&SimulationStageResult) -> usize| -> usize { result.stages.iter().map(len).sum() };
    match family {
        "costs" => summed(|stage| stage.costs.len()),
        "hydros" => summed(|stage| stage.hydros.len()),
        "hydro_bus_generation" => summed(|stage| stage.hydro_bus_generation.len()),
        "thermals" => summed(|stage| stage.thermals.len()),
        "exchanges" => summed(|stage| stage.exchanges.len()),
        "buses" => summed(|stage| stage.buses.len()),
        "pumping_stations" => summed(|stage| stage.pumping_stations.len()),
        "contracts" => summed(|stage| stage.contracts.len()),
        "non_controllables" => summed(|stage| stage.non_controllables.len()),
        "inflow_lags" => summed(|stage| stage.inflow_lags.len()),
        "in_transit" => summed(|stage| stage.transit_buckets.len()),
        "transit_seed" => result.transit_seed.len(),
        "violations/generic" => summed(|stage| stage.generic_violations.len()),
        "generic_activation" => summed(|stage| stage.generic_activation.len()),
        "anticipated_lanes" => summed(|stage| stage.anticipated_lanes.len()),
        other => panic!("forward-pass family directory `{other}` has no result-vector mapping"),
    }
}

fn collect_family_dirs(root: &Path, relative: &Path, families: &mut BTreeSet<String>) {
    for entry in fs::read_dir(root.join(relative)).unwrap() {
        let entry = entry.unwrap();
        if !entry.file_type().unwrap().is_dir() {
            continue;
        }
        let name = entry.file_name().into_string().unwrap();
        if name.starts_with("iteration=") {
            families.insert(relative.to_str().unwrap().to_owned());
        } else {
            collect_family_dirs(root, &relative.join(name), families);
        }
    }
}

fn assert_family_row_counts(out: &Path, records: &[ForwardPassRecord]) {
    let mut families = BTreeSet::new();
    collect_family_dirs(&out.join(EXPORT_ROOT), Path::new(""), &mut families);
    for family in families
        .iter()
        .filter(|family| !matches!(family.as_str(), "paths" | "summary"))
    {
        for record in records {
            let expected = family_rows(family, &record.result);
            let file = pass_file(out, family, record.forward_pass);
            if file.exists() {
                assert_eq!(row_count(&file), expected, "{}: row count", file.display());
            } else {
                assert_eq!(expected, 0, "{}: file is missing", file.display());
            }
        }
    }
}

fn assert_writer_fidelity(out: &Path, records: &[ForwardPassRecord], expected_passes: usize) {
    assert_eq!(records.len(), expected_passes, "teed record count");
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            record.iteration,
            u64::from(EXPORTED_ITERATION),
            "record {index}: iteration"
        );
        assert_eq!(
            record.forward_pass,
            u32::try_from(index).unwrap(),
            "forward passes are 0..{expected_passes}"
        );
        assert_eq!(
            record.draws.len(),
            record.result.stages.len(),
            "record {index}: one draw per stage"
        );
    }
    assert_summary(out, records);
    assert_paths(out, records);
    assert_family_values(out, records);
    assert_family_row_counts(out, records);
}

#[test]
fn sampled_export_rows_decode_to_the_kernel_records() {
    let (out, records) = run_teed(Path::new(FOUR_REE), TrainingSelection::sampled(2));

    assert_writer_fidelity(out.path(), &records, 2);
}

#[test]
fn enumerated_export_rows_decode_to_the_kernel_records() {
    let deck = branching_deck(FOUR_REE);
    let (out, records) = run_teed(deck.path(), TrainingSelection::Enumerated {});

    assert_writer_fidelity(out.path(), &records, tree_paths() as usize);
    assert!(
        records.iter().all(|record| record.probability.is_some()),
        "an enumerated pass carries its path probability"
    );
}
