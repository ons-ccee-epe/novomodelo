//! Loading pipeline: validation, resolution, scenario assembly, and
//! `SystemBuilder::build` for a case directory.

use std::path::Path;

use chrono::NaiveDate;
use novomodelo_core::SystemBuilder;

use crate::{
    CaseArtifacts, LoadError, LoadedCase, StageIdResolver,
    extensions::load_tailrace_curves,
    report::{ValidationReport, generate_report},
    resolution::{
        BoundsEntitySlices, BoundsOverrides, PenaltiesEntitySlices, PenaltiesOverrides,
        resolve_bounds, resolve_bus_deficit, resolve_generic_constraint_bounds,
        resolve_hydro_unit_group_bounds, resolve_load_factors, resolve_ncs_bounds,
        resolve_ncs_factors, resolve_penalties,
    },
    scenarios::assembly::{assemble_inflow_models, assemble_load_models},
    scenarios::residual_derivation::{populate_derived_residual_ratios, resolve_stage_seasons},
    stages::normalize_out_edge_probabilities,
    validation::{
        ValidationContext,
        dimensional::validate_dimensional_consistency,
        productivity_resolution::validate_productivity_resolution,
        referential::validate_referential_integrity,
        scalar_parameters::validate_scalar_parameters,
        schema::validate_schema,
        semantic::{validate_semantic_hydro_thermal, validate_semantic_stages_penalties_scenarios},
        structural::{InputFile, validate_structure},
    },
};

/// The canonical pipeline: returns the validated [`System`](novomodelo_core::System) in a
/// [`LoadedCase`] bundle with the [`CaseArtifacts`] rows and the [`ValidationReport`].
///
/// # Errors
///
/// - [`LoadError::IoError`] / [`LoadError::ParseError`] — file read or JSON/Parquet
///   parse failure.
/// - [`LoadError::ConstraintError`] — collected validation errors or
///   `SystemBuilder::build` rejection.
/// - [`LoadError::SchemaError`] — AR coefficient count mismatch in scenario assembly.
// Rationale: a single linear cascade where each stage's output feeds the next; splitting at layer
// boundaries would scatter the global ordering guarantee across call sites.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_pipeline_with_artifacts(
    path: &Path,
) -> Result<(LoadedCase, ValidationReport), LoadError> {
    let mut ctx = ValidationContext::new();

    let manifest = validate_structure(path, &mut ctx);

    let Some(mut data) = validate_schema(path, &manifest, &mut ctx) else {
        return ctx.into_result().and(Err(LoadError::ConstraintError {
            description: "schema validation failed but no errors were collected".to_string(),
        }));
    };

    validate_referential_integrity(&data, &mut ctx);
    validate_dimensional_consistency(&data, &mut ctx);
    validate_semantic_hydro_thermal(&data, &mut ctx);
    validate_semantic_stages_penalties_scenarios(&data, &mut ctx);

    validate_productivity_resolution(&data, &mut ctx);
    // Pre-study stages have negative IDs; this study-stage count must match what
    // `build_resolved_parameters` consumes downstream.
    let study_stages: Vec<_> = data.stages.stages.iter().filter(|s| s.id >= 0).collect();
    let n_stages = study_stages.len();
    validate_scalar_parameters(
        &data.scalar_parameters,
        &data.hydros,
        &data.loads,
        &data.buses,
        n_stages,
        &mut ctx,
    );

    let report = generate_report(&ctx);
    ctx.into_result()?;

    // Normalize once here — after the semantic prob-sum gate and before the graph
    // reaches any bound; ahead of validation a grossly-wrong vector would normalize
    // silently instead of being rejected.
    normalize_out_edge_probabilities(&mut data.stages.policy_graph, &path.join("stages.json"))?;

    // Every resolver below indexes its output table by position in these slices
    // (`entity_idx`), which must already equal the position `SystemBuilder::build`'s
    // `sort_canonical` assigns; sorting only after validation keeps validation's
    // error order on the parsed (id) order, unaffected by this resort.
    sort_into_canonical_order(&mut data.buses, |b| b.operational_start_date, |b| b.id.0);
    sort_into_canonical_order(&mut data.lines, |l| l.operational_start_date, |l| l.id.0);
    sort_into_canonical_order(&mut data.hydros, |h| h.operational_start_date, |h| h.id.0);
    sort_into_canonical_order(&mut data.thermals, |t| t.operational_start_date, |t| t.id.0);
    sort_into_canonical_order(
        &mut data.pumping_stations,
        |p| p.operational_start_date,
        |p| p.id.0,
    );
    sort_into_canonical_order(
        &mut data.energy_contracts,
        |c| c.operational_start_date,
        |c| c.id.0,
    );
    sort_into_canonical_order(
        &mut data.non_controllable_sources,
        |n| n.operational_start_date,
        |n| n.id.0,
    );

    let study_stage_ids: Vec<i32> = study_stages.iter().map(|s| s.id).collect();
    let stage_resolver = StageIdResolver::from_study_stage_ids(&study_stage_ids);
    let stage_index = stage_resolver.index_map();

    let mut penalties = resolve_penalties(
        &PenaltiesEntitySlices {
            hydros: &data.hydros,
            buses: &data.buses,
            lines: &data.lines,
            ncs_sources: &data.non_controllable_sources,
        },
        n_stages,
        stage_index,
        &PenaltiesOverrides {
            hydro: &data.penalty_overrides_hydro,
            bus: &data.penalty_overrides_bus,
            line: &data.penalty_overrides_line,
            ncs: &data.penalty_overrides_ncs,
        },
    );

    let blocks_per_stage: Vec<usize> = study_stages.iter().map(|s| s.blocks.len()).collect();
    let mut bounds = resolve_bounds(
        &BoundsEntitySlices {
            hydros: &data.hydros,
            thermals: &data.thermals,
            lines: &data.lines,
            pumping_stations: &data.pumping_stations,
            contracts: &data.energy_contracts,
        },
        n_stages,
        stage_index,
        &BoundsOverrides {
            hydro: &data.hydro_bounds,
            thermal: &data.thermal_bounds,
            line: &data.line_bounds,
            pumping: &data.pumping_bounds,
            contract: &data.contract_bounds,
        },
        &blocks_per_stage,
    );
    bounds.set_group_overlay(resolve_hydro_unit_group_bounds(
        &data.hydros,
        n_stages,
        stage_index,
        &data.hydro_unit_group_bounds,
        &blocks_per_stage,
    ));
    penalties.set_bus_deficit_depths(resolve_bus_deficit(
        &data.buses,
        n_stages,
        stage_index,
        &data.penalty_overrides_bus_deficit,
        &blocks_per_stage,
    ));

    let resolved_generic_bounds = resolve_generic_constraint_bounds(
        &data.generic_constraints,
        &data.generic_constraint_bounds,
    );

    let resolved_load_factors =
        resolve_load_factors(&data.load_factors, &data.loads, &data.stages.stages);

    let resolved_ncs_bounds = resolve_ncs_bounds(
        &data.ncs_bounds,
        &data.non_controllable_sources,
        n_stages,
        stage_index,
    );

    let resolved_ncs_factors = resolve_ncs_factors(
        &data.non_controllable_factors,
        &data.non_controllable_sources,
        &data.stages.stages,
    );

    let inflow_ar_coefficients = data.inflow_ar_coefficients.clone();
    let mut inflow_models = assemble_inflow_models(
        data.inflow_seasonal_stats,
        data.inflow_ar_coefficients,
        data.inflow_annual_components,
    )?;
    let (stage_to_season, n_seasons) = resolve_stage_seasons(
        &data.stages.stages,
        data.stages.policy_graph.season_map.as_ref(),
    );
    populate_derived_residual_ratios(&mut inflow_models, &stage_to_season, n_seasons)?;
    let load_models = assemble_load_models(data.load_seasonal_stats);

    // Without tailrace curves the fit collapses to the constant entity tailrace,
    // which zeroes γ_S and emits sub-ULP LP coefficients.
    let tailrace_curves = if manifest.present(InputFile::SystemTailraceCurvesParquet) {
        let tailrace_path = path.join("system").join("tailrace_curves.parquet");
        load_tailrace_curves(Some(tailrace_path.as_path()))?
    } else {
        Vec::new()
    };

    let artifacts = CaseArtifacts {
        file_manifest: manifest,
        hydro_geometry: data.hydro_geometry,
        production_models: data.production_models,
        plane_reduction: data.plane_reduction,
        hydro_energy_productivity: data.hydro_energy_productivity_rows,
        fpha_hyperplanes: data.fpha_hyperplanes,
        scalar_parameters: data.scalar_parameters,
        generic_scenario: data.generic_scenario,
        tailrace_curves,
        inflow_ar_coefficients,
    };

    let system = SystemBuilder::new()
        .buses(data.buses)
        .loads(data.loads)
        .lines(data.lines)
        .hydros(data.hydros)
        .thermals(data.thermals)
        .pumping_stations(data.pumping_stations)
        .contracts(data.energy_contracts)
        .non_controllable_sources(data.non_controllable_sources)
        .stages(data.stages.stages)
        .policy_graph(data.stages.policy_graph)
        .penalties(penalties)
        .bounds(bounds)
        .resolved_generic_bounds(resolved_generic_bounds)
        .resolved_load_factors(resolved_load_factors)
        .resolved_ncs_bounds(resolved_ncs_bounds)
        .resolved_ncs_factors(resolved_ncs_factors)
        .inflow_models(inflow_models)
        .load_models(load_models)
        .load_series(data.load_series)
        .ncs_models(data.ncs_models)
        .correlation(data.correlation.unwrap_or_default())
        .initial_conditions(data.initial_conditions)
        .generic_constraints(data.generic_constraints)
        .inflow_history(data.inflow_history)
        .external_scenarios(data.external_scenarios)
        .external_load_scenarios(data.external_load_scenarios)
        .external_ncs_scenarios(data.external_ncs_scenarios)
        .post_study_stages(data.post_study_stages)
        .build()
        .map_err(|errs| LoadError::ConstraintError {
            description: errs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        })?;

    Ok((LoadedCase { system, artifacts }, report))
}

/// Sorts `entities` into the order
/// [`SystemBuilder::build`](novomodelo_core::SystemBuilder::build) establishes —
/// not `(id, date)` or `id` alone — so a resolver's `entity_idx` matches the
/// position `System` will expose it at.
fn sort_into_canonical_order<T>(
    entities: &mut [T],
    date: impl Fn(&T) -> NaiveDate,
    id: impl Fn(&T) -> i32,
) {
    entities.sort_by_key(|e| (date(e), id(e)));
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use novomodelo_core::{EntityId, Load, LoadSeriesRow};
    use tempfile::TempDir;

    use crate::load_case;
    use crate::scenarios::load_block_factors::fixtures::make_load_block_factors_batch;
    use crate::test_support::{
        make_load_series_batch, make_minimal_case, write_file, write_parquet_at,
    };

    #[test]
    fn declared_loads_file_supplies_the_system_loads() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        write_file(
            dir.path(),
            "system/loads.json",
            r#"{ "loads": [
              { "id": 7, "name": "Industrial", "bus_id": 1 },
              { "id": 3, "name": "Residential", "bus_id": 1 }
            ] }"#,
        );
        write_parquet_at(
            dir.path(),
            "system/load_series.parquet",
            &make_load_series_batch(&[7, 3], &[0, 0], &[42.5, 18.25]),
        );
        let system = load_case(dir.path()).unwrap();

        assert_eq!(
            system.loads(),
            &[
                Load {
                    id: EntityId(3),
                    name: "Residential".to_string(),
                    bus_id: EntityId(1),
                },
                Load {
                    id: EntityId(7),
                    name: "Industrial".to_string(),
                    bus_id: EntityId(1),
                },
            ]
        );
    }

    #[test]
    fn load_series_file_supplies_the_system_load_series() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        write_file(
            dir.path(),
            "system/loads.json",
            r#"{ "loads": [
              { "id": 7, "name": "Industrial", "bus_id": 1 },
              { "id": 3, "name": "Residential", "bus_id": 1 }
            ] }"#,
        );
        write_parquet_at(
            dir.path(),
            "system/load_series.parquet",
            &make_load_series_batch(&[7, 3], &[0, 0], &[42.5, 18.25]),
        );
        let system = load_case(dir.path()).unwrap();

        assert_eq!(
            system.load_series(),
            &[
                LoadSeriesRow {
                    load_id: EntityId(3),
                    stage_id: 0,
                    value_mw: 18.25,
                },
                LoadSeriesRow {
                    load_id: EntityId(7),
                    stage_id: 0,
                    value_mw: 42.5,
                },
            ]
        );
    }

    #[test]
    fn load_factor_table_follows_the_canonical_load_order_not_the_bus_order() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        write_file(
            dir.path(),
            "system/buses.json",
            r#"{ "buses": [
              { "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" },
              { "id": 2, "name": "BUS_2", "operational_start_date": "2024-01-01" }
            ] }"#,
        );
        write_file(
            dir.path(),
            "system/loads.json",
            r#"{ "loads": [
              { "id": 7, "name": "Industrial", "bus_id": 1 },
              { "id": 3, "name": "Residential", "bus_id": 2 }
            ] }"#,
        );
        write_parquet_at(
            dir.path(),
            "system/load_series.parquet",
            &make_load_series_batch(&[7, 3], &[0, 0], &[42.5, 18.25]),
        );
        write_parquet_at(
            dir.path(),
            "system/load_block_factors.parquet",
            &make_load_block_factors_batch(&[7, 3], &[0, 0], &[0, 0], &[0.5, 1.25]),
        );
        let system = load_case(dir.path()).unwrap();

        let load_ids: Vec<i32> = system.loads().iter().map(|l| l.id.0).collect();
        assert_eq!(load_ids, [3, 7]);
        let factors = system.resolved_load_factors();
        assert!((factors.factor(0, 0, 0) - 1.25).abs() < f64::EPSILON);
        assert!((factors.factor(1, 0, 0) - 0.5).abs() < f64::EPSILON);
    }

    /// The load that only the external scenarios carry is the one the deck
    /// declares in `system/loads.json`, at the bus that shares its id.
    #[test]
    fn external_only_load_is_declared_in_loads_json() {
        let deck = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/deterministic/d56-external-authoritative");
        let system = load_case(&deck).unwrap();

        let external_loads: BTreeSet<i32> = system
            .external_load_scenarios()
            .iter()
            .map(|row| row.load_id.0)
            .collect();

        assert!(system.load_models().is_empty());
        assert_eq!(external_loads, BTreeSet::from([1]));
        assert_eq!(
            system.loads(),
            [Load {
                id: EntityId(1),
                name: "B1".to_string(),
                bus_id: EntityId(1),
            }]
        );
    }
}
