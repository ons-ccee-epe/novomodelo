//! Layer 4 — Dimensional consistency validation.
//!
//! Verifies that every entity which requires companion data actually has it,
//! and that companion data arrays have the expected dimensions. Coverage checks
//! are only performed when the optional data is present (non-empty `Vec` or
//! `Some`).
//!
//! The primary entry point is `validate_dimensional_consistency`. Its rules are the
//! `dimensional.*` entries of [`RULES`](super::rules::RULES).

use std::collections::{HashMap, HashSet};
use std::fmt;

use novomodelo_core::entities::HydroGenerationModel;
use novomodelo_core::{EntityId, EntityLabel, Hydro, hydro_label};

use super::rules::ValidationRule;
use super::{ValidationContext, referential::EntityLocator, rules, schema::ParsedData};
use crate::extensions::ProductionModelConfig;

// ── DimensionalDiagnostic ─────────────────────────────────────────────────────

/// A finding of the dimensional layer; the variants carry the values its message is
/// built from, and the `Display` text is the English rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum DimensionalDiagnostic {
    /// A hydro has no inflow seasonal stats row for a study stage.
    InflowStatsMissing {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id.
        stage_id: i32,
    },
    /// A bus has no load seasonal stats row for a study stage.
    LoadStatsMissing {
        /// The bus.
        bus: EntityLabel,
        /// Stage id.
        stage_id: i32,
    },
    /// A correlation matrix has a row count different from its entity count.
    CorrelationRowCountMismatch {
        /// Group name.
        group: String,
        /// Profile name.
        profile: String,
        /// Number of matrix rows.
        rows: usize,
        /// Number of entities in the group.
        entities: usize,
    },
    /// A correlation matrix row has a column count different from the entity count.
    CorrelationRowLengthMismatch {
        /// Group name.
        group: String,
        /// Profile name.
        profile: String,
        /// Zero-based row index.
        row: usize,
        /// Number of columns in the row.
        columns: usize,
        /// Number of entities in the group.
        entities: usize,
    },
    /// The correlation schedule names a profile that is not declared.
    CorrelationProfileUnknown {
        /// The scheduled profile name.
        profile: String,
    },
    /// A hydro using the FPHA production model has no hyperplanes.
    FphaHyperplanesMissing {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A hydro using the FPHA production model has no geometry rows.
    GeometryRowsMissing {
        /// The hydro.
        hydro: EntityLabel,
    },
}

impl DimensionalDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::InflowStatsMissing { .. } => &rules::DIMENSIONAL_INFLOW_STATS_COVERAGE,
            Self::LoadStatsMissing { .. } => &rules::DIMENSIONAL_LOAD_STATS_COVERAGE,
            Self::CorrelationRowCountMismatch { .. } => &rules::DIMENSIONAL_CORRELATION_ROW_COUNT,
            Self::CorrelationRowLengthMismatch { .. } => &rules::DIMENSIONAL_CORRELATION_ROW_LENGTH,
            Self::CorrelationProfileUnknown { .. } => &rules::DIMENSIONAL_CORRELATION_PROFILE,
            Self::FphaHyperplanesMissing { .. } => &rules::DIMENSIONAL_FPHA_HYPERPLANES,
            Self::GeometryRowsMissing { .. } => &rules::DIMENSIONAL_GEOMETRY_ROWS,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "InflowStatsMissing",
                Self::InflowStatsMissing {
                    hydro: EntityLabel::hydro("ITAIPU", EntityId(2)),
                    stage_id: 1,
                },
            ),
            (
                "LoadStatsMissing",
                Self::LoadStatsMissing {
                    bus: EntityLabel::bus("SUDESTE", EntityId(4)),
                    stage_id: 1,
                },
            ),
            (
                "CorrelationRowCountMismatch",
                Self::CorrelationRowCountMismatch {
                    group: "Southeast".to_owned(),
                    profile: "wet".to_owned(),
                    rows: 2,
                    entities: 3,
                },
            ),
            (
                "CorrelationRowLengthMismatch",
                Self::CorrelationRowLengthMismatch {
                    group: "Southeast".to_owned(),
                    profile: "wet".to_owned(),
                    row: 1,
                    columns: 2,
                    entities: 3,
                },
            ),
            (
                "CorrelationProfileUnknown",
                Self::CorrelationProfileUnknown {
                    profile: "dry".to_owned(),
                },
            ),
            (
                "FphaHyperplanesMissing",
                Self::FphaHyperplanesMissing {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(2)),
                },
            ),
            (
                "GeometryRowsMissing",
                Self::GeometryRowsMissing {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(2)),
                },
            ),
        ]
    }
}

impl fmt::Display for DimensionalDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InflowStatsMissing { hydro, stage_id } => write!(
                f,
                "{hydro} missing inflow seasonal stats for stage {stage_id}"
            ),
            Self::LoadStatsMissing { bus, stage_id } => {
                write!(f, "{bus} missing load seasonal stats for stage {stage_id}")
            }
            Self::CorrelationRowCountMismatch {
                group,
                profile,
                rows,
                entities,
            } => write!(
                f,
                "Correlation group '{group}' in profile '{profile}': matrix has {rows} rows but {entities} entities"
            ),
            Self::CorrelationRowLengthMismatch {
                group,
                profile,
                row,
                columns,
                entities,
            } => write!(
                f,
                "Correlation group '{group}' in profile '{profile}': matrix row {row} has {columns} columns but {entities} entities"
            ),
            Self::CorrelationProfileUnknown { profile } => write!(
                f,
                "Correlation schedule references profile '{profile}' which does not exist in profiles"
            ),
            Self::FphaHyperplanesMissing { hydro } => write!(
                f,
                "{hydro} is configured with FPHA model but has no FPHA hyperplanes"
            ),
            Self::GeometryRowsMissing { hydro } => write!(
                f,
                "{hydro} uses the fpha production model but has no hydro geometry rows (minimum 1 required)"
            ),
        }
    }
}

// ── validate_dimensional_consistency ─────────────────────────────────────────

/// Performs Layer 4 dimensional consistency validation on the parsed data.
///
/// Every coverage rule runs unconditionally — earlier failures do not
/// short-circuit later rules. A rule whose optional data is absent (empty `Vec`
/// or `None`) is silently skipped. Each failure adds one
/// `ErrorKind::DimensionMismatch` entry to `ctx`; the function is infallible.
// Rationale: all rules share one pass over the same parsed data and must run
// unconditionally so the caller receives a complete diagnostic set; one function per
// rule would force separate traversals or an intermediary structure with no benefit.
#[allow(clippy::too_many_lines)]
pub(crate) fn validate_dimensional_consistency(data: &ParsedData, ctx: &mut ValidationContext) {
    let study_stage_ids: Vec<i32> = data
        .stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| s.id)
        .collect();

    if !data.inflow_seasonal_stats.is_empty() {
        let inflow_pairs: HashSet<(i32, i32)> = data
            .inflow_seasonal_stats
            .iter()
            .map(|row| (row.hydro_id.0, row.stage_id))
            .collect();

        for hydro in &data.hydros {
            // A filling hydro's own inflow fills its reservoir before its entry.
            let first_covered = hydro
                .filling
                .as_ref()
                .map_or(hydro.entry_stage_id, |filling| Some(filling.start_stage_id));
            for &stage_id in &study_stage_ids {
                if let Some(first) = first_covered
                    && stage_id < first
                {
                    continue;
                }
                if let Some(exit) = hydro.exit_stage_id
                    && stage_id >= exit
                {
                    continue;
                }

                if !inflow_pairs.contains(&(hydro.id.0, stage_id)) {
                    ctx.record_at(
                        "scenarios/inflow_seasonal_stats.parquet",
                        EntityLocator::Labelled {
                            label: hydro.label(),
                        },
                        DimensionalDiagnostic::InflowStatsMissing {
                            hydro: hydro.label(),
                            stage_id,
                        },
                    );
                }
            }
        }
    }

    if !data.load_seasonal_stats.is_empty() {
        let load_pairs: HashSet<(i32, i32)> = data
            .load_seasonal_stats
            .iter()
            .map(|row| (row.bus_id.0, row.stage_id))
            .collect();

        for bus in &data.buses {
            for &stage_id in &study_stage_ids {
                if !load_pairs.contains(&(bus.id.0, stage_id)) {
                    ctx.record_at(
                        "scenarios/load_seasonal_stats.parquet",
                        EntityLocator::Labelled { label: bus.label() },
                        DimensionalDiagnostic::LoadStatsMissing {
                            bus: bus.label(),
                            stage_id,
                        },
                    );
                }
            }
        }
    }

    if let Some(correlation) = &data.correlation {
        for (profile_name, profile) in &correlation.profiles {
            for group in &profile.groups {
                let n_entities = group.entities.len();
                let n_rows = group.matrix.len();

                if n_rows != n_entities {
                    ctx.record_at(
                        "scenarios/correlation.json",
                        EntityLocator::CorrelationProfileGroup {
                            group: group.name.clone(),
                            profile: profile_name.clone(),
                        },
                        DimensionalDiagnostic::CorrelationRowCountMismatch {
                            group: group.name.clone(),
                            profile: profile_name.clone(),
                            rows: n_rows,
                            entities: n_entities,
                        },
                    );
                    continue;
                }

                for (i, row) in group.matrix.iter().enumerate() {
                    if row.len() != n_entities {
                        ctx.record_at(
                            "scenarios/correlation.json",
                            EntityLocator::CorrelationProfileGroup {
                                group: group.name.clone(),
                                profile: profile_name.clone(),
                            },
                            DimensionalDiagnostic::CorrelationRowLengthMismatch {
                                group: group.name.clone(),
                                profile: profile_name.clone(),
                                row: i,
                                columns: row.len(),
                                entities: n_entities,
                            },
                        );
                    }
                }
            }
        }

        for entry in &correlation.schedule {
            if !correlation.profiles.contains_key(&entry.profile_name) {
                ctx.record(
                    "scenarios/correlation.json",
                    Some(format!("schedule stage_id={}", entry.stage_id)),
                    DimensionalDiagnostic::CorrelationProfileUnknown {
                        profile: entry.profile_name.clone(),
                    },
                );
            }
        }
    }

    if !data.fpha_hyperplanes.is_empty() {
        let hydros_with_hyperplanes: HashSet<i32> = data
            .fpha_hyperplanes
            .iter()
            .map(|row| row.hydro_id.0)
            .collect();

        let fpha_hydro_ids = collect_fpha_hydro_ids(&data.hydros, &data.production_models);
        let capacity_less: HashSet<i32> = data
            .hydros
            .iter()
            .filter(|h| !h.has_turbine_capacity())
            .map(|h| h.id.0)
            .collect();

        for &hydro_id in &fpha_hydro_ids {
            if capacity_less.contains(&hydro_id) {
                continue;
            }
            if !hydros_with_hyperplanes.contains(&hydro_id) {
                let label = hydro_label(&data.hydros, EntityId(hydro_id));
                ctx.record_at(
                    "system/fpha_hyperplanes.parquet",
                    EntityLocator::Labelled {
                        label: label.clone(),
                    },
                    DimensionalDiagnostic::FphaHyperplanesMissing { hydro: label },
                );
            }
        }
    }

    if !data.hydro_geometry.is_empty() {
        let mut geometry_row_counts: HashMap<i32, usize> = HashMap::new();
        for row in &data.hydro_geometry {
            *geometry_row_counts.entry(row.hydro_id.0).or_insert(0) += 1;
        }

        let fpha_hydro_ids = collect_fpha_hydro_ids(&data.hydros, &data.production_models);

        for &hydro_id in &fpha_hydro_ids {
            if !geometry_row_counts.contains_key(&hydro_id) {
                let label = hydro_label(&data.hydros, EntityId(hydro_id));
                ctx.record_at(
                    "system/hydro_geometry.parquet",
                    EntityLocator::Labelled {
                        label: label.clone(),
                    },
                    DimensionalDiagnostic::GeometryRowsMissing { hydro: label },
                );
            }
        }
    }
}

// ── Private helpers ───────────────────────────────────────────────────────────

fn collect_fpha_hydro_ids(
    hydros: &[Hydro],
    production_models: &[ProductionModelConfig],
) -> HashSet<i32> {
    let mut ids = HashSet::new();

    for hydro in hydros {
        if matches!(hydro.generation_model, HydroGenerationModel::Fpha) {
            ids.insert(hydro.id.0);
        }
    }

    for config in production_models {
        if config.uses_fpha() {
            ids.insert(config.hydro_id.0);
        }
    }

    ids
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::cast_sign_loss,
    clippy::uninlined_format_args
)]
mod tests {
    use std::collections::BTreeMap;

    use novomodelo_core::{
        EntityId, FillingConfig, HorizonGraph,
        entities::{Bus, HydroGenerationModel},
        scenario::{
            CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile,
            CorrelationScheduleEntry,
        },
        temporal::Stage,
    };

    use crate::{
        extensions::{FphaHyperplaneRow, HydroGeometryRow},
        scenarios::{InflowSeasonalStatsRow, LoadSeasonalStatsRow},
        test_support::make_bus_with_deficit,
        validation::{ErrorKind, ValidationContext},
    };

    use super::*;

    fn make_hydro(
        id: i32,
        generation_model: HydroGenerationModel,
        entry_stage_id: Option<i32>,
        exit_stage_id: Option<i32>,
    ) -> Hydro {
        let mut hydro = crate::test_support::make_hydro(id, None);
        hydro.entry_stage_id = entry_stage_id;
        hydro.exit_stage_id = exit_stage_id;
        hydro.generation_model = generation_model;
        hydro.max_turbined_m3s = 100.0;
        hydro.max_generation_mw = 500.0;
        hydro
    }

    fn make_bus(id: i32) -> Bus {
        let mut bus = make_bus_with_deficit(id, 0.0);
        bus.deficit_segments = Vec::new();
        bus.excess_cost = 0.0;
        bus
    }

    fn make_stage(id: i32) -> Stage {
        let mut stage = crate::test_support::make_stage(id);
        stage.index = id as usize;
        stage.blocks[0].name = "FLAT".to_string();
        stage.blocks[0].duration_hours = 744.0;
        stage.scenario_config.branching_factor = 50;
        stage
    }

    fn make_pre_study_stage(id: i32) -> Stage {
        // Pre-study stages have negative IDs.
        let mut stage = crate::test_support::make_stage(id);
        stage.start_date = chrono::NaiveDate::from_ymd_opt(2023, 12, 1).unwrap();
        stage.end_date = chrono::NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
        stage.blocks = Vec::new();
        stage.state_config.storage = false;
        stage
    }

    fn inflow_stats_row(hydro_id: i32, stage_id: i32) -> InflowSeasonalStatsRow {
        InflowSeasonalStatsRow {
            hydro_id: EntityId(hydro_id),
            stage_id,
            mean_m3s: 100.0,
            std_m3s: 10.0,
        }
    }

    fn load_stats_row(bus_id: i32, stage_id: i32) -> LoadSeasonalStatsRow {
        LoadSeasonalStatsRow {
            bus_id: EntityId(bus_id),
            stage_id,
            mean_mw: 500.0,
            std_mw: 50.0,
        }
    }

    fn fpha_row(hydro_id: i32) -> FphaHyperplaneRow {
        FphaHyperplaneRow {
            hydro_id: EntityId(hydro_id),
            stage_id: None,
            plane_id: 0,
            gamma_0: 100.0,
            gamma_v: 0.001,
            gamma_q: 0.9,
            gamma_s: -0.01,
            kappa: 1.0,
            valid_v_min_hm3: None,
            valid_v_max_hm3: None,
            valid_q_max_m3s: None,
        }
    }

    fn geometry_row(hydro_id: i32, volume: f64) -> HydroGeometryRow {
        HydroGeometryRow {
            hydro_id: EntityId(hydro_id),
            volume_hm3: volume,
            height_m: volume * 0.1,
            area_km2: volume * 0.001,
        }
    }

    fn make_correlation_model(
        groups: Vec<CorrelationGroup>,
        schedule: Vec<CorrelationScheduleEntry>,
    ) -> CorrelationModel {
        let mut profiles = BTreeMap::new();
        profiles.insert("default".to_string(), CorrelationProfile { groups });
        CorrelationModel {
            method: "spectral".to_string(),
            profiles,
            schedule,
        }
    }

    fn stages() -> crate::stages::StagesData {
        crate::stages::StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: crate::stages::PostStudyCalendars::default(),
            stages: vec![make_stage(0), make_stage(1)],
            policy_graph: HorizonGraph::default(),
        }
    }

    // ── Valid coverage — no errors ────────────────────────────────────────────

    /// Given ParsedData where every hydro has InflowModel entries for every
    /// study stage and all other coverage rules are satisfied,
    /// `validate_dimensional_consistency` produces no errors.
    #[test]
    fn test_valid_coverage_no_errors() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        // 2 hydros, 2 study stages — all 4 (hydro, stage) pairs present.
        data.hydros = vec![
            make_hydro(1, HydroGenerationModel::ConstantProductivity, None, None),
            make_hydro(2, HydroGenerationModel::ConstantProductivity, None, None),
        ];
        data.inflow_seasonal_stats = vec![
            inflow_stats_row(1, 0),
            inflow_stats_row(1, 1),
            inflow_stats_row(2, 0),
            inflow_stats_row(2, 1),
        ];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors for valid coverage, got: {:?}",
            ctx.errors()
        );
    }

    // ── Missing inflow stats for one hydro at one stage → 1 error ─────────────

    /// Given ParsedData with 3 hydros and 2 study stages where hydro id=2 is
    /// missing inflow stats for stage id=1, exactly 1 DimensionMismatch error
    /// is produced with message naming hydro 2 and "stage 1".
    #[test]
    fn test_missing_inflow_stats_one_hydro_one_stage() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        data.hydros = vec![
            make_hydro(1, HydroGenerationModel::ConstantProductivity, None, None),
            make_hydro(2, HydroGenerationModel::ConstantProductivity, None, None),
            make_hydro(3, HydroGenerationModel::ConstantProductivity, None, None),
        ];
        data.hydros[1].name = "ITAIPU".to_string();

        data.inflow_seasonal_stats = vec![
            inflow_stats_row(1, 0),
            inflow_stats_row(1, 1),
            inflow_stats_row(2, 0), // stage 1 missing for hydro 2
            inflow_stats_row(3, 0),
            inflow_stats_row(3, 1),
        ];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "expected exactly 1 error, got {}: {:?}",
            errors.len(),
            errors
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains(r#"Hydro "ITAIPU" (id=2)"#),
            "error message should name hydro 2, got: {}",
            errors[0].message()
        );
        assert!(
            errors[0].message().contains("stage 1"),
            "error message should contain 'stage 1', got: {}",
            errors[0].message()
        );
    }

    // ── Correlation matrix row count mismatch → 1 error ───────────────────────

    /// Given a ParsedData where a CorrelationGroup named "Southeast" has
    /// 3 entities but a 2x2 matrix, one DimensionMismatch error is produced
    /// with message containing "Southeast" and "3 entities".
    #[test]
    fn test_correlation_matrix_row_count_mismatch() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        let group = CorrelationGroup {
            name: "Southeast".to_string(),
            entities: vec![
                CorrelationEntity {
                    entity_type: "inflow".to_string(),
                    id: EntityId(1),
                },
                CorrelationEntity {
                    entity_type: "inflow".to_string(),
                    id: EntityId(2),
                },
                CorrelationEntity {
                    entity_type: "inflow".to_string(),
                    id: EntityId(3),
                },
            ],
            // Only 2 rows — mismatch: entities.len() == 3 but matrix.len() == 2.
            matrix: vec![vec![1.0, 0.8], vec![0.8, 1.0]],
        };

        data.correlation = Some(make_correlation_model(vec![group], vec![]));

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert!(
            !errors.is_empty(),
            "expected at least 1 error for row count mismatch"
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains("Southeast"),
            "error should mention group name 'Southeast', got: {}",
            errors[0].message()
        );
        assert!(
            errors[0].message().contains("3 entities"),
            "error should mention '3 entities', got: {}",
            errors[0].message()
        );
    }

    // ── Correlation matrix non-square → 1 error ───────────────────────────────

    /// Given a CorrelationGroup with 2 entities but one row has only 1 column,
    /// one DimensionMismatch error is produced.
    #[test]
    fn test_correlation_matrix_non_square_row() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        let group = CorrelationGroup {
            name: "North".to_string(),
            entities: vec![
                CorrelationEntity {
                    entity_type: "inflow".to_string(),
                    id: EntityId(1),
                },
                CorrelationEntity {
                    entity_type: "inflow".to_string(),
                    id: EntityId(2),
                },
            ],
            // 2 rows, but row 1 has only 1 column → non-square.
            matrix: vec![vec![1.0, 0.5], vec![0.5]],
        };

        data.correlation = Some(make_correlation_model(vec![group], vec![]));

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "expected exactly 1 column mismatch error, got: {:?}",
            errors
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains("North"),
            "error should mention group name 'North', got: {}",
            errors[0].message()
        );
    }

    // ── Empty optional data — no false positives ──────────────────────────────

    /// Given ParsedData with empty inflow_seasonal_stats, empty
    /// load_seasonal_stats, and empty fpha_hyperplanes, no DimensionMismatch
    /// errors are produced.
    #[test]
    fn test_empty_optional_data_no_false_positives() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        data.hydros = vec![make_hydro(1, HydroGenerationModel::Fpha, None, None)];
        data.buses = vec![make_bus(1)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors for empty optional data, got: {:?}",
            ctx.errors()
        );
    }

    // ── FPHA hydro missing hyperplane rows → 1 error ─────────────────────────

    /// Given a ParsedData where a hydro uses HydroGenerationModel::Fpha but
    /// fpha_hyperplanes has no rows for that hydro, one DimensionMismatch error
    /// is produced mentioning the hydro ID and "FPHA hyperplanes".
    #[test]
    fn test_fpha_hydro_missing_hyperplane_rows() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        data.hydros = vec![
            make_hydro(1, HydroGenerationModel::Fpha, None, None),
            make_hydro(2, HydroGenerationModel::ConstantProductivity, None, None),
        ];
        data.hydros[0].name = "FURNAS".to_string();

        data.fpha_hyperplanes = vec![fpha_row(2)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1) is configured with FPHA model but has no FPHA hyperplanes"#,
        );

        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "expected exactly 1 error for missing FPHA hyperplanes, got: {:?}",
            errors
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains('1'),
            "error should mention hydro ID 1, got: {}",
            errors[0].message()
        );
        assert!(
            errors[0]
                .message()
                .to_lowercase()
                .contains("fpha hyperplanes"),
            "error should mention 'FPHA hyperplanes', got: {}",
            errors[0].message()
        );
    }

    #[test]
    fn zero_capacity_fpha_hydro_needs_no_hyperplane_rows() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        let mut capacity_less = make_hydro(1, HydroGenerationModel::Fpha, None, None);
        capacity_less.max_turbined_m3s = 0.0;
        let mut with_capacity = make_hydro(2, HydroGenerationModel::Fpha, None, None);
        with_capacity.name = "ITAIPU".to_string();
        assert!(with_capacity.has_turbine_capacity());
        data.hydros = vec![
            capacity_less,
            with_capacity,
            make_hydro(3, HydroGenerationModel::Fpha, None, None),
        ];

        data.fpha_hyperplanes = vec![fpha_row(3)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "only the plant with turbined-flow and generation capacity needs rows, got: {errors:?}"
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains(r#"Hydro "ITAIPU" (id=2)"#),
            "error should name hydro 2, got: {}",
            errors[0].message()
        );
    }

    /// derived: hydro 1 is exempt because a zero `max_generation_mw` leaves it no turbine capacity.
    #[test]
    fn zero_generation_capacity_fpha_hydro_needs_no_hyperplane_rows() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        let mut capacity_less = make_hydro(1, HydroGenerationModel::Fpha, None, None);
        capacity_less.max_generation_mw = 0.0;
        let mut with_capacity = make_hydro(2, HydroGenerationModel::Fpha, None, None);
        with_capacity.name = "ITAIPU".to_string();
        assert!(with_capacity.has_turbine_capacity());
        data.hydros = vec![
            capacity_less,
            with_capacity,
            make_hydro(3, HydroGenerationModel::Fpha, None, None),
        ];

        data.fpha_hyperplanes = vec![fpha_row(3)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "only the plant with turbined-flow and generation capacity needs rows, got: {errors:?}"
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains(r#"Hydro "ITAIPU" (id=2)"#),
            "error should name hydro 2, got: {}",
            errors[0].message()
        );
    }

    /// derived: hydro 1 is exempt because both declared limits are zero.
    #[test]
    fn fpha_hydro_without_either_limit_needs_no_hyperplane_rows() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        let mut capacity_less = make_hydro(1, HydroGenerationModel::Fpha, None, None);
        capacity_less.max_turbined_m3s = 0.0;
        capacity_less.max_generation_mw = 0.0;
        data.hydros = vec![
            capacity_less,
            make_hydro(3, HydroGenerationModel::Fpha, None, None),
        ];

        data.fpha_hyperplanes = vec![fpha_row(3)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert!(
            errors.is_empty(),
            "a plant with neither limit needs no rows, got: {errors:?}"
        );
    }

    // ── Hydro with entry_stage_id skips earlier stages ───────────────────────

    /// Given a hydro with entry_stage_id=1, inflow stats are only required
    /// for stage 1, not stage 0. Providing only stage 1 produces no errors.
    #[test]
    fn test_hydro_lifecycle_entry_stage_id_skips_earlier_stages() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        data.hydros = vec![make_hydro(
            1,
            HydroGenerationModel::ConstantProductivity,
            Some(1), // enters service at stage 1
            None,
        )];

        data.inflow_seasonal_stats = vec![inflow_stats_row(1, 1)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors when stage 0 is before hydro entry, got: {:?}",
            ctx.errors()
        );
    }

    // ── A filling hydro is covered from its start stage ──────────────────────

    /// Entry 5 is past the two-stage case, and only stage 1 has inflow stats.
    #[test]
    fn test_filling_hydro_inflow_stats_required_from_start_stage() {
        let errors_for = |start: Option<i32>| {
            let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
            let mut hydro =
                make_hydro(1, HydroGenerationModel::ConstantProductivity, Some(5), None);
            hydro.filling = start.map(|start_stage_id| FillingConfig {
                start_stage_id,
                filling_min_rate_m3s: 1.0,
            });
            hydro.name = "FURNAS".to_string();
            data.hydros = vec![hydro];
            data.inflow_seasonal_stats = vec![inflow_stats_row(1, 1)];
            let mut ctx = ValidationContext::new();
            validate_dimensional_consistency(&data, &mut ctx);
            ctx.errors()
                .into_iter()
                .map(|e| e.message().clone())
                .collect::<Vec<_>>()
        };

        let from_stage_0 = errors_for(Some(0));
        assert_eq!(
            from_stage_0.len(),
            1,
            "one missing stage, got: {from_stage_0:?}"
        );
        assert!(
            from_stage_0[0]
                .contains(r#"Hydro "FURNAS" (id=1) missing inflow seasonal stats for stage 0"#),
            "the error names the Filling stage, got: {}",
            from_stage_0[0]
        );
        assert!(
            errors_for(None).is_empty(),
            "no filling: nothing before entry is checked"
        );
        assert!(
            errors_for(Some(1)).is_empty(),
            "stage 0 is before the filling start"
        );
    }

    // ── Hydro with exit_stage_id skips later stages ──────────────────────────

    /// Given a hydro with exit_stage_id=1 (exclusive), inflow stats are
    /// only required for stage 0. Providing only stage 0 produces no errors.
    #[test]
    fn test_hydro_lifecycle_exit_stage_id_skips_later_stages() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        data.hydros = vec![make_hydro(
            1,
            HydroGenerationModel::ConstantProductivity,
            None,
            Some(1), // decommissioned at stage 1 (exclusive)
        )];

        data.inflow_seasonal_stats = vec![inflow_stats_row(1, 0)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors when stage 1 is after hydro exit, got: {:?}",
            ctx.errors()
        );
    }

    // ── Pre-study stages are not checked ──────────────────────────────────────

    /// Pre-study stages (negative IDs) must not appear in the coverage check.
    #[test]
    fn test_pre_study_stages_not_checked() {
        use crate::stages::{PostStudyCalendars, StagesData};
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        // Include one pre-study stage (id = -1) alongside the study stages.
        data.stages = StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: PostStudyCalendars::default(),
            stages: vec![make_pre_study_stage(-1), make_stage(0), make_stage(1)],
            policy_graph: HorizonGraph::default(),
        };

        data.hydros = vec![make_hydro(
            1,
            HydroGenerationModel::ConstantProductivity,
            None,
            None,
        )];

        data.inflow_seasonal_stats = vec![inflow_stats_row(1, 0), inflow_stats_row(1, 1)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "pre-study stages should not require inflow stats, got: {:?}",
            ctx.errors()
        );
    }

    // ── Load stats coverage missing ───────────────────────────────────────────

    /// Given a bus that has no load stats for one stage, exactly 1 error is
    /// produced.
    #[test]
    fn test_load_stats_missing_for_one_stage() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        data.buses = vec![make_bus(1), make_bus(2)];
        data.buses[1].name = "SUDESTE".to_string();

        data.load_seasonal_stats = vec![
            load_stats_row(1, 0),
            load_stats_row(1, 1),
            load_stats_row(2, 0), // stage 1 missing for bus 2
        ];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "expected 1 error for missing load stats, got: {:?}",
            errors
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains(r#"Bus "SUDESTE" (id=2)"#),
            "error should name bus 2, got: {}",
            errors[0].message()
        );
        assert!(
            errors[0].message().contains("stage 1"),
            "error should mention 'stage 1', got: {}",
            errors[0].message()
        );
    }

    // ── Correlation schedule references non-existent profile ──────────────────

    /// A schedule entry referencing a profile name that does not exist in
    /// `profiles` produces one DimensionMismatch error.
    #[test]
    fn test_correlation_schedule_missing_profile() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        data.correlation = Some(make_correlation_model(
            vec![],
            vec![CorrelationScheduleEntry {
                stage_id: 0,
                profile_name: "nonexistent_profile".to_string(),
            }],
        ));

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        let errors = ctx.errors();
        assert!(
            !errors.is_empty(),
            "expected error for missing profile reference"
        );
        assert_eq!(errors[0].kind(), ErrorKind::DimensionMismatch);
        assert!(
            errors[0].message().contains("nonexistent_profile"),
            "error should mention the missing profile name, got: {}",
            errors[0].message()
        );
    }

    /// An FPHA hydro with a SINGLE geometry row is accepted: a run-of-river plant
    /// has one operating volume → a constant forebay → a valid single-volume FPHA
    /// fit.
    #[test]
    fn test_fpha_hydro_single_geometry_row_accepted() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        data.hydros = vec![make_hydro(1, HydroGenerationModel::Fpha, None, None)];
        data.hydro_geometry = vec![geometry_row(1, 100.0)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);

        assert!(
            ctx.errors().is_empty(),
            "a single geometry row must be valid for an FPHA plant, got: {:?}",
            ctx.errors()
        );
    }

    /// An FPHA hydro with ZERO geometry rows (while other plants have geometry) is
    /// still rejected — there is no forebay to evaluate at all.
    #[test]
    fn test_fpha_hydro_zero_geometry_rows_rejected() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);
        data.hydros = vec![
            make_hydro(1, HydroGenerationModel::Fpha, None, None),
            make_hydro(2, HydroGenerationModel::ConstantProductivity, None, None),
        ];
        data.hydros[0].name = "FURNAS".to_string();
        data.hydro_geometry = vec![geometry_row(2, 100.0), geometry_row(2, 200.0)];

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1) uses the fpha production model but has no hydro geometry rows (minimum 1 required)"#,
        );

        assert!(
            ctx.errors().iter().any(|e| {
                e.kind() == ErrorKind::DimensionMismatch
                    && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                    && e.message().contains("minimum 1 required")
            }),
            "FPHA hydro with zero geometry rows must fail with minimum-1, got: {:?}",
            ctx.errors()
        );
    }

    // ── All 7 rules checked independently ────────────────────────────────────

    /// Errors in one rule do not suppress checking of subsequent rules.
    #[test]
    fn test_all_rules_checked_independently() {
        let mut data = crate::test_support::base_parsed_data(stages(), vec![]);

        // Trigger `DIMENSIONAL_INFLOW_STATS_COVERAGE`: hydro 1 missing stage 1.
        data.hydros = vec![make_hydro(
            1,
            HydroGenerationModel::ConstantProductivity,
            None,
            None,
        )];
        data.hydros[0].name = "FURNAS".to_string();
        data.inflow_seasonal_stats = vec![inflow_stats_row(1, 0)]; // missing stage 1

        // Trigger `DIMENSIONAL_LOAD_STATS_COVERAGE`: bus 1 missing stage 1.
        data.buses = vec![make_bus(1)];
        data.buses[0].name = "SUDESTE".to_string();
        data.load_seasonal_stats = vec![load_stats_row(1, 0)]; // missing stage 1

        let mut ctx = ValidationContext::new();
        validate_dimensional_consistency(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Bus "SUDESTE" (id=1) missing load seasonal stats for stage 1"#,
        );
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1) missing inflow seasonal stats for stage 1"#,
        );

        let errors = ctx.errors();
        assert!(
            errors.len() >= 2,
            "expected at least 2 errors (inflow and load coverage), got {}: {:?}",
            errors.len(),
            errors
        );
        assert!(
            errors
                .iter()
                .all(|e| e.kind() == ErrorKind::DimensionMismatch),
            "all errors should be DimensionMismatch"
        );
    }

    #[test]
    fn dimensional_display_matches_the_pre_migration_text() {
        use DimensionalDiagnostic::{
            CorrelationProfileUnknown, CorrelationRowCountMismatch, CorrelationRowLengthMismatch,
            FphaHyperplanesMissing, GeometryRowsMissing, InflowStatsMissing, LoadStatsMissing,
        };

        let table: [(DimensionalDiagnostic, &str, &str); 7] = [
            (
                InflowStatsMissing {
                    hydro: EntityLabel::hydro("ITAIPU", EntityId(2)),
                    stage_id: 1,
                },
                "dimensional.1",
                "Hydro \"ITAIPU\" (id=2) missing inflow seasonal stats for stage 1",
            ),
            (
                LoadStatsMissing {
                    bus: EntityLabel::bus("SUDESTE", EntityId(4)),
                    stage_id: 1,
                },
                "dimensional.2",
                "Bus \"SUDESTE\" (id=4) missing load seasonal stats for stage 1",
            ),
            (
                CorrelationRowCountMismatch {
                    group: "Southeast".to_owned(),
                    profile: "wet".to_owned(),
                    rows: 2,
                    entities: 3,
                },
                "dimensional.3",
                "Correlation group 'Southeast' in profile 'wet': matrix has 2 rows but 3 entities",
            ),
            (
                CorrelationRowLengthMismatch {
                    group: "Southeast".to_owned(),
                    profile: "wet".to_owned(),
                    row: 1,
                    columns: 2,
                    entities: 3,
                },
                "dimensional.4",
                "Correlation group 'Southeast' in profile 'wet': matrix row 1 has 2 columns but 3 entities",
            ),
            (
                CorrelationProfileUnknown {
                    profile: "dry".to_owned(),
                },
                "dimensional.5",
                "Correlation schedule references profile 'dry' which does not exist in profiles",
            ),
            (
                FphaHyperplanesMissing {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(2)),
                },
                "dimensional.6",
                "Hydro \"FURNAS\" (id=2) is configured with FPHA model but has no FPHA hyperplanes",
            ),
            (
                GeometryRowsMissing {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(2)),
                },
                "dimensional.7",
                "Hydro \"FURNAS\" (id=2) uses the fpha production model but has no hydro geometry rows (minimum 1 required)",
            ),
        ];

        for (diagnostic, id, text) in &table {
            assert_eq!(diagnostic.rule().id, *id, "{diagnostic:?}");
            assert_eq!(&diagnostic.to_string(), text, "{diagnostic:?}");
        }
        for (name, sample) in DimensionalDiagnostic::samples() {
            assert!(
                table.iter().any(|(diagnostic, _, _)| *diagnostic == sample),
                "sample {name} has no row in the oracle table"
            );
        }
    }
}
