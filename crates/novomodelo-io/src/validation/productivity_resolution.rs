//! Layer 6 — cross-file productivity resolution.
//!
//! Enforces the authoring contract that for every non-FPHA
//! `(hydro, stage)` pair, equivalent productivity (`ρ_eq`) is supplied
//! by exactly one of:
//!
//! - `system/hydro_production_models.json` -> `productivity_mw_per_m3s`
//!   on the matching `stage_range` or `seasonal` entry, OR
//! - `system/hydro_energy_productivity.parquet` ->
//!   `equivalent_productivity_mw_per_m3s` for a stage-specific or
//!   per-hydro-default row.
//!
//! Supplying a value from both sources for the same `(hydro, stage)`
//! is a `ErrorKind::SchemaViolation`; supplying neither is a
//! `ErrorKind::DimensionMismatch`.
//! FPHA hydros are skipped: their `ρ_eq` derives from `VHA` + `ρ_esp`,
//! with the parquet override winning when present, and the JSON
//! parser already rejects `productivity_mw_per_m3s` for FPHA.

use std::collections::HashMap;
use std::fmt;

use novomodelo_core::{EntityId, EntityLabel, entities::HydroGenerationModel, temporal::Stage};

use crate::{
    extensions::{HydroEnergyProductivityRow, ProductionModelConfig},
    validation::{ValidationContext, rules},
};

use super::rules::ValidationRule;
use super::schema::ParsedData;

/// A finding of the productivity-resolution layer; the variants carry the values its
/// message is built from, and the `Display` text is the English rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum ProductivityResolutionDiagnostic {
    /// Both sources supply a productivity for the same `(hydro, stage)`.
    SuppliedTwice {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id.
        stage_id: i32,
        /// Value read from `system/hydro_energy_productivity.parquet`.
        parquet_value: f64,
        /// Value read from `system/hydro_production_models.json`.
        json_value: f64,
    },
    /// Neither source supplies a productivity for the `(hydro, stage)`.
    NotSupplied {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id.
        stage_id: i32,
    },
}

impl ProductivityResolutionDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::SuppliedTwice { .. } => &rules::PRODUCTIVITY_SUPPLIED_TWICE,
            Self::NotSupplied { .. } => &rules::PRODUCTIVITY_MISSING,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "SuppliedTwice",
                Self::SuppliedTwice {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 5,
                    parquet_value: 0.9,
                    json_value: 1.1,
                },
            ),
            (
                "NotSupplied",
                Self::NotSupplied {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 5,
                },
            ),
        ]
    }
}

impl fmt::Display for ProductivityResolutionDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SuppliedTwice {
                hydro,
                stage_id,
                parquet_value,
                json_value,
            } => write!(
                f,
                "conflict for {hydro} at stage_id={stage_id}: \
                 value {parquet_value} from system/hydro_energy_productivity.parquet \
                 conflicts with value {json_value} from \
                 system/hydro_production_models.json; \
                 supply the value from exactly one source",
            ),
            Self::NotSupplied { hydro, stage_id } => write!(
                f,
                "no productivity_mw_per_m3s available for \
                 {hydro} at stage_id={stage_id}: not supplied by \
                 system/hydro_production_models.json and not present in \
                 system/hydro_energy_productivity.parquet",
            ),
        }
    }
}

/// Validate that every non-FPHA (hydro, stage) pair has exactly one source
/// of `equivalent_productivity_mw_per_m3s`.
///
/// Called as Layer 6 in the validation pipeline, after Layers 3-5 have
/// established referential and dimensional consistency. All conflicts and
/// coverage gaps are collected before returning — no short-circuiting.
pub(crate) fn validate_productivity_resolution(data: &ParsedData, ctx: &mut ValidationContext) {
    let parquet_map = build_parquet_map(&data.hydro_energy_productivity_rows);

    let json_map: HashMap<EntityId, &ProductionModelConfig> = data
        .production_models
        .iter()
        .map(|c| (c.hydro_id, c))
        .collect();

    let study_stages: Vec<&Stage> = data.stages.stages.iter().filter(|s| s.id >= 0).collect();

    for hydro in &data.hydros {
        if hydro.generation_model == HydroGenerationModel::Fpha {
            continue;
        }

        for stage in &study_stages {
            let parquet_value = parquet_lookup(&parquet_map, hydro.id, stage.id);
            let json_value = json_map
                .get(&hydro.id)
                .and_then(|config| config.resolve_stage(stage).productivity);

            match (parquet_value, json_value) {
                (Some(p), Some(j)) => {
                    ctx.record(
                        "system/hydro_energy_productivity.parquet",
                        Some(format!("hydro_id={}, stage_id={}", hydro.id.0, stage.id)),
                        ProductivityResolutionDiagnostic::SuppliedTwice {
                            hydro: hydro.label(),
                            stage_id: stage.id,
                            parquet_value: p,
                            json_value: j,
                        },
                    );
                }
                (None, None) => {
                    ctx.record(
                        "system/hydro_production_models.json",
                        Some(format!("hydro_id={}, stage_id={}", hydro.id.0, stage.id)),
                        ProductivityResolutionDiagnostic::NotSupplied {
                            hydro: hydro.label(),
                            stage_id: stage.id,
                        },
                    );
                }
                (Some(_), None) | (None, Some(_)) => {}
            }
        }
    }
}

// ── Parquet lookup ────────────────────────────────────────────────────────────

type ParquetKey = (EntityId, Option<i32>);

/// Build a `HashMap` from `(hydro_id, stage_id)` to `rho_eq` value.
///
/// Rows where `equivalent_productivity_mw_per_m3s` is `None` are excluded —
/// only rows with a concrete value count as "supplied".
fn build_parquet_map(rows: &[HydroEnergyProductivityRow]) -> HashMap<ParquetKey, f64> {
    rows.iter()
        .filter_map(|row| {
            row.equivalent_productivity_mw_per_m3s
                .map(|v| ((row.hydro_id, row.stage_id), v))
        })
        .collect()
}

/// Look up the parquet value for a given `(hydro_id, stage_id)`.
///
/// Prefers the stage-specific row (`stage_id == Some(stage_id)`);
/// falls back to the per-hydro default row (`stage_id == None`).
fn parquet_lookup(
    map: &HashMap<ParquetKey, f64>,
    hydro_id: EntityId,
    stage_id: i32,
) -> Option<f64> {
    map.get(&(hydro_id, Some(stage_id)))
        .or_else(|| map.get(&(hydro_id, None)))
        .copied()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]
mod tests {
    use novomodelo_core::{
        EntityId, EntityLabel, HorizonGraph, Hydro,
        entities::{Bus, HydroGenerationModel},
        temporal::Stage,
    };

    use super::{ProductivityResolutionDiagnostic, validate_productivity_resolution};
    use crate::{
        extensions::{
            HydroEnergyProductivityRow, ProductionModelConfig, SelectionMode, StageRange,
        },
        stages::{PostStudyCalendars, StagesData},
        test_support::make_bus_with_deficit,
        validation::{ErrorKind, ValidationContext},
    };

    // ── helpers ───────────────────────────────────────────────────────────────

    fn make_stage(id: i32) -> Stage {
        let mut stage = crate::test_support::make_stage(id);
        stage.index = usize::try_from(id).expect("stage id is non-negative in tests");
        stage.blocks[0].name = "FLAT".to_string();
        stage.blocks[0].duration_hours = 744.0;
        stage.scenario_config.branching_factor = 50;
        stage
    }

    fn make_hydro(id: i32, model: HydroGenerationModel) -> Hydro {
        let mut hydro = crate::test_support::make_hydro(id, None);
        hydro.generation_model = model;
        hydro.max_turbined_m3s = 100.0;
        hydro.max_generation_mw = 500.0;
        hydro
    }

    fn parquet_row(
        hydro_id: i32,
        stage_id: Option<i32>,
        rho_eq: Option<f64>,
    ) -> HydroEnergyProductivityRow {
        HydroEnergyProductivityRow {
            hydro_id: EntityId(hydro_id),
            stage_id,
            equivalent_productivity_mw_per_m3s: rho_eq,
            reference_outflow_m3s: None,
            specific_productivity_mw_per_m3s_per_m: None,
            integrated_equivalent_productivity_mw_per_m3s: None,
        }
    }

    fn stage_range_config(hydro_id: i32, productivity: Option<f64>) -> ProductionModelConfig {
        ProductionModelConfig {
            hydro_id: EntityId(hydro_id),
            selection_mode: SelectionMode::StageRanges {
                ranges: vec![StageRange {
                    start_stage_id: 0,
                    end_stage_id: None,
                    model: HydroGenerationModel::ConstantProductivity,
                    fpha_config: None,
                    reference_volume: None,
                    productivity_mw_per_m3s: productivity,
                }],
            },
        }
    }

    fn stages() -> StagesData {
        StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: PostStudyCalendars::default(),
            stages: vec![make_stage(0)],
            policy_graph: HorizonGraph::default(),
        }
    }

    fn buses() -> Vec<Bus> {
        let mut bus = make_bus_with_deficit(1, 1000.0);
        bus.name = "BUS_1".to_string();
        vec![bus]
    }

    // ── Unit tests ─────────────────────────────────────────────────────────────

    #[test]
    fn test_no_error_when_only_parquet_supplies_value() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::ConstantProductivity)];
        data.production_models = vec![];
        data.hydro_energy_productivity_rows = vec![parquet_row(0, Some(0), Some(0.9))];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors when parquet alone supplies the value"
        );
    }

    #[test]
    fn test_no_error_when_only_json_supplies_value() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::ConstantProductivity)];
        data.production_models = vec![stage_range_config(0, Some(0.9))];
        data.hydro_energy_productivity_rows = vec![];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors when JSON alone supplies the value"
        );
    }

    #[test]
    fn test_conflict_when_both_supply_value() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::ConstantProductivity)];
        data.hydros[0].name = "FURNAS".to_string();
        data.production_models = vec![stage_range_config(0, Some(0.9))];
        data.hydro_energy_productivity_rows = vec![parquet_row(0, Some(0), Some(1.1))];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert_eq!(ctx.error_count(), 1, "expected exactly one conflict error");
        let err = ctx.errors()[0];
        assert_eq!(err.kind(), ErrorKind::SchemaViolation);
        let msg = &err.message();
        assert!(
            msg.contains("conflict for Hydro \"FURNAS\" (id=0) at stage_id=0"),
            "message should identify the pair, got: {msg}"
        );
        assert!(
            msg.contains("system/hydro_energy_productivity.parquet"),
            "message should reference parquet file, got: {msg}"
        );
        assert!(
            msg.contains("system/hydro_production_models.json"),
            "message should reference JSON file, got: {msg}"
        );
    }

    #[test]
    fn test_gap_when_neither_supplies_value() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::ConstantProductivity)];
        data.hydros[0].name = "FURNAS".to_string();
        // JSON has an entry but productivity is None.
        data.production_models = vec![stage_range_config(0, None)];
        data.hydro_energy_productivity_rows = vec![];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert_eq!(ctx.error_count(), 1, "expected exactly one gap error");
        let err = ctx.errors()[0];
        assert_eq!(err.kind(), ErrorKind::DimensionMismatch);
        let msg = &err.message();
        assert!(
            msg.contains(
                "no productivity_mw_per_m3s available for Hydro \"FURNAS\" (id=0) at stage_id=0"
            ),
            "message should describe the gap, got: {msg}"
        );
    }

    #[test]
    fn test_per_hydro_default_covers_when_stage_specific_absent() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::ConstantProductivity)];
        data.production_models = vec![stage_range_config(0, None)];
        // Per-hydro default row (stage_id = None).
        data.hydro_energy_productivity_rows = vec![parquet_row(0, None, Some(0.7))];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors: per-hydro default row should cover the gap"
        );
    }

    /// JSON has `None`; parquet has both a per-hydro default (`stage_id = None`,
    /// `0.7`) and a stage-specific row (`stage_id = Some(0)`, `0.9`).
    /// Both parquet rows are accepted; stage-specific wins for the lookup.
    /// No conflict between two parquet rows — no error expected.
    #[test]
    fn test_stage_specific_wins_over_per_hydro_default() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::ConstantProductivity)];
        data.production_models = vec![stage_range_config(0, None)];
        data.hydro_energy_productivity_rows = vec![
            parquet_row(0, None, Some(0.7)),
            parquet_row(0, Some(0), Some(0.9)),
        ];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors: stage-specific parquet row satisfies the requirement"
        );
    }

    #[test]
    fn test_fpha_hydros_are_not_validated() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![make_hydro(0, HydroGenerationModel::Fpha)];
        // No production model config for hydro 0 (FPHA parser rejects productivity).
        data.production_models = vec![];
        data.hydro_energy_productivity_rows = vec![];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "expected no errors: FPHA hydros must not be validated"
        );
    }

    #[test]
    fn test_multiple_issues_collected_in_one_pass() {
        let mut data = crate::test_support::base_parsed_data(stages(), buses());
        data.hydros = vec![
            make_hydro(0, HydroGenerationModel::ConstantProductivity),
            make_hydro(1, HydroGenerationModel::ConstantProductivity),
        ];
        // Hydro 0: conflict — JSON Some(0.9), parquet Some(1.1).
        data.production_models = vec![
            stage_range_config(0, Some(0.9)),
            stage_range_config(1, None),
        ];
        data.hydro_energy_productivity_rows = vec![
            parquet_row(0, Some(0), Some(1.1)),
            // Hydro 1: no parquet row → gap.
        ];

        let mut ctx = ValidationContext::new();
        validate_productivity_resolution(&data, &mut ctx);

        assert_eq!(
            ctx.error_count(),
            2,
            "expected two errors: one conflict and one gap"
        );
        let kinds: Vec<ErrorKind> = ctx.errors().iter().map(|e| e.kind()).collect();
        assert!(
            kinds.contains(&ErrorKind::SchemaViolation),
            "expected a SchemaViolation for the conflict"
        );
        assert!(
            kinds.contains(&ErrorKind::DimensionMismatch),
            "expected a DimensionMismatch for the gap"
        );
    }

    #[test]
    fn productivity_resolution_display_matches_the_pre_migration_text() {
        use ProductivityResolutionDiagnostic::{NotSupplied, SuppliedTwice};

        let table: [(ProductivityResolutionDiagnostic, &str, &str); 2] = [
            (
                SuppliedTwice {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 5,
                    parquet_value: 0.9,
                    json_value: 1.1,
                },
                "productivity_resolution.1",
                "conflict for Hydro \"FURNAS\" (id=3) at stage_id=5: \
                 value 0.9 from system/hydro_energy_productivity.parquet \
                 conflicts with value 1.1 from \
                 system/hydro_production_models.json; \
                 supply the value from exactly one source",
            ),
            (
                NotSupplied {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 5,
                },
                "productivity_resolution.2",
                "no productivity_mw_per_m3s available for \
                 Hydro \"FURNAS\" (id=3) at stage_id=5: not supplied by \
                 system/hydro_production_models.json and not present in \
                 system/hydro_energy_productivity.parquet",
            ),
        ];

        for (diagnostic, id, text) in &table {
            assert_eq!(diagnostic.rule().id, *id, "{diagnostic:?}");
            assert_eq!(&diagnostic.to_string(), text, "{diagnostic:?}");
        }
        for (name, sample) in ProductivityResolutionDiagnostic::samples() {
            assert!(
                table.iter().any(|(diagnostic, _, _)| *diagnostic == sample),
                "sample {name} has no row in the oracle table"
            );
        }
    }
}
