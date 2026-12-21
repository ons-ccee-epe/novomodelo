use std::collections::BTreeMap;

use novomodelo_comm::{BackendError, CommError};
use novomodelo_core::entity_label::EntityKind;
use novomodelo_core::test_support::sample_coverage::assert_samples_cover;
use novomodelo_core::{EntityId, EntityLabel, ValidationError};
use novomodelo_io::config::RawSamplingScheme;
use novomodelo_io::validation::{DataReadKind, EntityLocator};
use novomodelo_io::{
    ConstraintReason, JsonSyntaxError, LoadError, NonFiniteColumn, OutputError, ParseDetail,
    SchemaReason, StateFamily, StatisticsError,
};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::validation_reason::{InflowResidualWarning, PolicyLoadWarning};
use novomodelo_sddp::{
    DroppedSourceDetail, DroppedSourceGroup, ForwardPassExportError, ParOrderDetail,
    ParOrderDifference, SddpError, SimulationError, SupersetSummary, ValidationReason,
};
use novomodelo_solver::SolverError;
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason, StochasticError,
    UnsupportedNoiseMethodReason,
};

use crate::i18n::pt_br::library::ENTITY_TYPES;

use super::{date, named_sample};

pub(super) fn dropped_source_detail_sample() -> DroppedSourceDetail {
    DroppedSourceDetail {
        summary: SupersetSummary {
            total: 3,
            per_family: vec![
                (Some(StateFamily::HydroStorage), 2),
                (Some(StateFamily::AnticipatedThermalState), 1),
            ],
        },
        groups: vec![
            DroppedSourceGroup {
                family: Some(StateFamily::HydroStorage),
                ids: vec![4, 7],
                span: None,
            },
            DroppedSourceGroup {
                family: Some(StateFamily::AnticipatedThermalState),
                ids: vec![2],
                span: Some((date(2025, 1, 1), date(2025, 2, 1))),
            },
        ],
    }
}

pub(super) fn par_order_detail_sample() -> ParOrderDetail {
    ParOrderDetail {
        total: 3,
        scheme: Some(RawSamplingScheme::OutOfSample),
        shown: vec![(
            EntityLabel::hydro("Furnas", EntityId(4)),
            ParOrderDifference {
                hydro_id: 4,
                season: 2,
                source_order: 3,
                destination_order: 5,
            },
        )],
        more: 2,
    }
}

pub(super) fn par_order_detail_per_scheme() -> Vec<(&'static str, ParOrderDetail)> {
    [
        ("scheme=InSample", Some(RawSamplingScheme::InSample)),
        ("scheme=OutOfSample", Some(RawSamplingScheme::OutOfSample)),
        ("scheme=External", Some(RawSamplingScheme::External)),
        ("scheme=Historical", Some(RawSamplingScheme::Historical)),
        ("scheme=None", None),
    ]
    .into_iter()
    .map(|(name, scheme)| {
        (
            name,
            ParOrderDetail {
                scheme,
                ..par_order_detail_sample()
            },
        )
    })
    .collect()
}

pub(super) fn dropped_detail_in_every_family() -> DroppedSourceDetail {
    let families = [
        Some(StateFamily::HydroStorage),
        Some(StateFamily::HydroInflowLag),
        Some(StateFamily::HydroTransitBucket),
        Some(StateFamily::AnticipatedThermalState),
        None,
    ];
    DroppedSourceDetail {
        summary: SupersetSummary {
            total: 15,
            per_family: families.iter().map(|family| (*family, 3)).collect(),
        },
        groups: families
            .iter()
            .map(|family| DroppedSourceGroup {
                family: *family,
                ids: vec![1, 2],
                span: Some((date(2025, 1, 1), date(2025, 2, 1))),
            })
            .collect(),
    }
}

pub(super) fn policy_load_warning_sample(name: &str) -> PolicyLoadWarning {
    named_sample(PolicyLoadWarning::samples(), name)
}

pub(super) fn inflow_residual_warning_sample(name: &str) -> InflowResidualWarning {
    named_sample(InflowResidualWarning::samples(), name)
}

pub(super) fn validation_reason_sample(name: &str) -> ValidationReason {
    named_sample(ValidationReason::samples(), name)
}

pub(super) fn schema_reason_sample(name: &str) -> SchemaReason {
    named_sample(SchemaReason::samples(), name)
}

pub(super) fn entity_label_samples() -> Vec<EntityLabel> {
    EntityKind::ALL
        .into_iter()
        .flat_map(|kind| {
            [Some("Furnas"), None].map(|name| EntityLabel::new(kind, name, EntityId(5)))
        })
        .collect()
}

pub(super) fn entity_locator_samples() -> Vec<(String, EntityLocator)> {
    let variants = [
        (
            "Row",
            EntityLocator::Row {
                row_type: "HydroBoundsRow",
                index: 3,
            },
        ),
        ("Season", EntityLocator::Season { id: 2 }),
        (
            "UnitGroup",
            EntityLocator::UnitGroup {
                hydro: EntityLabel::hydro("Furnas", EntityId(5)),
                unit_group_id: 2,
            },
        ),
        (
            "CorrelationEntity",
            EntityLocator::CorrelationEntity {
                entity_type: "inflow".into(),
                id: 3,
            },
        ),
        (
            "BoundaryPlant",
            EntityLocator::BoundaryPlant {
                collection: "hydros",
                key: "hydro_id",
                id: 3,
            },
        ),
        (
            "ConstraintTerm",
            EntityLocator::ConstraintTerm {
                constraint_id: 7,
                term_index: 2,
            },
        ),
        (
            "DataRead",
            EntityLocator::DataRead {
                constraint_id: Some(7),
                kind: DataReadKind::BusLoadValue,
                id: 3,
            },
        ),
        (
            "DataRead(WithoutConstraint)",
            EntityLocator::DataRead {
                constraint_id: None,
                kind: DataReadKind::HydroAvailability,
                id: 3,
            },
        ),
        (
            "CorrelationGroup(Quoted)",
            EntityLocator::CorrelationGroup {
                name: "sul".into(),
                quoted: true,
            },
        ),
        (
            "CorrelationGroup",
            EntityLocator::CorrelationGroup {
                name: "sul".into(),
                quoted: false,
            },
        ),
        (
            "CorrelationProfileGroup",
            EntityLocator::CorrelationProfileGroup {
                group: "sul".into(),
                profile: "seca".into(),
            },
        ),
        (
            "ScenarioTransition",
            EntityLocator::ScenarioTransition {
                source_id: 1,
                target_id: 2,
            },
        ),
        (
            "ExternalScenarioEntity",
            EntityLocator::ExternalScenarioEntity {
                class: "inflow",
                entity_id: 3,
                stage_id: 4,
            },
        ),
    ];
    let typed = ENTITY_TYPES.iter().map(|&(label, ..)| {
        (
            format!("Entity({label})"),
            EntityLocator::Entity {
                entity_type: label,
                id: 1,
            },
        )
    });
    let labelled = entity_label_samples()
        .into_iter()
        .map(|label| (format!("Labelled({label})"), label.into()));
    variants
        .into_iter()
        .map(|(name, locator)| (name.to_owned(), locator))
        .chain(typed)
        .chain(labelled)
        .collect()
}

pub(super) fn load_error_samples() -> Vec<(&'static str, LoadError)> {
    vec![
        (
            "LoadError::IoError",
            LoadError::io(
                "system/hydros.json",
                std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            ),
        ),
        (
            "LoadError::ParseError",
            LoadError::json(
                "stages.json",
                &serde::de::Error::custom("unexpected end of input"),
            ),
        ),
        (
            "LoadError::SchemaError",
            LoadError::SchemaError {
                path: "system/buses.json".into(),
                field: "voltage".to_string(),
                reason: schema_reason_sample("DuplicateId"),
            },
        ),
        (
            "LoadError::ConstraintError",
            LoadError::ConstraintError {
                reason: ConstraintReason::SystemBuild(vec![ValidationError::CascadeCycle {
                    cycle_ids: vec![EntityId(1), EntityId(2)],
                }]),
            },
        ),
    ]
}

#[allow(clippy::too_many_lines)]
pub(super) fn statistics_error_samples() -> Vec<(&'static str, StatisticsError)> {
    let non_finite_columns = || {
        vec![
            NonFiniteColumn {
                family: "buses".to_string(),
                column: "load_mw".to_string(),
                scenario_ids: vec![2],
                count: 1,
            },
            NonFiniteColumn {
                family: "hydros".to_string(),
                column: "turbined_m3s".to_string(),
                scenario_ids: vec![1, 4, 7],
                count: 3,
            },
        ]
    };
    let path = || std::path::PathBuf::from("out/simulation/costs");
    vec![
        (
            "StatisticsError::Io",
            StatisticsError::Io {
                path: path(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            },
        ),
        (
            "StatisticsError::Parquet",
            StatisticsError::Parquet {
                path: path(),
                message: "invalid footer".to_string(),
            },
        ),
        (
            "StatisticsError::Write",
            StatisticsError::Write(OutputError::io(
                "out/statistics/costs.parquet",
                std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            )),
        ),
        (
            "StatisticsError::NonFiniteValues::Simulation",
            StatisticsError::NonFiniteValues {
                tree: std::path::PathBuf::from("out/simulation"),
                iteration: None,
                columns: non_finite_columns(),
            },
        ),
        (
            "StatisticsError::NonFiniteValues::ForwardIteration",
            StatisticsError::NonFiniteValues {
                tree: std::path::PathBuf::from("out/training/forward_passes"),
                iteration: Some(2),
                columns: non_finite_columns(),
            },
        ),
        (
            "StatisticsError::MixedWeights",
            StatisticsError::MixedWeights { path: path() },
        ),
        (
            "StatisticsError::CensusWeightSum",
            StatisticsError::CensusWeightSum {
                path: path(),
                sum: 0.9,
            },
        ),
        (
            "StatisticsError::MissingScenarioFile::OneScenario",
            StatisticsError::MissingScenarioFile {
                iteration: None,
                family: "costs".to_string(),
                scenario_ids: vec![3],
            },
        ),
        (
            "StatisticsError::MissingScenarioFile::Scenarios",
            StatisticsError::MissingScenarioFile {
                iteration: None,
                family: "costs".to_string(),
                scenario_ids: vec![1, 3],
            },
        ),
        (
            "StatisticsError::MissingScenarioFile::OneForwardPass",
            StatisticsError::MissingScenarioFile {
                iteration: Some(2),
                family: "costs".to_string(),
                scenario_ids: vec![1],
            },
        ),
        (
            "StatisticsError::MissingScenarioFile::ForwardPasses",
            StatisticsError::MissingScenarioFile {
                iteration: Some(2),
                family: "costs".to_string(),
                scenario_ids: vec![1, 3],
            },
        ),
        (
            "StatisticsError::NoScenarioLeft",
            StatisticsError::NoScenarioLeft { path: path() },
        ),
        (
            "StatisticsError::DuplicateScenarioId",
            StatisticsError::DuplicateScenarioId {
                path: path(),
                scenario_id: 3,
            },
        ),
        (
            "StatisticsError::NegativeScenarioId",
            StatisticsError::NegativeScenarioId {
                path: path(),
                scenario_id: -1,
            },
        ),
        (
            "StatisticsError::UnexpectedSchema",
            StatisticsError::UnexpectedSchema {
                path: path(),
                message: "column total_cost has type Utf8".to_string(),
            },
        ),
        (
            "StatisticsError::RowCountMismatch",
            StatisticsError::RowCountMismatch {
                path: path(),
                expected: 12,
                found: 11,
            },
        ),
        (
            "StatisticsError::ColumnMismatch",
            StatisticsError::ColumnMismatch {
                path: path(),
                column: "stage_id".to_string(),
                row: 4,
            },
        ),
        (
            "StatisticsError::UnknownBlock",
            StatisticsError::UnknownBlock {
                stage_id: 2,
                block_id: 5,
            },
        ),
        (
            "StatisticsError::UnknownOwningBus",
            StatisticsError::UnknownOwningBus {
                family: "thermals".to_string(),
                entity_id: 7,
            },
        ),
    ]
}

pub(super) fn output_error_samples() -> Vec<(&'static str, OutputError)> {
    vec![
        (
            "OutputError::IoError",
            OutputError::io(
                "simulation/costs/data.parquet",
                std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            ),
        ),
        (
            "OutputError::SerializationError",
            OutputError::serialization("hydros", "unsupported field type"),
        ),
        (
            "OutputError::SchemaError",
            OutputError::SchemaError {
                file: "convergence.parquet".to_string(),
                column: "iteration".to_string(),
                message: "column type mismatch".to_string(),
            },
        ),
        (
            "OutputError::ManifestError",
            OutputError::ManifestError {
                manifest_type: "policy".to_string(),
                message: "missing field".to_string(),
            },
        ),
        (
            "OutputError::ForeignEntry",
            OutputError::ForeignEntry {
                dir: "out/policy".into(),
                entry: "out/policy/notes.txt".into(),
            },
        ),
    ]
}

pub(super) fn json_syntax_sample() -> JsonSyntaxError {
    let error = serde_json::from_str::<serde_json::Value>(r#"{"a": }"#).unwrap_err();
    JsonSyntaxError::from_serde_json(&error)
}

pub(super) fn parse_detail_samples() -> Vec<(&'static str, ParseDetail)> {
    let unserializable = serde_json::to_string(&BTreeMap::from([((1, 2), 3)])).unwrap_err();
    vec![
        ("ParseDetail::Json", ParseDetail::Json(json_syntax_sample())),
        (
            "ParseDetail::Parquet",
            ParseDetail::Parquet("Parquet error: bad footer".to_owned()),
        ),
        (
            "ParseDetail::ReportSerialization",
            ParseDetail::ReportSerialization(JsonSyntaxError::from_serde_json(&unserializable)),
        ),
    ]
}

pub(super) fn core_validation_error_samples() -> Vec<(&'static str, ValidationError)> {
    vec![
        (
            "InvalidReference",
            ValidationError::InvalidReference {
                source_entity_type: "Hydro",
                source_id: EntityId(3),
                source_name: Some("LAJES".to_owned()),
                field_name: "bus_id",
                referenced_id: EntityId(99),
                expected_type: "Bus",
            },
        ),
        (
            "DuplicateId",
            ValidationError::DuplicateId {
                entity_type: "Thermal",
                id: EntityId(5),
            },
        ),
        (
            "CascadeCycle",
            ValidationError::CascadeCycle {
                cycle_ids: vec![EntityId(1), EntityId(2), EntityId(3)],
            },
        ),
        (
            "InvalidFillingConfig",
            ValidationError::InvalidFillingConfig {
                hydro_id: EntityId(4),
                hydro_name: "FURNAS".to_owned(),
                reason: "entry_stage_id is required".to_owned(),
            },
        ),
        (
            "MissingUnitGroups",
            ValidationError::MissingUnitGroups {
                hydro_id: EntityId(7),
                hydro_name: "ITAIPU".to_owned(),
            },
        ),
        (
            "UnsortedModelTable",
            ValidationError::UnsortedModelTable {
                table: "inflow_models",
                position: 2,
            },
        ),
    ]
}

pub(super) fn core_validation_error_sample(name: &str) -> ValidationError {
    named_sample(core_validation_error_samples(), name)
}

#[test]
fn hand_written_registries_cover_every_variant() {
    assert_samples_cover(
        include_str!("../../../novomodelo-io/src/validation/locator.rs"),
        "EntityLocator",
        &entity_locator_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-io/src/error.rs"),
        "LoadError",
        &load_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-io/src/output/error.rs"),
        "OutputError",
        &output_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-io/src/output/statistics/error.rs"),
        "StatisticsError",
        &statistics_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-io/src/parse_detail.rs"),
        "ParseDetail",
        &parse_detail_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-core/src/error.rs"),
        "ValidationError",
        &core_validation_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-comm/src/types.rs"),
        "CommError",
        &comm_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-comm/src/types.rs"),
        "BackendError",
        &backend_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-sddp/src/error.rs"),
        "SddpError",
        &sddp_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-sddp/src/simulation/error.rs"),
        "SimulationError",
        &simulation_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-stochastic/src/error.rs"),
        "StochasticError",
        &stochastic_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../../novomodelo-sddp/src/policy/full_fcf_load.rs"),
        "FullFcfLoadError",
        &policy_load_error_samples(),
    );
}

pub(super) fn comm_error_samples() -> Vec<(&'static str, CommError)> {
    vec![
        (
            "CommError::CollectiveFailed",
            CommError::CollectiveFailed {
                operation: "allgatherv",
                mpi_error_code: 1,
                message: "timed out".to_string(),
            },
        ),
        (
            "CommError::InvalidBufferSize",
            CommError::InvalidBufferSize {
                operation: "allreduce",
                expected: 8,
                actual: 6,
            },
        ),
        (
            "CommError::InvalidRoot",
            CommError::InvalidRoot { root: 4, size: 2 },
        ),
        (
            "CommError::InvalidCommunicator",
            CommError::InvalidCommunicator,
        ),
        (
            "CommError::AllocationFailed",
            CommError::AllocationFailed {
                requested_bytes: 4096,
                message: "cannot allocate memory".to_string(),
            },
        ),
    ]
}

pub(super) fn backend_error_samples() -> Vec<(&'static str, BackendError)> {
    vec![
        (
            "BackendError::BackendNotAvailable",
            BackendError::BackendNotAvailable {
                requested: "mpi".to_string(),
                available: vec!["local".to_string()],
            },
        ),
        (
            "BackendError::InvalidBackend",
            BackendError::InvalidBackend {
                requested: "foobar".to_string(),
                available: vec!["local".to_string(), "mpi".to_string()],
            },
        ),
        (
            "BackendError::InitializationFailed",
            BackendError::InitializationFailed {
                backend: "mpi".to_string(),
                source: "MPI_Init failed".into(),
            },
        ),
        (
            "BackendError::MissingConfiguration",
            BackendError::MissingConfiguration {
                backend: "tcp".to_string(),
                missing_vars: vec!["NOVOMODELO_TCP_HOST".to_string()],
            },
        ),
    ]
}

pub(super) fn sddp_error_samples() -> Vec<(&'static str, SddpError)> {
    vec![
        (
            "SddpError::Solver",
            SddpError::Solver(SolverError::NumericalDifficulty {
                message: "numerical difficulties".to_string(),
            }),
        ),
        (
            "SddpError::Communication",
            SddpError::Communication(CommError::InvalidRoot { root: 4, size: 2 }),
        ),
        (
            "SddpError::Stochastic",
            SddpError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            ))),
        ),
        (
            "SddpError::Io",
            SddpError::Io(LoadError::json(
                "stages.json",
                &serde::de::Error::custom("unexpected end of input"),
            )),
        ),
        (
            "SddpError::Validation",
            SddpError::Validation(ValidationReason::Internal(
                "unsupported stopping rule".to_owned(),
            )),
        ),
        (
            "SddpError::LpIndexOverflow",
            SddpError::LpIndexOverflow {
                stage_id: 7,
                dimension: "row index",
                value: 2_147_483_648,
            },
        ),
        (
            "SddpError::PeerFailed",
            SddpError::PeerFailed {
                operation: "reconcile_error_flag",
            },
        ),
        (
            "SddpError::Infeasible",
            SddpError::Infeasible {
                stage: 5,
                iteration: 3,
                scenario: 47,
            },
        ),
        (
            "SddpError::NonFiniteGenericConstraint",
            SddpError::NonFiniteGenericConstraint {
                constraint_id: 7,
                location: "the upper bound",
                value: f64::INFINITY,
                stage: 5,
                block: 1,
                iteration: 3,
                scenario: 47,
            },
        ),
        (
            "SddpError::UnresolvedGenericCapacity",
            SddpError::UnresolvedGenericCapacity {
                constraint_id: 7,
                hydro_id: 14,
                stage: 5,
                block: 1,
            },
        ),
        (
            "SddpError::Simulation",
            SddpError::Simulation(SimulationError::ChannelClosed),
        ),
        (
            "SddpError::BasisShapeMismatch",
            SddpError::BasisShapeMismatch {
                num_row: 10,
                total_basic: 9,
                col_basic: 4,
                row_basic: 5,
            },
        ),
        (
            "SddpError::WireVersionMismatch",
            SddpError::WireVersionMismatch {
                encoded: 3,
                expected: 4,
            },
        ),
        (
            "SddpError::PolicySoftwareMismatch",
            SddpError::PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.1.0".to_string(),
            },
        ),
        (
            "SddpError::CheckpointWrite",
            SddpError::CheckpointWrite {
                iteration: 2,
                source: OutputError::serialization("stage_cuts", "buffer too large"),
            },
        ),
        (
            "SddpError::ForwardPassExport::ReceiverClosed",
            SddpError::ForwardPassExport(ForwardPassExportError::ReceiverClosed {
                iteration: 2,
                forward_pass: 5,
            }),
        ),
        (
            "SddpError::ForwardPassExport::WriteFailed",
            SddpError::ForwardPassExport(ForwardPassExportError::WriteFailed {
                iteration: 2,
                source: OutputError::serialization("forward_pass_paths", "buffer too large"),
            }),
        ),
    ]
}

pub(super) fn simulation_error_samples() -> Vec<(&'static str, SimulationError)> {
    vec![
        (
            "SimulationError::LpInfeasible",
            SimulationError::LpInfeasible {
                scenario_id: 5,
                stage_id: 3,
                solver_message: "primal infeasible".to_string(),
            },
        ),
        (
            "SimulationError::SolverError",
            SimulationError::SolverError {
                scenario_id: 10,
                stage_id: 7,
                solver_message: "numerical difficulties".to_string(),
            },
        ),
        (
            "SimulationError::NonFiniteGenericConstraint",
            SimulationError::NonFiniteGenericConstraint {
                scenario_id: 2,
                stage_id: 1,
                block: 0,
                constraint_id: 7,
                location: "the active_when condition",
                value: f64::NAN,
            },
        ),
        (
            "SimulationError::Communication",
            SimulationError::Communication(CommError::InvalidCommunicator),
        ),
        (
            "SimulationError::ChannelClosed",
            SimulationError::ChannelClosed,
        ),
        (
            "SimulationError::Stochastic",
            SimulationError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            ))),
        ),
        (
            "SimulationError::InvalidConfiguration",
            SimulationError::InvalidConfiguration("zero scenarios".to_string()),
        ),
    ]
}

pub(super) fn stochastic_error_samples() -> Vec<(&'static str, StochasticError)> {
    vec![
        (
            "StochasticError::InvalidParParameters",
            StochasticError::InvalidParParameters {
                hydro_id: 12,
                stage_id: 3,
                reason: InvalidParParametersReason::Internal(
                    "coefficient matrix is singular".to_owned(),
                ),
            },
        ),
        (
            "StochasticError::InvalidCorrelation",
            StochasticError::InvalidCorrelation {
                profile_name: "se_ne_correlation".to_string(),
                reason: InvalidCorrelationReason::Internal(
                    "off-diagonal entry 1.5 is outside [-1.0, 1.0]".to_owned(),
                ),
            },
        ),
        (
            "StochasticError::InsufficientData",
            StochasticError::from(InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            )),
        ),
        (
            "StochasticError::UnsupportedNoiseMethod",
            StochasticError::UnsupportedNoiseMethod {
                method: "sobol".to_string(),
                stage_id: 4,
                reason: UnsupportedNoiseMethodReason::Internal("dimension is too large".to_owned()),
            },
        ),
        (
            "StochasticError::DimensionExceedsCapacity",
            StochasticError::DimensionExceedsCapacity {
                dim: 70,
                max_dim: 64,
                method: "sobol".to_string(),
            },
        ),
        (
            "StochasticError::MissingScenarioSource",
            StochasticError::MissingScenarioSource {
                scheme: "historical".to_string(),
                reason: "inflow_history.parquet is absent".to_string(),
            },
        ),
    ]
}

pub(super) fn policy_load_error_samples() -> Vec<(&'static str, FullFcfLoadError)> {
    let missing = |kind| FullFcfLoadError::MissingPolicyDirectory {
        kind,
        path: "out/policy".into(),
    };
    vec![
        (
            "FullFcfLoadError::MissingPolicyDirectory(WarmStart)",
            missing(FullFcfLoadKind::WarmStart),
        ),
        (
            "FullFcfLoadError::MissingPolicyDirectory(Resume)",
            missing(FullFcfLoadKind::Resume),
        ),
        (
            "FullFcfLoadError::MissingPolicyDirectory(SimulationOnly)",
            missing(FullFcfLoadKind::SimulationOnly),
        ),
        (
            "FullFcfLoadError::Read",
            FullFcfLoadError::Read {
                source: OutputError::serialization(
                    "checkpoint_manifest",
                    "missing file identifier",
                ),
            },
        ),
        (
            "FullFcfLoadError::Refused",
            FullFcfLoadError::Refused(SddpError::PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.1.0".to_string(),
            }),
        ),
        (
            "FullFcfLoadError::FcfConstruction",
            FullFcfLoadError::FcfConstruction {
                kind: FullFcfLoadKind::Resume,
                source: SddpError::Validation(ValidationReason::Internal(
                    "state_dimension mismatch".to_owned(),
                )),
            },
        ),
    ]
}
