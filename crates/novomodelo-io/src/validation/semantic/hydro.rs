//! Layer 5a — hydro-domain semantic validation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use novomodelo_core::commissioning::{
    IncomingStorageFloor, Phase, commissioning_active, filling_phase, hard_storage_floor,
    incoming_storage_floor,
};
use novomodelo_core::{EntityId, EntityLabel, Hydro, ResolvedBounds, TailraceFlow, hydro_label};

use super::super::{
    ValidationContext,
    referential::EntityLocator,
    rules::{self, ValidationRule},
    schema::{BoundaryFormat, ParsedData},
};
use super::{envelope_tolerance, range_covers};
use crate::StageIdResolver;
use crate::config::InflowNonNegativityMethod;
use crate::resolution::{BoundsEntitySlices, BoundsOverrides, resolve_bounds};

// ── HydroDiagnostic ───────────────────────────────────────────────────────────

/// A finding of the hydro semantic checks; the variants carry the values its message is
/// built from, and the `Display` text is the English rendering. A `legacy_format` field is
/// `true` when the case reads its boundary values from the legacy `initial_conditions.json`
/// file set and `false` for `boundary_conditions.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum HydroDiagnostic {
    /// The hydro cascade contains a cycle.
    CascadeCycle {
        /// The hydros on a cycle, ascending by id.
        hydros: Vec<EntityLabel>,
    },
    /// A hydro's minimum storage exceeds its maximum storage.
    StorageBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// `min_storage_hm3`.
        min_storage_hm3: f64,
        /// `max_storage_hm3`.
        max_storage_hm3: f64,
    },
    /// A hydro's minimum turbined flow exceeds its maximum turbined flow.
    TurbinedBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// `min_turbined_m3s`.
        min_turbined_m3s: f64,
        /// `max_turbined_m3s`.
        max_turbined_m3s: f64,
    },
    /// A hydro's minimum outflow exceeds its maximum outflow.
    OutflowBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// `min_outflow_m3s`.
        min_outflow_m3s: f64,
        /// `max_outflow_m3s`.
        max_outflow_m3s: f64,
    },
    /// A hydro's minimum spillage exceeds its maximum spillage.
    SpillageBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// `min_spillage_m3s`.
        min_spillage_m3s: f64,
        /// `max_spillage_m3s`.
        max_spillage_m3s: f64,
    },
    /// A hydro's minimum generation exceeds its maximum generation.
    GenerationBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// `min_generation_mw`.
        min_generation_mw: f64,
        /// `max_generation_mw`.
        max_generation_mw: f64,
    },
    /// The storage range in force at a study stage is inverted for one or more
    /// (hydro, stage) pairs.
    StageStorageBoundsInverted {
        /// `(hydro, stage id, minimum storage, maximum storage)`, by hydro id then stage id.
        pairs: Vec<(EntityLabel, i32, f64, f64)>,
    },
    /// A `hydro_bounds` row sets a positive diversion bound on a hydro with no diversion channel.
    DiversionWithoutChannel {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row, when it names one.
        block_id: Option<i32>,
        /// The diversion column the row sets.
        field: &'static str,
        /// The value the row sets.
        value: f64,
    },
    /// An entity's entry stage is not before its exit stage.
    EntryNotBeforeExit {
        /// The entity.
        entity: EntityLocator,
        /// `entry_stage_id`.
        entry_stage_id: i32,
        /// `exit_stage_id`.
        exit_stage_id: i32,
    },
    /// A filling hydro's start stage is not a study stage.
    FillingStartStageUnknown {
        /// The hydro.
        hydro: EntityLabel,
        /// `filling.start_stage_id`.
        start_stage_id: i32,
    },
    /// A hydro declares a filling configuration but no entry stage.
    FillingWithoutEntry {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A filling hydro's start stage is not before its entry stage.
    FillingStartNotBeforeEntry {
        /// The hydro.
        hydro: EntityLabel,
        /// `filling.start_stage_id`.
        start_stage_id: i32,
        /// `entry_stage_id`.
        entry_stage_id: i32,
    },
    /// A filling hydro's seed is not strictly below its dead volume.
    FillingSeedNotBelowDeadVolume {
        /// The hydro.
        hydro: EntityLabel,
        /// Whether the case reads the legacy file set.
        legacy_format: bool,
        /// The filling seed (hm³).
        seed: f64,
        /// `min_storage_hm3`.
        min_storage_hm3: f64,
    },
    /// A filling hydro declares an exit stage.
    FillingHydroHasExit {
        /// The hydro.
        hydro: EntityLabel,
        /// `exit_stage_id`.
        exit_stage_id: i32,
    },
    /// A filling hydro with a pre-filling phase has a nonzero seed.
    FillingSeedNotEmpty {
        /// The hydro.
        hydro: EntityLabel,
        /// Whether the case reads the legacy file set.
        legacy_format: bool,
        /// The filling seed (hm³).
        seed: f64,
        /// `filling.start_stage_id`.
        start_stage_id: i32,
    },
    /// A non-filling hydro's initial storage lies outside its storage range.
    InitialStorageOutOfRange {
        /// The hydro.
        hydro: EntityLabel,
        /// Whether the case reads the legacy file set.
        legacy_format: bool,
        /// The initial storage (hm³).
        seed: f64,
        /// `min_storage_hm3`.
        min_storage_hm3: f64,
        /// `max_storage_hm3`.
        max_storage_hm3: f64,
    },
    /// A hydro with a filling configuration has its seed in `storage`, not `filling_storage`.
    FillingHydroSeedInStorage {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A hydro without a filling configuration has its seed in `filling_storage`, not `storage`.
    NonFillingHydroSeedInFillingStorage {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// An initial storage lies below the minimum storage at the end of the hydro's first
    /// operating stage.
    InitialStorageBelowFirstStageMinimum {
        /// The hydro.
        hydro: EntityLabel,
        /// Whether the case reads the legacy file set.
        legacy_format: bool,
        /// The initial storage (hm³).
        seed: f64,
        /// Minimum storage in force at the end of that stage (hm³).
        min_storage_hm3: f64,
        /// The hydro's first operating study stage.
        stage_id: i32,
    },
    /// An initial storage lies above the maximum storage at the end of the hydro's first
    /// operating stage.
    InitialStorageAboveFirstStageMaximum {
        /// The hydro.
        hydro: EntityLabel,
        /// Whether the case reads the legacy file set.
        legacy_format: bool,
        /// The initial storage (hm³).
        seed: f64,
        /// Maximum storage in force at the end of that stage (hm³).
        max_storage_hm3: f64,
        /// The hydro's first operating study stage.
        stage_id: i32,
    },
    /// A hydro's hard storage floor rises above the floor of the storage it receives, for
    /// one or more (hydro, stage) pairs.
    HardStorageFloorRises {
        /// `(hydro, stage id, hard floor, incoming floor)`, by hydro id then stage id.
        rises: Vec<(EntityLabel, i32, f64, f64)>,
    },
    /// A positive `hydro_bounds` minimum outflow lies outside the hydro's operating
    /// phases, for one or more (hydro, stage) pairs.
    PrefillingMinOutflowIgnored {
        /// `(hydro, stage id, minimum outflow)`, by hydro id then stage id.
        ignored: Vec<(EntityLabel, i32, f64)>,
    },
    /// A hydro's geometry volumes are not strictly increasing.
    GeometryVolumeNotIncreasing {
        /// The hydro.
        hydro: EntityLabel,
        /// `volume_hm3` of the earlier row.
        previous_volume_hm3: f64,
        /// `volume_hm3` of the later row.
        volume_hm3: f64,
    },
    /// A hydro's geometry heights decrease with volume.
    GeometryHeightDecreasing {
        /// The hydro.
        hydro: EntityLabel,
        /// `height_m` of the earlier row.
        previous_height_m: f64,
        /// `height_m` of the later row.
        height_m: f64,
    },
    /// A hydro's geometry areas decrease with volume.
    GeometryAreaDecreasing {
        /// The hydro.
        hydro: EntityLabel,
        /// `area_km2` of the earlier row.
        previous_area_km2: f64,
        /// `area_km2` of the later row.
        area_km2: f64,
    },
    /// A hydro declares evaporation coefficients but has no geometry rows.
    EvaporationWithoutGeometry {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A computed-FPHA hydro's geometry volumes do not cover its storage range.
    FphaGeometryDoesNotCoverStorage {
        /// The hydro.
        hydro: EntityLabel,
        /// Smallest geometry volume (hm³).
        geometry_min_hm3: f64,
        /// Largest geometry volume (hm³).
        geometry_max_hm3: f64,
        /// `min_storage_hm3`.
        min_storage_hm3: f64,
        /// `max_storage_hm3`.
        max_storage_hm3: f64,
    },
    /// An FPHA plane has a negative volume coefficient.
    FphaVolumeCoefficientNegative {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage of the plane; `None` when it applies to every stage.
        stage_id: Option<i32>,
        /// Plane id.
        plane_id: i32,
        /// `gamma_v`.
        gamma_v: f64,
    },
    /// An FPHA plane has a positive spillage coefficient.
    FphaSpillageCoefficientPositive {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage of the plane; `None` when it applies to every stage.
        stage_id: Option<i32>,
        /// Plane id.
        plane_id: i32,
        /// `gamma_s`.
        gamma_s: f64,
    },
    /// A (hydro, stage) group has no FPHA planes.
    FphaStageWithoutPlanes {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage of the group; `None` when it applies to every stage.
        stage_id: Option<i32>,
    },
    /// A hydro declares a non-default `tailrace_flow` but uses FPHA at no study stage.
    TailraceFlowNoEffect {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A unit group id is declared more than once in a plant.
    UnitGroupDuplicateId {
        /// The hydro.
        hydro: EntityLabel,
        /// The repeated unit group id.
        unit_group_id: i32,
    },
    /// A unit group's minimum turbined flow exceeds its maximum turbined flow.
    UnitGroupTurbinedBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// Unit group id.
        unit_group_id: i32,
        /// `min_turbined_m3s`.
        min_turbined_m3s: f64,
        /// `max_turbined_m3s`.
        max_turbined_m3s: f64,
    },
    /// A unit group's minimum generation exceeds its maximum generation.
    UnitGroupGenerationBoundsInverted {
        /// The hydro.
        hydro: EntityLabel,
        /// Unit group id.
        unit_group_id: i32,
        /// `min_generation_mw`.
        min_generation_mw: f64,
        /// `max_generation_mw`.
        max_generation_mw: f64,
    },
    /// The unit groups' maximum turbined flows sum above the plant's own maximum.
    UnitGroupTurbinedMaximaExceedPlant {
        /// The hydro.
        hydro: EntityLabel,
        /// Sum of the unit groups' `max_turbined_m3s`.
        unit_group_sum_m3s: f64,
        /// Number of unit groups.
        unit_group_count: usize,
        /// The plant's `max_turbined_m3s`.
        plant_max_turbined_m3s: f64,
    },
    /// The unit groups' maximum generations sum above the plant's own maximum.
    UnitGroupGenerationMaximaExceedPlant {
        /// The hydro.
        hydro: EntityLabel,
        /// Sum of the unit groups' `max_generation_mw`.
        unit_group_sum_mw: f64,
        /// Number of unit groups.
        unit_group_count: usize,
        /// The plant's `max_generation_mw`.
        plant_max_generation_mw: f64,
    },
    /// The unit groups' minimum turbined flows sum below the plant's own minimum.
    UnitGroupTurbinedMinimaBelowPlant {
        /// The hydro.
        hydro: EntityLabel,
        /// Sum of the unit groups' `min_turbined_m3s`.
        unit_group_sum_m3s: f64,
        /// Number of unit groups.
        unit_group_count: usize,
        /// The plant's `min_turbined_m3s`.
        plant_min_turbined_m3s: f64,
    },
    /// The unit groups' minimum generations sum below the plant's own minimum.
    UnitGroupGenerationMinimaBelowPlant {
        /// The hydro.
        hydro: EntityLabel,
        /// Sum of the unit groups' `min_generation_mw`.
        unit_group_sum_mw: f64,
        /// Number of unit groups.
        unit_group_count: usize,
        /// The plant's `min_generation_mw`.
        plant_min_generation_mw: f64,
    },
}

impl HydroDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::CascadeCycle { .. } => &rules::SEMANTIC_HYDRO_CASCADE_CYCLE,
            Self::StorageBoundsInverted { .. } | Self::StageStorageBoundsInverted { .. } => {
                &rules::SEMANTIC_HYDRO_STORAGE_BOUNDS_INVERTED
            }
            Self::TurbinedBoundsInverted { .. } => &rules::SEMANTIC_HYDRO_TURBINED_BOUNDS_INVERTED,
            Self::OutflowBoundsInverted { .. } => &rules::SEMANTIC_HYDRO_OUTFLOW_BOUNDS_INVERTED,
            Self::SpillageBoundsInverted { .. } => &rules::SEMANTIC_HYDRO_SPILLAGE_BOUNDS_INVERTED,
            Self::GenerationBoundsInverted { .. } => {
                &rules::SEMANTIC_HYDRO_GENERATION_BOUNDS_INVERTED
            }
            Self::DiversionWithoutChannel { .. } => {
                &rules::SEMANTIC_HYDRO_DIVERSION_WITHOUT_CHANNEL
            }
            Self::EntryNotBeforeExit { .. } => &rules::LIFECYCLE_ENTRY_NOT_BEFORE_EXIT,
            Self::FillingStartStageUnknown { .. } => &rules::SEMANTIC_FILLING_START_STAGE_UNKNOWN,
            Self::FillingWithoutEntry { .. }
            | Self::FillingStartNotBeforeEntry { .. }
            | Self::FillingSeedNotBelowDeadVolume { .. }
            | Self::FillingHydroHasExit { .. }
            | Self::FillingSeedNotEmpty { .. } => &rules::SEMANTIC_FILLING_GUARD_VIOLATED,
            Self::InitialStorageOutOfRange { .. } => &rules::SEMANTIC_INITIAL_STORAGE_OUT_OF_RANGE,
            Self::FillingHydroSeedInStorage { .. }
            | Self::NonFillingHydroSeedInFillingStorage { .. } => {
                &rules::SEMANTIC_INITIAL_STORAGE_WRONG_ARRAY
            }
            Self::InitialStorageBelowFirstStageMinimum { .. }
            | Self::InitialStorageAboveFirstStageMaximum { .. } => {
                &rules::SEMANTIC_INITIAL_STORAGE_OUTSIDE_FIRST_STAGE_BOUNDS
            }
            Self::HardStorageFloorRises { .. } => &rules::SEMANTIC_HARD_STORAGE_FLOOR_RISES,
            Self::PrefillingMinOutflowIgnored { .. } => {
                &rules::SEMANTIC_HYDRO_PREFILLING_MIN_OUTFLOW_IGNORED
            }
            Self::GeometryVolumeNotIncreasing { .. } => &rules::GEOMETRY_VOLUME_NOT_INCREASING,
            Self::GeometryHeightDecreasing { .. } => &rules::GEOMETRY_HEIGHT_DECREASING,
            Self::GeometryAreaDecreasing { .. } => &rules::GEOMETRY_AREA_DECREASING,
            Self::EvaporationWithoutGeometry { .. } => {
                &rules::SEMANTIC_HYDRO_EVAPORATION_WITHOUT_GEOMETRY
            }
            Self::FphaGeometryDoesNotCoverStorage { .. } => {
                &rules::SEMANTIC_FPHA_GEOMETRY_DOES_NOT_COVER_STORAGE
            }
            Self::FphaVolumeCoefficientNegative { .. }
            | Self::FphaSpillageCoefficientPositive { .. } => {
                &rules::SEMANTIC_FPHA_PLANE_COEFFICIENT_SIGN
            }
            Self::FphaStageWithoutPlanes { .. } => &rules::SEMANTIC_FPHA_STAGE_WITHOUT_PLANES,
            Self::TailraceFlowNoEffect { .. } => &rules::SEMANTIC_TAILRACE_FLOW_NO_EFFECT,
            Self::UnitGroupDuplicateId { .. } => &rules::UNIT_GROUP_DUPLICATE_ID,
            Self::UnitGroupTurbinedBoundsInverted { .. }
            | Self::UnitGroupGenerationBoundsInverted { .. } => &rules::UNIT_GROUP_BOUNDS_INVERTED,
            Self::UnitGroupTurbinedMaximaExceedPlant { .. }
            | Self::UnitGroupGenerationMaximaExceedPlant { .. } => {
                &rules::UNIT_GROUP_MAXIMA_EXCEED_PLANT
            }
            Self::UnitGroupTurbinedMinimaBelowPlant { .. }
            | Self::UnitGroupGenerationMinimaBelowPlant { .. } => {
                &rules::UNIT_GROUP_MINIMA_BELOW_PLANT
            }
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    // RATIONALE: one sample per diagnostic variant; the list grows with the enum by design.
    #[allow(clippy::too_many_lines)]
    pub fn samples() -> Vec<(&'static str, Self)> {
        let furnas = || EntityLabel::hydro("FURNAS", EntityId(3));
        vec![
            (
                "CascadeCycle",
                Self::CascadeCycle {
                    hydros: vec![
                        EntityLabel::hydro("FURNAS", EntityId(2)),
                        EntityLabel::hydro("ITAIPU", EntityId(5)),
                        EntityLabel::hydro("TUCURUI", EntityId(9)),
                    ],
                },
            ),
            (
                "StorageBoundsInverted",
                Self::StorageBoundsInverted {
                    hydro: furnas(),
                    min_storage_hm3: 500.5,
                    max_storage_hm3: 100.0,
                },
            ),
            (
                "TurbinedBoundsInverted",
                Self::TurbinedBoundsInverted {
                    hydro: furnas(),
                    min_turbined_m3s: 80.5,
                    max_turbined_m3s: 40.0,
                },
            ),
            (
                "OutflowBoundsInverted",
                Self::OutflowBoundsInverted {
                    hydro: furnas(),
                    min_outflow_m3s: 60.5,
                    max_outflow_m3s: 30.0,
                },
            ),
            (
                "SpillageBoundsInverted",
                Self::SpillageBoundsInverted {
                    hydro: furnas(),
                    min_spillage_m3s: 20.5,
                    max_spillage_m3s: 10.0,
                },
            ),
            (
                "GenerationBoundsInverted",
                Self::GenerationBoundsInverted {
                    hydro: furnas(),
                    min_generation_mw: 90.5,
                    max_generation_mw: 45.0,
                },
            ),
            (
                "StageStorageBoundsInverted",
                Self::StageStorageBoundsInverted {
                    pairs: vec![
                        (EntityLabel::hydro("FURNAS", EntityId(1)), 2, 150.5, 120.0),
                        (EntityLabel::hydro("ITAIPU", EntityId(4)), 3, 80.0, 60.25),
                    ],
                },
            ),
            (
                "DiversionWithoutChannel",
                Self::DiversionWithoutChannel {
                    hydro: furnas(),
                    stage_id: 2,
                    block_id: Some(1),
                    field: "min_diversion_m3s",
                    value: 12.5,
                },
            ),
            (
                "EntryNotBeforeExit",
                Self::EntryNotBeforeExit {
                    entity: EntityLocator::Labelled {
                        label: EntityLabel::thermal("ANGRA 1", EntityId(7)),
                    },
                    entry_stage_id: 5,
                    exit_stage_id: 3,
                },
            ),
            (
                "FillingStartStageUnknown",
                Self::FillingStartStageUnknown {
                    hydro: furnas(),
                    start_stage_id: 99,
                },
            ),
            (
                "FillingWithoutEntry",
                Self::FillingWithoutEntry { hydro: furnas() },
            ),
            (
                "FillingStartNotBeforeEntry",
                Self::FillingStartNotBeforeEntry {
                    hydro: furnas(),
                    start_stage_id: 4,
                    entry_stage_id: 4,
                },
            ),
            (
                "FillingSeedNotBelowDeadVolume",
                Self::FillingSeedNotBelowDeadVolume {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 120.5,
                    min_storage_hm3: 100.0,
                },
            ),
            (
                "FillingHydroHasExit",
                Self::FillingHydroHasExit {
                    hydro: furnas(),
                    exit_stage_id: 8,
                },
            ),
            (
                "FillingSeedNotEmpty",
                Self::FillingSeedNotEmpty {
                    hydro: furnas(),
                    legacy_format: false,
                    seed: 5.5,
                    start_stage_id: 2,
                },
            ),
            (
                "InitialStorageOutOfRange",
                Self::InitialStorageOutOfRange {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 900.5,
                    min_storage_hm3: 100.0,
                    max_storage_hm3: 800.0,
                },
            ),
            (
                "FillingHydroSeedInStorage",
                Self::FillingHydroSeedInStorage { hydro: furnas() },
            ),
            (
                "NonFillingHydroSeedInFillingStorage",
                Self::NonFillingHydroSeedInFillingStorage { hydro: furnas() },
            ),
            (
                "InitialStorageBelowFirstStageMinimum",
                Self::InitialStorageBelowFirstStageMinimum {
                    hydro: furnas(),
                    legacy_format: false,
                    seed: 50.5,
                    min_storage_hm3: 80.0,
                    stage_id: 2,
                },
            ),
            (
                "InitialStorageAboveFirstStageMaximum",
                Self::InitialStorageAboveFirstStageMaximum {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 950.5,
                    max_storage_hm3: 900.0,
                    stage_id: 2,
                },
            ),
            (
                "HardStorageFloorRises",
                Self::HardStorageFloorRises {
                    rises: vec![
                        (EntityLabel::hydro("FURNAS", EntityId(1)), 2, 150.5, 120.0),
                        (EntityLabel::hydro("ITAIPU", EntityId(4)), 3, 80.0, 60.25),
                    ],
                },
            ),
            (
                "PrefillingMinOutflowIgnored",
                Self::PrefillingMinOutflowIgnored {
                    ignored: vec![
                        (EntityLabel::hydro("FURNAS", EntityId(1)), 2, 30.5),
                        (EntityLabel::hydro("ITAIPU", EntityId(4)), 3, 12.0),
                    ],
                },
            ),
            (
                "GeometryVolumeNotIncreasing",
                Self::GeometryVolumeNotIncreasing {
                    hydro: furnas(),
                    previous_volume_hm3: 200.5,
                    volume_hm3: 200.5,
                },
            ),
            (
                "GeometryHeightDecreasing",
                Self::GeometryHeightDecreasing {
                    hydro: furnas(),
                    previous_height_m: 310.5,
                    height_m: 305.0,
                },
            ),
            (
                "GeometryAreaDecreasing",
                Self::GeometryAreaDecreasing {
                    hydro: furnas(),
                    previous_area_km2: 40.5,
                    area_km2: 38.0,
                },
            ),
            (
                "EvaporationWithoutGeometry",
                Self::EvaporationWithoutGeometry { hydro: furnas() },
            ),
            (
                "FphaGeometryDoesNotCoverStorage",
                Self::FphaGeometryDoesNotCoverStorage {
                    hydro: furnas(),
                    geometry_min_hm3: 200.5,
                    geometry_max_hm3: 700.0,
                    min_storage_hm3: 100.0,
                    max_storage_hm3: 800.0,
                },
            ),
            (
                "FphaVolumeCoefficientNegative",
                Self::FphaVolumeCoefficientNegative {
                    hydro: furnas(),
                    stage_id: Some(2),
                    plane_id: 1,
                    gamma_v: -0.5,
                },
            ),
            (
                "FphaSpillageCoefficientPositive",
                Self::FphaSpillageCoefficientPositive {
                    hydro: furnas(),
                    stage_id: None,
                    plane_id: 2,
                    gamma_s: 0.25,
                },
            ),
            (
                "FphaStageWithoutPlanes",
                Self::FphaStageWithoutPlanes {
                    hydro: furnas(),
                    stage_id: Some(4),
                },
            ),
            (
                "TailraceFlowNoEffect",
                Self::TailraceFlowNoEffect { hydro: furnas() },
            ),
            (
                "UnitGroupDuplicateId",
                Self::UnitGroupDuplicateId {
                    hydro: furnas(),
                    unit_group_id: 2,
                },
            ),
            (
                "UnitGroupTurbinedBoundsInverted",
                Self::UnitGroupTurbinedBoundsInverted {
                    hydro: furnas(),
                    unit_group_id: 2,
                    min_turbined_m3s: 80.5,
                    max_turbined_m3s: 40.0,
                },
            ),
            (
                "UnitGroupGenerationBoundsInverted",
                Self::UnitGroupGenerationBoundsInverted {
                    hydro: furnas(),
                    unit_group_id: 2,
                    min_generation_mw: 90.5,
                    max_generation_mw: 45.0,
                },
            ),
            (
                "UnitGroupTurbinedMaximaExceedPlant",
                Self::UnitGroupTurbinedMaximaExceedPlant {
                    hydro: furnas(),
                    unit_group_sum_m3s: 250.5,
                    unit_group_count: 2,
                    plant_max_turbined_m3s: 200.0,
                },
            ),
            (
                "UnitGroupGenerationMaximaExceedPlant",
                Self::UnitGroupGenerationMaximaExceedPlant {
                    hydro: furnas(),
                    unit_group_sum_mw: 550.5,
                    unit_group_count: 2,
                    plant_max_generation_mw: 500.0,
                },
            ),
            (
                "UnitGroupTurbinedMinimaBelowPlant",
                Self::UnitGroupTurbinedMinimaBelowPlant {
                    hydro: furnas(),
                    unit_group_sum_m3s: 20.5,
                    unit_group_count: 2,
                    plant_min_turbined_m3s: 50.0,
                },
            ),
            (
                "UnitGroupGenerationMinimaBelowPlant",
                Self::UnitGroupGenerationMinimaBelowPlant {
                    hydro: furnas(),
                    unit_group_sum_mw: 30.5,
                    unit_group_count: 2,
                    plant_min_generation_mw: 60.0,
                },
            ),
        ]
    }
}

fn initial_storage_label(legacy_format: bool, seed: f64) -> String {
    if legacy_format {
        format!("initial storage ({seed})")
    } else {
        format!("initial storage (storage_hm3 = {seed})")
    }
}

fn filling_seed_label(legacy_format: bool, seed: f64) -> String {
    if legacy_format {
        format!("filling_storage seed ({seed})")
    } else {
        format!("boundary_conditions.json storage_hm3 seed ({seed})")
    }
}

fn stage_label(stage_id: Option<i32>) -> String {
    stage_id.map_or_else(|| "all".to_string(), |s| s.to_string())
}

// RATIONALE: one arm per variant keeps each message beside its fields; a new variant must add its text here.
#[allow(clippy::too_many_lines)]
impl fmt::Display for HydroDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CascadeCycle { hydros } => write!(
                f,
                "hydro cascade contains a cycle involving: [{}]",
                hydros
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::StorageBoundsInverted {
                hydro,
                min_storage_hm3,
                max_storage_hm3,
            } => write!(
                f,
                "{hydro}: min_storage_hm3 ({min_storage_hm3}) > max_storage_hm3 ({max_storage_hm3}); storage bounds are inconsistent"
            ),
            Self::TurbinedBoundsInverted {
                hydro,
                min_turbined_m3s,
                max_turbined_m3s,
            } => write!(
                f,
                "{hydro}: min_turbined_m3s ({min_turbined_m3s}) > max_turbined_m3s ({max_turbined_m3s}); turbine bounds are inconsistent"
            ),
            Self::OutflowBoundsInverted {
                hydro,
                min_outflow_m3s,
                max_outflow_m3s,
            } => write!(
                f,
                "{hydro}: min_outflow_m3s ({min_outflow_m3s}) > max_outflow_m3s ({max_outflow_m3s}); outflow bounds are inconsistent"
            ),
            Self::SpillageBoundsInverted {
                hydro,
                min_spillage_m3s,
                max_spillage_m3s,
            } => write!(
                f,
                "{hydro}: min_spillage_m3s ({min_spillage_m3s}) > max_spillage_m3s ({max_spillage_m3s}); spillage bounds are inconsistent"
            ),
            Self::GenerationBoundsInverted {
                hydro,
                min_generation_mw,
                max_generation_mw,
            } => write!(
                f,
                "{hydro}: min_generation_mw ({min_generation_mw}) > max_generation_mw ({max_generation_mw}); generation bounds are inconsistent"
            ),
            Self::StageStorageBoundsInverted { pairs } => write!(
                f,
                "min_storage_hm3 exceeds max_storage_hm3 at {} (hydro, stage) pair(s), so no \
                 storage satisfies those stages: {}",
                pairs.len(),
                pairs
                    .iter()
                    .map(|(hydro, stage_id, floor, ceiling)| {
                        format!("{hydro} at stage {stage_id} ({floor} > {ceiling})")
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::DiversionWithoutChannel {
                hydro,
                stage_id,
                block_id,
                field,
                value,
            } => {
                let block = block_id.map_or(String::new(), |b| format!(" block_id={b}"));
                write!(
                    f,
                    "{hydro}: hydro_bounds row at stage_id={stage_id}{block} sets {field}={value}, \
                     but the hydro declares no diversion channel; without a channel the \
                     diversion column is [0, 0]"
                )
            }
            Self::EntryNotBeforeExit {
                entity,
                entry_stage_id,
                exit_stage_id,
            } => write!(
                f,
                "{entity}: entry_stage_id ({entry_stage_id}) >= exit_stage_id ({exit_stage_id}); entry must precede exit"
            ),
            Self::FillingStartStageUnknown {
                hydro,
                start_stage_id,
            } => write!(
                f,
                "{hydro}: filling.start_stage_id ({start_stage_id}) is not a valid study stage ID"
            ),
            Self::FillingWithoutEntry { hydro } => write!(
                f,
                "{hydro}: filling is set but entry_stage_id is absent; a filling config \
                 requires an entry_stage_id to fill toward (a bare entry_stage_id without \
                 filling is a valid non-filling commissioning window)"
            ),
            Self::FillingStartNotBeforeEntry {
                hydro,
                start_stage_id,
                entry_stage_id,
            } => write!(
                f,
                "{hydro}: filling.start_stage_id ({start_stage_id}) must be less than \
                 entry_stage_id ({entry_stage_id}); the filling phase must precede operation"
            ),
            Self::FillingSeedNotBelowDeadVolume {
                hydro,
                legacy_format,
                seed,
                min_storage_hm3,
            } => write!(
                f,
                "{hydro}: {} must lie in \
                 [0, min_storage_hm3) = [0, {min_storage_hm3}); the seed must be strictly below \
                 the dead volume",
                filling_seed_label(*legacy_format, *seed)
            ),
            Self::FillingHydroHasExit {
                hydro,
                exit_stage_id,
            } => write!(
                f,
                "{hydro}: exit_stage_id ({exit_stage_id}) is set on a filling hydro; \
                 a filling hydro is entry-only and exit is ill-posed for a \
                 state-carrying reservoir"
            ),
            Self::FillingSeedNotEmpty {
                hydro,
                legacy_format,
                seed,
                start_stage_id,
            } => write!(
                f,
                "{hydro}: {} must be 0 (empty pit) \
                 when start_stage_id ({start_stage_id}) > 0; a PreFilling phase freezes storage \
                 at the seed before the dam exists",
                filling_seed_label(*legacy_format, *seed)
            ),
            Self::InitialStorageOutOfRange {
                hydro,
                legacy_format,
                seed,
                min_storage_hm3,
                max_storage_hm3,
            } => write!(
                f,
                "{hydro}: {} must lie in \
                 [min_storage_hm3, max_storage_hm3] = [{min_storage_hm3}, {max_storage_hm3}]",
                initial_storage_label(*legacy_format, *seed)
            ),
            Self::FillingHydroSeedInStorage { hydro } => write!(
                f,
                "{hydro}: has a filling configuration, so its initial storage belongs in \
                 filling_storage, not storage"
            ),
            Self::NonFillingHydroSeedInFillingStorage { hydro } => write!(
                f,
                "{hydro}: has no filling configuration, so its initial storage belongs in \
                 storage, not filling_storage"
            ),
            Self::InitialStorageBelowFirstStageMinimum {
                hydro,
                legacy_format,
                seed,
                min_storage_hm3,
                stage_id,
            } => write!(
                f,
                "{hydro}: {} lies below the minimum storage ({min_storage_hm3}) at the end of stage {stage_id}, its first \
                 operating stage; that stage must reach it from its own inflow",
                initial_storage_label(*legacy_format, *seed)
            ),
            Self::InitialStorageAboveFirstStageMaximum {
                hydro,
                legacy_format,
                seed,
                max_storage_hm3,
                stage_id,
            } => write!(
                f,
                "{hydro}: {} lies above the maximum storage ({max_storage_hm3}) at the end of stage {stage_id}, its first \
                 operating stage; that stage must release the excess",
                initial_storage_label(*legacy_format, *seed)
            ),
            Self::HardStorageFloorRises { rises } => write!(
                f,
                "Minimum storage rises above the floor of the previous stage at {} (hydro, stage) \
                 pair(s), so a stage whose inflow cannot cover the rise is infeasible: {}",
                rises.len(),
                rises
                    .iter()
                    .map(|(hydro, stage_id, floor, incoming)| {
                        format!("{hydro} at stage {stage_id} ({floor} > {incoming})")
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::PrefillingMinOutflowIgnored { ignored } => write!(
                f,
                "A minimum outflow has no effect before a hydro enters operation or starts \
                 filling, or after it leaves operation, at {} (hydro, stage) pair(s): {}",
                ignored.len(),
                ignored
                    .iter()
                    .map(|(hydro, stage_id, min_outflow)| {
                        format!("{hydro} at stage {stage_id} ({min_outflow})")
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::GeometryVolumeNotIncreasing {
                hydro,
                previous_volume_hm3,
                volume_hm3,
            } => write!(
                f,
                "{hydro}: volume_hm3 values are not strictly increasing ({previous_volume_hm3} then {volume_hm3}); geometry curve must have strictly increasing volume"
            ),
            Self::GeometryHeightDecreasing {
                hydro,
                previous_height_m,
                height_m,
            } => write!(
                f,
                "{hydro}: height_m values are not non-decreasing ({previous_height_m} then {height_m}); geometry curve must have non-decreasing height with volume"
            ),
            Self::GeometryAreaDecreasing {
                hydro,
                previous_area_km2,
                area_km2,
            } => write!(
                f,
                "{hydro}: area_km2 values are not non-decreasing ({previous_area_km2} then {area_km2}); geometry curve must have non-decreasing area with volume"
            ),
            Self::EvaporationWithoutGeometry { hydro } => write!(
                f,
                "{hydro} has evaporation_coefficients_mm but no geometry data \
                 in hydro_geometry.parquet; evaporation linearization requires \
                 area-volume curve data"
            ),
            Self::FphaGeometryDoesNotCoverStorage {
                hydro,
                geometry_min_hm3,
                geometry_max_hm3,
                min_storage_hm3,
                max_storage_hm3,
            } => write!(
                f,
                "{hydro}: the hydro_geometry.parquet volume range [{geometry_min_hm3}, {geometry_max_hm3}] hm³ does not cover its storage range [{min_storage_hm3}, {max_storage_hm3}] hm³, over which its computed FPHA planes are fitted; extend the geometry to cover it"
            ),
            Self::FphaVolumeCoefficientNegative {
                hydro,
                stage_id,
                plane_id,
                gamma_v,
            } => write!(
                f,
                "{hydro} (stage={}, plane={plane_id}): gamma_v ({gamma_v}) must be non-negative (>= 0); \
                 power must not decrease with volume/head (zero is valid for constant-head plants)",
                stage_label(*stage_id)
            ),
            Self::FphaSpillageCoefficientPositive {
                hydro,
                stage_id,
                plane_id,
                gamma_s,
            } => write!(
                f,
                "{hydro} (stage={}, plane={plane_id}): gamma_s ({gamma_s}) must be non-positive (<= 0); power must not increase with spillage",
                stage_label(*stage_id)
            ),
            Self::FphaStageWithoutPlanes { hydro, stage_id } => write!(
                f,
                "{hydro} (stage={}): no FPHA planes defined; \
                 at least 1 plane is required",
                stage_label(*stage_id)
            ),
            Self::TailraceFlowNoEffect { hydro } => write!(
                f,
                "{hydro}: tailrace_flow has no effect because the hydro uses FPHA at no \
                 study stage; select FPHA in extensions/production_models.json or remove \
                 tailrace_flow"
            ),
            Self::UnitGroupDuplicateId {
                hydro,
                unit_group_id,
            } => write!(
                f,
                "{hydro}: unit group id {unit_group_id} is declared more than once; unit \
                 group ids must be unique within a plant"
            ),
            Self::UnitGroupTurbinedBoundsInverted {
                hydro,
                unit_group_id,
                min_turbined_m3s,
                max_turbined_m3s,
            } => write!(
                f,
                "{hydro} unit group {unit_group_id}: min_turbined_m3s ({min_turbined_m3s}) > max_turbined_m3s ({max_turbined_m3s}); unit \
                 group turbine bounds are inconsistent"
            ),
            Self::UnitGroupGenerationBoundsInverted {
                hydro,
                unit_group_id,
                min_generation_mw,
                max_generation_mw,
            } => write!(
                f,
                "{hydro} unit group {unit_group_id}: min_generation_mw ({min_generation_mw}) > max_generation_mw ({max_generation_mw}); unit \
                 group generation bounds are inconsistent"
            ),
            Self::UnitGroupTurbinedMaximaExceedPlant {
                hydro,
                unit_group_sum_m3s,
                unit_group_count,
                plant_max_turbined_m3s,
            } => write!(
                f,
                "{hydro}: unit group max_turbined_m3s sums to {unit_group_sum_m3s} across \
                 {unit_group_count} unit groups, exceeding the plant's own max_turbined_m3s ({plant_max_turbined_m3s}); the \
                 plant value is the envelope, so declaring unit groups cannot increase a \
                 plant's capacity"
            ),
            Self::UnitGroupGenerationMaximaExceedPlant {
                hydro,
                unit_group_sum_mw,
                unit_group_count,
                plant_max_generation_mw,
            } => write!(
                f,
                "{hydro}: unit group max_generation_mw sums to {unit_group_sum_mw} \
                 across {unit_group_count} unit groups, exceeding the plant's own max_generation_mw ({plant_max_generation_mw}); \
                 the plant value is the envelope, so declaring unit groups cannot increase \
                 a plant's capacity"
            ),
            Self::UnitGroupTurbinedMinimaBelowPlant {
                hydro,
                unit_group_sum_m3s,
                unit_group_count,
                plant_min_turbined_m3s,
            } => write!(
                f,
                "{hydro}: unit group min_turbined_m3s sums to {unit_group_sum_m3s} \
                 across {unit_group_count} unit groups, below the plant's own min_turbined_m3s ({plant_min_turbined_m3s}); the \
                 plant's declared minimum is a floor its unit groups must be able to cover"
            ),
            Self::UnitGroupGenerationMinimaBelowPlant {
                hydro,
                unit_group_sum_mw,
                unit_group_count,
                plant_min_generation_mw,
            } => write!(
                f,
                "{hydro}: unit group min_generation_mw sums to {unit_group_sum_mw} \
                 across {unit_group_count} unit groups, below the plant's own min_generation_mw ({plant_min_generation_mw}); the \
                 plant's declared minimum is a floor its unit groups must be able to cover"
            ),
        }
    }
}

/// The hydro cascade graph must be acyclic.
pub(super) fn check_cascade_acyclic(data: &ParsedData, ctx: &mut ValidationContext) {
    if data.hydros.is_empty() {
        return;
    }

    let all_ids: Vec<i32> = data.hydros.iter().map(|h| h.id.0).collect();
    let downstream_set: HashSet<i32> = all_ids.iter().copied().collect();

    let mut adjacency: HashMap<i32, Vec<i32>> =
        all_ids.iter().copied().map(|id| (id, Vec::new())).collect();
    let mut in_degree: HashMap<i32, usize> = all_ids.iter().copied().map(|id| (id, 0)).collect();
    for hydro in &data.hydros {
        if let Some(ds) = hydro.downstream_id
            && downstream_set.contains(&ds.0)
        {
            adjacency.entry(hydro.id.0).or_default().push(ds.0);
            *in_degree.entry(ds.0).or_insert(0) += 1;
        }
    }

    let mut queue: std::collections::VecDeque<i32> = in_degree
        .iter()
        .filter(|&(_, deg)| *deg == 0)
        .map(|(&id, _)| id)
        .collect();

    let mut visited_count: usize = 0;

    while let Some(node) = queue.pop_front() {
        visited_count += 1;
        if let Some(neighbors) = adjacency.get(&node) {
            for &neighbor in neighbors {
                let deg = in_degree.entry(neighbor).or_insert(0);
                if *deg > 0 {
                    *deg -= 1;
                }
                if *deg == 0 {
                    queue.push_back(neighbor);
                }
            }
        }
    }

    if visited_count < all_ids.len() {
        let mut cycle_participants: Vec<i32> = in_degree
            .iter()
            .filter(|&(_, deg)| *deg > 0)
            .map(|(&id, _)| id)
            .collect();
        cycle_participants.sort_unstable();

        ctx.record(
            "system/hydros.json",
            None::<&str>,
            HydroDiagnostic::CascadeCycle {
                hydros: cycle_participants
                    .into_iter()
                    .map(|id| hydro_label(&data.hydros, EntityId(id)))
                    .collect(),
            },
        );
    }
}

/// `min <= max` for a hydro's storage, turbined, outflow (when
/// `Some`), generation, and spillage (when both `Some`) bounds.
pub(super) fn check_hydro_bounds(data: &ParsedData, ctx: &mut ValidationContext) {
    for hydro in &data.hydros {
        let locator = EntityLocator::Labelled {
            label: hydro.label(),
        };

        if hydro.min_storage_hm3 > hydro.max_storage_hm3 {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::StorageBoundsInverted {
                    hydro: hydro.label(),
                    min_storage_hm3: hydro.min_storage_hm3,
                    max_storage_hm3: hydro.max_storage_hm3,
                },
            );
        }

        if hydro.min_turbined_m3s > hydro.max_turbined_m3s {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::TurbinedBoundsInverted {
                    hydro: hydro.label(),
                    min_turbined_m3s: hydro.min_turbined_m3s,
                    max_turbined_m3s: hydro.max_turbined_m3s,
                },
            );
        }

        if let Some(max_outflow) = hydro.max_outflow_m3s
            && hydro.min_outflow_m3s > max_outflow
        {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::OutflowBoundsInverted {
                    hydro: hydro.label(),
                    min_outflow_m3s: hydro.min_outflow_m3s,
                    max_outflow_m3s: max_outflow,
                },
            );
        }

        if let (Some(min_spillage), Some(max_spillage)) =
            (hydro.min_spillage_m3s, hydro.max_spillage_m3s)
            && min_spillage > max_spillage
        {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::SpillageBoundsInverted {
                    hydro: hydro.label(),
                    min_spillage_m3s: min_spillage,
                    max_spillage_m3s: max_spillage,
                },
            );
        }

        if hydro.min_generation_mw > hydro.max_generation_mw {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::GenerationBoundsInverted {
                    hydro: hydro.label(),
                    min_generation_mw: hydro.min_generation_mw,
                    max_generation_mw: hydro.max_generation_mw,
                },
            );
        }
    }
}

/// [`rules::SEMANTIC_HYDRO_STORAGE_BOUNDS_INVERTED`] at each study stage, on the storage
/// range [`resolve_bounds`] puts in force: two `hydro_bounds` rows may set a stage's
/// minimum and maximum separately, and an override may cross the hydro's own opposite
/// bound. A hydro whose own range is inverted is left to the plant-level check.
pub(super) fn check_stage_storage_bounds_inverted(data: &ParsedData, ctx: &mut ValidationContext) {
    let (ids, bounds) = resolve_study_hydro_bounds(data);
    let mut inverted: Vec<(EntityLabel, i32, f64, f64)> = Vec::new();
    for (h_idx, hydro) in data.hydros.iter().enumerate() {
        if hydro.min_storage_hm3 > hydro.max_storage_hm3 {
            continue;
        }
        for (t, &stage_id) in ids.iter().enumerate() {
            let stage_bounds = bounds.hydro_bounds(h_idx, t);
            let (floor, ceiling) = (stage_bounds.min_storage_hm3, stage_bounds.max_storage_hm3);
            if floor > ceiling {
                inverted.push((hydro.label(), stage_id, floor, ceiling));
            }
        }
    }
    if inverted.is_empty() {
        return;
    }
    inverted.sort_by_key(|(hydro, stage_id, _, _)| (hydro.id().0, *stage_id));
    ctx.record(
        "constraints/hydro_bounds.parquet",
        None::<String>,
        HydroDiagnostic::StageStorageBoundsInverted { pairs: inverted },
    );
}

/// Rejects a positive `min_diversion_m3s` or `max_diversion_m3s` override
/// on a hydro that declares no `diversion` channel. Without a channel
/// [`resolve_bounds`] seeds the diversion column
/// at `[0, 0]`, and an override replaces that seed: a positive floor is infeasible,
/// and a positive ceiling diverts water that no plant receives.
///
/// This is a same-column, override-vs-declaration check only. Cross-row and
/// cross-source min/max inversion — an override floor exceeding a maximum
/// declared elsewhere, whether from a differently-keyed override row or from the
/// entity's own `DiversionChannel.max_flow_m3s` — is deliberately not validated
/// here: a combinatorial checker re-implementing the resolver's precedence would
/// duplicate it and drift. That residual surfaces as LP infeasibility instead.
pub(super) fn check_diversion_requires_channel(data: &ParsedData, ctx: &mut ValidationContext) {
    let declared: HashMap<EntityId, &Hydro> = data.hydros.iter().map(|h| (h.id, h)).collect();

    for row in &data.hydro_bounds {
        let Some(&hydro) = declared.get(&row.hydro_id) else {
            continue;
        };
        if hydro.diversion.is_some() {
            continue;
        }
        let locator = EntityLocator::Labelled {
            label: hydro.label(),
        };
        for (field, value) in [
            ("min_diversion_m3s", row.min_diversion_m3s),
            ("max_diversion_m3s", row.max_diversion_m3s),
        ] {
            let Some(value) = value.filter(|&v| v > 0.0) else {
                continue;
            };
            ctx.record_at(
                "constraints/hydro_bounds.parquet",
                locator.clone(),
                HydroDiagnostic::DiversionWithoutChannel {
                    hydro: hydro.label(),
                    stage_id: row.stage_id,
                    block_id: row.block_id,
                    field,
                    value,
                },
            );
        }
    }
}

fn check_entry_precedes_exit(
    file: &str,
    locator: EntityLocator,
    entry: Option<i32>,
    exit: Option<i32>,
    ctx: &mut ValidationContext,
) {
    if let (Some(entry), Some(exit)) = (entry, exit)
        && entry >= exit
    {
        let diagnostic = HydroDiagnostic::EntryNotBeforeExit {
            entity: locator.clone(),
            entry_stage_id: entry,
            exit_stage_id: exit,
        };
        ctx.record_at(file, locator, diagnostic);
    }
}

/// [`rules::LIFECYCLE_ENTRY_NOT_BEFORE_EXIT`]: `entry_stage_id < exit_stage_id` (when both
/// `Some`), for hydros, lines, and thermals.
pub(super) fn check_lifecycle_consistency(data: &ParsedData, ctx: &mut ValidationContext) {
    for hydro in &data.hydros {
        check_entry_precedes_exit(
            "system/hydros.json",
            EntityLocator::Labelled {
                label: hydro.label(),
            },
            hydro.entry_stage_id,
            hydro.exit_stage_id,
            ctx,
        );
    }

    for line in &data.lines {
        check_entry_precedes_exit(
            "system/lines.json",
            EntityLocator::Entity {
                entity_type: "Line",
                id: line.id.0,
            },
            line.entry_stage_id,
            line.exit_stage_id,
            ctx,
        );
    }

    for thermal in &data.thermals {
        check_entry_precedes_exit(
            "system/thermals.json",
            EntityLocator::Labelled {
                label: thermal.label(),
            },
            thermal.entry_stage_id,
            thermal.exit_stage_id,
            ctx,
        );
    }
}

/// Extends the `entry < exit` ordering check ([`rules::LIFECYCLE_ENTRY_NOT_BEFORE_EXIT`])
/// in [`check_lifecycle_consistency`] to the entity types it does not cover:
/// pumping stations, non-controllable sources, and energy contracts. An
/// unchecked window-bearing entity would pass validation while the others
/// reject `entry >= exit` — the parity this closes.
pub(super) fn check_lifecycle_consistency_remaining(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    for station in &data.pumping_stations {
        check_entry_precedes_exit(
            "system/pumping_stations.json",
            EntityLocator::Entity {
                entity_type: "PumpingStation",
                id: station.id.0,
            },
            station.entry_stage_id,
            station.exit_stage_id,
            ctx,
        );
    }

    for source in &data.non_controllable_sources {
        check_entry_precedes_exit(
            "system/non_controllable_sources.json",
            EntityLocator::Entity {
                entity_type: "NonControllableSource",
                id: source.id.0,
            },
            source.entry_stage_id,
            source.exit_stage_id,
            ctx,
        );
    }

    for contract in &data.energy_contracts {
        check_entry_precedes_exit(
            "system/energy_contracts.json",
            EntityLocator::Entity {
                entity_type: "EnergyContract",
                id: contract.id.0,
            },
            contract.entry_stage_id,
            contract.exit_stage_id,
            ctx,
        );
    }
}

/// A filling hydro's `filling.start_stage_id` must be a declared
/// study stage.
pub(super) fn check_filling_config(data: &ParsedData, ctx: &mut ValidationContext) {
    let study_stage_ids: HashSet<i32> = data
        .stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| s.id)
        .collect();

    for hydro in &data.hydros {
        if let Some(filling) = &hydro.filling
            && !study_stage_ids.contains(&filling.start_stage_id)
        {
            ctx.record_at(
                "system/hydros.json",
                EntityLocator::Labelled {
                    label: hydro.label(),
                },
                HydroDiagnostic::FillingStartStageUnknown {
                    hydro: hydro.label(),
                    start_stage_id: filling.start_stage_id,
                },
            );
        }
    }
}

/// Enforces the structural guards a filling hydro must satisfy beyond the
/// start-stage-validity check in [`check_filling_config`]. Each rejects an
/// ill-formed combination that would otherwise yield a meaningless or infeasible
/// `PreFilling`/`Filling`/`Operating` lifecycle, except guard 3, which warns:
///
/// 1. `filling.is_some()` ⟹ `entry_stage_id.is_some()` — a filling config needs an
///    entry to fill toward. The converse does NOT hold: a bare `entry_stage_id`
///    with no `filling` is a valid non-filling commissioning window. The forbidden
///    alternative — `filling` without an entry — leaves the reservoir filling toward
///    nothing.
/// 2. `start_stage_id < entry_stage_id` — else the `Filling` phase is empty.
/// 3. an `entry_stage_id` after the last study stage is accepted silently: the
///    plant fills through the case and ends at the storage it reached.
/// 4. the `filling_storage` seed lies in `[0, min_storage_hm3)` — strictly below
///    the dead volume. Equality with `min_storage_hm3` belongs to neither the
///    filling range nor the operating `.storage` range `[min_storage,
///    max_storage]`, so it is rejected.
/// 5. no `exit_stage_id` — a filling hydro is entry-only; an exit is ill-posed
///    for a state-carrying reservoir.
/// 6. `start_stage_id > 0` (a `PreFilling` phase exists) requires the seed `== 0`
///    (empty pit): `PreFilling` freezes storage at the seed before the dam
///    exists, so a nonzero seed asserts impounded water in a reservoir not yet
///    built. A nonzero seed is valid only mid-filling (`start_stage_id == 0`).
pub(super) fn check_filling_guards(data: &ParsedData, ctx: &mut ValidationContext) {
    let legacy_format = matches!(data.boundary_format, BoundaryFormat::Legacy(_));

    for hydro in &data.hydros {
        let locator = EntityLocator::Labelled {
            label: hydro.label(),
        };

        if hydro.filling.is_some() && hydro.entry_stage_id.is_none() {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::FillingWithoutEntry {
                    hydro: hydro.label(),
                },
            );
        }

        if let Some(filling) = &hydro.filling {
            let seed = data
                .initial_conditions
                .filling_storage
                .iter()
                .find(|s| s.hydro_id == hydro.id);

            if let Some(entry) = hydro.entry_stage_id
                && filling.start_stage_id >= entry
            {
                ctx.record_at(
                    "system/hydros.json",
                    locator.clone(),
                    HydroDiagnostic::FillingStartNotBeforeEntry {
                        hydro: hydro.label(),
                        start_stage_id: filling.start_stage_id,
                        entry_stage_id: entry,
                    },
                );
            }

            if let Some(seed) = seed
                && !(seed.value_hm3 >= 0.0 && seed.value_hm3 < hydro.min_storage_hm3)
            {
                ctx.record_at(
                    "system/hydros.json",
                    locator.clone(),
                    HydroDiagnostic::FillingSeedNotBelowDeadVolume {
                        hydro: hydro.label(),
                        legacy_format,
                        seed: seed.value_hm3,
                        min_storage_hm3: hydro.min_storage_hm3,
                    },
                );
            }

            if let Some(exit) = hydro.exit_stage_id {
                ctx.record_at(
                    "system/hydros.json",
                    locator.clone(),
                    HydroDiagnostic::FillingHydroHasExit {
                        hydro: hydro.label(),
                        exit_stage_id: exit,
                    },
                );
            }

            if filling.start_stage_id > 0
                && let Some(seed) = seed
                && seed.value_hm3 != 0.0
            {
                ctx.record_at(
                    "system/hydros.json",
                    locator.clone(),
                    HydroDiagnostic::FillingSeedNotEmpty {
                        hydro: hydro.label(),
                        legacy_format,
                        seed: seed.value_hm3,
                        start_stage_id: filling.start_stage_id,
                    },
                );
            }
        }
    }
}

/// The `storage` seed of a hydro without a `filling` configuration
/// lies in its `[min_storage_hm3, max_storage_hm3]`, within
/// [`envelope_tolerance`], a late-entry hydro included. Rejected, never
/// clamped: clamping would change the declared water without a diagnostic. A
/// hydro with inverted bounds is left to [`rules::SEMANTIC_HYDRO_STORAGE_BOUNDS_INVERTED`].
pub(super) fn check_initial_storage_range(data: &ParsedData, ctx: &mut ValidationContext) {
    let format = data.boundary_format;
    let legacy_format = matches!(format, BoundaryFormat::Legacy(_));
    let seed_by_hydro = storage_seed_by_hydro(data);
    for hydro in &data.hydros {
        let Some(&seed) = seed_by_hydro.get(&hydro.id) else {
            continue;
        };
        let (floor, ceiling) = (hydro.min_storage_hm3, hydro.max_storage_hm3);
        if hydro.filling.is_some() || floor > ceiling {
            continue;
        }
        if seed < floor - envelope_tolerance(floor) || seed > ceiling + envelope_tolerance(ceiling)
        {
            ctx.record_at(
                format.plant_values_file(),
                EntityLocator::Labelled {
                    label: hydro.label(),
                },
                HydroDiagnostic::InitialStorageOutOfRange {
                    hydro: hydro.label(),
                    legacy_format,
                    seed,
                    min_storage_hm3: floor,
                    max_storage_hm3: ceiling,
                },
            );
        }
    }
}

/// A seed sits in the array that holds its hydro's range check —
/// `filling_storage` for a hydro with a `filling` configuration, `storage` for
/// one without. Setup reads both arrays into the same storage state, so a seed
/// in the other array would escape both checks. The current-format reader routes
/// each seed by `filling`, so only the legacy format can disagree.
pub(super) fn check_initial_storage_array(data: &ParsedData, ctx: &mut ValidationContext) {
    if data.boundary_format == BoundaryFormat::Current {
        return;
    }
    let has_filling: HashMap<EntityId, bool> = data
        .hydros
        .iter()
        .map(|h| (h.id, h.filling.is_some()))
        .collect();
    let ic = &data.initial_conditions;
    for (seeds, for_filling) in [(&ic.storage, false), (&ic.filling_storage, true)] {
        for seed in seeds {
            let Some(&filling) = has_filling.get(&seed.hydro_id) else {
                continue;
            };
            if filling == for_filling {
                continue;
            }
            let hydro = hydro_label(&data.hydros, seed.hydro_id);
            let locator = EntityLocator::Labelled {
                label: hydro.clone(),
            };
            let diagnostic = if filling {
                HydroDiagnostic::FillingHydroSeedInStorage { hydro }
            } else {
                HydroDiagnostic::NonFillingHydroSeedInFillingStorage { hydro }
            };
            ctx.record_at("initial_conditions.json", locator, diagnostic);
        }
    }
}

/// Warning: a `storage` seed lies outside the storage bounds in force
/// at the end of the hydro's first operating study stage (the `hydro_bounds`
/// override, else the hydro's own). The seed is kept, so that stage must reach
/// the bound from its own inflow or release the excess; a minimum it cannot
/// reach makes its LP infeasible or buys the water at the inflow penalty.
pub(super) fn check_initial_storage_first_stage_bounds(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    let format = data.boundary_format;
    let legacy_format = matches!(format, BoundaryFormat::Legacy(_));
    let seed_by_hydro = storage_seed_by_hydro(data);
    let (study_stage_ids, bounds) = resolve_study_hydro_bounds(data);

    for (h_idx, hydro) in data.hydros.iter().enumerate() {
        let Some(&seed) = seed_by_hydro.get(&hydro.id) else {
            continue;
        };
        if hydro.filling.is_some() {
            continue;
        }
        let Some(t) = study_stage_ids
            .iter()
            .position(|&id| commissioning_active(hydro.entry_stage_id, hydro.exit_stage_id, id))
        else {
            continue;
        };
        let stage_id = study_stage_ids[t];
        let stage_bounds = bounds.hydro_bounds(h_idx, t);
        let floor = stage_bounds.min_storage_hm3;
        let ceiling = stage_bounds.max_storage_hm3;
        let diagnostic = if seed < floor - envelope_tolerance(floor) {
            HydroDiagnostic::InitialStorageBelowFirstStageMinimum {
                hydro: hydro.label(),
                legacy_format,
                seed,
                min_storage_hm3: floor,
                stage_id,
            }
        } else if seed > ceiling + envelope_tolerance(ceiling) {
            HydroDiagnostic::InitialStorageAboveFirstStageMaximum {
                hydro: hydro.label(),
                legacy_format,
                seed,
                max_storage_hm3: ceiling,
                stage_id,
            }
        } else {
            continue;
        };
        ctx.record_at(
            format.plant_values_file(),
            EntityLocator::Labelled {
                label: hydro.label(),
            },
            diagnostic,
        );
    }
}

fn storage_seed_by_hydro(data: &ParsedData) -> HashMap<EntityId, f64> {
    data.initial_conditions
        .storage
        .iter()
        .map(|s| (s.hydro_id, s.value_hm3))
        .collect()
}

/// The study stage ids and the hydro-only bounds table, indexed by position in
/// those ids, not by stage id.
fn resolve_study_hydro_bounds(data: &ParsedData) -> (Vec<i32>, ResolvedBounds) {
    let first_study_stage = data
        .stages
        .stages
        .iter()
        .position(|s| s.id >= 0)
        .unwrap_or(data.stages.stages.len());
    let study_stages = &data.stages.stages[first_study_stage..];
    let ids: Vec<i32> = study_stages.iter().map(|s| s.id).collect();
    let blocks_per_stage: Vec<usize> = study_stages.iter().map(|s| s.blocks.len()).collect();
    let bounds = resolve_bounds(
        &BoundsEntitySlices {
            hydros: &data.hydros,
            thermals: &[],
            lines: &[],
            pumping_stations: &[],
            contracts: &[],
        },
        ids.len(),
        StageIdResolver::from_study_stage_ids(&ids).index_map(),
        &BoundsOverrides {
            hydro: &data.hydro_bounds,
            thermal: &[],
            line: &[],
            pumping: &[],
            contract: &[],
        },
        &blocks_per_stage,
    );
    (ids, bounds)
}

/// Warning: a hydro's hard storage floor rises above the floor of the
/// storage it receives from the previous study stage. Skipped under `penalty`,
/// whose unbounded inflow slack always covers the rise; a stage receiving the
/// seed belongs to [`rules::SEMANTIC_INITIAL_STORAGE_OUTSIDE_FIRST_STAGE_BOUNDS`], which
/// warns under every method.
pub(super) fn check_rising_hard_storage_floor(data: &ParsedData, ctx: &mut ValidationContext) {
    if data.config.modeling.inflow_non_negativity.method == InflowNonNegativityMethod::Penalty {
        return;
    }
    let (ids, bounds) = resolve_study_hydro_bounds(data);
    let mut rises: Vec<(EntityLabel, i32, f64, f64)> = Vec::new();
    for (h_idx, hydro) in data.hydros.iter().enumerate() {
        for t in 1..ids.len() {
            let previous_min = bounds.hydro_bounds(h_idx, t - 1).min_storage_hm3;
            let IncomingStorageFloor::PredecessorFloor(incoming) =
                incoming_storage_floor(hydro, Some((ids[t - 1], previous_min)))
            else {
                continue;
            };
            let floor =
                hard_storage_floor(hydro, ids[t], bounds.hydro_bounds(h_idx, t).min_storage_hm3);
            if floor > incoming + envelope_tolerance(incoming) {
                rises.push((hydro.label(), ids[t], floor, incoming));
            }
        }
    }
    if rises.is_empty() {
        return;
    }
    rises.sort_by_key(|(hydro, stage_id, _, _)| (hydro.id().0, *stage_id));
    ctx.record(
        "constraints/hydro_bounds.parquet",
        None::<String>,
        HydroDiagnostic::HardStorageFloorRises { rises },
    );
}

/// Warns on a positive `hydro_bounds` `min_outflow_m3s` at a `PreFilling` stage, which
/// the model ignores.
pub(super) fn check_prefilling_min_outflow_override(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    let declared: HashMap<EntityId, &Hydro> = data.hydros.iter().map(|h| (h.id, h)).collect();
    let mut ignored: BTreeMap<(i32, i32), f64> = BTreeMap::new();
    for row in &data.hydro_bounds {
        let Some(min_outflow) = row.min_outflow_m3s.filter(|&value| value > 0.0) else {
            continue;
        };
        let Some(hydro) = declared.get(&row.hydro_id) else {
            continue;
        };
        let phase = filling_phase(
            hydro.filling.as_ref(),
            hydro.entry_stage_id,
            hydro.exit_stage_id,
            row.stage_id,
        );
        if phase == Phase::PreFilling {
            let largest = ignored
                .entry((row.hydro_id.0, row.stage_id))
                .or_insert(min_outflow);
            *largest = largest.max(min_outflow);
        }
    }
    if ignored.is_empty() {
        return;
    }
    ctx.record(
        "constraints/hydro_bounds.parquet",
        None::<String>,
        HydroDiagnostic::PrefillingMinOutflowIgnored {
            ignored: ignored
                .into_iter()
                .map(|((hydro_id, stage_id), min_outflow)| {
                    (
                        hydro_label(&data.hydros, EntityId(hydro_id)),
                        stage_id,
                        min_outflow,
                    )
                })
                .collect(),
        },
    );
}

/// `hydro_geometry.parquet`'s `volume_hm3` is strictly increasing,
/// and `height_m`/`area_km2` are non-decreasing (within a relative tolerance),
/// per hydro.
pub(super) fn check_geometry_monotonicity(data: &ParsedData, ctx: &mut ValidationContext) {
    if data.hydro_geometry.is_empty() {
        return;
    }

    let mut i = 0;
    let rows = &data.hydro_geometry;

    while i < rows.len() {
        let current_hydro_id = rows[i].hydro_id.0;
        let group_start = i;

        // Rows are sorted by hydro_id then volume_hm3 — group detection relies on it.
        while i < rows.len() && rows[i].hydro_id.0 == current_hydro_id {
            i += 1;
        }
        let group = &rows[group_start..i];
        let hydro = hydro_label(&data.hydros, EntityId(current_hydro_id));
        let locator = EntityLocator::Labelled {
            label: hydro.clone(),
        };

        for pair in group.windows(2) {
            let prev = &pair[0];
            let curr = &pair[1];

            // `volume_hm3` stays a raw strict comparison, deliberately not
            // tolerance-shifted like `height_m`/`area_km2` below: a duplicate
            // volume between two distinct rows is a real data error (a
            // vertical, non-function segment of the V-H curve), never a
            // round-off artifact — these are direct parquet field reads with
            // no arithmetic upstream, so there is no computed-vs-computed
            // residual for a tolerance to absorb.
            if curr.volume_hm3 <= prev.volume_hm3 {
                ctx.record_at(
                    "system/hydro_geometry.parquet",
                    locator.clone(),
                    HydroDiagnostic::GeometryVolumeNotIncreasing {
                        hydro: hydro.clone(),
                        previous_volume_hm3: prev.volume_hm3,
                        volume_hm3: curr.volume_hm3,
                    },
                );
            }

            let height_tolerance = envelope_tolerance(prev.height_m);
            if curr.height_m < prev.height_m - height_tolerance {
                ctx.record_at(
                    "system/hydro_geometry.parquet",
                    locator.clone(),
                    HydroDiagnostic::GeometryHeightDecreasing {
                        hydro: hydro.clone(),
                        previous_height_m: prev.height_m,
                        height_m: curr.height_m,
                    },
                );
            }

            let area_tolerance = envelope_tolerance(prev.area_km2);
            if curr.area_km2 < prev.area_km2 - area_tolerance {
                ctx.record_at(
                    "system/hydro_geometry.parquet",
                    locator.clone(),
                    HydroDiagnostic::GeometryAreaDecreasing {
                        hydro: hydro.clone(),
                        previous_area_km2: prev.area_km2,
                        area_km2: curr.area_km2,
                    },
                );
            }
        }
    }
}

/// Hydros with `evaporation_coefficients_mm` require geometry rows in
/// `hydro_geometry.parquet` (area-volume curve for linearization).
pub(super) fn check_evaporation_geometry_coverage(data: &ParsedData, ctx: &mut ValidationContext) {
    let geometry_hydro_ids: HashSet<i32> =
        data.hydro_geometry.iter().map(|r| r.hydro_id.0).collect();

    for hydro in &data.hydros {
        if hydro.evaporation_coefficients_mm.is_some() && !geometry_hydro_ids.contains(&hydro.id.0)
        {
            ctx.record_at(
                "system/hydros.json",
                EntityLocator::Labelled {
                    label: hydro.label(),
                },
                HydroDiagnostic::EvaporationWithoutGeometry {
                    hydro: hydro.label(),
                },
            );
        }
    }
}

/// Each computed-FPHA hydro's geometry volumes cover its storage range.
pub(super) fn check_fpha_geometry_coverage(data: &ParsedData, ctx: &mut ValidationContext) {
    let computed_hydro_ids: HashSet<i32> = data
        .production_models
        .iter()
        .filter(|config| config.uses_computed_fpha())
        .map(|config| config.hydro_id.0)
        .collect();
    if computed_hydro_ids.is_empty() {
        return;
    }

    let mut geometry_ranges: HashMap<i32, (f64, f64)> = HashMap::new();
    for row in &data.hydro_geometry {
        let (min, max) = geometry_ranges
            .entry(row.hydro_id.0)
            .or_insert((row.volume_hm3, row.volume_hm3));
        *min = min.min(row.volume_hm3);
        *max = max.max(row.volume_hm3);
    }

    for hydro in &data.hydros {
        if !computed_hydro_ids.contains(&hydro.id.0) {
            continue;
        }
        let Some(&(geometry_min, geometry_max)) = geometry_ranges.get(&hydro.id.0) else {
            continue;
        };
        if !range_covers(
            geometry_min,
            geometry_max,
            hydro.min_storage_hm3,
            hydro.max_storage_hm3,
        ) {
            ctx.record_at(
                "system/hydro_geometry.parquet",
                EntityLocator::Labelled {
                    label: hydro.label(),
                },
                HydroDiagnostic::FphaGeometryDoesNotCoverStorage {
                    hydro: hydro.label(),
                    geometry_min_hm3: geometry_min,
                    geometry_max_hm3: geometry_max,
                    min_storage_hm3: hydro.min_storage_hm3,
                    max_storage_hm3: hydro.max_storage_hm3,
                },
            );
        }
    }
}

/// Every (hydro, stage) has at least 1 FPHA plane, and each
/// plane's `gamma_v >= 0` / `gamma_s <= 0`.
pub(super) fn check_fpha_constraints(data: &ParsedData, ctx: &mut ValidationContext) {
    if data.fpha_hyperplanes.is_empty() {
        return;
    }

    for row in &data.fpha_hyperplanes {
        if row.gamma_v < 0.0 {
            let hydro = hydro_label(&data.hydros, row.hydro_id);
            ctx.record_at(
                "system/fpha_hyperplanes.parquet",
                EntityLocator::Labelled {
                    label: hydro.clone(),
                },
                HydroDiagnostic::FphaVolumeCoefficientNegative {
                    hydro,
                    stage_id: row.stage_id,
                    plane_id: row.plane_id,
                    gamma_v: row.gamma_v,
                },
            );
        }

        if row.gamma_s > 0.0 {
            let hydro = hydro_label(&data.hydros, row.hydro_id);
            ctx.record_at(
                "system/fpha_hyperplanes.parquet",
                EntityLocator::Labelled {
                    label: hydro.clone(),
                },
                HydroDiagnostic::FphaSpillageCoefficientPositive {
                    hydro,
                    stage_id: row.stage_id,
                    plane_id: row.plane_id,
                    gamma_s: row.gamma_s,
                },
            );
        }
    }

    let rows = &data.fpha_hyperplanes;
    let mut i = 0;

    while i < rows.len() {
        let current_hydro_id = rows[i].hydro_id.0;
        let current_stage_id = rows[i].stage_id;
        let group_start = i;

        while i < rows.len()
            && rows[i].hydro_id.0 == current_hydro_id
            && rows[i].stage_id == current_stage_id
        {
            i += 1;
        }

        let plane_count = i - group_start;

        if plane_count < 1 {
            let hydro = hydro_label(&data.hydros, EntityId(current_hydro_id));
            ctx.record_at(
                "system/fpha_hyperplanes.parquet",
                EntityLocator::Labelled {
                    label: hydro.clone(),
                },
                HydroDiagnostic::FphaStageWithoutPlanes {
                    hydro,
                    stage_id: current_stage_id,
                },
            );
        }
    }
}

/// Warning: a non-default `tailrace_flow` on a hydro that selects
/// FPHA at no study stage.
pub(super) fn check_tailrace_flow_effect(data: &ParsedData, ctx: &mut ValidationContext) {
    for hydro in &data.hydros {
        if hydro.tailrace_flow == TailraceFlow::default() {
            continue;
        }
        let uses_fpha = data
            .production_models
            .iter()
            .find(|config| config.hydro_id == hydro.id)
            .is_some_and(|config| {
                data.stages
                    .stages
                    .iter()
                    .filter(|stage| stage.id >= 0)
                    .any(|stage| config.uses_fpha_at(stage))
            });
        if uses_fpha {
            continue;
        }
        ctx.record_at(
            "system/hydros.json",
            EntityLocator::Labelled {
                label: hydro.label(),
            },
            HydroDiagnostic::TailraceFlowNoEffect {
                hydro: hydro.label(),
            },
        );
    }
}

/// Unit group `id` uniqueness within its own plant ([`rules::UNIT_GROUP_DUPLICATE_ID`],
/// ids are plant-scoped — a `HashSet` rebuilt per hydro, never hoisted above
/// the loop); per-group turbined/generation bound consistency
/// ([`rules::UNIT_GROUP_BOUNDS_INVERTED`]); the sum of group maxima against the
/// plant's own declared value ([`rules::UNIT_GROUP_MAXIMA_EXCEED_PLANT`],
/// entity declaration only — a per-stage `hydro_bounds` override is not
/// checked here); and, in the OPPOSITE direction, the sum of group minima
/// against the plant's own declared value ([`rules::UNIT_GROUP_MINIMA_BELOW_PLANT`] —
/// the plant's declared floor must be reachable by summing its groups' own
/// floors, `Σ ≥ declared`, never `Σ ≤ declared` as
/// [`rules::UNIT_GROUP_MAXIMA_EXCEED_PLANT`] checks for the ceiling). Per-group
/// turbined bound sign is rejected earlier, at parse time, by
/// `hydros.rs::validate_unit_groups` — `validate_schema` aborts
/// all-or-nothing before a negative value ever reaches this Layer-5 check, so
/// it is not re-checked here. Mirrors the plant's turbined-only sign guard:
/// `min_generation_mw`/`max_generation_mw` are unchecked for sign at both
/// plant and group level, inherited, not introduced here. A group's `bus_id`
/// reference is Layer 3's `referential::check_hydro_references`, not this
/// function — duplicating it here would split the hydro bus check across two
/// message shapes.
pub(super) fn check_hydro_unit_groups(data: &ParsedData, ctx: &mut ValidationContext) {
    for hydro in &data.hydros {
        let locator = EntityLocator::Labelled {
            label: hydro.label(),
        };

        let mut seen_group_ids: HashSet<i32> = HashSet::new();
        for group in &hydro.unit_groups {
            if !seen_group_ids.insert(group.id.0) {
                ctx.record_at(
                    "system/hydros.json",
                    locator.clone(),
                    HydroDiagnostic::UnitGroupDuplicateId {
                        hydro: hydro.label(),
                        unit_group_id: group.id.0,
                    },
                );
            }
        }

        for group in &hydro.unit_groups {
            let group_locator = EntityLocator::UnitGroup {
                hydro: hydro.label(),
                unit_group_id: group.id.0,
            };

            if group.min_turbined_m3s > group.max_turbined_m3s {
                ctx.record_at(
                    "system/hydros.json",
                    group_locator.clone(),
                    HydroDiagnostic::UnitGroupTurbinedBoundsInverted {
                        hydro: hydro.label(),
                        unit_group_id: group.id.0,
                        min_turbined_m3s: group.min_turbined_m3s,
                        max_turbined_m3s: group.max_turbined_m3s,
                    },
                );
            }

            if group.min_generation_mw > group.max_generation_mw {
                ctx.record_at(
                    "system/hydros.json",
                    group_locator.clone(),
                    HydroDiagnostic::UnitGroupGenerationBoundsInverted {
                        hydro: hydro.label(),
                        unit_group_id: group.id.0,
                        min_generation_mw: group.min_generation_mw,
                        max_generation_mw: group.max_generation_mw,
                    },
                );
            }
        }

        let turbined_sum: f64 = hydro.unit_groups.iter().map(|g| g.max_turbined_m3s).sum();
        let turbined_tolerance = envelope_tolerance(hydro.max_turbined_m3s);
        if turbined_sum > hydro.max_turbined_m3s + turbined_tolerance {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::UnitGroupTurbinedMaximaExceedPlant {
                    hydro: hydro.label(),
                    unit_group_sum_m3s: turbined_sum,
                    unit_group_count: hydro.unit_groups.len(),
                    plant_max_turbined_m3s: hydro.max_turbined_m3s,
                },
            );
        }

        let generation_sum: f64 = hydro.unit_groups.iter().map(|g| g.max_generation_mw).sum();
        let generation_tolerance = envelope_tolerance(hydro.max_generation_mw);
        if generation_sum > hydro.max_generation_mw + generation_tolerance {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::UnitGroupGenerationMaximaExceedPlant {
                    hydro: hydro.label(),
                    unit_group_sum_mw: generation_sum,
                    unit_group_count: hydro.unit_groups.len(),
                    plant_max_generation_mw: hydro.max_generation_mw,
                },
            );
        }

        // Flipped direction vs the maxima check above: the plant's declared
        // MINIMUM is a floor its unit groups must be able to reach, `Σ ≥
        // declared`, so the violation condition is `sum < declared - tolerance`
        // — the mirror of that check's `sum > declared + tolerance` ceiling.
        let min_turbined_sum: f64 = hydro.unit_groups.iter().map(|g| g.min_turbined_m3s).sum();
        let min_turbined_tolerance = envelope_tolerance(hydro.min_turbined_m3s);
        if min_turbined_sum < hydro.min_turbined_m3s - min_turbined_tolerance {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::UnitGroupTurbinedMinimaBelowPlant {
                    hydro: hydro.label(),
                    unit_group_sum_m3s: min_turbined_sum,
                    unit_group_count: hydro.unit_groups.len(),
                    plant_min_turbined_m3s: hydro.min_turbined_m3s,
                },
            );
        }

        let min_generation_sum: f64 = hydro.unit_groups.iter().map(|g| g.min_generation_mw).sum();
        let min_generation_tolerance = envelope_tolerance(hydro.min_generation_mw);
        if min_generation_sum < hydro.min_generation_mw - min_generation_tolerance {
            ctx.record_at(
                "system/hydros.json",
                locator.clone(),
                HydroDiagnostic::UnitGroupGenerationMinimaBelowPlant {
                    hydro: hydro.label(),
                    unit_group_sum_mw: min_generation_sum,
                    unit_group_count: hydro.unit_groups.len(),
                    plant_min_generation_mw: hydro.min_generation_mw,
                },
            );
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
mod tests {
    use super::super::validate_semantic_hydro_thermal;
    use super::{check_filling_guards, check_hydro_bounds, check_initial_storage_array};
    use crate::FphaHyperplaneRow;
    use crate::constraints::HydroBoundsRow;
    use crate::legacy::post_study_stages::PostStudyFormat;
    use crate::test_support::*;
    use crate::validation::referential::EntityLocator;
    use crate::validation::schema::{BoundaryFormat, ParsedData};
    use crate::validation::{ErrorKind, ValidationContext, ValidationEntry};
    use novomodelo_core::{DiversionChannel, EntityLabel};

    fn named(mut hydro: Hydro, name: &str) -> Hydro {
        hydro.name = name.to_string();
        hydro
    }

    // ── Cascade acyclicity tests ───────────────────────────────────────────────

    /// Given an acyclic cascade A -> B -> C (all have downstream_id pointing to next),
    /// no errors are produced.
    #[test]
    fn test_cascade_acyclic_valid() {
        let hydros = vec![
            make_hydro(1, Some(2)), // 1 -> 2
            make_hydro(2, Some(3)), // 2 -> 3
            make_hydro(3, None),    // root (no downstream)
        ];
        let data = make_data(hydros, vec![], vec![], make_stages(vec![0]), vec![], vec![]);
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid acyclic cascade should produce no errors, got: {:?}",
            ctx.errors()
        );
    }

    /// Given a cycle A -> B -> C -> A, exactly one CycleDetected error is produced.
    #[test]
    fn test_cascade_cycle_detected() {
        let hydros = vec![
            named(make_hydro(1, Some(2)), "FURNAS"),  // 1 -> 2
            named(make_hydro(2, Some(3)), "ITAIPU"),  // 2 -> 3
            named(make_hydro(3, Some(1)), "TUCURUI"), // 3 -> 1 (cycle!)
        ];
        let data = make_data(hydros, vec![], vec![], make_stages(vec![0]), vec![], vec![]);
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"hydro cascade contains a cycle involving: [Hydro "FURNAS" (id=1), Hydro "ITAIPU" (id=2), Hydro "TUCURUI" (id=3)]"#,
        );
        assert!(ctx.has_errors(), "cycle should produce errors");
        let cycle_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::CycleDetected)
            .collect();
        assert!(
            !cycle_errors.is_empty(),
            "should have at least one CycleDetected error"
        );
    }

    /// Empty hydro list produces no cascade errors.
    #[test]
    fn test_cascade_empty_hydros() {
        let data = make_data(vec![], vec![], vec![], make_stages(vec![0]), vec![], vec![]);
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    // ── Hydro storage bounds tests ────────────────────────────────────────────

    /// min_storage > max_storage produces one InvalidValue error naming hydro 5
    /// and "storage" in the message.
    #[test]
    fn test_hydro_storage_min_greater_than_max() {
        let mut hydro = make_hydro(5, None);
        hydro.name = "FURNAS".to_string();
        hydro.min_storage_hm3 = 200.0;
        hydro.max_storage_hm3 = 100.0;
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(relevant.len(), 1, "exactly 1 InvalidValue error expected");
        let msg = &relevant[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=5)"#),
            "message should name hydro 5, got: {msg}"
        );
        assert!(
            msg.contains("storage"),
            "message should contain 'storage', got: {msg}"
        );
    }

    #[test]
    fn storage_bound_messages_cite_name_and_id_and_share_one_grouping_key() {
        let inverted = |id: i32, name: &str| {
            let mut hydro = make_hydro(id, None);
            hydro.name = name.to_string();
            hydro.min_storage_hm3 = 200.5;
            hydro.max_storage_hm3 = 100.0;
            hydro
        };
        let data = make_data(
            vec![inverted(6, "FURNAS 2"), inverted(124, "LAJES")],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let messages: Vec<String> = ctx
            .errors()
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .map(|e| e.message())
            .collect();
        assert_eq!(
            messages,
            [
                "Hydro \"FURNAS 2\" (id=6): min_storage_hm3 (200.5) > max_storage_hm3 (100); \
                 storage bounds are inconsistent",
                "Hydro \"LAJES\" (id=124): min_storage_hm3 (200.5) > max_storage_hm3 (100); \
                 storage bounds are inconsistent",
            ]
        );
    }

    /// min_storage == max_storage (run-of-river) produces no error.
    #[test]
    fn test_hydro_storage_equal_bounds_valid() {
        let mut hydro = make_hydro(1, None);
        hydro.min_storage_hm3 = 500.0;
        hydro.max_storage_hm3 = 500.0;
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "equal storage bounds should be valid, got: {:?}",
            ctx.errors()
        );
    }

    // ── Hydro turbine bounds tests ────────────────────────────────────────────

    /// min_turbined > max_turbined produces exactly one PLANT-LEVEL InvalidValue
    /// error. Declares an explicit unit group with bounds that satisfy
    /// `UNIT_GROUP_BOUNDS_INVERTED` and `UNIT_GROUP_MAXIMA_EXCEED_PLANT` on their own and
    /// carries no `hydro_unit_group_bounds` override row, so
    /// `SEMANTIC_BOUND_ROW_RAISES_GROUP_CAPACITY` (the only rule that checks the GROUP's
    /// own bounds against an override) has nothing to inspect and does not fire.
    /// `UNIT_GROUP_MINIMA_BELOW_PLANT` (Σ group min ≥ plant min) still fires as a
    /// mathematical consequence, not a fixture bug: `UNIT_GROUP_MAXIMA_EXCEED_PLANT` caps
    /// the group's own max at the plant's max (100), `UNIT_GROUP_BOUNDS_INVERTED` caps
    /// the group's own min at its own max, so the group's min can never
    /// reach the plant's inconsistent min (500) — both findings are
    /// legitimately true of this deliberately-broken plant.
    #[test]
    fn test_hydro_turbine_min_greater_than_max() {
        let mut hydro = make_hydro(2, None);
        hydro.name = "FURNAS".to_string();
        hydro.min_turbined_m3s = 500.0;
        hydro.max_turbined_m3s = 100.0;
        hydro.unit_groups = vec![make_unit_group(1, 1, 0.0, 1000.0, 0.0, 100.0)];
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=2): unit group min_turbined_m3s sums to 0 across 1 unit groups, below the plant's own min_turbined_m3s (500); the plant's declared minimum is a floor its unit groups must be able to cover"#,
        );
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=2): min_turbined_m3s (500) > max_turbined_m3s (100); turbine bounds are inconsistent"#,
        );
        assert!(ctx.has_errors());
        let turbine_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        let plant_level: Vec<_> = turbine_errors
            .iter()
            .filter(|e| !e.message().contains("unit group"))
            .collect();
        assert_eq!(
            plant_level.len(),
            1,
            "expected exactly 1 plant-level InvalidValue error, got: {:?}",
            turbine_errors
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        assert!(
            plant_level[0]
                .message()
                .contains(r#"Hydro "FURNAS" (id=2)"#),
            "message should contain 'Hydro 2', got: {}",
            plant_level[0].message()
        );
        let group_level: Vec<_> = turbine_errors
            .iter()
            .filter(|e| e.message().contains("unit group"))
            .collect();
        assert_eq!(
            group_level.len(),
            1,
            "UNIT_GROUP_MINIMA_BELOW_PLANT must also fire — the group's own bounds provably cannot \
             reach the plant's inconsistent minimum, got: {:?}",
            turbine_errors
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        assert!(
            group_level[0].message().contains("min_turbined_m3s"),
            "the companion group-level finding must be the turbined floor, got: {}",
            group_level[0].message()
        );
    }

    // ── Hydro outflow bounds tests ────────────────────────────────────────────

    /// When max_outflow_m3s is None, no outflow bound error is produced even if
    /// min_outflow_m3s has any value.
    #[test]
    fn test_hydro_outflow_no_max_no_error() {
        let mut hydro = make_hydro(3, None);
        hydro.min_outflow_m3s = 999.0;
        hydro.max_outflow_m3s = None;
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    /// When max_outflow_m3s is Some but min > max, one InvalidValue error is produced.
    #[test]
    fn test_hydro_outflow_min_greater_than_max() {
        let mut hydro = make_hydro(4, None);
        hydro.name = "FURNAS".to_string();
        hydro.min_outflow_m3s = 500.0;
        hydro.max_outflow_m3s = Some(300.0);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=4): min_outflow_m3s (500) > max_outflow_m3s (300); outflow bounds are inconsistent"#,
        );
        assert!(ctx.has_errors());
    }

    // ── Hydro spillage bounds tests ───────────────────────────────────────────

    fn spillage_bounds_errors(
        spillage_bounds: &[(&str, Option<f64>, Option<f64>)],
    ) -> ValidationContext {
        let hydros = spillage_bounds
            .iter()
            .zip(1..)
            .map(|(&(name, min, max), id)| {
                let mut hydro = make_hydro(id, None);
                hydro.name = name.to_string();
                hydro.min_spillage_m3s = min;
                hydro.max_spillage_m3s = max;
                hydro
            })
            .collect();
        let data = make_data(hydros, vec![], vec![], make_stages(vec![0]), vec![], vec![]);
        let mut ctx = ValidationContext::new();
        check_hydro_bounds(&data, &mut ctx);
        ctx
    }

    #[test]
    fn test_hydro_spillage_min_greater_than_max() {
        let ctx = spillage_bounds_errors(&[("FURNAS", Some(10.0), Some(5.0))]);
        let errors = ctx.errors();
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert_eq!(
            crate::validation::rules::SEMANTIC_HYDRO_SPILLAGE_BOUNDS_INVERTED.id,
            "semantic.5a.69"
        );
        assert_eq!(errors[0].kind(), ErrorKind::InvalidValue);
        assert!(
            errors[0]
                .message()
                .contains("min_spillage_m3s (10) > max_spillage_m3s (5)"),
            "got: {}",
            errors[0].message()
        );
    }

    #[test]
    fn test_hydro_spillage_one_sided_or_equal_no_error() {
        let ctx = spillage_bounds_errors(&[
            ("FURNAS", Some(10.0), None),
            ("ITAIPU", None, Some(5.0)),
            ("TUCURUI", Some(5.0), Some(5.0)),
        ]);
        assert!(!ctx.has_errors(), "got: {:?}", ctx.errors());
    }

    #[test]
    fn test_hydro_spillage_inversion_reports_every_hydro() {
        let ctx = spillage_bounds_errors(&[
            ("FURNAS", Some(10.0), Some(5.0)),
            ("ITAIPU", Some(8.0), Some(2.0)),
        ]);
        let errors = ctx.errors();
        assert_eq!(errors.len(), 2, "got: {errors:?}");
        assert_eq!(errors[0].entity.as_deref(), Some("Hydro \"FURNAS\" (id=1)"));
        assert_eq!(errors[1].entity.as_deref(), Some("Hydro \"ITAIPU\" (id=2)"));
    }

    // ── Diversion requires channel tests ──────────────────────────────────────

    /// A `min_diversion_m3s` override on a hydro declaring no `diversion` channel
    /// emits exactly one InvalidValue finding naming the hydro and the column.
    #[test]
    fn test_min_diversion_without_channel_emits_one_finding() {
        let mut hydro = make_hydro(7, None);
        hydro.name = "FURNAS".to_string();
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![HydroBoundsRow {
            hydro_id: EntityId::from(7),
            stage_id: 0,
            min_diversion_m3s: Some(5.0),
            ..Default::default()
        }];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);

        let findings: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::InvalidValue && e.message().contains("min_diversion_m3s")
            })
            .collect();
        assert_eq!(
            findings.len(),
            1,
            "expected exactly one min_diversion_m3s finding, got: {:?}",
            ctx.errors()
        );
        assert!(
            findings[0].message().contains(r#"Hydro "FURNAS" (id=7)"#),
            "message should name hydro 7, got: {}",
            findings[0].message()
        );
    }

    #[test]
    fn test_min_diversion_zero_without_channel_emits_no_finding() {
        let hydro = make_hydro(7, None);
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![HydroBoundsRow {
            hydro_id: EntityId::from(7),
            stage_id: 0,
            min_diversion_m3s: Some(0.0),
            ..Default::default()
        }];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);

        assert!(
            !ctx.errors()
                .iter()
                .any(|e| e.message().contains("min_diversion_m3s")),
            "a zero floor resolves the channel-less diversion column to [0, 0] (feasible), \
             so it must not be rejected, got: {:?}",
            ctx.errors()
        );
    }

    /// The same override on a hydro that DOES declare a diversion channel emits
    /// no finding.
    #[test]
    fn test_min_diversion_with_channel_emits_no_finding() {
        let mut hydro = make_hydro(7, None);
        hydro.diversion = Some(DiversionChannel {
            downstream_id: EntityId::from(9),
            max_flow_m3s: Some(10.0),
        });
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![HydroBoundsRow {
            hydro_id: EntityId::from(7),
            stage_id: 0,
            min_diversion_m3s: Some(5.0),
            ..Default::default()
        }];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);

        assert!(
            !ctx.errors()
                .iter()
                .any(|e| e.message().contains("min_diversion_m3s")),
            "a hydro with a declared diversion channel should not trigger the \
             no-channel finding, got: {:?}",
            ctx.errors()
        );
    }

    fn diversion_findings(
        name: &str,
        row: HydroBoundsRow,
        channel: Option<DiversionChannel>,
    ) -> Vec<String> {
        let mut hydro = make_hydro(7, None);
        hydro.name = name.to_string();
        hydro.diversion = channel;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![row];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx.errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue && e.message().contains("diversion"))
            .map(|e| e.message().clone())
            .collect()
    }

    #[test]
    fn test_max_diversion_without_channel_is_rejected() {
        let findings = diversion_findings(
            "FURNAS",
            HydroBoundsRow {
                hydro_id: EntityId::from(7),
                stage_id: 0,
                max_diversion_m3s: Some(25.0),
                ..Default::default()
            },
            None,
        );
        assert!(
            findings.iter().any(|e| e == r#"Hydro "FURNAS" (id=7): hydro_bounds row at stage_id=0 sets max_diversion_m3s=25, but the hydro declares no diversion channel; without a channel the diversion column is [0, 0]"#),
            "{findings:?}"
        );
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert!(
            findings[0].contains(r#"Hydro "FURNAS" (id=7)"#)
                && findings[0].contains("max_diversion_m3s")
        );
    }

    #[test]
    fn test_max_diversion_without_channel_on_block_row_is_rejected() {
        let findings = diversion_findings(
            "FURNAS",
            HydroBoundsRow {
                hydro_id: EntityId::from(7),
                stage_id: 0,
                block_id: Some(0),
                max_diversion_m3s: Some(25.0),
                ..Default::default()
            },
            None,
        );
        assert!(
            findings.iter().any(|e| e == r#"Hydro "FURNAS" (id=7): hydro_bounds row at stage_id=0 block_id=0 sets max_diversion_m3s=25, but the hydro declares no diversion channel; without a channel the diversion column is [0, 0]"#),
            "{findings:?}"
        );
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert!(findings[0].contains("block_id=0"), "got: {}", findings[0]);
    }

    #[test]
    fn test_zero_max_diversion_without_channel_is_accepted() {
        let findings = diversion_findings(
            "FURNAS",
            HydroBoundsRow {
                hydro_id: EntityId::from(7),
                stage_id: 0,
                max_diversion_m3s: Some(0.0),
                ..Default::default()
            },
            None,
        );
        assert!(findings.is_empty(), "got: {findings:?}");
    }

    #[test]
    fn test_max_diversion_with_channel_is_accepted() {
        let findings = diversion_findings(
            "FURNAS",
            HydroBoundsRow {
                hydro_id: EntityId::from(7),
                stage_id: 0,
                max_diversion_m3s: Some(25.0),
                ..Default::default()
            },
            Some(DiversionChannel {
                downstream_id: EntityId::from(9),
                max_flow_m3s: Some(10.0),
            }),
        );
        assert!(findings.is_empty(), "got: {findings:?}");
    }

    #[test]
    fn test_min_and_max_diversion_without_channel_give_one_finding_each() {
        let findings = diversion_findings(
            "FURNAS",
            HydroBoundsRow {
                hydro_id: EntityId::from(7),
                stage_id: 0,
                min_diversion_m3s: Some(5.0),
                max_diversion_m3s: Some(25.0),
                ..Default::default()
            },
            None,
        );
        assert!(
            findings.iter().any(|e| e == r#"Hydro "FURNAS" (id=7): hydro_bounds row at stage_id=0 sets min_diversion_m3s=5, but the hydro declares no diversion channel; without a channel the diversion column is [0, 0]"#),
            "{findings:?}"
        );
        assert_eq!(findings.len(), 2, "got: {findings:?}");
        assert!(findings.iter().any(|m| m.contains("min_diversion_m3s")));
        assert!(findings.iter().any(|m| m.contains("max_diversion_m3s")));
    }

    // ── Lifecycle consistency tests ───────────────────────────────────────────

    /// Hydro with entry >= exit produces one InvalidValue error.
    #[test]
    fn test_hydro_lifecycle_entry_gte_exit() {
        let mut hydro = make_hydro(7, None);
        hydro.name = "FURNAS".to_string();
        hydro.entry_stage_id = Some(10);
        hydro.exit_stage_id = Some(5);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=7): entry_stage_id (10) >= exit_stage_id (5); entry must precede exit"#,
        );
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        assert!(
            errors.iter().any(|e| e.kind() == ErrorKind::InvalidValue),
            "should have InvalidValue error for lifecycle"
        );
    }

    #[test]
    fn test_thermal_lifecycle_entry_gte_exit() {
        let mut thermal = make_thermal(3, 0.0, 100.0);
        thermal.name = "ANGRA 1".to_string();
        thermal.entry_stage_id = Some(10);
        thermal.exit_stage_id = Some(5);
        let data = make_data(
            vec![],
            vec![thermal],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Thermal "ANGRA 1" (id=3): entry_stage_id (10) >= exit_stage_id (5); entry must precede exit"#,
        );
    }

    /// An entity with only `entry_stage_id` set (no exit) produces no lifecycle
    /// ordering error. A line carries the generic `entry/exit` ordering check
    /// without the hydro-specific filling guards, isolating the ordering-only
    /// assertion from them.
    #[test]
    fn test_lifecycle_only_entry_no_error() {
        let line = make_windowed_line(8, Some(5), None);
        let data = make_data(
            vec![make_hydro(1, None), make_hydro(2, None)],
            vec![],
            vec![line],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "only entry_stage_id set should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    /// An entity with valid `entry < exit` produces no lifecycle ordering error.
    /// A line is the carrier (see [`test_lifecycle_only_entry_no_error`]): the
    /// generic ordering check accepts a window with `entry < exit`, while a hydro
    /// with both fields would be rejected as entry-only.
    #[test]
    fn test_lifecycle_valid() {
        let line = make_windowed_line(9, Some(0), Some(10));
        let data = make_data(
            vec![make_hydro(1, None), make_hydro(2, None)],
            vec![],
            vec![line],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    // ── Commissioning hygiene: ordering parity + applied-window silence ────────

    use novomodelo_core::entities::{EnergyContract, NonControllableSource, PumpingStation};
    use novomodelo_core::{EntityId, Line};

    /// Build a `PumpingStation` with the given entry/exit commissioning window.
    fn make_pumping_lc(id: i32, entry: Option<i32>, exit: Option<i32>) -> PumpingStation {
        let mut station = make_pumping_station(id, 1, 1, 2);
        station.name = format!("Pump_{id}");
        station.entry_stage_id = entry;
        station.exit_stage_id = exit;
        station
    }

    /// Build a `NonControllableSource` with the given entry/exit window.
    fn make_ncs_lc(id: i32, entry: Option<i32>, exit: Option<i32>) -> NonControllableSource {
        let mut ncs = make_ncs(id, 1);
        ncs.name = format!("NCS_{id}");
        ncs.entry_stage_id = entry;
        ncs.exit_stage_id = exit;
        ncs.max_generation_mw = 300.0;
        ncs.curtailment_cost = 0.01;
        ncs
    }

    /// Build an `EnergyContract` with the given entry/exit window.
    fn make_contract_lc(id: i32, entry: Option<i32>, exit: Option<i32>) -> EnergyContract {
        let mut contract = make_contract(id, 1);
        contract.name = format!("Contract_{id}");
        contract.entry_stage_id = entry;
        contract.exit_stage_id = exit;
        contract.price_per_mwh = 200.0;
        contract.max_mw = 1000.0;
        contract
    }

    /// A pumping station with entry >= exit produces an InvalidValue error citing
    /// `system/pumping_stations.json`.
    #[test]
    fn test_pumping_lifecycle_entry_gte_exit() {
        let mut data = make_data(
            vec![make_hydro(1, None), make_hydro(2, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.pumping_stations = vec![make_pumping_lc(5, Some(5), Some(3))];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let errs: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::InvalidValue
                    && e.file.to_string_lossy() == "system/pumping_stations.json"
            })
            .collect();
        assert_eq!(
            errs.len(),
            1,
            "expected 1 InvalidValue for pumping ordering, got: {:?}",
            errs.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(errs[0].message().contains("PumpingStation 5"));
    }

    /// An NCS with entry >= exit produces an InvalidValue error citing
    /// `system/non_controllable_sources.json`.
    #[test]
    fn test_ncs_lifecycle_entry_gte_exit() {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.non_controllable_sources = vec![make_ncs_lc(7, Some(8), Some(2))];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let errs: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::InvalidValue
                    && e.file.to_string_lossy() == "system/non_controllable_sources.json"
            })
            .collect();
        assert_eq!(errs.len(), 1, "expected 1 InvalidValue for NCS ordering");
        assert!(errs[0].message().contains("NonControllableSource 7"));
    }

    /// An energy contract with entry >= exit produces an InvalidValue error citing
    /// `system/energy_contracts.json`.
    #[test]
    fn test_energy_contract_lifecycle_entry_gte_exit() {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.energy_contracts = vec![make_contract_lc(9, Some(4), Some(4))];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let errs: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::InvalidValue
                    && e.file.to_string_lossy() == "system/energy_contracts.json"
            })
            .collect();
        assert_eq!(
            errs.len(),
            1,
            "expected 1 InvalidValue for contract ordering (entry == exit)"
        );
        assert!(errs[0].message().contains("EnergyContract 9"));
    }

    /// A filling hydro's window IS applied (the `FillingConfig` drives its
    /// lifecycle), so it emits NO `ModelQuality` warning, and the case still loads
    /// (`has_errors()` is false). The filling pairing keeps the hydro guard-clean
    /// (a bare entry without filling would be rejected), isolating the
    /// commissioning behavior under test.
    #[test]
    fn test_filling_hydro_emits_no_warning() {
        // start (1) < entry (2) < horizon (3); no exit; seed left empty (no
        // filling_storage entry ⇒ guard 4 does not fire).
        let hydro = make_filling_hydro(3, 1, 2, 10.0);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "a well-formed filling hydro must not produce an error, got: {:?}",
            ctx.errors()
        );
        let warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::ModelQuality)
            .collect();
        assert!(
            warnings.is_empty(),
            "a filling hydro's window is applied; no ModelQuality warning \
             is expected, got: {:?}",
            warnings.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
    }

    /// A non-filling hydro with `exit_stage_id` set (and `filling = None`) has its
    /// commissioning window applied at the LP fill site, so it emits NO
    /// `ModelQuality` warning. Exit alone (no entry) clears both the
    /// `entry >= exit` ordering check and the filling guards, isolating the
    /// commissioning behavior under test.
    #[test]
    fn test_non_filling_windowed_hydro_emits_no_warning() {
        let mut hydro = make_hydro(7, None);
        hydro.exit_stage_id = Some(10);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "a non-filling exit-only hydro must not produce an error, got: {:?}",
            ctx.errors()
        );
        let warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::ModelQuality)
            .collect();
        assert!(
            warnings.is_empty(),
            "a non-filling hydro's window is applied; no ModelQuality warning is \
             expected, got: {:?}",
            warnings.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
    }

    /// With no entity setting entry/exit (the inert default), no ModelQuality
    /// commissioning warning is emitted.
    #[test]
    fn test_commissioning_unset_no_warning() {
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![make_thermal(1, 0.0, 500.0)],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.warnings()
                .iter()
                .any(|e| e.kind() == ErrorKind::ModelQuality),
            "no entity sets entry/exit, so no ModelQuality warning is expected, got: {:?}",
            ctx.warnings()
        );
    }

    /// Build a windowed `Line` (entry < exit) for the commissioning tests.
    fn make_windowed_line(id: i32, entry: Option<i32>, exit: Option<i32>) -> Line {
        let mut line = make_line(id, 1, 2);
        line.name = format!("Line_{id}");
        line.entry_stage_id = entry;
        line.exit_stage_id = exit;
        line.exchange_cost = 0.01;
        line
    }

    /// A windowed thermal, line, NCS, and pumping station each have their
    /// commissioning window APPLIED at the LP fill site, so none of them emits a
    /// `ModelQuality` warning.
    #[test]
    fn test_applied_window_entities_emit_no_warning() {
        let mut thermal = make_thermal(1, 0.0, 100.0);
        thermal.entry_stage_id = Some(1);
        thermal.exit_stage_id = Some(2);
        let line = make_windowed_line(1, Some(1), Some(2));
        let mut data = make_data(
            vec![make_hydro(1, None), make_hydro(2, None)],
            vec![thermal],
            vec![line],
            make_stages(vec![0, 1, 2]),
            vec![],
            vec![],
        );
        data.non_controllable_sources = vec![make_ncs_lc(3, Some(1), Some(2))];
        data.pumping_stations = vec![make_pumping_lc(4, Some(1), Some(2))];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let model_quality: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::ModelQuality)
            .collect();
        assert!(
            model_quality.is_empty(),
            "thermal/line/NCS/pumping windows are applied; no ModelQuality \
             warning is expected, got: {:?}",
            model_quality
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
    }

    /// A windowed energy contract's commissioning window IS applied at the LP fill
    /// site (dormant stages zero-pinned), so it emits no `ModelQuality` warning.
    #[test]
    fn test_windowed_contract_emits_no_warning() {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2]),
            vec![],
            vec![],
        );
        data.energy_contracts = vec![make_contract_lc(5, Some(2), Some(10))];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let model_quality: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::ModelQuality)
            .collect();
        assert!(
            model_quality.is_empty(),
            "a windowed energy contract's window is applied; no ModelQuality \
             warning is expected, got: {:?}",
            model_quality
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
    }

    // ── Filling guard tests ───────────────────────────────────────────────────

    use novomodelo_core::HydroStorage;
    use novomodelo_core::entities::{FillingConfig, Hydro};

    /// Build a well-formed filling hydro: `start < entry < horizon`, an inflow
    /// cap of `inflow`, and an entry stage paired with the filling config.
    fn make_filling_hydro(id: i32, start_stage_id: i32, entry_stage_id: i32, inflow: f64) -> Hydro {
        let mut h = make_hydro(id, None);
        h.entry_stage_id = Some(entry_stage_id);
        h.filling = Some(FillingConfig {
            start_stage_id,
            filling_min_rate_m3s: inflow,
        });
        h
    }

    /// Pull only the `system/hydros.json` `InvalidValue` errors out of `ctx`.
    fn hydro_invalid_value_messages(ctx: &ValidationContext) -> Vec<String> {
        ctx.errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::InvalidValue
                    && e.file.to_string_lossy() == "system/hydros.json"
            })
            .map(|e| e.message().clone())
            .collect()
    }

    /// Guard 1 (well-formed): `entry_stage_id = Some` with `filling = None` is a
    /// valid non-filling commissioning window and produces NO error — the converse
    /// of the filling⟹entry implication does not hold.
    #[test]
    fn test_filling_guard_entry_without_filling_no_error() {
        let mut hydro = make_hydro(1, None);
        hydro.entry_stage_id = Some(4);
        hydro.filling = None;
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "a non-filling hydro with a commissioning window must validate clean, got: {:?}",
            ctx.errors()
        );
    }

    /// Guard 1 (violating): `filling = Some` with `entry_stage_id = None` still
    /// errors — a filling config needs an entry to fill toward.
    #[test]
    fn test_filling_guard_filling_without_entry_errors() {
        let mut hydro = make_hydro(1, None);
        hydro.name = "FURNAS".to_string();
        hydro.entry_stage_id = None;
        hydro.filling = Some(FillingConfig {
            start_stage_id: 0,
            filling_min_rate_m3s: 10.0,
        });
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): filling is set but entry_stage_id is absent; a filling config requires an entry_stage_id to fill toward (a bare entry_stage_id without filling is a valid non-filling commissioning window)"#,
        );
        let msgs = hydro_invalid_value_messages(&ctx);
        assert!(
            msgs.iter().any(|m| m.contains(r#"Hydro "FURNAS" (id=1)"#)
                && m.contains("requires an entry_stage_id")),
            "expected filling-requires-entry error, got: {msgs:?}"
        );
    }

    /// Guard 1 (well-formed): neither `entry_stage_id` nor `filling` set produces
    /// no filling-attributable error.
    #[test]
    fn test_filling_guard_neither_set_no_error() {
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "no filling and no entry should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    /// Guard 2 (violating): `start_stage_id (4) >= entry_stage_id (2)` yields an
    /// `InvalidValue` stating `start_stage_id` must be less than `entry_stage_id`.
    #[test]
    fn test_filling_guard_start_not_before_entry_errors() {
        let mut hydro = make_filling_hydro(1, 4, 2, 10.0);
        hydro.name = "FURNAS".to_string();
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): filling.start_stage_id (4) must be less than entry_stage_id (2); the filling phase must precede operation"#,
        );
        let msgs = hydro_invalid_value_messages(&ctx);
        assert!(
            msgs.iter().any(|m| m.contains(r#"Hydro "FURNAS" (id=1)"#)
                && m.contains("must be less than")
                && m.contains("entry_stage_id")),
            "expected start<entry error, got: {msgs:?}"
        );
    }

    /// Guard 2 (well-formed): `start_stage_id (1) < entry_stage_id (3)` produces no
    /// error.
    #[test]
    fn test_filling_guard_start_before_entry_no_error() {
        let hydro = make_filling_hydro(1, 1, 3, 10.0);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "start < entry should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    /// Guard 3: entries 6 and 9 are past the six-stage case (ids 0..=5).
    #[test]
    fn test_filling_guard_entry_past_the_case_is_silent() {
        for entry in [6, 9] {
            let hydro = make_filling_hydro(1, 1, entry, 10.0);
            let data = make_data(
                vec![hydro],
                vec![],
                vec![],
                make_stages(vec![0, 1, 2, 3, 4, 5]),
                vec![],
                vec![],
            );
            let mut ctx = ValidationContext::new();
            validate_semantic_hydro_thermal(&data, &mut ctx);
            assert!(
                !ctx.has_errors(),
                "entry {entry} past the case must not produce an error, got: {:?}",
                ctx.errors()
            );
            let warnings: Vec<_> = ctx
                .warnings()
                .into_iter()
                .filter(|e| e.kind() == ErrorKind::ModelQuality)
                .map(|e| e.message().clone())
                .collect();
            assert!(
                warnings.is_empty(),
                "entry {entry} past the case must not warn, got: {warnings:?}"
            );
        }
    }

    /// Guard 3 (well-formed): entry 4 is inside the six-stage case.
    #[test]
    fn test_filling_guard_entry_below_horizon_no_error() {
        let hydro = make_filling_hydro(1, 1, 4, 10.0);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "entry below horizon should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    /// Guard 4 (violating): a seed equal to `min_storage_hm3` is rejected; the
    /// upper bound of the filling range is strict.
    #[test]
    fn test_filling_guard_seed_at_min_storage_errors() {
        let mut hydro = make_filling_hydro(1, 1, 4, 10.0);
        hydro.name = "FURNAS".to_string();
        hydro.min_storage_hm3 = 200.0;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        data.initial_conditions.filling_storage = vec![HydroStorage {
            hydro_id: EntityId::from(1),
            value_hm3: 200.0, // == min_storage_hm3 ⇒ rejected (strict upper bound)
        }];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let msgs = hydro_invalid_value_messages(&ctx);
        assert!(
            msgs.iter()
                .any(|m| m.contains(r#"Hydro "FURNAS" (id=1)"#)
                    && m.contains("filling_storage seed")),
            "expected seed-range error at min_storage, got: {msgs:?}"
        );
    }

    /// Guard 4 (well-formed): a seed strictly inside `[0, min_storage_hm3)`
    /// produces no error. `start_stage_id == 0` (study starts mid-filling) is
    /// the only setting where a nonzero seed is valid; under `start_stage_id > 0`
    /// guard 6 would require the empty-pit seed `0`.
    #[test]
    fn test_filling_guard_seed_in_range_no_error() {
        let mut hydro = make_filling_hydro(1, 0, 4, 10.0);
        hydro.min_storage_hm3 = 200.0;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        data.initial_conditions.filling_storage = vec![HydroStorage {
            hydro_id: EntityId::from(1),
            value_hm3: 50.0, // strictly in [0, 200)
        }];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "seed in range should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    /// Guard 5 (violating): `exit_stage_id` set on a filling hydro yields an
    /// `InvalidValue` stating exit is rejected for filling hydros.
    #[test]
    fn test_filling_guard_exit_on_filling_errors() {
        let mut hydro = make_filling_hydro(1, 1, 4, 10.0);
        hydro.name = "FURNAS".to_string();
        hydro.exit_stage_id = Some(10);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): exit_stage_id (10) is set on a filling hydro; a filling hydro is entry-only and exit is ill-posed for a state-carrying reservoir"#,
        );
        let msgs = hydro_invalid_value_messages(&ctx);
        assert!(
            msgs.iter()
                .any(|m| m.contains(r#"Hydro "FURNAS" (id=1)"#) && m.contains("entry-only")),
            "expected exit-rejected error, got: {msgs:?}"
        );
    }

    /// Guard 5 (well-formed): a filling hydro with no `exit_stage_id` produces no
    /// error.
    #[test]
    fn test_filling_guard_no_exit_no_error() {
        let hydro = make_filling_hydro(1, 1, 4, 10.0);
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "no exit on a filling hydro should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    /// A fully well-formed filling hydro (`start < entry < horizon`, seed in
    /// range, no exit, zero inflow cap) produces zero errors AND zero warnings.
    /// `start_stage_id == 0` (study starts mid-filling) lets the nonzero in-range
    /// seed coexist with guard 6's empty-pit rule. A filling hydro's window IS
    /// applied via the `FillingConfig`, so no `ModelQuality` warning is emitted
    /// either.
    #[test]
    fn test_filling_guard_well_formed_no_error() {
        let mut hydro = make_filling_hydro(1, 0, 4, 0.0); // inflow cap 0.0 is valid
        hydro.min_storage_hm3 = 200.0;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        data.initial_conditions.filling_storage = vec![HydroStorage {
            hydro_id: EntityId::from(1),
            value_hm3: 50.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "a well-formed filling hydro should produce no errors, got: {:?}",
            ctx.errors()
        );
        assert!(
            ctx.warnings().is_empty(),
            "a filling hydro's window is applied, so no warning is expected, got: {:?}",
            ctx.warnings()
        );
    }

    /// Guard 6 (violating): `start_stage_id > 0` (a `PreFilling` phase exists)
    /// with a nonzero `filling_storage` seed yields an `InvalidValue` stating the
    /// seed must be the empty-pit `0`.
    #[test]
    fn test_filling_guard_start_above_zero_nonzero_seed_errors() {
        let mut hydro = make_filling_hydro(1, 2, 4, 10.0); // start (2) > 0 ⇒ PreFilling
        hydro.name = "FURNAS".to_string();
        hydro.min_storage_hm3 = 200.0;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        data.initial_conditions.filling_storage = vec![HydroStorage {
            hydro_id: EntityId::from(1),
            value_hm3: 50.0, // nonzero ⇒ rejected when a PreFilling phase exists
        }];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let msgs = hydro_invalid_value_messages(&ctx);
        assert!(
            msgs.iter()
                .any(|m| m.contains(r#"Hydro "FURNAS" (id=1)"#)
                    && m.contains("must be 0 (empty pit)")),
            "expected empty-pit seed error, got: {msgs:?}"
        );
    }

    /// Guard 6 (well-formed): `start_stage_id > 0` with the empty-pit seed `0`
    /// produces no error.
    #[test]
    fn test_filling_guard_start_above_zero_empty_pit_no_error() {
        let mut hydro = make_filling_hydro(1, 2, 4, 10.0); // start (2) > 0 ⇒ PreFilling
        hydro.min_storage_hm3 = 200.0;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3, 4, 5]),
            vec![],
            vec![],
        );
        data.initial_conditions.filling_storage = vec![HydroStorage {
            hydro_id: EntityId::from(1),
            value_hm3: 0.0, // empty pit ⇒ valid when a PreFilling phase exists
        }];
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            hydro_invalid_value_messages(&ctx).is_empty(),
            "empty-pit seed with a PreFilling phase should produce no error, got: {:?}",
            ctx.errors()
        );
    }

    // ── Geometry monotonicity tests ───────────────────────────────────────────

    /// Empty geometry slice produces no errors.
    #[test]
    fn test_geometry_empty_no_error() {
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    /// Strictly increasing volume, non-decreasing height and area produces no error.
    #[test]
    fn test_geometry_valid_monotonic() {
        let geometry = vec![
            make_geom_row(1, 10.0, 100.0, 1.0),
            make_geom_row(1, 20.0, 110.0, 1.5),
            make_geom_row(1, 30.0, 120.0, 2.0),
        ];
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid monotonic geometry should produce no errors, got: {:?}",
            ctx.errors()
        );
    }

    /// Non-monotonic volume produces BusinessRuleViolation with "Hydro 3" and "volume".
    #[test]
    fn test_geometry_non_monotonic_volume() {
        // Equal (not decreasing) volumes: the parser pre-sorts by volume, so only
        // a duplicate survives sorting to trigger the strict-increase check.
        let geometry = vec![
            make_geom_row(3, 10.0, 100.0, 1.0),
            make_geom_row(3, 20.0, 110.0, 1.5),
            make_geom_row(3, 20.0, 115.0, 1.6), // duplicate volume — not strictly increasing
        ];
        let data = make_data(
            vec![named(make_hydro(3, None), "FURNAS")],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=3): volume_hm3 values are not strictly increasing (20 then 20); geometry curve must have strictly increasing volume"#,
        );
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::BusinessRuleViolation)
            .collect();
        assert!(!relevant.is_empty(), "should have BusinessRuleViolation");
        let msg = &relevant[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=3)"#),
            "message should contain 'Hydro 3', got: {msg}"
        );
        assert!(
            msg.contains("volume"),
            "message should contain 'volume', got: {msg}"
        );
    }

    /// Non-monotonic height produces BusinessRuleViolation with "height" in message.
    #[test]
    fn test_geometry_non_monotonic_height() {
        let geometry = vec![
            make_geom_row(2, 10.0, 100.0, 1.0),
            make_geom_row(2, 20.0, 90.0, 1.5), // height decreased — violation
            make_geom_row(2, 30.0, 110.0, 2.0),
        ];
        let data = make_data(
            vec![make_hydro(2, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::BusinessRuleViolation)
            .collect();
        assert!(!relevant.is_empty());
        let msg = &relevant[0].message();
        assert!(
            msg.contains("height"),
            "message should mention 'height', got: {msg}"
        );
    }

    /// A `height_m` decrease within the relative-with-floor tolerance (a hair
    /// below the previous row, on a ~100 m curve) must not be rejected.
    #[test]
    fn test_geometry_height_within_relative_tolerance_no_error() {
        let geometry = vec![
            make_geom_row(2, 10.0, 100.0, 1.0),
            // Decrease of 1e-8, an order of magnitude below the 1e-7 tolerance.
            make_geom_row(2, 20.0, 100.0 - 1e-8, 1.5),
        ];
        let data = make_data(
            vec![make_hydro(2, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "a height decrease within relative tolerance must not be rejected, got: {:?}",
            ctx.errors()
        );
    }

    /// A `height_m` decrease beyond the tolerance (an order of magnitude
    /// larger) is still rejected — the tolerance must have power.
    #[test]
    fn test_geometry_height_beyond_tolerance_errors() {
        let geometry = vec![
            make_geom_row(2, 10.0, 100.0, 1.0),
            // Decrease of 1e-6, an order of magnitude above the 1e-7 tolerance.
            make_geom_row(2, 20.0, 100.0 - 1e-6, 1.5),
        ];
        let data = make_data(
            vec![named(make_hydro(2, None), "FURNAS")],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=2): height_m values are not non-decreasing (100 then 99.999999); geometry curve must have non-decreasing height with volume"#,
        );
        let relevant: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation && e.message().contains("height")
            })
            .collect();
        assert_eq!(
            relevant.len(),
            1,
            "a height decrease beyond tolerance must still be rejected, got: {:?}",
            ctx.errors()
        );
    }

    /// An `area_km2` decrease within the relative-with-floor tolerance must
    /// not be rejected.
    #[test]
    fn test_geometry_area_within_relative_tolerance_no_error() {
        let geometry = vec![
            make_geom_row(2, 10.0, 100.0, 1.0),
            // Decrease of 1e-10, an order of magnitude below the 1e-9 floor
            // tolerance (area_km2 magnitude is below the envelope_tolerance floor).
            make_geom_row(2, 20.0, 110.0, 1.0 - 1e-10),
        ];
        let data = make_data(
            vec![make_hydro(2, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "an area decrease within relative tolerance must not be rejected, got: {:?}",
            ctx.errors()
        );
    }

    /// An `area_km2` decrease beyond the tolerance (an order of magnitude
    /// larger) is still rejected — the tolerance must have power.
    #[test]
    fn test_geometry_area_beyond_tolerance_errors() {
        let geometry = vec![
            make_geom_row(2, 10.0, 100.0, 1.0),
            // Decrease of 1e-8, an order of magnitude above the 1e-9 floor tolerance.
            make_geom_row(2, 20.0, 110.0, 1.0 - 1e-8),
        ];
        let data = make_data(
            vec![named(make_hydro(2, None), "FURNAS")],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=2): area_km2 values are not non-decreasing (1 then 0.99999999); geometry curve must have non-decreasing area with volume"#,
        );
        let relevant: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation && e.message().contains("area")
            })
            .collect();
        assert_eq!(
            relevant.len(),
            1,
            "an area decrease beyond tolerance must still be rejected, got: {:?}",
            ctx.errors()
        );
    }

    // ── FPHA minimum planes tests ─────────────────────────────────────────────

    /// 1 plane for (hydro, stage) is valid — minimum count is 1.
    #[test]
    fn test_fpha_one_plane_valid() {
        let rows = vec![make_fpha_row(1, Some(0), 0)];
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "1 plane should be valid (minimum is 1), got: {:?}",
            ctx.errors()
        );
    }

    /// 2 planes for (hydro, stage) is valid — minimum count is 1.
    #[test]
    fn test_fpha_two_planes_valid() {
        let rows = vec![make_fpha_row(1, Some(0), 0), make_fpha_row(1, Some(0), 1)];
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "2 planes should be valid (minimum is 1), got: {:?}",
            ctx.errors()
        );
    }

    /// 3 planes for (hydro, stage) produces no minimum-count error.
    #[test]
    fn test_fpha_minimum_planes_valid() {
        let rows = vec![
            make_fpha_row(1, Some(0), 0),
            make_fpha_row(1, Some(0), 1),
            make_fpha_row(1, Some(0), 2),
        ];
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "3 planes should be valid, got: {:?}",
            ctx.errors()
        );
    }

    // ── FPHA gamma sign tests ─────────────────────────────────────────────────

    /// Negative gamma_v produces BusinessRuleViolation.
    #[test]
    fn test_fpha_negative_gamma_v() {
        let mut row = make_fpha_row(1, None, 0);
        row.gamma_v = -0.5; // invalid: must be >= 0
        let rows = vec![row, make_fpha_row(1, None, 1), make_fpha_row(1, None, 2)];
        let data = make_data(
            vec![named(make_hydro(1, None), "FURNAS")],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1) (stage=all, plane=0): gamma_v (-0.5) must be non-negative (>= 0); power must not decrease with volume/head (zero is valid for constant-head plants)"#,
        );
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation),
            "negative gamma_v should produce BusinessRuleViolation"
        );
    }

    /// Positive gamma_s produces BusinessRuleViolation.
    #[test]
    fn test_fpha_positive_gamma_s() {
        let mut row = make_fpha_row(1, None, 0);
        row.gamma_s = 0.1; // invalid: must be <= 0
        let rows = vec![row, make_fpha_row(1, None, 1), make_fpha_row(1, None, 2)];
        let data = make_data(
            vec![named(make_hydro(1, None), "FURNAS")],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1) (stage=all, plane=0): gamma_s (0.1) must be non-positive (<= 0); power must not increase with spillage"#,
        );
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation),
            "positive gamma_s should produce BusinessRuleViolation"
        );
    }

    /// gamma_s == 0.0 is valid (non-positive).
    #[test]
    fn test_fpha_gamma_s_zero_valid() {
        let rows: Vec<FphaHyperplaneRow> = (0..3)
            .map(|i| {
                let mut r = make_fpha_row(1, None, i);
                r.gamma_s = 0.0;
                r
            })
            .collect();
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "gamma_s == 0 should be valid, got: {:?}",
            ctx.errors()
        );
    }

    /// gamma_v == 0.0 is valid (constant-head plant: zero storage coefficient).
    #[test]
    fn test_fpha_gamma_v_zero_valid() {
        let mut row = make_fpha_row(1, None, 0);
        row.gamma_v = 0.0; // valid: >= 0 (constant-head)
        let rows = vec![row];
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            rows,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "gamma_v == 0 should be valid for constant-head plants, got: {:?}",
            ctx.errors()
        );
    }

    /// Empty FPHA slice produces no errors (the FPHA checks are skipped).
    #[test]
    fn test_fpha_empty_no_error() {
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    // ── All-rules-checked test (no short-circuit) ─────────────────────────────

    /// Given two hydros each with bound violations, both errors are collected
    /// (all rules checked, no early exit).
    #[test]
    fn test_all_rules_checked_no_short_circuit() {
        let mut h1 = make_hydro(1, None);
        h1.min_storage_hm3 = 200.0;
        h1.max_storage_hm3 = 100.0; // violation

        let mut h2 = make_hydro(2, None);
        h2.name = "FURNAS".to_string();
        h2.min_generation_mw = 500.0;
        h2.max_generation_mw = 100.0; // violation

        let data = make_data(
            vec![h1, h2],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=2): unit group min_generation_mw sums to -0 across 0 unit groups, below the plant's own min_generation_mw (500); the plant's declared minimum is a floor its unit groups must be able to cover"#,
        );
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=2): min_generation_mw (500) > max_generation_mw (100); generation bounds are inconsistent"#,
        );
        assert!(
            ctx.errors().len() >= 2,
            "both violations should be collected; got {} errors",
            ctx.errors().len()
        );
    }

    /// Valid data produces no errors.
    #[test]
    fn test_valid_data_no_errors() {
        let geometry = vec![
            make_geom_row(1, 10.0, 100.0, 1.0),
            make_geom_row(1, 20.0, 110.0, 2.0),
            make_geom_row(1, 30.0, 120.0, 3.0),
        ];
        let fpha: Vec<FphaHyperplaneRow> = (0..3).map(|i| make_fpha_row(1, Some(0), i)).collect();
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![make_thermal(1, 0.0, 500.0)],
            vec![],
            make_stages(vec![0]),
            geometry,
            fpha,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid data should produce no errors, got: {:?}",
            ctx.errors()
        );
    }

    /// Hydro id=5 with inverted storage bounds produces exactly 1 InvalidValue
    /// entry whose message names hydro 5 and contains "storage".
    #[test]
    fn test_hydro_storage_bounds_error() {
        let mut hydro = make_hydro(5, None);
        hydro.name = "FURNAS".to_string();
        hydro.min_storage_hm3 = 200.0;
        hydro.max_storage_hm3 = 100.0;
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(relevant.len(), 1);
        let msg = &relevant[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=5)"#),
            "message must name hydro 5: {msg}"
        );
        assert!(msg.contains("storage"), "message must contain 'storage'");
    }

    /// Cycle A->B->C->A produces at least 1 CycleDetected error.
    #[test]
    fn test_cycle_detected() {
        let hydros = vec![
            make_hydro(1, Some(2)),
            make_hydro(2, Some(3)),
            make_hydro(3, Some(1)),
        ];
        let data = make_data(hydros, vec![], vec![], make_stages(vec![0]), vec![], vec![]);
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::CycleDetected),
            "should have CycleDetected error"
        );
    }

    /// Non-monotonic volume for hydro id=3 produces BusinessRuleViolation
    /// naming hydro 3, with "volume" in the message.
    #[test]
    fn test_geometry_non_monotonic_volume_error() {
        // Use equal volumes (10.0, 20.0, 20.0) to trigger the strict-increase check.
        let geometry = vec![
            make_geom_row(3, 10.0, 100.0, 1.0),
            make_geom_row(3, 20.0, 110.0, 1.5),
            make_geom_row(3, 20.0, 115.0, 1.6),
        ];
        let mut hydro = make_hydro(3, None);
        hydro.name = "FURNAS".to_string();
        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::BusinessRuleViolation)
            .collect();
        assert!(!relevant.is_empty(), "should have BusinessRuleViolation");
        let msg = &relevant[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=3)"#),
            "must name hydro 3: {msg}"
        );
        assert!(msg.contains("volume"), "must contain 'volume': {msg}");
    }

    /// Empty geometry and FPHA produce no errors.
    #[test]
    fn test_empty_geometry_and_fpha_no_false_positives() {
        let data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![], // empty geometry
            vec![], // empty FPHA
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "empty geometry and FPHA should produce no errors, got: {:?}",
            ctx.errors()
        );
    }

    // ── Unit group rules ──────────────────────────────────────────────────────

    /// Hydro 1 declares unit group ids `[4, 4]` (a duplicate) and hydro
    /// 2 declares `[4, 9]` (reusing hydro 1's id 4, but locally unique). Exactly
    /// one `DuplicateId` is emitted, naming Hydro 1 and group id 4; no finding
    /// names Hydro 2 — a per-plant `HashSet` accepts the same id recurring on a
    /// different plant, which a global set would wrongly reject.
    #[test]
    fn test_duplicate_unit_group_id_is_rejected_per_plant() {
        let mut hydro1 = make_hydro(1, None);
        hydro1.name = "FURNAS".to_string();
        hydro1.unit_groups = vec![
            make_unit_group(4, 1, 0.0, 400.0, 0.0, 400.0),
            make_unit_group(4, 1, 0.0, 400.0, 0.0, 400.0),
        ];

        let mut hydro2 = make_hydro(2, None);
        hydro2.name = "ITAIPU".to_string();
        hydro2.unit_groups = vec![
            make_unit_group(4, 1, 0.0, 400.0, 0.0, 400.0),
            make_unit_group(9, 1, 0.0, 400.0, 0.0, 400.0),
        ];

        let data = make_data(
            vec![hydro1, hydro2],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): unit group id 4 is declared more than once; unit group ids must be unique within a plant"#,
        );

        let duplicates: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::DuplicateId)
            .collect();
        assert_eq!(
            duplicates.len(),
            1,
            "expected exactly 1 DuplicateId, got: {:?}",
            duplicates.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(
            duplicates[0].message().contains(r#"Hydro "FURNAS" (id=1)"#),
            "message should name Hydro 1, got: {}",
            duplicates[0].message()
        );
        assert!(
            duplicates[0].message().contains('4'),
            "message should name group id 4, got: {}",
            duplicates[0].message()
        );
        assert!(
            !ctx.errors().iter().any(|e| e.message().contains("ITAIPU")),
            "hydro 2 reusing hydro 1's group id must produce no finding, got: {:?}",
            ctx.errors()
        );
    }

    /// One hydro declares three unit groups — group 3 violates only
    /// `min_turbined_m3s <= max_turbined_m3s`, group 5 violates only
    /// `min_generation_mw <= max_generation_mw`, group 13 is consistent on both
    /// columns. Exactly 2 `InvalidValue` findings are emitted (each column
    /// checked independently), naming groups 3 and 5 respectively, and none
    /// names group 13.
    #[test]
    fn test_unit_group_min_exceeds_max_is_rejected_per_column() {
        let mut hydro = make_hydro(7, None);
        hydro.name = "FURNAS".to_string();
        hydro.max_turbined_m3s = 1300.0; // == sum of group maxima below
        hydro.max_generation_mw = 900.0; // == sum of group maxima below
        hydro.unit_groups = vec![
            make_unit_group(3, 1, 0.0, 400.0, 900.0, 600.0), // turbined min > max only
            make_unit_group(5, 1, 900.0, 200.0, 0.0, 400.0), // generation min > max only
            make_unit_group(13, 1, 0.0, 300.0, 0.0, 300.0),  // consistent
        ];

        let data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=7) unit group 5: min_generation_mw (900) > max_generation_mw (200); unit group generation bounds are inconsistent"#,
        );
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=7) unit group 3: min_turbined_m3s (900) > max_turbined_m3s (600); unit group turbine bounds are inconsistent"#,
        );

        let invalid_values: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(
            invalid_values.len(),
            2,
            "expected exactly 2 InvalidValue findings, got: {:?}",
            invalid_values
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        assert!(
            invalid_values
                .iter()
                .any(|e| e.message().contains("unit group 3")
                    && e.message().contains("min_turbined_m3s")),
            "expected a min_turbined_m3s violation naming group 3, got: {:?}",
            invalid_values
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        assert!(
            invalid_values
                .iter()
                .any(|e| e.message().contains("unit group 5")
                    && e.message().contains("min_generation_mw")),
            "expected a min_generation_mw violation naming group 5, got: {:?}",
            invalid_values
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        assert!(
            !invalid_values
                .iter()
                .any(|e| e.message().contains("unit group 13")),
            "the consistent group 13 must produce no finding, got: {:?}",
            invalid_values
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
    }

    /// Hydro 9 (`max_generation_mw = 7000`, `max_turbined_m3s = 5250`)
    /// declares two groups whose `max_generation_mw` sums to 8000 (exceeds) and
    /// whose `max_turbined_m3s` sums to exactly 5250 (equals — must be
    /// accepted, since containment is "must not exceed"). Hydro 11 declares no
    /// groups at all, so the empty-group sum is `0.0` on both columns — never
    /// exceeding the plant's own maxima — the positive-path pin every plant
    /// with no declared groups exercises.
    #[test]
    fn test_envelope_containment_rejects_excess_and_accepts_equality() {
        let mut excess_hydro = make_hydro(9, None);
        excess_hydro.name = "FURNAS".to_string();
        excess_hydro.max_generation_mw = 7000.0;
        excess_hydro.max_turbined_m3s = 5250.0;
        excess_hydro.unit_groups = vec![
            make_unit_group(3, 1, 0.0, 3000.0, 0.0, 2000.0),
            make_unit_group(5, 1, 0.0, 5000.0, 0.0, 3250.0),
        ];

        let mut no_groups_hydro = make_hydro(11, None);
        no_groups_hydro.name = "ITAIPU".to_string();

        let data = make_data(
            vec![excess_hydro, no_groups_hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=9): unit group max_generation_mw sums to 8000 across 2 unit groups, exceeding the plant's own max_generation_mw (7000); the plant value is the envelope, so declaring unit groups cannot increase a plant's capacity"#,
        );

        let invalid_values: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(
            invalid_values.len(),
            1,
            "expected exactly 1 InvalidValue (generation envelope only), got: {:?}",
            invalid_values
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        let msg = &invalid_values[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=9)"#),
            "message should name Hydro 9, got: {msg}"
        );
        assert!(
            msg.contains("max_generation_mw"),
            "message should name max_generation_mw, got: {msg}"
        );
        assert!(
            msg.contains("8000"),
            "message should name the sum 8000, got: {msg}"
        );
        assert!(
            msg.contains("7000"),
            "message should name the plant value 7000, got: {msg}"
        );
        assert!(
            !msg.contains("max_turbined_m3s"),
            "the exactly-equal turbined column must not be named, got: {msg}"
        );
        assert!(
            !ctx.errors().iter().any(|e| e.message().contains("ITAIPU")),
            "the no-declared-groups plant must produce zero findings, got: {:?}",
            ctx.errors()
        );
    }

    /// The flipped-inequality mirror of the maxima test above: hydro 9
    /// (`min_generation_mw = 100`, `min_turbined_m3s = 50`) declares two groups
    /// whose `min_generation_mw` sums to 80 (below — rejected, the floor is
    /// unreachable) and whose `min_turbined_m3s` sums to exactly 50 (equals —
    /// must be accepted, since containment here is "must reach", not "must
    /// exceed"). Hydro 11 declares no groups at all, so its declared minima
    /// stay at `make_hydro`'s default `0.0`, never falling short of themselves
    /// — the positive-path pin every plant with no declared groups exercises.
    #[test]
    fn test_min_envelope_containment_rejects_shortfall_and_accepts_equality() {
        let mut shortfall_hydro = make_hydro(9, None);
        shortfall_hydro.name = "FURNAS".to_string();
        shortfall_hydro.min_generation_mw = 100.0;
        shortfall_hydro.min_turbined_m3s = 50.0;
        shortfall_hydro.unit_groups = vec![
            make_unit_group(3, 1, 30.0, 500.0, 20.0, 500.0),
            make_unit_group(5, 1, 50.0, 500.0, 30.0, 500.0),
        ];

        let mut no_groups_hydro = make_hydro(11, None);
        no_groups_hydro.name = "ITAIPU".to_string();

        let data = make_data(
            vec![shortfall_hydro, no_groups_hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=9): unit group min_generation_mw sums to 80 across 2 unit groups, below the plant's own min_generation_mw (100); the plant's declared minimum is a floor its unit groups must be able to cover"#,
        );

        let invalid_values: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(
            invalid_values.len(),
            1,
            "expected exactly 1 InvalidValue (generation floor only), got: {:?}",
            invalid_values
                .iter()
                .map(|e| e.message())
                .collect::<Vec<_>>()
        );
        let msg = &invalid_values[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=9)"#),
            "message should name Hydro 9, got: {msg}"
        );
        assert!(
            msg.contains("min_generation_mw"),
            "message should name min_generation_mw, got: {msg}"
        );
        assert!(
            msg.contains("80"),
            "message should name the sum 80, got: {msg}"
        );
        assert!(
            msg.contains("100"),
            "message should name the plant value 100, got: {msg}"
        );
        assert!(
            !msg.contains("min_turbined_m3s"),
            "the exactly-equal turbined column must not be named, got: {msg}"
        );
        assert!(
            !ctx.errors().iter().any(|e| e.message().contains("ITAIPU")),
            "the no-declared-groups plant must produce zero findings, got: {:?}",
            ctx.errors()
        );
    }

    // ── Initial storage tests ─────────────────────────────────────────────────

    /// A hydro with storage range `[100, 1000]`.
    fn make_ranged_hydro(id: i32) -> Hydro {
        let mut hydro = make_hydro(id, None);
        hydro.min_storage_hm3 = 100.0;
        hydro.max_storage_hm3 = 1000.0;
        hydro
    }

    /// `hydro` over study stages 0-3 with `storage` and `filling_storage`
    /// seeds and `hydro_bounds` rows.
    fn initial_storage_data(
        hydro: Hydro,
        storage: &[f64],
        filling_storage: &[f64],
        hydro_bounds: Vec<HydroBoundsRow>,
    ) -> ParsedData {
        let hydro_id = hydro.id;
        let seeds = |values: &[f64]| {
            values
                .iter()
                .map(|&value_hm3| HydroStorage {
                    hydro_id,
                    value_hm3,
                })
                .collect()
        };
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3]),
            vec![],
            vec![],
        );
        data.initial_conditions.storage = seeds(storage);
        data.initial_conditions.filling_storage = seeds(filling_storage);
        data.hydro_bounds = hydro_bounds;
        data
    }

    /// Validate `initial_storage_data`; return the context.
    fn validate_initial_storage(
        hydro: Hydro,
        storage: &[f64],
        filling_storage: &[f64],
        hydro_bounds: Vec<HydroBoundsRow>,
    ) -> ValidationContext {
        let data = initial_storage_data(hydro, storage, filling_storage, hydro_bounds);
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx
    }

    /// The `initial_conditions.json` messages among `entries` that contain `needle`.
    fn initial_storage_messages(entries: &[&ValidationEntry], needle: &str) -> Vec<String> {
        entries
            .iter()
            .filter(|e| {
                e.file.to_string_lossy() == "initial_conditions.json"
                    && e.message().contains(needle)
            })
            .map(|e| e.message().clone())
            .collect()
    }

    fn range_errors(ctx: &ValidationContext) -> Vec<String> {
        initial_storage_messages(&ctx.errors(), "must lie in")
    }

    fn first_stage_warnings(ctx: &ValidationContext) -> Vec<String> {
        initial_storage_messages(&ctx.warnings(), "first operating stage")
    }

    #[test]
    fn test_initial_storage_below_min_storage_is_rejected() {
        let ctx =
            validate_initial_storage(named(make_ranged_hydro(1), "FURNAS"), &[50.0], &[], vec![]);
        let msgs = range_errors(&ctx);
        assert_eq!(
            msgs,
            vec![
                "Hydro \"FURNAS\" (id=1): initial storage (50) must lie in [min_storage_hm3, max_storage_hm3] = \
                 [100, 1000]"
                    .to_string()
            ]
        );
    }

    #[test]
    fn test_initial_storage_above_max_storage_is_rejected() {
        let ctx = validate_initial_storage(make_ranged_hydro(1), &[1000.5], &[], vec![]);
        let msgs = range_errors(&ctx);
        assert!(
            msgs.len() == 1 && msgs[0].contains("initial storage (1000.5)"),
            "got: {msgs:?}"
        );
    }

    #[test]
    fn test_initial_storage_within_tolerance_is_accepted_and_beyond_it_rejected() {
        for value in [100.0, 1000.0, 100.0 - 1e-8, 1000.0 + 1e-7] {
            let ctx = validate_initial_storage(make_ranged_hydro(1), &[value], &[], vec![]);
            assert!(
                range_errors(&ctx).is_empty(),
                "{value}: {:?}",
                range_errors(&ctx)
            );
        }
        for value in [100.0 - 1e-6, 1000.0 + 1e-5] {
            let ctx = validate_initial_storage(make_ranged_hydro(1), &[value], &[], vec![]);
            assert_eq!(range_errors(&ctx).len(), 1, "{value}");
        }
    }

    #[test]
    fn test_initial_storage_of_a_late_entry_hydro_below_min_storage_is_rejected() {
        let mut hydro = make_ranged_hydro(1);
        hydro.entry_stage_id = Some(2);
        let ctx = validate_initial_storage(hydro, &[0.0], &[], vec![]);
        assert_eq!(range_errors(&ctx).len(), 1, "got: {:?}", range_errors(&ctx));
    }

    #[test]
    fn test_initial_storage_range_is_not_checked_against_inverted_bounds() {
        let mut hydro = make_hydro(1, None);
        hydro.min_storage_hm3 = 1000.0;
        hydro.max_storage_hm3 = 100.0;
        let ctx = validate_initial_storage(hydro, &[500.0], &[], vec![]);
        assert!(
            range_errors(&ctx).is_empty(),
            "got: {:?}",
            range_errors(&ctx)
        );
    }

    #[test]
    fn test_filling_hydro_seeded_in_storage_is_rejected() {
        let ctx = validate_initial_storage(
            named(make_filling_hydro(1, 0, 2, 50.0), "FURNAS"),
            &[50.0],
            &[],
            vec![],
        );
        let msgs = initial_storage_messages(&ctx.errors(), "belongs in");
        assert_eq!(
            msgs,
            vec![
                "Hydro \"FURNAS\" (id=1): has a filling configuration, so its initial storage belongs in \
                 filling_storage, not storage"
                    .to_string()
            ]
        );
    }

    #[test]
    fn test_non_filling_hydro_seeded_in_filling_storage_is_rejected() {
        let ctx = validate_initial_storage(
            named(make_ranged_hydro(1), "FURNAS"),
            &[],
            &[5000.0],
            vec![],
        );
        let msgs = initial_storage_messages(&ctx.errors(), "belongs in");
        assert_eq!(
            msgs,
            vec![
                "Hydro \"FURNAS\" (id=1): has no filling configuration, so its initial storage belongs in \
                 storage, not filling_storage"
                    .to_string()
            ]
        );
    }

    #[test]
    fn current_format_storage_out_of_range_names_boundary_file() {
        let mut data =
            initial_storage_data(named(make_ranged_hydro(1), "FURNAS"), &[50.0], &[], vec![]);
        data.boundary_format = BoundaryFormat::Current;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);

        let errors = ctx.errors();
        let range: Vec<_> = errors
            .iter()
            .filter(|e| e.message().contains("must lie in"))
            .collect();
        assert_eq!(range.len(), 1, "got: {errors:?}");
        assert_eq!(range[0].file.to_string_lossy(), "boundary_conditions.json");
        assert_eq!(range[0].entity.as_deref(), Some("Hydro \"FURNAS\" (id=1)"));
        assert_eq!(
            range[0].message(),
            "Hydro \"FURNAS\" (id=1): initial storage (storage_hm3 = 50) must lie in \
             [min_storage_hm3, max_storage_hm3] = [100, 1000]"
        );
    }

    #[test]
    fn current_format_first_stage_bounds_warning_names_boundary_file() {
        let below = HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            min_storage_hm3: Some(800.0),
            ..Default::default()
        };
        let mut data = initial_storage_data(
            named(make_ranged_hydro(1), "FURNAS"),
            &[500.0],
            &[],
            vec![below],
        );
        data.boundary_format = BoundaryFormat::Current;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);

        let warnings = ctx.warnings();
        let first_stage: Vec<_> = warnings
            .iter()
            .filter(|w| w.message().contains("first operating stage"))
            .collect();
        assert_eq!(first_stage.len(), 1, "got: {warnings:?}");
        assert_eq!(
            first_stage[0].file.to_string_lossy(),
            "boundary_conditions.json"
        );
        assert!(
            first_stage[0].message().starts_with(
                "Hydro \"FURNAS\" (id=1): initial storage (storage_hm3 = 500) lies below"
            ),
            "got: {}",
            first_stage[0].message()
        );
    }

    #[test]
    fn current_format_skips_the_wrong_array_check() {
        let mut data =
            initial_storage_data(make_filling_hydro(1, 0, 2, 50.0), &[50.0], &[], vec![]);
        let mut legacy_ctx = ValidationContext::new();
        check_initial_storage_array(&data, &mut legacy_ctx);
        assert_eq!(legacy_ctx.errors().len(), 1, "control: legacy must emit");

        data.boundary_format = BoundaryFormat::Current;
        let mut ctx = ValidationContext::new();
        check_initial_storage_array(&data, &mut ctx);
        assert!(ctx.errors().is_empty(), "got: {:?}", ctx.errors());
    }

    /// `check_filling_guards` messages for a filling hydro (dead volume 200)
    /// seeded with `seed`, under `format`.
    fn filling_seed_guard_messages(
        name: &str,
        start_stage_id: i32,
        entry_stage_id: i32,
        seed: f64,
        format: BoundaryFormat,
    ) -> Vec<String> {
        let mut hydro = make_filling_hydro(1, start_stage_id, entry_stage_id, 50.0);
        hydro.name = name.to_string();
        hydro.min_storage_hm3 = 200.0;
        let mut data = initial_storage_data(hydro, &[], &[seed], vec![]);
        data.boundary_format = format;
        let mut ctx = ValidationContext::new();
        check_filling_guards(&data, &mut ctx);
        ctx.errors().iter().map(|e| e.message().clone()).collect()
    }

    #[test]
    fn legacy_filling_seed_range_guard_names_filling_storage() {
        assert_eq!(
            filling_seed_guard_messages(
                "FURNAS",
                0,
                2,
                200.0,
                BoundaryFormat::Legacy(PostStudyFormat::Absent)
            ),
            vec![
                "Hydro \"FURNAS\" (id=1): filling_storage seed (200) must lie in [0, min_storage_hm3) = \
                 [0, 200); the seed must be strictly below the dead volume"
                    .to_string()
            ]
        );
    }

    #[test]
    fn current_filling_seed_range_guard_names_boundary_file() {
        assert_eq!(
            filling_seed_guard_messages("FURNAS", 0, 2, 200.0, BoundaryFormat::Current),
            vec![
                "Hydro \"FURNAS\" (id=1): boundary_conditions.json storage_hm3 seed (200) must lie in \
                 [0, min_storage_hm3) = [0, 200); the seed must be strictly below the \
                 dead volume"
                    .to_string()
            ]
        );
    }

    #[test]
    fn legacy_filling_empty_pit_guard_names_filling_storage() {
        assert_eq!(
            filling_seed_guard_messages(
                "FURNAS",
                1,
                3,
                50.0,
                BoundaryFormat::Legacy(PostStudyFormat::Absent)
            ),
            vec![
                "Hydro \"FURNAS\" (id=1): filling_storage seed (50) must be 0 (empty pit) when \
                 start_stage_id (1) > 0; a PreFilling phase freezes storage at the seed \
                 before the dam exists"
                    .to_string()
            ]
        );
    }

    #[test]
    fn current_filling_empty_pit_guard_names_boundary_file() {
        assert_eq!(
            filling_seed_guard_messages("FURNAS", 1, 3, 50.0, BoundaryFormat::Current),
            vec![
                "Hydro \"FURNAS\" (id=1): boundary_conditions.json storage_hm3 seed (50) must be 0 \
                 (empty pit) when start_stage_id (1) > 0; a PreFilling phase freezes \
                 storage at the seed before the dam exists"
                    .to_string()
            ]
        );
    }

    #[test]
    fn test_initial_storage_outside_first_stage_storage_bounds_warns() {
        let below = HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            min_storage_hm3: Some(800.0),
            ..Default::default()
        };
        let ctx = validate_initial_storage(
            named(make_ranged_hydro(1), "FURNAS"),
            &[500.0],
            &[],
            vec![below],
        );
        assert_eq!(
            first_stage_warnings(&ctx),
            vec![
                "Hydro \"FURNAS\" (id=1): initial storage (500) lies below the minimum storage (800) at the end \
                 of stage 0, its first operating stage; that stage must reach it from its own \
                 inflow"
                    .to_string()
            ]
        );
        assert!(
            range_errors(&ctx).is_empty(),
            "got: {:?}",
            range_errors(&ctx)
        );

        let above = HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            max_storage_hm3: Some(400.0),
            ..Default::default()
        };
        let ctx = validate_initial_storage(
            named(make_ranged_hydro(1), "FURNAS"),
            &[500.0],
            &[],
            vec![above],
        );
        assert_eq!(
            first_stage_warnings(&ctx),
            vec![
                "Hydro \"FURNAS\" (id=1): initial storage (500) lies above the maximum storage (400) at the end \
                 of stage 0, its first operating stage; that stage must release the excess"
                    .to_string()
            ]
        );
    }

    #[test]
    fn test_initial_storage_within_first_stage_storage_bounds_does_not_warn() {
        let row = HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            min_storage_hm3: Some(200.0),
            max_storage_hm3: Some(900.0),
            ..Default::default()
        };
        let ctx = validate_initial_storage(make_ranged_hydro(1), &[500.0], &[], vec![row]);
        assert!(
            first_stage_warnings(&ctx).is_empty(),
            "got: {:?}",
            first_stage_warnings(&ctx)
        );
    }

    #[test]
    fn test_block_row_does_not_hide_the_first_stage_storage_bound() {
        let stage_row = HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            min_storage_hm3: Some(800.0),
            ..Default::default()
        };
        let block_row = HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            block_id: Some(0),
            max_turbined_m3s: Some(10.0),
            ..Default::default()
        };
        let ctx = validate_initial_storage(
            make_ranged_hydro(1),
            &[500.0],
            &[],
            vec![stage_row, block_row],
        );
        let msgs = first_stage_warnings(&ctx);
        assert!(
            msgs.len() == 1 && msgs[0].contains("below the minimum storage (800)"),
            "got: {msgs:?}"
        );
    }

    #[test]
    fn test_late_entry_hydro_is_checked_against_its_entry_stage_bounds() {
        let mut hydro = make_ranged_hydro(1);
        hydro.entry_stage_id = Some(2);
        let at_stage = |stage_id| HydroBoundsRow {
            hydro_id: EntityId::from(1),
            stage_id,
            min_storage_hm3: Some(800.0),
            ..Default::default()
        };
        let ctx = validate_initial_storage(hydro.clone(), &[500.0], &[], vec![at_stage(0)]);
        assert!(
            first_stage_warnings(&ctx).is_empty(),
            "got: {:?}",
            first_stage_warnings(&ctx)
        );
        let ctx = validate_initial_storage(hydro, &[500.0], &[], vec![at_stage(2)]);
        let msgs = first_stage_warnings(&ctx);
        assert!(
            msgs.len() == 1 && msgs[0].contains("end of stage 2"),
            "got: {msgs:?}"
        );
    }

    // ── Rising hard storage floor tests ───────────────────────────────────────

    use crate::config::InflowNonNegativityMethod;

    const RISING_FLOOR_PREFIX: &str = "Minimum storage rises above the floor of the previous stage";

    /// Validate `hydros` over study stages 0-3 under `method`; return the
    /// rising-floor warning messages.
    fn validate_storage_floors(
        hydros: Vec<Hydro>,
        hydro_bounds: Vec<HydroBoundsRow>,
        method: InflowNonNegativityMethod,
    ) -> Vec<String> {
        let mut data = make_data(
            hydros,
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3]),
            vec![],
            vec![],
        );
        data.hydro_bounds = hydro_bounds;
        data.config.modeling.inflow_non_negativity.method = method;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx.warnings()
            .into_iter()
            .filter(|e| {
                e.message()
                    .contains("rises above the floor of the previous stage")
            })
            .map(|e| {
                assert_eq!(e.kind(), ErrorKind::ModelQuality);
                assert_eq!(e.file.to_string_lossy(), "constraints/hydro_bounds.parquet");
                assert_eq!(e.entity, None);
                e.message().clone()
            })
            .collect()
    }

    fn min_storage_row(hydro_id: i32, stage_id: i32, min_storage_hm3: f64) -> HydroBoundsRow {
        HydroBoundsRow {
            hydro_id: EntityId::from(hydro_id),
            stage_id,
            min_storage_hm3: Some(min_storage_hm3),
            ..Default::default()
        }
    }

    /// Stage-2 minimum 150 and stage-3 minimum 200 over the hydro's own 100.
    fn rising_rows(hydro_id: i32) -> Vec<HydroBoundsRow> {
        vec![
            min_storage_row(hydro_id, 2, 150.0),
            min_storage_row(hydro_id, 3, 200.0),
        ]
    }

    fn rising_floor_message(n_pairs: usize, pairs: &str) -> String {
        format!(
            "{RISING_FLOOR_PREFIX} at {n_pairs} (hydro, stage) pair(s), so a stage whose inflow \
             cannot cover the rise is infeasible: {pairs}"
        )
    }

    fn hydro_1_rising_message(name: &str) -> String {
        rising_floor_message(
            2,
            &format!(
                "Hydro \"{name}\" (id=1) at stage 2 (150 > 100), Hydro \"{name}\" (id=1) at stage 3 (200 > 150)"
            ),
        )
    }

    #[test]
    fn rising_storage_floor_warns_once_naming_each_pair() {
        let msgs = validate_storage_floors(
            vec![named(make_ranged_hydro(1), "FURNAS")],
            rising_rows(1),
            InflowNonNegativityMethod::Truncation,
        );
        assert_eq!(msgs, vec![hydro_1_rising_message("FURNAS")]);
    }

    #[test]
    fn rising_storage_floor_is_silent_for_a_flat_or_falling_floor() {
        let flat = validate_storage_floors(
            vec![make_ranged_hydro(1)],
            vec![],
            InflowNonNegativityMethod::Truncation,
        );
        assert!(flat.is_empty(), "got: {flat:?}");

        let falling = validate_storage_floors(
            vec![make_ranged_hydro(1)],
            vec![
                min_storage_row(1, 0, 400.0),
                min_storage_row(1, 1, 300.0),
                min_storage_row(1, 2, 200.0),
                min_storage_row(1, 3, 150.0),
            ],
            InflowNonNegativityMethod::Truncation,
        );
        assert!(falling.is_empty(), "got: {falling:?}");
    }

    #[test]
    fn rising_storage_floor_is_silent_within_the_envelope_tolerance() {
        let msgs = validate_storage_floors(
            vec![make_ranged_hydro(1)],
            vec![min_storage_row(1, 1, 100.0 + 1e-7)],
            InflowNonNegativityMethod::Truncation,
        );
        assert!(msgs.is_empty(), "got: {msgs:?}");
    }

    #[test]
    fn rising_storage_floor_is_silent_for_a_filling_plant() {
        let msgs = validate_storage_floors(
            vec![make_filling_hydro(1, 0, 2, 50.0)],
            rising_rows(1),
            InflowNonNegativityMethod::Truncation,
        );
        assert!(msgs.is_empty(), "got: {msgs:?}");
    }

    #[test]
    fn rising_storage_floor_leaves_the_entry_seed_to_the_first_stage_check() {
        let mut hydro = make_ranged_hydro(1);
        hydro.name = "FURNAS".to_string();
        hydro.entry_stage_id = Some(2);
        let msgs = validate_storage_floors(
            vec![hydro],
            rising_rows(1),
            InflowNonNegativityMethod::Truncation,
        );
        assert_eq!(
            msgs,
            vec![rising_floor_message(
                1,
                "Hydro \"FURNAS\" (id=1) at stage 3 (200 > 150)"
            )]
        );
    }

    #[test]
    fn rising_storage_floor_is_silent_under_the_penalty_method() {
        let msgs = validate_storage_floors(
            vec![make_ranged_hydro(1)],
            rising_rows(1),
            InflowNonNegativityMethod::Penalty,
        );
        assert!(msgs.is_empty(), "got: {msgs:?}");
    }

    #[test]
    fn rising_storage_floor_warns_under_every_other_method() {
        for method in [
            InflowNonNegativityMethod::None,
            InflowNonNegativityMethod::TruncationWithPenalty,
        ] {
            let msgs = validate_storage_floors(
                vec![named(make_ranged_hydro(1), "FURNAS")],
                rising_rows(1),
                method,
            );
            assert_eq!(msgs, vec![hydro_1_rising_message("FURNAS")], "{method:?}");
        }
    }

    #[test]
    fn rising_storage_floor_message_ignores_declaration_order() {
        let rows = [rising_rows(1), rising_rows(2)].concat();
        let forward = validate_storage_floors(
            vec![
                named(make_ranged_hydro(1), "FURNAS"),
                named(make_ranged_hydro(2), "ITAIPU"),
            ],
            rows.clone(),
            InflowNonNegativityMethod::Truncation,
        );
        let reversed = validate_storage_floors(
            vec![
                named(make_ranged_hydro(2), "ITAIPU"),
                named(make_ranged_hydro(1), "FURNAS"),
            ],
            rows.into_iter().rev().collect(),
            InflowNonNegativityMethod::Truncation,
        );
        assert_eq!(
            forward,
            vec![rising_floor_message(
                4,
                "Hydro \"FURNAS\" (id=1) at stage 2 (150 > 100), Hydro \"FURNAS\" (id=1) at stage 3 (200 > 150), \
                 Hydro \"ITAIPU\" (id=2) at stage 2 (150 > 100), Hydro \"ITAIPU\" (id=2) at stage 3 (200 > 150)"
            )]
        );
        assert_eq!(forward, reversed);
    }

    // ── Pre-filling minimum outflow tests ─────────────────────────────────────

    fn min_outflow_row(
        hydro_id: i32,
        stage_id: i32,
        block_id: Option<i32>,
        min_outflow_m3s: f64,
    ) -> HydroBoundsRow {
        HydroBoundsRow {
            hydro_id: EntityId::from(hydro_id),
            stage_id,
            block_id,
            min_outflow_m3s: Some(min_outflow_m3s),
            ..Default::default()
        }
    }

    /// Validate `hydros` over study stages 0-3 with `hydro_bounds` rows; return
    /// the pre-filling minimum-outflow warning messages.
    fn prefilling_min_outflow_warnings(
        hydros: Vec<Hydro>,
        hydro_bounds: Vec<HydroBoundsRow>,
    ) -> Vec<String> {
        let mut data = make_data(
            hydros,
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3]),
            vec![],
            vec![],
        );
        data.hydro_bounds = hydro_bounds;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx.warnings()
            .into_iter()
            .filter(|e| e.message().contains("A minimum outflow has no effect"))
            .map(|e| {
                assert_eq!(e.kind(), ErrorKind::ModelQuality);
                assert_eq!(e.file.to_string_lossy(), "constraints/hydro_bounds.parquet");
                assert_eq!(e.entity, None);
                e.message().clone()
            })
            .collect()
    }

    #[test]
    fn prefilling_min_outflow_override_warns_once_naming_each_pair() {
        let mut hydro = make_hydro(1, None);
        hydro.name = "FURNAS".to_string();
        hydro.entry_stage_id = Some(2);
        let rows = vec![
            min_outflow_row(1, 0, None, 20.0),
            min_outflow_row(1, 1, Some(0), 20.0),
            min_outflow_row(1, 1, Some(1), 12.0),
            min_outflow_row(1, 2, None, 20.0),
        ];
        let expected = vec![
            "A minimum outflow has no effect before a hydro enters operation or starts \
             filling, or after it leaves operation, at 2 (hydro, stage) pair(s): \
             Hydro \"FURNAS\" (id=1) at stage 0 (20), Hydro \"FURNAS\" (id=1) at stage 1 (20)"
                .to_string(),
        ];
        let forward = prefilling_min_outflow_warnings(vec![hydro.clone()], rows.clone());
        let reversed =
            prefilling_min_outflow_warnings(vec![hydro], rows.into_iter().rev().collect());
        assert_eq!(forward, expected);
        assert_eq!(reversed, expected);
    }

    #[test]
    fn prefilling_min_outflow_inherited_from_the_entity_is_silent() {
        let mut hydro = make_hydro(1, None);
        hydro.entry_stage_id = Some(2);
        hydro.min_outflow_m3s = 20.0;
        let msgs = prefilling_min_outflow_warnings(vec![hydro], vec![]);
        assert!(msgs.is_empty(), "got: {msgs:?}");
    }

    #[test]
    fn prefilling_min_outflow_at_a_filling_stage_is_silent() {
        let msgs = prefilling_min_outflow_warnings(
            vec![make_filling_hydro(1, 1, 3, 50.0)],
            vec![min_outflow_row(1, 1, None, 20.0)],
        );
        assert!(msgs.is_empty(), "got: {msgs:?}");
    }

    // ── Stage storage bound inversion tests ───────────────────────────────────

    /// Validate `hydros` over study stages 0-3 with `hydro_bounds` rows; return
    /// the stage-level inverted-storage error messages.
    fn stage_storage_inversions(
        hydros: Vec<Hydro>,
        hydro_bounds: Vec<HydroBoundsRow>,
    ) -> Vec<String> {
        let mut data = make_data(
            hydros,
            vec![],
            vec![],
            make_stages(vec![0, 1, 2, 3]),
            vec![],
            vec![],
        );
        data.hydro_bounds = hydro_bounds;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx.errors()
            .into_iter()
            .filter(|e| {
                e.message()
                    .contains("min_storage_hm3 exceeds max_storage_hm3")
            })
            .map(|e| {
                assert_eq!(e.kind(), ErrorKind::InvalidValue);
                assert_eq!(e.file.to_string_lossy(), "constraints/hydro_bounds.parquet");
                assert_eq!(e.entity, None);
                e.message().clone()
            })
            .collect()
    }

    fn max_storage_row(hydro_id: i32, stage_id: i32, max_storage_hm3: f64) -> HydroBoundsRow {
        HydroBoundsRow {
            hydro_id: EntityId::from(hydro_id),
            stage_id,
            max_storage_hm3: Some(max_storage_hm3),
            ..Default::default()
        }
    }

    fn inversion_message(n_pairs: usize, pairs: &str) -> String {
        format!(
            "min_storage_hm3 exceeds max_storage_hm3 at {n_pairs} (hydro, stage) pair(s), so no \
             storage satisfies those stages: {pairs}"
        )
    }

    #[test]
    fn stage_storage_bounds_crossed_by_two_rows_are_rejected_in_any_declaration_order() {
        let rows = vec![
            min_storage_row(1, 2, 600.0),
            max_storage_row(1, 2, 500.0),
            min_storage_row(2, 1, 700.0),
            max_storage_row(2, 1, 300.0),
        ];
        let forward = stage_storage_inversions(
            vec![
                named(make_ranged_hydro(1), "FURNAS"),
                named(make_ranged_hydro(2), "ITAIPU"),
            ],
            rows.clone(),
        );
        let reversed = stage_storage_inversions(
            vec![
                named(make_ranged_hydro(2), "ITAIPU"),
                named(make_ranged_hydro(1), "FURNAS"),
            ],
            rows.into_iter().rev().collect(),
        );
        assert_eq!(
            forward,
            vec![inversion_message(
                2,
                "Hydro \"FURNAS\" (id=1) at stage 2 (600 > 500), Hydro \"ITAIPU\" (id=2) at stage 1 (700 > 300)"
            )]
        );
        assert_eq!(forward, reversed);
    }

    #[test]
    fn stage_storage_override_crossing_the_hydros_own_bound_is_rejected() {
        let msgs = stage_storage_inversions(
            vec![named(make_ranged_hydro(1), "FURNAS")],
            vec![max_storage_row(1, 1, 50.0), min_storage_row(1, 3, 1200.0)],
        );
        assert_eq!(
            msgs,
            vec![inversion_message(
                2,
                "Hydro \"FURNAS\" (id=1) at stage 1 (100 > 50), Hydro \"FURNAS\" (id=1) at stage 3 (1200 > 1000)"
            )]
        );
    }

    #[test]
    fn stage_storage_bounds_that_meet_are_accepted() {
        let msgs = stage_storage_inversions(
            vec![make_ranged_hydro(1)],
            vec![min_storage_row(1, 2, 500.0), max_storage_row(1, 2, 500.0)],
        );
        assert!(msgs.is_empty(), "got: {msgs:?}");
    }

    // ── FPHA geometry coverage tests ──────────────────────────────────────────

    use crate::{
        FphaColumnLayout, HydroGeometryRow, ProductionModelConfig, SelectionMode, StageRange,
    };
    use novomodelo_core::TailraceFlow;
    use novomodelo_core::entities::HydroGenerationModel;

    fn validate_fpha_geometry_coverage(
        hydros: Vec<Hydro>,
        geometry: Vec<HydroGeometryRow>,
        production_models: Vec<ProductionModelConfig>,
    ) -> Vec<ValidationEntry> {
        let mut data = make_data(
            hydros,
            vec![],
            vec![],
            make_stages(vec![0]),
            geometry,
            vec![],
        );
        data.production_models = production_models;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx.errors()
            .into_iter()
            .filter(|e| e.message().contains("does not cover its storage range"))
            .cloned()
            .collect()
    }

    fn fpha_config(hydro_id: i32, source: &str) -> ProductionModelConfig {
        ProductionModelConfig {
            hydro_id: EntityId::from(hydro_id),
            selection_mode: SelectionMode::StageRanges {
                ranges: vec![StageRange {
                    start_stage_id: 0,
                    end_stage_id: None,
                    model: HydroGenerationModel::Fpha,
                    fpha_config: Some(FphaColumnLayout {
                        source: source.into(),
                        volume_discretization_points: None,
                        turbine_discretization_points: None,
                        fitting_window: None,
                        spillage_fit_max_m3s: None,
                        turbined_fit_max_m3s: None,
                    }),
                    reference_volume: None,
                    productivity_mw_per_m3s: None,
                }],
            },
        }
    }

    fn geometry_at(hydro_id: i32, volumes_hm3: &[f64]) -> Vec<HydroGeometryRow> {
        volumes_hm3
            .iter()
            .map(|&volume| make_geom_row(hydro_id, volume, 100.0, 10.0))
            .collect()
    }

    #[test]
    fn fpha_geometry_coverage_is_silent_when_geometry_spans_the_storage_range() {
        let entries = validate_fpha_geometry_coverage(
            vec![make_hydro(1, None)],
            geometry_at(1, &[0.0, 500.0, 1000.0]),
            vec![fpha_config(1, "computed")],
        );
        assert!(entries.is_empty(), "got: {entries:?}");
    }

    #[test]
    fn fpha_geometry_coverage_refuses_geometry_starting_above_the_minimum() {
        let entries = validate_fpha_geometry_coverage(
            vec![named(make_hydro(1, None), "FURNAS")],
            geometry_at(1, &[10.0, 1000.0]),
            vec![fpha_config(1, "computed")],
        );
        assert_eq!(entries.len(), 1, "got: {entries:?}");
        let entry = &entries[0];
        assert_eq!(entry.kind(), ErrorKind::BusinessRuleViolation);
        assert_eq!(
            entry.file.to_string_lossy(),
            "system/hydro_geometry.parquet"
        );
        assert_eq!(entry.entity.as_deref(), Some("Hydro \"FURNAS\" (id=1)"));
        assert!(
            entry.message().contains("[10, 1000]"),
            "{}",
            entry.message()
        );
        assert!(entry.message().contains("[0, 1000]"), "{}", entry.message());
    }

    #[test]
    fn fpha_geometry_coverage_refuses_geometry_ending_below_the_maximum() {
        let entries = validate_fpha_geometry_coverage(
            vec![make_hydro(1, None)],
            geometry_at(1, &[0.0, 900.0]),
            vec![fpha_config(1, "computed")],
        );
        assert_eq!(entries.len(), 1, "got: {entries:?}");
        assert!(
            entries[0].message().contains("[0, 900]"),
            "{}",
            entries[0].message()
        );
    }

    #[test]
    fn fpha_geometry_coverage_admits_geometry_within_the_tolerance() {
        let entries = validate_fpha_geometry_coverage(
            vec![make_hydro(1, None)],
            geometry_at(1, &[0.0, 1000.0 - 1e-7]),
            vec![fpha_config(1, "computed")],
        );
        assert!(entries.is_empty(), "got: {entries:?}");
    }

    #[test]
    fn fpha_geometry_coverage_refuses_geometry_just_past_the_tolerance() {
        let entries = validate_fpha_geometry_coverage(
            vec![make_hydro(1, None)],
            geometry_at(1, &[0.0, 1000.0 - 1e-5]),
            vec![fpha_config(1, "computed")],
        );
        assert_eq!(entries.len(), 1, "got: {entries:?}");
    }

    #[test]
    fn fpha_geometry_coverage_ignores_precomputed_and_constant_plants() {
        for (plant, production_models) in [
            ("precomputed", vec![fpha_config(1, "precomputed")]),
            ("constant", vec![]),
        ] {
            let entries = validate_fpha_geometry_coverage(
                vec![make_hydro(1, None)],
                geometry_at(1, &[10.0, 1000.0]),
                production_models,
            );
            assert!(entries.is_empty(), "{plant}: got {entries:?}");
        }
    }

    #[test]
    fn fpha_geometry_coverage_leaves_a_plant_without_geometry_rows_to_the_prerequisite() {
        let entries = validate_fpha_geometry_coverage(
            vec![make_hydro(1, None), make_hydro(2, None)],
            geometry_at(2, &[0.0, 1000.0]),
            vec![fpha_config(1, "computed"), fpha_config(2, "computed")],
        );
        assert!(entries.is_empty(), "got: {entries:?}");
    }

    #[test]
    fn fpha_geometry_coverage_reports_each_uncovered_plant_once() {
        let entries = validate_fpha_geometry_coverage(
            vec![
                named(make_hydro(1, None), "FURNAS"),
                named(make_hydro(2, None), "ITAIPU"),
            ],
            [
                geometry_at(1, &[10.0, 1000.0]),
                geometry_at(2, &[10.0, 1000.0]),
            ]
            .concat(),
            vec![fpha_config(1, "computed"), fpha_config(2, "computed")],
        );
        let entities: Vec<Option<&str>> = entries.iter().map(|e| e.entity.as_deref()).collect();
        assert_eq!(
            entities,
            vec![
                Some("Hydro \"FURNAS\" (id=1)"),
                Some("Hydro \"ITAIPU\" (id=2)")
            ]
        );
    }

    fn constant_productivity_config(hydro_id: i32) -> ProductionModelConfig {
        ProductionModelConfig {
            hydro_id: EntityId::from(hydro_id),
            selection_mode: SelectionMode::StageRanges {
                ranges: vec![StageRange {
                    start_stage_id: 0,
                    end_stage_id: None,
                    model: HydroGenerationModel::ConstantProductivity,
                    fpha_config: None,
                    reference_volume: None,
                    productivity_mw_per_m3s: None,
                }],
            },
        }
    }

    fn tailrace_flow_effect_warnings(
        name: &str,
        tailrace_flow: TailraceFlow,
        production_models: Vec<ProductionModelConfig>,
    ) -> Vec<ValidationEntry> {
        let mut hydro = make_hydro(1, None);
        hydro.name = name.to_string();
        hydro.tailrace_flow = tailrace_flow;
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        data.production_models = production_models;
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        ctx.warnings()
            .into_iter()
            .filter(|e| e.message().contains("tailrace_flow has no effect"))
            .cloned()
            .collect()
    }

    fn declared_tailrace_flow() -> TailraceFlow {
        TailraceFlow {
            own_outflow_factor: 0.5,
            ..TailraceFlow::default()
        }
    }

    #[test]
    fn tailrace_flow_effect_warns_without_any_fpha_stage() {
        let entries = tailrace_flow_effect_warnings("FURNAS", declared_tailrace_flow(), vec![]);
        assert_eq!(entries.len(), 1, "got: {entries:?}");
        assert_eq!(entries[0].kind(), ErrorKind::ModelQuality);
        assert_eq!(entries[0].file.to_string_lossy(), "system/hydros.json");
        assert_eq!(
            entries[0].entity.as_deref(),
            Some("Hydro \"FURNAS\" (id=1)")
        );
    }

    #[test]
    fn tailrace_flow_effect_warns_for_constant_productivity_config() {
        let entries = tailrace_flow_effect_warnings(
            "FURNAS",
            declared_tailrace_flow(),
            vec![constant_productivity_config(1)],
        );
        assert_eq!(entries.len(), 1, "got: {entries:?}");
    }

    #[test]
    fn tailrace_flow_effect_is_silent_when_fpha_applies() {
        let entries = tailrace_flow_effect_warnings(
            "FURNAS",
            declared_tailrace_flow(),
            vec![fpha_config(1, "computed")],
        );
        assert!(entries.is_empty(), "got: {entries:?}");
    }

    #[test]
    fn tailrace_flow_effect_is_silent_for_the_default_declaration() {
        let entries = tailrace_flow_effect_warnings("FURNAS", TailraceFlow::default(), vec![]);
        assert!(entries.is_empty(), "got: {entries:?}");
    }
    #[test]
    fn hydro_display_matches_the_pre_migration_text() {
        use super::HydroDiagnostic as D;

        let furnas = || EntityLabel::hydro("FURNAS", EntityId(3));

        let table: Vec<(D, &str, &str)> = vec![
            (
                D::CascadeCycle {
                    hydros: vec![
                        EntityLabel::hydro("FURNAS", EntityId(2)),
                        EntityLabel::hydro("ITAIPU", EntityId(5)),
                        EntityLabel::hydro("TUCURUI", EntityId(9)),
                    ],
                },
                "semantic.5a.1",
                "hydro cascade contains a cycle involving: [Hydro \"FURNAS\" (id=2), Hydro \"ITAIPU\" (id=5), Hydro \"TUCURUI\" (id=9)]",
            ),
            (
                D::CascadeCycle {
                    hydros: vec![EntityLabel::hydro("ITAIPU", EntityId(4))],
                },
                "semantic.5a.1",
                "hydro cascade contains a cycle involving: [Hydro \"ITAIPU\" (id=4)]",
            ),
            (
                D::StorageBoundsInverted {
                    hydro: furnas(),
                    min_storage_hm3: 500.5,
                    max_storage_hm3: 100.0,
                },
                "semantic.5a.2",
                "Hydro \"FURNAS\" (id=3): min_storage_hm3 (500.5) > max_storage_hm3 (100); storage bounds are inconsistent",
            ),
            (
                D::TurbinedBoundsInverted {
                    hydro: furnas(),
                    min_turbined_m3s: 80.5,
                    max_turbined_m3s: 40.0,
                },
                "semantic.5a.3",
                "Hydro \"FURNAS\" (id=3): min_turbined_m3s (80.5) > max_turbined_m3s (40); turbine bounds are inconsistent",
            ),
            (
                D::OutflowBoundsInverted {
                    hydro: furnas(),
                    min_outflow_m3s: 60.5,
                    max_outflow_m3s: 30.0,
                },
                "semantic.5a.4",
                "Hydro \"FURNAS\" (id=3): min_outflow_m3s (60.5) > max_outflow_m3s (30); outflow bounds are inconsistent",
            ),
            (
                D::SpillageBoundsInverted {
                    hydro: furnas(),
                    min_spillage_m3s: 20.5,
                    max_spillage_m3s: 10.0,
                },
                "semantic.5a.69",
                "Hydro \"FURNAS\" (id=3): min_spillage_m3s (20.5) > max_spillage_m3s (10); spillage bounds are inconsistent",
            ),
            (
                D::GenerationBoundsInverted {
                    hydro: furnas(),
                    min_generation_mw: 90.5,
                    max_generation_mw: 45.0,
                },
                "semantic.5a.5",
                "Hydro \"FURNAS\" (id=3): min_generation_mw (90.5) > max_generation_mw (45); generation bounds are inconsistent",
            ),
            (
                D::StageStorageBoundsInverted {
                    pairs: vec![
                        (EntityLabel::hydro("FURNAS", EntityId(1)), 2, 150.5, 120.0),
                        (EntityLabel::hydro("ITAIPU", EntityId(4)), 3, 80.0, 60.25),
                    ],
                },
                "semantic.5a.2",
                "min_storage_hm3 exceeds max_storage_hm3 at 2 (hydro, stage) pair(s), so no storage satisfies those stages: Hydro \"FURNAS\" (id=1) at stage 2 (150.5 > 120), Hydro \"ITAIPU\" (id=4) at stage 3 (80 > 60.25)",
            ),
            (
                D::DiversionWithoutChannel {
                    hydro: furnas(),
                    stage_id: 2,
                    block_id: Some(1),
                    field: "min_diversion_m3s",
                    value: 12.5,
                },
                "semantic.5a.46",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 block_id=1 sets min_diversion_m3s=12.5, but the hydro declares no diversion channel; without a channel the diversion column is [0, 0]",
            ),
            (
                D::DiversionWithoutChannel {
                    hydro: furnas(),
                    stage_id: 4,
                    block_id: None,
                    field: "max_diversion_m3s",
                    value: 7.0,
                },
                "semantic.5a.46",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=4 sets max_diversion_m3s=7, but the hydro declares no diversion channel; without a channel the diversion column is [0, 0]",
            ),
            (
                D::EntryNotBeforeExit {
                    entity: EntityLocator::Labelled {
                        label: EntityLabel::thermal("ANGRA 1", EntityId(7)),
                    },
                    entry_stage_id: 5,
                    exit_stage_id: 3,
                },
                "semantic.5a.6",
                "Thermal \"ANGRA 1\" (id=7): entry_stage_id (5) >= exit_stage_id (3); entry must precede exit",
            ),
            (
                D::EntryNotBeforeExit {
                    entity: EntityLocator::Entity {
                        entity_type: "PumpingStation",
                        id: 2,
                    },
                    entry_stage_id: 4,
                    exit_stage_id: 4,
                },
                "semantic.5a.6",
                "PumpingStation 2: entry_stage_id (4) >= exit_stage_id (4); entry must precede exit",
            ),
            (
                D::FillingStartStageUnknown {
                    hydro: furnas(),
                    start_stage_id: 99,
                },
                "semantic.5a.7",
                "Hydro \"FURNAS\" (id=3): filling.start_stage_id (99) is not a valid study stage ID",
            ),
            (
                D::FillingWithoutEntry { hydro: furnas() },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): filling is set but entry_stage_id is absent; a filling config requires an entry_stage_id to fill toward (a bare entry_stage_id without filling is a valid non-filling commissioning window)",
            ),
            (
                D::FillingStartNotBeforeEntry {
                    hydro: furnas(),
                    start_stage_id: 4,
                    entry_stage_id: 4,
                },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): filling.start_stage_id (4) must be less than entry_stage_id (4); the filling phase must precede operation",
            ),
            (
                D::FillingSeedNotBelowDeadVolume {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 120.5,
                    min_storage_hm3: 100.0,
                },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): filling_storage seed (120.5) must lie in [0, min_storage_hm3) = [0, 100); the seed must be strictly below the dead volume",
            ),
            (
                D::FillingSeedNotBelowDeadVolume {
                    hydro: furnas(),
                    legacy_format: false,
                    seed: 120.5,
                    min_storage_hm3: 100.0,
                },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): boundary_conditions.json storage_hm3 seed (120.5) must lie in [0, min_storage_hm3) = [0, 100); the seed must be strictly below the dead volume",
            ),
            (
                D::FillingHydroHasExit {
                    hydro: furnas(),
                    exit_stage_id: 8,
                },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): exit_stage_id (8) is set on a filling hydro; a filling hydro is entry-only and exit is ill-posed for a state-carrying reservoir",
            ),
            (
                D::FillingSeedNotEmpty {
                    hydro: furnas(),
                    legacy_format: false,
                    seed: 5.5,
                    start_stage_id: 2,
                },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): boundary_conditions.json storage_hm3 seed (5.5) must be 0 (empty pit) when start_stage_id (2) > 0; a PreFilling phase freezes storage at the seed before the dam exists",
            ),
            (
                D::FillingSeedNotEmpty {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 5.5,
                    start_stage_id: 2,
                },
                "semantic.5a.7a",
                "Hydro \"FURNAS\" (id=3): filling_storage seed (5.5) must be 0 (empty pit) when start_stage_id (2) > 0; a PreFilling phase freezes storage at the seed before the dam exists",
            ),
            (
                D::InitialStorageOutOfRange {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 900.5,
                    min_storage_hm3: 100.0,
                    max_storage_hm3: 800.0,
                },
                "semantic.5a.53",
                "Hydro \"FURNAS\" (id=3): initial storage (900.5) must lie in [min_storage_hm3, max_storage_hm3] = [100, 800]",
            ),
            (
                D::InitialStorageOutOfRange {
                    hydro: furnas(),
                    legacy_format: false,
                    seed: 900.5,
                    min_storage_hm3: 100.0,
                    max_storage_hm3: 800.0,
                },
                "semantic.5a.53",
                "Hydro \"FURNAS\" (id=3): initial storage (storage_hm3 = 900.5) must lie in [min_storage_hm3, max_storage_hm3] = [100, 800]",
            ),
            (
                D::FillingHydroSeedInStorage { hydro: furnas() },
                "semantic.5a.54",
                "Hydro \"FURNAS\" (id=3): has a filling configuration, so its initial storage belongs in filling_storage, not storage",
            ),
            (
                D::NonFillingHydroSeedInFillingStorage { hydro: furnas() },
                "semantic.5a.54",
                "Hydro \"FURNAS\" (id=3): has no filling configuration, so its initial storage belongs in storage, not filling_storage",
            ),
            (
                D::InitialStorageBelowFirstStageMinimum {
                    hydro: furnas(),
                    legacy_format: false,
                    seed: 50.5,
                    min_storage_hm3: 80.0,
                    stage_id: 2,
                },
                "semantic.5a.55",
                "Hydro \"FURNAS\" (id=3): initial storage (storage_hm3 = 50.5) lies below the minimum storage (80) at the end of stage 2, its first operating stage; that stage must reach it from its own inflow",
            ),
            (
                D::InitialStorageAboveFirstStageMaximum {
                    hydro: furnas(),
                    legacy_format: true,
                    seed: 950.5,
                    max_storage_hm3: 900.0,
                    stage_id: 2,
                },
                "semantic.5a.55",
                "Hydro \"FURNAS\" (id=3): initial storage (950.5) lies above the maximum storage (900) at the end of stage 2, its first operating stage; that stage must release the excess",
            ),
            (
                D::HardStorageFloorRises {
                    rises: vec![
                        (EntityLabel::hydro("FURNAS", EntityId(1)), 2, 150.5, 120.0),
                        (EntityLabel::hydro("ITAIPU", EntityId(4)), 3, 80.0, 60.25),
                    ],
                },
                "semantic.5a.67",
                "Minimum storage rises above the floor of the previous stage at 2 (hydro, stage) pair(s), so a stage whose inflow cannot cover the rise is infeasible: Hydro \"FURNAS\" (id=1) at stage 2 (150.5 > 120), Hydro \"ITAIPU\" (id=4) at stage 3 (80 > 60.25)",
            ),
            (
                D::PrefillingMinOutflowIgnored {
                    ignored: vec![
                        (EntityLabel::hydro("FURNAS", EntityId(1)), 2, 30.5),
                        (EntityLabel::hydro("ITAIPU", EntityId(4)), 3, 12.0),
                    ],
                },
                "semantic.5a.73",
                "A minimum outflow has no effect before a hydro enters operation or starts filling, or after it leaves operation, at 2 (hydro, stage) pair(s): Hydro \"FURNAS\" (id=1) at stage 2 (30.5), Hydro \"ITAIPU\" (id=4) at stage 3 (12)",
            ),
            (
                D::GeometryVolumeNotIncreasing {
                    hydro: furnas(),
                    previous_volume_hm3: 200.5,
                    volume_hm3: 200.5,
                },
                "semantic.5a.8",
                "Hydro \"FURNAS\" (id=3): volume_hm3 values are not strictly increasing (200.5 then 200.5); geometry curve must have strictly increasing volume",
            ),
            (
                D::GeometryHeightDecreasing {
                    hydro: furnas(),
                    previous_height_m: 310.5,
                    height_m: 305.0,
                },
                "semantic.5a.9",
                "Hydro \"FURNAS\" (id=3): height_m values are not non-decreasing (310.5 then 305); geometry curve must have non-decreasing height with volume",
            ),
            (
                D::GeometryAreaDecreasing {
                    hydro: furnas(),
                    previous_area_km2: 40.5,
                    area_km2: 38.0,
                },
                "semantic.5a.10",
                "Hydro \"FURNAS\" (id=3): area_km2 values are not non-decreasing (40.5 then 38); geometry curve must have non-decreasing area with volume",
            ),
            (
                D::EvaporationWithoutGeometry { hydro: furnas() },
                "semantic.5a.50",
                "Hydro \"FURNAS\" (id=3) has evaporation_coefficients_mm but no geometry data in hydro_geometry.parquet; evaporation linearization requires area-volume curve data",
            ),
            (
                D::FphaGeometryDoesNotCoverStorage {
                    hydro: furnas(),
                    geometry_min_hm3: 200.5,
                    geometry_max_hm3: 700.0,
                    min_storage_hm3: 100.0,
                    max_storage_hm3: 800.0,
                },
                "semantic.5a.66",
                "Hydro \"FURNAS\" (id=3): the hydro_geometry.parquet volume range [200.5, 700] hm³ does not cover its storage range [100, 800] hm³, over which its computed FPHA planes are fitted; extend the geometry to cover it",
            ),
            (
                D::FphaVolumeCoefficientNegative {
                    hydro: furnas(),
                    stage_id: Some(2),
                    plane_id: 1,
                    gamma_v: -0.5,
                },
                "semantic.5a.12",
                "Hydro \"FURNAS\" (id=3) (stage=2, plane=1): gamma_v (-0.5) must be non-negative (>= 0); power must not decrease with volume/head (zero is valid for constant-head plants)",
            ),
            (
                D::FphaVolumeCoefficientNegative {
                    hydro: furnas(),
                    stage_id: None,
                    plane_id: 1,
                    gamma_v: -0.5,
                },
                "semantic.5a.12",
                "Hydro \"FURNAS\" (id=3) (stage=all, plane=1): gamma_v (-0.5) must be non-negative (>= 0); power must not decrease with volume/head (zero is valid for constant-head plants)",
            ),
            (
                D::FphaSpillageCoefficientPositive {
                    hydro: furnas(),
                    stage_id: None,
                    plane_id: 2,
                    gamma_s: 0.25,
                },
                "semantic.5a.12",
                "Hydro \"FURNAS\" (id=3) (stage=all, plane=2): gamma_s (0.25) must be non-positive (<= 0); power must not increase with spillage",
            ),
            (
                D::FphaSpillageCoefficientPositive {
                    hydro: furnas(),
                    stage_id: Some(6),
                    plane_id: 2,
                    gamma_s: 0.25,
                },
                "semantic.5a.12",
                "Hydro \"FURNAS\" (id=3) (stage=6, plane=2): gamma_s (0.25) must be non-positive (<= 0); power must not increase with spillage",
            ),
            (
                D::FphaStageWithoutPlanes {
                    hydro: furnas(),
                    stage_id: Some(4),
                },
                "semantic.5a.11",
                "Hydro \"FURNAS\" (id=3) (stage=4): no FPHA planes defined; at least 1 plane is required",
            ),
            (
                D::FphaStageWithoutPlanes {
                    hydro: furnas(),
                    stage_id: None,
                },
                "semantic.5a.11",
                "Hydro \"FURNAS\" (id=3) (stage=all): no FPHA planes defined; at least 1 plane is required",
            ),
            (
                D::TailraceFlowNoEffect { hydro: furnas() },
                "semantic.5a.70",
                "Hydro \"FURNAS\" (id=3): tailrace_flow has no effect because the hydro uses FPHA at no study stage; select FPHA in extensions/production_models.json or remove tailrace_flow",
            ),
            (
                D::UnitGroupDuplicateId {
                    hydro: furnas(),
                    unit_group_id: 2,
                },
                "semantic.5a.39",
                "Hydro \"FURNAS\" (id=3): unit group id 2 is declared more than once; unit group ids must be unique within a plant",
            ),
            (
                D::UnitGroupTurbinedBoundsInverted {
                    hydro: furnas(),
                    unit_group_id: 2,
                    min_turbined_m3s: 80.5,
                    max_turbined_m3s: 40.0,
                },
                "semantic.5a.40",
                "Hydro \"FURNAS\" (id=3) unit group 2: min_turbined_m3s (80.5) > max_turbined_m3s (40); unit group turbine bounds are inconsistent",
            ),
            (
                D::UnitGroupGenerationBoundsInverted {
                    hydro: furnas(),
                    unit_group_id: 2,
                    min_generation_mw: 90.5,
                    max_generation_mw: 45.0,
                },
                "semantic.5a.40",
                "Hydro \"FURNAS\" (id=3) unit group 2: min_generation_mw (90.5) > max_generation_mw (45); unit group generation bounds are inconsistent",
            ),
            (
                D::UnitGroupTurbinedMaximaExceedPlant {
                    hydro: furnas(),
                    unit_group_sum_m3s: 250.5,
                    unit_group_count: 2,
                    plant_max_turbined_m3s: 200.0,
                },
                "semantic.5a.41",
                "Hydro \"FURNAS\" (id=3): unit group max_turbined_m3s sums to 250.5 across 2 unit groups, exceeding the plant's own max_turbined_m3s (200); the plant value is the envelope, so declaring unit groups cannot increase a plant's capacity",
            ),
            (
                D::UnitGroupGenerationMaximaExceedPlant {
                    hydro: furnas(),
                    unit_group_sum_mw: 550.5,
                    unit_group_count: 2,
                    plant_max_generation_mw: 500.0,
                },
                "semantic.5a.41",
                "Hydro \"FURNAS\" (id=3): unit group max_generation_mw sums to 550.5 across 2 unit groups, exceeding the plant's own max_generation_mw (500); the plant value is the envelope, so declaring unit groups cannot increase a plant's capacity",
            ),
            (
                D::UnitGroupTurbinedMinimaBelowPlant {
                    hydro: furnas(),
                    unit_group_sum_m3s: 20.5,
                    unit_group_count: 2,
                    plant_min_turbined_m3s: 50.0,
                },
                "semantic.5a.44",
                "Hydro \"FURNAS\" (id=3): unit group min_turbined_m3s sums to 20.5 across 2 unit groups, below the plant's own min_turbined_m3s (50); the plant's declared minimum is a floor its unit groups must be able to cover",
            ),
            (
                D::UnitGroupGenerationMinimaBelowPlant {
                    hydro: furnas(),
                    unit_group_sum_mw: 30.5,
                    unit_group_count: 2,
                    plant_min_generation_mw: 60.0,
                },
                "semantic.5a.44",
                "Hydro \"FURNAS\" (id=3): unit group min_generation_mw sums to 30.5 across 2 unit groups, below the plant's own min_generation_mw (60); the plant's declared minimum is a floor its unit groups must be able to cover",
            ),
        ];

        for (diagnostic, id, text) in &table {
            assert_eq!(diagnostic.rule().id, *id, "{diagnostic:?}");
            assert_eq!(&diagnostic.to_string(), text, "{diagnostic:?}");
        }
        for (name, sample) in D::samples() {
            assert!(
                table.iter().any(|(diagnostic, _, _)| *diagnostic == sample),
                "sample {name} has no row in the oracle table"
            );
        }
    }

    #[test]
    fn hydro_findings_carry_their_entity_locator() {
        let mut inverted = make_hydro(5, None);
        inverted.min_storage_hm3 = 200.0;
        inverted.max_storage_hm3 = 100.0;

        let mut evaporating = make_hydro(6, None);
        evaporating.evaporation_coefficients_mm = Some([1.0; 12]);

        let mut grouped = make_hydro(7, None);
        grouped.max_turbined_m3s = 400.0;
        grouped.max_generation_mw = 400.0;
        grouped.unit_groups = vec![make_unit_group(3, 1, 0.0, 400.0, 900.0, 400.0)];

        let mut thermal = make_thermal(8, 0.0, 100.0);
        thermal.entry_stage_id = Some(4);
        thermal.exit_stage_id = Some(2);

        let data = make_data(
            vec![inverted, evaporating, grouped],
            vec![thermal],
            vec![],
            make_stages(vec![0]),
            vec![],
            vec![],
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let entries: Vec<&ValidationEntry> =
            ctx.errors().into_iter().chain(ctx.warnings()).collect();

        let [inverted_label, evaporating_label, grouped_label] =
            [&data.hydros[0], &data.hydros[1], &data.hydros[2]].map(Hydro::label);
        for (locator, entity) in [
            (
                EntityLocator::Labelled {
                    label: inverted_label,
                },
                "Hydro \"Hydro 5\" (id=5)",
            ),
            (
                EntityLocator::Labelled {
                    label: data.thermals[0].label(),
                },
                "Thermal \"Thermal 8\" (id=8)",
            ),
            (
                EntityLocator::UnitGroup {
                    hydro: grouped_label,
                    unit_group_id: 3,
                },
                "Hydro \"Hydro 7\" (id=7) unit group 3",
            ),
            (
                EntityLocator::Labelled {
                    label: evaporating_label,
                },
                "Hydro \"Hydro 6\" (id=6)",
            ),
        ] {
            assert_eq!(locator.to_string(), entity);
            assert!(
                entries
                    .iter()
                    .any(|e| e.locator() == Some(&locator) && e.entity.as_deref() == Some(entity)),
                "no finding carries {locator:?} with entity {entity:?}, got: {:?}",
                entries
                    .iter()
                    .map(|e| (&e.entity, e.locator()))
                    .collect::<Vec<_>>()
            );
        }
    }
}
