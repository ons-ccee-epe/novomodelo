//! Layer 5a — validation of the bound-override families and the bus deficit
//! override: block-axis rules for the Parquet families, plus block_id-agnostic
//! stage-wide envelope rules (e.g. `check_bound_raises_declared_capacity` and its
//! group-axis mirror `check_group_bound_raises_declared_capacity`).
//!
//! [`resolve_bounds`](crate::resolution::resolve_bounds) resolves each family's
//! `block_id` through the four-layer bound-precedence law described alongside
//! the [applicability table](crate::constraints::bounds) and is deliberately
//! infallible: its `block_slot` helper silently skips a row whose `block_id` is
//! negative or outside `[0, n_blocks)` for the row's stage, and other callers of
//! the resolver depend on that tolerance. Rejecting the same row loudly is
//! therefore this module's job, run before `ctx.into_result()?` aborts the load
//! and the resolver ever sees it.

use std::collections::{HashMap, HashSet};
use std::fmt;

use novomodelo_core::entity_label::EntityKind;
use novomodelo_core::{
    EntityId, EntityLabel, Hydro, HydroUnitGroup, bus_label, hydro_label, thermal_label,
};

use super::super::{
    ValidationContext,
    rules::{self, ValidationRule},
    schema::ParsedData,
};
use super::envelope_tolerance;

/// The entity types an override row cites by family and id; the `Display` text is the English
/// name, and `GenericConstraint` names the generic-constraint file family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundFamily {
    /// A transmission line.
    Line,
    /// A pumping station.
    Pumping,
    /// An energy contract.
    Contract,
    /// A generic constraint.
    GenericConstraint,
    /// A non-controllable source.
    NonControllableSource,
}

impl fmt::Display for BoundFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Line => "Line",
            Self::Pumping => "Pumping",
            Self::Contract => "Contract",
            Self::GenericConstraint => "GenericConstraint",
            Self::NonControllableSource => "NonControllableSource",
        })
    }
}

/// The entity an override row names.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundSubject {
    /// A hydro, thermal or bus, cited by name and id.
    Named(EntityLabel),
    /// Any other entity, cited by its family and id.
    ById {
        /// Entity type of the row.
        family: BoundFamily,
        /// Entity id of the row.
        id: i32,
    },
}

impl fmt::Display for BoundSubject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Named(label) => write!(f, "{label}"),
            Self::ById { family, id } => write!(f, "{family} {id}"),
        }
    }
}

/// A finding of the bound-override checks; the variants carry the values its message is
/// built from, and the `Display` text is the English rendering. A `subject` field is the
/// [`BoundSubject`] the override row names, a `hydro`, `thermal` or `bus` field the
/// [`EntityLabel`] of the cited plant or bus, and a `row_label` field the name of the override
/// table, a verbatim identifier; a `group_id` field is `Some` for a hydro unit group row.
#[derive(Debug, Clone, PartialEq)]
pub enum BlockBoundsDiagnostic {
    /// An override row's `block_id` is negative or not below the stage's block count.
    BlockIdOutOfRange {
        /// The entity the row names.
        subject: BoundSubject,
        /// Hydro unit group id, for a group row.
        group_id: Option<i32>,
        /// Override table of the row.
        row_label: &'static str,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row.
        block_id: i32,
        /// Number of blocks the stage declares.
        block_count: usize,
    },
    /// An override row's `stage_id` is not a study stage.
    StageUnknown {
        /// The entity the row names.
        subject: BoundSubject,
        /// Hydro unit group id, for a group row.
        group_id: Option<i32>,
        /// Override table of the row.
        row_label: &'static str,
        /// Stage id of the row.
        stage_id: i32,
    },
    /// A bus deficit override repeats one segment of one `(bus, stage, block)` key.
    BusDeficitSegmentDuplicate {
        /// The bus.
        bus: EntityLabel,
        /// `segment_index` of the repeated segment.
        segment_index: i32,
        /// Stage id of the key.
        stage_id: i32,
        /// Block id of the key; `None` for a stage-wide row.
        block_id: Option<i32>,
    },
    /// Two override rows set one column for one `(entity, stage, block)` key.
    ColumnDuplicate {
        /// The entity the rows name.
        subject: BoundSubject,
        /// Hydro unit group id, for group rows.
        group_id: Option<i32>,
        /// Override table of the rows.
        row_label: &'static str,
        /// The column set twice.
        column: &'static str,
        /// Stage id of the rows.
        stage_id: i32,
        /// Block id of the rows; `None` for stage-wide rows.
        block_id: Option<i32>,
    },
    /// A `hydro_bounds` row sets a storage bound together with a `block_id`.
    BlockIdOnStorageBound {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// The storage column the row sets.
        column: &'static str,
        /// Block id of the row.
        block_id: i32,
    },
    /// A `hydro_bounds` row sets `filling_min_rate_m3s` together with a `block_id`.
    BlockIdOnFillingRate {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row.
        block_id: i32,
    },
    /// A `hydro_bounds` row sets `water_withdrawal_m3s` together with a `block_id`.
    BlockIdOnWaterWithdrawal {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row.
        block_id: i32,
    },
    /// A `thermal_bounds` row of an anticipated thermal carries a `block_id`.
    BlockIdOnAnticipatedThermal {
        /// The thermal.
        thermal: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row.
        block_id: i32,
    },
    /// A `hydro_bounds` row raises a maximum above the hydro's declared value.
    BoundRaisesPlantCapacity {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row, when it names one.
        block_id: Option<i32>,
        /// The column the row raises.
        column: &'static str,
        /// The value the row sets.
        value: f64,
        /// The hydro's declared value of the column.
        declared: f64,
    },
    /// A `hydro_bounds` row sets `max_storage_hm3` above the reservoir's maximum.
    BoundAboveReservoirMaximum {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row, when it names one.
        block_id: Option<i32>,
        /// The value the row sets (hm³).
        value: f64,
        /// The reservoir's `max_storage_hm3`.
        reservoir_max_storage_hm3: f64,
    },
    /// A `hydro_bounds` row sets `min_storage_hm3` below the reservoir's dead volume.
    BoundBelowReservoirMinimum {
        /// The hydro.
        hydro: EntityLabel,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row, when it names one.
        block_id: Option<i32>,
        /// The value the row sets (hm³).
        value: f64,
        /// The reservoir's `min_storage_hm3`.
        reservoir_min_storage_hm3: f64,
    },
    /// A `hydro_unit_group_bounds` row raises a maximum above the group's declared value.
    BoundRaisesGroupCapacity {
        /// The hydro.
        hydro: EntityLabel,
        /// Hydro unit group id.
        group_id: i32,
        /// Stage id of the row.
        stage_id: i32,
        /// Block id of the row, when it names one.
        block_id: Option<i32>,
        /// The column the row raises.
        column: &'static str,
        /// The value the row sets.
        value: f64,
        /// The group's declared value of the column.
        declared: f64,
    },
}

impl BlockBoundsDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::BlockIdOutOfRange { .. } => &rules::SEMANTIC_BOUND_ROW_BLOCK_OUT_OF_RANGE,
            Self::StageUnknown { .. } => &rules::SEMANTIC_BOUND_ROW_STAGE_UNKNOWN,
            Self::BusDeficitSegmentDuplicate { .. } | Self::ColumnDuplicate { .. } => {
                &rules::SEMANTIC_BOUND_ROW_DUPLICATE
            }
            Self::BlockIdOnStorageBound { .. }
            | Self::BlockIdOnFillingRate { .. }
            | Self::BlockIdOnWaterWithdrawal { .. } => {
                &rules::SEMANTIC_BOUND_ROW_BLOCK_ON_STAGE_COLUMN
            }
            Self::BlockIdOnAnticipatedThermal { .. } => {
                &rules::SEMANTIC_BOUND_ROW_BLOCK_ON_ANTICIPATED_THERMAL
            }
            Self::BoundRaisesPlantCapacity { .. } => {
                &rules::SEMANTIC_BOUND_ROW_RAISES_PLANT_CAPACITY
            }
            Self::BoundAboveReservoirMaximum { .. } | Self::BoundBelowReservoirMinimum { .. } => {
                &rules::SEMANTIC_BOUND_ROW_WIDENS_RESERVOIR_RANGE
            }
            Self::BoundRaisesGroupCapacity { .. } => {
                &rules::SEMANTIC_BOUND_ROW_RAISES_GROUP_CAPACITY
            }
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "BlockIdOutOfRange",
                Self::BlockIdOutOfRange {
                    subject: BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
                    group_id: None,
                    row_label: "thermal_bounds",
                    stage_id: 2,
                    block_id: 5,
                    block_count: 3,
                },
            ),
            (
                "StageUnknown",
                Self::StageUnknown {
                    subject: BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
                    group_id: None,
                    row_label: "thermal_bounds",
                    stage_id: 9,
                },
            ),
            (
                "BusDeficitSegmentDuplicate",
                Self::BusDeficitSegmentDuplicate {
                    bus: EntityLabel::bus("SUDESTE", EntityId(1)),
                    segment_index: 0,
                    stage_id: 2,
                    block_id: None,
                },
            ),
            (
                "ColumnDuplicate",
                Self::ColumnDuplicate {
                    subject: BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
                    group_id: None,
                    row_label: "thermal_bounds",
                    column: "max_generation_mw",
                    stage_id: 2,
                    block_id: None,
                },
            ),
            (
                "BlockIdOnStorageBound",
                Self::BlockIdOnStorageBound {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    column: "min_storage_hm3",
                    block_id: 1,
                },
            ),
            (
                "BlockIdOnFillingRate",
                Self::BlockIdOnFillingRate {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: 1,
                },
            ),
            (
                "BlockIdOnWaterWithdrawal",
                Self::BlockIdOnWaterWithdrawal {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: 1,
                },
            ),
            (
                "BlockIdOnAnticipatedThermal",
                Self::BlockIdOnAnticipatedThermal {
                    thermal: EntityLabel::thermal("ANGRA 1", EntityId(3)),
                    stage_id: 2,
                    block_id: 1,
                },
            ),
            (
                "BoundRaisesPlantCapacity",
                Self::BoundRaisesPlantCapacity {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: None,
                    column: "max_turbined_m3s",
                    value: 600.5,
                    declared: 500.0,
                },
            ),
            (
                "BoundAboveReservoirMaximum",
                Self::BoundAboveReservoirMaximum {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: None,
                    value: 1200.5,
                    reservoir_max_storage_hm3: 1000.0,
                },
            ),
            (
                "BoundBelowReservoirMinimum",
                Self::BoundBelowReservoirMinimum {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: None,
                    value: 50.5,
                    reservoir_min_storage_hm3: 100.0,
                },
            ),
            (
                "BoundRaisesGroupCapacity",
                Self::BoundRaisesGroupCapacity {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    group_id: 2,
                    stage_id: 1,
                    block_id: None,
                    column: "max_generation_mw",
                    value: 350.5,
                    declared: 300.0,
                },
            ),
        ]
    }
}

fn write_block_id_on_stage_level_column(
    f: &mut fmt::Formatter<'_>,
    hydro: &EntityLabel,
    stage_id: i32,
    column: &str,
    block_id: i32,
    reason: &str,
) -> fmt::Result {
    write!(
        f,
        "{hydro}: hydro_bounds row at stage_id={stage_id} sets \
         {column} with block_id={block_id}, but {reason}; remove the block_id \
         or move the value to a stage-wide row"
    )
}

// RATIONALE: one arm per variant keeps each message beside its fields; a new variant must add its text here.
#[allow(clippy::too_many_lines)]
impl fmt::Display for BlockBoundsDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockIdOutOfRange {
                subject,
                group_id,
                row_label,
                stage_id,
                block_id,
                block_count,
            } => write!(
                f,
                "{subject}{}: {row_label} row at stage_id={stage_id} has \
                 block_id={block_id} but stage {stage_id} declares only {block_count} block(s) \
                 (valid range: 0..{block_count})",
                group_id_message_clause(*group_id)
            ),
            Self::StageUnknown {
                subject,
                group_id,
                row_label,
                stage_id,
            } => write!(
                f,
                "{subject}{}: {row_label} override names stage_id={stage_id}, \
                 which is not a declared study stage",
                group_id_message_clause(*group_id)
            ),
            Self::BusDeficitSegmentDuplicate {
                bus,
                segment_index,
                stage_id,
                block_id,
            } => write!(
                f,
                "{bus}: penalty_overrides_bus_deficit sets depth_mw of segment_index={segment_index} twice for \
                 stage_id={stage_id}, {}",
                block_scope(*block_id)
            ),
            Self::ColumnDuplicate {
                subject,
                group_id,
                row_label,
                column,
                stage_id,
                block_id,
            } => write!(
                f,
                "{subject}{}: {row_label} sets {column} twice for \
                 stage_id={stage_id}, {}",
                group_id_message_clause(*group_id),
                block_scope(*block_id)
            ),
            Self::BlockIdOnStorageBound {
                hydro,
                stage_id,
                column,
                block_id,
            } => write_block_id_on_stage_level_column(
                f,
                hydro,
                *stage_id,
                column,
                *block_id,
                "storage bounds are stage-level and have no per-block variable",
            ),
            Self::BlockIdOnFillingRate {
                hydro,
                stage_id,
                block_id,
            } => write_block_id_on_stage_level_column(
                f,
                hydro,
                *stage_id,
                "filling_min_rate_m3s",
                *block_id,
                "the filling schedule is stage-level and has no per-block variable",
            ),
            Self::BlockIdOnWaterWithdrawal {
                hydro,
                stage_id,
                block_id,
            } => write_block_id_on_stage_level_column(
                f,
                hydro,
                *stage_id,
                "water_withdrawal_m3s",
                *block_id,
                "water withdrawal is stage-level and has no per-block variable",
            ),
            Self::BlockIdOnAnticipatedThermal {
                thermal,
                stage_id,
                block_id,
            } => write!(
                f,
                "{thermal}: thermal_bounds row at stage_id={stage_id} \
                 carries block_id={block_id}, but the thermal declares \
                 anticipated_config; its commitment decision is stage-level while \
                 delivery-stage reconciliation compares each block's bounds, so \
                 per-block bounds can make a valid commitment unsatisfiable at \
                 training time"
            ),
            Self::BoundRaisesPlantCapacity {
                hydro,
                stage_id,
                block_id,
                column,
                value,
                declared,
            } => write!(
                f,
                "{hydro}: hydro_bounds row at stage_id={stage_id}{} sets \
                 {column}={value}, raising it above the plant's declared {column} ({declared}) in \
                 system/hydros.json; declare the plant at its final (post-uprate) {column} instead \
                 and add hydro_bounds rows tightening the earlier stages down to their true value",
                block_id_clause(*block_id)
            ),
            Self::BoundAboveReservoirMaximum {
                hydro,
                stage_id,
                block_id,
                value,
                reservoir_max_storage_hm3,
            } => write!(
                f,
                "{hydro}: hydro_bounds row at stage_id={stage_id}{} sets \
                 max_storage_hm3={value}, above the reservoir's max_storage_hm3 ({reservoir_max_storage_hm3}) in \
                 system/hydros.json; a stage's storage bounds must lie within the \
                 reservoir's range",
                block_id_clause(*block_id)
            ),
            Self::BoundBelowReservoirMinimum {
                hydro,
                stage_id,
                block_id,
                value,
                reservoir_min_storage_hm3,
            } => write!(
                f,
                "{hydro}: hydro_bounds row at stage_id={stage_id}{} sets \
                 min_storage_hm3={value}, below the reservoir's min_storage_hm3 ({reservoir_min_storage_hm3}) in \
                 system/hydros.json; a stage's storage bounds must lie within the \
                 reservoir's range",
                block_id_clause(*block_id)
            ),
            Self::BoundRaisesGroupCapacity {
                hydro,
                group_id,
                stage_id,
                block_id,
                column,
                value,
                declared,
            } => write!(
                f,
                "{hydro}{}: hydro_unit_group_bounds row at stage_id={stage_id}{} \
                 sets {column}={value}, raising it above the group's declared {column} ({declared}) in \
                 system/hydros.json; declare the group at its final (post-uprate) {column} instead and \
                 add hydro_unit_group_bounds rows tightening the earlier stages down to their true value",
                group_id_message_clause(Some(*group_id)),
                block_id_clause(*block_id)
            ),
        }
    }
}

/// Per-family constants the rejection messages need: how the id is cited (by name for a
/// hydro, thermal or bus, by family and id otherwise), the row's id-field name, the row-kind
/// label, and the source Parquet path.
struct FamilyMeta {
    citation: Citation,
    entity_label: &'static str,
    row_label: &'static str,
    file: &'static str,
}

#[derive(Clone, Copy)]
enum Citation {
    ByName(EntityKind),
    ById(BoundFamily),
}

const THERMAL: FamilyMeta = FamilyMeta {
    citation: Citation::ByName(EntityKind::Thermal),
    entity_label: "thermal_id",
    row_label: "thermal_bounds",
    file: "constraints/thermal_bounds.parquet",
};

const HYDRO: FamilyMeta = FamilyMeta {
    citation: Citation::ByName(EntityKind::Hydro),
    entity_label: "hydro_id",
    row_label: "hydro_bounds",
    file: "constraints/hydro_bounds.parquet",
};

const LINE: FamilyMeta = FamilyMeta {
    citation: Citation::ById(BoundFamily::Line),
    entity_label: "line_id",
    row_label: "line_bounds",
    file: "constraints/line_bounds.parquet",
};

const PUMPING: FamilyMeta = FamilyMeta {
    citation: Citation::ById(BoundFamily::Pumping),
    entity_label: "pumping_station_id",
    row_label: "pumping_bounds",
    file: "constraints/pumping_bounds.parquet",
};

const CONTRACT: FamilyMeta = FamilyMeta {
    citation: Citation::ById(BoundFamily::Contract),
    entity_label: "contract_id",
    row_label: "contract_bounds",
    file: "constraints/contract_bounds.parquet",
};

const HYDRO_UNIT_GROUP: FamilyMeta = FamilyMeta {
    citation: Citation::ByName(EntityKind::Hydro),
    entity_label: "hydro_id",
    row_label: "hydro_unit_group_bounds",
    file: "constraints/hydro_unit_group_bounds.parquet",
};

const GENERIC_CONSTRAINT: FamilyMeta = FamilyMeta {
    citation: Citation::ById(BoundFamily::GenericConstraint),
    entity_label: "constraint_id",
    row_label: "generic_constraint_bounds",
    file: "constraints/generic_constraint_bounds.parquet",
};

const BUS_DEFICIT: FamilyMeta = FamilyMeta {
    citation: Citation::ByName(EntityKind::Bus),
    entity_label: "bus_id",
    row_label: "penalty_overrides_bus_deficit",
    file: "constraints/penalty_overrides_bus_deficit.parquet",
};

const BUS_PENALTY: FamilyMeta = FamilyMeta {
    citation: Citation::ByName(EntityKind::Bus),
    entity_label: "bus_id",
    row_label: "penalty_overrides_bus",
    file: "constraints/penalty_overrides_bus.parquet",
};

const LINE_PENALTY: FamilyMeta = FamilyMeta {
    citation: Citation::ById(BoundFamily::Line),
    entity_label: "line_id",
    row_label: "penalty_overrides_line",
    file: "constraints/penalty_overrides_line.parquet",
};

const HYDRO_PENALTY: FamilyMeta = FamilyMeta {
    citation: Citation::ByName(EntityKind::Hydro),
    entity_label: "hydro_id",
    row_label: "penalty_overrides_hydro",
    file: "constraints/penalty_overrides_hydro.parquet",
};

const NCS_PENALTY: FamilyMeta = FamilyMeta {
    citation: Citation::ById(BoundFamily::NonControllableSource),
    entity_label: "ncs_id",
    row_label: "penalty_overrides_ncs",
    file: "constraints/penalty_overrides_ncs.parquet",
};

impl FamilyMeta {
    fn subject(&self, data: &ParsedData, entity_id: i32) -> BoundSubject {
        let id = EntityId(entity_id);
        match self.citation {
            Citation::ByName(EntityKind::Hydro) => {
                BoundSubject::Named(hydro_label(&data.hydros, id))
            }
            Citation::ByName(EntityKind::Thermal) => {
                BoundSubject::Named(thermal_label(&data.thermals, id))
            }
            Citation::ByName(EntityKind::Bus) => BoundSubject::Named(bus_label(&data.buses, id)),
            Citation::ById(family) => BoundSubject::ById {
                family,
                id: entity_id,
            },
        }
    }
}

/// `", hydro_unit_group_id={g}"` for `Some(g)`, else empty — the extra key
/// axis a group row's `entity` field carries that the five plant-level
/// families never set.
fn group_id_entity_clause(group_id: Option<i32>) -> String {
    match group_id {
        Some(g) => format!(", hydro_unit_group_id={g}"),
        None => String::new(),
    }
}

/// `", unit group {g}"` for `Some(g)`, else empty — the prose counterpart of
/// [`group_id_entity_clause`] for rejection messages.
fn group_id_message_clause(group_id: Option<i32>) -> String {
    match group_id {
        Some(g) => format!(", unit group {g}"),
        None => String::new(),
    }
}

/// `", block_id={b}"` for `Some(b)`, else empty — shared by the capacity and
/// reservoir-range messages.
fn block_id_clause(block_id: Option<i32>) -> String {
    match block_id {
        Some(b) => format!(", block_id={b}"),
        None => String::new(),
    }
}

/// `"block_id={b}"` for `Some(b)`, else `"stage-wide"` — the key scope the duplicate-row
/// messages name.
fn block_scope(block_id: Option<i32>) -> String {
    match block_id {
        Some(b) => format!("block_id={b}"),
        None => "stage-wide".to_string(),
    }
}

/// [`rules::SEMANTIC_BOUND_ROW_BLOCK_OUT_OF_RANGE`]: rejects an override row whose
/// `block_id` is negative or outside `[0, n_blocks)` for the stage it names, across the
/// block-eligible bound families in the fixed order thermal, hydro, line, pumping,
/// contract, hydro unit group, generic constraint, then the bus deficit override family.
/// A bus deficit key carries one row per curve segment and is reported once per
/// `(bus_id, stage_id, block_id)`.
///
/// A row whose `stage_id` is not a study stage is skipped without a finding —
/// that is a stage-axis defect this rule does not own.
pub(super) fn check_bound_block_id_range(data: &ParsedData, ctx: &mut ValidationContext) {
    let stage_block_counts: HashMap<i32, usize> = data
        .stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| (s.id, s.blocks.len()))
        .collect();

    for row in &data.thermal_bounds {
        check_row(
            data,
            &THERMAL,
            row.thermal_id.0,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
    for row in &data.hydro_bounds {
        check_row(
            data,
            &HYDRO,
            row.hydro_id.0,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
    for row in &data.line_bounds {
        check_row(
            data,
            &LINE,
            row.line_id.0,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
    for row in &data.pumping_bounds {
        check_row(
            data,
            &PUMPING,
            row.station_id.0,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
    for row in &data.contract_bounds {
        check_row(
            data,
            &CONTRACT,
            row.contract_id.0,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
    for row in &data.hydro_unit_group_bounds {
        check_row(
            data,
            &HYDRO_UNIT_GROUP,
            row.hydro_id.0,
            Some(row.hydro_unit_group_id.0),
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
    for row in &data.generic_constraint_bounds {
        check_row(
            data,
            &GENERIC_CONSTRAINT,
            row.constraint_id,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }

    let mut previous = None;
    for row in &data.penalty_overrides_bus_deficit {
        let key = (row.bus_id.0, row.stage_id, row.block_id);
        if previous == Some(key) {
            continue;
        }
        previous = Some(key);
        check_row(
            data,
            &BUS_DEFICIT,
            row.bus_id.0,
            None,
            row.stage_id,
            row.block_id,
            &stage_block_counts,
            ctx,
        );
    }
}

fn check_row(
    data: &ParsedData,
    meta: &FamilyMeta,
    entity_id: i32,
    group_id: Option<i32>,
    stage_id: i32,
    block_id: Option<i32>,
    counts: &HashMap<i32, usize>,
    ctx: &mut ValidationContext,
) {
    let Some(b) = block_id else { return };
    let Some(&k) = counts.get(&stage_id) else {
        return;
    };

    let b_i64 = i64::from(b);
    let k_i64 = i64::try_from(k).unwrap_or(i64::MAX);
    if b_i64 < 0 || b_i64 >= k_i64 {
        let subject = meta.subject(data, entity_id);
        let entity_label = meta.entity_label;
        let group_entity = group_id_entity_clause(group_id);
        let entity_str = format!("{entity_label}={entity_id}{group_entity}, stage_id={stage_id}");
        ctx.record(
            meta.file,
            Some(entity_str),
            BlockBoundsDiagnostic::BlockIdOutOfRange {
                subject,
                group_id,
                row_label: meta.row_label,
                stage_id,
                block_id: b,
                block_count: k,
            },
        );
    }
}

/// [`rules::SEMANTIC_BOUND_ROW_STAGE_UNKNOWN`]: rejects an override row whose `stage_id`
/// names no declared study stage, across the thermal, hydro, line, pumping, contract and
/// hydro unit group bound families and the bus deficit override family. Admission is
/// membership in the declared id set — the same map
/// [`resolve_bounds`](crate::resolution::resolve_bounds) keys on — never a
/// `[0, n)` position test: study ids may be gapped or start at 1. NCS is
/// excluded because the Layer-3 referential check already owns its stage axis.
///
/// A bus deficit stage carries one row per curve segment and block, and is
/// reported once per `(bus_id, stage_id)`.
pub(super) fn check_bound_stage_id_range(data: &ParsedData, ctx: &mut ValidationContext) {
    let study_stage_ids: HashSet<i32> = data
        .stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| s.id)
        .collect();

    for row in &data.thermal_bounds {
        check_row_stage_range(
            data,
            &THERMAL,
            row.thermal_id.0,
            None,
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }
    for row in &data.hydro_bounds {
        check_row_stage_range(
            data,
            &HYDRO,
            row.hydro_id.0,
            None,
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }
    for row in &data.line_bounds {
        check_row_stage_range(
            data,
            &LINE,
            row.line_id.0,
            None,
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }
    for row in &data.pumping_bounds {
        check_row_stage_range(
            data,
            &PUMPING,
            row.station_id.0,
            None,
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }
    for row in &data.contract_bounds {
        check_row_stage_range(
            data,
            &CONTRACT,
            row.contract_id.0,
            None,
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }
    for row in &data.hydro_unit_group_bounds {
        check_row_stage_range(
            data,
            &HYDRO_UNIT_GROUP,
            row.hydro_id.0,
            Some(row.hydro_unit_group_id.0),
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }

    let mut previous = None;
    for row in &data.penalty_overrides_bus_deficit {
        let key = (row.bus_id.0, row.stage_id);
        if previous == Some(key) {
            continue;
        }
        previous = Some(key);
        check_row_stage_range(
            data,
            &BUS_DEFICIT,
            row.bus_id.0,
            None,
            row.stage_id,
            &study_stage_ids,
            ctx,
        );
    }
}

fn check_row_stage_range(
    data: &ParsedData,
    meta: &FamilyMeta,
    entity_id: i32,
    group_id: Option<i32>,
    stage_id: i32,
    study_stage_ids: &HashSet<i32>,
    ctx: &mut ValidationContext,
) {
    if study_stage_ids.contains(&stage_id) {
        return;
    }

    let subject = meta.subject(data, entity_id);
    let entity_label = meta.entity_label;
    let group_entity = group_id_entity_clause(group_id);
    let entity_str = format!("{entity_label}={entity_id}{group_entity}, stage_id={stage_id}");
    ctx.record(
        meta.file,
        Some(entity_str),
        BlockBoundsDiagnostic::StageUnknown {
            subject,
            group_id,
            row_label: meta.row_label,
            stage_id,
        },
    );
}

/// [`rules::SEMANTIC_BOUND_ROW_DUPLICATE`]: rejects two bound rows in the same family that
/// set the same column for the same `(entity_id, stage_id, block_id)` — [`resolve_bounds`]
/// resolves the second such row over the first (last write wins) with no diagnostic,
/// so this rule is what makes that collision loud. The key's `block_id` is
/// `None`-vs-`Some(b)` sensitive: a stage-wide row and a block row sharing an
/// `(entity, stage)` is designed usage, not a duplicate, and two rows setting
/// disjoint columns for the same `(entity, stage, block)` are legitimate
/// sparse input, never a collision — the key is scoped per column, not per
/// row.
///
/// The bus deficit override family is keyed on `(bus_id, stage_id, block_id,
/// segment_index)` and is checked apart from [`check_row_columns`]: a null
/// `depth_mw` is a real value there, so a repeated key collides whatever its
/// depths. A key repeated any number of times is reported once.
///
/// The four stage-level penalty override files have no `block_id` and are keyed
/// on `(entity_id, stage_id, column)`, the cell [`resolve_penalties`] merges
/// column by column. A hydro row's symmetric evaporation or withdrawal cost also
/// sets the two directional costs the row leaves null, so it collides with a
/// directional cost of another row for the same key.
///
/// [`resolve_bounds`]: crate::resolution::resolve_bounds
/// [`resolve_penalties`]: crate::resolution::resolve_penalties
pub(super) fn check_duplicate_bound_rows(data: &ParsedData, ctx: &mut ValidationContext) {
    let mut thermal_seen = HashSet::new();
    for row in &data.thermal_bounds {
        check_row_columns(
            data,
            &THERMAL,
            row.thermal_id.0,
            None,
            row.stage_id,
            row.block_id,
            &[
                ("min_generation_mw", row.min_generation_mw),
                ("max_generation_mw", row.max_generation_mw),
                ("cost_per_mwh", row.cost_per_mwh),
            ],
            &mut thermal_seen,
            ctx,
        );
    }

    let mut hydro_seen = HashSet::new();
    for row in &data.hydro_bounds {
        check_row_columns(
            data,
            &HYDRO,
            row.hydro_id.0,
            None,
            row.stage_id,
            row.block_id,
            &[
                ("min_turbined_m3s", row.min_turbined_m3s),
                ("max_turbined_m3s", row.max_turbined_m3s),
                ("min_storage_hm3", row.min_storage_hm3),
                ("max_storage_hm3", row.max_storage_hm3),
                ("min_outflow_m3s", row.min_outflow_m3s),
                ("max_outflow_m3s", row.max_outflow_m3s),
                ("min_generation_mw", row.min_generation_mw),
                ("max_generation_mw", row.max_generation_mw),
                ("min_diversion_m3s", row.min_diversion_m3s),
                ("max_diversion_m3s", row.max_diversion_m3s),
                ("min_spillage_m3s", row.min_spillage_m3s),
                ("max_spillage_m3s", row.max_spillage_m3s),
                ("filling_min_rate_m3s", row.filling_min_rate_m3s),
                ("water_withdrawal_m3s", row.water_withdrawal_m3s),
            ],
            &mut hydro_seen,
            ctx,
        );
    }

    let mut line_seen = HashSet::new();
    for row in &data.line_bounds {
        check_row_columns(
            data,
            &LINE,
            row.line_id.0,
            None,
            row.stage_id,
            row.block_id,
            &[("direct_mw", row.direct_mw), ("reverse_mw", row.reverse_mw)],
            &mut line_seen,
            ctx,
        );
    }

    let mut pumping_seen = HashSet::new();
    for row in &data.pumping_bounds {
        check_row_columns(
            data,
            &PUMPING,
            row.station_id.0,
            None,
            row.stage_id,
            row.block_id,
            &[("min_m3s", row.min_m3s), ("max_m3s", row.max_m3s)],
            &mut pumping_seen,
            ctx,
        );
    }

    let mut contract_seen = HashSet::new();
    for row in &data.contract_bounds {
        check_row_columns(
            data,
            &CONTRACT,
            row.contract_id.0,
            None,
            row.stage_id,
            row.block_id,
            &[
                ("min_mw", row.min_mw),
                ("max_mw", row.max_mw),
                ("price_per_mwh", row.price_per_mwh),
            ],
            &mut contract_seen,
            ctx,
        );
    }

    let mut hydro_unit_group_seen = HashSet::new();
    for row in &data.hydro_unit_group_bounds {
        check_row_columns(
            data,
            &HYDRO_UNIT_GROUP,
            row.hydro_id.0,
            Some(row.hydro_unit_group_id.0),
            row.stage_id,
            row.block_id,
            &[
                ("min_turbined_m3s", row.min_turbined_m3s),
                ("max_turbined_m3s", row.max_turbined_m3s),
                ("min_generation_mw", row.min_generation_mw),
                ("max_generation_mw", row.max_generation_mw),
            ],
            &mut hydro_unit_group_seen,
            ctx,
        );
    }

    let mut generic_constraint_seen = HashSet::new();
    for row in &data.generic_constraint_bounds {
        check_row_columns(
            data,
            &GENERIC_CONSTRAINT,
            row.constraint_id,
            None,
            row.stage_id,
            row.block_id,
            &[
                ("bound_lower", row.bound_lower),
                ("bound_upper", row.bound_upper),
            ],
            &mut generic_constraint_seen,
            ctx,
        );
    }

    check_duplicate_bus_deficit_rows(data, ctx);
    check_duplicate_penalty_override_rows(data, ctx);
}

fn check_duplicate_penalty_override_rows(data: &ParsedData, ctx: &mut ValidationContext) {
    let mut bus_seen = HashSet::new();
    for row in &data.penalty_overrides_bus {
        check_row_columns(
            data,
            &BUS_PENALTY,
            row.bus_id.0,
            None,
            row.stage_id,
            None,
            &[("excess_cost", row.excess_cost)],
            &mut bus_seen,
            ctx,
        );
    }

    let mut line_seen = HashSet::new();
    for row in &data.penalty_overrides_line {
        check_row_columns(
            data,
            &LINE_PENALTY,
            row.line_id.0,
            None,
            row.stage_id,
            None,
            &[("exchange_cost", row.exchange_cost)],
            &mut line_seen,
            ctx,
        );
    }

    let mut hydro_seen = HashSet::new();
    for row in &data.penalty_overrides_hydro {
        check_row_columns(
            data,
            &HYDRO_PENALTY,
            row.hydro_id.0,
            None,
            row.stage_id,
            None,
            &[
                ("spillage_cost", row.spillage_cost),
                ("turbined_cost", row.turbined_cost),
                ("diversion_cost", row.diversion_cost),
                (
                    "storage_violation_below_cost",
                    row.storage_violation_below_cost,
                ),
                (
                    "filling_target_violation_cost",
                    row.filling_target_violation_cost,
                ),
                (
                    "turbined_violation_below_cost",
                    row.turbined_violation_below_cost,
                ),
                (
                    "outflow_violation_below_cost",
                    row.outflow_violation_below_cost,
                ),
                (
                    "outflow_violation_above_cost",
                    row.outflow_violation_above_cost,
                ),
                (
                    "generation_violation_below_cost",
                    row.generation_violation_below_cost,
                ),
                ("fpha_violation_cost", row.fpha_violation_cost),
                ("evaporation_violation_cost", row.evaporation_violation_cost),
                (
                    "evaporation_violation_pos_cost",
                    row.evaporation_violation_pos_cost
                        .or(row.evaporation_violation_cost),
                ),
                (
                    "evaporation_violation_neg_cost",
                    row.evaporation_violation_neg_cost
                        .or(row.evaporation_violation_cost),
                ),
                (
                    "water_withdrawal_violation_cost",
                    row.water_withdrawal_violation_cost,
                ),
                (
                    "water_withdrawal_violation_pos_cost",
                    row.water_withdrawal_violation_pos_cost
                        .or(row.water_withdrawal_violation_cost),
                ),
                (
                    "water_withdrawal_violation_neg_cost",
                    row.water_withdrawal_violation_neg_cost
                        .or(row.water_withdrawal_violation_cost),
                ),
                ("inflow_nonnegativity_cost", row.inflow_nonnegativity_cost),
            ],
            &mut hydro_seen,
            ctx,
        );
    }

    let mut ncs_seen = HashSet::new();
    for row in &data.penalty_overrides_ncs {
        check_row_columns(
            data,
            &NCS_PENALTY,
            row.source_id.0,
            None,
            row.stage_id,
            None,
            &[("curtailment_cost", row.curtailment_cost)],
            &mut ncs_seen,
            ctx,
        );
    }
}

fn check_duplicate_bus_deficit_rows(data: &ParsedData, ctx: &mut ValidationContext) {
    let keys = data
        .penalty_overrides_bus_deficit
        .iter()
        .map(|r| (r.bus_id.0, r.stage_id, r.block_id, r.segment_index));
    let mut last_reported = None;
    for (previous, key) in keys.clone().zip(keys.skip(1)) {
        if key != previous || last_reported == Some(key) {
            continue;
        }
        last_reported = Some(key);
        let (bus_id, stage_id, block_id, segment_index) = key;
        ctx.record(
            BUS_DEFICIT.file,
            Some(format!(
                "{}={bus_id}, stage_id={stage_id}",
                BUS_DEFICIT.entity_label
            )),
            BlockBoundsDiagnostic::BusDeficitSegmentDuplicate {
                bus: bus_label(&data.buses, EntityId(bus_id)),
                segment_index,
                stage_id,
                block_id,
            },
        );
    }
}

/// `(entity_id, group_id, stage_id, block_id, column)` — `group_id` is `None`
/// for the five plant-level families, `Some(g)` for the hydro unit group
/// family, so two groups of one plant never collide on this key.
type DuplicateRowKey = (i32, Option<i32>, i32, Option<i32>, &'static str);

fn check_row_columns(
    data: &ParsedData,
    meta: &FamilyMeta,
    entity_id: i32,
    group_id: Option<i32>,
    stage_id: i32,
    block_id: Option<i32>,
    columns: &[(&'static str, Option<f64>)],
    seen: &mut HashSet<DuplicateRowKey>,
    ctx: &mut ValidationContext,
) {
    for &(column, value) in columns {
        if value.is_none() {
            continue;
        }
        if seen.insert((entity_id, group_id, stage_id, block_id, column)) {
            continue;
        }
        let subject = meta.subject(data, entity_id);
        let entity_label = meta.entity_label;
        let group_entity = group_id_entity_clause(group_id);
        ctx.record(
            meta.file,
            Some(format!(
                "{entity_label}={entity_id}{group_entity}, stage_id={stage_id}"
            )),
            BlockBoundsDiagnostic::ColumnDuplicate {
                subject,
                group_id,
                row_label: meta.row_label,
                column,
                stage_id,
                block_id,
            },
        );
    }
}

/// [`rules::SEMANTIC_BOUND_ROW_BLOCK_ON_STAGE_COLUMN`]: rejects a `block_id` on a hydro
/// bound column with no per-block LP variable: [`resolve_bounds`] never reads the column
/// for a block row at all (`HydroBlockOverride` carries no field for it), so
/// today the value is dropped without a diagnostic; this rule turns that into
/// a hard error. A row mixing an ineligible column with an eligible one under
/// the same `block_id` is rejected — one finding per ineligible column
/// present, never a partial application.
///
/// The ineligible columns are hand-synced against
/// `novomodelo_core::resolved::HydroBlockOverride`'s excluded fields, which
/// mirror [`crate::constraints::bounds`]'s `## Block eligibility` table — the
/// struct field set is the actual eligibility check; the columns listed here
/// are not derived from it at compile time.
///
/// [`resolve_bounds`]: crate::resolution::resolve_bounds
pub(super) fn check_block_id_on_ineligible_column(data: &ParsedData, ctx: &mut ValidationContext) {
    for row in &data.hydro_bounds {
        let Some(block_id) = row.block_id else {
            continue;
        };
        let (hydro_id, stage_id) = (row.hydro_id.0, row.stage_id);
        let hydro = hydro_label(&data.hydros, row.hydro_id);
        let findings = [
            row.min_storage_hm3
                .map(|_| BlockBoundsDiagnostic::BlockIdOnStorageBound {
                    hydro: hydro.clone(),
                    stage_id,
                    column: "min_storage_hm3",
                    block_id,
                }),
            row.max_storage_hm3
                .map(|_| BlockBoundsDiagnostic::BlockIdOnStorageBound {
                    hydro: hydro.clone(),
                    stage_id,
                    column: "max_storage_hm3",
                    block_id,
                }),
            row.filling_min_rate_m3s
                .map(|_| BlockBoundsDiagnostic::BlockIdOnFillingRate {
                    hydro: hydro.clone(),
                    stage_id,
                    block_id,
                }),
            row.water_withdrawal_m3s
                .map(|_| BlockBoundsDiagnostic::BlockIdOnWaterWithdrawal {
                    hydro: hydro.clone(),
                    stage_id,
                    block_id,
                }),
        ];
        for finding in findings.into_iter().flatten() {
            ctx.record(
                HYDRO.file,
                Some(format!(
                    "{}={hydro_id}, stage_id={stage_id}",
                    HYDRO.entity_label
                )),
                finding,
            );
        }
    }
}

/// Rejects any non-null `block_id` on a `thermal_bounds` row targeting a
/// thermal with `anticipated_config` set, whatever columns the row carries.
///
/// The anticipated commitment decision is a stage-level column, but
/// delivery-stage reconciliation compares the pinned commitment against
/// **each block's** resolved bounds; heterogeneous per-block bounds can
/// therefore make a physically valid commitment unsatisfiable at training
/// time, with an error naming neither the block axis nor this row. Rejecting
/// the row at load surfaces that failure here instead.
///
/// A row whose `thermal_id` has no matching entry in `data.thermals` is
/// skipped without a finding — a dangling reference is already reported by
/// referential validation.
pub(super) fn check_block_id_on_anticipated_thermal(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    let anticipated: HashMap<EntityId, bool> = data
        .thermals
        .iter()
        .map(|t| (t.id, t.anticipated_config.is_some()))
        .collect();

    for row in &data.thermal_bounds {
        let Some(b) = row.block_id else { continue };
        let Some(&is_anticipated) = anticipated.get(&row.thermal_id) else {
            continue;
        };
        if !is_anticipated {
            continue;
        }
        let thermal_id = row.thermal_id.0;
        let stage_id = row.stage_id;
        let entity_str = format!("thermal_id={thermal_id}, stage_id={stage_id}");
        ctx.record(
            THERMAL.file,
            Some(entity_str),
            BlockBoundsDiagnostic::BlockIdOnAnticipatedThermal {
                thermal: thermal_label(&data.thermals, row.thermal_id),
                stage_id,
                block_id: b,
            },
        );
    }
}

/// [`rules::SEMANTIC_BOUND_ROW_RAISES_PLANT_CAPACITY`]: rejects a `hydro_bounds` row that
/// raises `max_turbined_m3s` or `max_generation_mw` above the hydro's own declared value,
/// each column checked independently. A row on an unknown `hydro_id` is skipped — Layer 3
/// referential validation already owns that rejection. The comparison is
/// strict `>`, not `>=`: restating a plant's declared maximum on an override
/// row is legitimate.
///
/// A mid-horizon uprate is expressible without raising: declare the plant at
/// its final capacity and tighten the earlier stages with `hydro_bounds` rows
/// instead (the rejection message states this remedy) — but nothing enforces
/// that the tightening rows cover every pre-uprate stage, so a missed stage
/// silently sits at full final capacity.
pub(super) fn check_bound_raises_declared_capacity(data: &ParsedData, ctx: &mut ValidationContext) {
    let declared: HashMap<EntityId, &Hydro> = data.hydros.iter().map(|h| (h.id, h)).collect();

    for row in &data.hydro_bounds {
        let Some(&hydro) = declared.get(&row.hydro_id) else {
            continue;
        };

        let columns = [
            (
                "max_turbined_m3s",
                row.max_turbined_m3s,
                hydro.max_turbined_m3s,
            ),
            (
                "max_generation_mw",
                row.max_generation_mw,
                hydro.max_generation_mw,
            ),
        ];

        for (column, value, declared_value) in columns {
            let Some(value) = value else { continue };
            let tolerance = envelope_tolerance(declared_value);
            if value > declared_value + tolerance {
                emit_raises_declared_capacity_error(
                    data,
                    row.hydro_id.0,
                    row.stage_id,
                    row.block_id,
                    column,
                    declared_value,
                    value,
                    ctx,
                );
            }
        }
    }
}

fn emit_raises_declared_capacity_error(
    data: &ParsedData,
    entity_id: i32,
    stage_id: i32,
    block_id: Option<i32>,
    column: &'static str,
    declared: f64,
    value: f64,
    ctx: &mut ValidationContext,
) {
    let hydro = hydro_label(&data.hydros, EntityId(entity_id));
    let entity_label = HYDRO.entity_label;
    let entity_str = format!("{entity_label}={entity_id}, stage_id={stage_id}");
    ctx.record(
        HYDRO.file,
        Some(entity_str),
        BlockBoundsDiagnostic::BoundRaisesPlantCapacity {
            hydro,
            stage_id,
            block_id,
            column,
            value,
            declared,
        },
    );
}

/// The storage mirror of [`rules::SEMANTIC_BOUND_ROW_RAISES_PLANT_CAPACITY`]: rejects a
/// `hydro_bounds` row whose `max_storage_hm3` exceeds the reservoir's or whose
/// `min_storage_hm3` lies below the reservoir's dead volume, since the hydro's geometry,
/// production and evaporation models only cover the reservoir's range. A row on an
/// unknown `hydro_id` is skipped, as there.
pub(super) fn check_bound_widens_reservoir_range(data: &ParsedData, ctx: &mut ValidationContext) {
    let declared: HashMap<EntityId, &Hydro> = data.hydros.iter().map(|h| (h.id, h)).collect();

    for row in &data.hydro_bounds {
        let Some(&hydro) = declared.get(&row.hydro_id) else {
            continue;
        };
        let (floor, ceiling) = (hydro.min_storage_hm3, hydro.max_storage_hm3);
        let (hydro_id, stage_id, block_id) = (row.hydro_id.0, row.stage_id, row.block_id);
        let above = row
            .max_storage_hm3
            .filter(|&value| value > ceiling + envelope_tolerance(ceiling))
            .map(|value| BlockBoundsDiagnostic::BoundAboveReservoirMaximum {
                hydro: hydro.label(),
                stage_id,
                block_id,
                value,
                reservoir_max_storage_hm3: ceiling,
            });
        let below = row
            .min_storage_hm3
            .filter(|&value| value < floor - envelope_tolerance(floor))
            .map(|value| BlockBoundsDiagnostic::BoundBelowReservoirMinimum {
                hydro: hydro.label(),
                stage_id,
                block_id,
                value,
                reservoir_min_storage_hm3: floor,
            });

        for finding in above.into_iter().chain(below) {
            ctx.record(
                HYDRO.file,
                Some(format!(
                    "{}={hydro_id}, stage_id={stage_id}",
                    HYDRO.entity_label
                )),
                finding,
            );
        }
    }
}

/// [`rules::SEMANTIC_BOUND_ROW_RAISES_GROUP_CAPACITY`]: rejects a `hydro_unit_group_bounds`
/// row that raises `max_turbined_m3s` or `max_generation_mw` above that GROUP's own
/// declared value — not the plant's — each column checked independently; the group-axis
/// mirror of [`check_bound_raises_declared_capacity`]. A row on an unknown
/// `(hydro_id, hydro_unit_group_id)` pair is skipped — Layer 3 referential
/// validation already owns that rejection. The comparison is strict `>`, not
/// `>=`: restating a group's declared maximum on an override row is legitimate.
pub(super) fn check_group_bound_raises_declared_capacity(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    let declared: HashMap<(EntityId, EntityId), &HydroUnitGroup> = data
        .hydros
        .iter()
        .flat_map(|h| h.unit_groups.iter().map(move |g| ((h.id, g.id), g)))
        .collect();

    for row in &data.hydro_unit_group_bounds {
        let Some(&group) = declared.get(&(row.hydro_id, row.hydro_unit_group_id)) else {
            continue;
        };

        let columns = [
            (
                "max_turbined_m3s",
                row.max_turbined_m3s,
                group.max_turbined_m3s,
            ),
            (
                "max_generation_mw",
                row.max_generation_mw,
                group.max_generation_mw,
            ),
        ];

        for (column, value, declared_value) in columns {
            let Some(value) = value else { continue };
            let tolerance = envelope_tolerance(declared_value);
            if value > declared_value + tolerance {
                emit_group_raises_declared_capacity_error(
                    data,
                    row.hydro_id.0,
                    row.hydro_unit_group_id.0,
                    row.stage_id,
                    row.block_id,
                    column,
                    declared_value,
                    value,
                    ctx,
                );
            }
        }
    }
}

fn emit_group_raises_declared_capacity_error(
    data: &ParsedData,
    hydro_id: i32,
    group_id: i32,
    stage_id: i32,
    block_id: Option<i32>,
    column: &'static str,
    declared: f64,
    value: f64,
    ctx: &mut ValidationContext,
) {
    let hydro = hydro_label(&data.hydros, EntityId(hydro_id));
    let entity_label = HYDRO_UNIT_GROUP.entity_label;
    let group_entity = group_id_entity_clause(Some(group_id));
    let entity_str = format!("{entity_label}={hydro_id}{group_entity}, stage_id={stage_id}");
    ctx.record(
        HYDRO_UNIT_GROUP.file,
        Some(entity_str),
        BlockBoundsDiagnostic::BoundRaisesGroupCapacity {
            hydro,
            group_id,
            stage_id,
            block_id,
            column,
            value,
            declared,
        },
    );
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
    use std::collections::HashSet;

    use novomodelo_core::temporal::PolicyGraphType;
    use novomodelo_core::{
        AnticipatedCommitmentHistory, AnticipatedConfig, DeficitSegment, EntityId, EntityLabel,
        HorizonGraph, Hydro,
    };

    use chrono::NaiveDate;

    use super::super::validate_semantic_hydro_thermal;
    use crate::ValidationEntry;
    use crate::constraints::{
        BusDeficitOverrideRow, BusPenaltyOverrideRow, ContractBoundsRow,
        GenericConstraintBoundsRow, HydroBoundsRow, HydroPenaltyOverrideRow,
        HydroUnitGroupBoundsRow, LineBoundsRow, LinePenaltyOverrideRow, NcsPenaltyOverrideRow,
        PumpingBoundsRow, ThermalBoundsRow,
    };
    use crate::stages::{PostStudyCalendars, StagesData};
    use crate::test_support::*;
    use crate::validation::schema::ParsedData;
    use crate::validation::{ErrorKind, ValidationContext};

    const BOUND_FILES: [&str; 6] = [
        "constraints/thermal_bounds.parquet",
        "constraints/hydro_bounds.parquet",
        "constraints/line_bounds.parquet",
        "constraints/pumping_bounds.parquet",
        "constraints/contract_bounds.parquet",
        "constraints/generic_constraint_bounds.parquet",
    ];

    /// Stage 0 declares 3 blocks, stage 1 declares 2 — the two counts must
    /// stay distinct so a global-maximum bug and a per-stage lookup diverge.
    fn two_stage_study_stages() -> StagesData {
        // Contiguous 30-day (720 h) stages so the block-hour totals and the
        // calendar-date span agree — the alignment StageCalendar coverage needs.
        let mut stage_0 = make_stage_with_blocks(0, 3);
        stage_0.start_date = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
        stage_0.end_date = NaiveDate::from_ymd_opt(2024, 1, 31).unwrap();
        let mut stage_1 = make_stage_with_blocks(1, 2);
        stage_1.start_date = NaiveDate::from_ymd_opt(2024, 1, 31).unwrap();
        stage_1.end_date = NaiveDate::from_ymd_opt(2024, 3, 1).unwrap();
        StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: PostStudyCalendars::default(),
            stages: vec![stage_0, stage_1],
            policy_graph: HorizonGraph {
                stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                graph_type: PolicyGraphType::FiniteHorizon,
                annual_discount_rate: 0.06,
                transitions: vec![],
                nodes: Vec::new(),
                season_map: None,
            },
        }
    }

    /// Two hydros whose declared `max_turbined_m3s`/`max_generation_mw` differ
    /// from each other and from every hydro/stage id: hydro 1 (600/400) is the
    /// entity under test; hydro 2 (1000/700) exists so a positional
    /// `data.hydros[id]` lookup (ids are 1-based, positions 0-based) would
    /// compare a hydro-1 row against hydro 2's higher declared value instead
    /// and miss a violation.
    fn two_hydro_capacity_study() -> Vec<Hydro> {
        vec![
            {
                let mut hydro = make_hydro(1, None);
                hydro.max_turbined_m3s = 600.0;
                hydro.max_generation_mw = 400.0;
                hydro
            },
            {
                let mut hydro = make_hydro(2, None);
                hydro.max_turbined_m3s = 1000.0;
                hydro.max_generation_mw = 700.0;
                hydro
            },
        ]
    }

    fn thermal_row(id: i32, stage_id: i32, block_id: Option<i32>) -> ThermalBoundsRow {
        ThermalBoundsRow {
            thermal_id: EntityId::from(id),
            stage_id,
            min_generation_mw: None,
            max_generation_mw: None,
            cost_per_mwh: None,
            block_id,
        }
    }

    fn hydro_row(id: i32, stage_id: i32, block_id: Option<i32>) -> HydroBoundsRow {
        HydroBoundsRow {
            hydro_id: EntityId::from(id),
            stage_id,
            block_id,
            ..Default::default()
        }
    }

    fn line_row(id: i32, stage_id: i32, block_id: Option<i32>) -> LineBoundsRow {
        LineBoundsRow {
            line_id: EntityId::from(id),
            stage_id,
            direct_mw: None,
            reverse_mw: None,
            block_id,
        }
    }

    fn pumping_row(id: i32, stage_id: i32, block_id: Option<i32>) -> PumpingBoundsRow {
        PumpingBoundsRow {
            station_id: EntityId::from(id),
            stage_id,
            min_m3s: None,
            max_m3s: None,
            block_id,
        }
    }

    fn contract_row(id: i32, stage_id: i32, block_id: Option<i32>) -> ContractBoundsRow {
        ContractBoundsRow {
            contract_id: EntityId::from(id),
            stage_id,
            min_mw: None,
            max_mw: None,
            price_per_mwh: None,
            block_id,
        }
    }

    fn generic_constraint_row(
        id: i32,
        stage_id: i32,
        block_id: Option<i32>,
    ) -> GenericConstraintBoundsRow {
        GenericConstraintBoundsRow {
            constraint_id: id,
            stage_id,
            block_id,
            bound_lower: None,
            bound_upper: Some(1.0),
        }
    }

    fn group_bounds_row(
        hydro_id: i32,
        group_id: i32,
        stage_id: i32,
        block_id: Option<i32>,
    ) -> HydroUnitGroupBoundsRow {
        HydroUnitGroupBoundsRow {
            hydro_id: EntityId::from(hydro_id),
            hydro_unit_group_id: EntityId::from(group_id),
            stage_id,
            min_turbined_m3s: None,
            max_turbined_m3s: None,
            min_generation_mw: None,
            max_generation_mw: None,
            block_id,
        }
    }

    /// Runs the full Layer 5a dispatch and returns only the findings of `kind`
    /// raised against `constraints/hydro_unit_group_bounds.parquet` — the
    /// group family sits outside [`BOUND_FILES`], so [`bound_errors_of_kind`]
    /// cannot see it.
    fn group_bound_errors_of_kind(data: &ParsedData, kind: ErrorKind) -> Vec<ValidationEntry> {
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(data, &mut ctx);
        ctx.errors()
            .iter()
            .filter(|e| {
                e.kind() == kind
                    && e.file == std::path::Path::new("constraints/hydro_unit_group_bounds.parquet")
            })
            .map(|e| (*e).clone())
            .collect()
    }

    fn deficit_row(
        bus_id: i32,
        stage_id: i32,
        block_id: Option<i32>,
        segment_index: i32,
        depth_mw: Option<f64>,
    ) -> BusDeficitOverrideRow {
        BusDeficitOverrideRow {
            bus_id: EntityId::from(bus_id),
            stage_id,
            block_id,
            segment_index,
            depth_mw,
        }
    }

    /// Two-segment bus 1 over [`two_stage_study_stages`]; `rows` must already be
    /// in the parser's `(bus, stage, block, segment)` order.
    fn bus_deficit_data(rows: Vec<BusDeficitOverrideRow>) -> ParsedData {
        let mut bus = make_bus_with_deficit(1, 500.0);
        bus.deficit_segments = vec![
            DeficitSegment {
                depth_mw: Some(100.0),
                cost_per_mwh: 500.0,
            },
            DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 5000.0,
            },
        ];
        ParsedData {
            penalty_overrides_bus_deficit: rows,
            ..base_parsed_data(two_stage_study_stages(), vec![bus])
        }
    }

    /// Runs the full Layer 5a dispatch and returns every finding, of any kind
    /// and severity, raised against
    /// `constraints/penalty_overrides_bus_deficit.parquet`.
    fn bus_deficit_findings(data: &ParsedData) -> Vec<ValidationEntry> {
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(data, &mut ctx);
        ctx.errors()
            .into_iter()
            .chain(ctx.warnings())
            .filter(|e| {
                e.file == std::path::Path::new("constraints/penalty_overrides_bus_deficit.parquet")
            })
            .cloned()
            .collect()
    }

    fn bus_deficit_errors_of_kind(data: &ParsedData, kind: ErrorKind) -> Vec<ValidationEntry> {
        bus_deficit_findings(data)
            .into_iter()
            .filter(|e| e.kind() == kind)
            .collect()
    }

    /// Runs the full Layer 5a dispatch and returns only the findings of `kind`
    /// raised against one of the six flat-family bound parquets ([`BOUND_FILES`]).
    fn bound_errors_of_kind(data: &ParsedData, kind: ErrorKind) -> Vec<ValidationEntry> {
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(data, &mut ctx);
        ctx.errors()
            .iter()
            .filter(|e| {
                e.kind() == kind && BOUND_FILES.contains(&e.file.to_string_lossy().as_ref())
            })
            .map(|e| (*e).clone())
            .collect()
    }

    fn bound_range_errors(data: &ParsedData) -> Vec<ValidationEntry> {
        bound_errors_of_kind(data, ErrorKind::BusinessRuleViolation)
    }

    fn duplicate_errors(data: &ParsedData) -> Vec<ValidationEntry> {
        bound_errors_of_kind(data, ErrorKind::DuplicateId)
    }

    /// `SEMANTIC_BOUND_ROW_RAISES_PLANT_CAPACITY`, `SEMANTIC_BOUND_ROW_WIDENS_RESERVOIR_RANGE`
    /// and the stage-level `SEMANTIC_HYDRO_STORAGE_BOUNDS_INVERTED` check are the Layer 5a
    /// rules emitting `InvalidValue` against a bound parquet; a fixture setting no
    /// storage bound isolates `check_bound_raises_declared_capacity` from the
    /// other two and from the plant-level `InvalidValue` rules that target
    /// `system/hydros.json` instead (e.g. `SEMANTIC_HYDRO_TURBINED_BOUNDS_INVERTED`'s
    /// turbine-bound ordering).
    fn capacity_raise_errors(data: &ParsedData) -> Vec<ValidationEntry> {
        bound_errors_of_kind(data, ErrorKind::InvalidValue)
    }

    /// The `SEMANTIC_BOUND_ROW_WIDENS_RESERVOIR_RANGE` findings among [`capacity_raise_errors`]'s.
    fn reservoir_range_errors(data: &ParsedData) -> Vec<ValidationEntry> {
        capacity_raise_errors(data)
            .into_iter()
            .filter(|e| {
                e.message()
                    .contains("must lie within the reservoir's range")
            })
            .collect()
    }

    /// The group-family counterpart of [`capacity_raise_errors`]: isolates
    /// `check_group_bound_raises_declared_capacity` from the
    /// `BusinessRuleViolation`/`DuplicateId` findings the other group-family
    /// rules raise against the same file.
    fn group_capacity_raise_errors(data: &ParsedData) -> Vec<ValidationEntry> {
        group_bound_errors_of_kind(data, ErrorKind::InvalidValue)
    }

    #[test]
    fn test_block_id_within_declared_block_count_accepted() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Two rows per family, one at each stage, so both declared block
        // counts (3 and 2) and two distinct entities are exercised.
        data.thermal_bounds = vec![thermal_row(1, 0, Some(2)), thermal_row(2, 1, Some(1))];
        data.hydro_bounds = vec![hydro_row(1, 0, Some(2)), hydro_row(2, 1, Some(1))];
        data.line_bounds = vec![line_row(1, 0, Some(2)), line_row(2, 1, Some(1))];
        data.pumping_bounds = vec![pumping_row(1, 0, Some(2)), pumping_row(2, 1, Some(1))];
        data.contract_bounds = vec![contract_row(1, 0, Some(2)), contract_row(2, 1, Some(1))];

        assert!(
            bound_range_errors(&data).is_empty(),
            "in-range block rows must not be rejected"
        );
    }

    #[test]
    fn test_block_id_uses_per_stage_not_global_block_count() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![
            hydro_row(1, 0, Some(1)), // valid: stage 0 declares 3 blocks (0..3)
            hydro_row(2, 1, Some(2)), // invalid: stage 1 declares 2 blocks (0..2);
                                      // a global-maximum reader (max = 3) would wrongly accept this
        ];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let err = &errors[0];
        assert!(
            err.message().contains("block_id=2"),
            "message: {}",
            err.message()
        );
        assert!(
            err.message().contains("stage 1"),
            "message: {}",
            err.message()
        );
        assert!(err.message().contains("0..2"), "message: {}", err.message());
        assert_eq!(
            err.entity.as_deref(),
            Some("hydro_id=2, stage_id=1"),
            "entity string mismatch: {:?}",
            err.entity
        );
    }

    #[test]
    fn test_all_six_bound_families_are_checked() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            StagesData {
                openings_declared: std::collections::HashSet::new(),
                post_study: PostStudyCalendars::default(),
                stages: vec![make_stage_with_blocks(0, 1), make_stage_with_blocks(1, 3)],
                policy_graph: HorizonGraph {
                    stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                    graph_type: PolicyGraphType::FiniteHorizon,
                    annual_discount_rate: 0.06,
                    transitions: vec![],
                    nodes: Vec::new(),
                    season_map: None,
                },
            },
            vec![],
            vec![],
        );
        // Stage 0 declares 1 block (valid range 0..1); block_id = 1 is out of
        // range in every family. Stage 1 (3 blocks) exists only to vary the
        // fixture's per-stage block counts; no row references it.
        data.thermal_bounds = vec![thermal_row(1, 0, Some(1))];
        data.hydro_bounds = vec![hydro_row(1, 0, Some(1))];
        data.line_bounds = vec![line_row(1, 0, Some(1))];
        data.pumping_bounds = vec![pumping_row(1, 0, Some(1))];
        data.contract_bounds = vec![contract_row(1, 0, Some(1))];
        data.generic_constraint_bounds = vec![generic_constraint_row(1, 0, Some(1))];

        let errors = bound_range_errors(&data);
        assert!(
            errors.iter().any(|e| e.message() == "Hydro (id=1): hydro_bounds row at stage_id=0 has block_id=1 but stage 0 declares only 1 block(s) (valid range: 0..1)"),
            "{errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message() == "Thermal (id=1): thermal_bounds row at stage_id=0 has block_id=1 but stage 0 declares only 1 block(s) (valid range: 0..1)"),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            6,
            "expected one error per family, got: {errors:?}"
        );
        let files: HashSet<String> = errors
            .iter()
            .map(|e| e.file.to_string_lossy().into_owned())
            .collect();
        let expected: HashSet<String> = BOUND_FILES.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(
            files, expected,
            "expected all six family files to be present"
        );
    }

    #[test]
    fn test_block_id_out_of_range_cites_the_registered_plant() {
        let mut data = make_data(
            two_hydro_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.hydro_bounds = vec![hydro_row(1, 1, Some(2))];

        let messages: Vec<String> = bound_range_errors(&data)
            .into_iter()
            .map(|e| e.message())
            .collect();
        assert_eq!(
            messages,
            vec![
                r#"Hydro "FURNAS" (id=1): hydro_bounds row at stage_id=1 has block_id=2 but stage 1 declares only 2 block(s) (valid range: 0..2)"#
            ]
        );
    }

    #[test]
    fn test_negative_block_id_and_out_of_horizon_stage_both_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.line_bounds = vec![
            line_row(1, 0, Some(-1)), // invalid: negative block_id
            line_row(2, 1, Some(1)),  // valid: stage 1 declares 2 blocks (0..2)
        ];
        data.contract_bounds = vec![
            contract_row(1, 99, Some(0)), // invalid: stage_id 99 is not a declared study stage
            contract_row(2, 0, Some(2)),  // valid: stage 0 declares 3 blocks (0..3)
        ];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        let block_error = errors
            .iter()
            .find(|e| e.message().contains("block_id=-1"))
            .unwrap_or_else(|| panic!("expected a block_id range finding: {errors:?}"));
        assert!(
            block_error.message().contains("valid range: 0.."),
            "message: {}",
            block_error.message()
        );
        let stage_error = errors
            .iter()
            .find(|e| e.message().contains("stage_id=99"))
            .unwrap_or_else(|| panic!("expected a stage_id range finding: {errors:?}"));
        assert!(
            stage_error.message().contains("not a declared study stage"),
            "message: {}",
            stage_error.message()
        );
    }

    /// A generic-constraint bounds row's `block_id` range is checked by Layer 5a's
    /// shared `check_row` and reports `BusinessRuleViolation`, exactly like the other
    /// six families ([`test_negative_block_id_and_out_of_horizon_stage_both_rejected`]).
    #[test]
    fn test_generic_constraint_bounds_block_id_range_is_business_rule_violation() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.generic_constraint_bounds = vec![generic_constraint_row(1, 0, Some(-1))];

        let business_rule_errors = bound_range_errors(&data);
        assert_eq!(
            business_rule_errors.len(),
            1,
            "expected exactly one BusinessRuleViolation, got: {business_rule_errors:?}"
        );
        assert!(business_rule_errors[0].message().contains("block_id=-1"));

        let invalid_value_errors: Vec<_> = bound_errors_of_kind(&data, ErrorKind::InvalidValue)
            .into_iter()
            .filter(|e| e.message().contains("block_id"))
            .collect();
        assert!(
            invalid_value_errors.is_empty(),
            "block_id range must not also be reported as InvalidValue: {invalid_value_errors:?}"
        );
    }

    // ── stage-axis rule (check_bound_stage_id_range) ─────────────────────────

    #[test]
    fn test_all_six_bound_families_in_horizon_stage_accepted() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.thermal_bounds = vec![thermal_row(1, 1, None)];
        data.hydro_bounds = vec![hydro_row(1, 0, None)];
        data.line_bounds = vec![line_row(1, 1, None)];
        data.pumping_bounds = vec![pumping_row(1, 0, None)];
        data.contract_bounds = vec![contract_row(1, 1, None)];
        data.hydro_unit_group_bounds = vec![group_bounds_row(1, 2, 0, None)];

        assert!(
            bound_range_errors(&data).is_empty(),
            "in-horizon stage rows must not be rejected"
        );
        assert!(
            group_bound_errors_of_kind(&data, ErrorKind::BusinessRuleViolation).is_empty(),
            "in-horizon stage group-family row must not be rejected"
        );
    }

    #[test]
    fn test_thermal_bounds_out_of_horizon_and_negative_stage_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.thermal_bounds = vec![
            thermal_row(1, 2, None),
            thermal_row(1, 3, None),
            thermal_row(1, -1, None),
        ];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            3,
            "expected exactly three errors, got: {errors:?}"
        );
        for stage_id in ["stage_id=2", "stage_id=3", "stage_id=-1"] {
            assert!(
                errors.iter().any(|e| e.message().contains("Thermal (id=1)")
                    && e.message().contains(stage_id)
                    && e.message().contains("not a declared study stage")),
                "expected a {stage_id} finding: {errors:?}"
            );
        }
    }

    /// Study ids `{1, 2, 3}`: a `[0, 3)` position test would accept the
    /// undeclared `stage_id=0` (silently dropped at resolution) and reject the
    /// declared `stage_id=3`. Membership does the opposite, for every family.
    #[test]
    fn test_bound_stage_rule_admits_declared_ids_not_positions() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            make_stages(vec![1, 2, 3]),
            vec![],
            vec![],
        );
        data.thermal_bounds = vec![thermal_row(1, 3, None), thermal_row(1, 0, None)];
        data.hydro_bounds = vec![hydro_row(1, 3, None), hydro_row(1, 0, None)];
        data.line_bounds = vec![line_row(1, 3, None)];
        data.pumping_bounds = vec![pumping_row(1, 3, None)];
        data.contract_bounds = vec![contract_row(1, 3, None)];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "only the two undeclared stage_id=0 rows may be rejected: {errors:?}"
        );
        assert!(
            errors.iter().all(|e| e.message().contains("stage_id=0")),
            "the declared stage_id=3 rows must be admitted: {errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message().contains("Thermal (id=1)"))
        );
        assert!(errors.iter().any(|e| e.message().contains("Hydro (id=1)")));
    }

    #[test]
    fn test_bound_stage_rule_with_no_study_stages_rejects_every_row() {
        let mut data = make_data(vec![], vec![], vec![], make_stages(vec![]), vec![], vec![]);
        data.thermal_bounds = vec![thermal_row(1, 0, None)];
        data.hydro_bounds = vec![hydro_row(1, 0, None)];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "no declared stage admits any row: {errors:?}"
        );
    }

    #[test]
    fn test_hydro_bounds_out_of_horizon_and_negative_stage_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![hydro_row(1, 2, None), hydro_row(1, -1, None)];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Hydro (id=1)")
                && e.message().contains("stage_id=2")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=2 finding: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Hydro (id=1)")
                && e.message().contains("stage_id=-1")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=-1 finding: {errors:?}"
        );
    }

    #[test]
    fn test_line_bounds_out_of_horizon_and_negative_stage_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.line_bounds = vec![line_row(1, 2, None), line_row(1, -1, None)];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Line 1")
                && e.message().contains("stage_id=2")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=2 finding: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Line 1")
                && e.message().contains("stage_id=-1")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=-1 finding: {errors:?}"
        );
    }

    #[test]
    fn test_pumping_bounds_out_of_horizon_and_negative_stage_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.pumping_bounds = vec![pumping_row(1, 2, None), pumping_row(1, -1, None)];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Pumping 1")
                && e.message().contains("stage_id=2")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=2 finding: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Pumping 1")
                && e.message().contains("stage_id=-1")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=-1 finding: {errors:?}"
        );
    }

    #[test]
    fn test_contract_bounds_out_of_horizon_and_negative_stage_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.contract_bounds = vec![contract_row(1, 2, None), contract_row(1, -1, None)];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Contract 1")
                && e.message().contains("stage_id=2")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=2 finding: {errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.message().contains("Contract 1")
                && e.message().contains("stage_id=-1")
                && e.message().contains("not a declared study stage")),
            "expected a stage_id=-1 finding: {errors:?}"
        );
    }

    #[test]
    fn test_out_of_horizon_stage_with_block_id_produces_only_stage_finding() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.contract_bounds = vec![contract_row(1, 99, Some(0))];

        let errors = bound_range_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let err = &errors[0];
        assert!(
            err.file.to_string_lossy().as_ref() == "constraints/contract_bounds.parquet",
            "file: {:?}",
            err.file
        );
        assert!(
            err.message().contains("stage_id=99"),
            "message: {}",
            err.message()
        );
        assert!(
            !err.message().contains("block_id"),
            "message must not mention block_id: {}",
            err.message()
        );
    }

    #[test]
    fn test_disjoint_columns_on_same_entity_stage_block_accepted() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Same (hydro_id, stage_id, block_id); each row sets a different
        // column, so the two must not collide.
        data.hydro_bounds = vec![
            HydroBoundsRow {
                min_turbined_m3s: Some(10.0),
                ..hydro_row(1, 0, Some(1))
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(20.0),
                ..hydro_row(1, 0, Some(1))
            },
        ];

        assert!(
            duplicate_errors(&data).is_empty(),
            "disjoint columns on the same (entity, stage, block) must not collide"
        );
    }

    /// Generic-constraint bounds duplicates are keyed per COLUMN by Layer 5a, the
    /// same rule as the other six families, so two rows sharing `(constraint_id,
    /// stage_id, block_id)` that set disjoint columns are accepted, exactly like
    /// [`test_disjoint_columns_on_same_entity_stage_block_accepted`].
    #[test]
    fn test_generic_constraint_bounds_disjoint_column_duplicate_accepted() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.generic_constraint_bounds = vec![
            GenericConstraintBoundsRow {
                bound_lower: Some(0.0),
                bound_upper: None,
                ..generic_constraint_row(1, 0, Some(1))
            },
            GenericConstraintBoundsRow {
                bound_lower: None,
                bound_upper: Some(20.0),
                ..generic_constraint_row(1, 0, Some(1))
            },
        ];

        assert!(
            duplicate_errors(&data).is_empty(),
            "disjoint bound_lower/bound_upper columns on the same \
             (constraint, stage, block) must not collide"
        );
    }

    #[test]
    fn test_generic_constraint_bounds_duplicate_column_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.generic_constraint_bounds = vec![
            generic_constraint_row(1, 0, Some(1)),
            GenericConstraintBoundsRow {
                bound_upper: Some(20.0),
                ..generic_constraint_row(1, 0, Some(1))
            },
            GenericConstraintBoundsRow {
                bound_lower: Some(0.0),
                bound_upper: None,
                ..generic_constraint_row(2, 1, None)
            },
            GenericConstraintBoundsRow {
                bound_lower: Some(5.0),
                bound_upper: None,
                ..generic_constraint_row(2, 1, None)
            },
        ];

        let errors: Vec<(String, Option<String>, String)> = duplicate_errors(&data)
            .into_iter()
            .map(|e| {
                let message = e.message();
                (e.file.to_string_lossy().into_owned(), e.entity, message)
            })
            .collect();
        let file = "constraints/generic_constraint_bounds.parquet".to_owned();
        assert_eq!(
            errors,
            [
                (
                    file.clone(),
                    Some("constraint_id=1, stage_id=0".to_owned()),
                    "GenericConstraint 1: generic_constraint_bounds sets bound_upper twice for \
                     stage_id=0, block_id=1"
                        .to_owned()
                ),
                (
                    file,
                    Some("constraint_id=2, stage_id=1".to_owned()),
                    "GenericConstraint 2: generic_constraint_bounds sets bound_lower twice for \
                     stage_id=1, stage-wide"
                        .to_owned()
                ),
            ]
        );
    }

    #[test]
    fn test_stage_wide_and_block_row_on_same_column_accepted() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Same (hydro_id, stage_id), same column; one row is stage-wide
        // (block_id = None), the other targets block 1 — the precedence
        // law's designed usage, not a duplicate.
        data.hydro_bounds = vec![
            HydroBoundsRow {
                max_turbined_m3s: Some(10.0),
                ..hydro_row(1, 0, None)
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(20.0),
                ..hydro_row(1, 0, Some(1))
            },
        ];

        assert!(
            duplicate_errors(&data).is_empty(),
            "a stage-wide row and a block row on the same column must not collide"
        );
    }

    #[test]
    fn test_duplicate_column_rejected_for_block_and_stage_wide_rows() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Two entities, two families, two stages: a block-row collision
        // (hydro, stage 0, block 1) and a stage-wide collision (contract,
        // stage 1) must each surface independently.
        data.hydro_bounds = vec![
            HydroBoundsRow {
                max_turbined_m3s: Some(10.0),
                ..hydro_row(1, 0, Some(1))
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(20.0),
                ..hydro_row(1, 0, Some(1))
            },
        ];
        data.contract_bounds = vec![
            ContractBoundsRow {
                price_per_mwh: Some(30.0),
                ..contract_row(4, 1, None)
            },
            ContractBoundsRow {
                price_per_mwh: Some(40.0),
                ..contract_row(4, 1, None)
            },
        ];

        let errors = duplicate_errors(&data);
        assert!(
            errors.iter().any(|e| e.message() == "Hydro (id=1): hydro_bounds sets max_turbined_m3s twice for stage_id=0, block_id=1"),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two duplicate errors, got: {errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message().contains("max_turbined_m3s")
                    && e.message().contains("block_id=1")),
            "expected a block-row collision naming max_turbined_m3s and block_id=1: {errors:?}"
        );
        assert!(
            errors.iter().any(
                |e| e.message().contains("price_per_mwh") && e.message().contains("stage-wide")
            ),
            "expected a stage-wide collision naming price_per_mwh: {errors:?}"
        );
    }

    #[test]
    fn test_key_discriminates_entity_stage_block_and_column() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Baseline (1, 0, Some(0)) plus one row differing in exactly one of
        // stage_id, entity_id, and block_id — a key missing any one of
        // entity_id, stage_id, or block_id collapses two of these onto the
        // same slot and false-reports.
        data.hydro_bounds = vec![
            HydroBoundsRow {
                max_turbined_m3s: Some(1.0),
                ..hydro_row(1, 0, Some(0))
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(2.0),
                ..hydro_row(1, 1, Some(0))
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(3.0),
                ..hydro_row(2, 0, Some(0))
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(4.0),
                ..hydro_row(1, 0, Some(1))
            },
        ];

        let errors = duplicate_errors(&data);
        assert!(
            errors.is_empty(),
            "a key discriminating entity, stage, and block must not false-report: {errors:?}"
        );
    }

    /// Two rows for the same `(hydro_id, stage_id, block_id)` both setting
    /// `min_spillage_m3s` collide — pins that the duplicate-row column list
    /// covers the spillage and diversion columns.
    #[test]
    fn test_duplicate_min_spillage_m3s_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![
            HydroBoundsRow {
                min_spillage_m3s: Some(1.0),
                ..hydro_row(1, 0, Some(0))
            },
            HydroBoundsRow {
                min_spillage_m3s: Some(2.0),
                ..hydro_row(1, 0, Some(0))
            },
        ];

        let errors = duplicate_errors(&data);
        assert!(
            errors.iter().any(|e| e.message() == "Hydro (id=1): hydro_bounds sets min_spillage_m3s twice for stage_id=0, block_id=0"),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        assert!(
            errors[0].message().contains("min_spillage_m3s"),
            "message: {}",
            errors[0].message()
        );
    }

    // ── group family (hydro_unit_group_bounds) ───────────────────────────────

    #[test]
    fn test_group_bounds_block_id_out_of_range() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            StagesData {
                openings_declared: std::collections::HashSet::new(),
                post_study: PostStudyCalendars::default(),
                stages: vec![make_stage_with_blocks(0, 2)],
                policy_graph: HorizonGraph {
                    stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                    graph_type: PolicyGraphType::FiniteHorizon,
                    annual_discount_rate: 0.06,
                    transitions: vec![],
                    nodes: Vec::new(),
                    season_map: None,
                },
            },
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![group_bounds_row(7, 3, 0, Some(5))];

        let errors = group_bound_errors_of_kind(&data, ErrorKind::BusinessRuleViolation);
        assert!(
            errors.iter().any(|e| e.message() == "Hydro (id=7), unit group 3: hydro_unit_group_bounds row at stage_id=0 has block_id=5 but stage 0 declares only 2 block(s) (valid range: 0..2)"),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let msg = &errors[0].message();
        assert!(msg.contains("block_id=5"), "message: {msg}");
        assert!(msg.contains("2 block(s)"), "message: {msg}");
        assert!(msg.contains("unit group 3"), "message: {msg}");
    }

    /// The group duplicate key carries the group id: two DIFFERENT
    /// groups of one plant overriding the same column at the same
    /// `(stage_id, block_id)` is the file's designed usage, not a collision.
    #[test]
    fn test_group_bounds_two_groups_one_plant_is_not_a_duplicate() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(10.0),
                ..group_bounds_row(1, 2, 0, Some(1))
            },
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(20.0),
                ..group_bounds_row(1, 5, 0, Some(1))
            },
        ];

        let errors = group_bound_errors_of_kind(&data, ErrorKind::DuplicateId);
        assert!(
            errors.is_empty(),
            "two different groups of one plant setting the same column at the \
             same stage/block must not collide: {errors:?}"
        );
    }

    #[test]
    fn test_group_bounds_duplicate_column_rejected_disjoint_columns_allowed() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Two rows on the same (hydro, group, stage, block) both set
        // min_generation_mw (must collide exactly once); a third row on that
        // same key sets only the disjoint max_generation_mw (must not add a
        // second finding).
        data.hydro_unit_group_bounds = vec![
            HydroUnitGroupBoundsRow {
                min_generation_mw: Some(1.0),
                ..group_bounds_row(1, 2, 0, Some(1))
            },
            HydroUnitGroupBoundsRow {
                min_generation_mw: Some(2.0),
                ..group_bounds_row(1, 2, 0, Some(1))
            },
            HydroUnitGroupBoundsRow {
                max_generation_mw: Some(3.0),
                ..group_bounds_row(1, 2, 0, Some(1))
            },
        ];

        let errors = group_bound_errors_of_kind(&data, ErrorKind::DuplicateId);
        assert!(
            errors.iter().any(|e| e.message() == "Hydro (id=1), unit group 2: hydro_unit_group_bounds sets min_generation_mw twice for stage_id=0, block_id=1"),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        assert!(
            errors[0].message().contains("min_generation_mw"),
            "message: {}",
            errors[0].message()
        );
    }

    #[test]
    fn test_group_bounds_out_of_horizon_and_negative_stage_rejected() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![
            group_bounds_row(1, 3, 2, None),
            group_bounds_row(1, 3, -1, None),
        ];

        let errors = group_bound_errors_of_kind(&data, ErrorKind::BusinessRuleViolation);
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message().contains("Hydro (id=1), unit group 3")
                    && e.message().contains("unit group 3")
                    && e.message().contains("stage_id=2")
                    && e.message().contains("not a declared study stage")),
            "expected a stage_id=2 finding: {errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message().contains("Hydro (id=1), unit group 3")
                    && e.message().contains("unit group 3")
                    && e.message().contains("stage_id=-1")
                    && e.message().contains("not a declared study stage")),
            "expected a stage_id=-1 finding: {errors:?}"
        );
    }

    // ── bus deficit override family (penalty_overrides_bus_deficit) ──────────

    #[test]
    fn test_bus_deficit_override_block_id_out_of_range_reported_once_per_key() {
        let mut data = bus_deficit_data(vec![
            deficit_row(1, 1, Some(4), 0, Some(100.0)),
            deficit_row(1, 1, Some(4), 1, None),
        ]);
        data.buses[0].name = "SUDESTE".to_string();

        let errors = bus_deficit_errors_of_kind(&data, ErrorKind::BusinessRuleViolation);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        assert!(
            errors[0].message().contains(
                "Bus \"SUDESTE\" (id=1): penalty_overrides_bus_deficit row at stage_id=1 has block_id=4 but \
                 stage 1 declares only 2 block(s)"
            ),
            "message: {}",
            errors[0].message()
        );
    }

    #[test]
    fn test_bus_deficit_override_undeclared_stage_reported_once() {
        let mut data = bus_deficit_data(vec![
            deficit_row(1, 7, None, 0, Some(100.0)),
            deficit_row(1, 7, None, 1, None),
            deficit_row(1, 7, Some(0), 0, Some(100.0)),
            deficit_row(1, 7, Some(0), 1, None),
        ]);
        data.buses[0].name = "SUDESTE".to_string();

        let errors = bus_deficit_errors_of_kind(&data, ErrorKind::BusinessRuleViolation);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        assert!(
            errors[0].message().contains(
                "Bus \"SUDESTE\" (id=1): penalty_overrides_bus_deficit override names stage_id=7, which is not a \
                 declared study stage"
            ),
            "message: {}",
            errors[0].message()
        );
    }

    #[test]
    fn test_bus_deficit_override_duplicate_segment_index_rejected() {
        let mut data = bus_deficit_data(vec![
            deficit_row(1, 0, None, 0, Some(100.0)),
            deficit_row(1, 0, None, 1, None),
            deficit_row(1, 0, None, 1, None),
            deficit_row(1, 0, None, 1, None),
        ]);
        data.buses[0].name = "SUDESTE".to_string();

        let errors = bus_deficit_errors_of_kind(&data, ErrorKind::DuplicateId);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        assert_eq!(
            errors[0].message(),
            "Bus \"SUDESTE\" (id=1): penalty_overrides_bus_deficit sets depth_mw of segment_index=1 twice for \
             stage_id=0, stage-wide"
        );
    }

    #[test]
    fn test_bus_deficit_override_stage_and_block_rows_are_not_duplicates() {
        let data = bus_deficit_data(vec![
            deficit_row(1, 0, None, 0, Some(100.0)),
            deficit_row(1, 0, None, 1, None),
            deficit_row(1, 0, Some(0), 0, Some(100.0)),
            deficit_row(1, 0, Some(0), 1, None),
        ]);

        let findings = bus_deficit_findings(&data);
        assert!(
            findings.is_empty(),
            "a stage-wide key and a block key of one (bus, stage) are distinct: {findings:?}"
        );
    }

    fn bus_penalty_row(id: i32, stage_id: i32, excess_cost: Option<f64>) -> BusPenaltyOverrideRow {
        BusPenaltyOverrideRow {
            bus_id: EntityId::from(id),
            stage_id,
            excess_cost,
        }
    }

    fn line_penalty_row(
        id: i32,
        stage_id: i32,
        exchange_cost: Option<f64>,
    ) -> LinePenaltyOverrideRow {
        LinePenaltyOverrideRow {
            line_id: EntityId::from(id),
            stage_id,
            exchange_cost,
        }
    }

    fn ncs_penalty_row(
        id: i32,
        stage_id: i32,
        curtailment_cost: Option<f64>,
    ) -> NcsPenaltyOverrideRow {
        NcsPenaltyOverrideRow {
            source_id: EntityId::from(id),
            stage_id,
            curtailment_cost,
        }
    }

    fn hydro_penalty_row(id: i32, stage_id: i32) -> HydroPenaltyOverrideRow {
        HydroPenaltyOverrideRow {
            hydro_id: EntityId::from(id),
            stage_id,
            spillage_cost: None,
            turbined_cost: None,
            diversion_cost: None,
            storage_violation_below_cost: None,
            filling_target_violation_cost: None,
            turbined_violation_below_cost: None,
            outflow_violation_below_cost: None,
            outflow_violation_above_cost: None,
            generation_violation_below_cost: None,
            fpha_violation_cost: None,
            evaporation_violation_cost: None,
            water_withdrawal_violation_cost: None,
            water_withdrawal_violation_pos_cost: None,
            water_withdrawal_violation_neg_cost: None,
            evaporation_violation_pos_cost: None,
            evaporation_violation_neg_cost: None,
            inflow_nonnegativity_cost: None,
        }
    }

    fn penalty_data(
        bus: Vec<BusPenaltyOverrideRow>,
        line: Vec<LinePenaltyOverrideRow>,
        hydro: Vec<HydroPenaltyOverrideRow>,
        ncs: Vec<NcsPenaltyOverrideRow>,
    ) -> ParsedData {
        ParsedData {
            penalty_overrides_bus: bus,
            penalty_overrides_line: line,
            penalty_overrides_hydro: hydro,
            penalty_overrides_ncs: ncs,
            ..base_parsed_data(two_stage_study_stages(), vec![])
        }
    }

    fn hydro_penalty_data(rows: Vec<HydroPenaltyOverrideRow>) -> ParsedData {
        penalty_data(vec![], vec![], rows, vec![])
    }

    /// Runs the full Layer 5a dispatch and returns `(file, entity, message)` of
    /// every `DuplicateId` finding raised against a penalty override parquet other
    /// than the bus deficit one, in emission order.
    fn penalty_duplicate_errors(data: &ParsedData) -> Vec<(String, Option<String>, String)> {
        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(data, &mut ctx);
        ctx.errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::DuplicateId)
            .map(|e| {
                (
                    e.file.to_string_lossy().into_owned(),
                    e.entity.clone(),
                    e.message().clone(),
                )
            })
            .filter(|(file, _, _)| {
                file.starts_with("constraints/penalty_overrides_") && !file.contains("bus_deficit")
            })
            .collect()
    }

    fn penalty_finding(
        file: &str,
        entity: &str,
        message: &str,
    ) -> (String, Option<String>, String) {
        (
            format!("constraints/{file}.parquet"),
            Some(entity.to_owned()),
            message.to_owned(),
        )
    }

    #[test]
    fn test_penalty_override_same_column_duplicate_rejected_in_each_file() {
        let data = penalty_data(
            vec![
                bus_penalty_row(1, 0, Some(10.0)),
                bus_penalty_row(1, 0, Some(20.0)),
            ],
            vec![
                line_penalty_row(2, 1, Some(1.0)),
                line_penalty_row(2, 1, Some(2.0)),
            ],
            vec![
                HydroPenaltyOverrideRow {
                    spillage_cost: Some(1.0),
                    diversion_cost: Some(5.0),
                    ..hydro_penalty_row(3, 0)
                },
                HydroPenaltyOverrideRow {
                    spillage_cost: Some(2.0),
                    turbined_cost: Some(7.0),
                    ..hydro_penalty_row(3, 0)
                },
            ],
            vec![
                ncs_penalty_row(4, 1, Some(100.0)),
                ncs_penalty_row(4, 1, Some(200.0)),
            ],
        );

        assert_eq!(
            penalty_duplicate_errors(&data),
            [
                penalty_finding(
                    "penalty_overrides_bus",
                    "bus_id=1, stage_id=0",
                    "Bus (id=1): penalty_overrides_bus sets excess_cost twice for stage_id=0, stage-wide",
                ),
                penalty_finding(
                    "penalty_overrides_line",
                    "line_id=2, stage_id=1",
                    "Line 2: penalty_overrides_line sets exchange_cost twice for stage_id=1, \
                     stage-wide",
                ),
                penalty_finding(
                    "penalty_overrides_hydro",
                    "hydro_id=3, stage_id=0",
                    "Hydro (id=3): penalty_overrides_hydro sets spillage_cost twice for stage_id=0, \
                     stage-wide",
                ),
                penalty_finding(
                    "penalty_overrides_ncs",
                    "ncs_id=4, stage_id=1",
                    "NonControllableSource 4: penalty_overrides_ncs sets curtailment_cost twice \
                     for stage_id=1, stage-wide",
                ),
            ]
        );
    }

    #[test]
    fn test_penalty_override_disjoint_columns_of_one_entity_and_stage_accepted() {
        let data = penalty_data(
            vec![
                bus_penalty_row(1, 0, Some(10.0)),
                bus_penalty_row(1, 0, None),
            ],
            vec![line_penalty_row(2, 1, None), line_penalty_row(2, 1, None)],
            vec![
                HydroPenaltyOverrideRow {
                    spillage_cost: Some(1.0),
                    ..hydro_penalty_row(3, 0)
                },
                HydroPenaltyOverrideRow {
                    diversion_cost: Some(2.0),
                    ..hydro_penalty_row(3, 0)
                },
                HydroPenaltyOverrideRow {
                    evaporation_violation_pos_cost: Some(3.0),
                    ..hydro_penalty_row(3, 0)
                },
                HydroPenaltyOverrideRow {
                    evaporation_violation_neg_cost: Some(4.0),
                    ..hydro_penalty_row(3, 0)
                },
            ],
            vec![],
        );

        let findings = penalty_duplicate_errors(&data);
        assert!(
            findings.is_empty(),
            "rows setting disjoint columns merge, and a null column is not set: {findings:?}"
        );
    }

    #[test]
    fn test_penalty_override_same_entity_at_another_stage_accepted() {
        let data = penalty_data(
            vec![
                bus_penalty_row(1, 0, Some(10.0)),
                bus_penalty_row(1, 1, Some(20.0)),
                bus_penalty_row(2, 0, Some(30.0)),
            ],
            vec![
                line_penalty_row(2, 0, Some(1.0)),
                line_penalty_row(2, 1, Some(2.0)),
            ],
            vec![
                HydroPenaltyOverrideRow {
                    spillage_cost: Some(1.0),
                    ..hydro_penalty_row(3, 0)
                },
                HydroPenaltyOverrideRow {
                    spillage_cost: Some(2.0),
                    ..hydro_penalty_row(3, 1)
                },
            ],
            vec![
                ncs_penalty_row(4, 0, Some(100.0)),
                ncs_penalty_row(4, 1, Some(200.0)),
            ],
        );

        let findings = penalty_duplicate_errors(&data);
        assert!(
            findings.is_empty(),
            "a repeated entity at another stage is not a duplicate: {findings:?}"
        );
    }

    #[test]
    fn test_penalty_override_duplicate_refusal_is_independent_of_row_order() {
        let at_stage_0 = |cost| HydroPenaltyOverrideRow {
            spillage_cost: Some(cost),
            ..hydro_penalty_row(3, 0)
        };
        let rows = [
            at_stage_0(1.0),
            HydroPenaltyOverrideRow {
                spillage_cost: Some(2.0),
                ..hydro_penalty_row(3, 1)
            },
            at_stage_0(3.0),
        ];
        let expected = [penalty_finding(
            "penalty_overrides_hydro",
            "hydro_id=3, stage_id=0",
            "Hydro (id=3): penalty_overrides_hydro sets spillage_cost twice for stage_id=0, stage-wide",
        )];

        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let data = hydro_penalty_data(order.iter().map(|&i| rows[i].clone()).collect());
            assert_eq!(penalty_duplicate_errors(&data), expected, "order {order:?}");
        }
    }

    #[test]
    fn test_penalty_override_symmetric_cost_collides_with_directional_cost_of_another_row() {
        let symmetric = HydroPenaltyOverrideRow {
            evaporation_violation_cost: Some(1.0),
            water_withdrawal_violation_cost: Some(2.0),
            ..hydro_penalty_row(3, 0)
        };
        let directional = HydroPenaltyOverrideRow {
            evaporation_violation_pos_cost: Some(3.0),
            water_withdrawal_violation_neg_cost: Some(4.0),
            ..hydro_penalty_row(3, 0)
        };
        let expected = [
            penalty_finding(
                "penalty_overrides_hydro",
                "hydro_id=3, stage_id=0",
                "Hydro (id=3): penalty_overrides_hydro sets evaporation_violation_pos_cost twice for \
                 stage_id=0, stage-wide",
            ),
            penalty_finding(
                "penalty_overrides_hydro",
                "hydro_id=3, stage_id=0",
                "Hydro (id=3): penalty_overrides_hydro sets water_withdrawal_violation_neg_cost twice \
                 for stage_id=0, stage-wide",
            ),
        ];

        for rows in [
            vec![symmetric.clone(), directional.clone()],
            vec![directional, symmetric],
        ] {
            assert_eq!(
                penalty_duplicate_errors(&hydro_penalty_data(rows)),
                expected
            );
        }
    }

    // ── check_block_id_on_ineligible_column ──────────────────────────────────

    #[test]
    fn test_stage_level_hydro_columns_reject_block_id() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Each of the four ineligible hydro columns fires exactly once, spread
        // across both hydros (1, 2) and both stages (0, 1) — a fixture on one
        // entity/stage could not distinguish this rule from one that reports
        // unconditionally.
        data.hydro_bounds = vec![
            HydroBoundsRow {
                min_storage_hm3: Some(10.0),
                ..hydro_row(1, 0, Some(0))
            },
            HydroBoundsRow {
                max_storage_hm3: Some(20.0),
                ..hydro_row(2, 1, Some(0))
            },
            HydroBoundsRow {
                filling_min_rate_m3s: Some(1.0),
                ..hydro_row(1, 1, Some(0))
            },
            HydroBoundsRow {
                water_withdrawal_m3s: Some(2.0),
                ..hydro_row(2, 0, Some(0))
            },
        ];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            4,
            "expected exactly four errors, got: {errors:?}"
        );
        for (column, hydro_id, stage_id) in [
            ("min_storage_hm3", 1, 0),
            ("max_storage_hm3", 2, 1),
            ("filling_min_rate_m3s", 1, 1),
            ("water_withdrawal_m3s", 2, 0),
        ] {
            assert!(
                errors.iter().any(|e| e.message().contains(column)
                    && e.message().contains(&format!("Hydro (id={hydro_id})"))
                    && e.message().contains(&format!("stage_id={stage_id}"))),
                "expected an error naming {column} on hydro {hydro_id} stage {stage_id}: {errors:?}"
            );
        }
    }

    #[test]
    fn test_thermal_cost_and_contract_price_accept_block_id() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.thermal_bounds = vec![ThermalBoundsRow {
            cost_per_mwh: Some(50.0),
            ..thermal_row(3, 0, Some(2))
        }];
        data.contract_bounds = vec![ContractBoundsRow {
            price_per_mwh: Some(30.0),
            ..contract_row(4, 1, Some(1))
        }];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "thermal cost and contract price accept a block_id, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn test_block_eligible_columns_accept_block_id() {
        let mut data = make_data(
            vec![],
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // One row per block-eligible column across all five families —
        // every column NOT on the ineligible list must be accepted.
        data.hydro_bounds = vec![
            HydroBoundsRow {
                min_turbined_m3s: Some(1.0),
                ..hydro_row(1, 0, Some(0))
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(2.0),
                ..hydro_row(1, 0, Some(1))
            },
            HydroBoundsRow {
                min_outflow_m3s: Some(3.0),
                ..hydro_row(1, 0, Some(2))
            },
            HydroBoundsRow {
                max_outflow_m3s: Some(4.0),
                ..hydro_row(2, 1, Some(0))
            },
            HydroBoundsRow {
                min_generation_mw: Some(5.0),
                ..hydro_row(2, 1, Some(1))
            },
            HydroBoundsRow {
                max_generation_mw: Some(6.0),
                ..hydro_row(2, 0, Some(0))
            },
            HydroBoundsRow {
                max_diversion_m3s: Some(7.0),
                ..hydro_row(2, 0, Some(1))
            },
        ];
        data.thermal_bounds = vec![
            ThermalBoundsRow {
                min_generation_mw: Some(1.0),
                ..thermal_row(1, 0, Some(0))
            },
            ThermalBoundsRow {
                max_generation_mw: Some(2.0),
                ..thermal_row(1, 1, Some(0))
            },
            ThermalBoundsRow {
                cost_per_mwh: Some(3.0),
                ..thermal_row(1, 1, Some(1))
            },
        ];
        data.line_bounds = vec![
            LineBoundsRow {
                direct_mw: Some(1.0),
                ..line_row(1, 0, Some(0))
            },
            LineBoundsRow {
                reverse_mw: Some(2.0),
                ..line_row(1, 1, Some(0))
            },
        ];
        data.pumping_bounds = vec![
            PumpingBoundsRow {
                min_m3s: Some(1.0),
                ..pumping_row(1, 0, Some(0))
            },
            PumpingBoundsRow {
                max_m3s: Some(2.0),
                ..pumping_row(1, 1, Some(0))
            },
        ];
        data.contract_bounds = vec![
            ContractBoundsRow {
                min_mw: Some(1.0),
                ..contract_row(1, 0, Some(0))
            },
            ContractBoundsRow {
                max_mw: Some(2.0),
                ..contract_row(1, 0, Some(1))
            },
            ContractBoundsRow {
                price_per_mwh: Some(3.0),
                ..contract_row(1, 1, Some(0))
            },
        ];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "block-eligible columns must not be rejected, got: {:?}",
            ctx.errors()
        );
    }

    // ── check_block_id_on_anticipated_thermal ────────────────────────────────

    #[test]
    fn test_block_row_rejected_on_anticipated_thermal_only() {
        let mut anticipated_thermal = make_thermal(1, 0.0, 500.0);
        anticipated_thermal.name = "ANGRA 1".to_string();
        anticipated_thermal.anticipated_config = Some(AnticipatedConfig::LeadStages(1));
        let plain_thermal = make_thermal(2, 0.0, 500.0);
        let mut data = make_data(
            vec![],
            vec![anticipated_thermal, plain_thermal],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        // Full-coverage, in-bounds, zero-rate window over the single leading
        // delivery stage (stage 0) so no rule other than the one under test
        // finds anything in this fixture.
        data.initial_conditions.past_anticipated_commitments = vec![AnticipatedCommitmentHistory {
            thermal_id: EntityId::from(1),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 1, 31).unwrap(),
            value_mw: 0.0,
        }];
        // The anticipated thermal (1) appears at both stages and the plain
        // thermal (2) appears at stage 0 too, so `stage_id` cannot stand in
        // for `anticipated_config` in the predicate under test.
        data.thermal_bounds = vec![
            ThermalBoundsRow {
                max_generation_mw: Some(100.0),
                ..thermal_row(1, 0, Some(0))
            },
            ThermalBoundsRow {
                max_generation_mw: Some(150.0),
                ..thermal_row(1, 1, Some(0))
            },
            ThermalBoundsRow {
                max_generation_mw: Some(200.0),
                ..thermal_row(2, 0, Some(0))
            },
        ];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            2,
            "expected exactly two errors, got: {errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message().contains("Thermal \"ANGRA 1\" (id=1)")
                    && e.message().contains("stage_id=0")),
            "expected an error naming Thermal 1 at stage_id=0: {errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.message().contains("Thermal \"ANGRA 1\" (id=1)")
                    && e.message().contains("stage_id=1")),
            "expected an error naming Thermal 1 at stage_id=1: {errors:?}"
        );
        assert!(
            !errors.iter().any(|e| e.message().contains("(id=2)")),
            "no error may name Thermal 2 (the plain thermal): {errors:?}"
        );
    }

    #[test]
    fn test_cost_only_block_row_rejected_on_anticipated_thermal() {
        let mut anticipated_thermal = make_thermal(1, 0.0, 500.0);
        anticipated_thermal.name = "ANGRA 1".to_string();
        anticipated_thermal.anticipated_config = Some(AnticipatedConfig::LeadStages(1));
        let mut data = make_data(
            vec![],
            vec![anticipated_thermal],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.initial_conditions.past_anticipated_commitments = vec![AnticipatedCommitmentHistory {
            thermal_id: EntityId::from(1),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 1, 31).unwrap(),
            value_mw: 0.0,
        }];
        data.thermal_bounds = vec![ThermalBoundsRow {
            cost_per_mwh: Some(500.0),
            ..thermal_row(1, 0, Some(0))
        }];

        let mut ctx = ValidationContext::new();
        validate_semantic_hydro_thermal(&data, &mut ctx);
        let errors = ctx.errors();
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let msg = &errors[0].message();
        assert!(
            msg.contains(r#"Thermal "ANGRA 1" (id=1)"#)
                && msg.contains("stage_id=0")
                && msg.contains("anticipated_config"),
            "expected the anticipated-thermal error naming thermal 1 at stage_id=0: {msg}"
        );
        assert!(
            !errors
                .iter()
                .any(|e| e.message().contains("no per-block variable")),
            "the ineligible-column rule must not fire on a cost-only row: {errors:?}"
        );
    }

    // ── check_bound_raises_declared_capacity ─────────────────────────────────

    #[test]
    fn test_bounds_row_raising_max_turbined_is_rejected() {
        let mut data = make_data(
            two_hydro_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.hydro_bounds = vec![HydroBoundsRow {
            max_turbined_m3s: Some(900.0),
            max_generation_mw: Some(400.0),
            ..hydro_row(1, 0, None)
        }];

        let errors = capacity_raise_errors(&data);
        assert!(
            errors.iter().any(|e| e.message() == r#"Hydro "FURNAS" (id=1): hydro_bounds row at stage_id=0 sets max_turbined_m3s=900, raising it above the plant's declared max_turbined_m3s (600) in system/hydros.json; declare the plant at its final (post-uprate) max_turbined_m3s instead and add hydro_bounds rows tightening the earlier stages down to their true value"#),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let err = &errors[0];
        assert_eq!(
            err.file.to_string_lossy(),
            "constraints/hydro_bounds.parquet"
        );
        assert!(
            err.message().contains(r#"Hydro "FURNAS" (id=1)"#),
            "message: {}",
            err.message()
        );
        assert!(
            err.message().contains("stage_id=0"),
            "message: {}",
            err.message()
        );
        assert!(err.message().contains("600"), "message: {}", err.message());
        assert!(err.message().contains("900"), "message: {}", err.message());
        assert!(
            !err.message().contains("max_generation_mw"),
            "no finding may name max_generation_mw (it is equal to its \
             declared value): {}",
            err.message()
        );
    }

    /// Extends [`test_bounds_row_raising_max_turbined_is_rejected`]'s study
    /// with a lowering row, an exact-match row, and a stage-wide-plus-per-block
    /// pair (200 then 500, both <= hydro 2's declared 1000) — the last pair is
    /// what would trip an implementation comparing against the row-to-row
    /// resolved bound instead of the plant's own declared value, since 500
    /// exceeds the stage-wide override (200) while still not exceeding the
    /// plant's declared capacity.
    #[test]
    fn test_bounds_row_lowering_or_matching_declared_capacity_is_accepted() {
        let mut data = make_data(
            two_hydro_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![
            HydroBoundsRow {
                max_turbined_m3s: Some(100.0),
                ..hydro_row(2, 1, None)
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(600.0),
                ..hydro_row(1, 1, None)
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(200.0),
                ..hydro_row(2, 0, None)
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(500.0),
                ..hydro_row(2, 0, Some(1))
            },
        ];

        let errors = capacity_raise_errors(&data);
        assert!(
            errors.is_empty(),
            "lowering, exact-match, and a per-block row between a stage-wide \
             override and the declared value must all be accepted: {errors:?}"
        );
    }

    #[test]
    fn test_bounds_row_for_unknown_hydro_is_skipped_by_the_capacity_rule() {
        let mut data = make_data(
            two_hydro_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![HydroBoundsRow {
            max_turbined_m3s: Some(9999.0),
            max_generation_mw: Some(9999.0),
            ..hydro_row(99, 0, None)
        }];

        assert!(
            capacity_raise_errors(&data).is_empty(),
            "a row on an unknown hydro_id must produce no finding from this \
             rule: {:?}",
            capacity_raise_errors(&data)
        );
    }

    /// The `max_generation_mw` counterpart of
    /// [`test_bounds_row_raising_max_turbined_is_rejected`]: raises generation
    /// only, turbined equal to declared — pins that deleting the
    /// `max_generation_mw` arm would go undetected by the first test alone
    /// (there, generation is already equal to its declared value).
    #[test]
    fn test_bounds_row_raising_max_generation_only_is_rejected() {
        let mut data = make_data(
            two_hydro_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.hydro_bounds = vec![HydroBoundsRow {
            max_turbined_m3s: Some(600.0),
            max_generation_mw: Some(900.0),
            ..hydro_row(1, 0, None)
        }];

        let errors = capacity_raise_errors(&data);
        assert!(
            errors.iter().any(|e| e.message() == r#"Hydro "FURNAS" (id=1): hydro_bounds row at stage_id=0 sets max_generation_mw=900, raising it above the plant's declared max_generation_mw (400) in system/hydros.json; declare the plant at its final (post-uprate) max_generation_mw instead and add hydro_bounds rows tightening the earlier stages down to their true value"#),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let msg = &errors[0].message();
        assert!(msg.contains(r#"Hydro "FURNAS" (id=1)"#), "message: {msg}");
        assert!(msg.contains("max_generation_mw"), "message: {msg}");
        assert!(msg.contains("400"), "message: {msg}");
        assert!(msg.contains("900"), "message: {msg}");
        assert!(
            !msg.contains("max_turbined_m3s"),
            "no finding may name max_turbined_m3s (it is equal to its \
             declared value): {msg}"
        );
    }

    /// A second, later row for the same hydro is the one that violates —
    /// pins that every row is checked, not only the first row seen per hydro.
    #[test]
    fn test_capacity_rule_checks_every_row_not_only_the_first_per_hydro() {
        let mut data = make_data(
            two_hydro_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = vec![
            HydroBoundsRow {
                max_turbined_m3s: Some(500.0),
                ..hydro_row(1, 1, None)
            },
            HydroBoundsRow {
                max_turbined_m3s: Some(900.0),
                ..hydro_row(1, 0, None)
            },
        ];

        let errors = capacity_raise_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error (the second row), got: {errors:?}"
        );
        assert!(
            errors[0].message().contains("stage_id=0"),
            "message: {}",
            errors[0].message()
        );
    }

    // ── check_bound_widens_reservoir_range ──────────────────────────────────

    /// Hydro 1's reservoir spans [50, 400] and hydro 2's [10, 900], so a
    /// positional `data.hydros[id]` lookup (ids 1-based, positions 0-based)
    /// would compare a hydro-1 row against hydro 2's wider range and miss
    /// both violations below.
    fn two_reservoir_study() -> Vec<Hydro> {
        vec![
            {
                let mut hydro = make_hydro(1, None);
                hydro.min_storage_hm3 = 50.0;
                hydro.max_storage_hm3 = 400.0;
                hydro
            },
            {
                let mut hydro = make_hydro(2, None);
                hydro.min_storage_hm3 = 10.0;
                hydro.max_storage_hm3 = 900.0;
                hydro
            },
        ]
    }

    fn reservoir_study_data(hydro_bounds: Vec<HydroBoundsRow>) -> ParsedData {
        let mut data = make_data(
            two_reservoir_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_bounds = hydro_bounds;
        data
    }

    #[test]
    fn test_bounds_row_storage_above_the_reservoir_is_rejected() {
        let mut data = reservoir_study_data(vec![HydroBoundsRow {
            max_storage_hm3: Some(500.0),
            ..hydro_row(1, 0, None)
        }]);
        data.hydros[0].name = "FURNAS".to_string();

        let errors = reservoir_range_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let err = &errors[0];
        assert_eq!(
            err.file.to_string_lossy(),
            "constraints/hydro_bounds.parquet"
        );
        assert_eq!(err.entity.as_deref(), Some("hydro_id=1, stage_id=0"));
        assert_eq!(
            err.message(),
            "Hydro \"FURNAS\" (id=1): hydro_bounds row at stage_id=0 sets max_storage_hm3=500, above the \
             reservoir's max_storage_hm3 (400) in system/hydros.json; a stage's storage \
             bounds must lie within the reservoir's range"
        );
    }

    #[test]
    fn test_bounds_row_storage_below_the_dead_volume_is_rejected() {
        let mut data = reservoir_study_data(vec![HydroBoundsRow {
            min_storage_hm3: Some(20.0),
            ..hydro_row(1, 1, None)
        }]);
        data.hydros[0].name = "FURNAS".to_string();

        let errors = reservoir_range_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        assert_eq!(
            errors[0].message(),
            "Hydro \"FURNAS\" (id=1): hydro_bounds row at stage_id=1 sets min_storage_hm3=20, below the \
             reservoir's min_storage_hm3 (50) in system/hydros.json; a stage's storage \
             bounds must lie within the reservoir's range"
        );
    }

    /// Tightening rows, rows restating the reservoir's own range, a ceiling
    /// within the envelope tolerance and a row on an unknown hydro are all
    /// silent; the same rows also leave every stage's range uninverted, so
    /// no `InvalidValue` finding of any rule may appear.
    #[test]
    fn test_bounds_row_storage_within_the_reservoir_is_accepted() {
        let data = reservoir_study_data(vec![
            HydroBoundsRow {
                min_storage_hm3: Some(50.0),
                max_storage_hm3: Some(400.0 + super::envelope_tolerance(400.0)),
                ..hydro_row(1, 0, None)
            },
            HydroBoundsRow {
                min_storage_hm3: Some(100.0),
                max_storage_hm3: Some(300.0),
                ..hydro_row(1, 1, None)
            },
            HydroBoundsRow {
                max_storage_hm3: Some(900.0),
                ..hydro_row(2, 0, None)
            },
            HydroBoundsRow {
                min_storage_hm3: Some(0.0),
                max_storage_hm3: Some(9999.0),
                ..hydro_row(99, 0, None)
            },
        ]);

        let errors = capacity_raise_errors(&data);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    // ── check_group_bound_raises_declared_capacity ──────────────────────────

    /// Two hydros; hydro 1 carries two unit groups (2 and 5) whose declared
    /// `max_turbined_m3s`/`max_generation_mw` differ from each other, from
    /// hydro 1's own declared value, and from hydro 2's single group (3) —
    /// a lookup bug comparing against the wrong group, the sibling group, or
    /// the plant's own declared value instead of the target group's would
    /// pass or fail these tests for the wrong reason. Each hydro's group
    /// maxima sum to exactly its own declared value so `UNIT_GROUP_MAXIMA_EXCEED_PLANT`
    /// never fires alongside `SEMANTIC_BOUND_ROW_RAISES_GROUP_CAPACITY` in these fixtures;
    /// each hydro's `min_*` is 0 and matched by its groups' `min_*`, so
    /// `UNIT_GROUP_MINIMA_BELOW_PLANT` stays silent too.
    fn two_group_capacity_study() -> Vec<Hydro> {
        vec![
            {
                let mut hydro = make_hydro(1, None);
                hydro.min_turbined_m3s = 0.0;
                hydro.max_turbined_m3s = 900.0;
                hydro.min_generation_mw = 0.0;
                hydro.max_generation_mw = 700.0;
                hydro.unit_groups = vec![
                    make_unit_group(2, 1, 0.0, 400.0, 0.0, 600.0),
                    make_unit_group(5, 1, 0.0, 300.0, 0.0, 300.0),
                ];
                hydro
            },
            {
                let mut hydro = make_hydro(2, None);
                hydro.min_turbined_m3s = 0.0;
                hydro.max_turbined_m3s = 1200.0;
                hydro.min_generation_mw = 0.0;
                hydro.max_generation_mw = 1000.0;
                hydro.unit_groups = vec![make_unit_group(3, 2, 0.0, 1000.0, 0.0, 1200.0)];
                hydro
            },
        ]
    }

    #[test]
    fn test_group_bounds_row_raising_max_turbined_is_rejected() {
        let mut data = make_data(
            two_group_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![HydroUnitGroupBoundsRow {
            max_turbined_m3s: Some(850.0),
            max_generation_mw: Some(400.0),
            ..group_bounds_row(1, 2, 0, None)
        }];

        let errors = group_capacity_raise_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let err = &errors[0];
        assert_eq!(
            err.file.to_string_lossy(),
            "constraints/hydro_unit_group_bounds.parquet"
        );
        assert_eq!(
            err.entity.as_deref(),
            Some("hydro_id=1, hydro_unit_group_id=2, stage_id=0"),
            "entity string mismatch: {:?}",
            err.entity
        );
        assert!(
            err.message().contains("unit group 2"),
            "message: {}",
            err.message()
        );
        assert!(
            err.message().contains("stage_id=0"),
            "message: {}",
            err.message()
        );
        assert!(err.message().contains("600"), "message: {}", err.message());
        assert!(err.message().contains("850"), "message: {}", err.message());
        assert!(
            !err.message().contains("max_generation_mw"),
            "no finding may name max_generation_mw (it is equal to its \
             declared value): {}",
            err.message()
        );
    }

    /// The `max_generation_mw` counterpart: turbined equal to the group's
    /// declared value, generation raised — pins that deleting the
    /// `max_generation_mw` arm would go undetected by the turbined test alone.
    #[test]
    fn test_group_bounds_row_raising_max_generation_only_is_rejected() {
        let mut data = make_data(
            two_group_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![HydroUnitGroupBoundsRow {
            max_turbined_m3s: Some(600.0),
            max_generation_mw: Some(900.0),
            ..group_bounds_row(1, 2, 0, None)
        }];

        let errors = group_capacity_raise_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let err = &errors[0];
        assert_eq!(
            err.entity.as_deref(),
            Some("hydro_id=1, hydro_unit_group_id=2, stage_id=0"),
            "entity string mismatch: {:?}",
            err.entity
        );
        let msg = &err.message();
        assert!(msg.contains("unit group 2"), "message: {msg}");
        assert!(msg.contains("max_generation_mw"), "message: {msg}");
        assert!(msg.contains("400"), "message: {msg}");
        assert!(msg.contains("900"), "message: {msg}");
        assert!(
            !msg.contains("max_turbined_m3s"),
            "no finding may name max_turbined_m3s (it is equal to its \
             declared value): {msg}"
        );
    }

    /// Raises group 5's `max_turbined_m3s` above ITS OWN declared value (300)
    /// while staying below group 2's declared value (600) and hydro 1's own
    /// declared value (900) — the case that would slip through a bug that
    /// compares against the sibling group or the plant instead of group 5.
    #[test]
    fn test_group_bounds_row_compares_against_its_own_group_not_a_sibling_or_the_plant() {
        let mut data = make_data(
            two_group_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.hydro_unit_group_bounds = vec![HydroUnitGroupBoundsRow {
            max_turbined_m3s: Some(350.0),
            ..group_bounds_row(1, 5, 0, None)
        }];

        let errors = group_capacity_raise_errors(&data);
        assert!(
            errors.iter().any(|e| e.message() == r#"Hydro "FURNAS" (id=1), unit group 5: hydro_unit_group_bounds row at stage_id=0 sets max_turbined_m3s=350, raising it above the group's declared max_turbined_m3s (300) in system/hydros.json; declare the group at its final (post-uprate) max_turbined_m3s instead and add hydro_unit_group_bounds rows tightening the earlier stages down to their true value"#),
            "{errors:?}"
        );
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error, got: {errors:?}"
        );
        let msg = &errors[0].message();
        assert!(msg.contains("unit group 5"), "message: {msg}");
        assert!(msg.contains("300"), "message: {msg}");
        assert!(msg.contains("350"), "message: {msg}");
    }

    /// Extends the turbined-raise fixture with a lowering row, an exact-match
    /// row, and a stage-wide-plus-per-block pair (100 then 250, both <= group
    /// 5's declared 300) on hydro 2's group 3 — the pair is what would trip an
    /// implementation comparing against the resolved bound instead of the
    /// group's own declared value.
    #[test]
    fn test_group_bounds_row_lowering_or_matching_declared_capacity_is_accepted() {
        let mut data = make_data(
            two_group_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(600.0),
                ..group_bounds_row(1, 2, 1, None)
            },
            HydroUnitGroupBoundsRow {
                max_generation_mw: Some(250.0),
                ..group_bounds_row(1, 5, 0, None)
            },
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(100.0),
                ..group_bounds_row(2, 3, 0, None)
            },
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(250.0),
                ..group_bounds_row(2, 3, 0, Some(1))
            },
        ];

        let errors = group_capacity_raise_errors(&data);
        assert!(
            errors.is_empty(),
            "lowering, exact-match, and a per-block row between a stage-wide \
             override and the declared value must all be accepted: {errors:?}"
        );
    }

    #[test]
    fn test_group_bounds_row_for_unknown_group_is_skipped_by_the_capacity_rule() {
        let mut data = make_data(
            two_group_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(9999.0),
                max_generation_mw: Some(9999.0),
                ..group_bounds_row(1, 99, 0, None)
            },
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(9999.0),
                ..group_bounds_row(99, 2, 0, None)
            },
        ];

        let errors = group_capacity_raise_errors(&data);
        assert!(
            errors.is_empty(),
            "a row on an unknown (hydro_id, hydro_unit_group_id) pair must \
             produce no finding from this rule: {errors:?}"
        );
    }

    /// A second, later row for the same group is the one that violates —
    /// pins that every row is checked, not only the first row seen per group.
    #[test]
    fn test_group_capacity_rule_checks_every_row_not_only_the_first_per_group() {
        let mut data = make_data(
            two_group_capacity_study(),
            vec![],
            vec![],
            two_stage_study_stages(),
            vec![],
            vec![],
        );
        data.hydro_unit_group_bounds = vec![
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(500.0),
                ..group_bounds_row(1, 2, 1, None)
            },
            HydroUnitGroupBoundsRow {
                max_turbined_m3s: Some(850.0),
                ..group_bounds_row(1, 2, 0, None)
            },
        ];

        let errors = group_capacity_raise_errors(&data);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error (the second row), got: {errors:?}"
        );
        assert!(
            errors[0].message().contains("stage_id=0"),
            "message: {}",
            errors[0].message()
        );
    }

    #[test]
    fn block_bounds_display_matches_the_pre_migration_text() {
        use super::{BlockBoundsDiagnostic as D, BoundFamily, BoundSubject};

        let storage_tail = "but storage bounds are stage-level and have no per-block variable; remove the block_id or move the value to a stage-wide row";
        let table: Vec<(D, &str, String)> = vec![
            (
                D::BlockIdOutOfRange {
                    subject: BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
                    group_id: None,
                    row_label: "thermal_bounds",
                    stage_id: 2,
                    block_id: 5,
                    block_count: 3,
                },
                "semantic.5a.35",
                "Thermal \"ANGRA 1\" (id=3): thermal_bounds row at stage_id=2 has block_id=5 but stage 2 declares only 3 block(s) (valid range: 0..3)".into(),
            ),
            (
                D::BlockIdOutOfRange {
                    subject: BoundSubject::ById {
                        family: BoundFamily::Line,
                        id: 3,
                    },
                    group_id: None,
                    row_label: "line_bounds",
                    stage_id: 2,
                    block_id: 5,
                    block_count: 3,
                },
                "semantic.5a.35",
                "Line 3: line_bounds row at stage_id=2 has block_id=5 but stage 2 declares only 3 block(s) (valid range: 0..3)".into(),
            ),
            (
                D::BlockIdOutOfRange {
                    subject: BoundSubject::Named(EntityLabel::hydro("FURNAS", EntityId(3))),
                    group_id: Some(2),
                    row_label: "hydro_unit_group_bounds",
                    stage_id: 2,
                    block_id: -1,
                    block_count: 3,
                },
                "semantic.5a.35",
                "Hydro \"FURNAS\" (id=3), unit group 2: hydro_unit_group_bounds row at stage_id=2 has block_id=-1 but stage 2 declares only 3 block(s) (valid range: 0..3)".into(),
            ),
            (
                D::StageUnknown {
                    subject: BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
                    group_id: None,
                    row_label: "thermal_bounds",
                    stage_id: 9,
                },
                "semantic.5a.49",
                "Thermal \"ANGRA 1\" (id=3): thermal_bounds override names stage_id=9, which is not a declared study stage".into(),
            ),
            (
                D::StageUnknown {
                    subject: BoundSubject::Named(EntityLabel::hydro("FURNAS", EntityId(3))),
                    group_id: Some(2),
                    row_label: "hydro_unit_group_bounds",
                    stage_id: 9,
                },
                "semantic.5a.49",
                "Hydro \"FURNAS\" (id=3), unit group 2: hydro_unit_group_bounds override names stage_id=9, which is not a declared study stage".into(),
            ),
            (
                D::BusDeficitSegmentDuplicate {
                    bus: EntityLabel::bus("SUDESTE", EntityId(1)),
                    segment_index: 0,
                    stage_id: 2,
                    block_id: None,
                },
                "semantic.5a.36",
                "Bus \"SUDESTE\" (id=1): penalty_overrides_bus_deficit sets depth_mw of segment_index=0 twice for stage_id=2, stage-wide".into(),
            ),
            (
                D::BusDeficitSegmentDuplicate {
                    bus: EntityLabel::bus("SUDESTE", EntityId(1)),
                    segment_index: 0,
                    stage_id: 2,
                    block_id: Some(1),
                },
                "semantic.5a.36",
                "Bus \"SUDESTE\" (id=1): penalty_overrides_bus_deficit sets depth_mw of segment_index=0 twice for stage_id=2, block_id=1".into(),
            ),
            (
                D::ColumnDuplicate {
                    subject: BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
                    group_id: None,
                    row_label: "thermal_bounds",
                    column: "max_generation_mw",
                    stage_id: 2,
                    block_id: None,
                },
                "semantic.5a.36",
                "Thermal \"ANGRA 1\" (id=3): thermal_bounds sets max_generation_mw twice for stage_id=2, stage-wide".into(),
            ),
            (
                D::ColumnDuplicate {
                    subject: BoundSubject::Named(EntityLabel::hydro("FURNAS", EntityId(3))),
                    group_id: Some(2),
                    row_label: "hydro_unit_group_bounds",
                    column: "max_generation_mw",
                    stage_id: 2,
                    block_id: Some(1),
                },
                "semantic.5a.36",
                "Hydro \"FURNAS\" (id=3), unit group 2: hydro_unit_group_bounds sets max_generation_mw twice for stage_id=2, block_id=1".into(),
            ),
            (
                D::BlockIdOnStorageBound {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    column: "min_storage_hm3",
                    block_id: 1,
                },
                "semantic.5a.37",
                format!("Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets min_storage_hm3 with block_id=1, {storage_tail}"),
            ),
            (
                D::BlockIdOnStorageBound {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    column: "max_storage_hm3",
                    block_id: 1,
                },
                "semantic.5a.37",
                format!("Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets max_storage_hm3 with block_id=1, {storage_tail}"),
            ),
            (
                D::BlockIdOnFillingRate {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: 1,
                },
                "semantic.5a.37",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets filling_min_rate_m3s with block_id=1, but the filling schedule is stage-level and has no per-block variable; remove the block_id or move the value to a stage-wide row".into(),
            ),
            (
                D::BlockIdOnWaterWithdrawal {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: 1,
                },
                "semantic.5a.37",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets water_withdrawal_m3s with block_id=1, but water withdrawal is stage-level and has no per-block variable; remove the block_id or move the value to a stage-wide row".into(),
            ),
            (
                D::BlockIdOnAnticipatedThermal {
                    thermal: EntityLabel::thermal("ANGRA 1", EntityId(3)),
                    stage_id: 2,
                    block_id: 1,
                },
                "semantic.5a.38",
                "Thermal \"ANGRA 1\" (id=3): thermal_bounds row at stage_id=2 carries block_id=1, but the thermal declares anticipated_config; its commitment decision is stage-level while delivery-stage reconciliation compares each block's bounds, so per-block bounds can make a valid commitment unsatisfiable at training time".into(),
            ),
            (
                D::BoundRaisesPlantCapacity {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: None,
                    column: "max_turbined_m3s",
                    value: 600.5,
                    declared: 500.0,
                },
                "semantic.5a.43",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets max_turbined_m3s=600.5, raising it above the plant's declared max_turbined_m3s (500) in system/hydros.json; declare the plant at its final (post-uprate) max_turbined_m3s instead and add hydro_bounds rows tightening the earlier stages down to their true value".into(),
            ),
            (
                D::BoundRaisesPlantCapacity {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: Some(1),
                    column: "max_turbined_m3s",
                    value: 600.5,
                    declared: 500.0,
                },
                "semantic.5a.43",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2, block_id=1 sets max_turbined_m3s=600.5, raising it above the plant's declared max_turbined_m3s (500) in system/hydros.json; declare the plant at its final (post-uprate) max_turbined_m3s instead and add hydro_bounds rows tightening the earlier stages down to their true value".into(),
            ),
            (
                D::BoundAboveReservoirMaximum {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: None,
                    value: 1200.5,
                    reservoir_max_storage_hm3: 1000.0,
                },
                "semantic.5a.68",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets max_storage_hm3=1200.5, above the reservoir's max_storage_hm3 (1000) in system/hydros.json; a stage's storage bounds must lie within the reservoir's range".into(),
            ),
            (
                D::BoundBelowReservoirMinimum {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: None,
                    value: 50.5,
                    reservoir_min_storage_hm3: 100.0,
                },
                "semantic.5a.68",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2 sets min_storage_hm3=50.5, below the reservoir's min_storage_hm3 (100) in system/hydros.json; a stage's storage bounds must lie within the reservoir's range".into(),
            ),
            (
                D::BoundBelowReservoirMinimum {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    stage_id: 2,
                    block_id: Some(1),
                    value: 50.5,
                    reservoir_min_storage_hm3: 100.0,
                },
                "semantic.5a.68",
                "Hydro \"FURNAS\" (id=3): hydro_bounds row at stage_id=2, block_id=1 sets min_storage_hm3=50.5, below the reservoir's min_storage_hm3 (100) in system/hydros.json; a stage's storage bounds must lie within the reservoir's range".into(),
            ),
            (
                D::BoundRaisesGroupCapacity {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    group_id: 2,
                    stage_id: 1,
                    block_id: None,
                    column: "max_generation_mw",
                    value: 350.5,
                    declared: 300.0,
                },
                "semantic.5a.45",
                "Hydro \"FURNAS\" (id=3), unit group 2: hydro_unit_group_bounds row at stage_id=1 sets max_generation_mw=350.5, raising it above the group's declared max_generation_mw (300) in system/hydros.json; declare the group at its final (post-uprate) max_generation_mw instead and add hydro_unit_group_bounds rows tightening the earlier stages down to their true value".into(),
            ),
            (
                D::BoundRaisesGroupCapacity {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                    group_id: 2,
                    stage_id: 1,
                    block_id: Some(0),
                    column: "max_generation_mw",
                    value: 350.5,
                    declared: 300.0,
                },
                "semantic.5a.45",
                "Hydro \"FURNAS\" (id=3), unit group 2: hydro_unit_group_bounds row at stage_id=1, block_id=0 sets max_generation_mw=350.5, raising it above the group's declared max_generation_mw (300) in system/hydros.json; declare the group at its final (post-uprate) max_generation_mw instead and add hydro_unit_group_bounds rows tightening the earlier stages down to their true value".into(),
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
}
