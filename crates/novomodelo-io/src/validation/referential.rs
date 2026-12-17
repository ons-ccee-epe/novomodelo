//! Layer 3 — Referential integrity validation.
//!
//! Verifies that every cross-entity reference in `ParsedData` resolves to an
//! existing entity in the corresponding registry. Every check runs regardless of
//! errors found in earlier checks — every dangling reference is collected before
//! returning.
//!
//! The primary entry point is `validate_referential_integrity`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use novomodelo_core::{
    EntityId, EntityLabel, GenericConstraint, ScalarExpr, bus_label, hydro_label,
};

use super::{
    ValidationContext,
    rules::{self, ValidationRule},
    schema::{BoundaryFormat, ParsedData},
};
use crate::constraints::scenario::{DataAtom, ScenarioLayer};

// ── ReferentialDiagnostic ─────────────────────────────────────────────────────

/// A finding of the referential layer; the variants carry the values its message is built
/// from, and the `Display` text is the English rendering. A `location` is the locator of the
/// referring row, entity, term or data read; its English text is recorded as the finding's
/// entity.
#[derive(Debug, Clone, PartialEq)]
pub enum ReferentialDiagnostic {
    /// A field references an entity id that no registry declares.
    UndeclaredEntity {
        /// Locator of the referring row or entity.
        location: EntityLocator,
        /// Entity type the field references.
        target_entity: &'static str,
        /// The id that does not resolve.
        id: i32,
        /// Name of the referring field.
        field: &'static str,
    },
    /// A correlation entity has an entity type that is not inflow, load or ncs.
    UnknownCorrelationEntityType {
        /// The entity type as written in the case.
        entity_type: String,
    },
    /// A unit-group bounds row references a unit group its hydro does not declare.
    UndeclaredUnitGroup {
        /// Zero-based row index.
        row: usize,
        /// The unit group id that does not resolve.
        unit_group_id: i32,
        /// The hydro the row names.
        hydro: EntityLabel,
    },
    /// A generic-constraint bounds row has neither endpoint.
    GenericBoundsWithoutEndpoint {
        /// Zero-based row index.
        row: usize,
        /// Constraint id the row names.
        constraint_id: i32,
    },
    /// A generic-constraint bounds row has its upper bound below its lower bound.
    GenericBoundsInverted {
        /// Zero-based row index.
        row: usize,
        /// Constraint id the row names.
        constraint_id: i32,
        /// Upper endpoint.
        bound_upper: f64,
        /// Lower endpoint.
        bound_lower: f64,
    },
    /// A generic constraint declares a bound reference but has no bounds rows.
    GenericBoundReferenceWithoutRows {
        /// Constraint id.
        constraint_id: i32,
    },
    /// An ncs bounds row names a stage that is not a study stage.
    NcsBoundsInvalidStage {
        /// Zero-based row index.
        row: usize,
        /// The stage id that is not a study stage.
        stage_id: i32,
    },
    /// A non-controllable factor entry names a stage that is not a study stage.
    NcsFactorInvalidStage {
        /// Zero-based entry index.
        row: usize,
        /// The stage id that is not a study stage.
        stage_id: i32,
    },
    /// A generic-constraint term or data read references an entity the case does not declare.
    UndeclaredTermEntity {
        /// Locator of the referring term or data read.
        location: EntityLocator,
        /// Entity type the term references.
        entity: &'static str,
        /// The id that does not resolve.
        id: i32,
    },
    /// A hydro term selects a bus on which the hydro has no unit group.
    BusWithoutUnitGroup {
        /// Constraint id.
        constraint_id: i32,
        /// Zero-based term index.
        term_index: usize,
        /// The selected bus.
        bus: EntityLabel,
        /// The hydro the term names.
        hydro: EntityLabel,
    },
    /// A generic-constraint term references an undeclared contract, which is a stub.
    UndeclaredStubContract {
        /// Constraint id.
        constraint_id: i32,
        /// Zero-based term index.
        term_index: usize,
        /// The contract id that does not resolve.
        contract_id: i32,
    },
}

/// Where a finding was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntityLocator {
    /// An indexed row of an input table.
    Row {
        /// Row type the index counts in.
        row_type: &'static str,
        /// Zero-based row index.
        index: usize,
    },
    /// An entity named by its type and id.
    Entity {
        /// Entity type.
        entity_type: &'static str,
        /// Entity id.
        id: i32,
    },
    /// A plant or bus named by its name and id.
    Labelled {
        /// The plant or bus.
        label: EntityLabel,
    },
    /// A season of the season map.
    Season {
        /// Season id.
        id: usize,
    },
    /// A unit group of a hydro.
    UnitGroup {
        /// The hydro.
        hydro: EntityLabel,
        /// Unit group id, unique within the hydro.
        unit_group_id: i32,
    },
    /// An entry of the correlation entity list.
    CorrelationEntity {
        /// Entity type as written in the correlation entry.
        entity_type: String,
        /// Entity id.
        id: i32,
    },
    /// A plant entry of the boundary conditions.
    BoundaryPlant {
        /// Collection the entry sits in.
        collection: &'static str,
        /// Key field that names the plant.
        key: &'static str,
        /// Plant id.
        id: i32,
    },
    /// A term of a generic constraint.
    ConstraintTerm {
        /// Constraint id.
        constraint_id: i32,
        /// Zero-based term index.
        term_index: usize,
    },
    /// A scenario data read of a generic constraint, or one that no constraint reaches.
    DataRead {
        /// Constraint id; `None` when no constraint reaches the read.
        constraint_id: Option<i32>,
        /// The data the read names.
        kind: DataReadKind,
        /// Id of the entity the read names.
        id: i32,
    },
    /// An entity named by its type, user-written name and id.
    NamedEntity {
        /// Entity type.
        entity_type: &'static str,
        /// Entity name.
        name: String,
        /// Entity id.
        id: i32,
    },
    /// A correlation group, named by its user-written name.
    CorrelationGroup {
        /// Group name.
        name: String,
        /// Whether the name is shown in single quotes.
        quoted: bool,
    },
    /// A group of a correlation profile.
    CorrelationProfileGroup {
        /// Group name.
        group: String,
        /// Profile name.
        profile: String,
    },
    /// A transition of the scenario tree.
    ScenarioTransition {
        /// Source node id.
        source_id: i32,
        /// Target node id.
        target_id: i32,
    },
    /// An entity of an external scenario at a stage.
    ExternalScenarioEntity {
        /// Scenario class: `inflow`, `load` or `ncs`.
        class: &'static str,
        /// Entity id.
        entity_id: i32,
        /// Stage id.
        stage_id: i32,
    },
}

/// The scenario data a generic constraint reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DataReadKind {
    /// The load value of a bus.
    BusLoadValue,
    /// The availability of a hydro.
    HydroAvailability,
}

impl ReferentialDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::UndeclaredEntity { .. } => &rules::REFERENTIAL_UNDECLARED_ENTITY,
            Self::UnknownCorrelationEntityType { .. } => {
                &rules::REFERENTIAL_UNKNOWN_CORRELATION_ENTITY_TYPE
            }
            Self::UndeclaredUnitGroup { .. } => &rules::REFERENTIAL_UNDECLARED_UNIT_GROUP,
            Self::GenericBoundsWithoutEndpoint { .. } => {
                &rules::REFERENTIAL_GENERIC_BOUNDS_WITHOUT_ENDPOINT
            }
            Self::GenericBoundsInverted { .. } => &rules::REFERENTIAL_GENERIC_BOUNDS_INVERTED,
            Self::GenericBoundReferenceWithoutRows { .. } => {
                &rules::REFERENTIAL_GENERIC_BOUND_REFERENCE_WITHOUT_ROWS
            }
            Self::NcsBoundsInvalidStage { .. } => &rules::REFERENTIAL_NCS_BOUNDS_STAGE,
            Self::NcsFactorInvalidStage { .. } => &rules::REFERENTIAL_NCS_FACTOR_STAGE,
            Self::UndeclaredTermEntity { .. } => &rules::REFERENTIAL_GENERIC_TERM_UNDECLARED_ENTITY,
            Self::BusWithoutUnitGroup { .. } => {
                &rules::REFERENTIAL_GENERIC_TERM_BUS_WITHOUT_UNIT_GROUP
            }
            Self::UndeclaredStubContract { .. } => &rules::REFERENTIAL_GENERIC_TERM_STUB_CONTRACT,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "UndeclaredEntity",
                Self::UndeclaredEntity {
                    location: EntityLocator::Entity {
                        entity_type: "Line",
                        id: 5,
                    },
                    target_entity: "Bus",
                    id: 99,
                    field: "source_bus_id",
                },
            ),
            (
                "UnknownCorrelationEntityType",
                Self::UnknownCorrelationEntityType {
                    entity_type: "wind".to_owned(),
                },
            ),
            (
                "UndeclaredUnitGroup",
                Self::UndeclaredUnitGroup {
                    row: 2,
                    unit_group_id: 7,
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                },
            ),
            (
                "GenericBoundsWithoutEndpoint",
                Self::GenericBoundsWithoutEndpoint {
                    row: 1,
                    constraint_id: 4,
                },
            ),
            (
                "GenericBoundsInverted",
                Self::GenericBoundsInverted {
                    row: 1,
                    constraint_id: 4,
                    bound_upper: 10.5,
                    bound_lower: 20.0,
                },
            ),
            (
                "GenericBoundReferenceWithoutRows",
                Self::GenericBoundReferenceWithoutRows { constraint_id: 4 },
            ),
            (
                "NcsBoundsInvalidStage",
                Self::NcsBoundsInvalidStage {
                    row: 3,
                    stage_id: 99,
                },
            ),
            (
                "NcsFactorInvalidStage",
                Self::NcsFactorInvalidStage {
                    row: 3,
                    stage_id: 99,
                },
            ),
            (
                "UndeclaredTermEntity",
                Self::UndeclaredTermEntity {
                    location: EntityLocator::ConstraintTerm {
                        constraint_id: 7,
                        term_index: 2,
                    },
                    entity: "Hydro",
                    id: 99,
                },
            ),
            (
                "BusWithoutUnitGroup",
                Self::BusWithoutUnitGroup {
                    constraint_id: 7,
                    term_index: 3,
                    bus: EntityLabel::bus("SUDESTE", EntityId(5)),
                    hydro: EntityLabel::hydro("FURNAS", EntityId(14)),
                },
            ),
            (
                "UndeclaredStubContract",
                Self::UndeclaredStubContract {
                    constraint_id: 7,
                    term_index: 1,
                    contract_id: 5,
                },
            ),
        ]
    }
}

impl fmt::Display for ReferentialDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UndeclaredEntity {
                location,
                target_entity,
                id,
                field,
            } => write!(
                f,
                "{location} references non-existent {target_entity} {id} via field '{field}'"
            ),
            Self::UnknownCorrelationEntityType { entity_type } => write!(
                f,
                "unknown entity_type '{entity_type}'; valid types are: inflow, load, ncs"
            ),
            Self::UndeclaredUnitGroup {
                row,
                unit_group_id,
                hydro,
            } => write!(
                f,
                "HydroUnitGroupBoundsRow[{row}] references non-existent unit group {unit_group_id} of {hydro} via field 'hydro_unit_group_id'; unit group ids are unique within a plant, not globally"
            ),
            Self::GenericBoundsWithoutEndpoint { row, constraint_id } => write!(
                f,
                "GenericConstraintBoundsRow[{row}] on constraint {constraint_id} has neither bound_lower nor bound_upper: at least one endpoint is required"
            ),
            Self::GenericBoundsInverted {
                row,
                constraint_id,
                bound_upper,
                bound_lower,
            } => write!(
                f,
                "GenericConstraintBoundsRow[{row}] on constraint {constraint_id} has bound_upper={bound_upper} less than bound_lower={bound_lower}: an inverted interval is not allowed"
            ),
            Self::GenericBoundReferenceWithoutRows { constraint_id } => write!(
                f,
                "GenericConstraint {constraint_id} declares a bound reference but has no activation rows in generic_constraint_bounds.parquet: the reference would apply to nothing"
            ),
            Self::NcsBoundsInvalidStage { row, stage_id } => write!(
                f,
                "NcsBoundsRow[{row}] has invalid stage_id {stage_id} (not a valid study stage)"
            ),
            Self::NcsFactorInvalidStage { row, stage_id } => write!(
                f,
                "NcsFactorEntry[{row}] has invalid stage_id {stage_id} (not a valid study stage)"
            ),
            Self::UndeclaredTermEntity {
                location,
                entity,
                id,
            } => write!(f, "{location} references non-existent {entity} {id}"),
            Self::BusWithoutUnitGroup {
                constraint_id,
                term_index,
                bus,
                hydro,
            } => write!(
                f,
                "GenericConstraint {constraint_id} term[{term_index}] references {bus}, on which {hydro} has no unit group, via field 'bus_id'; a bus selector names one side of a split plant, not any bus in the system"
            ),
            Self::UndeclaredStubContract {
                constraint_id,
                term_index,
                contract_id,
            } => write!(
                f,
                "GenericConstraint {constraint_id} term[{term_index}] references Contract {contract_id} which is a stub entity with no LP effect"
            ),
        }
    }
}

impl fmt::Display for EntityLocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Row { row_type, index } => write!(f, "{row_type}[{index}]"),
            Self::Entity { entity_type, id } => write!(f, "{entity_type} {id}"),
            Self::Labelled { label } => write!(f, "{label}"),
            Self::Season { id } => write!(f, "Season {id}"),
            Self::UnitGroup {
                hydro,
                unit_group_id,
            } => write!(f, "{hydro} unit group {unit_group_id}"),
            Self::CorrelationEntity { entity_type, id } => {
                write!(f, "CorrelationEntity({entity_type}, {id})")
            }
            Self::BoundaryPlant {
                collection,
                key,
                id,
            } => write!(f, "{collection}[{key}={id}]"),
            Self::ConstraintTerm {
                constraint_id,
                term_index,
            } => write!(f, "GenericConstraint {constraint_id} term[{term_index}]"),
            Self::DataRead {
                constraint_id: Some(constraint_id),
                kind,
                id,
            } => write!(f, "GenericConstraint {constraint_id} {kind}({id})"),
            Self::DataRead {
                constraint_id: None,
                kind,
                id,
            } => write!(f, "{kind}({id})"),
            Self::NamedEntity {
                entity_type,
                name,
                id,
            } => write!(f, "{entity_type} {name} (id={id})"),
            Self::CorrelationGroup { name, quoted: true } => {
                write!(f, "CorrelationGroup '{name}'")
            }
            Self::CorrelationGroup {
                name,
                quoted: false,
            } => write!(f, "CorrelationGroup {name}"),
            Self::CorrelationProfileGroup { group, profile } => {
                write!(f, "group '{group}' in profile '{profile}'")
            }
            Self::ScenarioTransition {
                source_id,
                target_id,
            } => write!(f, "edge {source_id}->{target_id}"),
            Self::ExternalScenarioEntity {
                class,
                entity_id,
                stage_id,
            } => write!(f, "{class} entity {entity_id} stage {stage_id}"),
        }
    }
}

impl fmt::Display for DataReadKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BusLoadValue => "data term bus_load_value",
            Self::HydroAvailability => "hydro_availability",
        })
    }
}

// ── validate_referential_integrity ───────────────────────────────────────────

/// Performs Layer 3 referential integrity validation on the parsed data.
///
/// Checks that every referenced entity ID exists in its target registry. Most
/// dangling-reference findings share one message shape, recorded by
/// [`emit_dangling_ref`] / [`emit_dangling_ref_at`] as
/// [`ReferentialDiagnostic::UndeclaredEntity`] — see it for the exact wording.
///
/// Infallible — all errors are collected in `ctx`; optional data collections
/// (empty `Vec` or `None`) are silently skipped.
pub(crate) fn validate_referential_integrity(data: &ParsedData, ctx: &mut ValidationContext) {
    let ids = LookupSets {
        bus: data.buses.iter().map(|b| b.id.0).collect(),
        hydro: data.hydros.iter().map(|h| h.id.0).collect(),
        thermal: data.thermals.iter().map(|t| t.id.0).collect(),
        line: data.lines.iter().map(|l| l.id.0).collect(),
        pumping: data.pumping_stations.iter().map(|p| p.id.0).collect(),
        contract: data.energy_contracts.iter().map(|c| c.id.0).collect(),
        ncs: data
            .non_controllable_sources
            .iter()
            .map(|n| n.id.0)
            .collect(),
        generic_constraint: data.generic_constraints.iter().map(|g| g.id.0).collect(),
        hydro_unit_group: data
            .hydros
            .iter()
            .map(|h| (h.id.0, h.unit_groups.iter().map(|g| g.id.0).collect()))
            .collect(),
        hydro_group_bus: data
            .hydros
            .iter()
            .map(|h| (h.id.0, h.unit_groups.iter().map(|g| g.bus_id.0).collect()))
            .collect(),
    };

    check_line_references(data, ctx, &ids.bus);
    check_hydro_references(data, ctx, &ids.bus, &ids.hydro);
    check_thermal_references(data, ctx, &ids.bus);
    check_ncs_references(data, ctx, &ids.bus, &ids.ncs);
    check_pumping_references(data, ctx, &ids.bus, &ids.hydro);
    check_contract_references(data, ctx, &ids.bus);
    check_extension_references(data, ctx, &ids.hydro);
    check_scenario_references(data, ctx, &ids.bus, &ids.hydro, &ids.ncs);
    check_bounds_references(data, ctx, &ids);
    check_penalty_override_references(data, ctx, &ids.bus, &ids.hydro, &ids.line, &ids.ncs);
    check_load_factor_references(data, ctx, &ids.bus);
    check_generic_constraint_expression_references(data, ctx, &ids);
    check_generic_scenario_references(data, ctx, &ids);
    check_generic_constraint_bounds_validity(data, ctx);
    check_ncs_bounds_and_factors(data, ctx, &ids.ncs);
    check_boundary_plant_references(data, ctx, &ids);
}

/// O(1) lookup sets for all entity registries, built once and shared across helpers.
struct LookupSets {
    bus: HashSet<i32>,
    hydro: HashSet<i32>,
    thermal: HashSet<i32>,
    line: HashSet<i32>,
    pumping: HashSet<i32>,
    contract: HashSet<i32>,
    ncs: HashSet<i32>,
    generic_constraint: HashSet<i32>,
    // Plant id -> its own group ids; group ids are plant-scoped, not global, so
    // this stays keyed by plant rather than flattened into one set.
    hydro_unit_group: HashMap<i32, HashSet<i32>>,
    // Plant id -> the bus ids its unit groups sit on. A bus selector names a
    // cell, which is plant-scoped, even though a bus is a global entity — the
    // global `bus` set would wrongly accept a bus that exists but that this
    // plant has no group on, so membership is checked per plant here instead.
    hydro_group_bus: HashMap<i32, HashSet<i32>>,
}

// ── Dangling-reference descriptor and emit helper ────────────────────────────
//
// The single owner of the `ReferentialDiagnostic::UndeclaredEntity` findings
// (see the module doc). A row-type descriptor names the source file, the
// referenced entity type, and the field; `emit_dangling_ref` (indexed rows)
// and `emit_dangling_ref_at` (a caller-supplied `EntityLocator`) are the only
// two call sites that record it. A block whose
// location or message does not fit this shape (a nested per-plant lookup, an
// extra clause, a runtime-dispatched field) stays open-coded.

/// One dangling-reference row-type: the source file, the referenced entity
/// type, and the field name that failed to resolve.
struct DanglingRefDescriptor {
    file: &'static str,
    target_entity: &'static str,
    field: &'static str,
}

/// Emits one `InvalidReference` finding for an indexed row: location
/// `EntityLocator::Row { row_type: row_label, index: row_index }`.
fn emit_dangling_ref(
    descriptor: &DanglingRefDescriptor,
    row_label: &'static str,
    row_index: usize,
    id: i32,
    ctx: &mut ValidationContext,
) {
    let location = EntityLocator::Row {
        row_type: row_label,
        index: row_index,
    };
    emit_dangling_ref_at(descriptor, &location, id, ctx);
}

/// Emits one `InvalidReference` finding at a caller-supplied `location`
/// (an indexed row, or an entity-named locator such as `Line 5`).
fn emit_dangling_ref_at(
    descriptor: &DanglingRefDescriptor,
    location: &EntityLocator,
    id: i32,
    ctx: &mut ValidationContext,
) {
    ctx.record_at(
        descriptor.file,
        location.clone(),
        ReferentialDiagnostic::UndeclaredEntity {
            location: location.clone(),
            target_entity: descriptor.target_entity,
            id,
            field: descriptor.field,
        },
    );
}

const HYDRO_GEOMETRY_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydro_geometry.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const PRODUCTION_MODEL_CONFIG_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydro_production_models.json",
    target_entity: "Hydro",
    field: "hydro_id",
};
const FPHA_HYPERPLANE_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/fpha_hyperplanes.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const INFLOW_SEASONAL_STATS_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/inflow_seasonal_stats.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const INFLOW_AR_COEFFICIENT_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/inflow_ar_coefficients.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const INFLOW_ANNUAL_COMPONENT_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/inflow_annual_component.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const INFLOW_HISTORY_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/inflow_history.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const LOAD_SEASONAL_STATS_ROW_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/load_seasonal_stats.parquet",
    target_entity: "Bus",
    field: "bus_id",
};
const EXTERNAL_SCENARIO_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/external_inflow_scenarios.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const EXTERNAL_LOAD_ROW_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/external_load_scenarios.parquet",
    target_entity: "Bus",
    field: "bus_id",
};
const EXTERNAL_NCS_ROW_NCS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/external_ncs_scenarios.parquet",
    target_entity: "NonControllableSource",
    field: "ncs_id",
};
const NCS_MODEL_NCS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/non_controllable_stats.parquet",
    target_entity: "NonControllableSource",
    field: "ncs_id",
};
const THERMAL_BOUNDS_ROW_THERMAL: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/thermal_bounds.parquet",
    target_entity: "Thermal",
    field: "thermal_id",
};
const BOUNDARY_PLANT_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "boundary_conditions.json",
    target_entity: "hydro",
    field: "hydro_id",
};
const BOUNDARY_PLANT_THERMAL: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "boundary_conditions.json",
    target_entity: "thermal",
    field: "thermal_id",
};
const HYDRO_BOUNDS_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/hydro_bounds.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const HYDRO_UNIT_GROUP_BOUNDS_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/hydro_unit_group_bounds.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const LINE_BOUNDS_ROW_LINE: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/line_bounds.parquet",
    target_entity: "Line",
    field: "line_id",
};
const PUMPING_BOUNDS_ROW_PUMPING: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/pumping_bounds.parquet",
    target_entity: "PumpingStation",
    field: "station_id",
};
const CONTRACT_BOUNDS_ROW_CONTRACT: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/contract_bounds.parquet",
    target_entity: "EnergyContract",
    field: "contract_id",
};
const GENERIC_CONSTRAINT_BOUNDS_ROW_CONSTRAINT: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/generic_constraint_bounds.parquet",
    target_entity: "GenericConstraint",
    field: "constraint_id",
};
const BUS_PENALTY_OVERRIDE_ROW_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/penalty_overrides_bus.parquet",
    target_entity: "Bus",
    field: "bus_id",
};
const BUS_DEFICIT_OVERRIDE_ROW_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/penalty_overrides_bus_deficit.parquet",
    target_entity: "Bus",
    field: "bus_id",
};
const LINE_PENALTY_OVERRIDE_ROW_LINE: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/penalty_overrides_line.parquet",
    target_entity: "Line",
    field: "line_id",
};
const HYDRO_PENALTY_OVERRIDE_ROW_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/penalty_overrides_hydro.parquet",
    target_entity: "Hydro",
    field: "hydro_id",
};
const NCS_PENALTY_OVERRIDE_ROW_NCS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/penalty_overrides_ncs.parquet",
    target_entity: "NonControllableSource",
    field: "source_id",
};
const LOAD_FACTOR_ENTRY_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/load_factors.json",
    target_entity: "Bus",
    field: "bus_id",
};
const LOAD_FACTOR_ENTRY_STAGE: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/load_factors.json",
    target_entity: "Stage",
    field: "stage_id",
};
const NCS_BOUNDS_ROW_NCS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "constraints/ncs_bounds.parquet",
    target_entity: "NonControllableSource",
    field: "ncs_id",
};
const NCS_FACTOR_ENTRY_NCS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "scenarios/non_controllable_factors.json",
    target_entity: "NonControllableSource",
    field: "ncs_id",
};

const LINE_SOURCE_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/lines.json",
    target_entity: "Bus",
    field: "source_bus_id",
};
const LINE_TARGET_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/lines.json",
    target_entity: "Bus",
    field: "target_bus_id",
};
const HYDRO_DOWNSTREAM_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydros.json",
    target_entity: "Hydro",
    field: "downstream_id",
};
const HYDRO_DIVERSION_DOWNSTREAM_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydros.json",
    target_entity: "Hydro",
    field: "diversion.downstream_id",
};
const HYDRO_TAILRACE_OUTFLOW_INFLUENCE: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydros.json",
    target_entity: "Hydro",
    field: "tailrace_flow.outflow_influences.hydro_id",
};
const HYDRO_TAILRACE_INCREMENTAL_INFLOW_INFLUENCE: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydros.json",
    target_entity: "Hydro",
    field: "tailrace_flow.incremental_inflow_influences.hydro_id",
};
const HYDRO_UNIT_GROUP_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/hydros.json",
    target_entity: "Bus",
    field: "bus_id",
};
const THERMAL_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/thermals.json",
    target_entity: "Bus",
    field: "bus_id",
};
const NCS_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/non_controllable_sources.json",
    target_entity: "Bus",
    field: "bus_id",
};
const PUMPING_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/pumping_stations.json",
    target_entity: "Bus",
    field: "bus_id",
};
const PUMPING_SOURCE_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/pumping_stations.json",
    target_entity: "Hydro",
    field: "source_hydro_id",
};
const PUMPING_DESTINATION_HYDRO: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/pumping_stations.json",
    target_entity: "Hydro",
    field: "destination_hydro_id",
};
const CONTRACT_BUS: DanglingRefDescriptor = DanglingRefDescriptor {
    file: "system/energy_contracts.json",
    target_entity: "Bus",
    field: "bus_id",
};

// ── Per-entity-group helper functions ─────────────────────────────────────────

/// Line -> bus references (`source_bus_id`, `target_bus_id`).
fn check_line_references(data: &ParsedData, ctx: &mut ValidationContext, bus_ids: &HashSet<i32>) {
    for line in &data.lines {
        let location = EntityLocator::Entity {
            entity_type: "Line",
            id: line.id.0,
        };

        if !bus_ids.contains(&line.source_bus_id.0) {
            emit_dangling_ref_at(&LINE_SOURCE_BUS, &location, line.source_bus_id.0, ctx);
        }

        if !bus_ids.contains(&line.target_bus_id.0) {
            emit_dangling_ref_at(&LINE_TARGET_BUS, &location, line.target_bus_id.0, ctx);
        }
    }
}

/// Hydro -> downstream hydro, diversion, and unit group bus references.
fn check_hydro_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
    hydro_ids: &HashSet<i32>,
) {
    for hydro in &data.hydros {
        let location = EntityLocator::Labelled {
            label: hydro.label(),
        };

        if let Some(downstream_id) = hydro.downstream_id
            && !hydro_ids.contains(&downstream_id.0)
        {
            emit_dangling_ref_at(&HYDRO_DOWNSTREAM_HYDRO, &location, downstream_id.0, ctx);
        }

        if let Some(ref diversion) = hydro.diversion
            && !hydro_ids.contains(&diversion.downstream_id.0)
        {
            emit_dangling_ref_at(
                &HYDRO_DIVERSION_DOWNSTREAM_HYDRO,
                &location,
                diversion.downstream_id.0,
                ctx,
            );
        }

        for influence in &hydro.tailrace_flow.outflow_influences {
            if !hydro_ids.contains(&influence.hydro_id.0) {
                emit_dangling_ref_at(
                    &HYDRO_TAILRACE_OUTFLOW_INFLUENCE,
                    &location,
                    influence.hydro_id.0,
                    ctx,
                );
            }
        }

        for influence in &hydro.tailrace_flow.incremental_inflow_influences {
            if !hydro_ids.contains(&influence.hydro_id.0) {
                emit_dangling_ref_at(
                    &HYDRO_TAILRACE_INCREMENTAL_INFLOW_INFLUENCE,
                    &location,
                    influence.hydro_id.0,
                    ctx,
                );
            }
        }

        for group in &hydro.unit_groups {
            if !bus_ids.contains(&group.bus_id.0) {
                let group_location = EntityLocator::UnitGroup {
                    hydro: hydro.label(),
                    unit_group_id: group.id.0,
                };
                emit_dangling_ref_at(&HYDRO_UNIT_GROUP_BUS, &group_location, group.bus_id.0, ctx);
            }
        }
    }
}

/// Thermal -> bus reference.
fn check_thermal_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
) {
    for thermal in &data.thermals {
        let location = EntityLocator::Labelled {
            label: thermal.label(),
        };

        if !bus_ids.contains(&thermal.bus_id.0) {
            emit_dangling_ref_at(&THERMAL_BUS, &location, thermal.bus_id.0, ctx);
        }
    }
}

/// NCS -> bus reference and NCS model references.
fn check_ncs_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
    ncs_ids: &HashSet<i32>,
) {
    for ncs in &data.non_controllable_sources {
        let location = EntityLocator::Entity {
            entity_type: "NonControllableSource",
            id: ncs.id.0,
        };

        if !bus_ids.contains(&ncs.bus_id.0) {
            emit_dangling_ref_at(&NCS_BUS, &location, ncs.bus_id.0, ctx);
        }
    }

    for (i, model) in data.ncs_models.iter().enumerate() {
        if !ncs_ids.contains(&model.ncs_id.0) {
            emit_dangling_ref(&NCS_MODEL_NCS, "NcsModel", i, model.ncs_id.0, ctx);
        }
    }
}

/// `PumpingStation` -> bus and hydro references.
fn check_pumping_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
    hydro_ids: &HashSet<i32>,
) {
    for station in &data.pumping_stations {
        let location = EntityLocator::Entity {
            entity_type: "PumpingStation",
            id: station.id.0,
        };

        if !bus_ids.contains(&station.bus_id.0) {
            emit_dangling_ref_at(&PUMPING_BUS, &location, station.bus_id.0, ctx);
        }

        if !hydro_ids.contains(&station.source_hydro_id.0) {
            emit_dangling_ref_at(
                &PUMPING_SOURCE_HYDRO,
                &location,
                station.source_hydro_id.0,
                ctx,
            );
        }

        if !hydro_ids.contains(&station.destination_hydro_id.0) {
            emit_dangling_ref_at(
                &PUMPING_DESTINATION_HYDRO,
                &location,
                station.destination_hydro_id.0,
                ctx,
            );
        }
    }
}

/// `EnergyContract` -> bus reference.
fn check_contract_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
) {
    for contract in &data.energy_contracts {
        let location = EntityLocator::Entity {
            entity_type: "EnergyContract",
            id: contract.id.0,
        };

        if !bus_ids.contains(&contract.bus_id.0) {
            emit_dangling_ref_at(&CONTRACT_BUS, &location, contract.bus_id.0, ctx);
        }
    }
}

/// Extension data -> hydro references (geometry, production models, FPHA).
fn check_extension_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    hydro_ids: &HashSet<i32>,
) {
    for (i, row) in data.hydro_geometry.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &HYDRO_GEOMETRY_ROW_HYDRO,
                "HydroGeometryRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, model) in data.production_models.iter().enumerate() {
        if !hydro_ids.contains(&model.hydro_id.0) {
            emit_dangling_ref(
                &PRODUCTION_MODEL_CONFIG_HYDRO,
                "ProductionModelConfig",
                i,
                model.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.fpha_hyperplanes.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &FPHA_HYPERPLANE_ROW_HYDRO,
                "FphaHyperplaneRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }
}

/// Scenario data references.
// Rationale: the scenario data sources are checked in one error-accumulating pass;
// splitting would force multiple passes over `ParsedData` or thread sub-results between
// helpers, obscuring that all checks share one accumulator and one return point.
#[allow(clippy::too_many_lines)]
fn check_scenario_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
    hydro_ids: &HashSet<i32>,
    ncs_ids: &HashSet<i32>,
) {
    for (i, row) in data.inflow_seasonal_stats.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &INFLOW_SEASONAL_STATS_ROW_HYDRO,
                "InflowSeasonalStatsRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.inflow_ar_coefficients.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &INFLOW_AR_COEFFICIENT_ROW_HYDRO,
                "InflowArCoefficientRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.inflow_annual_components.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &INFLOW_ANNUAL_COMPONENT_ROW_HYDRO,
                "InflowAnnualComponentRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.inflow_history.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &INFLOW_HISTORY_ROW_HYDRO,
                "InflowHistoryRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.load_seasonal_stats.iter().enumerate() {
        if !bus_ids.contains(&row.bus_id.0) {
            emit_dangling_ref(
                &LOAD_SEASONAL_STATS_ROW_BUS,
                "LoadSeasonalStatsRow",
                i,
                row.bus_id.0,
                ctx,
            );
        }
    }

    if let Some(ref correlation) = data.correlation {
        for profile in correlation.profiles.values() {
            for group in &profile.groups {
                for entity in &group.entities {
                    let (valid, type_label, registry_label) = match entity.entity_type.as_str() {
                        "inflow" => (hydro_ids.contains(&entity.id.0), "inflow", "Hydro"),
                        "load" => (bus_ids.contains(&entity.id.0), "load", "Bus"),
                        "ncs" => (
                            ncs_ids.contains(&entity.id.0),
                            "ncs",
                            "NonControllableSource",
                        ),
                        other => {
                            ctx.record_at(
                                "scenarios/correlation.json",
                                EntityLocator::CorrelationEntity {
                                    entity_type: other.to_owned(),
                                    id: entity.id.0,
                                },
                                ReferentialDiagnostic::UnknownCorrelationEntityType {
                                    entity_type: other.to_owned(),
                                },
                            );
                            continue;
                        }
                    };
                    if !valid {
                        let location = EntityLocator::CorrelationEntity {
                            entity_type: type_label.to_owned(),
                            id: entity.id.0,
                        };
                        let descriptor = DanglingRefDescriptor {
                            file: "scenarios/correlation.json",
                            target_entity: registry_label,
                            field: "id",
                        };
                        emit_dangling_ref_at(&descriptor, &location, entity.id.0, ctx);
                    }
                }
            }
        }
    }

    for (i, row) in data.external_scenarios.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &EXTERNAL_SCENARIO_ROW_HYDRO,
                "ExternalScenarioRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.external_load_scenarios.iter().enumerate() {
        if !bus_ids.contains(&row.bus_id.0) {
            emit_dangling_ref(
                &EXTERNAL_LOAD_ROW_BUS,
                "ExternalLoadRow",
                i,
                row.bus_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.external_ncs_scenarios.iter().enumerate() {
        if !ncs_ids.contains(&row.ncs_id.0) {
            emit_dangling_ref(
                &EXTERNAL_NCS_ROW_NCS,
                "ExternalNcsRow",
                i,
                row.ncs_id.0,
                ctx,
            );
        }
    }
}

/// Bounds rows -> entity references.
fn check_bounds_references(data: &ParsedData, ctx: &mut ValidationContext, ids: &LookupSets) {
    for (i, row) in data.thermal_bounds.iter().enumerate() {
        if !ids.thermal.contains(&row.thermal_id.0) {
            emit_dangling_ref(
                &THERMAL_BOUNDS_ROW_THERMAL,
                "ThermalBoundsRow",
                i,
                row.thermal_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.hydro_bounds.iter().enumerate() {
        if !ids.hydro.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &HYDRO_BOUNDS_ROW_HYDRO,
                "HydroBoundsRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.hydro_unit_group_bounds.iter().enumerate() {
        // An unknown hydro_id makes the group check unanswerable, so it is an
        // else-if, not two independent ifs — one finding per row, never both.
        if !ids.hydro.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &HYDRO_UNIT_GROUP_BOUNDS_ROW_HYDRO,
                "HydroUnitGroupBoundsRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        } else if !ids
            .hydro_unit_group
            .get(&row.hydro_id.0)
            .is_some_and(|groups| groups.contains(&row.hydro_unit_group_id.0))
        {
            ctx.record(
                "constraints/hydro_unit_group_bounds.parquet",
                Some(format!("HydroUnitGroupBoundsRow[{i}]")),
                ReferentialDiagnostic::UndeclaredUnitGroup {
                    row: i,
                    unit_group_id: row.hydro_unit_group_id.0,
                    hydro: hydro_label(&data.hydros, row.hydro_id),
                },
            );
        }
    }

    for (i, row) in data.line_bounds.iter().enumerate() {
        if !ids.line.contains(&row.line_id.0) {
            emit_dangling_ref(
                &LINE_BOUNDS_ROW_LINE,
                "LineBoundsRow",
                i,
                row.line_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.pumping_bounds.iter().enumerate() {
        if !ids.pumping.contains(&row.station_id.0) {
            emit_dangling_ref(
                &PUMPING_BOUNDS_ROW_PUMPING,
                "PumpingBoundsRow",
                i,
                row.station_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.contract_bounds.iter().enumerate() {
        if !ids.contract.contains(&row.contract_id.0) {
            emit_dangling_ref(
                &CONTRACT_BOUNDS_ROW_CONTRACT,
                "ContractBoundsRow",
                i,
                row.contract_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.generic_constraint_bounds.iter().enumerate() {
        if !ids.generic_constraint.contains(&row.constraint_id) {
            emit_dangling_ref(
                &GENERIC_CONSTRAINT_BOUNDS_ROW_CONSTRAINT,
                "GenericConstraintBoundsRow",
                i,
                row.constraint_id,
                ctx,
            );
        }
    }
}

/// `boundary_conditions.json` plant ids -> entity references.
fn check_boundary_plant_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    ids: &LookupSets,
) {
    if data.boundary_format != BoundaryFormat::Current {
        return;
    }
    let conditions = &data.initial_conditions;

    let undeclared_hydros: BTreeSet<i32> = conditions
        .storage
        .iter()
        .chain(&conditions.filling_storage)
        .map(|seed| seed.hydro_id.0)
        .chain(conditions.recent_observations.iter().map(|w| w.hydro_id.0))
        .chain(conditions.past_defluences.iter().map(|w| w.hydro_id.0))
        .filter(|id| !ids.hydro.contains(id))
        .collect();
    for id in undeclared_hydros {
        emit_dangling_ref_at(
            &BOUNDARY_PLANT_HYDRO,
            &EntityLocator::BoundaryPlant {
                collection: "hydros",
                key: "hydro_id",
                id,
            },
            id,
            ctx,
        );
    }

    let undeclared_thermals: BTreeSet<i32> = data
        .post_study_stages
        .iter()
        .flat_map(|stages| &stages.thermal_bounds)
        .map(|bound| bound.thermal_id.0)
        .filter(|id| !ids.thermal.contains(id))
        .filter(|id| {
            !conditions
                .past_anticipated_commitments
                .iter()
                .any(|window| window.thermal_id.0 == *id)
        })
        .collect();
    for id in undeclared_thermals {
        emit_dangling_ref_at(
            &BOUNDARY_PLANT_THERMAL,
            &EntityLocator::BoundaryPlant {
                collection: "thermals",
                key: "thermal_id",
                id,
            },
            id,
            ctx,
        );
    }
}

/// Penalty override rows -> entity references.
fn check_penalty_override_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
    hydro_ids: &HashSet<i32>,
    line_ids: &HashSet<i32>,
    ncs_ids: &HashSet<i32>,
) {
    for (i, row) in data.penalty_overrides_bus.iter().enumerate() {
        if !bus_ids.contains(&row.bus_id.0) {
            emit_dangling_ref(
                &BUS_PENALTY_OVERRIDE_ROW_BUS,
                "BusPenaltyOverrideRow",
                i,
                row.bus_id.0,
                ctx,
            );
        }
    }

    // One finding per bus, at its first row: deduplicating against the previous
    // row relies on `parse_penalty_overrides_bus_deficit` sorting rows by bus.
    let mut previous_bus: Option<i32> = None;
    for (i, row) in data.penalty_overrides_bus_deficit.iter().enumerate() {
        let bus = row.bus_id.0;
        if previous_bus == Some(bus) {
            continue;
        }
        previous_bus = Some(bus);
        if !bus_ids.contains(&bus) {
            emit_dangling_ref(
                &BUS_DEFICIT_OVERRIDE_ROW_BUS,
                "BusDeficitOverrideRow",
                i,
                bus,
                ctx,
            );
        }
    }

    for (i, row) in data.penalty_overrides_line.iter().enumerate() {
        if !line_ids.contains(&row.line_id.0) {
            emit_dangling_ref(
                &LINE_PENALTY_OVERRIDE_ROW_LINE,
                "LinePenaltyOverrideRow",
                i,
                row.line_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.penalty_overrides_hydro.iter().enumerate() {
        if !hydro_ids.contains(&row.hydro_id.0) {
            emit_dangling_ref(
                &HYDRO_PENALTY_OVERRIDE_ROW_HYDRO,
                "HydroPenaltyOverrideRow",
                i,
                row.hydro_id.0,
                ctx,
            );
        }
    }

    for (i, row) in data.penalty_overrides_ncs.iter().enumerate() {
        if !ncs_ids.contains(&row.source_id.0) {
            emit_dangling_ref(
                &NCS_PENALTY_OVERRIDE_ROW_NCS,
                "NcsPenaltyOverrideRow",
                i,
                row.source_id.0,
                ctx,
            );
        }
    }
}

/// Study stage IDs; the negative-id pre-study stages are excluded.
fn collect_study_stage_ids(data: &ParsedData) -> HashSet<i32> {
    data.stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| s.id)
        .collect()
}

/// `LoadFactorEntry` -> bus and stage references.
fn check_load_factor_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    bus_ids: &HashSet<i32>,
) {
    let study_stage_ids = collect_study_stage_ids(data);

    for (i, entry) in data.load_factors.iter().enumerate() {
        if !bus_ids.contains(&entry.bus_id.0) {
            emit_dangling_ref(
                &LOAD_FACTOR_ENTRY_BUS,
                "LoadFactorEntry",
                i,
                entry.bus_id.0,
                ctx,
            );
        }

        if !study_stage_ids.contains(&entry.stage_id) {
            emit_dangling_ref(
                &LOAD_FACTOR_ENTRY_STAGE,
                "LoadFactorEntry",
                i,
                entry.stage_id,
                ctx,
            );
        }
    }
}

/// `GenericConstraint` expression entity ID existence.
///
/// A dangling reference is an `ErrorKind::InvalidReference` error for every
/// modeled entity type. `Contract` is the sole remaining stub (data-complete but
/// contributing no LP variables), so a dangling `Contract` reference is downgraded
/// to an `ErrorKind::UnusedEntity` warning, not an error.
fn check_generic_constraint_expression_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    ids: &LookupSets,
) {
    let file = "constraints/generic_constraints.json";
    for constraint in &data.generic_constraints {
        for (term_idx, term) in constraint.expression.terms.iter().enumerate() {
            let Some(fault) = validate_variable_ref_entity(&term.variable, ids) else {
                continue;
            };
            let location = EntityLocator::ConstraintTerm {
                constraint_id: constraint.id.0,
                term_index: term_idx,
            };
            match fault {
                TermFault::Undeclared(entity, id) => {
                    emit_undeclared_term_entity(ctx, file, location, entity, id);
                }
                TermFault::BusWithoutUnitGroup { hydro_id, bus_id } => ctx.record_at(
                    file,
                    location,
                    ReferentialDiagnostic::BusWithoutUnitGroup {
                        constraint_id: constraint.id.0,
                        term_index: term_idx,
                        bus: bus_label(&data.buses, EntityId(bus_id)),
                        hydro: hydro_label(&data.hydros, EntityId(hydro_id)),
                    },
                ),
                TermFault::UndeclaredContract(contract_id) => ctx.record_at(
                    file,
                    location,
                    ReferentialDiagnostic::UndeclaredStubContract {
                        constraint_id: constraint.id.0,
                        term_index: term_idx,
                        contract_id,
                    },
                ),
            }
        }
    }
}

/// Entity existence of the bus loads and plant capacities the generic constraints read as data.
///
/// Each undeclared entity is one error per constraint that reads it, prefixed with the
/// constraint, in constraint and then entity and id order. An entity only a named expression no
/// constraint references reads is one error on the file.
fn check_generic_scenario_references(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    ids: &LookupSets,
) {
    let scenario = &data.generic_scenario;
    let bus_reads = scenario
        .data_atoms
        .iter()
        .map(|&(param, DataAtom::BusLoadValue { bus_id, .. })| (param, bus_id.0))
        .filter(|(_, id)| !ids.bus.contains(id))
        .map(|(param, id)| (param, ("Bus", id, DataReadKind::BusLoadValue)));
    let capacity_reads = scenario
        .availability_atoms
        .iter()
        .map(|&(param, atom)| (param, atom.hydro_id.0))
        .filter(|(_, id)| !ids.hydro.contains(id))
        .map(|(param, id)| (param, ("Hydro", id, DataReadKind::HydroAvailability)));
    let undeclared: BTreeMap<EntityId, (&str, i32, DataReadKind)> =
        bus_reads.chain(capacity_reads).collect();
    let mut unread: BTreeSet<(&str, i32, DataReadKind)> = undeclared.values().copied().collect();
    let mut emit = |location: EntityLocator, entity: &'static str, id: i32| {
        emit_undeclared_term_entity(
            ctx,
            "constraints/generic_constraints.json",
            location,
            entity,
            id,
        );
    };
    for constraint in &data.generic_constraints {
        let reads: BTreeSet<(&str, i32, DataReadKind)> = generic_reads(constraint, scenario)
            .iter()
            .filter_map(|param| undeclared.get(param).copied())
            .collect();
        for (entity, id, kind) in reads {
            unread.remove(&(entity, id, kind));
            let location = EntityLocator::DataRead {
                constraint_id: Some(constraint.id.0),
                kind,
                id,
            };
            emit(location, entity, id);
        }
    }
    for (entity, id, kind) in unread {
        let location = EntityLocator::DataRead {
            constraint_id: None,
            kind,
            id,
        };
        emit(location, entity, id);
    }
}

/// The parameter ids `constraint` reads: its coefficients and bounds, its condition and endpoint
/// shift in `scenario`, and the selectors these reach.
fn generic_reads(constraint: &GenericConstraint, scenario: &ScenarioLayer) -> BTreeSet<EntityId> {
    let entry = scenario
        .constraints
        .iter()
        .find(|entry| entry.constraint_id == constraint.id);
    let mut programs = Vec::new();
    if let Some(condition) = entry.and_then(|entry| entry.active_when.as_ref()) {
        condition.operands(&mut programs);
    }
    programs.extend(entry.and_then(|entry| entry.endpoint_shift.as_ref()));
    let mut pending: Vec<EntityId> = constraint
        .parameter_ids()
        .chain(programs.iter().flat_map(|program| program.params()))
        .collect();
    let mut read = BTreeSet::new();
    while let Some(param) = pending.pop() {
        if !read.insert(param) {
            continue;
        }
        if let Some((_, selector)) = scenario.selectors.iter().find(|(id, _)| *id == param) {
            let mut programs = vec![&selector.then, &selector.else_];
            selector.cond.operands(&mut programs);
            pending.extend(programs.iter().flat_map(|program| program.params()));
        }
    }
    read
}

/// A generic-constraint endpoint's fold, resolved to one scalar only when it is static:
/// `literal` alone with no bound program, or `literal.unwrap_or(0.0) + v` when the program
/// is the literal `v` (exact: a program that reads no parameter folds to one literal). A
/// parameter-reading program makes the endpoint stage-varying — `None` here, deferring its
/// value (and any inversion against the other endpoint) to the LP builder's `fold_endpoint`.
fn static_fold(literal: Option<f64>, bound: Option<&ScalarExpr>) -> Option<f64> {
    match bound {
        None => literal,
        Some(bound) => bound.as_literal().map(|v| literal.unwrap_or(0.0) + v),
    }
}

/// `GenericConstraintBoundsRow` per-row endpoint-interval checks: at least one
/// endpoint present, and same-row static-fold inversion. `block_id` range and
/// duplicate-key detection are owned by the Layer 5a bound-override family
/// (`validation::semantic::block_bounds`), alongside the other six families.
fn check_generic_constraint_bounds_validity(data: &ParsedData, ctx: &mut ValidationContext) {
    // Which affine remainder (if any) each constraint assigns to each endpoint,
    // keyed by constraint id. A parquet numeric endpoint and an affine remainder
    // on the same endpoint compose (`base + R`, `fold_endpoint` in the LP
    // builder) rather than conflict — any remainder shape, constant-only or
    // `@param`-bearing, is a legal fold.
    let constraint_affines: HashMap<i32, (Option<&ScalarExpr>, Option<&ScalarExpr>)> = data
        .generic_constraints
        .iter()
        .map(|gc| (gc.id.0, (gc.bound_lower.as_ref(), gc.bound_upper.as_ref())))
        .collect();

    // The interval IS the constraint: shape derives from which endpoints a row
    // carries — a numeric column here or an affine remainder on the constraint.
    // A dangling `constraint_id` is reported separately by `check_bounds_references`.
    for (i, row) in data.generic_constraint_bounds.iter().enumerate() {
        let (lower_affine, upper_affine) = constraint_affines
            .get(&row.constraint_id)
            .copied()
            .unwrap_or((None, None));

        if row.bound_lower.is_none()
            && row.bound_upper.is_none()
            && lower_affine.is_none()
            && upper_affine.is_none()
        {
            ctx.record(
                "constraints/generic_constraint_bounds.parquet",
                Some(format!("GenericConstraintBoundsRow[{i}]")),
                ReferentialDiagnostic::GenericBoundsWithoutEndpoint {
                    row: i,
                    constraint_id: row.constraint_id,
                },
            );
        }

        // Only a same-row STATIC fold is checked here (an affine remainder with
        // no `@param` terms resolves to one scalar regardless of stage/block); a
        // `@param`-bearing remainder makes the endpoint stage-varying, so its
        // inversion is left to LP infeasibility rather than a combinatorial
        // pre-solve check — matching how a cross-source bound is validated only
        // for its same-row static interval elsewhere in this module.
        let static_lower = static_fold(row.bound_lower, lower_affine);
        let static_upper = static_fold(row.bound_upper, upper_affine);
        if let (Some(bound_lower), Some(bound_upper)) = (static_lower, static_upper)
            && bound_upper < bound_lower
        {
            ctx.record(
                "constraints/generic_constraint_bounds.parquet",
                Some(format!("GenericConstraintBoundsRow[{i}]")),
                ReferentialDiagnostic::GenericBoundsInverted {
                    row: i,
                    constraint_id: row.constraint_id,
                    bound_upper,
                    bound_lower,
                },
            );
        }
    }

    // The parquet is the activation grid: a symbolic bound supplies a value, but the
    // constraint's applicable (stage, block) cells still come from its parquet rows.
    // A reference with no rows would apply to nothing and be silently inert.
    let constraints_with_rows: HashSet<i32> = data
        .generic_constraint_bounds
        .iter()
        .map(|row| row.constraint_id)
        .collect();
    for gc in &data.generic_constraints {
        if (gc.bound_lower.is_some() || gc.bound_upper.is_some())
            && !constraints_with_rows.contains(&gc.id.0)
        {
            ctx.record_at(
                "constraints/generic_constraints.json",
                EntityLocator::Entity {
                    entity_type: "GenericConstraint",
                    id: gc.id.0,
                },
                ReferentialDiagnostic::GenericBoundReferenceWithoutRows {
                    constraint_id: gc.id.0,
                },
            );
        }
    }
}

/// NCS bounds and NCS factor entry checks: dangling `ncs_id`/`stage_id`
/// references only. `available_generation_mw`/`factor` sign is a parse-layer
/// contract (`constraints/ncs_bounds.rs`'s and
/// `scenarios/non_controllable_factors.rs`'s parsers reject a negative value
/// with `LoadError::SchemaError` before this layer runs), not re-checked here.
fn check_ncs_bounds_and_factors(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    ncs_ids: &HashSet<i32>,
) {
    let study_stage_ids = collect_study_stage_ids(data);

    for (i, row) in data.ncs_bounds.iter().enumerate() {
        if !ncs_ids.contains(&row.ncs_id.0) {
            emit_dangling_ref(&NCS_BOUNDS_ROW_NCS, "NcsBoundsRow", i, row.ncs_id.0, ctx);
        }
        if !study_stage_ids.contains(&row.stage_id) {
            ctx.record(
                "constraints/ncs_bounds.parquet",
                Some(format!("NcsBoundsRow[{i}]")),
                ReferentialDiagnostic::NcsBoundsInvalidStage {
                    row: i,
                    stage_id: row.stage_id,
                },
            );
        }
    }

    for (i, entry) in data.non_controllable_factors.iter().enumerate() {
        if !ncs_ids.contains(&entry.ncs_id.0) {
            emit_dangling_ref(
                &NCS_FACTOR_ENTRY_NCS,
                "NcsFactorEntry",
                i,
                entry.ncs_id.0,
                ctx,
            );
        }
        if !study_stage_ids.contains(&entry.stage_id) {
            ctx.record(
                "scenarios/non_controllable_factors.json",
                Some(format!("NcsFactorEntry[{i}]")),
                ReferentialDiagnostic::NcsFactorInvalidStage {
                    row: i,
                    stage_id: entry.stage_id,
                },
            );
        }
    }
}

fn emit_undeclared_term_entity(
    ctx: &mut ValidationContext,
    file: &'static str,
    location: EntityLocator,
    entity: &'static str,
    id: i32,
) {
    ctx.record_at(
        file,
        location.clone(),
        ReferentialDiagnostic::UndeclaredTermEntity {
            location,
            entity,
            id,
        },
    );
}

/// A reference of a term to an entity the case does not declare.
enum TermFault {
    /// The entity, as a diagnostic names it, and its id.
    Undeclared(&'static str, i32),
    /// A `bus` selector naming a bus on which the plant has no unit group.
    BusWithoutUnitGroup { hydro_id: i32, bus_id: i32 },
    /// A contract, which generic constraints report as a stub rather than an error.
    UndeclaredContract(i32),
}

/// The reference of `var` to an entity the case does not declare, if any. A plant the case does
/// not declare is the only fault of a term that also selects a bus of it.
fn validate_variable_ref_entity(
    var: &novomodelo_core::VariableRef,
    ids: &LookupSets,
) -> Option<TermFault> {
    use novomodelo_core::VariableRef;

    let undeclared = |declared: &HashSet<i32>, entity: &'static str, id: EntityId| {
        (!declared.contains(&id.0)).then_some(TermFault::Undeclared(entity, id.0))
    };
    match *var {
        VariableRef::HydroStorage { hydro_id, .. }
        | VariableRef::HydroEvaporation { hydro_id, .. }
        | VariableRef::HydroWithdrawal { hydro_id, .. }
        | VariableRef::HydroSpillage { hydro_id, .. }
        | VariableRef::HydroDiversion { hydro_id, .. }
        | VariableRef::HydroOutflow { hydro_id, .. }
        | VariableRef::HydroInflow { hydro_id, .. }
        | VariableRef::HydroStorageInitial { hydro_id, .. }
        | VariableRef::HydroStorageFinal { hydro_id, .. }
        | VariableRef::HydroUsefulVolumeInitial { hydro_id, .. }
        | VariableRef::HydroUsefulVolumeFinal { hydro_id, .. }
        | VariableRef::HydroOutflowVolume { hydro_id, .. }
        | VariableRef::HydroDiversionVolume { hydro_id, .. } => {
            undeclared(&ids.hydro, "Hydro", hydro_id)
        }
        VariableRef::HydroTurbined {
            hydro_id, bus_id, ..
        }
        | VariableRef::HydroGeneration {
            hydro_id, bus_id, ..
        } => undeclared(&ids.hydro, "Hydro", hydro_id).or_else(|| {
            let bus_id = bus_id?;
            (!ids
                .hydro_group_bus
                .get(&hydro_id.0)
                .is_some_and(|buses| buses.contains(&bus_id.0)))
            .then_some(TermFault::BusWithoutUnitGroup {
                hydro_id: hydro_id.0,
                bus_id: bus_id.0,
            })
        }),
        VariableRef::ThermalGeneration { thermal_id, .. }
        | VariableRef::AnticipatedDecision { thermal_id, .. } => {
            undeclared(&ids.thermal, "Thermal", thermal_id)
        }
        VariableRef::LineDirect { line_id, .. }
        | VariableRef::LineReverse { line_id, .. }
        | VariableRef::LineExchange { line_id, .. } => undeclared(&ids.line, "Line", line_id),
        VariableRef::BusDeficit { bus_id, .. } | VariableRef::BusExcess { bus_id, .. } => {
            undeclared(&ids.bus, "Bus", bus_id)
        }
        VariableRef::PumpingFlow { station_id, .. }
        | VariableRef::PumpingPower { station_id, .. }
        | VariableRef::PumpingVolume { station_id, .. } => {
            undeclared(&ids.pumping, "PumpingStation", station_id)
        }
        VariableRef::ContractImport { contract_id, .. }
        | VariableRef::ContractExport { contract_id, .. } => {
            (!ids.contract.contains(&contract_id.0))
                .then_some(TermFault::UndeclaredContract(contract_id.0))
        }
        VariableRef::NonControllableGeneration { source_id, .. }
        | VariableRef::NonControllableCurtailment { source_id, .. } => {
            undeclared(&ids.ncs, "NonControllableSource", source_id)
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown
)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use novomodelo_core::{
        AnticipatedCommitmentHistory, EntityId, HydroPastDefluence, HydroStorage, PostStudyStages,
        PostStudyThermalBound, RecentObservation, TailraceFlow, TailraceFlowInfluence,
        WaterBucketStages,
        entities::{DiversionChannel, Line, NonControllableSource, PumpingStation},
        scenario::{CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile},
    };
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    use crate::{
        constraints::{
            BusPenaltyOverrideRow, GenericConstraintBoundsRow, HydroBoundsRow,
            HydroUnitGroupBoundsRow, LineBoundsRow, NcsBoundsRow, NcsPenaltyOverrideRow,
            ScenarioLayer, ThermalBoundsRow, scenario::AvailabilityAtom,
        },
        extensions::HydroGeometryRow,
        legacy::post_study_stages::PostStudyFormat,
        scenarios::{
            BlockFactor, InflowSeasonalStatsRow, LoadFactorEntry, LoadSeasonalStatsRow,
            NcsFactorEntry,
        },
        test_support::{
            make_bus_with_deficit, make_data, make_hydro, make_minimal_case, make_pumping_station,
            make_stages, make_thermal, make_unit_group,
        },
        validation::{
            ErrorKind,
            schema::{ParsedData, validate_schema},
            structural::validate_structure,
        },
    };

    /// Parse the case directory at `dir` and return `ParsedData`.
    /// Panics if validation fails — all test cases start from valid data.
    fn parse_case(dir: &TempDir) -> ParsedData {
        let mut ctx = ValidationContext::new();
        let manifest = validate_structure(dir.path(), &mut ctx);
        assert!(
            !ctx.has_errors(),
            "structural validation failed: {:?}",
            ctx.errors()
        );
        let data = validate_schema(dir.path(), &manifest, &mut ctx)
            .expect("schema validation should succeed for valid case");
        assert!(
            !ctx.has_errors(),
            "schema validation failed: {:?}",
            ctx.errors()
        );
        data
    }

    fn make_line(id: i32, source_bus: i32, target_bus: i32) -> Line {
        let mut line = crate::test_support::make_line(id, source_bus, target_bus);
        line.name = format!("Line_{id}");
        line
    }

    fn make_ncs(id: i32, bus_id: i32) -> NonControllableSource {
        let mut ncs = crate::test_support::make_ncs(id, bus_id);
        ncs.name = format!("Ncs_{id}");
        ncs.max_generation_mw = 50.0;
        ncs.curtailment_cost = 1.0;
        ncs
    }

    fn make_pumping(id: i32, bus_id: i32, src_hydro: i32, dst_hydro: i32) -> PumpingStation {
        let mut station = make_pumping_station(id, bus_id, src_hydro, dst_hydro);
        station.name = format!("Pump_{id}");
        station
    }

    /// Given a `ParsedData` where all entity cross-references are valid,
    /// `validate_referential_integrity` adds no errors to `ctx`.
    #[test]
    fn test_all_valid_references_no_errors() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let data = parse_case(&dir);
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "expected no errors for valid data, got: {:?}",
            ctx.errors()
        );
    }

    /// Given a `ParsedData` where Line id=5 has `source_bus_id` referencing
    /// non-existent bus id=999, `validate_referential_integrity` adds exactly 1
    /// `InvalidReference` error mentioning `"Line 5"` and `"999"`.
    #[test]
    fn test_line_invalid_source_bus() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // bus 999 does not exist — only bus 1 was loaded
        data.lines = vec![make_line(5, 999, 1)];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors(), "expected errors for invalid line ref");
        let errors = ctx.errors();
        let inv_ref: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv_ref.len(),
            1,
            "expected exactly 1 InvalidReference error"
        );
        let msg = &inv_ref[0].message();
        assert!(
            msg.contains("Line 5"),
            "message should contain 'Line 5', got: {msg}"
        );
        assert!(
            msg.contains("999"),
            "message should contain '999', got: {msg}"
        );
    }

    /// Given a `ParsedData` where `Hydro` id=3 has `downstream_id = Some(EntityId(100))`
    /// and hydro 100 does not exist, `validate_referential_integrity` adds an
    /// `InvalidReference` error mentioning `"Hydro 3"` and `"downstream_id"`.
    #[test]
    fn test_hydro_invalid_downstream_id() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(3, None);
        hydro.name = "FURNAS".to_string();
        hydro.downstream_id = Some(EntityId::from(100)); // hydro 100 does not exist
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            ctx.has_errors(),
            "expected error for dangling downstream_id"
        );
        let errors = ctx.errors();
        let inv_ref: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert!(
            !inv_ref.is_empty(),
            "expected at least 1 InvalidReference error"
        );
        let msg = &inv_ref[0].message();
        assert!(
            msg.contains(r#"Hydro "FURNAS" (id=3)"#),
            "message should name hydro 3, got: {msg}"
        );
        assert!(
            msg.contains("downstream_id"),
            "message should contain 'downstream_id', got: {msg}"
        );
    }

    /// Given hydro 3 lists hydro 100 in `outflow_influences` and hydro 200 in
    /// `incremental_inflow_influences` and neither exists, each dangling id is
    /// reported once, naming its list.
    #[test]
    fn test_hydro_tailrace_flow_dangling_influence_ids() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(3, None);
        hydro.name = "FURNAS".to_string();
        hydro.tailrace_flow = TailraceFlow {
            outflow_influences: vec![TailraceFlowInfluence {
                hydro_id: EntityId::from(100),
                factor: 1.0,
            }],
            incremental_inflow_influences: vec![TailraceFlowInfluence {
                hydro_id: EntityId::from(200),
                factor: 1.0,
            }],
            ..TailraceFlow::default()
        };
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let errors = ctx.errors();
        let inv_ref: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv_ref.len(), 2, "got: {inv_ref:?}");
        let outflow = &inv_ref[0].message();
        assert!(
            outflow.contains(r#"Hydro "FURNAS" (id=3)"#)
                && outflow.contains("100")
                && outflow.contains("tailrace_flow.outflow_influences.hydro_id"),
            "got: {outflow}"
        );
        let incremental = &inv_ref[1].message();
        assert!(
            incremental.contains("200")
                && incremental.contains("tailrace_flow.incremental_inflow_influences.hydro_id"),
            "got: {incremental}"
        );
    }

    /// Given hydros 3 and 4 list each other in both influence lists and hydro 3
    /// also lists itself in `incremental_inflow_influences`, no reference is
    /// dangling.
    #[test]
    fn test_hydro_tailrace_flow_declared_influence_ids_pass() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let influence = |id: i32| TailraceFlowInfluence {
            hydro_id: EntityId::from(id),
            factor: 1.0,
        };
        let mut hydro_3 = make_hydro(3, None);
        hydro_3.tailrace_flow = TailraceFlow {
            outflow_influences: vec![influence(4)],
            incremental_inflow_influences: vec![influence(3), influence(4)],
            ..TailraceFlow::default()
        };
        let mut hydro_4 = make_hydro(4, None);
        hydro_4.tailrace_flow = TailraceFlow {
            outflow_influences: vec![influence(3)],
            incremental_inflow_influences: vec![influence(3)],
            ..TailraceFlow::default()
        };
        data.hydros = vec![hydro_3, hydro_4];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .all(|e| e.kind() != ErrorKind::InvalidReference),
            "got: {errors:?}"
        );
    }

    /// Given a `ParsedData` with empty `pumping_stations` and `energy_contracts`,
    /// `validate_referential_integrity` produces no errors for those rules.
    #[test]
    fn test_empty_optional_collections_no_errors() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.pumping_stations = vec![];
        data.energy_contracts = vec![];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "empty optional collections should not produce errors, got: {:?}",
            ctx.errors()
        );
    }

    /// Given a `ParsedData` with 2 invalid bus references (Line, Thermal)
    /// and 1 invalid hydro reference (HydroGeometryRow), all 3 are collected.
    #[test]
    fn test_multiple_invalid_references_all_collected() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // Line with bad target_bus_id (bus 999 does not exist)
        data.lines = vec![make_line(5, 1, 999)];
        // Thermal with bad bus_id (bus 777 does not exist)
        let mut thermal = make_thermal(20, 0.0, 100.0);
        thermal.name = "T20".to_string();
        thermal.bus_id = EntityId::from(777); // bad
        thermal.cost_per_mwh = 50.0;
        data.thermals = vec![thermal];
        // HydroGeometryRow referencing non-existent hydro (888)
        data.hydro_geometry = vec![HydroGeometryRow {
            hydro_id: EntityId::from(888),
            volume_hm3: 0.0,
            area_km2: 0.0,
            height_m: 0.0,
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Thermal "T20" (id=20) references non-existent Bus 777 via field 'bus_id'"#,
        );
        assert!(
            ctx.has_errors(),
            "expected errors for multiple invalid refs"
        );
        let errors = ctx.errors();
        let inv_ref: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv_ref.len(),
            3,
            "expected exactly 3 InvalidReference errors, got {}: {:?}",
            inv_ref.len(),
            inv_ref.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
    }

    /// A hydro with no declared unit groups produces no referential error —
    /// the group-bus check has nothing to iterate.
    #[test]
    fn test_hydro_valid_bus_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.hydros = vec![make_hydro(10, None)];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    /// A hydro with a unit group on an existing bus produces no referential
    /// error: the bus check is per unit group, and `Hydro` has no bus of its own.
    #[test]
    fn test_hydro_unit_group_on_existing_bus_produces_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(10, None);
        hydro.unit_groups = vec![make_unit_group(0, 1, 0.0, 100.0, 0.0, 100.0)]; // group bus 1 exists
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    /// A hydro whose unit group's `bus_id` equals its own (also nonexistent)
    /// plant `bus_id` is rejected. Exactly one `InvalidReference` is
    /// reported and it names the unit group, not the plant.
    #[test]
    fn test_hydro_group_bus_equals_invalid_plant_bus_is_rejected() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(10, None);
        hydro.name = "FURNAS".to_string();
        hydro.unit_groups = vec![make_unit_group(0, 999, 0.0, 100.0, 0.0, 100.0)]; // group bus also 999
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(
            inv[0]
                .message()
                .contains("Hydro \"FURNAS\" (id=10) unit group 0")
        );
        assert!(!inv[0].message().contains("(id=10) references"));
        assert!(inv[0].message().contains("Bus 999"));
    }

    /// Hydro with `downstream_id = None` must not produce any error.
    #[test]
    fn test_hydro_downstream_id_none_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(10, None);
        hydro.downstream_id = None;
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "downstream_id = None should not produce errors"
        );
    }

    /// Hydro with `diversion = None` must not produce any error.
    #[test]
    fn test_hydro_diversion_none_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(10, None);
        hydro.diversion = None;
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "diversion = None should not produce errors"
        );
    }

    /// Hydro with a diversion referencing a non-existent downstream produces 1 error.
    #[test]
    fn test_hydro_diversion_invalid_downstream() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut hydro = make_hydro(10, None);
        hydro.name = "FURNAS".to_string();
        hydro.diversion = Some(DiversionChannel {
            downstream_id: EntityId::from(999), // does not exist
            max_flow_m3s: Some(100.0),
        });
        data.hydros = vec![hydro];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=10) references non-existent Hydro 999 via field 'diversion.downstream_id'"#,
        );
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("diversion.downstream_id"));
        assert!(inv[0].message().contains("999"));
    }

    /// Given a two-hydro study with buses `{0, 1}` declared, where hydro 1's
    /// unit group sits on bus 0 (valid, distinct from its own bus 1) and hydro
    /// 2's unit group sits on bus 42 (nonexistent), exactly one
    /// `InvalidReference` is emitted naming hydro 2 and its group, and hydro 1
    /// produces no finding.
    #[test]
    fn test_unit_group_on_nonexistent_bus_is_rejected() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut bus0 = make_bus_with_deficit(0, 0.0);
        bus0.name = "BUS_0".to_string();
        bus0.deficit_segments = Vec::new();
        data.buses.push(bus0);

        let mut hydro1 = make_hydro(1, None);
        hydro1.name = "FURNAS".to_string();
        // bus 0 exists, distinct from hydro1's own bus 1
        let mut group_a = make_unit_group(4, 0, 0.0, 100.0, 0.0, 100.0);
        group_a.name = "Group A".to_string();
        hydro1.unit_groups = vec![group_a];

        let mut hydro2 = make_hydro(2, None);
        hydro2.name = "ITAIPU".to_string();
        // bus 42 does not exist
        let mut group_b = make_unit_group(7, 42, 0.0, 100.0, 0.0, 100.0);
        group_b.name = "Group B".to_string();
        hydro2.unit_groups = vec![group_b];

        data.hydros = vec![hydro1, hydro2];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(
            inv[0]
                .message()
                .contains("Hydro \"ITAIPU\" (id=2) unit group 7"),
            "message should name Hydro 2 unit group 7, got: {}",
            inv[0].message()
        );
        assert!(inv[0].message().contains("Bus 42"));
        assert!(inv[0].message().contains("bus_id"));
        assert!(
            !inv.iter().any(|e| e.message().contains("FURNAS")),
            "hydro 1's valid-bus group must produce no finding, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
    }

    /// PumpingStation with valid bus and hydro references produces no error.
    #[test]
    fn test_pumping_valid_refs() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.hydros = vec![make_hydro(10, None)];
        data.pumping_stations = vec![make_pumping(1, 1, 10, 10)]; // bus 1, hydros 10,10 all exist
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(!ctx.has_errors());
    }

    /// PumpingStation referencing a non-existent source hydro produces 1 error.
    #[test]
    fn test_pumping_invalid_source_hydro() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.hydros = vec![make_hydro(10, None)];
        // source hydro 999 missing, destination hydro 10 exists
        data.pumping_stations = vec![make_pumping(1, 1, 999, 10)];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("source_hydro_id"));
        assert!(inv[0].message().contains("999"));
    }

    /// PumpingStation referencing a non-existent bus produces 1 error.
    #[test]
    fn test_pumping_invalid_bus() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.hydros = vec![make_hydro(10, None)];
        // bus 777 missing; source/destination hydro 10 exists
        data.pumping_stations = vec![make_pumping(1, 777, 10, 10)];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("bus_id"));
        assert!(inv[0].message().contains("777"));
    }

    /// PumpingStation referencing a non-existent destination hydro produces 1 error.
    #[test]
    fn test_pumping_invalid_destination_hydro() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.hydros = vec![make_hydro(10, None)];
        // source hydro 10 exists; destination hydro 999 missing
        data.pumping_stations = vec![make_pumping(1, 1, 10, 999)];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("destination_hydro_id"));
        assert!(inv[0].message().contains("999"));
    }

    /// `InflowSeasonalStatsRow` referencing non-existent hydro produces 1 error.
    #[test]
    fn test_inflow_seasonal_stats_invalid_hydro_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // hydro 999 does not exist
        data.inflow_seasonal_stats = vec![InflowSeasonalStatsRow {
            hydro_id: EntityId::from(999),
            stage_id: 0,
            mean_m3s: 100.0,
            std_m3s: 10.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
        assert!(inv[0].message().contains("hydro_id"));
    }

    /// `LoadSeasonalStatsRow` referencing non-existent bus produces 1 error.
    #[test]
    fn test_load_seasonal_stats_invalid_bus_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // bus 777 does not exist
        data.load_seasonal_stats = vec![LoadSeasonalStatsRow {
            bus_id: EntityId::from(777),
            stage_id: 0,
            mean_mw: 100.0,
            std_mw: 10.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("777"));
        assert!(inv[0].message().contains("bus_id"));
    }

    /// `CorrelationEntity` with a dangling inflow reference and one with an
    /// unknown `entity_type` each produce one `InvalidReference` error.
    #[test]
    fn test_correlation_entity_inflow_invalid_hydro() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        let mut profiles = BTreeMap::new();
        profiles.insert(
            "profile1".to_string(),
            CorrelationProfile {
                groups: vec![CorrelationGroup {
                    name: "group1".to_string(),
                    entities: vec![
                        CorrelationEntity {
                            entity_type: "inflow".to_string(),
                            id: EntityId::from(999), // does not exist
                        },
                        CorrelationEntity {
                            entity_type: "unknown".to_string(),
                            id: EntityId::from(9999),
                        },
                    ],
                    matrix: vec![],
                }],
            },
        );
        data.correlation = Some(CorrelationModel {
            method: "pearson".to_string(),
            profiles,
            schedule: vec![],
        });

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            2,
            "expected errors for invalid hydro and unknown entity_type"
        );
        assert!(inv.iter().any(|e| e.message().contains("999")));
        assert!(
            inv.iter()
                .any(|e| e.message().contains("unknown entity_type"))
        );
    }

    /// `CorrelationEntity` with `entity_type == "inflow"` and a valid hydro id
    /// produces no error.
    #[test]
    fn test_correlation_entity_inflow_valid_hydro() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.hydros = vec![make_hydro(10, None)];
        let mut profiles = BTreeMap::new();
        profiles.insert(
            "profile1".to_string(),
            CorrelationProfile {
                groups: vec![CorrelationGroup {
                    name: "group1".to_string(),
                    entities: vec![CorrelationEntity {
                        entity_type: "inflow".to_string(),
                        id: EntityId::from(10), // hydro 10 exists
                    }],
                    matrix: vec![],
                }],
            },
        );
        data.correlation = Some(CorrelationModel {
            method: "pearson".to_string(),
            profiles,
            schedule: vec![],
        });

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid inflow ref should not produce errors"
        );
    }

    /// `ThermalBoundsRow` referencing a non-existent thermal produces 1 error.
    #[test]
    fn test_thermal_bounds_invalid_thermal_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // thermal 999 does not exist
        data.thermal_bounds = vec![ThermalBoundsRow {
            thermal_id: EntityId::from(999),
            stage_id: 0,
            min_generation_mw: None,
            max_generation_mw: None,
            cost_per_mwh: None,
            block_id: None,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
        assert!(inv[0].message().contains("thermal_id"));
    }

    /// `HydroBoundsRow` referencing a non-existent hydro produces 1 error.
    #[test]
    fn test_hydro_bounds_invalid_hydro_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // hydro 555 does not exist
        data.hydro_bounds = vec![HydroBoundsRow {
            hydro_id: EntityId::from(555),
            stage_id: 0,
            ..Default::default()
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("555"));
        assert!(inv[0].message().contains("hydro_id"));
    }

    /// A `hydro_unit_group_bounds` row naming unit group 4 on Hydro 7 (which
    /// declares groups `{0, 3}`) is rejected even though group 4 exists on a
    /// different plant (Hydro 2) — group ids are plant-scoped, not global.
    #[test]
    fn test_hydro_unit_group_bounds_unknown_group_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let mut hydro7 = make_hydro(7, None);
        hydro7.name = "FURNAS".to_string();
        hydro7.unit_groups = vec![
            make_unit_group(0, 1, 0.0, 100.0, 0.0, 100.0),
            make_unit_group(3, 1, 0.0, 100.0, 0.0, 100.0),
        ];
        let mut hydro2 = make_hydro(2, None);
        hydro2.unit_groups = vec![make_unit_group(4, 1, 0.0, 100.0, 0.0, 100.0)];
        data.hydros = vec![hydro7, hydro2];

        data.hydro_unit_group_bounds = vec![HydroUnitGroupBoundsRow {
            hydro_id: EntityId::from(7),
            hydro_unit_group_id: EntityId::from(4),
            stage_id: 9,
            min_turbined_m3s: None,
            max_turbined_m3s: None,
            min_generation_mw: None,
            max_generation_mw: Some(50.0),
            block_id: Some(1),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"HydroUnitGroupBoundsRow[0] references non-existent unit group 4 of Hydro "FURNAS" (id=7) via field 'hydro_unit_group_id'; unit group ids are unique within a plant, not globally"#,
        );
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(inv[0].file == std::path::Path::new("constraints/hydro_unit_group_bounds.parquet"));
        assert!(inv[0].message().contains("unit group 4"));
        assert!(inv[0].message().contains(r#"Hydro "FURNAS" (id=7)"#));
    }

    /// A `hydro_unit_group_bounds` row with `hydro_id = 99` (no such plant)
    /// emits exactly one finding — the dangling `hydro_id` — and no
    /// `hydro_unit_group_id` finding, even though group 4 does not exist on
    /// plant 99 either: the plant reference is unanswerable first.
    #[test]
    fn test_hydro_unit_group_bounds_unknown_hydro_ref_emits_one_finding() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let mut hydro7 = make_hydro(7, None);
        hydro7.unit_groups = vec![
            make_unit_group(0, 1, 0.0, 100.0, 0.0, 100.0),
            make_unit_group(3, 1, 0.0, 100.0, 0.0, 100.0),
        ];
        data.hydros = vec![hydro7];

        data.hydro_unit_group_bounds = vec![HydroUnitGroupBoundsRow {
            hydro_id: EntityId::from(99),
            hydro_unit_group_id: EntityId::from(4),
            stage_id: 9,
            min_turbined_m3s: None,
            max_turbined_m3s: None,
            min_generation_mw: None,
            max_generation_mw: Some(50.0),
            block_id: Some(1),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference (hydro_id only), got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(inv[0].message().contains("Hydro 99"));
        assert!(inv[0].message().contains("hydro_id"));
        assert!(!inv[0].message().contains("hydro_unit_group_id"));
    }

    /// Every `hydro_unit_group_bounds` row names a declared `(plant, group)`
    /// pair on plants whose group ids are neither `0` nor equal to their own
    /// position in `unit_groups` — no finding is produced against
    /// `constraints/hydro_unit_group_bounds.parquet`.
    #[test]
    fn test_hydro_unit_group_bounds_valid_refs_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let mut hydro5 = make_hydro(5, None);
        hydro5.unit_groups = vec![
            make_unit_group(7, 1, 0.0, 100.0, 0.0, 100.0),
            make_unit_group(2, 1, 0.0, 100.0, 0.0, 100.0),
        ];
        let mut hydro6 = make_hydro(6, None);
        hydro6.unit_groups = vec![
            make_unit_group(10, 1, 0.0, 100.0, 0.0, 100.0),
            make_unit_group(20, 1, 0.0, 100.0, 0.0, 100.0),
        ];
        data.hydros = vec![hydro5, hydro6];

        data.hydro_unit_group_bounds = vec![
            HydroUnitGroupBoundsRow {
                hydro_id: EntityId::from(5),
                hydro_unit_group_id: EntityId::from(2),
                stage_id: 8,
                min_turbined_m3s: None,
                max_turbined_m3s: None,
                min_generation_mw: None,
                max_generation_mw: Some(50.0),
                block_id: Some(3),
            },
            HydroUnitGroupBoundsRow {
                hydro_id: EntityId::from(6),
                hydro_unit_group_id: EntityId::from(10),
                stage_id: 4,
                min_turbined_m3s: Some(1.0),
                max_turbined_m3s: None,
                min_generation_mw: None,
                max_generation_mw: None,
                block_id: None,
            },
        ];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| {
                e.file == std::path::Path::new("constraints/hydro_unit_group_bounds.parquet")
            })
            .collect();
        assert!(
            inv.is_empty(),
            "expected no hydro_unit_group_bounds errors, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
    }

    /// `LineBoundsRow` referencing a non-existent line produces 1 error.
    #[test]
    fn test_line_bounds_invalid_line_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // line 333 does not exist
        data.line_bounds = vec![LineBoundsRow {
            line_id: EntityId::from(333),
            stage_id: 0,
            direct_mw: None,
            reverse_mw: None,
            block_id: None,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("333"));
        assert!(inv[0].message().contains("line_id"));
    }

    /// `GenericConstraintBoundsRow` referencing a non-existent constraint produces 1 error.
    #[test]
    fn test_generic_constraint_bounds_invalid_constraint_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // constraint 888 does not exist
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 888,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(1000.0),
            bound_upper: None,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("888"));
        assert!(inv[0].message().contains("constraint_id"));
    }

    /// A bounds row with neither endpoint present emits exactly one finding
    /// naming the constraint id — no constraint-registry lookup is needed, the
    /// check is per-row.
    #[test]
    fn test_generic_constraint_bounds_rejects_both_absent() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 1,
            stage_id: 0,
            block_id: None,
            bound_lower: None,
            bound_upper: None,
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidValue, got: {inv:?}"
        );
        assert!(inv[0].message().contains("constraint 1"));
    }

    fn symbolic_constraint(
        id: i32,
        lower_ref: Option<i32>,
        upper_ref: Option<i32>,
    ) -> novomodelo_core::GenericConstraint {
        use novomodelo_core::{ConstraintExpression, GenericConstraint};

        GenericConstraint {
            id: EntityId(id),
            name: format!("sym{id}"),
            description: None,
            expression: ConstraintExpression { terms: vec![] },
            slack: None,
            bound_lower: lower_ref.map(|id| ScalarExpr::param(EntityId(id))),
            bound_upper: upper_ref.map(|id| ScalarExpr::param(EntityId(id))),
        }
    }

    /// A numeric parquet endpoint composed with a constant-only affine remainder
    /// on the same endpoint folds (`base + R`) rather than conflicts: zero errors.
    #[test]
    fn test_generic_constraint_bounds_literal_and_constant_affine_fold_adds_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let mut constraint = symbolic_constraint(5, None, None);
        constraint.bound_upper = Some(ScalarExpr::literal(-5.0));
        data.generic_constraints = vec![constraint];
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 5,
            stage_id: 0,
            block_id: None,
            bound_lower: None,
            bound_upper: Some(100.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a literal base composed with a constant-only remainder is a legal fold, got: {:?}",
            ctx.errors()
        );
    }

    /// A numeric parquet endpoint composed with a `@param`-bearing affine
    /// remainder on the same endpoint also folds — the fold does not
    /// distinguish a constant remainder from a symbolic one: zero errors.
    #[test]
    fn test_generic_constraint_bounds_literal_and_param_affine_fold_adds_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraints = vec![symbolic_constraint(5, None, Some(99))];
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 5,
            stage_id: 0,
            block_id: None,
            bound_lower: None,
            bound_upper: Some(100.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a literal base composed with a @param-bearing remainder is a legal fold, got: {:?}",
            ctx.errors()
        );
    }

    /// A constant-only affine remainder can fold an endpoint below the other
    /// side even when the raw parquet columns alone are not inverted: here
    /// `bound_lower=50`, `bound_upper=60` compare fine on their own, but the
    /// upper endpoint's `-30` remainder folds it to `30`, which IS below the
    /// lower endpoint — the inversion check must catch this static fold.
    #[test]
    fn test_generic_constraint_bounds_constant_fold_reveals_inversion() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let mut constraint = symbolic_constraint(5, None, None);
        constraint.bound_upper = Some(ScalarExpr::literal(-30.0));
        data.generic_constraints = vec![constraint];
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 5,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(50.0),
            bound_upper: Some(60.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "the folded upper (60 + -30 = 30) is below the lower (50); expected exactly 1 InvalidValue, got: {inv:?}"
        );
        assert!(inv[0].message().contains("constraint 5"));
        assert!(inv[0].message().contains("bound_upper"));
    }

    /// A `@param`-bearing remainder that COULD invert its endpoint is not
    /// statically resolvable, so the inversion check must defer to the LP
    /// rather than false-reject: same shape as the constant-fold case above,
    /// but the upper remainder carries a parameter term.
    #[test]
    fn test_generic_constraint_bounds_param_fold_defers_inversion_check() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraints = vec![symbolic_constraint(5, None, Some(99))];
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 5,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(50.0),
            bound_upper: Some(60.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a @param-bearing remainder is stage-varying; its inversion is left to LP infeasibility, got: {:?}",
            ctx.errors()
        );
    }

    /// A remainder made only of parameter products (`x <= @pct * @emax`) is
    /// stage-varying like a `@param` term: a parquet upper of 0 below a lower of 50
    /// must not fold the product away into a static inversion.
    #[test]
    fn test_generic_constraint_bounds_product_only_remainder_defers_inversion_check() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let mut constraint = symbolic_constraint(5, None, None);
        constraint.bound_upper =
            Some(ScalarExpr::param(EntityId(98)) * ScalarExpr::param(EntityId(99)));
        data.generic_constraints = vec![constraint];
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 5,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(50.0),
            bound_upper: Some(0.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a product-bearing remainder is stage-varying; its inversion is left to the LP, got: {:?}",
            ctx.errors()
        );
    }

    /// A both-numeric-null row is valid when the constraint supplies a reference for
    /// a side (the reference fills it): no InvalidValue.
    #[test]
    fn test_generic_constraint_bounds_ref_fills_side_allows_both_null() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraints = vec![symbolic_constraint(5, None, Some(99))];
        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 5,
            stage_id: 0,
            block_id: None,
            bound_lower: None,
            bound_upper: None,
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a reference fills the endpoint, so a both-null row is valid, got: {:?}",
            ctx.errors()
        );
    }

    /// A constraint declaring a reference but with no rows in the bounds parquet is an
    /// InvalidReference naming the constraint id — the reference would apply to nothing.
    #[test]
    fn test_generic_constraint_bounds_ref_with_no_rows_is_invalid_reference() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraints = vec![symbolic_constraint(5, None, Some(99))];
        data.generic_constraint_bounds = vec![];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {inv:?}"
        );
        assert!(inv[0].message().contains("GenericConstraint 5"));
    }

    /// A bounds row with `bound_upper < bound_lower` (an inverted interval)
    /// emits exactly one finding naming the constraint id.
    #[test]
    fn test_generic_constraint_bounds_rejects_inverted_interval() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 1,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(20.0),
            bound_upper: Some(5.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidValue, got: {inv:?}"
        );
        assert!(inv[0].message().contains("constraint 1"));
        assert!(inv[0].message().contains("bound_upper"));
    }

    /// A bounds row with `bound_upper == bound_lower` (a degenerate equal band)
    /// is accepted — it is an equality, not an authoring error.
    #[test]
    fn test_generic_constraint_bounds_accepts_degenerate_equal_band() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 1,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(10.0),
            bound_upper: Some(10.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert!(
            inv.is_empty(),
            "a degenerate equal band must not be rejected, got: {inv:?}"
        );
    }

    /// A lower-only row (one-sided) is accepted.
    #[test]
    fn test_generic_constraint_bounds_accepts_lower_only_row() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 1,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(5.0),
            bound_upper: None,
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert!(
            inv.is_empty(),
            "a lower-only row must not be rejected, got: {inv:?}"
        );
    }

    /// An upper-only row (one-sided) is accepted.
    #[test]
    fn test_generic_constraint_bounds_accepts_upper_only_row() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 1,
            stage_id: 0,
            block_id: None,
            bound_lower: None,
            bound_upper: Some(20.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert!(
            inv.is_empty(),
            "an upper-only row must not be rejected, got: {inv:?}"
        );
    }

    /// A well-formed two-sided band (`bound_upper > bound_lower`) produces no
    /// `InvalidValue` finding.
    #[test]
    fn test_generic_constraint_bounds_accepts_two_sided_band() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        data.generic_constraint_bounds = vec![GenericConstraintBoundsRow {
            constraint_id: 1,
            stage_id: 0,
            block_id: None,
            bound_lower: Some(5.0),
            bound_upper: Some(20.0),
        }];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidValue)
            .collect();
        assert!(
            inv.is_empty(),
            "a well-formed two-sided band must not be rejected, got: {inv:?}"
        );
    }

    /// `BusPenaltyOverrideRow` referencing a non-existent bus produces 1 error.
    #[test]
    fn test_bus_penalty_override_invalid_bus_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // bus 777 does not exist
        data.penalty_overrides_bus = vec![BusPenaltyOverrideRow {
            bus_id: EntityId::from(777),
            stage_id: 0,
            excess_cost: None,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("777"));
        assert!(inv[0].message().contains("bus_id"));
    }

    /// `NcsPenaltyOverrideRow` referencing a non-existent NCS source produces 1 error.
    #[test]
    fn test_ncs_penalty_override_invalid_ncs_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // NCS source 444 does not exist
        data.penalty_overrides_ncs = vec![NcsPenaltyOverrideRow {
            source_id: EntityId::from(444),
            stage_id: 0,
            curtailment_cost: None,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("444"));
        assert!(inv[0].message().contains("source_id"));
    }

    /// `NcsPenaltyOverrideRow` with a valid NCS source produces no error.
    #[test]
    fn test_ncs_penalty_override_valid_ncs_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.non_controllable_sources = vec![make_ncs(1, 1)];
        data.penalty_overrides_ncs = vec![NcsPenaltyOverrideRow {
            source_id: EntityId::from(1),
            stage_id: 0,
            curtailment_cost: None,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(!ctx.has_errors(), "valid NCS ref should not produce errors");
    }

    /// `LoadFactorEntry` with a non-existent `bus_id` produces 1
    /// `InvalidReference` error for `scenarios/load_factors.json`.
    #[test]
    fn test_load_factors_invalid_bus_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // bus 999 does not exist
        data.load_factors = vec![LoadFactorEntry {
            bus_id: EntityId::from(999),
            stage_id: 0,
            block_factors: vec![BlockFactor {
                block_id: 0,
                factor: 1.0,
            }],
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
        assert!(inv[0].message().contains("bus_id"));
        assert!(
            inv[0]
                .entity
                .as_deref()
                .unwrap_or("")
                .contains("LoadFactorEntry")
        );
    }

    /// `LoadFactorEntry` with a non-existent `stage_id` produces 1
    /// `InvalidReference` error for `scenarios/load_factors.json`.
    #[test]
    fn test_load_factors_invalid_stage_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // stage 999 does not exist; bus 1 does exist (added by make_minimal_case)
        data.load_factors = vec![LoadFactorEntry {
            bus_id: EntityId::from(1),
            stage_id: 999,
            block_factors: vec![BlockFactor {
                block_id: 0,
                factor: 1.0,
            }],
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
        assert!(inv[0].message().contains("stage_id"));
        assert!(
            inv[0]
                .entity
                .as_deref()
                .unwrap_or("")
                .contains("LoadFactorEntry")
        );
    }

    /// `LoadFactorEntry` with valid `bus_id` and `stage_id` produces no
    /// `InvalidReference` errors from the load-factors rules.
    #[test]
    fn test_load_factors_valid_refs_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        // bus 1 and stage 0 both exist in the minimal case
        data.load_factors = vec![LoadFactorEntry {
            bus_id: EntityId::from(1),
            stage_id: 0,
            block_factors: vec![BlockFactor {
                block_id: 0,
                factor: 1.0,
            }],
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid load_factors refs should produce no errors"
        );
    }

    /// Valid `NcsBoundsRow` with an existing NCS ID and valid stage produces no errors.
    #[test]
    fn test_ncs_bounds_valid_refs_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.non_controllable_sources = vec![make_ncs(1, 1)];
        data.ncs_bounds = vec![NcsBoundsRow {
            ncs_id: EntityId::from(1),
            stage_id: 0,
            available_generation_mw: 50.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid NCS bounds should produce no errors"
        );
    }

    /// `NcsBoundsRow` with a non-existent NCS ID produces `InvalidReference`.
    #[test]
    fn test_ncs_bounds_invalid_ncs_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.ncs_bounds = vec![NcsBoundsRow {
            ncs_id: EntityId::from(999),
            stage_id: 0,
            available_generation_mw: 50.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| e.file.to_str().unwrap_or("").contains("ncs_bounds"))
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
    }

    /// Valid `NcsFactorEntry` with an existing NCS ID and valid stage produces no errors.
    #[test]
    fn test_ncs_factors_valid_refs_no_error() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.non_controllable_sources = vec![make_ncs(1, 1)];
        data.non_controllable_factors = vec![NcsFactorEntry {
            ncs_id: EntityId::from(1),
            stage_id: 0,
            block_factors: vec![BlockFactor {
                block_id: 0,
                factor: 1.0,
            }],
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid NCS factors should produce no errors"
        );
    }

    /// `NcsFactorEntry` with a non-existent NCS ID produces `InvalidReference`.
    #[test]
    fn test_ncs_factors_invalid_ncs_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.non_controllable_factors = vec![NcsFactorEntry {
            ncs_id: EntityId::from(999),
            stage_id: 0,
            block_factors: vec![BlockFactor {
                block_id: 0,
                factor: 1.0,
            }],
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| {
                e.file
                    .to_str()
                    .unwrap_or("")
                    .contains("non_controllable_factors")
            })
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
    }

    /// `NcsFactorEntry` with an invalid `stage_id` produces `InvalidReference`.
    #[test]
    fn test_ncs_factors_invalid_stage_ref() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.non_controllable_sources = vec![make_ncs(1, 1)];
        data.non_controllable_factors = vec![NcsFactorEntry {
            ncs_id: EntityId::from(1),
            stage_id: 999,
            block_factors: vec![BlockFactor {
                block_id: 0,
                factor: 1.0,
            }],
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors());
        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| {
                e.file
                    .to_str()
                    .unwrap_or("")
                    .contains("non_controllable_factors")
            })
            .collect();
        assert_eq!(inv.len(), 1);
        assert!(inv[0].message().contains("999"));
    }

    // ── AnticipatedDecision referential validation ─────────────────────

    /// A constraint with `anticipated_decision(99)` where Thermal 99 does
    /// not exist produces `ErrorKind::InvalidReference` naming Thermal 99 and
    /// including the constraint id in the context.
    #[test]
    fn test_anticipated_decision_unknown_thermal_ref() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        // Build a generic constraint referencing Thermal 99, which does not exist.
        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::AnticipatedDecision {
                        thermal_id: EntityId::from(99),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors(), "expected referential errors");

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {inv:?}"
        );
        assert!(
            inv[0].message().contains("99"),
            "error message must name Thermal 99, got: {}",
            inv[0].message()
        );
        assert!(
            inv[0].message().contains("Thermal"),
            "error message must include 'Thermal', got: {}",
            inv[0].message()
        );
    }

    #[test]
    fn test_hydro_inflow_unknown_hydro_ref() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        // Build a generic constraint referencing Hydro 99, which does not exist.
        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroInflow {
                        hydro_id: EntityId::from(99),
                        block_id: None,
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors(), "expected referential errors");

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {inv:?}"
        );
        assert!(
            inv[0].message().contains("non-existent Hydro 99"),
            "error message must name non-existent Hydro 99, got: {}",
            inv[0].message()
        );
    }

    /// A block-qualified `hydro_inflow(99, 0)` referencing a non-existent hydro is also
    /// flagged: the hydro-bearing arm's `..` pattern absorbs `block_id`, so the
    /// `Some(_)` form validates identically to the `None` form.
    #[test]
    fn test_hydro_inflow_with_block_unknown_hydro_ref() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroInflow {
                        hydro_id: EntityId::from(99),
                        block_id: Some(0),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors(), "expected referential errors");

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {inv:?}"
        );
        assert!(
            inv[0].message().contains("non-existent Hydro 99"),
            "error message must name non-existent Hydro 99, got: {}",
            inv[0].message()
        );
    }

    #[test]
    fn test_stage_volume_unknown_entity_refs() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let constraint_on = |var: VariableRef| GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(1.0, var)],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };

        for (var, expected) in [
            (
                VariableRef::HydroOutflowVolume {
                    hydro_id: EntityId::from(99),
                },
                "non-existent Hydro 99",
            ),
            (
                VariableRef::HydroDiversionVolume {
                    hydro_id: EntityId::from(99),
                },
                "non-existent Hydro 99",
            ),
            (
                VariableRef::PumpingVolume {
                    station_id: EntityId::from(99),
                },
                "non-existent PumpingStation 99",
            ),
        ] {
            let label = format!("{var:?}");
            data.generic_constraints = vec![constraint_on(var)];

            let mut ctx = ValidationContext::new();
            validate_referential_integrity(&data, &mut ctx);

            let inv: Vec<_> = ctx
                .errors()
                .into_iter()
                .filter(|e| e.kind() == ErrorKind::InvalidReference)
                .collect();
            assert_eq!(
                inv.len(),
                1,
                "{label}: expected exactly 1 InvalidReference, got: {inv:?}"
            );
            assert!(
                inv[0].message().contains(expected),
                "{label}: error message must contain {expected:?}, got: {}",
                inv[0].message()
            );
        }
    }

    /// A constraint referencing `hydro_storage_initial(99, 0)` where Hydro 99 does
    /// not exist produces exactly one `InvalidReference` naming Hydro 99. The
    /// hydro arm's `..` pattern absorbs `block_id`, matching `HydroStorage`.
    #[test]
    fn test_hydro_storage_initial_unknown_hydro_ref() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroStorageInitial {
                        hydro_id: EntityId::from(99),
                        block_id: Some(0),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors(), "expected referential errors");

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {inv:?}"
        );
        assert!(
            inv[0].message().contains("non-existent Hydro 99"),
            "error message must name non-existent Hydro 99, got: {}",
            inv[0].message()
        );
    }

    /// A constraint referencing `hydro_useful_volume_final(99, 0)` where Hydro 99
    /// does not exist produces exactly one `InvalidReference` naming Hydro 99 —
    /// the same check `hydro_storage_final` gets, via the shared hydro arm.
    #[test]
    fn test_hydro_useful_volume_final_unknown_hydro_ref() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroUsefulVolumeFinal {
                        hydro_id: EntityId::from(99),
                        block_id: Some(0),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(ctx.has_errors(), "expected referential errors");

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {inv:?}"
        );
        assert!(
            inv[0].message().contains("non-existent Hydro 99"),
            "error message must name non-existent Hydro 99, got: {}",
            inv[0].message()
        );
    }

    // ── `bus_id` selector referential validation ───────────────────────

    /// Hydro 7's two unit groups (ids 20, 21 at positions 0, 1) sit on buses 1
    /// and 4; Hydro 8 has one group (id 30) on bus 9. Buses 1, 4, and 9 are all
    /// declared; bus 777 is declared nowhere. Group ids, positions, and bus ids
    /// are mutually disjoint so a group-id or position lookup cannot pass as a
    /// bus lookup.
    fn make_split_plant_bus_selector_fixture(dir: &TempDir) -> ParsedData {
        let mut data = parse_case(dir);
        let mut bus4 = make_bus_with_deficit(4, 0.0);
        bus4.name = "BUS_4".to_string();
        bus4.deficit_segments = Vec::new();
        data.buses.push(bus4);
        let mut bus9 = make_bus_with_deficit(9, 0.0);
        bus9.name = "BUS_9".to_string();
        bus9.deficit_segments = Vec::new();
        data.buses.push(bus9);

        let mut hydro7 = make_hydro(7, None);
        hydro7.unit_groups = vec![
            make_unit_group(20, 1, 0.0, 100.0, 0.0, 100.0),
            make_unit_group(21, 4, 0.0, 100.0, 0.0, 100.0),
        ];

        let mut hydro8 = make_hydro(8, None);
        hydro8.unit_groups = vec![make_unit_group(30, 9, 0.0, 100.0, 0.0, 100.0)];

        data.hydros = vec![hydro7, hydro8];
        data
    }

    /// A `hydro_turbined(7, bus=9)` term names bus 9, which genuinely exists in
    /// the system (Hydro 8 has a group there) but on which Hydro 7 has no unit
    /// group. The per-plant check rejects it even though bus 9 is a declared bus.
    #[test]
    fn test_generic_constraint_unknown_bus_selector_rejected() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = make_split_plant_bus_selector_fixture(&dir);
        data.hydros[0].name = "FURNAS".to_string();

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroTurbined {
                        hydro_id: EntityId::from(7),
                        block_id: None,
                        bus_id: Some(EntityId::from(9)),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| e.file == std::path::Path::new("constraints/generic_constraints.json"))
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(
            inv[0].message().contains("Bus \"BUS_9\" (id=9)"),
            "message must name bus 9, got: {}",
            inv[0].message()
        );
        assert!(
            inv[0].message().contains("Hydro \"FURNAS\" (id=7)"),
            "message must name Hydro 7, got: {}",
            inv[0].message()
        );
        assert!(
            inv[0].message().contains("GenericConstraint 1 term[0]"),
            "message must name the constraint's term label, got: {}",
            inv[0].message()
        );
    }

    /// The same fixture with the term's `bus_id` changed to `Some(EntityId(4))`
    /// (a real bus of Hydro 7's second group) and a second constraint whose
    /// `HydroGeneration` term carries `bus_id: None` (the plant-wide reference)
    /// produce no finding: `None` stays silent, and resolving membership by
    /// bus rather than group id accepts the valid selector.
    #[test]
    fn test_generic_constraint_valid_bus_selector_and_none_accepted() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = make_split_plant_bus_selector_fixture(&dir);

        let gc_turbined = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint_turbined".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroTurbined {
                        hydro_id: EntityId::from(7),
                        block_id: None,
                        bus_id: Some(EntityId::from(4)),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        let gc_generation = GenericConstraint {
            id: EntityId::from(2),
            name: "test_constraint_generation".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroGeneration {
                        hydro_id: EntityId::from(7),
                        block_id: None,
                        bus_id: None,
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc_turbined, gc_generation];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| e.file == std::path::Path::new("constraints/generic_constraints.json"))
            .collect();
        assert!(
            inv.is_empty(),
            "expected no InvalidReference against generic_constraints.json, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
    }

    /// A `hydro_generation(99, bus=1)` term where Hydro 99 does not exist emits
    /// only the `hydro_id` finding — the bus half is unanswerable without a
    /// plant and must not also fire.
    #[test]
    fn test_generic_constraint_unknown_hydro_with_selector_emits_one_finding() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroGeneration {
                        hydro_id: EntityId::from(99),
                        block_id: None,
                        bus_id: Some(EntityId::from(1)),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| e.file == std::path::Path::new("constraints/generic_constraints.json"))
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(
            inv[0].message().contains("Hydro 99"),
            "message must name Hydro 99, got: {}",
            inv[0].message()
        );
        assert!(
            !inv[0].message().contains("bus"),
            "message must not carry a bus finding, got: {}",
            inv[0].message()
        );
    }

    /// A bus that exists in no plant's group set and is not a declared bus at
    /// all is rejected with exactly one finding: the per-plant check subsumes
    /// the "bus does not exist" case, so no second finding is added.
    #[test]
    fn test_generic_constraint_nonexistent_bus_selector_emits_one_finding() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = make_split_plant_bus_selector_fixture(&dir);
        data.hydros[0].name = "FURNAS".to_string();

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(
                    1.0,
                    VariableRef::HydroTurbined {
                        hydro_id: EntityId::from(7),
                        block_id: None,
                        bus_id: Some(EntityId::from(777)),
                    },
                )],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let inv: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .filter(|e| e.file == std::path::Path::new("constraints/generic_constraints.json"))
            .collect();
        assert_eq!(
            inv.len(),
            1,
            "expected exactly 1 InvalidReference, got: {:?}",
            inv.iter().map(|e| e.message()).collect::<Vec<_>>()
        );
        assert!(
            inv[0].message().contains("Bus (id=777)"),
            "message must name bus 777, got: {}",
            inv[0].message()
        );
        assert!(
            inv[0].message().contains("Hydro \"FURNAS\" (id=7)"),
            "message must name Hydro 7, got: {}",
            inv[0].message()
        );
    }

    /// Both the dangling-reference error and the contract-stub warning name the
    /// file generic constraints are read from.
    #[test]
    fn generic_constraint_reference_findings_name_the_constraints_file() {
        use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, VariableRef};

        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);

        let gc = GenericConstraint {
            id: EntityId::from(1),
            name: "test_constraint".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![
                    LinearTerm::literal(
                        1.0,
                        VariableRef::HydroStorage {
                            hydro_id: EntityId::from(99),
                        },
                    ),
                    LinearTerm::literal(
                        1.0,
                        VariableRef::ContractImport {
                            contract_id: EntityId::from(77),
                            block_id: None,
                        },
                    ),
                ],
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        };
        data.generic_constraints = vec![gc];

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let of_constraint = |e: &&crate::validation::ValidationEntry| {
            e.entity
                .as_deref()
                .is_some_and(|s| s.starts_with("GenericConstraint 1"))
        };
        let errors: Vec<_> = ctx.errors().into_iter().filter(of_constraint).collect();
        let warnings: Vec<_> = ctx.warnings().into_iter().filter(of_constraint).collect();
        assert_eq!(errors.len(), 1, "expected one error, got: {errors:?}");
        assert_eq!(warnings.len(), 1, "expected one warning, got: {warnings:?}");
        for entry in errors.into_iter().chain(warnings) {
            assert_eq!(
                entry.file,
                std::path::Path::new("constraints/generic_constraints.json"),
                "wrong file label on: {}",
                entry.message()
            );
        }
    }

    fn undeclared_hydro_seed(data: &mut ParsedData, hydro_id: i32) {
        data.initial_conditions.storage = vec![HydroStorage {
            hydro_id: EntityId::from(hydro_id),
            value_hm3: 100.0,
        }];
    }

    fn boundary_invalid_refs(ctx: &ValidationContext) -> Vec<crate::validation::ValidationEntry> {
        ctx.errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::InvalidReference)
            .cloned()
            .collect()
    }

    #[test]
    fn undeclared_boundary_hydro_is_referential_1() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.boundary_format = BoundaryFormat::Current;
        undeclared_hydro_seed(&mut data, 999);
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv = boundary_invalid_refs(&ctx);
        assert_eq!(inv.len(), 1, "got: {inv:?}");
        assert_eq!(
            inv[0].file,
            std::path::Path::new("boundary_conditions.json")
        );
        assert_eq!(inv[0].entity.as_deref(), Some("hydros[hydro_id=999]"));
        assert!(inv[0].message().contains("hydro_id"));
    }

    #[test]
    fn undeclared_boundary_hydro_is_reported_once() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.boundary_format = BoundaryFormat::Current;
        undeclared_hydro_seed(&mut data, 999);
        let start = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
        let end = NaiveDate::from_ymd_opt(2024, 1, 8).unwrap();
        data.initial_conditions.recent_observations = vec![RecentObservation {
            hydro_id: EntityId::from(999),
            start_date: start,
            end_date: end,
            value_m3s: 10.0,
        }];
        data.initial_conditions.past_defluences = vec![HydroPastDefluence {
            hydro_id: EntityId::from(999),
            start_date: start,
            end_date: end,
            value_m3s: 10.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv = boundary_invalid_refs(&ctx);
        assert_eq!(inv.len(), 1, "got: {inv:?}");
        assert_eq!(inv[0].entity.as_deref(), Some("hydros[hydro_id=999]"));
    }

    #[test]
    fn undeclared_bounds_only_thermal_is_referential_1() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.boundary_format = BoundaryFormat::Current;
        data.post_study_stages = Some(PostStudyStages {
            thermal_stages: vec![],
            thermal_bounds: vec![PostStudyThermalBound {
                thermal_id: EntityId::from(777),
                post_study_stage_index: 0,
                cost_per_mwh: 1.0,
                min_mw: 0.0,
                max_mw: 10.0,
            }],
            water_bucket_stages: WaterBucketStages::Declared(vec![]),
        });
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        let inv = boundary_invalid_refs(&ctx);
        assert_eq!(inv.len(), 1, "got: {inv:?}");
        assert_eq!(
            inv[0].file,
            std::path::Path::new("boundary_conditions.json")
        );
        assert_eq!(inv[0].entity.as_deref(), Some("thermals[thermal_id=777]"));

        data.initial_conditions.past_anticipated_commitments = vec![AnticipatedCommitmentHistory {
            thermal_id: EntityId::from(777),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 1, 8).unwrap(),
            value_mw: 5.0,
        }];
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(
            boundary_invalid_refs(&ctx).is_empty(),
            "a thermal with commitments is reported by semantic.5a.15 only"
        );
    }

    #[test]
    fn legacy_boundary_format_keeps_undeclared_seed_silent() {
        let dir = TempDir::new().unwrap();
        make_minimal_case(&dir);
        let mut data = parse_case(&dir);
        data.boundary_format = BoundaryFormat::Legacy(PostStudyFormat::Absent);
        undeclared_hydro_seed(&mut data, 999);
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);
        assert!(boundary_invalid_refs(&ctx).is_empty());
    }

    /// Buses 0 and 1 and plant 0, with `layer` as the scenario layer of the generic constraints.
    fn scenario_case(layer: ScenarioLayer) -> ParsedData {
        let mut data = make_data(
            vec![make_hydro(0, None)],
            vec![],
            vec![],
            make_stages(vec![1]),
            vec![],
            vec![],
        );
        data.buses = vec![make_bus_with_deficit(0, 0.0), make_bus_with_deficit(1, 0.0)];
        data.generic_scenario = layer;
        data
    }

    /// The entity and message of each diagnostic the referential layer reports for `data`, after
    /// checking that every one is an `InvalidReference` error on the generic constraints file.
    fn scenario_errors(data: &ParsedData) -> Vec<(Option<String>, String)> {
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(data, &mut ctx);
        assert!(ctx.warnings().is_empty(), "{:?}", ctx.warnings());
        ctx.errors()
            .into_iter()
            .map(|entry| {
                assert_eq!(entry.kind(), ErrorKind::InvalidReference, "{entry:?}");
                assert_eq!(
                    entry.file,
                    std::path::Path::new("constraints/generic_constraints.json"),
                    "{entry:?}"
                );
                (entry.entity.clone(), entry.message().clone())
            })
            .collect()
    }

    fn bus_load_value(bus_id: i32, block_id: Option<usize>) -> DataAtom {
        DataAtom::BusLoadValue {
            bus_id: EntityId(bus_id),
            block_id,
        }
    }

    fn capacity(hydro_id: i32) -> AvailabilityAtom {
        AvailabilityAtom {
            hydro_id: EntityId(hydro_id),
            block_id: None,
        }
    }

    #[test]
    fn a_data_term_must_name_a_declared_bus() {
        let layer = ScenarioLayer {
            data_atoms: vec![
                (EntityId(0), bus_load_value(97, None)),
                (EntityId(1), bus_load_value(97, Some(1))),
            ],
            ..ScenarioLayer::default()
        };

        let errors = scenario_errors(&scenario_case(layer));

        assert_eq!(
            errors,
            [(
                Some("data term bus_load_value(97)".to_string()),
                "data term bus_load_value(97) references non-existent Bus 97".to_string()
            )]
        );
    }

    #[test]
    fn an_availability_term_must_name_a_declared_hydro() {
        let layer = ScenarioLayer {
            availability_atoms: vec![(EntityId(0), capacity(99))],
            ..ScenarioLayer::default()
        };

        let errors = scenario_errors(&scenario_case(layer));

        assert_eq!(
            errors,
            [(
                Some("hydro_availability(99)".to_string()),
                "hydro_availability(99) references non-existent Hydro 99".to_string()
            )]
        );
    }

    #[test]
    fn declared_reads_have_no_finding() {
        let layer = ScenarioLayer {
            data_atoms: vec![
                (EntityId(0), bus_load_value(1, None)),
                (EntityId(1), bus_load_value(0, None)),
            ],
            availability_atoms: vec![(EntityId(2), capacity(0))],
            ..ScenarioLayer::default()
        };

        let errors = scenario_errors(&scenario_case(layer));

        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn scenario_findings_come_in_entity_then_id_order() {
        let layer = ScenarioLayer {
            data_atoms: vec![
                (EntityId(0), bus_load_value(98, None)),
                (EntityId(1), bus_load_value(97, None)),
            ],
            availability_atoms: vec![(EntityId(2), capacity(99)), (EntityId(3), capacity(96))],
            ..ScenarioLayer::default()
        };

        let messages: Vec<String> = scenario_errors(&scenario_case(layer))
            .into_iter()
            .map(|(_, message)| message)
            .collect();

        assert_eq!(
            messages,
            [
                "data term bus_load_value(97) references non-existent Bus 97",
                "data term bus_load_value(98) references non-existent Bus 98",
                "hydro_availability(96) references non-existent Hydro 96",
                "hydro_availability(99) references non-existent Hydro 99",
            ]
        );
    }

    /// A constraint reads an entity through its condition, its endpoint shift and the selectors
    /// these reach, and each such read names the constraint; an entity no constraint reads is one
    /// finding on the file.
    #[test]
    fn a_scenario_read_names_the_constraint_that_reaches_it() {
        use crate::constraints::scenario::{
            CompareOp, ConditionalScalar, ConstraintScenario, ResolvedCondition,
        };

        let positive = |id: i32| ResolvedCondition::Compare {
            lhs: ScalarExpr::param(EntityId(id)),
            op: CompareOp::Gt,
            rhs: ScalarExpr::literal(0.0),
        };
        let layer = ScenarioLayer {
            data_atoms: vec![
                (EntityId(500), bus_load_value(97, None)),
                (EntityId(501), bus_load_value(96, None)),
                (EntityId(503), bus_load_value(95, None)),
            ],
            availability_atoms: vec![(EntityId(502), capacity(98))],
            selectors: vec![(
                EntityId(600),
                ConditionalScalar {
                    cond: positive(501),
                    then: ScalarExpr::param(EntityId(502)),
                    else_: ScalarExpr::literal(0.0),
                },
            )],
            constraints: vec![
                ConstraintScenario {
                    constraint_id: EntityId(9),
                    active_when: Some(positive(500)),
                    endpoint_shift: None,
                },
                ConstraintScenario {
                    constraint_id: EntityId(10),
                    active_when: None,
                    endpoint_shift: Some(ScalarExpr::param(EntityId(600))),
                },
            ],
        };
        let constraints = vec![
            generic_constraint(9, vec![]),
            generic_constraint(10, vec![]),
        ];

        let messages: Vec<String> = scenario_errors(&plant_14_case(constraints, layer))
            .into_iter()
            .map(|(_, message)| message)
            .collect();

        assert_eq!(
            messages,
            [
                "GenericConstraint 9 data term bus_load_value(97) references non-existent Bus 97",
                "GenericConstraint 10 data term bus_load_value(96) references non-existent Bus 96",
                "GenericConstraint 10 hydro_availability(98) references non-existent Hydro 98",
                "data term bus_load_value(95) references non-existent Bus 95",
            ]
        );
    }

    /// Generic constraint `id` summing `variables` with coefficient 1.
    fn generic_constraint(
        id: i32,
        variables: Vec<novomodelo_core::VariableRef>,
    ) -> novomodelo_core::GenericConstraint {
        novomodelo_core::GenericConstraint {
            id: EntityId(id),
            name: format!("constraint_{id}"),
            description: None,
            expression: novomodelo_core::ConstraintExpression {
                terms: variables
                    .into_iter()
                    .map(|variable| novomodelo_core::LinearTerm::literal(1.0, variable))
                    .collect(),
            },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        }
    }

    /// `make_data` with plant 14, whose unit groups 0 and 1 sit on bus 1, the bus 1, and
    /// `constraints` and `layer` as the generic constraints and their scenario layer.
    fn plant_14_case(
        constraints: Vec<novomodelo_core::GenericConstraint>,
        layer: ScenarioLayer,
    ) -> ParsedData {
        let mut hydro = make_hydro(14, None);
        hydro.unit_groups = vec![
            make_unit_group(0, 1, 0.0, 100.0, 0.0, 100.0),
            make_unit_group(1, 1, 0.0, 100.0, 0.0, 100.0),
        ];
        let mut data = make_data(
            vec![hydro],
            vec![],
            vec![],
            make_stages(vec![1]),
            vec![],
            vec![],
        );
        data.generic_constraints = constraints;
        data.generic_scenario = layer;
        data
    }

    #[test]
    fn generic_terms_must_name_declared_entities() {
        use novomodelo_core::VariableRef;

        let constraint = generic_constraint(
            7,
            vec![
                VariableRef::HydroGeneration {
                    hydro_id: EntityId(99),
                    block_id: None,
                    bus_id: None,
                },
                VariableRef::ThermalGeneration {
                    thermal_id: EntityId(98),
                    block_id: None,
                },
                VariableRef::BusDeficit {
                    bus_id: EntityId(97),
                    block_id: None,
                },
            ],
        );

        let messages: Vec<String> =
            scenario_errors(&plant_14_case(vec![constraint], ScenarioLayer::default()))
                .into_iter()
                .map(|(_, message)| message)
                .collect();

        assert_eq!(
            messages,
            [
                "GenericConstraint 7 term[0] references non-existent Hydro 99",
                "GenericConstraint 7 term[1] references non-existent Thermal 98",
                "GenericConstraint 7 term[2] references non-existent Bus 97",
            ]
        );
    }

    /// Every entity named — by a term of each kind and by each kind of data read — is declared, so
    /// the referential layer reports nothing at all.
    #[test]
    fn generic_constraints_naming_declared_entities_add_no_diagnostic() {
        use novomodelo_core::VariableRef;

        let constraint = generic_constraint(
            7,
            vec![VariableRef::HydroGeneration {
                hydro_id: EntityId(14),
                block_id: None,
                bus_id: Some(EntityId(1)),
            }],
        );
        let layer = ScenarioLayer {
            data_atoms: vec![(EntityId(500), bus_load_value(1, None))],
            availability_atoms: vec![(EntityId(501), capacity(14))],
            ..ScenarioLayer::default()
        };

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&plant_14_case(vec![constraint], layer), &mut ctx);

        assert!(ctx.errors().is_empty(), "{:?}", ctx.errors());
        assert!(ctx.warnings().is_empty(), "{:?}", ctx.warnings());
    }

    /// A term is a finding wherever it stands, so an entity two terms name is reported twice, and a
    /// data read is one finding per constraint that reads it. A contract stays a stub warning, and
    /// a `bus` selector off the plant's unit groups names the bus.
    #[test]
    fn generic_findings_are_one_per_term_and_one_per_read_entity() {
        use crate::constraints::scenario::ConstraintScenario;
        use novomodelo_core::VariableRef;

        let bus_deficit_97 = VariableRef::BusDeficit {
            bus_id: EntityId(97),
            block_id: None,
        };
        let constraint_7 = generic_constraint(
            7,
            vec![
                VariableRef::HydroGeneration {
                    hydro_id: EntityId(99),
                    block_id: None,
                    bus_id: None,
                },
                VariableRef::ContractImport {
                    contract_id: EntityId(5),
                    block_id: None,
                },
                VariableRef::HydroStorage {
                    hydro_id: EntityId(99),
                },
                VariableRef::HydroGeneration {
                    hydro_id: EntityId(14),
                    block_id: None,
                    bus_id: Some(EntityId(5)),
                },
                bus_deficit_97,
                VariableRef::NonControllableGeneration {
                    source_id: EntityId(4),
                    block_id: None,
                },
            ],
        );
        let constraint_8 = generic_constraint(8, vec![bus_deficit_97]);
        let shift = |constraint_id: i32, program: ScalarExpr| ConstraintScenario {
            constraint_id: EntityId(constraint_id),
            active_when: None,
            endpoint_shift: Some(program),
        };
        let layer = ScenarioLayer {
            data_atoms: vec![
                (EntityId(500), bus_load_value(97, None)),
                (EntityId(501), bus_load_value(1, None)),
            ],
            availability_atoms: vec![(EntityId(502), capacity(98))],
            constraints: vec![
                shift(
                    7,
                    ScalarExpr::param(EntityId(500)) + ScalarExpr::param(EntityId(501)),
                ),
                shift(
                    8,
                    ScalarExpr::param(EntityId(502)) - ScalarExpr::param(EntityId(500)),
                ),
            ],
            ..ScenarioLayer::default()
        };

        let mut data = plant_14_case(vec![constraint_7, constraint_8], layer);
        data.hydros[0].name = "FURNAS".to_string();
        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let file = std::path::Path::new("constraints/generic_constraints.json");
        let errors: Vec<String> = ctx
            .errors()
            .into_iter()
            .map(|entry| {
                assert_eq!(entry.kind(), ErrorKind::InvalidReference, "{entry:?}");
                assert_eq!(entry.file, file, "{entry:?}");
                entry.message()
            })
            .collect();
        let c7 = "GenericConstraint 7 term";
        assert_eq!(
            errors,
            [
                format!("{c7}[0] references non-existent Hydro 99"),
                format!("{c7}[2] references non-existent Hydro 99"),
                format!(
                    "{c7}[3] references Bus (id=5), on which Hydro \"FURNAS\" (id=14) has no unit group, via field \
                     'bus_id'; a bus selector names one side of a split plant, not any bus in the \
                     system"
                ),
                format!("{c7}[4] references non-existent Bus 97"),
                format!("{c7}[5] references non-existent NonControllableSource 4"),
                "GenericConstraint 8 term[0] references non-existent Bus 97".to_string(),
                "GenericConstraint 7 data term bus_load_value(97) references non-existent Bus 97"
                    .to_string(),
                "GenericConstraint 8 data term bus_load_value(97) references non-existent Bus 97"
                    .to_string(),
                "GenericConstraint 8 hydro_availability(98) references non-existent Hydro 98"
                    .to_string(),
            ]
        );
        let warnings: Vec<String> = ctx
            .warnings()
            .into_iter()
            .map(|entry| {
                assert_eq!(entry.file, file, "{entry:?}");
                entry.message()
            })
            .collect();
        assert_eq!(
            warnings,
            [format!(
                "{c7}[1] references Contract 5 which is a stub entity with no LP effect"
            )]
        );
    }

    #[test]
    fn locator_matches_the_recorded_entity() {
        use crate::constraints::scenario::ConstraintScenario;
        use novomodelo_core::VariableRef;

        let constraint = generic_constraint(
            7,
            vec![
                VariableRef::HydroGeneration {
                    hydro_id: EntityId(14),
                    block_id: None,
                    bus_id: Some(EntityId(5)),
                },
                VariableRef::ContractImport {
                    contract_id: EntityId(5),
                    block_id: None,
                },
            ],
        );
        let layer = ScenarioLayer {
            data_atoms: vec![(EntityId(500), bus_load_value(97, None))],
            constraints: vec![ConstraintScenario {
                constraint_id: EntityId(7),
                active_when: None,
                endpoint_shift: Some(ScalarExpr::param(EntityId(500))),
            }],
            ..ScenarioLayer::default()
        };
        let mut data = plant_14_case(vec![constraint], layer);
        let mut hydro_2 = make_hydro(2, None);
        hydro_2.unit_groups = vec![make_unit_group(7, 42, 0.0, 100.0, 0.0, 100.0)];
        data.hydros.push(hydro_2);

        let mut ctx = ValidationContext::new();
        validate_referential_integrity(&data, &mut ctx);

        let mut located = Vec::new();
        for entry in ctx.errors().into_iter().chain(ctx.warnings()) {
            if let Some(locator) = entry.locator() {
                assert_eq!(Some(locator.to_string()), entry.entity, "{entry:?}");
                located.push(locator.clone());
            }
        }
        let expected = [
            EntityLocator::UnitGroup {
                hydro: hydro_label(&data.hydros, EntityId(2)),
                unit_group_id: 7,
            },
            EntityLocator::ConstraintTerm {
                constraint_id: 7,
                term_index: 0,
            },
            EntityLocator::ConstraintTerm {
                constraint_id: 7,
                term_index: 1,
            },
            EntityLocator::DataRead {
                constraint_id: Some(7),
                kind: DataReadKind::BusLoadValue,
                id: 97,
            },
        ];
        assert_eq!(located.len(), expected.len(), "{located:?}");
        for locator in expected {
            assert!(located.contains(&locator), "{locator:?} in {located:?}");
        }
    }

    #[test]
    fn referential_display_matches_the_pre_migration_text() {
        use ReferentialDiagnostic::{
            BusWithoutUnitGroup, GenericBoundReferenceWithoutRows, GenericBoundsInverted,
            GenericBoundsWithoutEndpoint, NcsBoundsInvalidStage, NcsFactorInvalidStage,
            UndeclaredEntity, UndeclaredStubContract, UndeclaredTermEntity, UndeclaredUnitGroup,
            UnknownCorrelationEntityType,
        };

        let table: [(ReferentialDiagnostic, &str, &str); 14] = [
            (
                UndeclaredEntity {
                    location: EntityLocator::Entity {
                        entity_type: "Line",
                        id: 5,
                    },
                    target_entity: "Bus",
                    id: 99,
                    field: "source_bus_id",
                },
                "referential.1",
                "Line 5 references non-existent Bus 99 via field 'source_bus_id'",
            ),
            (
                UndeclaredEntity {
                    location: EntityLocator::Row {
                        row_type: "HydroBoundsRow",
                        index: 3,
                    },
                    target_entity: "Hydro",
                    id: 42,
                    field: "hydro_id",
                },
                "referential.1",
                "HydroBoundsRow[3] references non-existent Hydro 42 via field 'hydro_id'",
            ),
            (
                UndeclaredEntity {
                    location: EntityLocator::UnitGroup {
                        hydro: EntityLabel::hydro("FURNAS", EntityId(5)),
                        unit_group_id: 2,
                    },
                    target_entity: "Bus",
                    id: 8,
                    field: "bus_id",
                },
                "referential.1",
                r#"Hydro "FURNAS" (id=5) unit group 2 references non-existent Bus 8 via field 'bus_id'"#,
            ),
            (
                UnknownCorrelationEntityType {
                    entity_type: "wind".to_owned(),
                },
                "referential.2",
                "unknown entity_type 'wind'; valid types are: inflow, load, ncs",
            ),
            (
                UndeclaredUnitGroup {
                    row: 2,
                    unit_group_id: 7,
                    hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                },
                "referential.3",
                "HydroUnitGroupBoundsRow[2] references non-existent unit group 7 of Hydro \
                 \"FURNAS\" (id=3) via field 'hydro_unit_group_id'; unit group ids are unique \
                 within a plant, not globally",
            ),
            (
                GenericBoundsWithoutEndpoint {
                    row: 1,
                    constraint_id: 4,
                },
                "referential.4",
                "GenericConstraintBoundsRow[1] on constraint 4 has neither bound_lower nor \
                 bound_upper: at least one endpoint is required",
            ),
            (
                GenericBoundsInverted {
                    row: 1,
                    constraint_id: 4,
                    bound_upper: 10.5,
                    bound_lower: 20.0,
                },
                "referential.5",
                "GenericConstraintBoundsRow[1] on constraint 4 has bound_upper=10.5 less than \
                 bound_lower=20: an inverted interval is not allowed",
            ),
            (
                GenericBoundReferenceWithoutRows { constraint_id: 4 },
                "referential.6",
                "GenericConstraint 4 declares a bound reference but has no activation rows in \
                 generic_constraint_bounds.parquet: the reference would apply to nothing",
            ),
            (
                NcsBoundsInvalidStage {
                    row: 3,
                    stage_id: 99,
                },
                "referential.7",
                "NcsBoundsRow[3] has invalid stage_id 99 (not a valid study stage)",
            ),
            (
                NcsFactorInvalidStage {
                    row: 3,
                    stage_id: 99,
                },
                "referential.8",
                "NcsFactorEntry[3] has invalid stage_id 99 (not a valid study stage)",
            ),
            (
                UndeclaredTermEntity {
                    location: EntityLocator::ConstraintTerm {
                        constraint_id: 7,
                        term_index: 2,
                    },
                    entity: "Hydro",
                    id: 99,
                },
                "referential.9",
                "GenericConstraint 7 term[2] references non-existent Hydro 99",
            ),
            (
                UndeclaredTermEntity {
                    location: EntityLocator::DataRead {
                        constraint_id: Some(8),
                        kind: DataReadKind::BusLoadValue,
                        id: 97,
                    },
                    entity: "Bus",
                    id: 97,
                },
                "referential.9",
                "GenericConstraint 8 data term bus_load_value(97) references non-existent Bus 97",
            ),
            (
                BusWithoutUnitGroup {
                    constraint_id: 7,
                    term_index: 3,
                    bus: EntityLabel::bus("SUDESTE", EntityId(5)),
                    hydro: EntityLabel::hydro("FURNAS", EntityId(14)),
                },
                "referential.10",
                "GenericConstraint 7 term[3] references Bus \"SUDESTE\" (id=5), on which Hydro \
                 \"FURNAS\" (id=14) has no unit group, via field 'bus_id'; a bus selector names \
                 one side of a split plant, not any bus in the system",
            ),
            (
                UndeclaredStubContract {
                    constraint_id: 7,
                    term_index: 1,
                    contract_id: 5,
                },
                "referential.11",
                "GenericConstraint 7 term[1] references Contract 5 which is a stub entity with \
                 no LP effect",
            ),
        ];

        for (diagnostic, id, text) in &table {
            assert_eq!(diagnostic.rule().id, *id, "{diagnostic:?}");
            assert_eq!(&diagnostic.to_string(), text, "{diagnostic:?}");
        }
        for (name, sample) in ReferentialDiagnostic::samples() {
            assert!(
                table.iter().any(|(diagnostic, _, _)| *diagnostic == sample),
                "sample {name} has no row in the oracle table"
            );
        }
    }

    #[test]
    fn entity_locator_display_matches_the_pre_migration_text() {
        let table: [(EntityLocator, &str); 13] = [
            (
                EntityLocator::Row {
                    row_type: "HydroBoundsRow",
                    index: 3,
                },
                "HydroBoundsRow[3]",
            ),
            (
                EntityLocator::Entity {
                    entity_type: "Line",
                    id: 5,
                },
                "Line 5",
            ),
            (
                EntityLocator::Entity {
                    entity_type: "NonControllableSource",
                    id: 4,
                },
                "NonControllableSource 4",
            ),
            (
                EntityLocator::Labelled {
                    label: EntityLabel::hydro("FURNAS", EntityId(5)),
                },
                r#"Hydro "FURNAS" (id=5)"#,
            ),
            (
                EntityLocator::UnitGroup {
                    hydro: EntityLabel::hydro("FURNAS", EntityId(5)),
                    unit_group_id: 2,
                },
                r#"Hydro "FURNAS" (id=5) unit group 2"#,
            ),
            (
                EntityLocator::CorrelationEntity {
                    entity_type: "inflow".into(),
                    id: 3,
                },
                "CorrelationEntity(inflow, 3)",
            ),
            (
                EntityLocator::BoundaryPlant {
                    collection: "hydros",
                    key: "hydro_id",
                    id: 7,
                },
                "hydros[hydro_id=7]",
            ),
            (
                EntityLocator::BoundaryPlant {
                    collection: "thermals",
                    key: "thermal_id",
                    id: 9,
                },
                "thermals[thermal_id=9]",
            ),
            (
                EntityLocator::ConstraintTerm {
                    constraint_id: 7,
                    term_index: 2,
                },
                "GenericConstraint 7 term[2]",
            ),
            (
                EntityLocator::DataRead {
                    constraint_id: Some(8),
                    kind: DataReadKind::BusLoadValue,
                    id: 97,
                },
                "GenericConstraint 8 data term bus_load_value(97)",
            ),
            (
                EntityLocator::DataRead {
                    constraint_id: Some(1),
                    kind: DataReadKind::HydroAvailability,
                    id: 98,
                },
                "GenericConstraint 1 hydro_availability(98)",
            ),
            (
                EntityLocator::DataRead {
                    constraint_id: None,
                    kind: DataReadKind::BusLoadValue,
                    id: 97,
                },
                "data term bus_load_value(97)",
            ),
            (
                EntityLocator::DataRead {
                    constraint_id: None,
                    kind: DataReadKind::HydroAvailability,
                    id: 5,
                },
                "hydro_availability(5)",
            ),
        ];

        for (locator, text) in table {
            assert_eq!(locator.to_string(), text, "{locator:?}");
        }
    }

    #[test]
    fn locator_shapes_display_the_recorded_english_entity() {
        let table = [
            (
                EntityLocator::NamedEntity {
                    entity_type: "Hydro",
                    name: "Furnas".into(),
                    id: 3,
                },
                "Hydro Furnas (id=3)",
            ),
            (
                EntityLocator::CorrelationGroup {
                    name: "sul".into(),
                    quoted: false,
                },
                "CorrelationGroup sul",
            ),
            (
                EntityLocator::CorrelationGroup {
                    name: "sul".into(),
                    quoted: true,
                },
                "CorrelationGroup 'sul'",
            ),
            (
                EntityLocator::CorrelationProfileGroup {
                    group: "g1".into(),
                    profile: "wet".into(),
                },
                "group 'g1' in profile 'wet'",
            ),
            (
                EntityLocator::ScenarioTransition {
                    source_id: 1,
                    target_id: 2,
                },
                "edge 1->2",
            ),
            (
                EntityLocator::ExternalScenarioEntity {
                    class: "inflow",
                    entity_id: 4,
                    stage_id: 2,
                },
                "inflow entity 4 stage 2",
            ),
            (
                EntityLocator::CorrelationEntity {
                    entity_type: "wind".into(),
                    id: 7,
                },
                "CorrelationEntity(wind, 7)",
            ),
            (
                EntityLocator::Entity {
                    entity_type: "stage",
                    id: 3,
                },
                "stage 3",
            ),
            (
                EntityLocator::Entity {
                    entity_type: "node",
                    id: 4,
                },
                "node 4",
            ),
        ];

        for (locator, text) in table {
            assert_eq!(locator.to_string(), text, "{locator:?}");
        }
    }
}
