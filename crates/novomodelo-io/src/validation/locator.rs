use std::fmt;

use novomodelo_core::EntityLabel;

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

impl From<EntityLabel> for EntityLocator {
    fn from(label: EntityLabel) -> Self {
        Self::Labelled { label }
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::{EntityId, EntityLabel};

    use super::{DataReadKind, EntityLocator};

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
                EntityLabel::hydro("FURNAS", EntityId(5)).into(),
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
