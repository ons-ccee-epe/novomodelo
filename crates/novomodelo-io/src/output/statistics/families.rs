use arrow::datatypes::Schema;

use super::ColumnRule;
use crate::output::schemas::{
    ANTICIPATED_IN_TRANSIT_RULES, ANTICIPATED_LANES_RULES, BUSES_RULES, CONTRACTS_RULES,
    COSTS_RULES, EXCHANGES_RULES, GENERIC_VIOLATIONS_RULES, HYDRO_BUS_GENERATION_RULES,
    HYDROS_RULES, IN_TRANSIT_RULES, NON_CONTROLLABLES_RULES, PUMPING_STATIONS_RULES,
    SCENARIO_SUMMARY_RULES, THERMALS_RULES, build_anticipated_in_transit_schema,
    build_anticipated_lanes_schema, build_buses_schema, build_contracts_schema, build_costs_schema,
    build_exchanges_schema, build_generic_violations_schema, build_hydro_bus_generation_schema,
    build_hydros_schema, build_in_transit_schema, build_non_controllables_schema,
    build_pumping_stations_schema, build_thermals_schema, scenario_summary_schema,
};

/// Entity kinds whose bus is resolved from the study context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntityKind {
    Thermal,
    PumpingStation,
    Contract,
    NonControllable,
}

/// Where a family's `by_bus/` table takes the bus of each row from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BusSource {
    /// A key column of the family.
    RowColumn(&'static str),
    /// The bus owning the entity the row's entity key names.
    OwningBus(EntityKind),
}

/// How the raw rows of a family are laid out across scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RawLayout {
    /// One partition per scenario.
    ScenarioPartitions,
    /// One file with a row per scenario.
    ScenarioRows,
}

/// The raw tree a statistics table summarizes: the simulation scenarios, or the
/// forward passes of one training iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatisticsTree {
    Simulation,
    ForwardPasses,
}

/// The four statistics tables: per entity, summed per bus, summed over the system, and the scenario summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TableKind {
    Entity,
    ByBus,
    System,
    Summary,
}

impl TableKind {
    /// The key columns the table is sorted by, written with and recorded under.
    pub(crate) fn key_columns(self, family: &FamilyStatistics) -> &'static [&'static str] {
        match self {
            Self::Entity | Self::Summary => family.keys,
            Self::ByBus => &["stage_id", "block_id", "bus_id"],
            Self::System => &["stage_id", "block_id"],
        }
    }
}

/// Why a non-key column is dropped from the statistics output.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnExclusion {
    CodeColumn,
    BooleanColumn,
    WeightColumn,
}

impl ColumnExclusion {
    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::CodeColumn => "code_column",
            Self::BooleanColumn => "boolean_column",
            Self::WeightColumn => "weight_column",
        }
    }
}

/// Why a whole raw family has no statistics.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FamilyExclusion {
    BooleanFamily,
    SeedFamily,
    StateFamily,
    PathFamily,
    SolveDependentFamily,
}

impl FamilyExclusion {
    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::BooleanFamily => "boolean_family",
            Self::SeedFamily => "seed_family",
            Self::StateFamily => "state_family",
            Self::PathFamily => "path_family",
            Self::SolveDependentFamily => "solve_dependent_family",
        }
    }
}

/// What the statistics step reads of one raw family. Keys are declared, never
/// inferred from column types. A family has a statistics stage row exactly when
/// its keys include `block_id`.
pub(crate) struct FamilyStatistics {
    pub(crate) subpath: &'static str,
    pub(crate) schema: fn() -> Schema,
    pub(crate) layout: RawLayout,
    /// Identity columns, `stage_id` first unless the family has one row per scenario.
    pub(crate) keys: &'static [&'static str],
    /// Non-Float64 columns equal across scenarios, copied to the output.
    pub(crate) accompanying: &'static [&'static str],
    pub(crate) excluded: &'static [(&'static str, ColumnExclusion)],
    pub(crate) rules: &'static [ColumnRule],
    pub(crate) by_bus: Option<BusSource>,
    pub(crate) system: bool,
}

impl FamilyStatistics {
    /// The family's tables, in the order the engine hands them to its sink.
    pub(crate) fn table_kinds(&self) -> Vec<TableKind> {
        if self.layout == RawLayout::ScenarioRows {
            return vec![TableKind::Summary];
        }
        let mut kinds = vec![TableKind::Entity];
        if self.by_bus.is_some() {
            kinds.push(TableKind::ByBus);
        }
        if self.system {
            kinds.push(TableKind::System);
        }
        kinds
    }
}

pub(crate) const EXCLUDED_FAMILIES: &[(&str, FamilyExclusion)] = &[
    ("generic_activation", FamilyExclusion::BooleanFamily),
    ("transit_seed", FamilyExclusion::SeedFamily),
    ("inflow_lags", FamilyExclusion::StateFamily),
    ("paths", FamilyExclusion::PathFamily),
    ("fpha_active_planes", FamilyExclusion::SolveDependentFamily),
    ("cut_weights", FamilyExclusion::SolveDependentFamily),
];

pub(crate) const COSTS_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "costs",
    schema: build_costs_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id"],
    accompanying: &[],
    excluded: &[],
    rules: COSTS_RULES,
    by_bus: None,
    system: false,
};

pub(crate) const HYDROS_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "hydros",
    schema: build_hydros_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "hydro_id"],
    accompanying: &[],
    excluded: &[
        ("storage_binding_code", ColumnExclusion::CodeColumn),
        ("operative_state_code", ColumnExclusion::CodeColumn),
    ],
    rules: HYDROS_RULES,
    by_bus: None,
    system: true,
};

pub(crate) const HYDRO_BUS_GENERATION_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "hydro_bus_generation",
    schema: build_hydro_bus_generation_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "hydro_id", "bus_id"],
    accompanying: &[],
    excluded: &[],
    rules: HYDRO_BUS_GENERATION_RULES,
    by_bus: Some(BusSource::RowColumn("bus_id")),
    system: false,
};

pub(crate) const THERMALS_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "thermals",
    schema: build_thermals_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "thermal_id"],
    accompanying: &[],
    excluded: &[
        ("is_anticipated", ColumnExclusion::BooleanColumn),
        ("operative_state_code", ColumnExclusion::CodeColumn),
    ],
    rules: THERMALS_RULES,
    by_bus: Some(BusSource::OwningBus(EntityKind::Thermal)),
    system: true,
};

pub(crate) const EXCHANGES_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "exchanges",
    schema: build_exchanges_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "line_id"],
    accompanying: &[],
    excluded: &[("operative_state_code", ColumnExclusion::CodeColumn)],
    rules: EXCHANGES_RULES,
    by_bus: None,
    system: true,
};

pub(crate) const BUSES_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "buses",
    schema: build_buses_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "bus_id"],
    accompanying: &[],
    excluded: &[],
    rules: BUSES_RULES,
    by_bus: None,
    system: true,
};

pub(crate) const PUMPING_STATIONS_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "pumping_stations",
    schema: build_pumping_stations_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "pumping_station_id"],
    accompanying: &[],
    excluded: &[("operative_state_code", ColumnExclusion::CodeColumn)],
    rules: PUMPING_STATIONS_RULES,
    by_bus: Some(BusSource::OwningBus(EntityKind::PumpingStation)),
    system: true,
};

pub(crate) const CONTRACTS_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "contracts",
    schema: build_contracts_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "contract_id"],
    accompanying: &[],
    excluded: &[("operative_state_code", ColumnExclusion::CodeColumn)],
    rules: CONTRACTS_RULES,
    by_bus: Some(BusSource::OwningBus(EntityKind::Contract)),
    system: true,
};

pub(crate) const NON_CONTROLLABLES_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "non_controllables",
    schema: build_non_controllables_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "non_controllable_id"],
    accompanying: &[],
    excluded: &[("operative_state_code", ColumnExclusion::CodeColumn)],
    rules: NON_CONTROLLABLES_RULES,
    by_bus: Some(BusSource::OwningBus(EntityKind::NonControllable)),
    system: true,
};

pub(crate) const IN_TRANSIT_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "in_transit",
    schema: build_in_transit_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "hydro_id", "lag"],
    accompanying: &["arrival_start_date", "arrival_end_date"],
    excluded: &[],
    rules: IN_TRANSIT_RULES,
    by_bus: None,
    system: false,
};

pub(crate) const GENERIC_VIOLATIONS_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "violations/generic",
    schema: build_generic_violations_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "block_id", "constraint_id"],
    accompanying: &[],
    excluded: &[],
    rules: GENERIC_VIOLATIONS_RULES,
    by_bus: None,
    system: false,
};

pub(crate) const ANTICIPATED_LANES_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "anticipated_lanes",
    schema: build_anticipated_lanes_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "thermal_id", "delivery_start_date"],
    accompanying: &["delivery_end_date"],
    excluded: &[],
    rules: ANTICIPATED_LANES_RULES,
    by_bus: None,
    system: false,
};

pub(crate) const ANTICIPATED_IN_TRANSIT_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "anticipated_in_transit",
    schema: build_anticipated_in_transit_schema,
    layout: RawLayout::ScenarioPartitions,
    keys: &["stage_id", "thermal_id", "delivery_start_date"],
    accompanying: &["delivery_end_date"],
    excluded: &[],
    rules: ANTICIPATED_IN_TRANSIT_RULES,
    by_bus: None,
    system: false,
};

pub(crate) const SCENARIO_SUMMARY_STATISTICS: FamilyStatistics = FamilyStatistics {
    subpath: "scenario_summary",
    schema: scenario_summary_schema,
    layout: RawLayout::ScenarioRows,
    keys: &[],
    accompanying: &[],
    excluded: &[("probability", ColumnExclusion::WeightColumn)],
    rules: SCENARIO_SUMMARY_RULES,
    by_bus: None,
    system: false,
};

pub(crate) const STATISTICS_FAMILIES: &[FamilyStatistics] = &[
    COSTS_STATISTICS,
    HYDROS_STATISTICS,
    HYDRO_BUS_GENERATION_STATISTICS,
    THERMALS_STATISTICS,
    EXCHANGES_STATISTICS,
    BUSES_STATISTICS,
    PUMPING_STATIONS_STATISTICS,
    CONTRACTS_STATISTICS,
    NON_CONTROLLABLES_STATISTICS,
    IN_TRANSIT_STATISTICS,
    GENERIC_VIOLATIONS_STATISTICS,
    ANTICIPATED_LANES_STATISTICS,
    ANTICIPATED_IN_TRANSIT_STATISTICS,
    SCENARIO_SUMMARY_STATISTICS,
];

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use arrow::datatypes::DataType;

    use super::{
        ANTICIPATED_IN_TRANSIT_STATISTICS, ANTICIPATED_LANES_STATISTICS, BUSES_STATISTICS,
        BusSource, CONTRACTS_STATISTICS, COSTS_STATISTICS, ColumnExclusion, EXCHANGES_STATISTICS,
        EXCLUDED_FAMILIES, EntityKind, FamilyStatistics, GENERIC_VIOLATIONS_STATISTICS,
        HYDRO_BUS_GENERATION_STATISTICS, HYDROS_STATISTICS, IN_TRANSIT_STATISTICS,
        NON_CONTROLLABLES_STATISTICS, PUMPING_STATIONS_STATISTICS, RawLayout,
        SCENARIO_SUMMARY_STATISTICS, STATISTICS_FAMILIES, THERMALS_STATISTICS, TableKind,
    };
    use crate::output::simulation_writer::simulation_family_subpaths;
    use crate::output::statistics::{BlockRule, EntityRule};
    use crate::test_support::column_classes::{
        ColumnClass, HYDRO_COLUMN_CLASSES, THERMAL_COLUMN_CLASSES,
    };

    fn excluded_names(family: &FamilyStatistics) -> Vec<&'static str> {
        family.excluded.iter().map(|&(name, _)| name).collect()
    }

    fn family(subpath: &str) -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|f| f.subpath == subpath)
            .expect("the subpath is registered")
    }

    fn rule_of(subpath: &str, column: &str) -> Option<(BlockRule, EntityRule)> {
        let rule = family(subpath).rules.iter().find(|r| r.column == column)?;
        Some((rule.block, rule.entity))
    }

    #[test]
    fn every_float64_column_of_an_included_family_has_one_rule() {
        for family in STATISTICS_FAMILIES {
            let schema = (family.schema)();
            let excluded = excluded_names(family);
            for field in schema.fields() {
                if *field.data_type() != DataType::Float64
                    || excluded.contains(&field.name().as_str())
                {
                    continue;
                }
                let count = family
                    .rules
                    .iter()
                    .filter(|r| r.column == field.name())
                    .count();
                assert_eq!(
                    count,
                    1,
                    "{}: {} has {count} rules",
                    family.subpath,
                    field.name()
                );
            }
            for rule in family.rules {
                assert!(
                    schema
                        .field_with_name(rule.column)
                        .is_ok_and(|f| *f.data_type() == DataType::Float64)
                        && !excluded.contains(&rule.column),
                    "{}: rule for {} names no included Float64 column",
                    family.subpath,
                    rule.column
                );
            }
        }
    }

    #[test]
    fn every_other_column_is_a_key_an_accompanying_or_an_excluded_column() {
        for family in STATISTICS_FAMILIES {
            let schema = (family.schema)();
            let excluded = excluded_names(family);
            for name in family
                .keys
                .iter()
                .chain(family.accompanying)
                .chain(&excluded)
            {
                assert!(
                    schema.field_with_name(name).is_ok(),
                    "{}: {name} is not a schema column",
                    family.subpath
                );
            }
            for field in schema.fields() {
                let name = field.name().as_str();
                if *field.data_type() == DataType::Float64
                    || name == "scenario_id"
                    || name == "node_id"
                {
                    continue;
                }
                let roles = [
                    family.keys.contains(&name),
                    family.accompanying.contains(&name),
                    excluded.contains(&name),
                ];
                assert_eq!(
                    roles.iter().filter(|&&r| r).count(),
                    1,
                    "{}: {name} must be exactly one of key, accompanying, excluded",
                    family.subpath
                );
            }
        }
    }

    #[test]
    fn included_and_excluded_families_cover_every_simulation_family_once() {
        let included: Vec<&str> = STATISTICS_FAMILIES
            .iter()
            .map(|f| f.subpath)
            .filter(|&s| s != "scenario_summary")
            .collect();
        let excluded: Vec<&str> = EXCLUDED_FAMILIES
            .iter()
            .map(|&(s, _)| s)
            .filter(|&s| s != "paths")
            .collect();
        let shared: Vec<&&str> = included.iter().filter(|s| excluded.contains(s)).collect();
        assert!(shared.is_empty(), "in both lists: {shared:?}");
        let mut union: Vec<&str> = included.into_iter().chain(excluded).collect();
        union.sort_unstable();
        let mut simulation: Vec<&str> = simulation_family_subpaths().collect();
        simulation.sort_unstable();
        assert_eq!(union, simulation);
    }

    #[test]
    fn stage_rules_belong_to_families_with_a_block_key() {
        for family in STATISTICS_FAMILIES {
            for rule in family.rules {
                let reads_stage_row = matches!(
                    rule.block,
                    BlockRule::Stage | BlockRule::StageElseHoursWeightedMean
                );
                assert!(
                    !reads_stage_row || family.keys.contains(&"block_id"),
                    "{}.{} reads a stage row without a block key",
                    family.subpath,
                    rule.column
                );
                assert!(
                    rule.block != BlockRule::StageElseHoursWeightedMean
                        || rule.entity != EntityRule::Sum,
                    "{}.{} combines 'stage, else hwm' with an entity sum",
                    family.subpath,
                    rule.column
                );
            }
        }
    }

    #[test]
    fn the_stage_level_and_mode_dependent_rows_carry_their_published_rules() {
        use BlockRule::{NotAggregated, Stage, StageElseHoursWeightedMean as StageElseHwm, Sum};
        use EntityRule::NotAggregated as NoEntity;

        let generic = |column| rule_of("violations/generic", column);
        assert_eq!(generic("slack_value"), Some((NotAggregated, NoEntity)));
        assert_eq!(generic("slack_cost"), Some((Sum, NoEntity)));
        for column in [
            "equivalent_productivity_mw_per_m3s",
            "accumulated_productivity_mw_per_m3s",
            "integrated_equivalent_productivity_mw_per_m3s",
            "integrated_accumulated_productivity_mw_per_m3s",
            "storage_violation_below_hm3",
            "filling_target_violation_hm3",
            "storage_final_hm3",
        ] {
            assert_eq!(
                rule_of("hydros", column),
                Some((Stage, NoEntity)),
                "{column}"
            );
        }
        for column in ["water_value_per_hm3", "evaporation_m3s"] {
            assert_eq!(
                rule_of("hydros", column),
                Some((StageElseHwm, NoEntity)),
                "{column}"
            );
        }
        for column in ["anticipated_committed_mw", "anticipated_decision_mw"] {
            assert_eq!(
                rule_of("thermals", column),
                Some((Stage, NoEntity)),
                "{column}"
            );
        }
        let costs = family("costs").rules;
        assert!(!costs.is_empty());
        for rule in costs {
            assert_eq!(
                (rule.block, rule.entity),
                (Stage, NoEntity),
                "costs.{}",
                rule.column
            );
        }
    }

    #[test]
    fn the_dual_export_columns_carry_their_published_rules() {
        use BlockRule::{
            HoursWeightedMean as Hwm, NotAggregated, Stage,
            StageElseHoursWeightedMean as StageElseHwm,
        };
        use EntityRule::{NotAggregated as NoEntity, Sum as EntitySum};

        let table: &[(&str, &[&str], BlockRule, EntityRule)] = &[
            (
                "hydros",
                &[
                    "min_outflow_marginal_cost_per_hm3",
                    "max_outflow_benefit_per_hm3",
                    "min_turbined_marginal_cost_per_hm3",
                    "max_turbined_benefit_per_hm3",
                    "min_generation_marginal_cost_per_mwh",
                    "max_generation_benefit_per_mwh",
                ],
                Hwm,
                NoEntity,
            ),
            (
                "hydros",
                &[
                    "min_storage_marginal_cost_per_hm3",
                    "max_storage_benefit_per_hm3",
                    "filling_target_marginal_cost_per_hm3",
                ],
                Stage,
                NoEntity,
            ),
            (
                "hydros",
                &["evaporation_marginal_cost_per_hm3"],
                StageElseHwm,
                NoEntity,
            ),
            (
                "hydro_bus_generation",
                &[
                    "min_turbined_marginal_cost_per_hm3",
                    "max_turbined_benefit_per_hm3",
                    "min_generation_marginal_cost_per_mwh",
                    "max_generation_benefit_per_mwh",
                ],
                Hwm,
                NoEntity,
            ),
            (
                "thermals",
                &[
                    "min_generation_marginal_cost_per_mwh",
                    "max_generation_benefit_per_mwh",
                ],
                Hwm,
                NoEntity,
            ),
            (
                "thermals",
                &[
                    "anticipated_decision_benefit_per_mwh",
                    "anticipated_committed_benefit_per_mwh",
                ],
                Stage,
                NoEntity,
            ),
            (
                "exchanges",
                &["direct_capacity_mw", "reverse_capacity_mw"],
                Hwm,
                EntitySum,
            ),
            (
                "exchanges",
                &[
                    "loading_percent",
                    "direct_exchange_benefit_per_mwh",
                    "reverse_exchange_benefit_per_mwh",
                ],
                Hwm,
                NoEntity,
            ),
            (
                "in_transit",
                &["in_transit_water_value_per_hm3"],
                NotAggregated,
                NoEntity,
            ),
            (
                "violations/generic",
                &["bound_lower_marginal_cost", "bound_upper_benefit"],
                NotAggregated,
                NoEntity,
            ),
            (
                "anticipated_lanes",
                &["anticipated_decision_benefit_per_mwh"],
                NotAggregated,
                NoEntity,
            ),
            (
                "anticipated_in_transit",
                &["committed_mw", "committed_benefit_per_mwh"],
                NotAggregated,
                NoEntity,
            ),
        ];
        for &(subpath, columns, block, entity) in table {
            for &column in columns {
                assert_eq!(
                    rule_of(subpath, column),
                    Some((block, entity)),
                    "{subpath}.{column}"
                );
            }
        }

        let in_transit = family("anticipated_in_transit");
        assert_eq!(
            in_transit.keys,
            ["stage_id", "thermal_id", "delivery_start_date"]
        );
        assert_eq!(in_transit.accompanying, ["delivery_end_date"]);
        assert_eq!(in_transit.rules.len(), 2);
    }

    #[test]
    fn the_spillage_split_columns_carry_their_published_rules() {
        let table: &[(&[&str], EntityRule)] = &[
            (
                &["turbinable_spillage_m3s", "non_turbinable_spillage_m3s"],
                EntityRule::NotAggregated,
            ),
            (
                &[
                    "spillage_energy_mw",
                    "turbinable_spillage_energy_mw",
                    "non_turbinable_spillage_energy_mw",
                ],
                EntityRule::Sum,
            ),
        ];
        for &(columns, entity) in table {
            for &column in columns {
                assert_eq!(
                    rule_of("hydros", column),
                    Some((BlockRule::HoursWeightedMean, entity)),
                    "hydros.{column}"
                );
            }
        }
    }

    #[test]
    fn hydros_and_thermals_rules_read_the_rows_their_column_classes_name() {
        let tables = [
            ("hydros", HYDRO_COLUMN_CLASSES),
            ("thermals", THERMAL_COLUMN_CLASSES),
        ];
        for (subpath, classes) in tables {
            for rule in family(subpath).rules {
                let class = classes
                    .iter()
                    .find(|&&(name, _)| name == rule.column)
                    .map(|&(_, class)| class);
                let consistent = matches!(
                    (rule.block, class),
                    (
                        BlockRule::Stage,
                        Some(ColumnClass::Stage | ColumnClass::Storage)
                    ) | (
                        BlockRule::StageElseHoursWeightedMean,
                        Some(ColumnClass::ModeDependent)
                    ) | (
                        BlockRule::Sum | BlockRule::HoursWeightedMean,
                        Some(ColumnClass::Block)
                    ) | (BlockRule::NotAggregated, Some(_))
                );
                assert!(
                    consistent,
                    "{subpath}.{}: rule '{}' on class {class:?}",
                    rule.column, rule.block
                );
            }
        }
    }

    #[test]
    fn the_layout_bus_source_and_system_flag_follow_the_keys_and_rules() {
        for family in STATISTICS_FAMILIES {
            match family.layout {
                RawLayout::ScenarioRows => assert!(family.keys.is_empty(), "{}", family.subpath),
                RawLayout::ScenarioPartitions => {
                    assert_eq!(family.keys.first(), Some(&"stage_id"), "{}", family.subpath);
                }
            }
            match family.by_bus {
                Some(BusSource::RowColumn(column)) => assert!(
                    family.keys.contains(&column),
                    "{}: bus column {column} is not a key",
                    family.subpath
                ),
                Some(BusSource::OwningBus(kind)) => {
                    let entity_key = match kind {
                        EntityKind::Thermal => "thermal_id",
                        EntityKind::PumpingStation => "pumping_station_id",
                        EntityKind::Contract => "contract_id",
                        EntityKind::NonControllable => "non_controllable_id",
                    };
                    assert!(family.keys.contains(&entity_key), "{}", family.subpath);
                }
                None => {}
            }
            let has_entity_sum = family.rules.iter().any(|r| r.entity == EntityRule::Sum);
            assert_eq!(
                family.by_bus.is_some() || family.system,
                has_entity_sum,
                "{}: aggregation targets and entity sums disagree",
                family.subpath
            );
        }
    }

    #[test]
    fn table_kinds_follow_the_layout_bus_source_and_system_flag() {
        use TableKind::{ByBus, Entity, Summary, System};
        assert_eq!(COSTS_STATISTICS.table_kinds(), [Entity]);
        assert_eq!(HYDROS_STATISTICS.table_kinds(), [Entity, System]);
        assert_eq!(
            HYDRO_BUS_GENERATION_STATISTICS.table_kinds(),
            [Entity, ByBus]
        );
        assert_eq!(THERMALS_STATISTICS.table_kinds(), [Entity, ByBus, System]);
        assert_eq!(SCENARIO_SUMMARY_STATISTICS.table_kinds(), [Summary]);

        let named = [
            COSTS_STATISTICS,
            HYDROS_STATISTICS,
            HYDRO_BUS_GENERATION_STATISTICS,
            THERMALS_STATISTICS,
            EXCHANGES_STATISTICS,
            BUSES_STATISTICS,
            PUMPING_STATIONS_STATISTICS,
            CONTRACTS_STATISTICS,
            NON_CONTROLLABLES_STATISTICS,
            IN_TRANSIT_STATISTICS,
            GENERIC_VIOLATIONS_STATISTICS,
            ANTICIPATED_LANES_STATISTICS,
            ANTICIPATED_IN_TRANSIT_STATISTICS,
            SCENARIO_SUMMARY_STATISTICS,
        ];
        let subpaths = |families: &[FamilyStatistics]| -> Vec<&'static str> {
            families.iter().map(|f| f.subpath).collect()
        };
        assert_eq!(subpaths(STATISTICS_FAMILIES), subpaths(&named));
    }

    #[test]
    fn exclusion_tokens_are_the_published_vocabulary() {
        let columns: Vec<&str> = [
            ColumnExclusion::CodeColumn,
            ColumnExclusion::BooleanColumn,
            ColumnExclusion::WeightColumn,
        ]
        .iter()
        .map(|e| e.token())
        .collect();
        assert_eq!(columns, ["code_column", "boolean_column", "weight_column"]);
        let families: Vec<&str> = EXCLUDED_FAMILIES.iter().map(|&(_, e)| e.token()).collect();
        assert_eq!(
            families,
            [
                "boolean_family",
                "seed_family",
                "state_family",
                "path_family",
                "solve_dependent_family",
                "solve_dependent_family",
            ]
        );
    }
}
