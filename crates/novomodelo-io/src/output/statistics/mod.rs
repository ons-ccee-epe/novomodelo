//! Cross-scenario statistics of the simulation outputs.

mod estimators;
mod families;
mod rules;

#[cfg(test)]
pub(crate) use families::STATISTICS_FAMILIES;
pub(crate) use families::{AggregatedTable, FamilyStatistics, StatisticsTree};
pub(crate) use rules::{BlockRule, ColumnRule, EntityRule};
