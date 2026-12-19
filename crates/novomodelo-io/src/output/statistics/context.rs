//! Study facts the statistics need once setup is gone.

use novomodelo_core::{EntityId, StageId, System};

use super::families::EntityKind;
use crate::output::simulation_writer::StudyBlockHours;

/// Block hours and entity-to-owning-bus maps captured from the `System`, so the
/// statistics run without it.
#[derive(Debug, Clone)]
pub struct StatisticsContext {
    block_hours: StudyBlockHours,
    thermal_buses: Vec<(i32, i32)>,
    pumping_station_buses: Vec<(i32, i32)>,
    contract_buses: Vec<(i32, i32)>,
    non_controllable_buses: Vec<(i32, i32)>,
}

fn sorted_buses<T>(entities: &[T], ids: impl Fn(&T) -> (EntityId, EntityId)) -> Vec<(i32, i32)> {
    let mut buses: Vec<(i32, i32)> = entities
        .iter()
        .map(|e| {
            let (id, bus_id) = ids(e);
            (id.0, bus_id.0)
        })
        .collect();
    buses.sort_unstable();
    buses
}

impl StatisticsContext {
    /// Captures the context of `system`.
    #[must_use]
    pub fn new(system: &System) -> Self {
        Self {
            block_hours: StudyBlockHours::new(system),
            thermal_buses: sorted_buses(system.thermals(), |e| (e.id, e.bus_id)),
            pumping_station_buses: sorted_buses(system.pumping_stations(), |e| (e.id, e.bus_id)),
            contract_buses: sorted_buses(system.contracts(), |e| (e.id, e.bus_id)),
            non_controllable_buses: sorted_buses(system.non_controllable_sources(), |e| {
                (e.id, e.bus_id)
            }),
        }
    }

    /// Hours of block `block_id` of the study stage declared as `stage_id`.
    pub(crate) fn block_hours(&self, stage_id: i32, block_id: i32) -> Option<f64> {
        let block = usize::try_from(block_id).ok()?;
        let pos = self.block_hours.study_pos(StageId(stage_id))?;
        self.block_hours.hours(pos, block)
    }

    /// Declared id of the bus owning entity `entity_id` of `kind`.
    pub(crate) fn owning_bus(&self, kind: EntityKind, entity_id: i32) -> Option<i32> {
        let buses = match kind {
            EntityKind::Thermal => &self.thermal_buses,
            EntityKind::PumpingStation => &self.pumping_station_buses,
            EntityKind::Contract => &self.contract_buses,
            EntityKind::NonControllable => &self.non_controllable_buses,
        };
        buses
            .binary_search_by_key(&entity_id, |&(id, _)| id)
            .ok()
            .map(|i| buses[i].1)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::test_support::output::simulation::{make_hydro, make_stage};
    use crate::test_support::{
        make_bus_with_deficit, make_contract, make_ncs, make_pumping_station, make_thermal,
    };
    use novomodelo_core::{Block, Stage, SystemBuilder};

    const STUDY_HOURS: [(i32, &[f64]); 2] = [(0, &[744.0, 100.0, 50.0]), (1, &[300.0, 420.0])];

    fn stage_over(id: i32, hours: &[f64]) -> Stage {
        let mut stage = make_stage(id, hours[0]);
        for (i, h) in hours.iter().enumerate().skip(1) {
            stage.blocks.push(Block {
                index: i,
                name: format!("B{i}"),
                duration_hours: *h,
            });
        }
        stage
    }

    fn context() -> StatisticsContext {
        let mut pre_study = make_stage(-1, 0.0);
        pre_study.blocks.clear();
        let stages = std::iter::once(pre_study)
            .chain(STUDY_HOURS.iter().map(|(id, hours)| stage_over(*id, hours)))
            .collect();
        let owned = [(7, 10), (2, 20), (5, 30)];
        let system = SystemBuilder::new()
            .buses(vec![
                make_bus_with_deficit(10, 1000.0),
                make_bus_with_deficit(20, 1000.0),
                make_bus_with_deficit(30, 1000.0),
            ])
            .hydros(vec![make_hydro(1), make_hydro(2)])
            .thermals(
                owned
                    .map(|(id, bus)| {
                        let mut t = make_thermal(id, 0.0, 10.0);
                        t.bus_id = EntityId::from(bus);
                        t
                    })
                    .to_vec(),
            )
            .pumping_stations(
                owned
                    .map(|(id, bus)| make_pumping_station(id, bus, 1, 2))
                    .to_vec(),
            )
            .contracts(owned.map(|(id, bus)| make_contract(id, bus)).to_vec())
            .non_controllable_sources(owned.map(|(id, bus)| make_ncs(id, bus)).to_vec())
            .stages(stages)
            .build()
            .expect("test system must be valid");
        StatisticsContext::new(&system)
    }

    #[test]
    fn block_hours_follow_the_simulation_writer_lookup() {
        let context = context();
        for (stage_id, hours) in STUDY_HOURS {
            for (block, expected) in hours.iter().enumerate() {
                let block_id = i32::try_from(block).expect("small block index");
                assert_eq!(context.block_hours(stage_id, block_id), Some(*expected));
            }
        }
    }

    #[test]
    fn owning_buses_are_found_whatever_the_declaration_order() {
        let context = context();
        for (id, bus) in [(2, 20), (5, 30), (7, 10)] {
            for kind in [
                EntityKind::Thermal,
                EntityKind::PumpingStation,
                EntityKind::Contract,
                EntityKind::NonControllable,
            ] {
                assert_eq!(context.owning_bus(kind, id), Some(bus), "{kind:?} {id}");
            }
        }
    }

    #[test]
    fn unknown_entities_and_blocks_have_no_entry() {
        let context = context();
        assert_eq!(context.owning_bus(EntityKind::Thermal, 3), None);
        assert_eq!(context.block_hours(5, 0), None);
        assert_eq!(context.block_hours(-1, 0), None);
        assert_eq!(context.block_hours(0, -1), None);
        assert_eq!(context.block_hours(0, 3), None);
        assert_eq!(context.block_hours(1, 2), None);
    }
}
