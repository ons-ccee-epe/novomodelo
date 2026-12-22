//! Splits a hydro block's spillage into the part the plant could have turbined and
//! the rest, and prices the three parts in MW.
//!
//! The room of a cell is `max(0, ū − q)`; where the cell has a generation column
//! and the stage's equivalent productivity ρeq is positive it is also at most
//! `max(0, ḡ − g) / ρeq`. The plant room R is the sum of the cell rooms, at most
//! `max(0, P_q − Q)` and, where the converting productivity `ρ_conv` is positive and
//! `P_g` is finite, at most `max(0, P_g − G) / ρ_conv`. `P_q` and `P_g` are the limits of the
//! plant's turbined-flow and generation cap rows, infinite where it has none.
//!
//! With spillage S, the turbinable part is `q_t = min(max(min(S, R), 0), max(S, 0))`
//! and the non-turbinable part is `S − q_t`, with no tolerance snap. The energies are
//! `ρeq·S`, `ρeq·q_t` and `ρeq·(S − q_t)`. The FPHA deviation is part of none of them.
//!
//! The limits come from the stage template's column and row upper bounds, unscaled.
//!
//! Pinned by `split_follows_the_binding_limit_in_each_closed_form_case` and
//! `split_parts_stay_in_range_and_add_to_the_spillage`.

use novomodelo_io::output::simulation_writer::HydroSpillageSplit;

use super::extraction::{HydroReverseLookup, SolutionView, StageExtractionSpec};
use super::types::SimulationHydroResult;
use crate::lp::indexer::{BlockIdx, FphaCellLocal, HydroCell, HydroSys};

/// Generation limit of a cell with a generation column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GenerationLimit {
    /// Upper bound of the cell's generation column, in MW.
    pub(crate) upper_mw: f64,
    /// Generation of the cell, in MW.
    pub(crate) generation_mw: f64,
}

/// Limits and solution of one cell in one block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CellLimits {
    /// Upper bound of the cell's turbined-flow column, in m³/s.
    pub(crate) turbine_upper_m3s: f64,
    /// Turbined flow of the cell, in m³/s.
    pub(crate) turbined_m3s: f64,
    /// Generation limit, where the cell has a generation column.
    pub(crate) generation: Option<GenerationLimit>,
}

/// Plant-level solution of one block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BlockFlows {
    /// Spillage, in m³/s.
    pub(crate) spillage_m3s: f64,
    /// Turbined flow of the plant, in m³/s.
    pub(crate) turbined_m3s: f64,
    /// Generation of the plant, in MW.
    pub(crate) generation_mw: f64,
}

/// Plant-level limits of one block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PlantLimits {
    /// Sum of the cell turbinable rooms, in m³/s.
    pub(crate) cell_room_m3s: f64,
    /// Limit of the turbined-flow cap row, in m³/s; infinite without one.
    pub(crate) turbine_cap_m3s: f64,
    /// Limit of the generation cap row, in MW; infinite without one.
    pub(crate) generation_cap_mw: f64,
    /// Converting productivity `ρ_conv` of the generation cap, in MW per m³/s.
    pub(crate) generation_productivity: f64,
}

/// Turbinable room of one cell, in m³/s.
pub(crate) fn cell_turbinable_room(cell: CellLimits, equivalent_productivity: f64) -> f64 {
    let turbine_room = (cell.turbine_upper_m3s - cell.turbined_m3s).max(0.0);
    match cell.generation {
        Some(limit) if equivalent_productivity > 0.0 => turbine_room
            .min((limit.upper_mw - limit.generation_mw).max(0.0) / equivalent_productivity),
        _ => turbine_room,
    }
}

/// The five split values of one block row, all `Some`.
pub(crate) fn split_spillage(
    flows: BlockFlows,
    limits: PlantLimits,
    equivalent_productivity: f64,
) -> HydroSpillageSplit {
    let turbine_room = (limits.turbine_cap_m3s - flows.turbined_m3s).max(0.0);
    let generation_room = if limits.generation_productivity > 0.0
        && limits.generation_cap_mw.is_finite()
    {
        (limits.generation_cap_mw - flows.generation_mw).max(0.0) / limits.generation_productivity
    } else {
        f64::INFINITY
    };
    let room = limits.cell_room_m3s.min(turbine_room).min(generation_room);
    let spillage = flows.spillage_m3s;
    let turbinable = spillage.min(room).max(0.0).min(spillage.max(0.0));
    let non_turbinable = spillage - turbinable;
    HydroSpillageSplit {
        turbinable_spillage_m3s: Some(turbinable),
        non_turbinable_spillage_m3s: Some(non_turbinable),
        spillage_energy_mw: Some(equivalent_productivity * spillage),
        turbinable_spillage_energy_mw: Some(equivalent_productivity * turbinable),
        non_turbinable_spillage_energy_mw: Some(equivalent_productivity * non_turbinable),
    }
}

/// Plant `h`'s limits at block `blk`, from the solved primal and the template's upper bounds, unscaled.
pub(crate) fn plant_turbinable_room(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    lookup: &HydroReverseLookup,
    template_col_upper: &[f64],
    h: HydroSys,
    blk: BlockIdx,
    equivalent_productivity: f64,
) -> PlantLimits {
    let geometry = spec.geometry;
    let fpha_cell_start =
        lookup.fpha[h.get()].map(|local| lookup.fpha_cell_local_start[local.get()]);
    let cells = spec.hydro_cell_index.cells_of(h);
    let first_cell = cells.start;
    let mut cell_room_m3s = 0.0;
    for c in cells {
        let tcol = geometry.turbine_col(HydroCell::new(c), blk);
        let generation = fpha_cell_start.map(|start| {
            let gcol = geometry.generation_col(FphaCellLocal::new(start + (c - first_cell)), blk);
            GenerationLimit {
                upper_mw: template_col_upper[gcol] * spec.col_scale_factor(gcol),
                generation_mw: view.primal[gcol],
            }
        });
        let cell = CellLimits {
            turbine_upper_m3s: template_col_upper[tcol] * spec.col_scale_factor(tcol),
            turbined_m3s: view.primal[tcol],
            generation,
        };
        cell_room_m3s += cell_turbinable_room(cell, equivalent_productivity);
    }
    let unscaled_row_upper = |row: usize| spec.template_row_upper[row] / spec.row_scale_factor(row);
    let (turbine_cap_m3s, generation_cap_mw) = match lookup.plant_cap[h.get()] {
        Some(local) => (
            unscaled_row_upper(geometry.plant_max_turbine_row(local, blk)),
            unscaled_row_upper(geometry.plant_max_generation_row(local, blk)),
        ),
        None => (f64::INFINITY, f64::INFINITY),
    };
    let generation_productivity = if fpha_cell_start.is_some() {
        equivalent_productivity
    } else {
        spec.hydro_productivities[h.get()]
    };
    PlantLimits {
        cell_room_m3s,
        turbine_cap_m3s,
        generation_cap_mw,
        generation_productivity,
    }
}

/// Fills the five spillage-split values of every block row from the row's own flows.
pub(crate) fn fill_spillage_split(
    hydros: &mut [SimulationHydroResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    lookup: &HydroReverseLookup,
    template_col_upper: &[f64],
) {
    let n_hydros = spec.entity_counts.hydro_ids.len();
    let n_blks = spec.geometry.n_blks;
    let stride = n_blks + 1;
    debug_assert_eq!(hydros.len(), n_hydros * stride);
    for h in 0..n_hydros {
        let rho_eq = spec
            .energy_conversion
            .conversion(h, spec.stage_index)
            .equivalent_productivity_mw_per_m3s;
        for b in 0..n_blks {
            let row = &mut hydros[h * stride + 1 + b];
            let (Some(spillage_m3s), Some(turbined_m3s), Some(generation_mw)) =
                (row.spillage_m3s, row.turbined_m3s, row.generation_mw)
            else {
                continue;
            };
            let limits = plant_turbinable_room(
                view,
                spec,
                lookup,
                template_col_upper,
                HydroSys::new(h),
                BlockIdx::new(b),
                rho_eq,
            );
            row.spillage_split = split_spillage(
                BlockFlows {
                    spillage_m3s,
                    turbined_m3s,
                    generation_mw,
                },
                limits,
                rho_eq,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use proptest::test_runner::RngSeed;

    use super::{
        BlockFlows, CellLimits, GenerationLimit, HydroSpillageSplit, PlantLimits,
        cell_turbinable_room, split_spillage,
    };

    const INF: f64 = f64::INFINITY;
    const ULP_30: f64 = 1.0 / 1_073_741_824.0;

    fn flows(spillage_m3s: f64, turbined_m3s: f64, generation_mw: f64) -> BlockFlows {
        BlockFlows {
            spillage_m3s,
            turbined_m3s,
            generation_mw,
        }
    }

    fn limits(
        cell_room_m3s: f64,
        turbine_cap_m3s: f64,
        generation_cap_mw: f64,
        generation_productivity: f64,
    ) -> PlantLimits {
        PlantLimits {
            cell_room_m3s,
            turbine_cap_m3s,
            generation_cap_mw,
            generation_productivity,
        }
    }

    fn values(split: &HydroSpillageSplit) -> [f64; 5] {
        [
            split.turbinable_spillage_m3s,
            split.non_turbinable_spillage_m3s,
            split.spillage_energy_mw,
            split.turbinable_spillage_energy_mw,
            split.non_turbinable_spillage_energy_mw,
        ]
        .map(|v| v.unwrap_or(f64::NAN))
    }

    fn assert_bits(got: &HydroSpillageSplit, expected: [f64; 5], case: &str) {
        let got = values(got).map(f64::to_bits);
        let expected = expected.map(f64::to_bits);
        assert_eq!(got, expected, "{case}");
    }

    #[test]
    fn split_follows_the_binding_limit_in_each_closed_form_case() {
        let rho = 2.0;
        let cases = [
            (
                "spillage binds",
                flows(3.0, 1.0, 10.0),
                limits(8.0, 10.0, 100.0, 2.0),
                [3.0, 0.0, 6.0, 6.0, 0.0],
            ),
            (
                "cell room binds",
                flows(10.0, 0.0, 0.0),
                limits(4.0, INF, INF, 2.0),
                [4.0, 6.0, 20.0, 8.0, 12.0],
            ),
            (
                "turbine cap binds",
                flows(10.0, 6.0, 0.0),
                limits(8.0, 9.0, INF, 2.0),
                [3.0, 7.0, 20.0, 6.0, 14.0],
            ),
            (
                "generation cap binds",
                flows(10.0, 0.0, 6.0),
                limits(8.0, INF, 10.0, 4.0),
                [1.0, 9.0, 20.0, 2.0, 18.0],
            ),
            (
                "zero spillage",
                flows(0.0, 1.0, 1.0),
                limits(8.0, 10.0, 10.0, 2.0),
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            (
                "round-off negative spillage",
                flows(-1e-12, 0.0, 0.0),
                limits(8.0, INF, INF, 2.0),
                [0.0, -1e-12, -2e-12, 0.0, -2e-12],
            ),
            (
                "turbined flow above the cap by a tolerance",
                flows(5.0, 4.0 + ULP_30, 0.0),
                limits(8.0, 4.0, INF, 2.0),
                [0.0, 5.0, 10.0, 0.0, 10.0],
            ),
        ];
        for (
            case,
            flows,
            limits,
            [
                turbinable,
                non_turbinable,
                energy,
                turbinable_energy,
                non_turbinable_energy,
            ],
        ) in cases
        {
            assert_bits(
                &split_spillage(flows, limits, rho),
                [
                    turbinable,
                    non_turbinable,
                    energy,
                    turbinable_energy,
                    non_turbinable_energy,
                ],
                case,
            );
        }
    }

    fn cap() -> impl Strategy<Value = f64> {
        prop_oneof![Just(INF), 0.0..=1e4_f64]
    }

    fn productivity() -> impl Strategy<Value = f64> {
        prop_oneof![Just(0.0_f64), 0.01..=10.0_f64]
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 2048,
            rng_seed: RngSeed::Fixed(42),
            ..ProptestConfig::default()
        })]

        #[test]
        fn split_parts_stay_in_range_and_add_to_the_spillage(
            spillage in -1e-9..=1e4_f64,
            turbined in 0.0..=1e4_f64,
            generation in 0.0..=1e4_f64,
            cell_room in 0.0..=1e4_f64,
            turbine_cap in cap(),
            generation_cap in cap(),
            conv in productivity(),
            equivalent in productivity(),
        ) {
            let split = split_spillage(
                flows(spillage, turbined, generation),
                limits(cell_room, turbine_cap, generation_cap, conv),
                equivalent,
            );
            let [q_t, non, energy, energy_t, energy_nt] = values(&split);
            prop_assert!(values(&split).iter().all(|v| v.is_finite()));
            prop_assert!(q_t >= 0.0 && q_t <= spillage.max(0.0));
            prop_assert!(q_t <= cell_room);
            prop_assert!(q_t <= (turbine_cap - turbined).max(0.0));
            prop_assert_eq!(non.to_bits(), (spillage - q_t).to_bits());
            prop_assert_eq!(energy.to_bits(), (equivalent * spillage).to_bits());
            prop_assert!((q_t + non - spillage).abs() <= 1e-12 * spillage.abs().max(1.0));
            prop_assert!((energy_t + energy_nt - energy).abs() <= 1e-12 * energy.abs().max(1.0));
        }
    }

    #[test]
    fn generation_room_converts_with_its_own_productivity() {
        let at = |conv, equivalent| {
            split_spillage(
                flows(100.0, 0.0, 10.0),
                limits(100.0, INF, 18.0, conv),
                equivalent,
            )
        };
        let split = at(2.0, 1.5);
        assert_eq!(values(&split)[0].to_bits(), 4.0_f64.to_bits());
        assert_eq!(values(&split)[3].to_bits(), 6.0_f64.to_bits());
        let swapped = at(1.5, 2.0);
        assert_eq!(values(&swapped)[0].to_bits(), (8.0_f64 / 1.5).to_bits());
    }

    #[test]
    fn zero_productivity_adds_no_generation_limit() {
        let flows = flows(5.0, 4.0, 10.0);
        let split = split_spillage(flows, limits(3.0, 10.0, 11.0, 0.0), 2.0);
        assert_eq!(values(&split)[0].to_bits(), 3.0_f64.to_bits());
        let split = split_spillage(flows, limits(3.0, 10.0, 11.0, 2.0), 0.0);
        let [_, _, total_mw, turbinable_mw, rest_mw] = values(&split);
        assert_eq!([total_mw, turbinable_mw, rest_mw], [0.0; 3]);
        assert!(values(&split).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cell_room_of_an_fpha_cell_is_the_tighter_of_its_two_limits() {
        let cell = |upper, q, generation| CellLimits {
            turbine_upper_m3s: upper,
            turbined_m3s: q,
            generation,
        };
        let gen_limit = |upper_mw, generation_mw| {
            Some(GenerationLimit {
                upper_mw,
                generation_mw,
            })
        };
        let room = |cell, rho| cell_turbinable_room(cell, rho).to_bits();
        assert_eq!(
            room(cell(10.0, 2.0, gen_limit(6.0, 4.0)), 2.0),
            1.0_f64.to_bits()
        );
        assert_eq!(
            room(cell(3.0, 2.0, gen_limit(100.0, 0.0)), 2.0),
            1.0_f64.to_bits()
        );
        assert_eq!(room(cell(10.0, 2.0, None), 2.0), 8.0_f64.to_bits());
        assert_eq!(
            room(cell(10.0, 2.0, gen_limit(6.0, 4.0)), 0.0),
            8.0_f64.to_bits()
        );
        assert_eq!(
            room(cell(10.0, 10.0 + ULP_30, gen_limit(6.0, 4.0)), 2.0),
            0.0_f64.to_bits()
        );
    }
}
