//! The per-stage inputs simulation needs to evaluate each hydro's tailrace.

use std::sync::Arc;

use novomodelo_core::{Hydro, is_exact_zero};

use crate::fpha_fitting::ProductionFunction;
use crate::hydro_models::ProductionModelSet;
use crate::inflow_method::InflowNonNegativityMethod;
use crate::lp::builder::ResolvedTailraceLateral;
use crate::setup::lp_build_inputs::resolve_tailrace_lateral;
use crate::simulation::types::SimulationHydroResult;

/// Each hydro's fitted production function per stage and its tailrace lateral
/// terms, resolved by the stage LP's own resolver.
#[derive(Debug, Clone, Default)]
pub struct SimulationTailrace {
    production_functions: Vec<Vec<Option<Arc<ProductionFunction>>>>,
    lateral: Vec<ResolvedTailraceLateral>,
}

impl SimulationTailrace {
    /// Copies each hydro's production-function handles stage-major (`[t][h]`)
    /// and resolves its lateral terms.
    pub(crate) fn build(production: &ProductionModelSet, hydros: &[Hydro]) -> Self {
        let production_functions = (0..production.n_stages())
            .map(|t| {
                (0..hydros.len())
                    .map(|h| production.fpha_production_function(h, t).cloned())
                    .collect()
            })
            .collect();
        Self {
            production_functions,
            lateral: resolve_tailrace_lateral(hydros),
        }
    }

    /// Stage `t`'s production function per hydro; empty out of range.
    pub(crate) fn stage(&self, t: usize) -> &[Option<Arc<ProductionFunction>>] {
        self.production_functions.get(t).map_or(&[], Vec::as_slice)
    }

    /// Each hydro's lateral terms, in system order.
    pub(crate) fn lateral(&self) -> &[ResolvedTailraceLateral] {
        &self.lateral
    }
}

/// Writes the tailrace flow, tailrace level and net head of every hydro with a
/// production function into its block rows, from the same lateral terms the
/// stage LP's plane rows carry. Each hydro owns `n_blks + 1` rows, its stage row
/// first. Hydros without a function, and rows with an absent input, keep `None`.
pub(crate) fn fill_tailrace_quantities(
    hydros: &mut [SimulationHydroResult],
    n_blks: usize,
    stage_functions: &[Option<Arc<ProductionFunction>>],
    lateral: &[ResolvedTailraceLateral],
    inflow_method: InflowNonNegativityMethod,
) {
    if stage_functions.is_empty() {
        return;
    }
    let stride = n_blks + 1;
    debug_assert_eq!(hydros.len(), stage_functions.len() * stride);
    let truncates = inflow_method.truncates();
    for (h, function) in stage_functions.iter().enumerate() {
        let Some(function) = function else {
            continue;
        };
        let terms = &lateral[h];
        'blocks: for b in 0..n_blks {
            let stage = &hydros[h * stride];
            let own = &hydros[h * stride + 1 + b];
            let (Some(q), Some(own_spillage)) = (own.turbined_m3s, own.spillage_m3s) else {
                continue;
            };
            let storage = (
                own.storage_initial_hm3.or(stage.storage_initial_hm3),
                own.storage_final_hm3.or(stage.storage_final_hm3),
            );
            debug_assert!(
                storage.0.is_some() && storage.1.is_some(),
                "hydro position {h} block {b}: neither the block row nor the stage row holds the storage"
            );
            let (Some(storage_initial), Some(storage_final)) = storage else {
                continue;
            };
            let v = f64::midpoint(storage_initial, storage_final);
            let mut lateral_flow = terms.own_outflow_factor * own_spillage;
            for &(j, factor) in &terms.outflow {
                if is_exact_zero(factor) {
                    continue;
                }
                let release = &hydros[j.get() * stride + 1 + b];
                let (Some(turbined), Some(spillage)) = (release.turbined_m3s, release.spillage_m3s)
                else {
                    continue 'blocks;
                };
                lateral_flow += factor * (turbined + spillage);
            }
            for &(k, factor) in &terms.incremental_inflow {
                if is_exact_zero(factor) {
                    continue;
                }
                let source = &hydros[k.get() * stride];
                let Some(incremental) = source.incremental_inflow_m3s else {
                    continue 'blocks;
                };
                let inflow = if truncates {
                    let Some(slack) = source.inflow_nonnegativity_slack_m3s else {
                        continue 'blocks;
                    };
                    incremental + slack
                } else {
                    incremental
                };
                lateral_flow += factor * inflow;
            }
            let tailrace_flow = function.tailrace_flow(q, lateral_flow);
            let net_head = function.net_head(v, q, lateral_flow);
            let row = &mut hydros[h * stride + 1 + b];
            row.tailrace_flow_m3s = Some(tailrace_flow);
            row.tailrace_level_m = Some(function.tailrace_level(tailrace_flow));
            row.net_head_m = Some(net_head);
        }
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::entities::hydro::TailraceFlow;
    use novomodelo_core::{EntityId, EntityLabel, HydraulicLossesModel, TailraceModel};
    use novomodelo_io::extensions::HydroGeometryRow;

    use super::*;
    use crate::fpha_fitting::{ForebayTable, TailraceSource};
    use crate::hydro_models::ResolvedProductionModel;
    use crate::lp::indexer::HydroSys;
    use crate::test_support::minimal_hydros;

    const N_STAGES: usize = 2;

    fn production_function() -> Arc<ProductionFunction> {
        let rows: Vec<HydroGeometryRow> = [(0.0, 380.0), (1_000.0, 400.0)]
            .into_iter()
            .map(|(volume_hm3, height_m)| HydroGeometryRow {
                hydro_id: 0.into(),
                volume_hm3,
                height_m,
                area_km2: 0.0,
            })
            .collect();
        Arc::new(
            ProductionFunction::new(
                ForebayTable::new(&rows, EntityLabel::hydro("H0", EntityId(1)))
                    .expect("valid VHA curve"),
                TailraceSource::Entity(None),
                None,
                None,
                500.0,
                "H0".to_owned(),
            )
            .with_own_outflow_factor(1.2),
        )
    }

    #[test]
    fn build_keeps_stage_major_functions_and_lateral() {
        let mut hydros = minimal_hydros(1);
        hydros[0].tailrace_flow = TailraceFlow {
            own_outflow_factor: 1.2,
            ..TailraceFlow::default()
        };
        let function = production_function();
        let production = ProductionModelSet::new(
            vec![vec![
                ResolvedProductionModel::ConstantProductivity {
                    productivity: 1.0
                };
                N_STAGES
            ]],
            &hydros,
            N_STAGES,
        )
        .with_fpha_production_functions(vec![vec![Some(Arc::clone(&function)); N_STAGES]]);

        let lookup = SimulationTailrace::build(&production, &hydros);

        assert_eq!(lookup.stage(0).len(), 1);
        assert!(lookup.stage(0)[0].is_some());
        assert_eq!(lookup.lateral()[0].own_outflow_factor, 1.2);
        assert!(lookup.stage(99).is_empty());
    }

    #[test]
    fn default_lookup_is_empty() {
        let lookup = SimulationTailrace::default();

        assert!(lookup.stage(0).is_empty());
        assert!(lookup.lateral().is_empty());
    }

    fn closed_form_function() -> Arc<ProductionFunction> {
        let rows: Vec<HydroGeometryRow> = [(0.0, 100.0), (1_000.0, 200.0)]
            .into_iter()
            .map(|(volume_hm3, height_m)| HydroGeometryRow {
                hydro_id: 0.into(),
                volume_hm3,
                height_m,
                area_km2: 0.0,
            })
            .collect();
        Arc::new(
            ProductionFunction::new(
                ForebayTable::new(&rows, EntityLabel::hydro("H0", EntityId(1)))
                    .expect("valid VHA curve"),
                TailraceSource::Entity(Some(TailraceModel::Polynomial {
                    coefficients: vec![10.0, 0.001],
                })),
                Some(&HydraulicLossesModel::Constant { value_m: 1.0 }),
                None,
                500.0,
                "H0".to_owned(),
            )
            .with_own_outflow_factor(1.2),
        )
    }

    fn lateral(outflow_factor: f64) -> Vec<ResolvedTailraceLateral> {
        vec![
            ResolvedTailraceLateral {
                own_outflow_factor: 1.2,
                outflow: vec![(HydroSys::new(1), outflow_factor)],
                incremental_inflow: vec![(HydroSys::new(0), 0.3)],
            },
            ResolvedTailraceLateral::undeclared(),
        ]
    }

    fn empty_row(block_id: Option<u32>) -> SimulationHydroResult {
        SimulationHydroResult {
            stage_id: 0,
            block_id,
            hydro_id: 0,
            turbined_m3s: None,
            spillage_m3s: None,
            evaporation_m3s: None,
            diverted_inflow_m3s: None,
            diverted_outflow_m3s: None,
            incremental_inflow_m3s: None,
            total_inflow_m3s: None,
            storage_initial_hm3: None,
            storage_final_hm3: None,
            generation_mw: None,
            equivalent_productivity_mw_per_m3s: None,
            accumulated_productivity_mw_per_m3s: None,
            incremental_inflow_energy_mw: None,
            stored_energy_initial_mwh: None,
            stored_energy_final_mwh: None,
            spillage_cost: None,
            water_value_per_hm3: None,
            storage_binding_code: None,
            operative_state_code: None,
            turbined_slack_m3s: None,
            outflow_slack_below_m3s: None,
            outflow_slack_above_m3s: None,
            generation_slack_mw: None,
            fpha_violation_mw: None,
            storage_violation_below_hm3: None,
            filling_target_violation_hm3: None,
            evaporation_violation_pos_m3s: None,
            evaporation_violation_neg_m3s: None,
            inflow_nonnegativity_slack_m3s: None,
            water_withdrawal_violation_pos_m3s: None,
            water_withdrawal_violation_neg_m3s: None,
            integrated_equivalent_productivity_mw_per_m3s: None,
            integrated_accumulated_productivity_mw_per_m3s: None,
            stored_energy_initial_mw: None,
            stored_energy_final_mw: None,
            tailrace_flow_m3s: None,
            tailrace_level_m: None,
            net_head_m: None,
            limit_prices: novomodelo_io::output::simulation_writer::HydroLimitPrices::default(),
            spillage_split: novomodelo_io::output::simulation_writer::HydroSpillageSplit::default(),
        }
    }

    type BlockInput = (f64, f64, Option<(f64, f64)>);

    /// One plant's rows: the stage row, then a row per block.
    fn plant_rows(
        inflow: f64,
        slack: f64,
        stage_storage: Option<(f64, f64)>,
        blocks: &[BlockInput],
    ) -> Vec<SimulationHydroResult> {
        let mut stage = empty_row(None);
        stage.incremental_inflow_m3s = Some(inflow);
        stage.inflow_nonnegativity_slack_m3s = Some(slack);
        stage.storage_initial_hm3 = stage_storage.map(|s| s.0);
        stage.storage_final_hm3 = stage_storage.map(|s| s.1);
        let mut rows = vec![stage];
        for (b, &(turbined, spillage, storage)) in blocks.iter().enumerate() {
            let mut row = empty_row(Some(u32::try_from(b).expect("small block index")));
            row.turbined_m3s = Some(turbined);
            row.spillage_m3s = Some(spillage);
            row.storage_initial_hm3 = storage.map(|s| s.0);
            row.storage_final_hm3 = storage.map(|s| s.1);
            rows.push(row);
        }
        rows
    }

    fn fixture_rows(slack: f64) -> Vec<SimulationHydroResult> {
        let mut rows = plant_rows(50.0, slack, Some((400.0, 600.0)), &[(100.0, 20.0, None)]);
        rows.extend(plant_rows(0.0, 0.0, None, &[(80.0, 40.0, None)]));
        rows
    }

    fn fill(
        rows: &mut [SimulationHydroResult],
        n_blks: usize,
        lateral: &[ResolvedTailraceLateral],
        method: InflowNonNegativityMethod,
    ) {
        fill_tailrace_quantities(
            rows,
            n_blks,
            &[Some(closed_form_function()), None],
            lateral,
            method,
        );
    }

    #[test]
    fn closed_form_tailrace_quantities() {
        let mut rows = fixture_rows(0.0);

        fill(&mut rows, 1, &lateral(0.5), InflowNonNegativityMethod::None);

        let flow = 1.2 * 100.0 + 1.2 * 20.0 + 0.5 * 120.0 + 0.3 * 50.0;
        let level = 10.0 + 0.001 * flow;
        assert_eq!(rows[1].tailrace_flow_m3s, Some(219.0));
        assert_eq!(rows[1].tailrace_flow_m3s, Some(flow));
        assert_eq!(rows[1].tailrace_level_m, Some(level));
        assert_eq!(rows[1].net_head_m, Some(150.0 - level - 1.0));
        for row in [&rows[0], &rows[2], &rows[3]] {
            assert_eq!(row.tailrace_flow_m3s, None);
            assert_eq!(row.tailrace_level_m, None);
            assert_eq!(row.net_head_m, None);
        }
    }

    #[test]
    fn truncation_adds_the_inflow_slack_to_the_influencing_inflow() {
        for (method, expected) in [
            (InflowNonNegativityMethod::Truncation, 219.0 + 0.3 * 5.0),
            (
                InflowNonNegativityMethod::TruncationWithPenalty,
                219.0 + 0.3 * 5.0,
            ),
            (InflowNonNegativityMethod::Penalty, 219.0),
            (InflowNonNegativityMethod::None, 219.0),
        ] {
            let mut rows = fixture_rows(5.0);

            fill(&mut rows, 1, &lateral(0.5), method);

            assert_eq!(rows[1].tailrace_flow_m3s, Some(expected), "{method:?}");
        }
    }

    #[test]
    fn a_zero_factor_skips_the_influencing_plant() {
        let mut rows = fixture_rows(0.0);
        rows[3].turbined_m3s = Some(f64::NAN);
        rows[3].spillage_m3s = Some(f64::NAN);

        fill(&mut rows, 1, &lateral(0.0), InflowNonNegativityMethod::None);

        assert!(rows[1].tailrace_flow_m3s.is_some_and(f64::is_finite));
    }

    #[test]
    fn an_empty_stage_leaves_every_row_untouched() {
        let lookup = SimulationTailrace::default();
        let mut rows = fixture_rows(0.0);

        fill_tailrace_quantities(
            &mut rows,
            1,
            lookup.stage(0),
            lookup.lateral(),
            InflowNonNegativityMethod::None,
        );

        assert!(rows.iter().all(|row| {
            row.tailrace_flow_m3s.is_none()
                && row.tailrace_level_m.is_none()
                && row.net_head_m.is_none()
        }));
    }

    #[test]
    fn each_block_reads_its_own_rows_of_every_plant() {
        let mut rows = plant_rows(
            50.0,
            0.0,
            Some((400.0, 600.0)),
            &[(100.0, 20.0, None), (60.0, 10.0, None)],
        );
        rows.extend(plant_rows(
            0.0,
            0.0,
            None,
            &[(80.0, 40.0, None), (10.0, 10.0, None)],
        ));

        fill(&mut rows, 2, &lateral(0.5), InflowNonNegativityMethod::None);

        assert_eq!(
            rows[1].tailrace_flow_m3s,
            Some(1.2 * 100.0 + 1.2 * 20.0 + 0.5 * 120.0 + 0.3 * 50.0)
        );
        assert_eq!(
            rows[2].tailrace_flow_m3s,
            Some(1.2 * 60.0 + 1.2 * 10.0 + 0.5 * 20.0 + 0.3 * 50.0)
        );
        assert_eq!(
            rows[2].net_head_m,
            Some(150.0 - rows[2].tailrace_level_m.expect("filled") - 1.0)
        );
    }

    /// derived: tailrace flow 219, level 10.219 and net head 150 - level - 1 at
    /// storage midpoint 500, from the closed-form fixture.
    #[test]
    fn tailrace_reads_storage_from_the_row_that_holds_it() {
        let flow: f64 = 1.2 * 100.0 + 1.2 * 20.0 + 0.5 * 120.0 + 0.3 * 50.0;
        let level: f64 = 10.0 + 0.001 * flow;
        let on_stage = {
            let mut rows = plant_rows(50.0, 0.0, Some((400.0, 600.0)), &[(100.0, 20.0, None)]);
            rows.extend(plant_rows(0.0, 0.0, None, &[(80.0, 40.0, None)]));
            rows
        };
        let on_block = {
            let mut rows = plant_rows(
                50.0,
                0.0,
                Some((0.0, 0.0)),
                &[(100.0, 20.0, Some((400.0, 600.0)))],
            );
            rows.extend(plant_rows(0.0, 0.0, None, &[(80.0, 40.0, None)]));
            rows
        };

        for mut rows in [on_stage, on_block] {
            fill(&mut rows, 1, &lateral(0.5), InflowNonNegativityMethod::None);

            assert_eq!(
                rows[1].tailrace_flow_m3s.map(f64::to_bits),
                Some(flow.to_bits())
            );
            assert_eq!(
                rows[1].tailrace_level_m.map(f64::to_bits),
                Some(level.to_bits())
            );
            assert_eq!(
                rows[1].net_head_m.map(f64::to_bits),
                Some((150.0 - level - 1.0).to_bits())
            );
        }
    }
}
