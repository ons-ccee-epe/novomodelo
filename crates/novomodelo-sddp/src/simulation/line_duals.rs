//! The price of each line's active flow bounds, written into its `exchanges` rows.

use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::indexer::{BlockIdx, LineSys};
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::thermal_duals::per_hour;
use crate::simulation::types::SimulationExchangeResult;

/// Write the reduced costs of each line's direct- and reverse-flow columns into
/// `exchanges`, laid out as `extract_exchanges` builds them: one run of
/// `geometry.n_blks` rows per line, in system order. Left `None` when `duals`
/// does not export the `exchange_benefit` family.
pub(crate) fn fill_exchange_benefit_duals(
    exchanges: &mut [SimulationExchangeResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    duals: &DualsExportConfig,
) {
    let n_blks = spec.geometry.n_blks;
    if !duals.exports(DualFamily::ExchangeBenefit) || n_blks == 0 || view.reduced_costs.is_empty() {
        return;
    }
    debug_assert_eq!(exchanges.len(), spec.entity_counts.line_ids.len() * n_blks);
    for (l, rows) in exchanges.chunks_exact_mut(n_blks).enumerate() {
        let line = LineSys::new(l);
        for (b, row) in rows.iter_mut().enumerate() {
            let blk = BlockIdx::new(b);
            let hours = spec.block_hours[b];
            let price =
                |col: usize| per_hour(view.reduced_costs[col], spec.cost_scale_factor, hours);
            row.direct_flow_bounds_dual = Some(price(spec.geometry.line_fwd_col(line, blk)));
            row.reverse_flow_bounds_dual = Some(price(spec.geometry.line_rev_col(line, blk)));
        }
    }
}
