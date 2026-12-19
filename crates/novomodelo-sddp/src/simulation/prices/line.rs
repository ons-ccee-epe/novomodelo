//! The marginal benefit of each line's capacity, written into its `exchanges` rows.

use crate::lp::indexer::{BlockIdx, LineSys};
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::{per_hour, split_signed};
use crate::simulation::types::SimulationExchangeResult;

/// Write the capacity prices of each line's direct- and reverse-flow columns into
/// `exchanges`, laid out as `extract_exchanges` builds them: one run of
/// `geometry.n_blks` rows per line, in system order. Left `None` where the row has
/// no capacity, outside the line's window.
pub(crate) fn fill_exchange_benefits(
    exchanges: &mut [SimulationExchangeResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
) {
    let n_blks = spec.geometry.n_blks;
    if n_blks == 0 {
        return;
    }
    debug_assert_eq!(exchanges.len(), spec.entity_counts.line_ids.len() * n_blks);
    for (l, rows) in exchanges.chunks_exact_mut(n_blks).enumerate() {
        let line = LineSys::new(l);
        for (b, row) in rows.iter_mut().enumerate() {
            if row.capacity.is_none() {
                continue;
            }
            let blk = BlockIdx::new(b);
            let hours = spec.block_hours[b];
            let benefit = |col: usize| {
                split_signed(per_hour(
                    view.reduced_costs[col],
                    spec.cost_scale_factor,
                    hours,
                ))
                .1
            };
            row.direct_exchange_benefit_per_mwh =
                Some(benefit(spec.geometry.line_fwd_col(line, blk)));
            row.reverse_exchange_benefit_per_mwh =
                Some(benefit(spec.geometry.line_rev_col(line, blk)));
        }
    }
}
