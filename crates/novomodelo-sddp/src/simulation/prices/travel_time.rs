//! The water value of each transit bucket, read from its definition row.

use crate::lp::builder::RowFamily;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::types::SimulationTransitBucketResult;

/// Sets each bucket's `in_transit_water_value_per_hm3` from the dual of its
/// definition row; a lag without a row stays `None`. One walk serves both lists:
/// `buckets` and the rows follow `StateSpace::transit_bucket_column_order`. A
/// volume row: the dual is not divided by hours.
pub(crate) fn fill_transit_water_values(
    buckets: &mut [SimulationTransitBucketResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
) {
    let geometry = spec.geometry;
    let entities = &geometry.sparse_row_entities.transit_bucket;
    let rows = geometry.row_family(RowFamily::TransitBucketDefinition);
    debug_assert_eq!(rows.len(), entities.len());
    let mut rows = rows.zip(entities).peekable();
    for bucket in buckets {
        bucket.in_transit_water_value_per_hm3 = rows
            .next_if(|&(_, &(hydro, lag))| {
                spec.entity_counts.hydro_ids[hydro.get()] == bucket.hydro_id
                    && lag == bucket.lag as usize
            })
            .map(|(row, _)| view.dual[row] * spec.cost_scale_factor);
    }
    debug_assert!(rows.next().is_none(), "every bucket row has its bucket");
}
