//! Resolution of `penalty_overrides_bus_deficit` rows into the per-`(bus,
//! stage, block, segment)` deficit depth overlay: a stage-wide row sets the
//! stage layer's cell, a block row the block layer's, and rows carry depth only,
//! so the base curve keeps owning cost and every cell without a row inherits
//! the curve's depth. Validation upstream guarantees complete keys over known
//! buses, study stages and in-range blocks.

use std::collections::HashMap;

use novomodelo_core::{Bus, DeficitDepthOverride, EntityId, ResolvedDeficitDepths};

use crate::constraints::BusDeficitOverrideRow;

/// Build the resolved bus deficit depth overlay from parsed override rows; each
/// row is one independent cell write, so row order does not matter, and no rows
/// give the empty overlay.
///
/// `buses` must be in canonical order. A row naming no bus, stage or base
/// segment, or a block outside the stage, is skipped silently.
// implicit_hasher: callers pass a concrete `HashMap`; a `BuildHasher` generic buys nothing.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn resolve_bus_deficit(
    buses: &[Bus],
    n_stages: usize,
    stage_index: &HashMap<i32, usize>,
    rows: &[BusDeficitOverrideRow],
    blocks_per_stage: &[usize],
) -> ResolvedDeficitDepths {
    if rows.is_empty() {
        return ResolvedDeficitDepths::empty();
    }
    let max_blocks = blocks_per_stage.iter().copied().max().unwrap_or(0);
    let segment_counts: Vec<usize> = buses.iter().map(|bus| bus.deficit_segments.len()).collect();
    let mut table = ResolvedDeficitDepths::new(&segment_counts, n_stages, max_blocks);
    let bus_position: HashMap<EntityId, usize> = buses
        .iter()
        .enumerate()
        .map(|(position, bus)| (bus.id, position))
        .collect();

    for row in rows {
        let Some((bus, stage, seg)) = row_target(row, &bus_position, stage_index) else {
            continue;
        };
        let depth = row.depth_mw.map_or(
            DeficitDepthOverride::Unbounded,
            DeficitDepthOverride::Capped,
        );
        match row.block_id {
            None => {
                if let Some(cell) = table.stage_override_mut(bus, stage, seg) {
                    *cell = depth;
                }
            }
            Some(block_id) => {
                let Ok(block) = usize::try_from(block_id) else {
                    continue;
                };
                if blocks_per_stage
                    .get(stage)
                    .is_none_or(|&n_blocks| block >= n_blocks)
                {
                    continue;
                }
                if let Some(cell) = table.block_override_mut(bus, stage, block, seg) {
                    *cell = depth;
                }
            }
        }
    }

    table
}

/// Resolve a row's `(bus_idx, stage_idx, seg)` target; `None` skips the row.
fn row_target(
    row: &BusDeficitOverrideRow,
    bus_position: &HashMap<EntityId, usize>,
    stage_index: &HashMap<i32, usize>,
) -> Option<(usize, usize, usize)> {
    let &bus = bus_position.get(&row.bus_id)?;
    let &stage = stage_index.get(&row.stage_id)?;
    let seg = usize::try_from(row.segment_index).ok()?;
    Some((bus, stage, seg))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::HashMap;

    use novomodelo_core::{Bus, DeficitDepthOverride, EntityId, ResolvedDeficitDepths};

    use super::resolve_bus_deficit;
    use crate::constraints::BusDeficitOverrideRow;
    use crate::test_support::make_bus_with_segments;

    const BLOCKS_PER_STAGE: [usize; 2] = [2, 2];

    fn si(n: usize) -> HashMap<i32, usize> {
        (0..n).map(|i| (i32::try_from(i).unwrap(), i)).collect()
    }

    fn buses() -> Vec<Bus> {
        vec![make_bus_with_segments(1, 2), make_bus_with_segments(2, 3)]
    }

    fn row(
        bus: i32,
        stage: i32,
        block: Option<i32>,
        segment_index: i32,
        depth_mw: Option<f64>,
    ) -> BusDeficitOverrideRow {
        BusDeficitOverrideRow {
            bus_id: EntityId::from(bus),
            stage_id: stage,
            block_id: block,
            segment_index,
            depth_mw,
        }
    }

    fn cell(
        table: &ResolvedDeficitDepths,
        bus: usize,
        stage: usize,
        block: usize,
        seg: usize,
    ) -> DeficitDepthOverride {
        table.override_at_block(bus, stage, block, seg)
    }

    /// Bus 1 at stage id 0 stage-wide, and at stage id 1 block 1, in parser order.
    fn valid_rows() -> Vec<BusDeficitOverrideRow> {
        vec![
            row(1, 0, None, 0, Some(250.0)),
            row(1, 0, None, 1, None),
            row(1, 1, Some(1), 0, Some(400.0)),
            row(1, 1, Some(1), 1, None),
        ]
    }

    fn resolve(rows: &[BusDeficitOverrideRow]) -> ResolvedDeficitDepths {
        resolve_bus_deficit(&buses(), 2, &si(2), rows, &BLOCKS_PER_STAGE)
    }

    #[test]
    fn stage_row_sets_every_block_of_its_stage() {
        let table = resolve(&valid_rows());
        for block in 0..2 {
            assert_eq!(
                cell(&table, 0, 0, block, 0),
                DeficitDepthOverride::Capped(250.0)
            );
            assert_eq!(
                cell(&table, 0, 0, block, 1),
                DeficitDepthOverride::Unbounded
            );
        }
    }

    #[test]
    fn block_row_sets_only_its_block() {
        let table = resolve(&valid_rows());
        assert_eq!(
            cell(&table, 0, 1, 1, 0),
            DeficitDepthOverride::Capped(400.0)
        );
        assert_eq!(cell(&table, 0, 1, 1, 1), DeficitDepthOverride::Unbounded);
        assert_eq!(cell(&table, 0, 1, 0, 0), DeficitDepthOverride::Inherit);
    }

    #[test]
    fn bus_without_rows_inherits_its_base_curve() {
        let table = resolve(&valid_rows());
        for seg in 0..3 {
            for stage in 0..2 {
                for block in 0..2 {
                    assert_eq!(
                        cell(&table, 1, stage, block, seg),
                        DeficitDepthOverride::Inherit
                    );
                }
            }
        }
    }

    #[test]
    fn unresolvable_rows_are_skipped() {
        let mut rows = valid_rows();
        rows.extend([
            row(9, 0, None, 0, Some(1.0)),
            row(1, 7, None, 0, Some(1.0)),
            row(1, 0, Some(5), 0, Some(1.0)),
            row(1, 0, Some(-1), 0, Some(1.0)),
            row(1, 0, None, 3, Some(1.0)),
            row(1, 0, None, -1, Some(1.0)),
        ]);
        assert_eq!(resolve(&rows), resolve(&valid_rows()));
    }

    #[test]
    fn resolution_is_invariant_to_row_order() {
        let sorted = valid_rows();
        let reversed: Vec<_> = sorted.iter().rev().cloned().collect();
        let mut rotated = sorted.clone();
        rotated.rotate_left(1);

        let expected = resolve(&sorted);
        let expected_bytes = postcard::to_allocvec(&expected).unwrap();
        for rows in [reversed, rotated] {
            let table = resolve(&rows);
            assert_eq!(table, expected);
            assert_eq!(postcard::to_allocvec(&table).unwrap(), expected_bytes);
        }
    }

    #[test]
    fn no_rows_equals_empty() {
        assert_eq!(resolve(&[]), ResolvedDeficitDepths::empty());
    }
}
