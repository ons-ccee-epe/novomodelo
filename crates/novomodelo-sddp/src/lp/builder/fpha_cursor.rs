use crate::hydro_models::{FphaPlane, ProductionModelSet, ResolvedProductionModel};
use crate::indexer::{BlockGrid, BlockIdx, FphaCellLocal, HydroCell, HydroCellIndex, HydroSys};

use super::layout::StageGeometry;

/// One `(plant, cell, block, plane)` visit emitted by [`for_each_fpha_plane`],
/// bundled into a `Copy` struct rather than passed as separate closure arguments.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FphaVisit {
    /// The plant this cell belongs to; owns the plant-level storage/spillage columns.
    pub(crate) plant: HydroSys,
    /// The visited cell, in [`HydroCellIndex`]'s own indexing.
    pub(crate) cell: HydroCell,
    /// The cell's FPHA-cell-local index; resolves its own generation column.
    pub(crate) cell_local: FphaCellLocal,
    pub(crate) blk: BlockIdx,
    /// Position of the plane among the plant's planes at this stage.
    pub(crate) plane: usize,
    /// LP row for this `(cell, block, plane)` triple.
    pub(crate) row: usize,
}

/// Walk every FPHA hyperplane row of the stage, invoking `visit` once per
/// `(FPHA plant, cell, block, plane)` quadruple with the resolved plane and its
/// LP row, in plant -> cell -> block -> plane nesting order.
///
/// The single owner of the FPHA row-cursor arithmetic: the bounds fill
/// (`rows::fill_fpha_rows`), the coefficient fill
/// ([`super::entries::fill_fpha_entries`]) and the simulation's plane duals all
/// drive off this walker, so a one-sided edit that lands two of them on different
/// rows is impossible.
///
/// The row-block base advances once per CELL, not once per plant: each cell owns
/// its own contiguous `n_blks * n_planes` row block. This nesting is load-bearing
/// for CSC row-sortedness: the plant-level storage/spillage columns
/// ([`super::entries::fill_fpha_entries`]) get one push per cell, and stay
/// row-ascending only because cells are visited in ascending order with
/// `blk`/plane innermost. Nesting `blk` outside `cell` would revisit an earlier
/// cell's row range after a later cell's, tripping `assemble_csc`'s
/// row-sortedness assertion. The walk ends at `geometry.fpha.end`.
pub(crate) fn for_each_fpha_plane<F>(
    geometry: &StageGeometry,
    hydro_cell_index: &HydroCellIndex,
    production_models: &ProductionModelSet,
    stage_idx: usize,
    mut visit: F,
) where
    F: FnMut(FphaVisit, &FphaPlane),
{
    let grid = BlockGrid::new(geometry.n_blks, 0);
    let mut fpha_block_start = geometry.fpha.start;
    let mut cell_local = 0;
    for &h in &geometry.fpha_hydro_indices {
        let planes = match production_models.model(h.get(), stage_idx) {
            ResolvedProductionModel::Fpha { planes, .. } => planes,
            ResolvedProductionModel::ConstantProductivity { .. } => {
                debug_assert!(
                    false,
                    "fpha_hydro_indices contains hydro {} but model is ConstantProductivity",
                    h.get()
                );
                continue;
            }
        };
        let n_planes = planes.len();
        for c in hydro_cell_index.cells_of(h) {
            let cell = HydroCell::new(c);
            let cell_local_idx = FphaCellLocal::new(cell_local);
            cell_local += 1;
            for blk in (0..geometry.n_blks).map(BlockIdx::new) {
                for (plane_idx, plane) in planes.iter().enumerate() {
                    let row = grid.fpha_plane(fpha_block_start, blk, plane_idx, n_planes);
                    visit(
                        FphaVisit {
                            plant: h,
                            cell,
                            cell_local: cell_local_idx,
                            blk,
                            plane: plane_idx,
                            row,
                        },
                        plane,
                    );
                }
            }
            fpha_block_start = grid.advance_fpha_base(fpha_block_start, n_planes);
        }
    }
}
