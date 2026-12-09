//! Pre-resolved per-`(bus, stage, block, segment)` deficit depth overlay: layers
//! 1 and 2 of the deficit depth cascade, block > stage > the bus's own curve.
//! The curve itself stays on [`Bus::deficit_segments`](crate::Bus), which also
//! owns every segment cost, and is applied by the consumer through
//! [`DeficitDepthOverride::depth_or`]; this table never copies it. A
//! [`DeficitDepthOverride::Inherit`] cell defers to the next layer.
//!
//! The segment axis is ragged, so it is addressed as `(bus, seg)` and stored
//! through CSR offsets: bus `b`'s segments occupy slots
//! `bus_segment_start[b]..bus_segment_start[b + 1]`, and each bus's count
//! mirrors `Bus::deficit_segments.len()`. The stage layer is dense, indexed
//! `slot * n_stages + stage`. The block layer, indexed
//! `(slot * n_stages + stage) * max_blocks + block`, stays empty until the
//! first block write. A table built by [`ResolvedDeficitDepths::empty`] carries
//! no bus and reads `Inherit` everywhere.

/// Override of one bus deficit segment's depth at a stage or block.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DeficitDepthOverride {
    /// No override; the next layer decides.
    #[default]
    Inherit,
    /// The segment's depth is capped at this value \[MW\].
    Capped(f64),
    /// The segment has no depth cap.
    Unbounded,
}

impl DeficitDepthOverride {
    /// Return the effective depth \[MW\] given the bus's own `base` depth for the
    /// segment; `None` is uncapped.
    #[must_use]
    pub fn depth_or(self, base: Option<f64>) -> Option<f64> {
        match self {
            Self::Inherit => base,
            Self::Capped(depth_mw) => Some(depth_mw),
            Self::Unbounded => None,
        }
    }
}

/// Per-`(bus, stage, block, segment)` deficit depth overlay.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{DeficitDepthOverride, ResolvedDeficitDepths};
///
/// let empty = ResolvedDeficitDepths::empty();
/// assert_eq!(empty.override_at_block(0, 0, 0, 0), DeficitDepthOverride::Inherit);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResolvedDeficitDepths {
    n_stages: usize,
    max_blocks: usize,
    bus_segment_start: Vec<usize>,
    stage: Vec<DeficitDepthOverride>,
    block: Vec<DeficitDepthOverride>,
}

impl ResolvedDeficitDepths {
    /// Create the table that carries no bus; every reader returns
    /// [`DeficitDepthOverride::Inherit`] and every writer returns `None`.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            n_stages: 0,
            max_blocks: 0,
            bus_segment_start: Vec::new(),
            stage: Vec::new(),
            block: Vec::new(),
        }
    }

    /// Create a table over buses with the given segment counts, canonically
    /// ordered, holding `Inherit` at every stage. The block layer starts empty;
    /// [`block_override_mut`](Self::block_override_mut) grows it to full size on
    /// its first successful write.
    #[must_use]
    pub fn new(bus_segment_counts: &[usize], n_stages: usize, max_blocks: usize) -> Self {
        let mut bus_segment_start = Vec::with_capacity(bus_segment_counts.len() + 1);
        bus_segment_start.push(0);
        let mut total = 0usize;
        for &n in bus_segment_counts {
            total += n;
            bus_segment_start.push(total);
        }
        Self {
            n_stages,
            max_blocks,
            bus_segment_start,
            stage: vec![DeficitDepthOverride::Inherit; total * n_stages],
            block: Vec::new(),
        }
    }

    fn total_segments(&self) -> usize {
        self.bus_segment_start.last().copied().unwrap_or(0)
    }

    /// Resolve `(bus, seg)` to its CSR slot, or `None` when `bus` is out of
    /// range or `seg` is not one of that bus's segments — never aliasing a
    /// sibling bus's slot.
    fn slot(&self, bus: usize, seg: usize) -> Option<usize> {
        let &start = self.bus_segment_start.get(bus)?;
        let &end = self.bus_segment_start.get(bus + 1)?;
        let slot = start + seg;
        (slot < end).then_some(slot)
    }

    fn stage_flat_index(&self, bus: usize, stage: usize, seg: usize) -> Option<usize> {
        let slot = self.slot(bus, seg)?;
        (stage < self.n_stages).then_some(slot * self.n_stages + stage)
    }

    fn block_flat_index(
        &self,
        bus: usize,
        stage: usize,
        block: usize,
        seg: usize,
    ) -> Option<usize> {
        let stage_flat = self.stage_flat_index(bus, stage, seg)?;
        (block < self.max_blocks).then_some(stage_flat * self.max_blocks + block)
    }

    /// Return a mutable handle to the stage-wide cell, or `None` when any
    /// index is out of range.
    #[inline]
    pub fn stage_override_mut(
        &mut self,
        bus: usize,
        stage: usize,
        seg: usize,
    ) -> Option<&mut DeficitDepthOverride> {
        let idx = self.stage_flat_index(bus, stage, seg)?;
        self.stage.get_mut(idx)
    }

    /// Return a mutable handle to the per-block cell, growing the block layer
    /// to full size on its first call, or `None` when any index is out of
    /// range.
    #[inline]
    pub fn block_override_mut(
        &mut self,
        bus: usize,
        stage: usize,
        block: usize,
        seg: usize,
    ) -> Option<&mut DeficitDepthOverride> {
        let idx = self.block_flat_index(bus, stage, block, seg)?;
        if self.block.is_empty() {
            self.block = vec![
                DeficitDepthOverride::Inherit;
                self.total_segments() * self.n_stages * self.max_blocks
            ];
        }
        self.block.get_mut(idx)
    }

    /// Return the block cell when it is not `Inherit`, else the stage cell.
    /// Returns `Inherit` when the layer is empty or any index is out of range.
    #[inline]
    #[must_use]
    pub fn override_at_block(
        &self,
        bus: usize,
        stage: usize,
        block: usize,
        seg: usize,
    ) -> DeficitDepthOverride {
        let block_cell = self
            .block_flat_index(bus, stage, block, seg)
            .and_then(|idx| self.block.get(idx))
            .copied()
            .unwrap_or_default();
        if !matches!(block_cell, DeficitDepthOverride::Inherit) {
            return block_cell;
        }
        self.stage_flat_index(bus, stage, seg)
            .and_then(|idx| self.stage.get(idx))
            .copied()
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::{DeficitDepthOverride, ResolvedDeficitDepths};
    #[cfg(feature = "serde")]
    use crate::ResolvedPenalties;

    const COUNTS: [usize; 2] = [2, 3];
    const N_STAGES: usize = 2;
    const MAX_BLOCKS: usize = 2;

    fn table() -> ResolvedDeficitDepths {
        ResolvedDeficitDepths::new(&COUNTS, N_STAGES, MAX_BLOCKS)
    }

    fn every_cell() -> impl Iterator<Item = (usize, usize, usize, usize)> {
        COUNTS.into_iter().enumerate().flat_map(|(bus, count)| {
            (0..N_STAGES).flat_map(move |stage| {
                (0..MAX_BLOCKS)
                    .flat_map(move |block| (0..count).map(move |seg| (bus, stage, block, seg)))
            })
        })
    }

    #[test]
    fn depth_or_applies_each_variant() {
        use DeficitDepthOverride::{Capped, Inherit, Unbounded};
        for base in [Some(100.0), None] {
            assert_eq!(Inherit.depth_or(base), base);
            assert_eq!(Capped(7.0).depth_or(base), Some(7.0));
            assert_eq!(Unbounded.depth_or(base), None);
        }
    }

    #[test]
    fn new_table_inherits_everywhere() {
        let table = table();
        for (bus, stage, block, seg) in every_cell() {
            assert_eq!(
                table.override_at_block(bus, stage, block, seg),
                DeficitDepthOverride::Inherit
            );
        }
    }

    #[test]
    fn block_write_changes_only_its_block() {
        let mut table = table();
        let written = DeficitDepthOverride::Capped(7.0);
        *table.block_override_mut(1, 1, 0, 2).unwrap() = written;
        for (bus, stage, block, seg) in every_cell() {
            let expected = if (bus, stage, block, seg) == (1, 1, 0, 2) {
                written
            } else {
                DeficitDepthOverride::Inherit
            };
            assert_eq!(table.override_at_block(bus, stage, block, seg), expected);
        }
    }

    #[test]
    fn stage_write_reaches_blocks_without_block_cell() {
        let mut table = table();
        let stage_value = DeficitDepthOverride::Capped(11.0);
        let block_value = DeficitDepthOverride::Capped(13.0);
        *table.block_override_mut(0, 1, 1, 0).unwrap() = block_value;
        *table.stage_override_mut(0, 1, 0).unwrap() = stage_value;
        assert_eq!(table.override_at_block(0, 1, 0, 0), stage_value);
        assert_eq!(table.override_at_block(0, 1, 1, 0), block_value);
        for (bus, stage, block, seg) in [(0, 0, 0, 0), (0, 1, 0, 1), (1, 1, 0, 0)] {
            assert_eq!(
                table.override_at_block(bus, stage, block, seg),
                DeficitDepthOverride::Inherit
            );
        }
    }

    #[test]
    fn unbounded_block_cell_beats_a_capped_stage_cell() {
        let mut table = table();
        *table.stage_override_mut(0, 0, 0).unwrap() = DeficitDepthOverride::Capped(5.0);
        *table.block_override_mut(0, 0, 1, 0).unwrap() = DeficitDepthOverride::Unbounded;
        assert_eq!(
            table.override_at_block(0, 0, 0, 0),
            DeficitDepthOverride::Capped(5.0)
        );
        assert_eq!(
            table.override_at_block(0, 0, 1, 0),
            DeficitDepthOverride::Unbounded
        );
    }

    #[test]
    fn writers_refuse_out_of_range_indices() {
        let fresh = table();
        let mut table = fresh.clone();
        let n_buses = COUNTS.len();
        assert!(table.stage_override_mut(0, 0, COUNTS[0]).is_none());
        assert!(table.stage_override_mut(0, N_STAGES, 0).is_none());
        assert!(table.stage_override_mut(n_buses, 0, 0).is_none());
        assert!(table.block_override_mut(0, 0, MAX_BLOCKS, 0).is_none());
        assert!(table.block_override_mut(0, 0, 0, COUNTS[0]).is_none());
        assert!(table.block_override_mut(0, N_STAGES, 0, 0).is_none());
        assert!(table.block_override_mut(n_buses, 0, 0, 0).is_none());
        assert_eq!(table, fresh);
    }

    #[test]
    fn out_of_range_reads_inherit_without_aliasing_a_sibling_bus() {
        let mut table = table();
        *table.stage_override_mut(1, 0, 0).unwrap() = DeficitDepthOverride::Capped(9.0);
        *table.block_override_mut(1, 0, 0, 0).unwrap() = DeficitDepthOverride::Capped(9.0);
        for (bus, stage, block, seg) in [
            (0, 0, 0, COUNTS[0]),
            (0, N_STAGES, 0, 0),
            (0, 0, MAX_BLOCKS, 0),
            (COUNTS.len(), 0, 0, 0),
        ] {
            assert_eq!(
                table.override_at_block(bus, stage, block, seg),
                DeficitDepthOverride::Inherit
            );
        }
    }

    #[test]
    fn empty_table_has_no_bus_axis() {
        let mut table = ResolvedDeficitDepths::empty();
        assert_eq!(
            table.override_at_block(0, 0, 0, 0),
            DeficitDepthOverride::Inherit
        );
        assert!(table.stage_override_mut(0, 0, 0).is_none());
        assert!(table.block_override_mut(0, 0, 0, 0).is_none());
        assert_eq!(table, ResolvedDeficitDepths::empty());
    }

    #[test]
    #[cfg(feature = "serde")]
    fn resolved_deficit_depths_postcard_roundtrip() {
        let mut table = table();
        *table.stage_override_mut(0, 0, 1).unwrap() = DeficitDepthOverride::Unbounded;
        let written = DeficitDepthOverride::Capped(5.0);
        *table.block_override_mut(1, 1, 1, 0).unwrap() = written;
        let mut original = ResolvedPenalties::empty();
        original.set_bus_deficit_depths(table);

        let bytes = postcard::to_allocvec(&original).unwrap();
        let restored: ResolvedPenalties = postcard::from_bytes(&bytes).unwrap();

        assert_eq!(restored.bus_deficit_depths(), original.bus_deficit_depths());
        assert_eq!(restored.bus_deficit_depth_at_block(1, 1, 1, 0), written);
    }
}
