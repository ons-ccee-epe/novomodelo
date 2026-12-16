//! The load-balance right-hand side of a bus that carries a load-noise member.
//!
//! That right-hand side is the sum of every load on the bus, the deterministic ones
//! included, so the patch of a mixed bus must write the whole sum.
//! [`LoadBusTerms`] is the bus-to-loads CSR that [`LoadBusTerms::build`] makes: each
//! corrected bus (one with at least one noise member) lists its loads in ascending
//! load position, which is ascending `load_id`. [`LoadBusTerms::fold_stage`] sums
//! them for one stage.
//!
//! The load floor is per load and comes before the sum: a noise member's value
//! reaches the fold already floored, a deterministic load's term is its center as
//! tabled, with no floor applied, and the fold never floors the sum. The fold starts
//! at the bus's first term and adds the rest from the left, with no `0.0` seed, so a
//! bus with one load keeps that load's bits, a lone `-0.0` included.

use std::collections::HashMap;

use novomodelo_stochastic::EffectiveLoadMoments;

/// Where a load's value comes from at a solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadTermSource {
    /// A noise member: its floored value in the member-major noise buffer.
    Noise {
        /// Position among the noise members.
        member: usize,
    },
    /// A deterministic load: its effective center at the stage and block.
    Fixed {
        /// Position among the deterministic loads of the corrected buses.
        slot: usize,
    },
}

/// One load on a corrected bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadTerm {
    /// Position of the load in `System::loads()`.
    pub load: usize,
    /// Where the load's value is read at a solve.
    pub source: LoadTermSource,
}

/// The loads of each corrected bus, in ascending load position.
///
/// The deterministic centers are tabled per study stage by [`Self::build`], so the
/// fold reads them with no further resolution.
#[derive(Debug, Clone)]
pub struct LoadBusTerms {
    starts: Vec<usize>,
    terms: Vec<LoadTerm>,
    fixed_centers_per_stage: Vec<Vec<f64>>,
    n_members: usize,
}

/// The buses in the order of the first member each one serves, with no repeat.
///
/// The single owner of the corrected-bus order for any bus key;
/// [`LoadBusTerms::build`] applies it to bus positions.
#[must_use]
pub fn first_member_bus_order<T: Copy + PartialEq>(
    member_buses: impl IntoIterator<Item = T>,
) -> Vec<T> {
    let mut order = Vec::new();
    for bus in member_buses {
        if !order.contains(&bus) {
            order.push(bus);
        }
    }
    order
}

impl LoadBusTerms {
    /// No corrected bus and no noise member.
    pub const EMPTY: LoadBusTerms = LoadBusTerms {
        starts: Vec::new(),
        terms: Vec::new(),
        fixed_centers_per_stage: Vec::new(),
        n_members: 0,
    };

    /// The corrected-bus positions, in [`first_member_bus_order`], and the CSR
    /// aligned with them.
    ///
    /// `load_bus_positions[l]` is the bus position of load `l`.
    /// `noise_member_loads` holds the member loads in ascending position, so member
    /// `m` is load `noise_member_loads[m]`. `stage_block_counts[s]` is the block
    /// count of study stage `s`; the center of each deterministic load on a corrected
    /// bus is tabled as [`EffectiveLoadMoments::center`] at every block of every stage.
    #[must_use]
    pub fn build(
        load_bus_positions: &[usize],
        noise_member_loads: &[usize],
        centers: &EffectiveLoadMoments,
        stage_block_counts: &[usize],
    ) -> (Vec<usize>, LoadBusTerms) {
        debug_assert!(
            noise_member_loads.windows(2).all(|w| w[0] < w[1]),
            "noise member loads must be strictly ascending"
        );
        let buses = first_member_bus_order(
            noise_member_loads
                .iter()
                .map(|&load| load_bus_positions[load]),
        );
        let mut loads_of_bus: HashMap<usize, Vec<usize>> = HashMap::new();
        for (load, &bus) in load_bus_positions.iter().enumerate() {
            loads_of_bus.entry(bus).or_default().push(load);
        }

        let mut starts = vec![0];
        let mut terms = Vec::new();
        let mut fixed_loads = Vec::new();
        for bus in &buses {
            for &load in &loads_of_bus[bus] {
                let source = if let Ok(member) = noise_member_loads.binary_search(&load) {
                    LoadTermSource::Noise { member }
                } else {
                    fixed_loads.push(load);
                    LoadTermSource::Fixed {
                        slot: fixed_loads.len() - 1,
                    }
                };
                terms.push(LoadTerm { load, source });
            }
            starts.push(terms.len());
        }

        let fixed_centers_per_stage = stage_block_counts
            .iter()
            .enumerate()
            .map(|(stage, &n_blks)| {
                fixed_loads
                    .iter()
                    .flat_map(|&load| (0..n_blks).map(move |blk| centers.center(load, stage, blk)))
                    .collect()
            })
            .collect();

        let terms = LoadBusTerms {
            starts,
            terms,
            fixed_centers_per_stage,
            n_members: noise_member_loads.len(),
        };
        (buses, terms)
    }

    /// Writes the load-balance right-hand side of every corrected bus at `stage`,
    /// bus-major and block-minor, into `out`.
    ///
    /// `member_loads` is the floored noise value of each member, member-major, with
    /// `n_members * n_blks` entries. With `out` reserved for `n_buses * n_blks`
    /// values the call does not allocate.
    pub fn fold_stage(
        &self,
        stage: usize,
        n_blks: usize,
        member_loads: &[f64],
        out: &mut Vec<f64>,
    ) {
        debug_assert_eq!(
            member_loads.len(),
            self.n_members * n_blks,
            "member_loads length != n_members * n_blks"
        );
        out.clear();
        for bounds in self.starts.windows(2) {
            let bus_terms = &self.terms[bounds[0]..bounds[1]];
            let fixed = &self.fixed_centers_per_stage[stage];
            for blk in 0..n_blks {
                let value = |term: &LoadTerm| match term.source {
                    LoadTermSource::Noise { member } => member_loads[member * n_blks + blk],
                    LoadTermSource::Fixed { slot } => fixed[slot * n_blks + blk],
                };
                let mut acc = value(&bus_terms[0]);
                for term in &bus_terms[1..] {
                    acc += value(term);
                }
                out.push(acc);
            }
        }
    }

    /// The noise-member count.
    #[must_use]
    pub fn n_members(&self) -> usize {
        self.n_members
    }

    /// The corrected-bus count.
    #[must_use]
    pub fn n_buses(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// The loads of the corrected bus at `bus_slot`, in ascending load position.
    #[must_use]
    pub fn terms(&self, bus_slot: usize) -> &[LoadTerm] {
        &self.terms[self.starts[bus_slot]..self.starts[bus_slot + 1]]
    }

    /// The study-stage count of the tabled deterministic centers.
    #[must_use]
    pub fn n_stages(&self) -> usize {
        self.fixed_centers_per_stage.len()
    }

    /// The deterministic centers at `stage`, `[slot * n_blks + block]`.
    #[must_use]
    pub fn fixed_centers(&self, stage: usize) -> &[f64] {
        &self.fixed_centers_per_stage[stage]
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::scenario::{LoadSeriesRow, SamplingScheme};
    use novomodelo_core::test_support::{LoadSpec, make_load};
    use novomodelo_core::{Block, EntityId, LoadModel, ResolvedLoadFactors, SystemBuilder};
    use novomodelo_stochastic::{EffectiveLoadMoments, effective_load_moments};

    use super::{LoadBusTerms, LoadTerm, LoadTermSource, first_member_bus_order};
    use crate::test_support::builders::{self, BusSpec, StageSpec};

    enum Kind {
        Fixed(f64),
        Member,
    }

    fn moments(
        stage_blocks: &[usize],
        kinds: &[Kind],
        factors: ResolvedLoadFactors,
    ) -> EffectiveLoadMoments {
        let stages = stage_blocks
            .iter()
            .enumerate()
            .map(|(index, &n_blks)| {
                builders::make_stage(
                    index,
                    StageSpec {
                        season_id: Some(0),
                        blocks: (0..n_blks)
                            .map(|b| Block {
                                index: b,
                                name: format!("BLK{b}"),
                                duration_hours: 100.0,
                            })
                            .collect(),
                        ..StageSpec::default()
                    },
                )
            })
            .collect();
        let load_ids = || (1..).map(EntityId).zip(kinds);
        let loads = load_ids()
            .map(|(id, _)| {
                make_load(LoadSpec {
                    id: id.0,
                    name: format!("L{}", id.0),
                    bus_id: 1,
                })
            })
            .collect();
        let mut series = Vec::new();
        let mut models = Vec::new();
        for (id, kind) in load_ids() {
            for stage_id in 0..stage_blocks.len() {
                let stage_id = i32::try_from(stage_id).expect("stage id fits i32");
                match kind {
                    Kind::Fixed(value_mw) => series.push(LoadSeriesRow {
                        load_id: id,
                        stage_id,
                        value_mw: *value_mw * f64::from(stage_id + 1),
                    }),
                    Kind::Member => models.push(LoadModel {
                        load_id: id,
                        stage_id,
                        mean_mw: 10.0,
                        std_mw: 1.0,
                    }),
                }
            }
        }
        let system = SystemBuilder::new()
            .buses(vec![builders::make_bus(EntityId(1), BusSpec::default())])
            .loads(loads)
            .stages(stages)
            .resolved_load_factors(factors)
            .load_series(series)
            .load_models(models)
            .build()
            .expect("valid fixture system");
        effective_load_moments(&system, SamplingScheme::InSample)
    }

    fn unit(stage_blocks: &[usize], kinds: &[Kind]) -> EffectiveLoadMoments {
        moments(stage_blocks, kinds, ResolvedLoadFactors::empty())
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().copied().map(f64::to_bits).collect()
    }

    #[test]
    fn one_load_per_bus_keeps_the_member_buses_and_values() {
        let centers = unit(&[2], &[Kind::Member, Kind::Fixed(5.0), Kind::Member]);
        let (buses, terms) = LoadBusTerms::build(&[3, 0, 1], &[0, 2], &centers, &[2]);
        assert_eq!(buses, vec![3, 1]);
        assert_eq!(terms.n_buses(), 2);
        assert_eq!(terms.n_members(), 2);
        assert_eq!(
            terms.terms(1),
            [LoadTerm {
                load: 2,
                source: LoadTermSource::Noise { member: 1 }
            }]
        );

        let member_loads = [12.5, 7.25, 3.0, 0.1];
        let mut out = Vec::new();
        terms.fold_stage(0, 2, &member_loads, &mut out);
        assert_eq!(bits(&out), bits(&member_loads));

        assert_eq!(first_member_bus_order([4, 1, 4, 2]), vec![4, 1, 2]);
    }

    #[test]
    fn a_mixed_bus_folds_its_terms_in_load_order() {
        let centers = unit(&[1], &[Kind::Fixed(1.0), Kind::Member, Kind::Member]);
        let (buses, terms) = LoadBusTerms::build(&[0, 0, 0], &[1, 2], &centers, &[1]);
        assert_eq!(buses, vec![0]);
        assert_eq!(
            terms.terms(0).iter().map(|t| t.load).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        let mut out = Vec::new();
        terms.fold_stage(0, 1, &[1e-16, 1e-16], &mut out);
        let in_load_order = (1.0_f64 + 1e-16) + 1e-16;
        assert_eq!(out[0].to_bits(), in_load_order.to_bits());
        assert_ne!(
            in_load_order.to_bits(),
            (1.0_f64 + (1e-16 + 1e-16)).to_bits()
        );
    }

    #[test]
    fn a_negative_zero_single_term_stays_negative_zero() {
        let centers = unit(&[1], &[Kind::Member]);
        let (_, terms) = LoadBusTerms::build(&[0], &[0], &centers, &[1]);
        let mut out = Vec::new();
        terms.fold_stage(0, 1, &[-0.0], &mut out);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn fixed_centers_follow_the_stage_block_count() {
        let mut factors = ResolvedLoadFactors::new(3, 2, 3);
        for (load, blk, factor) in [(0, 0, 0.5), (0, 1, 1.5), (0, 2, 2.5), (1, 2, 0.25)] {
            factors.set(load, 1, blk, factor);
        }
        let centers = moments(
            &[1, 3],
            &[Kind::Fixed(10.0), Kind::Fixed(4.0), Kind::Member],
            factors,
        );
        let (_, terms) = LoadBusTerms::build(&[0, 0, 0], &[2], &centers, &[1, 3]);
        assert_eq!(terms.fixed_centers(0).len(), 2);
        assert_eq!(terms.fixed_centers(1).len(), 3 * 2);

        let member_loads = [100.0, 200.0, 300.0];
        let mut out = Vec::new();
        terms.fold_stage(1, 3, &member_loads, &mut out);
        let expected: Vec<f64> = (0..3)
            .map(|blk| (centers.center(0, 1, blk) + centers.center(1, 1, blk)) + member_loads[blk])
            .collect();
        assert_eq!(bits(&out), bits(&expected));
        assert_eq!(
            centers.center(1, 1, 2).to_bits(),
            (8.0_f64 * 0.25).to_bits()
        );
    }

    #[test]
    fn a_bus_without_a_member_is_not_patched() {
        let centers = unit(&[1], &[Kind::Fixed(5.0), Kind::Member]);
        let (buses, terms) = LoadBusTerms::build(&[5, 2], &[1], &centers, &[1]);
        assert_eq!(buses, vec![2]);
        assert_eq!(terms.n_buses(), 1);
        assert_eq!(terms.terms(0).len(), 1);
        assert!(terms.fixed_centers(0).is_empty());
    }

    #[test]
    fn fold_stage_reuses_the_preallocated_buffer() {
        let centers = unit(&[2], &[Kind::Member, Kind::Member]);
        let (_, terms) = LoadBusTerms::build(&[0, 1], &[0, 1], &centers, &[2]);
        let mut out = Vec::with_capacity(terms.n_buses() * 2);
        let (ptr, capacity) = (out.as_ptr(), out.capacity());
        let member_loads = [1.0, 2.0, 3.0, 4.0];
        terms.fold_stage(0, 2, &member_loads, &mut out);
        terms.fold_stage(0, 2, &member_loads, &mut out);
        assert_eq!(out.len(), 4);
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(out.capacity(), capacity);
    }
}
