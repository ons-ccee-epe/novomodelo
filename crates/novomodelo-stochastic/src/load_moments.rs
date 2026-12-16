//! The effective load center per `(load, study stage, block)`.
//!
//! [`EffectiveLoadMoments`] is the single owner of the MW center every load is
//! dispatched around: the deterministic series value times the block profile,
//! the model mean times the profile (before any floor), or, under the
//! [`SamplingScheme::External`] load scheme, the mean derived from the external
//! scenarios times the profile. Consumers read the center from this table rather
//! than recomputing it from the series, the models or the external rows.

use std::collections::HashMap;

use novomodelo_core::{
    EntityId, System,
    scenario::{ExternalLoadRow, LoadSeriesRow, SamplingScheme},
    temporal::Stage,
};

use crate::context::{external_derived_load_models, stage_id_to_index};

/// The effective load center (MW) of every `(load, study stage, block)`,
/// load-major, then study stage, then block — the layout of
/// [`novomodelo_core::ResolvedLoadFactors`].
///
/// `Default` is the table with no load.
#[derive(Debug, Clone, Default)]
pub struct EffectiveLoadMoments {
    centers: Vec<f64>,
    has_source: Vec<bool>,
    n_stages: usize,
    max_blocks: usize,
}

impl EffectiveLoadMoments {
    /// The center of load `load_idx` (its position in `System::loads()`) at
    /// study stage `stage_idx` (its position among the stages with `id >= 0`)
    /// and block `block_idx`, in MW, before any floor. A block past the stage's
    /// own block count is `0.0`.
    ///
    /// # Panics
    ///
    /// Panics when the flat index is out of range.
    #[inline]
    #[must_use]
    pub fn center(&self, load_idx: usize, stage_idx: usize, block_idx: usize) -> f64 {
        self.centers[(load_idx * self.n_stages + stage_idx) * self.max_blocks + block_idx]
    }

    /// Whether load `load_idx` has a series row, a model row or, under the
    /// [`SamplingScheme::External`] load scheme, is a load-noise member.
    ///
    /// # Panics
    ///
    /// Panics when `load_idx` is out of range.
    #[inline]
    #[must_use]
    pub fn has_source(&self, load_idx: usize) -> bool {
        self.has_source[load_idx]
    }
}

/// Resolve the effective load center of every `(load, study stage, block)`.
///
/// The center of load `l` at study stage `s` and block `b` is, in order:
/// 1. the series row of `(l, s)`: `value_mw * factor(l, s, b)`;
/// 2. under [`SamplingScheme::External`], for a load-noise member `l`: the
///    external-derived mean times `factor(l, s, b)` — the same mean that feeds
///    the load [`crate::PrecomputedNormal`];
/// 3. the model row of `(l, s)`: `mean_mw * factor(l, s, b)`, before any floor;
/// 4. otherwise `0.0`.
///
/// Each center is a single `f64` product. `scheme` is the load scheme of the
/// **training** run: a training run with a generated scheme simulated under
/// `external` still centers on the training model.
#[must_use]
pub fn effective_load_moments(system: &System, scheme: SamplingScheme) -> EffectiveLoadMoments {
    let study_stages: Vec<Stage> = system
        .stages()
        .iter()
        .filter(|s| s.id >= 0)
        .cloned()
        .collect();
    let n_stages = study_stages.len();
    let max_blocks = study_stages
        .iter()
        .map(|s| s.blocks.len())
        .max()
        .unwrap_or(0);

    let loads = system.loads();
    let factors = system.resolved_load_factors();
    let series = system.load_series();
    let model_means: HashMap<(EntityId, i32), f64> = system
        .load_models()
        .iter()
        .map(|m| ((m.load_id, m.stage_id), m.mean_mw))
        .collect();

    let external_members = if scheme == SamplingScheme::External {
        system.load_noise_member_ids(SamplingScheme::External)
    } else {
        Vec::new()
    };
    let external_models = if external_members.is_empty() {
        Vec::new()
    } else {
        external_derived_load_models(
            system.external_load_scenarios(),
            &external_members,
            &study_stages,
            &stage_id_to_index(&study_stages),
            |row: &ExternalLoadRow| (row.load_id, row.stage_id, row.scenario_id, row.value_mw),
        )
    };
    let n_members = external_members.len();
    let member_pos: HashMap<EntityId, usize> = external_members
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();

    let mut centers = vec![0.0; loads.len() * n_stages * max_blocks];
    let mut has_source = vec![false; loads.len()];
    for (load_idx, load) in loads.iter().enumerate() {
        let member = member_pos.get(&load.id).copied();
        has_source[load_idx] = member.is_some()
            || cites_load(series, load.id, |row| row.load_id)
            || cites_load(system.load_models(), load.id, |m| m.load_id);
        for (stage_idx, stage) in study_stages.iter().enumerate() {
            let value = series_value(series, load.id, stage.id)
                .or_else(|| member.map(|m| external_models[stage_idx * n_members + m].mean_mw))
                .or_else(|| model_means.get(&(load.id, stage.id)).copied());
            let Some(value) = value else {
                continue;
            };
            let base = (load_idx * n_stages + stage_idx) * max_blocks;
            for block_idx in 0..stage.blocks.len() {
                centers[base + block_idx] = value * factors.factor(load_idx, stage_idx, block_idx);
            }
        }
    }

    debug_assert!(
        first_series_model_overlap(series, &model_means).is_none(),
        "a load is declared in both the load series and model for one stage (load_id, stage_id): {:?}",
        first_series_model_overlap(series, &model_means)
    );
    debug_assert!(
        first_series_noise_member(series, &system.load_noise_member_ids(scheme)).is_none(),
        "a load of the load series is a load noise member (load_id): {:?}",
        first_series_noise_member(series, &system.load_noise_member_ids(scheme))
    );

    EffectiveLoadMoments {
        centers,
        has_source,
        n_stages,
        max_blocks,
    }
}

/// Whether `rows`, sorted by load id first, holds a row of `load_id`.
fn cites_load<R>(rows: &[R], load_id: EntityId, row_load: impl Fn(&R) -> EntityId) -> bool {
    let start = rows.partition_point(|row| row_load(row) < load_id);
    rows.get(start).is_some_and(|row| row_load(row) == load_id)
}

/// The series value of `(load_id, stage_id)`, if any.
fn series_value(series: &[LoadSeriesRow], load_id: EntityId, stage_id: i32) -> Option<f64> {
    series
        .binary_search_by_key(&(load_id, stage_id), |row| (row.load_id, row.stage_id))
        .ok()
        .map(|i| series[i].value_mw)
}

fn first_series_model_overlap(
    series: &[LoadSeriesRow],
    model_means: &HashMap<(EntityId, i32), f64>,
) -> Option<(i32, i32)> {
    series
        .iter()
        .find(|row| model_means.contains_key(&(row.load_id, row.stage_id)))
        .map(|row| (row.load_id.0, row.stage_id))
}

fn first_series_noise_member(series: &[LoadSeriesRow], members: &[EntityId]) -> Option<i32> {
    series
        .iter()
        .find(|row| members.binary_search(&row.load_id).is_ok())
        .map(|row| row.load_id.0)
}

#[cfg(test)]
mod tests {
    use novomodelo_core::{
        EntityId, Load, ResolvedLoadFactors, System, SystemBuilder,
        scenario::{ExternalLoadRow, LoadModel, LoadSeriesRow, SamplingScheme},
        temporal::{Block, Stage},
        test_support::{LoadSpec, StageSpec, make_load, make_stage},
    };

    use super::effective_load_moments;
    use crate::context::{external_derived_load_models, stage_id_to_index};
    use crate::test_support::deficit_bus;

    // Load ids (load-slice positions): A=1 (0, series), B=2 (1, model σ>0),
    // C=3 (2, external only), D=4 (3, no row), L=5 (4, model σ=0 and external).
    const A: usize = 0;
    const B: usize = 1;
    const C: usize = 2;
    const D: usize = 3;
    const L: usize = 4;

    fn two_block_stage(id: i32) -> Stage {
        make_stage(StageSpec {
            id,
            blocks: vec![
                Block {
                    index: 0,
                    name: "B0".to_string(),
                    duration_hours: 372.0,
                },
                Block {
                    index: 1,
                    name: "B1".to_string(),
                    duration_hours: 372.0,
                },
            ],
            ..Default::default()
        })
    }

    fn load(id: i32, bus_id: i32) -> Load {
        make_load(LoadSpec {
            id,
            name: format!("L{id}"),
            bus_id,
        })
    }

    fn model(load_id: i32, stage_id: i32, mean_mw: f64, std_mw: f64) -> LoadModel {
        LoadModel {
            load_id: EntityId(load_id),
            stage_id,
            mean_mw,
            std_mw,
        }
    }

    fn series(load_id: i32, stage_id: i32, value_mw: f64) -> LoadSeriesRow {
        LoadSeriesRow {
            load_id: EntityId(load_id),
            stage_id,
            value_mw,
        }
    }

    fn external(stage_id: i32, scenario_id: i32, load_id: i32, value_mw: f64) -> ExternalLoadRow {
        ExternalLoadRow {
            stage_id,
            scenario_id,
            load_id: EntityId(load_id),
            value_mw,
        }
    }

    fn factors() -> ResolvedLoadFactors {
        let mut f = ResolvedLoadFactors::new(5, 2, 2);
        f.set(A, 0, 1, 0.7);
        f.set(B, 0, 1, 0.9);
        f.set(B, 1, 1, 0.9);
        f.set(C, 0, 1, 1.1);
        f.set(L, 0, 1, 0.8);
        f
    }

    fn system_with(
        load_series: Vec<LoadSeriesRow>,
        load_models: Vec<LoadModel>,
        external_rows: Vec<ExternalLoadRow>,
    ) -> System {
        SystemBuilder::new()
            .buses(vec![deficit_bus(10), deficit_bus(20)])
            .loads(vec![
                load(1, 10),
                load(2, 10),
                load(3, 20),
                load(4, 20),
                load(5, 20),
            ])
            .stages(vec![two_block_stage(0), two_block_stage(1)])
            .resolved_load_factors(factors())
            .load_series(load_series)
            .load_models(load_models)
            .external_load_scenarios(external_rows)
            .build()
            .expect("valid fixture system")
    }

    fn fixture() -> System {
        system_with(
            vec![series(1, 0, 100.0), series(1, 1, 120.0)],
            vec![
                model(2, 0, 50.0, 5.0),
                model(2, 1, -30.0, 5.0),
                model(5, 0, 40.0, 0.0),
                model(5, 1, 40.0, 0.0),
            ],
            vec![
                external(0, 0, 3, 10.0),
                external(0, 0, 5, 70.0),
                external(0, 1, 3, 20.0),
                external(0, 1, 5, 90.0),
                external(1, 0, 3, 30.0),
                external(1, 0, 5, 60.0),
                external(1, 1, 3, 31.0),
                external(1, 1, 5, 62.0),
            ],
        )
    }

    /// The external-derived mean of `(load_id, stage_id)` under `External`.
    fn external_mean(system: &System, load_id: i32, stage_id: i32) -> f64 {
        let study_stages: Vec<Stage> = system
            .stages()
            .iter()
            .filter(|s| s.id >= 0)
            .cloned()
            .collect();
        external_derived_load_models(
            system.external_load_scenarios(),
            &system.load_noise_member_ids(SamplingScheme::External),
            &study_stages,
            &stage_id_to_index(&study_stages),
            |row: &ExternalLoadRow| (row.load_id, row.stage_id, row.scenario_id, row.value_mw),
        )
        .iter()
        .find(|m| m.load_id == EntityId(load_id) && m.stage_id == stage_id)
        .expect("a derived model for the member")
        .mean_mw
    }

    #[test]
    fn a_series_load_centers_on_value_times_factor() {
        let system = fixture();
        let table = effective_load_moments(&system, SamplingScheme::InSample);
        assert_eq!(table.center(A, 0, 1).to_bits(), (100.0_f64 * 0.7).to_bits());
        assert_eq!(table.center(A, 0, 0).to_bits(), 100.0_f64.to_bits());
        assert_eq!(table.center(A, 1, 1).to_bits(), 120.0_f64.to_bits());
    }

    #[test]
    fn a_model_load_centers_on_mean_times_factor() {
        let system = fixture();
        let table = effective_load_moments(&system, SamplingScheme::InSample);
        assert_eq!(table.center(B, 0, 1).to_bits(), (50.0_f64 * 0.9).to_bits());
        assert_eq!(table.center(B, 1, 1).to_bits(), (-30.0_f64 * 0.9).to_bits());
        assert!(table.center(B, 1, 1) < 0.0);
    }

    #[test]
    fn an_external_member_centers_on_the_derived_mean() {
        let system = fixture();
        let table = effective_load_moments(&system, SamplingScheme::External);
        for (stage_id, stage_idx) in [(0, 0), (1, 1)] {
            let mean = external_mean(&system, 3, stage_id);
            for block_idx in 0..2 {
                let factor = system
                    .resolved_load_factors()
                    .factor(C, stage_idx, block_idx);
                assert_eq!(
                    table.center(C, stage_idx, block_idx).to_bits(),
                    (mean * factor).to_bits()
                );
            }
        }
        assert_eq!(external_mean(&system, 3, 0).to_bits(), 15.0_f64.to_bits());
    }

    #[test]
    fn insample_training_keeps_the_model_center_of_an_external_load() {
        let system = fixture();
        let insample = effective_load_moments(&system, SamplingScheme::InSample);
        assert_eq!(
            insample.center(L, 0, 1).to_bits(),
            (40.0_f64 * 0.8).to_bits()
        );
        let external_center = external_mean(&system, 5, 0) * 0.8;
        assert_ne!(
            insample.center(L, 0, 1).to_bits(),
            external_center.to_bits()
        );
        let external = effective_load_moments(&system, SamplingScheme::External);
        assert_eq!(
            external.center(L, 0, 1).to_bits(),
            external_center.to_bits()
        );
    }

    #[test]
    fn a_load_without_a_row_centers_on_zero() {
        let system = fixture();
        for scheme in [SamplingScheme::InSample, SamplingScheme::External] {
            let table = effective_load_moments(&system, scheme);
            for stage_idx in 0..2 {
                for block_idx in 0..2 {
                    assert_eq!(table.center(D, stage_idx, block_idx).to_bits(), 0);
                }
            }
            assert!(!table.has_source(D));
        }
    }

    #[test]
    fn has_source_follows_series_model_and_external_membership() {
        let system = fixture();
        let external = effective_load_moments(&system, SamplingScheme::External);
        assert!(external.has_source(A));
        assert!(external.has_source(B));
        assert!(external.has_source(C));
        let insample = effective_load_moments(&system, SamplingScheme::InSample);
        assert!(insample.has_source(A));
        assert!(insample.has_source(B));
        assert!(!insample.has_source(C));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "series and model")]
    fn load_moments_panics_on_a_load_in_series_and_model() {
        let system = system_with(
            vec![series(1, 0, 100.0)],
            vec![model(1, 0, 80.0, 0.0)],
            Vec::new(),
        );
        let _ = effective_load_moments(&system, SamplingScheme::InSample);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "noise member")]
    fn load_moments_panics_on_a_series_noise_member() {
        let system = system_with(
            vec![series(1, 0, 100.0)],
            Vec::new(),
            vec![external(0, 0, 1, 90.0)],
        );
        let _ = effective_load_moments(&system, SamplingScheme::External);
    }
}
