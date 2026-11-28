//! User-supplied productivity override table: the
//! [`HydroEnergyProductivityOverride`] lookup struct and its
//! [`build_hydro_energy_productivity_override`] constructor.

use std::collections::{HashMap, HashSet};

use novomodelo_core::{EntityId, StageId};
use novomodelo_io::{HydroEnergyProductivityRow, LoadError};
use novomodelo_stochastic::fnv1a_fold;

/// Per-`(hydro, stage)` override table loaded from
/// `system/hydro_energy_productivity.parquet`.
///
/// Each of the four override columns (`ρ_eq`, `Q_ref`, `ρ_esp` and the
/// integrated `ρ_eq`) is stored in two parallel lookup tables: one for stage-specific rows and one for
/// per-hydro defaults (rows whose `stage_id` is NULL in the source file).
///
/// Accessors apply a per-stage → per-hydro-default → `None` fallback chain.
/// `Default` yields an override where every accessor returns `None`.
#[derive(Debug, Default, Clone)]
pub struct HydroEnergyProductivityOverride {
    rho_eq_per_hydro_stage: HashMap<(EntityId, i32), f64>,
    rho_eq_per_hydro_default: HashMap<EntityId, f64>,
    q_ref_per_hydro_stage: HashMap<(EntityId, i32), f64>,
    q_ref_per_hydro_default: HashMap<EntityId, f64>,
    rho_esp_per_hydro_stage: HashMap<(EntityId, i32), f64>,
    rho_esp_per_hydro_default: HashMap<EntityId, f64>,
    integrated_rho_eq_per_hydro_stage: HashMap<(EntityId, i32), f64>,
    integrated_rho_eq_per_hydro_default: HashMap<EntityId, f64>,
}

impl HydroEnergyProductivityOverride {
    /// Returns the user-supplied `ρ_eq` for `(hydro, stage)` if any.
    #[must_use]
    pub fn equivalent_productivity(&self, hydro: EntityId, stage: StageId) -> Option<f64> {
        if let Some(&v) = self.rho_eq_per_hydro_stage.get(&(hydro, stage.0)) {
            return Some(v);
        }
        self.rho_eq_per_hydro_default.get(&hydro).copied()
    }

    /// Returns the user-supplied useful-range mean own term \[MW/(m³/s)\] for
    /// `(hydro, stage)` if any.
    #[must_use]
    pub fn integrated_equivalent_productivity(
        &self,
        hydro: EntityId,
        stage: StageId,
    ) -> Option<f64> {
        if let Some(&v) = self
            .integrated_rho_eq_per_hydro_stage
            .get(&(hydro, stage.0))
        {
            return Some(v);
        }
        self.integrated_rho_eq_per_hydro_default
            .get(&hydro)
            .copied()
    }

    /// Returns the user-supplied `Q_ref` \[m³/s\] for `(hydro, stage)` if any.
    #[must_use]
    pub fn reference_outflow(&self, hydro: EntityId, stage: StageId) -> Option<f64> {
        if let Some(&v) = self.q_ref_per_hydro_stage.get(&(hydro, stage.0)) {
            return Some(v);
        }
        self.q_ref_per_hydro_default.get(&hydro).copied()
    }

    /// Returns the user-supplied `ρ_esp` \[MW/(m³/s)/m\] for `(hydro, stage)` if any.
    #[must_use]
    pub fn specific_productivity(&self, hydro: EntityId, stage: StageId) -> Option<f64> {
        if let Some(&v) = self.rho_esp_per_hydro_stage.get(&(hydro, stage.0)) {
            return Some(v);
        }
        self.rho_esp_per_hydro_default.get(&hydro).copied()
    }

    /// Resolves `ρ_esp` for `(hydro, stage)` as override → `entity_default`. The
    /// single owner of the `ρ_esp` precedence shared by the energy-conversion
    /// builder and the `SpecificProductivity` tag.
    #[must_use]
    pub fn resolve_specific_productivity(
        &self,
        hydro: EntityId,
        stage: StageId,
        entity_default: Option<f64>,
    ) -> Option<f64> {
        self.specific_productivity(hydro, stage).or(entity_default)
    }

    /// Folds the eight tables into `hash` in field order, each as its length then
    /// its entries in ascending key order, so the value does not depend on the
    /// iteration order of a `HashMap`.
    pub(crate) fn fold_fingerprint(&self, hash: u64) -> u64 {
        let hash = fold_sorted_by_hydro_stage(hash, &self.rho_eq_per_hydro_stage);
        let hash = fold_sorted_by_hydro(hash, &self.rho_eq_per_hydro_default);
        let hash = fold_sorted_by_hydro_stage(hash, &self.q_ref_per_hydro_stage);
        let hash = fold_sorted_by_hydro(hash, &self.q_ref_per_hydro_default);
        let hash = fold_sorted_by_hydro_stage(hash, &self.rho_esp_per_hydro_stage);
        let hash = fold_sorted_by_hydro(hash, &self.rho_esp_per_hydro_default);
        let hash = fold_sorted_by_hydro_stage(hash, &self.integrated_rho_eq_per_hydro_stage);
        fold_sorted_by_hydro(hash, &self.integrated_rho_eq_per_hydro_default)
    }
}

fn fold_sorted_by_hydro(hash: u64, table: &HashMap<EntityId, f64>) -> u64 {
    let mut entries: Vec<_> = table.iter().collect();
    entries.sort_unstable_by_key(|&(hydro, _)| *hydro);
    let hash = fnv1a_fold(hash, &(entries.len() as u64).to_le_bytes());
    entries.into_iter().fold(hash, |hash, (hydro, value)| {
        let hash = fnv1a_fold(hash, &hydro.0.to_le_bytes());
        fnv1a_fold(hash, &value.to_bits().to_le_bytes())
    })
}

fn fold_sorted_by_hydro_stage(hash: u64, table: &HashMap<(EntityId, i32), f64>) -> u64 {
    let mut entries: Vec<_> = table.iter().collect();
    entries.sort_unstable_by_key(|&(key, _)| *key);
    let hash = fnv1a_fold(hash, &(entries.len() as u64).to_le_bytes());
    entries
        .into_iter()
        .fold(hash, |hash, ((hydro, stage), value)| {
            let hash = fnv1a_fold(hash, &hydro.0.to_le_bytes());
            let hash = fnv1a_fold(hash, &stage.to_le_bytes());
            fnv1a_fold(hash, &value.to_bits().to_le_bytes())
        })
}

/// Build a [`HydroEnergyProductivityOverride`] from parsed rows.
///
/// A NULL `stage_id` is a distinct key from any concrete stage (it is the
/// per-hydro default, not a wildcard).
///
/// # Errors
///
/// Returns [`LoadError::SchemaError`] with
/// `field = "hydro_energy_productivity.duplicate_entry"` when the same
/// `(hydro_id, stage_id)` key appears more than once in `rows`.
pub fn build_hydro_energy_productivity_override(
    rows: &[HydroEnergyProductivityRow],
) -> Result<HydroEnergyProductivityOverride, LoadError> {
    let mut seen: HashSet<(EntityId, Option<i32>)> = HashSet::with_capacity(rows.len());
    let mut out = HydroEnergyProductivityOverride::default();

    for row in rows {
        let key = (row.hydro_id, row.stage_id);
        if !seen.insert(key) {
            let stage_label = row
                .stage_id
                .map_or_else(|| "NULL".to_string(), |s| s.to_string());
            return Err(LoadError::SchemaError {
                path: std::path::PathBuf::from("<hydro_energy_productivity>"),
                field: "hydro_energy_productivity.duplicate_entry".to_string(),
                message: format!(
                    "duplicate (hydro_id={}, stage_id={}) key",
                    row.hydro_id.0, stage_label
                ),
            });
        }

        if let Some(s) = row.stage_id {
            if let Some(v) = row.equivalent_productivity_mw_per_m3s {
                out.rho_eq_per_hydro_stage.insert((row.hydro_id, s), v);
            }
            if let Some(v) = row.reference_outflow_m3s {
                out.q_ref_per_hydro_stage.insert((row.hydro_id, s), v);
            }
            if let Some(v) = row.specific_productivity_mw_per_m3s_per_m {
                out.rho_esp_per_hydro_stage.insert((row.hydro_id, s), v);
            }
            if let Some(v) = row.integrated_equivalent_productivity_mw_per_m3s {
                out.integrated_rho_eq_per_hydro_stage
                    .insert((row.hydro_id, s), v);
            }
        } else {
            if let Some(v) = row.equivalent_productivity_mw_per_m3s {
                out.rho_eq_per_hydro_default.insert(row.hydro_id, v);
            }
            if let Some(v) = row.reference_outflow_m3s {
                out.q_ref_per_hydro_default.insert(row.hydro_id, v);
            }
            if let Some(v) = row.specific_productivity_mw_per_m3s_per_m {
                out.rho_esp_per_hydro_default.insert(row.hydro_id, v);
            }
            if let Some(v) = row.integrated_equivalent_productivity_mw_per_m3s {
                out.integrated_rho_eq_per_hydro_default
                    .insert(row.hydro_id, v);
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
#[allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic,
    clippy::unwrap_used
)]
mod tests {
    use novomodelo_core::EntityId;
    use novomodelo_io::HydroEnergyProductivityRow;
    use novomodelo_stochastic::FNV1A_OFFSET;

    use super::*;

    #[test]
    fn test_override_column_lookup_precedence() {
        let rows = vec![
            HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: Some(0),
                equivalent_productivity_mw_per_m3s: Some(3.6),
                reference_outflow_m3s: None,
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: Some(3.1),
            },
            HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: None,
                equivalent_productivity_mw_per_m3s: Some(4.0),
                reference_outflow_m3s: None,
                specific_productivity_mw_per_m3s_per_m: Some(0.009),
                integrated_equivalent_productivity_mw_per_m3s: Some(3.9),
            },
            HydroEnergyProductivityRow {
                hydro_id: EntityId(2),
                stage_id: None,
                equivalent_productivity_mw_per_m3s: Some(5.0),
                reference_outflow_m3s: Some(200.0),
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: None,
            },
        ];
        let o = build_hydro_energy_productivity_override(&rows).expect("override builds");
        assert_eq!(
            o.equivalent_productivity(EntityId(1), StageId(0)),
            Some(3.6)
        );
        assert_eq!(
            o.equivalent_productivity(EntityId(1), StageId(1)),
            Some(4.0)
        );
        assert_eq!(
            o.equivalent_productivity(EntityId(2), StageId(0)),
            Some(5.0)
        );
        assert_eq!(o.equivalent_productivity(EntityId(3), StageId(0)), None);
        assert_eq!(o.reference_outflow(EntityId(2), StageId(0)), Some(200.0));
        assert_eq!(o.reference_outflow(EntityId(1), StageId(0)), None);
        assert_eq!(
            o.specific_productivity(EntityId(1), StageId(0)),
            Some(0.009)
        );
        assert_eq!(
            o.specific_productivity(EntityId(1), StageId(1)),
            Some(0.009)
        );
        assert_eq!(o.specific_productivity(EntityId(2), StageId(0)), None);
        assert_eq!(
            o.integrated_equivalent_productivity(EntityId(1), StageId(0)),
            Some(3.1)
        );
        assert_eq!(
            o.integrated_equivalent_productivity(EntityId(1), StageId(1)),
            Some(3.9)
        );
        assert_eq!(
            o.integrated_equivalent_productivity(EntityId(2), StageId(0)),
            None,
            "a ρ_eq override never implies an integrated override"
        );
    }

    #[test]
    fn test_build_override_rejects_duplicate_hydro_stage() {
        let rows = vec![
            HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: Some(0),
                equivalent_productivity_mw_per_m3s: Some(3.6),
                reference_outflow_m3s: None,
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: None,
            },
            HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: Some(0),
                equivalent_productivity_mw_per_m3s: None,
                reference_outflow_m3s: Some(200.0),
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: None,
            },
        ];
        let err = build_hydro_energy_productivity_override(&rows).unwrap_err();
        match err {
            LoadError::SchemaError { field, .. } => {
                assert_eq!(field, "hydro_energy_productivity.duplicate_entry");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_build_override_distinguishes_null_and_concrete_stages() {
        let rows = vec![
            HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: None,
                equivalent_productivity_mw_per_m3s: Some(2.0),
                reference_outflow_m3s: None,
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: None,
            },
            HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: Some(0),
                equivalent_productivity_mw_per_m3s: Some(3.0),
                reference_outflow_m3s: None,
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: None,
            },
        ];
        let o = build_hydro_energy_productivity_override(&rows).expect("override builds");
        assert_eq!(
            o.equivalent_productivity(EntityId(1), StageId(0)),
            Some(3.0)
        );
        assert_eq!(
            o.equivalent_productivity(EntityId(1), StageId(1)),
            Some(2.0)
        );
    }

    #[test]
    fn resolve_specific_productivity_applies_override_then_entity_default() {
        let rows = vec![HydroEnergyProductivityRow {
            hydro_id: EntityId(1),
            stage_id: None,
            equivalent_productivity_mw_per_m3s: None,
            reference_outflow_m3s: None,
            specific_productivity_mw_per_m3s_per_m: Some(0.009),
            integrated_equivalent_productivity_mw_per_m3s: None,
        }];
        let o = build_hydro_energy_productivity_override(&rows).expect("override builds");

        assert_eq!(
            o.resolve_specific_productivity(EntityId(1), StageId(0), Some(0.5)),
            Some(0.009),
            "override wins over entity_default"
        );
        assert_eq!(
            o.resolve_specific_productivity(EntityId(2), StageId(0), Some(0.5)),
            Some(0.5),
            "entity_default applies when no override exists"
        );
        assert_eq!(
            o.resolve_specific_productivity(EntityId(3), StageId(0), None),
            None,
            "None when neither source supplies a value"
        );
    }

    fn insertion_order_rows() -> Vec<HydroEnergyProductivityRow> {
        (0..16)
            .flat_map(|hydro| {
                [Some(0), Some(1), None].map(|stage_id| {
                    let tag = f64::from(hydro) * 10.0 + stage_id.map_or(5.0, f64::from);
                    HydroEnergyProductivityRow {
                        hydro_id: EntityId(hydro),
                        stage_id,
                        equivalent_productivity_mw_per_m3s: Some(tag + 0.1),
                        reference_outflow_m3s: Some(tag + 0.2),
                        specific_productivity_mw_per_m3s_per_m: Some(tag + 0.3),
                        integrated_equivalent_productivity_mw_per_m3s: Some(tag + 0.4),
                    }
                })
            })
            .collect()
    }

    fn folded(rows: &[HydroEnergyProductivityRow]) -> u64 {
        build_hydro_energy_productivity_override(rows)
            .expect("override builds")
            .fold_fingerprint(FNV1A_OFFSET)
    }

    #[test]
    fn fingerprint_is_independent_of_insertion_order() {
        let rows = insertion_order_rows();
        let reversed: Vec<_> = rows.iter().rev().cloned().collect();
        let base = folded(&rows);
        assert_eq!(base, folded(&reversed));

        let mut bumped = rows;
        bumped[20].reference_outflow_m3s = bumped[20]
            .reference_outflow_m3s
            .map(|value| f64::from_bits(value.to_bits() + 1));
        assert_ne!(base, folded(&bumped));
    }

    #[test]
    fn test_default_override_returns_none_for_every_accessor() {
        let o = HydroEnergyProductivityOverride::default();
        assert_eq!(o.equivalent_productivity(EntityId(1), StageId(0)), None);
        assert_eq!(o.reference_outflow(EntityId(1), StageId(0)), None);
        assert_eq!(o.specific_productivity(EntityId(1), StageId(0)), None);
    }

    /// A stage-specific row keyed at a non-0-based domain `stage_id` (e.g. a
    /// study whose stages start at id 60) resolves at `StageId(60)`, never at
    /// study position 0 — the accessor takes a domain id, so there is no
    /// position to accidentally key on.
    #[test]
    fn test_non_zero_based_stage_id_resolves_by_domain_id_not_position() {
        let rows = vec![HydroEnergyProductivityRow {
            hydro_id: EntityId(1),
            stage_id: Some(60),
            equivalent_productivity_mw_per_m3s: Some(7.2),
            reference_outflow_m3s: None,
            specific_productivity_mw_per_m3s_per_m: None,
            integrated_equivalent_productivity_mw_per_m3s: None,
        }];
        let o = build_hydro_energy_productivity_override(&rows).expect("override builds");
        assert_eq!(
            o.equivalent_productivity(EntityId(1), StageId(60)),
            Some(7.2)
        );
        assert_eq!(o.equivalent_productivity(EntityId(1), StageId(0)), None);
    }
}
