//! Initial conditions for the optimization study.
//!
//! [`InitialConditions`] holds the reservoir storage levels and past inflow
//! values at the start of the study. Two storage arrays are kept separate
//! because filling hydros can have an initial volume below dead storage
//! (`min_storage_hm3`), which is not a valid operating level for regular hydros.
//!
//! See `internal-structures.md §16` and `input-constraints.md §1` for the
//! full specification including validation rules.
//!
//! # Examples
//!
//! ```
//! use chrono::NaiveDate;
//! use novomodelo_core::{AnticipatedCommitmentHistory, EntityId, HydroStorage, InitialConditions};
//!
//! let ic = InitialConditions {
//!     storage: vec![
//!         HydroStorage { hydro_id: EntityId(0), value_hm3: 15_000.0 },
//!         HydroStorage { hydro_id: EntityId(1), value_hm3:  8_500.0 },
//!     ],
//!     filling_storage: vec![
//!         HydroStorage { hydro_id: EntityId(10), value_hm3: 200.0 },
//!     ],
//!     past_anticipated_commitments: vec![
//!         AnticipatedCommitmentHistory {
//!             thermal_id: EntityId(20),
//!             start_date: NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
//!             end_date: NaiveDate::from_ymd_opt(2026, 2, 1).unwrap(),
//!             value_mw: 100.0,
//!         },
//!     ],
//!     ..InitialConditions::default()
//! };
//!
//! assert_eq!(ic.storage.len(), 2);
//! assert_eq!(ic.filling_storage.len(), 1);
//! assert_eq!(ic.past_anticipated_commitments.len(), 1);
//! assert_eq!(ic.recent_observations.len(), 0);
//! assert_eq!(ic.past_defluences.len(), 0);
//! ```

use chrono::{NaiveDate, NaiveDateTime};

use crate::{EntityId, ThermalUnit};

/// Initial storage volume for a single hydro plant.
///
/// For operating hydros, `value_hm3` must be within
/// `[min_storage_hm3, max_storage_hm3]` (validated by `novomodelo-io`).
/// For filling hydros (present in [`InitialConditions::filling_storage`]),
/// `value_hm3` must be within `[0.0, min_storage_hm3)` — strictly below the
/// dead volume (validated by `novomodelo-io`). Equality with `min_storage_hm3`
/// belongs to neither the filling range nor the operating range.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HydroStorage {
    /// Hydro plant identifier. Must reference a hydro entity in the system.
    pub hydro_id: EntityId,
    /// Reservoir volume at the start of the study, in hm³.
    pub value_hm3: f64,
}

/// Past defluence (release) for the arc fed by a single upstream hydro over a
/// specific date range.
///
/// Used to seed the in-transit water travel-time buckets from an arc's
/// pre-study upstream releases. Each entry represents the average release rate
/// (in m³/s) over `[start_date, end_date)` — `end_date` exclusive, must be
/// after `start_date` — for one upstream hydro. Multiple entries per hydro are
/// allowed; date ranges for the same hydro must not overlap, though adjacent
/// ranges (`start_date == previous end_date`) are accepted.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HydroPastDefluence {
    /// Upstream hydro plant identifier whose release feeds the arc. Must
    /// reference a hydro entity in the system.
    pub hydro_id: EntityId,
    /// Start of the release window (inclusive).
    pub start_date: NaiveDate,
    /// End of the release window (exclusive). Must be after `start_date`.
    pub end_date: NaiveDate,
    /// Average release rate over the window, in m³/s. Must be finite and
    /// non-negative.
    pub value_m3s: f64,
}

/// One externally-decided anticipated-commitment window for a single thermal
/// plant.
///
/// A commitment is a `[start_date, end_date)` window (`end_date` exclusive,
/// after `start_date`) carrying `value_mw`, the MW rate the LP delivers held
/// constant over the window — mirroring [`HydroPastDefluence`]'s windowed
/// shape. A plant with `N` committed pre-study delivery stages is expressed as
/// contiguous windows tiling those stages; the LP integrates the rate against
/// each covered stage's duration through the fishing equality
/// `sum_b gen[i][b] * block_hours_b == value_mw * stage_total_hours`. The
/// decisions are sunk cost: their per-MWh cost does not enter the study
/// objective.
///
/// # Sorting invariant
///
/// Callers MUST sort the containing `Vec<AnticipatedCommitmentHistory>` by
/// `(thermal_id, start_date)` ascending before
/// `SystemBuilder::initial_conditions`, to satisfy declaration-order invariance.
///
/// # Division of responsibility
///
/// `novomodelo-core` has no view of the entity registry or the stage calendar, so
/// the `novomodelo-io` semantic validator (not `novomodelo-core`) enforces:
/// - The plant's windows tile the delivery stages it decides before the study
///   at coverage `1.0` — no gap, no overlap. Those stages fall on both sides of
///   the study horizon: the leading in-study stages and, when the plant's lead
///   reaches past the horizon, the post-horizon stages it decides before the
///   study. A window may not cover a stage the study itself decides, nor one
///   past the plant's decision reach (a hard error, no fallback; the "Pre-study
///   anticipated commitments: calendar-derived coverage" contract).
/// - Every window's `value_mw` in `[min_generation_mw, max_generation_mw]` (an
///   out-of-bounds rate makes the covered stage's fishing equality infeasible).
/// - `thermal_id` references a thermal whose `anticipated_config` is `Some`.
/// - Every anticipated thermal has at least one window and no two windows share
///   a `(thermal_id, start_date)`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AnticipatedCommitmentHistory {
    /// Thermal plant identifier. Must reference an anticipated thermal entity.
    pub thermal_id: EntityId,
    /// Start of the commitment window (inclusive).
    pub start_date: NaiveDate,
    /// End of the commitment window (exclusive). Must be after `start_date`.
    pub end_date: NaiveDate,
    /// Externally-decided MW rate delivered over the window, held constant.
    pub value_mw: f64,
}

/// Observed inflow for a single hydro plant over a specific date range.
///
/// Used to seed the lag accumulator when a study begins mid-season. Each entry
/// represents the average inflow (in m³/s) observed between `start_date`
/// (inclusive) and `end_date` (exclusive) for one hydro. Multiple entries per
/// hydro are allowed for rolling revisions with several observed weeks.
///
/// Date ranges for the same hydro must not overlap; adjacent ranges
/// (`start_date == previous end_date`) are accepted.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RecentObservation {
    /// Hydro plant identifier. Must reference a hydro entity in the system.
    pub hydro_id: EntityId,
    /// Start of the observation period (inclusive).
    pub start_date: NaiveDate,
    /// End of the observation period (exclusive). Must be after `start_date`.
    pub end_date: NaiveDate,
    /// Average inflow observed during the period, in m³/s. Must be finite;
    /// negative values are accepted (the quantity is incremental inflow).
    pub value_m3s: f64,
}

/// Direction of a thermal unit's last on/off switch.
///
/// Postcard encodes variants by position: append new variants, never reorder
/// (pinned by `thermal_unit_switch_postcard_discriminant_pin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ThermalUnitSwitch {
    /// Switched on.
    On,
    /// Switched off.
    Off,
}

/// The last on/off switch of one thermal unit before the study start; [`thermal_unit_phase_at`]
/// derives its phase from the clocks documented on [`ThermalUnit`]. Every declared unit has
/// exactly one record.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThermalUnitInitialState {
    /// Owning plant.
    pub thermal_id: EntityId,
    /// Unit, unique within the plant.
    pub unit_id: EntityId,
    /// Direction of the switch.
    pub last_switch: ThermalUnitSwitch,
    /// Instant of the switch.
    pub switched_at: NaiveDateTime,
}

/// Phase of a thermal unit at an instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalUnitPhase {
    /// On, inside the startup trajectory.
    StartingUp {
        /// Startup trajectory level held at the instant.
        level_index: usize,
    },
    /// On, past the startup trajectory.
    Dispatchable {
        /// Hours until a switch-off is allowed; `0` when it already is.
        shutdown_allowed_in_hours: f64,
    },
    /// Off, inside the shutdown trajectory.
    ShuttingDown {
        /// Shutdown trajectory level held at the instant.
        level_index: usize,
    },
    /// Off, past the shutdown trajectory.
    Off {
        /// Hours until a switch-on is allowed; `0` when it already is.
        min_down_remaining_hours: f64,
    },
}

/// Derives the phase of `unit` at `t0` from its last switch in `state`.
///
/// `None` when `state.switched_at` is after `t0`, or when either trajectory's duration is not a
/// whole number of seconds or overflows `i64` seconds.
#[must_use]
pub fn thermal_unit_phase_at(
    unit: &ThermalUnit,
    state: &ThermalUnitInitialState,
    t0: NaiveDateTime,
) -> Option<ThermalUnitPhase> {
    let startup_step_s = unit.startup_trajectory.step_seconds()?;
    let shutdown_step_s = unit.shutdown_trajectory.step_seconds()?;
    let startup_s = unit.startup_trajectory.duration_seconds()?;
    let shutdown_s = unit.shutdown_trajectory.duration_seconds()?;
    if state.switched_at > t0 {
        return None;
    }
    let elapsed_s = (t0 - state.switched_at).num_seconds();

    match state.last_switch {
        ThermalUnitSwitch::On if elapsed_s < startup_s => Some(ThermalUnitPhase::StartingUp {
            level_index: usize::try_from(elapsed_s / startup_step_s).ok()?,
        }),
        ThermalUnitSwitch::On => {
            #[allow(clippy::cast_precision_loss)]
            let remaining_s = ((startup_s as f64)
                .max(unit.min_up_time_hours * 3600.0 - shutdown_s as f64)
                - elapsed_s as f64)
                .max(0.0);
            Some(ThermalUnitPhase::Dispatchable {
                shutdown_allowed_in_hours: remaining_s / 3600.0,
            })
        }
        ThermalUnitSwitch::Off if elapsed_s < shutdown_s => Some(ThermalUnitPhase::ShuttingDown {
            level_index: usize::try_from(elapsed_s / shutdown_step_s).ok()?,
        }),
        ThermalUnitSwitch::Off => {
            #[allow(clippy::cast_precision_loss)]
            let remaining_s =
                (unit.min_down_time_hours * 3600.0 - (elapsed_s - shutdown_s) as f64).max(0.0);
            Some(ThermalUnitPhase::Off {
                min_down_remaining_hours: remaining_s / 3600.0,
            })
        }
    }
}

/// Average output of one unit over the half-open window `[start, end)`. Mandatory for a unit
/// dispatchable at the study start, refused for any other; the newest window ends at the study
/// start and its average is the unit's output there; the reach into the past is not validated.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThermalUnitPastGeneration {
    /// Owning plant.
    pub thermal_id: EntityId,
    /// Unit, unique within the plant.
    pub unit_id: EntityId,
    /// Start of the window (inclusive).
    pub start: NaiveDateTime,
    /// End of the window (exclusive).
    pub end: NaiveDateTime,
    /// Average output over the window, in MW.
    pub value_mw: f64,
}

/// Operating status of a hydro unit at the start of the study.
///
/// Postcard encodes variants by position: append new variants, never reorder
/// (pinned by `hydro_unit_status_postcard_discriminant_pin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HydroUnitStatus {
    /// Offline.
    Off,
    /// Online.
    On,
}

/// Initial state of one hydro unit at the start of the study.
///
/// - **Timing.** `status`, `previous_generation_mw` and `previous_turbined_m3s` describe
///   the same pre-study interval as on [`ThermalUnitInitialState`]; each previous value
///   is the average over it.
/// - **Clock.** `time_in_state_hours` counts the hours the unit has been continuously in
///   `status` at the study start. The obligation left then is
///   `max(0, min_up_time_hours - time_in_state_hours)` for `On` and
///   `max(0, min_down_time_hours - time_in_state_hours)` for `Off`
///   ([`HydroUnit`](crate::HydroUnit)); nothing enforces it.
/// - **Optional per unit.** A unit may have no record; its initial state is then
///   undefined.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HydroUnitInitialState {
    /// Owning plant.
    pub hydro_id: EntityId,
    /// Owning group, unique within the plant.
    pub group_id: EntityId,
    /// Unit, unique within the group.
    pub unit_id: EntityId,
    /// Operating status.
    pub status: HydroUnitStatus,
    /// Time in the current status \[h\]; a large finite value for "indefinitely".
    pub time_in_state_hours: f64,
    /// Average generation \[MW\].
    pub previous_generation_mw: f64,
    /// Average turbined flow \[m³/s\].
    pub previous_turbined_m3s: f64,
}

/// Initial system state at the start of the optimization study.
///
/// Arrays are sorted by entity ID (then start date, where entries carry one) to
/// satisfy declaration-order invariance. The file loader sorts every array except
/// `thermal_unit_states`, `thermal_unit_past_generation` and `hydro_unit_states`, which
/// [`SystemBuilder::build`](crate::SystemBuilder::build) sorts; `build` does not
/// re-sort the others.
///
/// A hydro must appear in exactly one of the two storage arrays, never both:
/// hydros with a `filling` configuration belong in [`filling_storage`], all
/// others (including late-entry hydros) in
/// [`storage`](InitialConditions::storage).
///
/// The `#[serde(default)]` fields below (`past_anticipated_commitments` onward)
/// are part of the postcard wire format MPI broadcast round-trips: a new field
/// must be appended as the last field, never inserted earlier. Each is always emitted on output, even
/// when empty: `skip_serializing_if` would break the postcard round-trip.
///
/// [`filling_storage`]: InitialConditions::filling_storage
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InitialConditions {
    /// Initial storage for operating hydros, in hm³ per hydro.
    pub storage: Vec<HydroStorage>,
    /// Initial storage for filling hydros (below dead volume), in hm³ per hydro.
    ///
    /// Tied to the hydro's
    /// [`FillingConfig::start_stage_id`](crate::FillingConfig::start_stage_id):
    /// `start_stage_id == 0` means a partially-filled stage-0 level in
    /// `[0, min_storage_hm3)`; `> 0` means `0` (empty pit), frozen through the
    /// `PreFilling` phase until Filling begins.
    pub filling_storage: Vec<HydroStorage>,
    /// Past externally-decided anticipated commitments per anticipated thermal
    /// plant; empty without any. See [`AnticipatedCommitmentHistory`] for the
    /// per-entry contract and sunk-cost semantics.
    #[cfg_attr(feature = "serde", serde(default))]
    pub past_anticipated_commitments: Vec<AnticipatedCommitmentHistory>,
    /// Observed inflow data for partial periods before the study start, to seed
    /// the lag accumulator when a study begins mid-season. See
    /// [`RecentObservation`] for the per-entry contract.
    #[cfg_attr(feature = "serde", serde(default))]
    pub recent_observations: Vec<RecentObservation>,
    /// Past defluence (release) windows per arc, keyed by the upstream hydro
    /// whose release feeds the arc; empty when no arcs need seeding. See
    /// [`HydroPastDefluence`] for the per-entry contract.
    #[cfg_attr(feature = "serde", serde(default))]
    pub past_defluences: Vec<HydroPastDefluence>,
    /// Initial state per thermal unit, keyed by `(thermal_id, unit_id)`; see
    /// [`ThermalUnitInitialState`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub thermal_unit_states: Vec<ThermalUnitInitialState>,
    /// Past-generation windows per thermal unit; see [`ThermalUnitPastGeneration`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub thermal_unit_past_generation: Vec<ThermalUnitPastGeneration>,
    /// Initial state per hydro unit, keyed by `(hydro_id, group_id, unit_id)`; see
    /// [`HydroUnitInitialState`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub hydro_unit_states: Vec<HydroUnitInitialState>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PowerTrajectory;
    #[cfg(feature = "serde")]
    use crate::test_support::{
        HydroUnitStateSpec, f64_bits_eq, make_hydro_unit_state, make_thermal_unit_past_generation,
    };
    use crate::test_support::{date_time, make_thermal_unit, make_thermal_unit_state};

    #[test]
    fn test_initial_conditions_construction() {
        let ic = InitialConditions {
            storage: vec![
                HydroStorage {
                    hydro_id: EntityId(0),
                    value_hm3: 15_000.0,
                },
                HydroStorage {
                    hydro_id: EntityId(1),
                    value_hm3: 8_500.0,
                },
            ],
            filling_storage: vec![HydroStorage {
                hydro_id: EntityId(10),
                value_hm3: 200.0,
            }],
            ..InitialConditions::default()
        };

        assert_eq!(ic.storage.len(), 2);
        assert_eq!(ic.filling_storage.len(), 1);
        assert_eq!(ic.storage[0].hydro_id, EntityId(0));
        assert_eq!(ic.storage[0].value_hm3, 15_000.0);
        assert_eq!(ic.storage[1].hydro_id, EntityId(1));
        assert_eq!(ic.filling_storage[0].hydro_id, EntityId(10));
        assert_eq!(ic.filling_storage[0].value_hm3, 200.0);
        assert!(ic.recent_observations.is_empty());
    }

    #[test]
    fn test_initial_conditions_default_is_empty() {
        let ic = InitialConditions::default();
        assert!(ic.storage.is_empty());
        assert!(ic.filling_storage.is_empty());
        assert!(ic.recent_observations.is_empty());
    }

    #[test]
    fn test_hydro_storage_clone() {
        let hs = HydroStorage {
            hydro_id: EntityId(5),
            value_hm3: 1_234.5,
        };
        let cloned = hs.clone();
        assert_eq!(hs, cloned);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_initial_conditions_serde_roundtrip() {
        let ic = InitialConditions {
            storage: vec![
                HydroStorage {
                    hydro_id: EntityId(0),
                    value_hm3: 15_000.0,
                },
                HydroStorage {
                    hydro_id: EntityId(1),
                    value_hm3: 8_500.0,
                },
            ],
            filling_storage: vec![HydroStorage {
                hydro_id: EntityId(10),
                value_hm3: 200.0,
            }],
            ..InitialConditions::default()
        };

        let json = serde_json::to_string(&ic).unwrap();
        let deserialized: InitialConditions = serde_json::from_str(&json).unwrap();
        assert_eq!(ic, deserialized);
    }

    #[test]
    fn test_recent_observation_construction_and_clone() {
        let obs = RecentObservation {
            hydro_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            value_m3s: 500.0,
        };
        let cloned = obs.clone();
        assert_eq!(obs, cloned);
    }

    #[test]
    fn test_initial_conditions_construction_with_recent_observations() {
        let ic = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            recent_observations: vec![RecentObservation {
                hydro_id: EntityId(0),
                start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                    .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                    .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                value_m3s: 500.0,
            }],
            ..InitialConditions::default()
        };
        assert_eq!(ic.recent_observations.len(), 1);
        assert_eq!(ic.recent_observations[0].hydro_id, EntityId(0));
        assert_eq!(ic.recent_observations[0].value_m3s, 500.0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_initial_conditions_serde_roundtrip_with_recent_observations() {
        let ic = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            recent_observations: vec![
                RecentObservation {
                    hydro_id: EntityId(0),
                    start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    value_m3s: 500.0,
                },
                RecentObservation {
                    hydro_id: EntityId(0),
                    start_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    end_date: NaiveDate::from_ymd_opt(2026, 4, 11)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    value_m3s: 480.0,
                },
            ],
            ..InitialConditions::default()
        };
        let json = serde_json::to_string(&ic).unwrap();
        let deserialized: InitialConditions = serde_json::from_str(&json).unwrap();
        assert_eq!(ic, deserialized);
        assert_eq!(deserialized.recent_observations.len(), 2);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_initial_conditions_serde_default_recent_observations_absent() {
        let json = r#"{"storage":[],"filling_storage":[]}"#;
        let ic: InitialConditions = serde_json::from_str(json).unwrap();
        assert!(ic.recent_observations.is_empty());
    }

    // --- AnticipatedCommitmentHistory tests ---

    #[test]
    fn test_past_anticipated_commitments_default_empty() {
        let ic = InitialConditions::default();
        assert!(ic.past_anticipated_commitments.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_anticipated_commitment_history_serde_roundtrip() {
        let ach = AnticipatedCommitmentHistory {
            thermal_id: EntityId(7),
            start_date: NaiveDate::from_ymd_opt(2026, 1, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            end_date: NaiveDate::from_ymd_opt(2026, 2, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            value_mw: 100.0,
        };
        let json = serde_json::to_string(&ach).unwrap();
        let deserialized: AnticipatedCommitmentHistory = serde_json::from_str(&json).unwrap();
        assert_eq!(ach, deserialized);
        assert!(
            !json.contains("season_ids"),
            "JSON must not contain 'season_ids', got: {json}"
        );
    }

    #[test]
    fn test_initial_conditions_with_anticipated_commitments() {
        let ic = InitialConditions {
            past_anticipated_commitments: vec![
                AnticipatedCommitmentHistory {
                    thermal_id: EntityId(3),
                    start_date: NaiveDate::from_ymd_opt(2026, 1, 1)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    end_date: NaiveDate::from_ymd_opt(2026, 2, 1)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    value_mw: 50.0,
                },
                AnticipatedCommitmentHistory {
                    thermal_id: EntityId(5),
                    start_date: NaiveDate::from_ymd_opt(2026, 1, 1)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    end_date: NaiveDate::from_ymd_opt(2026, 2, 1)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    value_mw: 200.0,
                },
            ],
            ..InitialConditions::default()
        };
        assert_eq!(ic.past_anticipated_commitments.len(), 2);
        assert_eq!(ic.past_anticipated_commitments[0].thermal_id, EntityId(3));
        assert_eq!(ic.past_anticipated_commitments[0].value_mw, 50.0);
        assert_eq!(ic.past_anticipated_commitments[1].thermal_id, EntityId(5));
        assert_eq!(ic.past_anticipated_commitments[1].value_mw, 200.0);
    }

    /// Compile-time enforcement that `AnticipatedCommitmentHistory` carries the
    /// windowed field set (`thermal_id`, `start_date`, `end_date`, `value_mw`)
    /// and no `season_ids` or positional per-stage MW vector field.
    ///
    /// Rust's exhaustive struct-literal syntax will fail to compile if any
    /// undeclared field is present or any declared field is missing.
    #[test]
    fn test_anticipated_commitment_history_has_no_season_ids_field() {
        let ach = AnticipatedCommitmentHistory {
            thermal_id: EntityId(0),
            start_date: NaiveDate::from_ymd_opt(2026, 1, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            end_date: NaiveDate::from_ymd_opt(2026, 2, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            value_mw: 0.0,
        };
        assert_eq!(ach.thermal_id, EntityId(0));
        assert_eq!(ach.value_mw, 0.0);
    }

    // --- HydroPastDefluence / past_defluences tests ---

    #[test]
    fn test_hydro_past_defluence_construction_and_clone() {
        let hpd = HydroPastDefluence {
            hydro_id: EntityId(4),
            start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            value_m3s: 700.0,
        };
        assert_eq!(hpd.hydro_id, EntityId(4));
        assert_eq!(hpd.value_m3s, 700.0);
        assert_eq!(hpd.clone(), hpd);
    }

    #[test]
    fn test_past_defluences_default_empty() {
        let ic = InitialConditions::default();
        assert!(ic.past_defluences.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_initial_conditions_serde_default_past_defluences_absent() {
        let json = r#"{"storage":[],"filling_storage":[]}"#;
        let ic: InitialConditions = serde_json::from_str(json).unwrap();
        assert!(ic.past_defluences.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_past_defluences_postcard_round_trip() {
        let ic = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            past_defluences: vec![
                HydroPastDefluence {
                    hydro_id: EntityId(0),
                    start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    value_m3s: 700.0,
                },
                HydroPastDefluence {
                    hydro_id: EntityId(0),
                    start_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    end_date: NaiveDate::from_ymd_opt(2026, 4, 11)
                        .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                    value_m3s: 650.0,
                },
            ],
            ..InitialConditions::default()
        };

        let bytes = postcard::to_allocvec(&ic).unwrap();
        let restored: InitialConditions = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(ic, restored);
        assert_eq!(bytes, postcard::to_allocvec(&restored).unwrap());
        assert_eq!(restored.past_defluences.len(), 2);
    }

    #[cfg(feature = "serde")]
    fn past_defluence_window() -> HydroPastDefluence {
        HydroPastDefluence {
            hydro_id: EntityId(0),
            start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
            value_m3s: 700.0,
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_thermal_unit_past_generation_postcard_field_order_precedes_hydro_unit_states() {
        let base = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            recent_observations: vec![RecentObservation {
                hydro_id: EntityId(0),
                start_date: NaiveDate::from_ymd_opt(2026, 4, 1)
                    .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                end_date: NaiveDate::from_ymd_opt(2026, 4, 4)
                    .unwrap_or_else(|| unreachable!("hardcoded date is valid")),
                value_m3s: 500.0,
            }],
            past_defluences: vec![past_defluence_window()],
            thermal_unit_states: vec![ThermalUnitInitialState {
                last_switch: ThermalUnitSwitch::On,
                ..make_thermal_unit_state(1, 1)
            }],
            ..InitialConditions::default()
        };
        let mut with_window = base.clone();
        with_window.thermal_unit_past_generation = vec![make_thermal_unit_past_generation(
            1,
            1,
            "2026-03-31T23:00:00",
            "2026-04-01T00:00:00",
            45.0,
        )];

        let prefix = postcard::to_allocvec(&base).unwrap();
        let full = postcard::to_allocvec(&with_window).unwrap();

        assert!(full.len() > prefix.len());
        assert_eq!(
            &full[..prefix.len() - 2],
            &prefix[..prefix.len() - 2],
            "thermal_unit_past_generation must serialize after every earlier field"
        );
        assert_eq!(
            full.last(),
            Some(&0x00),
            "an empty hydro_unit_states list must be the final byte"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_hydro_unit_states_postcard_field_order_is_last() {
        let base = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            past_defluences: vec![past_defluence_window()],
            thermal_unit_states: thermal_unit_state_records().to_vec(),
            ..InitialConditions::default()
        };
        let mut with_state = base.clone();
        with_state.hydro_unit_states = hydro_unit_state_records().to_vec();

        let prefix = postcard::to_allocvec(&base).unwrap();
        let full = postcard::to_allocvec(&with_state).unwrap();

        assert_eq!(
            prefix.last(),
            Some(&0x00),
            "an empty hydro_unit_states list encodes as one trailing length byte"
        );
        assert!(full.len() > prefix.len());
        assert_eq!(
            &full[..prefix.len() - 1],
            &prefix[..prefix.len() - 1],
            "hydro_unit_states must serialize last (append-last wire contract)"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn initial_conditions_json_without_thermal_unit_states_key_loads_with_no_records() {
        let json = r#"{
            "storage": [{"hydro_id": 0, "value_hm3": 1000.0}],
            "filling_storage": [],
            "past_anticipated_commitments": [],
            "recent_observations": [],
            "past_defluences": []
        }"#;
        let ic: InitialConditions = serde_json::from_str(json).unwrap();
        assert!(ic.thermal_unit_states.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn initial_conditions_json_without_thermal_unit_past_generation_key_loads_with_no_windows() {
        let json = r#"{
            "storage": [{"hydro_id": 0, "value_hm3": 1000.0}],
            "filling_storage": [],
            "past_anticipated_commitments": [],
            "recent_observations": [],
            "past_defluences": [],
            "thermal_unit_states": []
        }"#;
        let ic: InitialConditions = serde_json::from_str(json).unwrap();
        assert!(ic.thermal_unit_past_generation.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn initial_conditions_postcard_roundtrip_preserves_thermal_unit_states() {
        let ic = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            past_defluences: vec![past_defluence_window()],
            thermal_unit_states: thermal_unit_state_records().to_vec(),
            ..InitialConditions::default()
        };

        let bytes = postcard::to_allocvec(&ic).unwrap();
        let restored: InitialConditions = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(ic, restored);
        assert_eq!(bytes, postcard::to_allocvec(&restored).unwrap());
        assert_eq!(restored.thermal_unit_states.len(), 4);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn initial_conditions_json_without_hydro_unit_states_key_loads_with_no_records() {
        let ic = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            thermal_unit_states: thermal_unit_state_records().to_vec(),
            ..InitialConditions::default()
        };
        let mut value = serde_json::to_value(&ic).unwrap();
        assert!(
            value
                .as_object_mut()
                .unwrap()
                .remove("hydro_unit_states")
                .is_some(),
            "hydro_unit_states must always be serialized"
        );

        let restored: InitialConditions = serde_json::from_value(value).unwrap();
        assert!(restored.hydro_unit_states.is_empty());
        assert_eq!(restored, ic);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn initial_conditions_postcard_roundtrip_preserves_hydro_unit_states() {
        let ic = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(0),
                value_hm3: 1_000.0,
            }],
            past_defluences: vec![past_defluence_window()],
            thermal_unit_states: thermal_unit_state_records().to_vec(),
            hydro_unit_states: hydro_unit_state_records().to_vec(),
            ..InitialConditions::default()
        };

        let bytes = postcard::to_allocvec(&ic).unwrap();
        let restored: InitialConditions = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(ic, restored);
        assert_eq!(bytes, postcard::to_allocvec(&restored).unwrap());
        assert_eq!(restored.hydro_unit_states.len(), 2);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn thermal_unit_switch_postcard_discriminant_pin() {
        let pins = [
            (ThermalUnitSwitch::On, 0x00_u8),
            (ThermalUnitSwitch::Off, 0x01),
        ];
        for (switch, discriminant) in pins {
            let bytes = postcard::to_allocvec(&switch).unwrap();
            assert_eq!(
                bytes,
                vec![discriminant],
                "{switch:?} must serialize to the single postcard byte {discriminant:#04x}"
            );
            let restored: ThermalUnitSwitch = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(restored, switch);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn thermal_unit_switch_serializes_as_bare_string() {
        let expected = [
            (ThermalUnitSwitch::On, r#""On""#),
            (ThermalUnitSwitch::Off, r#""Off""#),
        ];
        for (switch, json) in expected {
            assert_eq!(serde_json::to_string(&switch).unwrap(), json);
            let restored: ThermalUnitSwitch = serde_json::from_str(json).unwrap();
            assert_eq!(restored, switch);
        }
    }

    #[cfg(feature = "serde")]
    const THERMAL_UNIT_STATE_KEYS: [&str; 4] =
        ["thermal_id", "unit_id", "last_switch", "switched_at"];

    #[cfg(feature = "serde")]
    fn thermal_unit_state_records() -> [ThermalUnitInitialState; 4] {
        [
            (1, 1, ThermalUnitSwitch::Off, "2025-12-31T18:00:00"),
            (1, 2, ThermalUnitSwitch::On, "2026-01-01T00:00:00"),
            (2, 1, ThermalUnitSwitch::On, "2026-03-31T23:30:00"),
            (2, 2, ThermalUnitSwitch::Off, "2026-03-31T12:15:30"),
        ]
        .map(
            |(thermal_id, unit_id, last_switch, switched_at)| ThermalUnitInitialState {
                last_switch,
                switched_at: date_time(switched_at),
                ..make_thermal_unit_state(thermal_id, unit_id)
            },
        )
    }

    #[cfg(feature = "serde")]
    #[test]
    fn thermal_unit_initial_state_json_roundtrip_preserves_every_field() {
        for record in thermal_unit_state_records() {
            let json = serde_json::to_string(&record).unwrap();
            let restored: ThermalUnitInitialState = serde_json::from_str(&json).unwrap();
            assert_eq!(restored, record);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn thermal_unit_initial_state_postcard_roundtrip_preserves_every_field() {
        for record in thermal_unit_state_records() {
            let bytes = postcard::to_allocvec(&record).unwrap();
            let restored: ThermalUnitInitialState = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(restored, record);
            assert_eq!(postcard::to_allocvec(&restored).unwrap(), bytes);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn thermal_unit_initial_state_document_missing_any_key_fails_to_deserialize() {
        let [_, record, ..] = thermal_unit_state_records();
        let value = serde_json::to_value(record).unwrap();
        assert_eq!(
            value.as_object().unwrap().len(),
            THERMAL_UNIT_STATE_KEYS.len(),
            "a field was added or removed without updating THERMAL_UNIT_STATE_KEYS"
        );
        for key in THERMAL_UNIT_STATE_KEYS {
            let mut document = value.clone();
            document.as_object_mut().unwrap().remove(key);
            assert!(
                serde_json::from_value::<ThermalUnitInitialState>(document).is_err(),
                "document without `{key}` must fail to deserialize"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hydro_unit_status_postcard_discriminant_pin() {
        let pins = [(HydroUnitStatus::Off, 0x00_u8), (HydroUnitStatus::On, 0x01)];
        for (status, discriminant) in pins {
            let bytes = postcard::to_allocvec(&status).unwrap();
            assert_eq!(
                bytes,
                vec![discriminant],
                "{status:?} must serialize to the single postcard byte {discriminant:#04x}"
            );
            let restored: HydroUnitStatus = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(restored, status);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hydro_unit_status_serializes_as_bare_pascal_case_string() {
        let expected = [
            (HydroUnitStatus::Off, r#""Off""#),
            (HydroUnitStatus::On, r#""On""#),
        ];
        for (status, json) in expected {
            assert_eq!(serde_json::to_string(&status).unwrap(), json);
            let restored: HydroUnitStatus = serde_json::from_str(json).unwrap();
            assert_eq!(restored, status);
        }
    }

    #[cfg(feature = "serde")]
    const HYDRO_UNIT_STATE_KEYS: [&str; 7] = [
        "hydro_id",
        "group_id",
        "unit_id",
        "status",
        "time_in_state_hours",
        "previous_generation_mw",
        "previous_turbined_m3s",
    ];

    #[cfg(feature = "serde")]
    fn hydro_unit_state_records() -> [HydroUnitInitialState; 2] {
        [
            (4, 5, 6, HydroUnitStatus::Off, 12.5, 0.0, 0.0),
            (1, 2, 3, HydroUnitStatus::On, 6.25, 41.5, 87.75),
        ]
        .map(
            |(
                hydro_id,
                group_id,
                unit_id,
                status,
                time_in_state_hours,
                previous_generation_mw,
                previous_turbined_m3s,
            )| {
                make_hydro_unit_state(HydroUnitStateSpec {
                    hydro_id,
                    group_id,
                    unit_id,
                    status,
                    time_in_state_hours,
                    previous_generation_mw,
                    previous_turbined_m3s,
                })
            },
        )
    }

    #[cfg(feature = "serde")]
    fn assert_hydro_unit_state_f64_fields_bit_exact(
        a: &HydroUnitInitialState,
        b: &HydroUnitInitialState,
    ) {
        assert!(f64_bits_eq(a.time_in_state_hours, b.time_in_state_hours));
        assert!(f64_bits_eq(
            a.previous_generation_mw,
            b.previous_generation_mw
        ));
        assert!(f64_bits_eq(
            a.previous_turbined_m3s,
            b.previous_turbined_m3s
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hydro_unit_initial_state_json_roundtrip_preserves_every_field_bit_exact() {
        for record in hydro_unit_state_records() {
            let json = serde_json::to_string(&record).unwrap();
            let restored: HydroUnitInitialState = serde_json::from_str(&json).unwrap();
            assert_eq!(restored, record);
            assert_hydro_unit_state_f64_fields_bit_exact(&restored, &record);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hydro_unit_initial_state_postcard_roundtrip_preserves_every_field_bit_exact() {
        for record in hydro_unit_state_records() {
            let bytes = postcard::to_allocvec(&record).unwrap();
            let restored: HydroUnitInitialState = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(restored, record);
            assert_hydro_unit_state_f64_fields_bit_exact(&restored, &record);
            assert_eq!(postcard::to_allocvec(&restored).unwrap(), bytes);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hydro_unit_initial_state_document_missing_any_key_fails_to_deserialize() {
        let [_, record] = hydro_unit_state_records();
        let value = serde_json::to_value(record).unwrap();
        assert_eq!(
            value.as_object().unwrap().len(),
            HYDRO_UNIT_STATE_KEYS.len(),
            "a field was added or removed without updating HYDRO_UNIT_STATE_KEYS"
        );
        for key in HYDRO_UNIT_STATE_KEYS {
            let mut document = value.clone();
            document.as_object_mut().unwrap().remove(key);
            assert!(
                serde_json::from_value::<HydroUnitInitialState>(document).is_err(),
                "document without `{key}` must fail to deserialize"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn thermal_unit_state_json_requires_seconds_in_switched_at() {
        let document = |switched_at: &str| {
            format!(
                r#"{{"thermal_id": 1, "unit_id": 2, "last_switch": "On", "switched_at": "{switched_at}"}}"#
            )
        };

        let record: ThermalUnitInitialState =
            serde_json::from_str(&document("2026-04-01T06:00:00")).unwrap();
        assert_eq!(record.switched_at, date_time("2026-04-01T06:00:00"));
        assert!(
            serde_json::from_str::<ThermalUnitInitialState>(&document("2026-04-01T06:00")).is_err()
        );
    }

    fn switched_at(last_switch: ThermalUnitSwitch, switched_at: &str) -> ThermalUnitInitialState {
        ThermalUnitInitialState {
            last_switch,
            switched_at: date_time(switched_at),
            ..make_thermal_unit_state(1, 1)
        }
    }

    fn startup_unit() -> ThermalUnit {
        ThermalUnit {
            startup_trajectory: PowerTrajectory {
                step_hours: 1.0,
                levels_mw: vec![20.0, 40.0],
            },
            ..make_thermal_unit(1)
        }
    }

    #[test]
    fn switch_on_exactly_one_startup_duration_before_t0_is_dispatchable() {
        let unit = startup_unit();
        let t0 = date_time("2026-04-02T00:00:00");

        let at_boundary = switched_at(ThermalUnitSwitch::On, "2026-04-01T22:00:00");
        let one_second_short = switched_at(ThermalUnitSwitch::On, "2026-04-01T23:59:59");

        assert_eq!(
            thermal_unit_phase_at(&unit, &at_boundary, t0),
            Some(ThermalUnitPhase::Dispatchable {
                shutdown_allowed_in_hours: 0.0
            })
        );
        assert_eq!(
            thermal_unit_phase_at(&unit, &one_second_short, t0),
            Some(ThermalUnitPhase::StartingUp { level_index: 0 })
        );
    }

    #[test]
    fn thermal_unit_phase_off_reports_min_down_remaining_after_shutdown() {
        let unit = ThermalUnit {
            min_down_time_hours: 3.0,
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![40.0, 20.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::Off, "2026-04-01T22:00:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::Off {
                min_down_remaining_hours: 2.0
            })
        );
    }

    #[test]
    fn thermal_unit_phase_is_none_when_switched_after_t0_or_duration_does_not_convert() {
        let t0 = date_time("2026-04-02T00:00:00");
        let unit_with_startup = |step_hours: f64, level_count: usize| ThermalUnit {
            startup_trajectory: PowerTrajectory {
                step_hours,
                levels_mw: vec![0.0; level_count],
            },
            ..make_thermal_unit(1)
        };
        let before_t0 = switched_at(ThermalUnitSwitch::On, "2026-04-01T22:00:00");

        assert_eq!(
            thermal_unit_phase_at(
                &startup_unit(),
                &switched_at(ThermalUnitSwitch::On, "2026-04-02T00:00:01"),
                t0
            ),
            None
        );
        assert_eq!(
            thermal_unit_phase_at(&unit_with_startup(0.0, 2), &before_t0, t0),
            None
        );
        assert_eq!(
            thermal_unit_phase_at(&unit_with_startup(1e12, 2563), &before_t0, t0),
            None
        );
    }

    #[test]
    fn startup_level_held_in_second_half_hour_is_level_one() {
        let unit = ThermalUnit {
            min_generation_mw: 40.0,
            startup_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![10.0, 10.0, 20.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::On, "2026-04-01T23:15:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::StartingUp { level_index: 1 })
        );
    }

    #[test]
    fn first_shutdown_interval_is_shutting_down_at_level_zero() {
        let unit = ThermalUnit {
            min_generation_mw: 40.0,
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![40.0, 20.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::Off, "2026-04-01T23:45:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::ShuttingDown { level_index: 0 })
        );
    }

    #[test]
    fn unit_shutting_down_at_t0_is_accepted_without_a_ton_check() {
        let unit = ThermalUnit {
            min_generation_mw: 40.0,
            min_up_time_hours: 4.0,
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![40.0, 20.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::Off, "2026-04-01T23:30:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::ShuttingDown { level_index: 1 })
        );
    }

    #[test]
    fn on_three_hours_after_switch_on_with_two_hour_startup_is_dispatchable() {
        let unit = ThermalUnit {
            min_generation_mw: 40.0,
            min_up_time_hours: 4.0,
            startup_trajectory: PowerTrajectory {
                step_hours: 1.0,
                levels_mw: vec![20.0, 40.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::On, "2026-04-01T21:00:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::Dispatchable {
                shutdown_allowed_in_hours: 1.0
            })
        );
    }

    #[test]
    fn ton_counts_until_zero_output() {
        let unit = ThermalUnit {
            min_generation_mw: 40.0,
            min_up_time_hours: 4.0,
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![40.0, 20.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::On, "2026-04-01T22:00:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::Dispatchable {
                shutdown_allowed_in_hours: 1.0
            })
        );
    }

    #[test]
    fn min_down_counts_from_the_end_of_the_shutdown() {
        let unit = ThermalUnit {
            min_generation_mw: 40.0,
            min_down_time_hours: 2.0,
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![40.0, 20.0],
            },
            ..make_thermal_unit(1)
        };
        let state = switched_at(ThermalUnitSwitch::Off, "2026-04-01T22:00:00");

        assert_eq!(
            thermal_unit_phase_at(&unit, &state, date_time("2026-04-02T00:00:00")),
            Some(ThermalUnitPhase::Off {
                min_down_remaining_hours: 1.0
            })
        );
    }
}
