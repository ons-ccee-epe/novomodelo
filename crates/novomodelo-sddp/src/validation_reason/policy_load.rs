//! Reasons a policy checkpoint is refused against the loading study.

use std::fmt;
use std::path::PathBuf;

use chrono::NaiveDate;
use novomodelo_core::EntityLabel;
use novomodelo_io::{OutputError, policy_checkpoint_remedy};

use crate::cut::SlotRole;
use crate::policy::reconcile::SupersetSummary;

/// A checkpoint-identity failure at policy load; `Display` is the English text.
#[derive(Debug)]
pub enum PolicyLoadReason {
    /// A pool whose cuts carry no `cost_scale_factor`, so the checkpoint predates self-describing cuts.
    CheckpointPredatesSelfDescribingCuts {
        /// The pool id.
        pool: u32,
    },
    /// A pool whose recorded `cost_scale_factor` is not a finite positive number.
    CostScaleFactorInvalid {
        /// The pool id.
        pool: u32,
        /// The recorded factor.
        factor: f64,
    },
    /// A checkpoint whose state-vector length differs from the study's.
    StateDimensionMismatch {
        /// The checkpoint's `state_dimension`.
        policy: u32,
        /// The study's `state_dimension`.
        current: u32,
    },
    /// A checkpoint whose stage count differs from the study's.
    NumStagesMismatch {
        /// The checkpoint's `num_stages`.
        policy: u32,
        /// The study's `num_stages`.
        current: u32,
    },
    /// A checkpoint whose pool count differs from the study's.
    PoolCountMismatch {
        /// The checkpoint's `n_pools`.
        policy: u32,
        /// The study's `n_pools`.
        current: u32,
    },
    /// A graph manifest whose node count differs from the study's.
    GraphNodeCountMismatch {
        /// The checkpoint's node count.
        source: usize,
        /// The study's node count.
        current: usize,
    },
    /// A graph manifest node whose `(id, stage_id, pool_id)` differs from the study's.
    GraphNodeMismatch {
        /// The node's position in the manifest.
        index: usize,
        /// The checkpoint's `(id, stage_id, pool_id)`.
        source: (i32, i32, u32),
        /// The study's `(id, stage_id, pool_id)`.
        current: (i32, i32, u32),
    },
    /// A graph manifest whose edge count differs from the study's.
    GraphEdgeCountMismatch {
        /// The checkpoint's edge count.
        source: usize,
        /// The study's edge count.
        current: usize,
    },
    /// A graph manifest edge whose `(source_id, target_id)` differs from the study's.
    GraphEdgeMismatch {
        /// The edge's position in the manifest.
        index: usize,
        /// The checkpoint's `(source_id, target_id)`.
        source: (i32, i32),
        /// The study's `(source_id, target_id)`.
        current: (i32, i32),
    },
    /// An entity manifest whose slot count differs from the study's.
    ManifestLengthMismatch {
        /// The checkpoint's slot count.
        source: usize,
        /// The study's slot count.
        current: usize,
    },
    /// An entity-manifest slot whose `(entity_type, entity_id, subindex)` differs from the study's.
    SlotIdentityMismatch {
        /// The slot's position in the manifest.
        index: usize,
        /// The checkpoint's `(entity_type, entity_id, subindex)`.
        source: (u8, i32, u32),
        /// The study's `(entity_type, entity_id, subindex)`.
        current: (u8, i32, u32),
    },
    /// A study with no non-negative stage, so it has no boundary date to load a boundary policy against.
    NoBoundaryDate {
        /// The case directory.
        case: PathBuf,
    },
    /// A resolved boundary pool whose `cuts/<pool>.bin` carries no `cost_scale_factor`.
    BoundaryPredatesSelfDescribingCuts {
        /// The boundary policy path.
        path: PathBuf,
    },
    /// A boundary checkpoint none of whose pools records a priced date.
    BoundaryCheckpointUndated {
        /// The boundary policy path.
        path: PathBuf,
    },
    /// A boundary checkpoint none of whose pools is priced at the study's boundary date.
    NoPoolAtBoundaryDate {
        /// The boundary policy path.
        path: PathBuf,
        /// The study's boundary date.
        boundary_date: NaiveDate,
        /// Each pool's `(id, priced date)`: the decoded date, or the raw stamp when it does not decode.
        available: Vec<(u32, String)>,
    },
    /// A boundary checkpoint with several pools priced at the study's boundary date.
    SeveralPoolsAtBoundaryDate {
        /// The boundary policy path.
        path: PathBuf,
        /// The study's boundary date.
        boundary_date: NaiveDate,
        /// The ids of the pools priced at that date.
        pool_ids: Vec<u32>,
    },
    /// A boundary checkpoint whose manifest or pool file cannot be read.
    BoundaryCheckpointUnreadable {
        /// The boundary policy path.
        path: PathBuf,
        /// The error the checkpoint reader raised.
        source: Box<OutputError>,
    },
    /// A boundary policy directory without a `manifest.bin`.
    BoundaryManifestMissing {
        /// The boundary policy path.
        path: PathBuf,
        /// The study's boundary date.
        boundary_date: NaiveDate,
    },
    /// A boundary policy path that does not exist.
    BoundaryDirectoryMissing {
        /// The boundary policy path.
        path: PathBuf,
        /// The study's boundary date.
        boundary_date: NaiveDate,
    },
    /// A boundary manifest that carries no season cycle or PAR orders.
    BoundaryPredatesSeasonDescriptor {
        /// The boundary policy path.
        path: PathBuf,
    },
    /// A boundary source whose season cycle differs from the study's.
    SeasonCycleMismatch {
        /// The boundary policy path.
        path: PathBuf,
        /// The study's season cycle.
        study: SeasonCycleLabel,
        /// The boundary source's season cycle.
        source: SeasonCycleLabel,
    },
    /// A boundary source whose season count differs from the study's.
    SeasonCountMismatch {
        /// The boundary policy path.
        path: PathBuf,
        /// The study's season count.
        study: u32,
        /// The boundary source's season count.
        source: u32,
    },
    /// A hydro with a modeled inflow season/PAR-order entry in the study but none in the boundary source.
    HydroMissingFromBoundarySeasons {
        /// The boundary policy path.
        path: PathBuf,
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A hydro whose PAR-order count differs between the study and the boundary source.
    ParOrderCountMismatch {
        /// The boundary policy path.
        path: PathBuf,
        /// The hydro.
        hydro: EntityLabel,
        /// The study's PAR-order count.
        study: usize,
        /// The boundary source's PAR-order count.
        source: usize,
    },
    /// Hydro storage slots of the study that the boundary source does not price.
    BoundaryPlantsNotPriced {
        /// The hydros, in the study's declaration order.
        hydros: Vec<EntityLabel>,
    },
    /// Inflow-lag slots of the study that the boundary source has no coefficient for.
    BoundaryLagCoefficientsMissing {
        /// Each missing `(hydro, lag depth)`, in the study's declaration order.
        missing: Vec<(EntityLabel, u32)>,
    },
    /// A boundary source whose resolved pool is shared by several nodes.
    BoundaryPoolSharedByNodes {
        /// The boundary policy path.
        path: PathBuf,
    },
    /// A boundary pool without a verifiable entity manifest whose state dimension differs from the study's.
    BoundaryStateDimensionMismatch {
        /// The boundary pool's `state_dimension`.
        policy: u32,
        /// The study's `state_dimension`.
        current: u32,
    },
    /// A strict boundary load that drops source entities the study does not carry.
    BoundarySuperset {
        /// The boundary policy path.
        path: PathBuf,
        /// The dropped families and their counts.
        summary: SupersetSummary,
    },
    /// A resume whose reconciled boundary pool differs from the checkpoint's terminal pool.
    ResumeBoundaryChanged {
        /// The terminal pool index.
        terminal_idx: usize,
        /// The first difference between the checkpoint's terminal pool and the boundary pool.
        difference: BoundaryDifference,
    },
}

/// A season-cycle kind as a boundary season-compatibility check names it; `Display` is the English word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeasonCycleLabel {
    /// A monthly cycle.
    Monthly,
    /// A weekly cycle.
    Weekly,
    /// A custom cycle.
    Custom,
    /// No cycle recorded.
    Absent,
    /// A cycle code this build does not know.
    Unknown,
}

impl fmt::Display for SeasonCycleLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Monthly => "monthly",
            Self::Weekly => "weekly",
            Self::Custom => "custom",
            Self::Absent => "absent",
            Self::Unknown => "unknown",
        })
    }
}

/// The first difference between a checkpoint's terminal pool and the reconciled boundary pool; `Display` is the English text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryDifference {
    /// The state-vector lengths differ.
    StateDimension {
        /// The checkpoint's state dimension.
        checkpoint: usize,
        /// The boundary's state dimension.
        boundary: usize,
    },
    /// The populated slot counts differ.
    SlotCount {
        /// The checkpoint's slot count.
        checkpoint: usize,
        /// The boundary's slot count.
        boundary: usize,
    },
    /// A slot's role differs.
    Role {
        /// The slot.
        slot: usize,
        /// The checkpoint's role.
        checkpoint: SlotRole,
        /// The boundary's role.
        boundary: SlotRole,
    },
    /// A slot's active flag differs.
    ActiveFlag {
        /// The slot.
        slot: usize,
        /// The checkpoint's flag.
        checkpoint: bool,
        /// The boundary's flag.
        boundary: bool,
    },
    /// A slot's intercept bits differ.
    Intercept {
        /// The slot.
        slot: usize,
        /// The checkpoint's intercept.
        checkpoint: f64,
        /// The boundary's intercept.
        boundary: f64,
    },
    /// A slot's coefficient bits differ.
    Coefficient {
        /// The slot.
        slot: usize,
        /// The coefficient's index in the slot's row.
        index: usize,
        /// The checkpoint's coefficient.
        checkpoint: f64,
        /// The boundary's coefficient.
        boundary: f64,
    },
}

impl fmt::Display for BoundaryDifference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StateDimension {
                checkpoint,
                boundary,
            } => write!(
                f,
                "state dimension ({checkpoint:?} in the checkpoint, {boundary:?} in the boundary)"
            ),
            Self::SlotCount {
                checkpoint,
                boundary,
            } => write!(
                f,
                "slot count ({checkpoint:?} in the checkpoint, {boundary:?} in the boundary)"
            ),
            Self::Role {
                slot,
                checkpoint,
                boundary,
            } => write!(
                f,
                "slot {slot} role ({checkpoint:?} in the checkpoint, {boundary:?} in the boundary)"
            ),
            Self::ActiveFlag {
                slot,
                checkpoint,
                boundary,
            } => write!(
                f,
                "slot {slot} active flag ({checkpoint:?} in the checkpoint, {boundary:?} in the \
                 boundary)"
            ),
            Self::Intercept {
                slot,
                checkpoint,
                boundary,
            } => write!(
                f,
                "slot {slot} intercept ({checkpoint:?} in the checkpoint, {boundary:?} in the \
                 boundary)"
            ),
            Self::Coefficient {
                slot,
                index,
                checkpoint,
                boundary,
            } => write!(
                f,
                "slot {slot} coefficient {index} ({checkpoint:?} in the checkpoint, {boundary:?} \
                 in the boundary)"
            ),
        }
    }
}

impl fmt::Display for PolicyLoadReason {
    // RATIONALE: one arm per variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CheckpointPredatesSelfDescribingCuts { pool } => write!(
                f,
                "policy checkpoint predates self-describing cuts (its cuts/<pool>.bin for pool \
                 {pool} carries no cost_scale_factor); {remedy}",
                remedy = policy_checkpoint_remedy()
            ),
            Self::CostScaleFactorInvalid { pool, factor } => write!(
                f,
                "policy checkpoint pool {pool} records cost_scale_factor {factor}, which is not a \
                 finite positive number; {remedy}",
                remedy = policy_checkpoint_remedy()
            ),
            Self::StateDimensionMismatch { policy, current } => write!(
                f,
                "policy state_dimension mismatch: policy has {policy}, current system has \
                 {current} (a lag-state depth mismatch is a common cause)"
            ),
            Self::NumStagesMismatch { policy, current } => write!(
                f,
                "policy num_stages mismatch: policy has {policy}, current system has {current}"
            ),
            Self::PoolCountMismatch { policy, current } => write!(
                f,
                "policy n_pools mismatch: policy has {policy}, current system has {current}"
            ),
            Self::GraphNodeCountMismatch { source, current } => write!(
                f,
                "graph manifest node-count mismatch: source has {source} nodes, current study \
                 has {current}"
            ),
            Self::GraphNodeMismatch {
                index,
                source: (source_id, source_stage_id, source_pool_id),
                current: (current_id, current_stage_id, current_pool_id),
            } => write!(
                f,
                "graph manifest node {index} mismatch: source (id={source_id}, \
                 stage_id={source_stage_id}, pool_id={source_pool_id}) != current \
                 (id={current_id}, stage_id={current_stage_id}, pool_id={current_pool_id})"
            ),
            Self::GraphEdgeCountMismatch { source, current } => write!(
                f,
                "graph manifest edge-count mismatch: source has {source} edges, current study \
                 has {current}"
            ),
            Self::GraphEdgeMismatch {
                index,
                source: (source_from, source_to),
                current: (current_from, current_to),
            } => write!(
                f,
                "graph manifest edge {index} mismatch: source ({source_from} -> {source_to}) != \
                 current ({current_from} -> {current_to})"
            ),
            Self::ManifestLengthMismatch { source, current } => write!(
                f,
                "entity manifest length mismatch: source has {source} slots, current study has \
                 {current}"
            ),
            Self::SlotIdentityMismatch {
                index,
                source: (source_type, source_id, source_subindex),
                current: (current_type, current_id, current_subindex),
            } => write!(
                f,
                "entity-identity mismatch at slot {index}: \
                 source (entity_type={source_type}, entity_id={source_id}, \
                 subindex={source_subindex}) != \
                 current (entity_type={current_type}, entity_id={current_id}, \
                 subindex={current_subindex}); \
                 the cut coefficient at this slot would attach to the wrong state variable"
            ),
            Self::NoBoundaryDate { case } => write!(
                f,
                "case {}: the study declares no non-negative stage, so it has no boundary date to \
                 load a boundary policy against",
                case.display()
            ),
            Self::BoundaryPredatesSelfDescribingCuts { path } => write!(
                f,
                "boundary policy checkpoint at {} predates self-describing cuts (its resolved \
                 cuts/<pool>.bin carries no cost_scale_factor); {remedy}",
                path.display(),
                remedy = policy_checkpoint_remedy()
            ),
            Self::BoundaryCheckpointUndated { path } => write!(
                f,
                "boundary policy checkpoint at {} carries no priced_state_date on any pool (a pool \
                 written before priced dates were recorded); {remedy}",
                path.display(),
                remedy = policy_checkpoint_remedy()
            ),
            Self::NoPoolAtBoundaryDate {
                path,
                boundary_date,
                available,
            } => {
                write!(
                    f,
                    "boundary policy at {}: no pool is priced at the study's boundary date \
                     {boundary_date} (available: ",
                    path.display()
                )?;
                if available.is_empty() {
                    f.write_str("none")?;
                }
                for (index, (pool, priced)) in available.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "(pool {pool}, priced {priced})")?;
                }
                write!(
                    f,
                    "); copy the source run's cuts/ file priced at {boundary_date} next to its \
                     manifest.bin, or use a source whose horizon reaches that date"
                )
            }
            Self::SeveralPoolsAtBoundaryDate {
                path,
                boundary_date,
                pool_ids,
            } => write!(
                f,
                "boundary policy at {}: more than one pool is priced at the study's boundary \
                 date {boundary_date} (pools {pool_ids:?}); boundary injection requires a \
                 unique priced source",
                path.display()
            ),
            Self::BoundaryCheckpointUnreadable { path, source } => write!(
                f,
                "failed to read boundary policy checkpoint at {}: {source}",
                path.display()
            ),
            Self::BoundaryManifestMissing {
                path,
                boundary_date,
            } => write!(
                f,
                "boundary policy at {} has no manifest.bin; copy the source run's policy \
                 directory, or at least its manifest.bin and the cuts/ file priced at \
                 {boundary_date}",
                path.display()
            ),
            Self::BoundaryDirectoryMissing {
                path,
                boundary_date,
            } => write!(
                f,
                "boundary policy at {} does not exist; point policy.boundary.path at the source \
                 run's policy directory (its manifest.bin and the cuts/ file priced at \
                 {boundary_date} are enough)",
                path.display()
            ),
            Self::BoundaryPredatesSeasonDescriptor { path } => write!(
                f,
                "boundary policy checkpoint at {} predates the season descriptor (its manifest \
                 carries no season cycle or PAR orders); {remedy}",
                path.display(),
                remedy = policy_checkpoint_remedy()
            ),
            Self::SeasonCycleMismatch {
                path,
                study,
                source,
            } => write!(
                f,
                "boundary policy at {}: season cycle mismatch (study is {study}, source is \
                 {source})",
                path.display()
            ),
            Self::SeasonCountMismatch {
                path,
                study,
                source,
            } => write!(
                f,
                "boundary policy at {}: season count mismatch (study has {study} seasons, source \
                 has {source})",
                path.display()
            ),
            Self::HydroMissingFromBoundarySeasons { path, hydro } => write!(
                f,
                "boundary policy at {}: {hydro} has a modeled inflow season/PAR-order entry \
                 in the current study but none in the boundary source (the boundary was fitted \
                 on a different set of inflow processes)",
                path.display()
            ),
            Self::ParOrderCountMismatch {
                path,
                hydro,
                study,
                source,
            } => write!(
                f,
                "boundary policy at {}: {hydro} carries {study} PAR orders in the current \
                 study but {source} in the boundary source",
                path.display()
            ),
            Self::BoundaryPlantsNotPriced { hydros } => {
                f.write_str("boundary policy does not price ")?;
                for (index, hydro) in hydros.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{hydro}")?;
                }
                f.write_str("; it was trained on a different set of plants")
            }
            Self::BoundaryLagCoefficientsMissing { missing } => {
                f.write_str("boundary policy has no inflow-lag coefficient for ")?;
                for (index, (hydro, depth)) in missing.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{hydro} at lag depth {depth}")?;
                }
                f.write_str(": the boundary is lag-depth-incompatible with the current study")
            }
            Self::BoundaryPoolSharedByNodes { path } => write!(
                f,
                "boundary policy at {}: a boundary source must be a single-node terminal pool; \
                 the resolved pool is shared by multiple nodes",
                path.display()
            ),
            Self::BoundaryStateDimensionMismatch { policy, current } => write!(
                f,
                "boundary policy state_dimension mismatch: policy has {policy}, current system \
                 has {current} (a lag-state depth mismatch is a common cause); an absent entity \
                 manifest cannot be reconciled per-slot, so a differing state dimension cannot be \
                 resolved"
            ),
            Self::BoundarySuperset { path, summary } => write!(
                f,
                "boundary policy at {} is a superset: {summary}; see the reconciliation report \
                 or set policy.boundary.strict = false",
                path.display()
            ),
            Self::ResumeBoundaryChanged {
                terminal_idx,
                difference,
            } => write!(
                f,
                "resume needs the policy.boundary and modeling.cost_scale_factor the interrupted \
                 run used: the boundary pool (pool {terminal_idx}) differs from the checkpoint's \
                 at {difference}; resume with that policy.boundary and cost scale or continue \
                 with policy.mode = warm_start"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl PolicyLoadReason {
    /// One reason per variant, named by the variant.
    // RATIONALE: a literal table with one row per variant, so splitting would scatter the rows.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use novomodelo_core::EntityId;
        use novomodelo_core::test_support::date;
        use novomodelo_io::StateFamily;
        let hydro = |id: i32| EntityLabel::hydro("Furnas", EntityId(id));

        vec![
            (
                "CheckpointPredatesSelfDescribingCuts",
                Self::CheckpointPredatesSelfDescribingCuts { pool: 3 },
            ),
            (
                "CostScaleFactorInvalid",
                Self::CostScaleFactorInvalid {
                    pool: 3,
                    factor: -2.5,
                },
            ),
            (
                "StateDimensionMismatch",
                Self::StateDimensionMismatch {
                    policy: 7,
                    current: 9,
                },
            ),
            (
                "NumStagesMismatch",
                Self::NumStagesMismatch {
                    policy: 12,
                    current: 24,
                },
            ),
            (
                "PoolCountMismatch",
                Self::PoolCountMismatch {
                    policy: 2,
                    current: 3,
                },
            ),
            (
                "GraphNodeCountMismatch",
                Self::GraphNodeCountMismatch {
                    source: 12,
                    current: 13,
                },
            ),
            (
                "GraphNodeMismatch",
                Self::GraphNodeMismatch {
                    index: 4,
                    source: (4, 5, 1),
                    current: (4, 6, 2),
                },
            ),
            (
                "GraphEdgeCountMismatch",
                Self::GraphEdgeCountMismatch {
                    source: 11,
                    current: 12,
                },
            ),
            (
                "GraphEdgeMismatch",
                Self::GraphEdgeMismatch {
                    index: 2,
                    source: (2, 3),
                    current: (2, 4),
                },
            ),
            (
                "ManifestLengthMismatch",
                Self::ManifestLengthMismatch {
                    source: 8,
                    current: 10,
                },
            ),
            (
                "SlotIdentityMismatch",
                Self::SlotIdentityMismatch {
                    index: 5,
                    source: (1, 42, 0),
                    current: (2, 43, 1),
                },
            ),
            (
                "NoBoundaryDate",
                Self::NoBoundaryDate {
                    case: PathBuf::from("cases/d01"),
                },
            ),
            (
                "BoundaryPredatesSelfDescribingCuts",
                Self::BoundaryPredatesSelfDescribingCuts {
                    path: PathBuf::from("runs/source/policy"),
                },
            ),
            (
                "BoundaryCheckpointUndated",
                Self::BoundaryCheckpointUndated {
                    path: PathBuf::from("runs/source/policy"),
                },
            ),
            (
                "NoPoolAtBoundaryDate",
                Self::NoPoolAtBoundaryDate {
                    path: PathBuf::from("runs/source/policy"),
                    boundary_date: date(2030, 1, 31),
                    available: vec![(2, "2029-12-31".to_owned()), (4, "-1".to_owned())],
                },
            ),
            (
                "NoPoolAtBoundaryDate::NoPools",
                Self::NoPoolAtBoundaryDate {
                    path: PathBuf::from("runs/source/policy"),
                    boundary_date: date(2030, 1, 31),
                    available: Vec::new(),
                },
            ),
            (
                "SeveralPoolsAtBoundaryDate",
                Self::SeveralPoolsAtBoundaryDate {
                    path: PathBuf::from("runs/source/policy"),
                    boundary_date: date(2030, 1, 31),
                    pool_ids: vec![2, 5],
                },
            ),
            (
                "BoundaryCheckpointUnreadable",
                Self::BoundaryCheckpointUnreadable {
                    path: PathBuf::from("runs/source/policy"),
                    source: Box::new(OutputError::io(
                        "runs/source/policy/manifest.bin",
                        std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
                    )),
                },
            ),
            (
                "BoundaryManifestMissing",
                Self::BoundaryManifestMissing {
                    path: PathBuf::from("runs/source/policy"),
                    boundary_date: date(2030, 1, 31),
                },
            ),
            (
                "BoundaryDirectoryMissing",
                Self::BoundaryDirectoryMissing {
                    path: PathBuf::from("runs/source/policy"),
                    boundary_date: date(2030, 1, 31),
                },
            ),
            (
                "BoundaryPredatesSeasonDescriptor",
                Self::BoundaryPredatesSeasonDescriptor {
                    path: PathBuf::from("runs/source/policy"),
                },
            ),
            (
                "SeasonCycleMismatch",
                Self::SeasonCycleMismatch {
                    path: PathBuf::from("runs/source/policy"),
                    study: SeasonCycleLabel::Monthly,
                    source: SeasonCycleLabel::Weekly,
                },
            ),
            (
                "SeasonCountMismatch",
                Self::SeasonCountMismatch {
                    path: PathBuf::from("runs/source/policy"),
                    study: 12,
                    source: 52,
                },
            ),
            (
                "HydroMissingFromBoundarySeasons",
                Self::HydroMissingFromBoundarySeasons {
                    path: PathBuf::from("runs/source/policy"),
                    hydro: hydro(7),
                },
            ),
            (
                "ParOrderCountMismatch",
                Self::ParOrderCountMismatch {
                    path: PathBuf::from("runs/source/policy"),
                    hydro: hydro(7),
                    study: 12,
                    source: 6,
                },
            ),
            (
                "BoundaryPlantsNotPriced",
                Self::BoundaryPlantsNotPriced {
                    hydros: vec![hydro(3), hydro(7)],
                },
            ),
            (
                "BoundaryLagCoefficientsMissing",
                Self::BoundaryLagCoefficientsMissing {
                    missing: vec![(hydro(3), 1), (hydro(7), 2)],
                },
            ),
            (
                "BoundaryPoolSharedByNodes",
                Self::BoundaryPoolSharedByNodes {
                    path: PathBuf::from("runs/source/policy"),
                },
            ),
            (
                "BoundaryStateDimensionMismatch",
                Self::BoundaryStateDimensionMismatch {
                    policy: 4,
                    current: 5,
                },
            ),
            (
                "BoundarySuperset",
                Self::BoundarySuperset {
                    path: PathBuf::from("runs/source/policy"),
                    summary: SupersetSummary {
                        total: 3,
                        per_family: vec![
                            (Some(StateFamily::HydroStorage), 2),
                            (Some(StateFamily::AnticipatedThermalState), 1),
                        ],
                    },
                },
            ),
            (
                "ResumeBoundaryChanged",
                Self::ResumeBoundaryChanged {
                    terminal_idx: 2,
                    difference: BoundaryDifference::Coefficient {
                        slot: 3,
                        index: 1,
                        checkpoint: 0.5,
                        boundary: 0.6,
                    },
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_io::policy_checkpoint_remedy;

    use super::{BoundaryDifference, PolicyLoadReason, SeasonCycleLabel};
    use crate::cut::{SlotOrigin, SlotRole};

    // RATIONALE: one literal row per sample, so a new variant fails the length check.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn display_matches_the_pre_migration_text() {
        let remedy = policy_checkpoint_remedy();
        let expected: [(&str, String); 31] = [
            (
                "CheckpointPredatesSelfDescribingCuts",
                format!(
                    "policy checkpoint predates self-describing cuts (its cuts/<pool>.bin for pool 3 \
                     carries no cost_scale_factor); {remedy}"
                ),
            ),
            (
                "CostScaleFactorInvalid",
                format!(
                    "policy checkpoint pool 3 records cost_scale_factor -2.5, which is not a \
                     finite positive number; {remedy}"
                ),
            ),
            (
                "StateDimensionMismatch",
                "policy state_dimension mismatch: policy has 7, current system has 9 (a lag-state \
                 depth mismatch is a common cause)"
                    .to_owned(),
            ),
            (
                "NumStagesMismatch",
                "policy num_stages mismatch: policy has 12, current system has 24".to_owned(),
            ),
            (
                "PoolCountMismatch",
                "policy n_pools mismatch: policy has 2, current system has 3".to_owned(),
            ),
            (
                "GraphNodeCountMismatch",
                "graph manifest node-count mismatch: source has 12 nodes, current study has 13"
                    .to_owned(),
            ),
            (
                "GraphNodeMismatch",
                "graph manifest node 4 mismatch: source (id=4, stage_id=5, pool_id=1) != \
                 current (id=4, stage_id=6, pool_id=2)"
                    .to_owned(),
            ),
            (
                "GraphEdgeCountMismatch",
                "graph manifest edge-count mismatch: source has 11 edges, current study has 12"
                    .to_owned(),
            ),
            (
                "GraphEdgeMismatch",
                "graph manifest edge 2 mismatch: source (2 -> 3) != current (2 -> 4)".to_owned(),
            ),
            (
                "ManifestLengthMismatch",
                "entity manifest length mismatch: source has 8 slots, current study has 10"
                    .to_owned(),
            ),
            (
                "SlotIdentityMismatch",
                "entity-identity mismatch at slot 5: \
                 source (entity_type=1, entity_id=42, subindex=0) != \
                 current (entity_type=2, entity_id=43, subindex=1); \
                 the cut coefficient at this slot would attach to the wrong state variable"
                    .to_owned(),
            ),
            (
                "NoBoundaryDate",
                "case cases/d01: the study declares no non-negative stage, so it has no boundary \
                 date to load a boundary policy against"
                    .to_owned(),
            ),
            (
                "BoundaryPredatesSelfDescribingCuts",
                format!(
                    "boundary policy checkpoint at runs/source/policy predates self-describing \
                     cuts (its resolved cuts/<pool>.bin carries no cost_scale_factor); {remedy}"
                ),
            ),
            (
                "BoundaryCheckpointUndated",
                format!(
                    "boundary policy checkpoint at runs/source/policy carries no \
                     priced_state_date on any pool (a pool written before priced dates were \
                     recorded); {remedy}"
                ),
            ),
            (
                "NoPoolAtBoundaryDate",
                "boundary policy at runs/source/policy: no pool is priced at the study's \
                 boundary date 2030-01-31 (available: (pool 2, priced 2029-12-31), (pool 4, \
                 priced -1)); copy the source run's cuts/ file priced at 2030-01-31 next to its \
                 manifest.bin, or use a source whose horizon reaches that date"
                    .to_owned(),
            ),
            (
                "NoPoolAtBoundaryDate::NoPools",
                "boundary policy at runs/source/policy: no pool is priced at the study's \
                 boundary date 2030-01-31 (available: none); copy the source run's cuts/ file \
                 priced at 2030-01-31 next to its manifest.bin, or use a source whose horizon \
                 reaches that date"
                    .to_owned(),
            ),
            (
                "SeveralPoolsAtBoundaryDate",
                "boundary policy at runs/source/policy: more than one pool is priced at the \
                 study's boundary date 2030-01-31 (pools [2, 5]); boundary injection requires a \
                 unique priced source"
                    .to_owned(),
            ),
            (
                "BoundaryCheckpointUnreadable",
                "failed to read boundary policy checkpoint at runs/source/policy: I/O error \
                 accessing runs/source/policy/manifest.bin: no such file"
                    .to_owned(),
            ),
            (
                "BoundaryManifestMissing",
                "boundary policy at runs/source/policy has no manifest.bin; copy the source \
                 run's policy directory, or at least its manifest.bin and the cuts/ file priced \
                 at 2030-01-31"
                    .to_owned(),
            ),
            (
                "BoundaryDirectoryMissing",
                "boundary policy at runs/source/policy does not exist; point \
                 policy.boundary.path at the source run's policy directory (its manifest.bin and \
                 the cuts/ file priced at 2030-01-31 are enough)"
                    .to_owned(),
            ),
            (
                "BoundaryPredatesSeasonDescriptor",
                format!(
                    "boundary policy checkpoint at runs/source/policy predates the season \
                     descriptor (its manifest carries no season cycle or PAR orders); {remedy}"
                ),
            ),
            (
                "SeasonCycleMismatch",
                "boundary policy at runs/source/policy: season cycle mismatch (study is monthly, \
                 source is weekly)"
                    .to_owned(),
            ),
            (
                "SeasonCountMismatch",
                "boundary policy at runs/source/policy: season count mismatch (study has 12 \
                 seasons, source has 52)"
                    .to_owned(),
            ),
            (
                "HydroMissingFromBoundarySeasons",
                "boundary policy at runs/source/policy: Hydro \"Furnas\" (id=7) has a modeled \
                 inflow season/PAR-order entry in the current study but none in the boundary \
                 source (the boundary was fitted on a different set of inflow processes)"
                    .to_owned(),
            ),
            (
                "ParOrderCountMismatch",
                "boundary policy at runs/source/policy: Hydro \"Furnas\" (id=7) carries 12 PAR \
                 orders in the current study but 6 in the boundary source"
                    .to_owned(),
            ),
            (
                "BoundaryPlantsNotPriced",
                "boundary policy does not price Hydro \"Furnas\" (id=3), Hydro \"Furnas\" (id=7); it \
                 was trained on a different set of plants"
                    .to_owned(),
            ),
            (
                "BoundaryLagCoefficientsMissing",
                "boundary policy has no inflow-lag coefficient for Hydro \"Furnas\" (id=3) at lag \
                 depth 1, Hydro \"Furnas\" (id=7) at lag depth 2: the boundary is \
                 lag-depth-incompatible with the current study"
                    .to_owned(),
            ),
            (
                "BoundaryPoolSharedByNodes",
                "boundary policy at runs/source/policy: a boundary source must be a single-node \
                 terminal pool; the resolved pool is shared by multiple nodes"
                    .to_owned(),
            ),
            (
                "BoundaryStateDimensionMismatch",
                "boundary policy state_dimension mismatch: policy has 4, current system has 5 (a \
                 lag-state depth mismatch is a common cause); an absent entity manifest cannot be \
                 reconciled per-slot, so a differing state dimension cannot be resolved"
                    .to_owned(),
            ),
            (
                "BoundarySuperset",
                "boundary policy at runs/source/policy is a superset: 3 source slot(s) price \
                 entities this study does not model (storage: 2, anticipated: 1); see the \
                 reconciliation report or set policy.boundary.strict = false"
                    .to_owned(),
            ),
            (
                "ResumeBoundaryChanged",
                "resume needs the policy.boundary and modeling.cost_scale_factor the interrupted \
                 run used: the boundary pool (pool 2) differs from the checkpoint's at slot 3 \
                 coefficient 1 (0.5 in the checkpoint, 0.6 in the boundary); resume with that \
                 policy.boundary and cost scale or continue with policy.mode = warm_start"
                    .to_owned(),
            ),
        ];
        let samples = PolicyLoadReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn boundary_difference_display_matches_the_pre_migration_text() {
        let prefix = |scored| SlotRole {
            origin: SlotOrigin::Prefix,
            scored,
        };
        let expected = [
            (
                BoundaryDifference::StateDimension {
                    checkpoint: 4,
                    boundary: 5,
                },
                "state dimension (4 in the checkpoint, 5 in the boundary)",
            ),
            (
                BoundaryDifference::SlotCount {
                    checkpoint: 2,
                    boundary: 3,
                },
                "slot count (2 in the checkpoint, 3 in the boundary)",
            ),
            (
                BoundaryDifference::Role {
                    slot: 3,
                    checkpoint: prefix(true),
                    boundary: prefix(false),
                },
                "slot 3 role (SlotRole { origin: Prefix, scored: true } in the checkpoint, \
                 SlotRole { origin: Prefix, scored: false } in the boundary)",
            ),
            (
                BoundaryDifference::ActiveFlag {
                    slot: 3,
                    checkpoint: true,
                    boundary: false,
                },
                "slot 3 active flag (true in the checkpoint, false in the boundary)",
            ),
            (
                BoundaryDifference::Intercept {
                    slot: 3,
                    checkpoint: 1.5,
                    boundary: 2.0,
                },
                "slot 3 intercept (1.5 in the checkpoint, 2.0 in the boundary)",
            ),
            (
                BoundaryDifference::Coefficient {
                    slot: 3,
                    index: 1,
                    checkpoint: 0.5,
                    boundary: 0.6,
                },
                "slot 3 coefficient 1 (0.5 in the checkpoint, 0.6 in the boundary)",
            ),
        ];
        for (difference, text) in expected {
            assert_eq!(difference.to_string(), text);
        }
    }

    #[test]
    fn season_cycle_label_display_is_the_english_word() {
        let words = [
            (SeasonCycleLabel::Monthly, "monthly"),
            (SeasonCycleLabel::Weekly, "weekly"),
            (SeasonCycleLabel::Custom, "custom"),
            (SeasonCycleLabel::Absent, "absent"),
            (SeasonCycleLabel::Unknown, "unknown"),
        ];
        for (label, word) in words {
            assert_eq!(label.to_string(), word);
        }
    }
}
