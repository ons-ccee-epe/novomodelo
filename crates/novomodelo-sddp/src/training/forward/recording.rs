//! Recording of sampled forward passes: the recorder a caller attaches to a study and the
//! borrowed handle the forward workers send complete passes through.

use std::sync::mpsc::SyncSender;

use novomodelo_io::config::IterationSelection;
use novomodelo_stochastic::ClassDraws;

use crate::{
    SddpError, StoppingMode, StoppingRule, StoppingRuleSet,
    error::ForwardPassExportError,
    simulation::{
        extraction::{StudyExtractionInputs, TransitSeedInputs, assemble_scenario_result},
        types::{SimulationScenarioResult, SimulationStageResult},
    },
};

/// One recorded forward pass: its stage results and the sampler's draw per stage.
#[derive(Debug)]
#[cfg_attr(any(test, feature = "test-support"), derive(Clone))]
pub struct ForwardPassRecord {
    /// Training iteration (1-based) the pass belongs to.
    pub iteration: u64,
    /// Global forward-pass index within the iteration.
    pub forward_pass: u32,
    /// Weight of the pass in an enumerated traversal; `None` for a sampled pass.
    pub probability: Option<f64>,
    /// The sampler's draw at each stage, in stage order.
    pub draws: Vec<ClassDraws>,
    /// The pass's stage results, assembled as the simulation assembles a scenario.
    pub result: SimulationScenarioResult,
}

/// The iterations whose forward passes are recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordedIterations {
    /// Every iteration.
    All,
    /// Exactly the listed iterations.
    Listed(Vec<u64>),
    /// Every iteration is recorded and only the newest `count` committed ones stay.
    Rolling {
        /// Number of newest committed iterations kept.
        count: u64,
    },
}

impl RecordedIterations {
    /// Whether the passes of `iteration` are recorded.
    #[must_use]
    pub fn records(&self, iteration: u64) -> bool {
        match self {
            Self::All | Self::Rolling { .. } => true,
            Self::Listed(iterations) => iterations.contains(&iteration),
        }
    }

    /// Whether a committed `iteration` stays exported once the iterations up to
    /// `committed_through` are committed.
    #[must_use]
    pub fn retains(&self, iteration: u64, committed_through: u64) -> bool {
        match self {
            Self::All | Self::Listed(_) => self.records(iteration),
            Self::Rolling { count } => iteration.saturating_add(*count) > committed_through,
        }
    }

    /// The schedule a selection takes under the run's stopping rules.
    ///
    /// Iteration numbers are absolute and 1-based, so a resumed run resolves to the
    /// same schedule. `Last` is a static list while only iteration limits can end the
    /// run, and [`Self::Rolling`] otherwise, since the final iteration is then unknown.
    /// A shutdown request interrupts the run and leaves the schedule as it is.
    #[must_use]
    pub fn resolve(selection: &IterationSelection, rules: &StoppingRuleSet) -> Self {
        let limits = || {
            rules.rules.iter().filter_map(|rule| match rule {
                StoppingRule::IterationLimit { limit } => Some(*limit),
                _ => None,
            })
        };
        match selection {
            IterationSelection::List { values } => {
                Self::Listed(values.iter().copied().map(u64::from).collect())
            }
            IterationSelection::Every {
                interval_iterations,
            } => {
                let interval = u64::from(*interval_iterations);
                let budget = limits().max().unwrap_or(0);
                Self::Listed(
                    (1..=budget.checked_div(interval).unwrap_or(0))
                        .map(|multiple| multiple * interval)
                        .collect(),
                )
            }
            IterationSelection::Last { count } => {
                let count = u64::from(*count);
                let only_limits = rules
                    .rules
                    .iter()
                    .all(|rule| matches!(rule, StoppingRule::IterationLimit { .. }));
                let last = match rules.mode {
                    StoppingMode::Any => limits().min(),
                    StoppingMode::All => limits().max(),
                };
                match last.filter(|_| only_limits) {
                    Some(last) => Self::Listed(
                        (last.saturating_sub(count).saturating_add(1)..=last).collect(),
                    ),
                    None => Self::Rolling { count },
                }
            }
        }
    }
}

/// Where a study's recorded forward passes go, and which iterations produce them.
///
/// A send blocks while the channel is full, and a dropped receiver aborts training with
/// [`ForwardPassExportError::ReceiverClosed`].
#[derive(Debug, Clone)]
// Rationale: only the test-support capture variant of a session reads a recorder.
#[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code))]
pub struct ForwardRecorder {
    iterations: RecordedIterations,
    tx: SyncSender<ForwardPassRecord>,
}

impl ForwardRecorder {
    /// A recorder sending the passes of `iterations` on `tx`.
    #[must_use]
    pub fn new(iterations: RecordedIterations, tx: SyncSender<ForwardPassRecord>) -> Self {
        Self { iterations, tx }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn recording<'a>(
        &'a self,
        iteration: u64,
        extraction: &'a StudyExtractionInputs<'a>,
        transit_seed: &'a TransitSeedInputs<'a>,
    ) -> Option<ForwardRecording<'a>> {
        self.iterations
            .records(iteration)
            .then_some(ForwardRecording {
                tx: &self.tx,
                extraction,
                transit_seed,
            })
    }
}

/// The recorder's borrowed handle for one recorded iteration.
#[derive(Clone, Copy)]
pub(crate) struct ForwardRecording<'a> {
    pub(crate) tx: &'a SyncSender<ForwardPassRecord>,
    pub(crate) extraction: &'a StudyExtractionInputs<'a>,
    pub(crate) transit_seed: &'a TransitSeedInputs<'a>,
}

impl ForwardRecording<'_> {
    pub(crate) fn send_pass(
        &self,
        iteration: u64,
        forward_pass: u32,
        probability: Option<f64>,
        total_cost: f64,
        draws: Vec<ClassDraws>,
        stages: Vec<SimulationStageResult>,
    ) -> Result<(), SddpError> {
        let result = assemble_scenario_result(
            self.extraction,
            self.transit_seed,
            forward_pass,
            total_cost,
            stages,
        );
        self.tx
            .send(ForwardPassRecord {
                iteration,
                forward_pass,
                probability,
                draws,
                result,
            })
            .map_err(|_| ForwardPassExportError::ReceiverClosed {
                iteration,
                forward_pass,
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_io::config::IterationSelection;

    use super::RecordedIterations;
    use crate::{StoppingMode, StoppingRule, StoppingRuleSet};

    fn limit(limit: u64) -> StoppingRule {
        StoppingRule::IterationLimit { limit }
    }

    fn time_limit() -> StoppingRule {
        StoppingRule::TimeLimit { seconds: 60.0 }
    }

    fn rules(mode: StoppingMode, rules: Vec<StoppingRule>) -> StoppingRuleSet {
        StoppingRuleSet { rules, mode }
    }

    fn last(count: u32) -> IterationSelection {
        IterationSelection::Last { count }
    }

    fn listed(iterations: impl IntoIterator<Item = u64>) -> RecordedIterations {
        RecordedIterations::Listed(iterations.into_iter().collect())
    }

    #[test]
    fn all_records_every_iteration() {
        assert!(RecordedIterations::All.records(1));
        assert!(RecordedIterations::All.records(u64::MAX));
    }

    #[test]
    fn listed_records_exactly_its_iterations() {
        let listed = RecordedIterations::Listed(vec![2, 5]);
        assert!(listed.records(2));
        assert!(listed.records(5));
        assert!(!listed.records(1));
        assert!(!listed.records(3));
    }

    #[test]
    fn an_empty_list_records_nothing() {
        assert!(!RecordedIterations::Listed(Vec::new()).records(1));
    }

    #[test]
    fn rolling_records_every_iteration() {
        let rolling = RecordedIterations::Rolling { count: 3 };
        assert!(rolling.records(1));
        assert!(rolling.records(2));
        assert!(rolling.records(100));
    }

    #[test]
    fn rolling_retains_exactly_the_newest_committed_iterations() {
        let rolling = RecordedIterations::Rolling { count: 3 };
        for iteration in 8..=10 {
            assert!(rolling.retains(iteration, 10), "iteration {iteration}");
        }
        assert!(!rolling.retains(7, 10));
    }

    #[test]
    fn rolling_retains_everything_while_fewer_than_count_are_committed() {
        assert!(RecordedIterations::Rolling { count: 3 }.retains(1, 2));
    }

    #[test]
    fn rolling_with_a_huge_count_retains_everything_without_overflow() {
        assert!(RecordedIterations::Rolling { count: u64::MAX }.retains(2, 10));
    }

    #[test]
    fn listed_retains_exactly_its_iterations() {
        let listed = RecordedIterations::Listed(vec![2, 5]);
        assert!(listed.retains(2, 10));
        assert!(!listed.retains(3, 10));
    }

    #[test]
    fn all_retains_every_iteration() {
        assert!(RecordedIterations::All.retains(1, 10));
    }

    #[test]
    fn last_resolves_to_the_final_iterations_under_a_lone_limit() {
        let rules = rules(StoppingMode::Any, vec![limit(10)]);
        assert_eq!(
            RecordedIterations::resolve(&last(3), &rules),
            listed([8, 9, 10])
        );
    }

    #[test]
    fn last_ends_at_the_smallest_limit_under_any() {
        let rules = rules(StoppingMode::Any, vec![limit(10), limit(6)]);
        assert_eq!(
            RecordedIterations::resolve(&last(3), &rules),
            listed([4, 5, 6])
        );
    }

    #[test]
    fn last_ends_at_the_largest_limit_under_all() {
        let rules = rules(StoppingMode::All, vec![limit(10), limit(6)]);
        assert_eq!(
            RecordedIterations::resolve(&last(3), &rules),
            listed([8, 9, 10])
        );
    }

    #[test]
    fn last_beyond_the_run_resolves_to_every_iteration() {
        let rules = rules(StoppingMode::Any, vec![limit(10)]);
        assert_eq!(
            RecordedIterations::resolve(&last(20), &rules),
            listed(1..=10)
        );
    }

    #[test]
    fn last_rolls_when_a_time_limit_can_end_the_run() {
        let rules = rules(StoppingMode::Any, vec![limit(10), time_limit()]);
        assert_eq!(
            RecordedIterations::resolve(&last(3), &rules),
            RecordedIterations::Rolling { count: 3 }
        );
    }

    #[test]
    fn last_rolls_when_a_bound_stalling_rule_takes_part_under_all() {
        let stalling = StoppingRule::BoundStalling {
            tolerance: 1e-6,
            iterations: 5,
        };
        let rules = rules(StoppingMode::All, vec![limit(10), stalling]);
        assert_eq!(
            RecordedIterations::resolve(&last(3), &rules),
            RecordedIterations::Rolling { count: 3 }
        );
    }

    #[test]
    fn every_lists_the_multiples_up_to_the_largest_limit() {
        let rules = rules(StoppingMode::Any, vec![limit(10), time_limit()]);
        let every = IterationSelection::Every {
            interval_iterations: 4,
        };
        assert_eq!(RecordedIterations::resolve(&every, &rules), listed([4, 8]));
    }

    #[test]
    fn a_list_resolves_to_itself_under_any_rules() {
        let selection = IterationSelection::List { values: vec![2, 7] };
        for mode in [StoppingMode::Any, StoppingMode::All] {
            let rules = rules(mode, vec![limit(10), time_limit()]);
            assert_eq!(
                RecordedIterations::resolve(&selection, &rules),
                listed([2, 7])
            );
        }
    }

    #[test]
    fn without_an_iteration_limit_last_rolls_and_every_lists_nothing() {
        let rules = rules(StoppingMode::Any, vec![time_limit()]);
        let every = IterationSelection::Every {
            interval_iterations: 4,
        };
        assert_eq!(
            RecordedIterations::resolve(&last(3), &rules),
            RecordedIterations::Rolling { count: 3 }
        );
        assert_eq!(RecordedIterations::resolve(&every, &rules), listed([]));
    }
}
