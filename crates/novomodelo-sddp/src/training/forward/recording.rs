//! Recording of sampled forward passes: the recorder a caller attaches to a study and the
//! borrowed handle the forward workers send complete passes through.

use std::sync::mpsc::SyncSender;

use novomodelo_stochastic::ClassDraws;

use crate::{
    SddpError,
    error::ForwardPassExportError,
    simulation::{
        pipeline::{StageExtraction, TransitSeedInputs, assemble_scenario_result},
        types::{SimulationScenarioResult, SimulationStageResult},
    },
};

/// One recorded forward pass: its stage results and the sampler's draw per stage.
#[derive(Debug)]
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
}

impl RecordedIterations {
    /// Whether the passes of `iteration` are recorded.
    #[must_use]
    pub fn records(&self, iteration: u64) -> bool {
        match self {
            Self::All => true,
            Self::Listed(iterations) => iterations.contains(&iteration),
        }
    }
}

/// Where a study's recorded forward passes go, and which iterations produce them.
///
/// A send blocks while the channel is full, and a dropped receiver aborts training with
/// [`ForwardPassExportError::ReceiverClosed`].
#[derive(Debug, Clone)]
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

    pub(crate) fn records(&self, iteration: u64) -> bool {
        self.iterations.records(iteration)
    }

    pub(crate) fn recording<'a>(
        &'a self,
        iteration: u64,
        extraction: &'a StageExtraction<'a>,
        transit_seed: &'a TransitSeedInputs<'a>,
    ) -> Option<ForwardRecording<'a>> {
        self.records(iteration).then_some(ForwardRecording {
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
    pub(crate) extraction: &'a StageExtraction<'a>,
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
    use super::RecordedIterations;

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
}
