//! Channel carrying finished scenario records from the simulation workers to
//! the writer.

use std::collections::VecDeque;
use std::sync::mpsc::{RecvError, SendError};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::simulation::types::SimulationScenarioResult;

const RESULT_CHANNEL_BYTE_BUDGET: usize = 32 * 1024 * 1024;

#[derive(Debug)]
struct State {
    queue: VecDeque<(SimulationScenarioResult, usize)>,
    bytes: usize,
    capacity: usize,
    budget_bytes: usize,
    sender_gone: bool,
    receiver_gone: bool,
}

// Poisoned locks are entered: every critical section leaves `State` consistent
// before it can panic, and a panicking worker already fails the run itself.
// Waits on `.1` are for room, waits on `.2` are for a record.
type Shared = Arc<(Mutex<State>, Condvar, Condvar)>;

fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, State> {
    shared.0.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sending half of the scenario-result channel; blocks while the channel is full.
#[derive(Debug)]
pub struct ScenarioResultSender(Shared);

impl ScenarioResultSender {
    /// Sends one record, blocking while the channel holds its capacity in
    /// records, or holds records whose bytes plus this one's pass the byte
    /// budget. A record larger than the budget enters an empty queue.
    ///
    /// # Errors
    ///
    /// Returns the record when the receiver has been dropped.
    pub fn send(
        &self,
        result: SimulationScenarioResult,
    ) -> Result<(), SendError<SimulationScenarioResult>> {
        let size = result.size_bytes();
        let mut state = lock(&self.0);
        while !state.receiver_gone
            && (state.queue.len() >= state.capacity
                || (!state.queue.is_empty() && state.bytes + size > state.budget_bytes))
        {
            state = self.0.1.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        if state.receiver_gone {
            return Err(SendError(result));
        }
        state.queue.push_back((result, size));
        state.bytes += size;
        drop(state);
        self.0.2.notify_one();
        Ok(())
    }
}

impl Drop for ScenarioResultSender {
    fn drop(&mut self) {
        lock(&self.0).sender_gone = true;
        self.0.2.notify_all();
    }
}

/// Receiving half of the scenario-result channel.
#[derive(Debug)]
pub struct ScenarioResultReceiver(Shared);

impl ScenarioResultReceiver {
    /// Blocks for the next record.
    ///
    /// The record's bytes leave the budget here, not when the record is
    /// dropped: a consumer that keeps every record would otherwise block the
    /// senders forever.
    ///
    /// # Errors
    ///
    /// Returns [`RecvError`] once the sender is dropped and the channel is empty.
    pub fn recv(&self) -> Result<SimulationScenarioResult, RecvError> {
        let mut state = lock(&self.0);
        while state.queue.is_empty() && !state.sender_gone {
            state = self.0.2.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        let (result, size) = state.queue.pop_front().ok_or(RecvError)?;
        state.bytes -= size;
        drop(state);
        self.0.1.notify_all();
        Ok(result)
    }
}

impl Drop for ScenarioResultReceiver {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.0);
            state.receiver_gone = true;
            state.queue.clear();
            state.bytes = 0;
        }
        self.0.1.notify_all();
    }
}

/// Iterator over the records of a [`ScenarioResultReceiver`].
#[derive(Debug)]
pub struct ScenarioResultIter(ScenarioResultReceiver);

impl Iterator for ScenarioResultIter {
    type Item = SimulationScenarioResult;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.recv().ok()
    }
}

impl IntoIterator for ScenarioResultReceiver {
    type Item = SimulationScenarioResult;
    type IntoIter = ScenarioResultIter;

    fn into_iter(self) -> ScenarioResultIter {
        ScenarioResultIter(self)
    }
}

/// Builds the scenario-result channel; a capacity of 0 is raised to 1.
#[must_use]
pub fn scenario_result_channel(capacity: usize) -> (ScenarioResultSender, ScenarioResultReceiver) {
    bounded(capacity, RESULT_CHANNEL_BYTE_BUDGET)
}

fn bounded(capacity: usize, budget_bytes: usize) -> (ScenarioResultSender, ScenarioResultReceiver) {
    let capacity = capacity.max(1);
    let shared = Arc::new((
        Mutex::new(State {
            queue: VecDeque::with_capacity(capacity),
            bytes: 0,
            capacity,
            budget_bytes,
            sender_gone: false,
            receiver_gone: false,
        }),
        Condvar::new(),
        Condvar::new(),
    ));
    (
        ScenarioResultSender(Arc::clone(&shared)),
        ScenarioResultReceiver(shared),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use super::{bounded, scenario_result_channel};
    use crate::simulation::types::{
        ScenarioCategoryCosts, SimulationScenarioResult, SimulationTransitSeedResult,
    };

    const WAIT: Duration = Duration::from_secs(5);
    const BLOCKED: Duration = Duration::from_millis(100);

    fn record(scenario_id: u32) -> SimulationScenarioResult {
        SimulationScenarioResult {
            scenario_id,
            total_cost: 0.0,
            per_category_costs: ScenarioCategoryCosts {
                resource_cost: 0.0,
                recourse_cost: 0.0,
                violation_cost: 0.0,
                regularization_cost: 0.0,
                imputed_cost: 0.0,
            },
            stages: vec![],
            transit_seed: Vec::<SimulationTransitSeedResult>::with_capacity(4),
        }
    }

    #[test]
    fn a_record_past_the_byte_budget_waits_for_the_receiver() {
        let size = record(0).size_bytes();
        let (tx, rx) = bounded(8, 2 * size - 1);
        let (sent_tx, sent_rx) = mpsc::channel();
        let sender = thread::spawn(move || {
            tx.send(record(1)).unwrap();
            sent_tx.send(1).unwrap();
            tx.send(record(2)).unwrap();
            sent_tx.send(2).unwrap();
        });

        assert_eq!(sent_rx.recv_timeout(WAIT).unwrap(), 1);
        assert!(sent_rx.recv_timeout(BLOCKED).is_err());
        assert_eq!(rx.recv().unwrap().scenario_id, 1);
        assert_eq!(sent_rx.recv_timeout(WAIT).unwrap(), 2);
        assert_eq!(rx.recv().unwrap().scenario_id, 2);
        sender.join().unwrap();
    }

    #[test]
    fn a_record_larger_than_the_budget_enters_an_empty_queue() {
        let (tx, rx) = bounded(4, 1);
        tx.send(record(1)).unwrap();
        assert_eq!(rx.recv().unwrap().scenario_id, 1);
        tx.send(record(2)).unwrap();
        assert_eq!(rx.recv().unwrap().scenario_id, 2);
    }

    #[test]
    fn the_count_bound_holds_under_the_byte_budget() {
        let (tx, rx) = bounded(2, usize::MAX / 2);
        let (sent_tx, sent_rx) = mpsc::channel();
        let sender = thread::spawn(move || {
            for id in 1..=3 {
                tx.send(record(id)).unwrap();
                sent_tx.send(id).unwrap();
            }
        });

        assert_eq!(sent_rx.recv_timeout(WAIT).unwrap(), 1);
        assert_eq!(sent_rx.recv_timeout(WAIT).unwrap(), 2);
        assert!(sent_rx.recv_timeout(BLOCKED).is_err());
        assert_eq!(rx.recv().unwrap().scenario_id, 1);
        assert_eq!(sent_rx.recv_timeout(WAIT).unwrap(), 3);
        sender.join().unwrap();
    }

    #[test]
    fn dropping_the_receiver_fails_a_blocked_send() {
        let (tx, rx) = bounded(1, usize::MAX / 2);
        tx.send(record(1)).unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let sender = thread::spawn(move || {
            done_tx.send(tx.send(record(2))).unwrap();
        });

        assert!(done_rx.recv_timeout(BLOCKED).is_err());
        drop(rx);
        let failed = done_rx.recv_timeout(WAIT).unwrap().unwrap_err();
        assert_eq!(failed.0.scenario_id, 2);
        sender.join().unwrap();
    }

    #[test]
    fn dropping_the_sender_ends_the_iteration() {
        let (tx, rx) = bounded(4, usize::MAX / 2);
        tx.send(record(1)).unwrap();
        tx.send(record(2)).unwrap();
        drop(tx);

        let ids: Vec<u32> = rx.into_iter().map(|r| r.scenario_id).collect();
        assert_eq!(ids, [1, 2]);
    }

    #[test]
    fn the_constructor_admits_one_record_at_capacity_zero() {
        let (tx, rx) = scenario_result_channel(0);
        let (sent_tx, sent_rx) = mpsc::channel();
        let sender = thread::spawn(move || {
            tx.send(SimulationScenarioResult {
                scenario_id: 7,
                total_cost: 0.0,
                per_category_costs: ScenarioCategoryCosts {
                    resource_cost: 0.0,
                    recourse_cost: 0.0,
                    violation_cost: 0.0,
                    regularization_cost: 0.0,
                    imputed_cost: 0.0,
                },
                stages: vec![],
                transit_seed: vec![],
            })
            .unwrap();
            sent_tx.send(()).unwrap();
        });

        sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(rx.recv().unwrap().scenario_id, 7);
        sender.join().unwrap();
    }
}
