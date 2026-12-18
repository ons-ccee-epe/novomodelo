use std::fmt::Display;

use super::super::{NumberText, ProgressText};
use super::{PtBr, plural};

impl ProgressText for PtBr {
    const TRAINING_TEMPLATE: &'static str =
        "Treinamento {bar:40} {pos}/{len} iter  {msg}  [{elapsed_precise} < {eta_precise}]";
    const SIMULATION_TEMPLATE: &'static str =
        "Simulação   {bar:40} {pos}/{len} cenários  {msg}  [{elapsed_precise} < {eta_precise}]";
    const LB_LABEL: &'static str = "ZINF: ";
    const UB_LABEL: &'static str = "ZSUP: ";
    const GAP_LABEL: &'static str = "gap: ";
    const FWD_LABEL: &'static str = "fwd: ";
    const BWD_LABEL: &'static str = "bwd: ";
    const LP_AVG_LABEL: &'static str = "PL (média): ";
    const TRAINING_BAR_STARTING: &'static str = "iniciando...";
    const TRAINING_BAR_DONE: &'static str = "concluído";
    const SIMULATION_BAR_DONE: &'static str = "concluída";
    const TRAINING_LOG_LABEL: &'static str = "Treinamento ";
    const SIMULATION_LOG_LABEL: &'static str = "Simulação   ";

    fn simulation_bar_starting(&self, ranks: u32, threads_per_rank: u32) -> String {
        let rank_word = plural(ranks, "processo", "processos");
        let thread_word = plural(threads_per_rank, "thread", "threads");
        format!("iniciando... ({ranks} {rank_word} \u{d7} {threads_per_rank} {thread_word})")
    }

    fn iteration_status(
        &self,
        lower_bound: f64,
        upper_bound: f64,
        gap_percent: f64,
        forward_ms: u64,
        backward_ms: u64,
    ) -> String {
        format!(
            "{}{}  {}{}  {}{}%  {}{forward_ms}ms / {}{backward_ms}ms",
            Self::LB_LABEL,
            self.num_sci(lower_bound),
            Self::UB_LABEL,
            self.num_sci(upper_bound),
            Self::GAP_LABEL,
            self.num_fixed(gap_percent, 5),
            Self::FWD_LABEL,
            Self::BWD_LABEL
        )
    }

    fn training_bar_finished(&self, final_lower_bound: f64, final_upper_bound: f64) -> String {
        format!(
            "{}{}  {}{}  {}",
            Self::LB_LABEL,
            self.num_sci(final_lower_bound),
            Self::UB_LABEL,
            self.num_sci(final_upper_bound),
            Self::TRAINING_BAR_DONE
        )
    }

    fn lp_avg(&self, avg_ms: f64) -> String {
        format!("{}{}ms", Self::LP_AVG_LABEL, self.num_fixed(avg_ms, 1))
    }

    fn training_log_starting(&self, max_iterations: u64) -> String {
        let iteration_word = plural(max_iterations, "iteração", "iterações");
        format!(
            "{}iniciando... (máx {max_iterations} {iteration_word})",
            Self::TRAINING_LOG_LABEL
        )
    }

    fn simulation_log_starting(
        &self,
        n_scenarios: u32,
        ranks: u32,
        threads_per_rank: u32,
    ) -> String {
        let scenario_word = plural(n_scenarios, "cenário", "cenários");
        let rank_word = plural(ranks, "processo", "processos");
        let thread_word = plural(threads_per_rank, "thread", "threads");
        format!(
            "{}iniciando... ({n_scenarios} {scenario_word} em {ranks} {rank_word} \u{d7} {threads_per_rank} {thread_word})",
            Self::SIMULATION_LOG_LABEL
        )
    }

    fn training_log_prefix(&self, iteration: u64, max_iterations: u64) -> String {
        format!(
            "{}{iteration}/{max_iterations} iter",
            Self::TRAINING_LOG_LABEL
        )
    }

    fn training_log_line(
        &self,
        iteration: u64,
        max_iterations: u64,
        status: impl Display,
        time_cell: impl Display,
    ) -> String {
        format!(
            "{}  {status}  {time_cell}",
            self.training_log_prefix(iteration, max_iterations)
        )
    }

    fn simulation_log_line(
        &self,
        scenarios_complete: u32,
        scenarios_total: u32,
        avg_lp: impl Display,
        time_cell: impl Display,
    ) -> String {
        let scenario_word = plural(scenarios_total, "cenário", "cenários");
        format!(
            "{}{scenarios_complete}/{scenarios_total} {scenario_word}  {avg_lp}  {time_cell}",
            Self::SIMULATION_LOG_LABEL
        )
    }
}
