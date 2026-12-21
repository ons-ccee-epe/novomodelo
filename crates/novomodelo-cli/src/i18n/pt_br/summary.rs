use std::fmt::Display;

use super::super::{NumberText, SummaryText};
use super::{PtBr, plural};

impl SummaryText for PtBr {
    const EXECUTION_HEADER: &'static str = "Execução";
    const EXECUTION_SOLVER_LABEL: &'static str = "  Solver:       ";
    const EXECUTION_BACKEND_LABEL: &'static str = "  Backend:      ";
    const EXECUTION_HOST_LABEL: &'static str = "  Host:         ";
    const EXECUTION_THREADS_LABEL: &'static str = "  Threads:      ";
    const EXECUTION_LAYOUT_LABEL: &'static str = "  Distribuição: ";
    const EXECUTION_SLURM_LABEL: &'static str = "  SLURM:        ";
    const EXECUTION_BACKEND_LOCAL: &'static str = "local";

    fn execution_solver(&self, name: impl Display, version: Option<impl Display>) -> String {
        match version {
            Some(v) => format!("{}{name} {v}", Self::EXECUTION_SOLVER_LABEL),
            None => format!("{}{name}", Self::EXECUTION_SOLVER_LABEL),
        }
    }

    fn execution_backend(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::EXECUTION_BACKEND_LABEL)
    }

    fn execution_mpi(&self, runtime: Option<(impl Display, impl Display)>) -> String {
        match runtime {
            Some((library_version, standard_version)) => {
                format!("MPI ({library_version}, {standard_version})")
            }
            None => "MPI".to_string(),
        }
    }

    fn execution_host(&self, host: impl Display) -> String {
        format!("{}{host}", Self::EXECUTION_HOST_LABEL)
    }

    fn execution_threads(&self, n_threads: usize) -> String {
        let thread_word = plural(n_threads, "thread rayon", "threads rayon");
        format!("{}{n_threads} {thread_word}", Self::EXECUTION_THREADS_LABEL)
    }

    fn execution_threads_per_rank(
        &self,
        thread_level: Option<impl Display>,
        n_threads: usize,
    ) -> String {
        let thread_word = plural(n_threads, "thread rayon", "threads rayon");
        match thread_level {
            Some(level) => format!(
                "{}{level}, {n_threads} {thread_word} por processo (rank)",
                Self::EXECUTION_THREADS_LABEL
            ),
            None => format!(
                "{}{n_threads} {thread_word} por processo (rank)",
                Self::EXECUTION_THREADS_LABEL
            ),
        }
    }

    fn execution_layout_single_host(&self, world_size: usize, host: impl Display) -> String {
        let rank_word = plural(world_size, "processo", "processos");
        format!(
            "{}{world_size} {rank_word} em {host}",
            Self::EXECUTION_LAYOUT_LABEL
        )
    }

    fn execution_layout_multi_host(&self, world_size: usize, num_hosts: usize) -> String {
        let rank_word = plural(world_size, "processo", "processos");
        format!(
            "{}{world_size} {rank_word} em {num_hosts} nós",
            Self::EXECUTION_LAYOUT_LABEL
        )
    }

    fn execution_host_ranks(
        &self,
        hostname: impl Display,
        ranks: impl Display,
        count: usize,
    ) -> String {
        let rank_word = plural(count, "processo", "processos");
        format!("    {hostname}: {rank_word} {ranks}  ({count} {rank_word})")
    }

    fn execution_slurm(
        &self,
        job_id: impl Display,
        node_list: Option<impl Display>,
        cpus_per_task: Option<u32>,
    ) -> String {
        let mut slurm_parts: Vec<String> = vec![format!("job {job_id}")];
        if let Some(node_list) = node_list {
            slurm_parts.push(format!("nós {node_list}"));
        }
        if let Some(cpus) = cpus_per_task {
            slurm_parts.push(format!("{cpus} CPUs/tarefa"));
        }
        format!("{}{}", Self::EXECUTION_SLURM_LABEL, slurm_parts.join(", "))
    }

    const HYDRO_MODELS_HEADER: &'static str = "Modelos de UHE";
    const HYDRO_PRODUCTION_LABEL: &'static str = "  Produção:     ";
    const HYDRO_EVAPORATION_LABEL: &'static str = "  Evaporação:   ";

    fn hydro_production(&self, n_constant: usize, n_fpha: usize, total_planes: usize) -> String {
        let constant_word = plural(n_constant, "constante", "constantes");
        let plane_word = plural(total_planes, "plano", "planos");
        let detail = match (n_constant, n_fpha) {
            (0, 0) => "0 UHE".to_string(),
            (n_const, 0) => format!("{n_const} {constant_word}"),
            (0, n_fpha) => format!("{n_fpha} FPHA ({total_planes} {plane_word})"),
            (n_const, n_fpha) => {
                format!("{n_fpha} FPHA ({total_planes} {plane_word}), {n_const} {constant_word}")
            }
        };
        format!("{}{detail}", Self::HYDRO_PRODUCTION_LABEL)
    }

    fn hydro_evaporation(&self, n_linearized: usize, n_without: usize) -> String {
        let linearized_word = plural(n_linearized, "linearizada", "linearizadas");
        format!(
            "{}{n_linearized} {linearized_word}, {n_without} sem evaporação",
            Self::HYDRO_EVAPORATION_LABEL
        )
    }

    const SETUP_HEADER: &'static str = "Preparação";
    const SETUP_LOAD_LABEL: &'static str = "  Carga de dados:       ";
    const SETUP_STOCHASTIC_FIT_LABEL: &'static str = "  Ajuste estocástico:   ";
    const SETUP_PRODUCTION_FIT_LABEL: &'static str = "  Ajuste da produção:   ";
    const SETUP_EVAPORATION_FIT_LABEL: &'static str = "  Ajuste da evaporação: ";
    const SETUP_BROADCAST_LABEL: &'static str = "  Difusão (broadcast):  ";

    fn setup_load(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_LOAD_LABEL)
    }

    fn setup_stochastic_fit(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_STOCHASTIC_FIT_LABEL)
    }

    fn setup_production_fit(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_PRODUCTION_FIT_LABEL)
    }

    fn setup_evaporation_fit(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_EVAPORATION_FIT_LABEL)
    }

    fn setup_broadcast(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_BROADCAST_LABEL)
    }

    const PROVENANCE_HEADER: &'static str = "Proveniência do modelo";
    const PROVENANCE_ESTIMATION_PATH_LABEL: &'static str = "  Caminho de estimação:  ";
    const PROVENANCE_SEASONAL_STATS_LABEL: &'static str = "  Estatísticas sazonais: ";
    const PROVENANCE_AR_COEFFICIENTS_LABEL: &'static str = "  Coeficientes AR:       ";
    const PROVENANCE_CORRELATION_LABEL: &'static str = "  Correlação:            ";
    const PROVENANCE_OPENING_TREE_LABEL: &'static str = "  Árvore de aberturas:   ";
    const PROVENANCE_AR_MAX_ORDER_LABEL: &'static str = "ordem máxima";

    fn provenance_estimation_path(&self, path: impl Display) -> String {
        format!("{}{path}", Self::PROVENANCE_ESTIMATION_PATH_LABEL)
    }

    fn provenance_seasonal_stats(&self, source: impl Display) -> String {
        format!("{}{source}", Self::PROVENANCE_SEASONAL_STATS_LABEL)
    }

    fn provenance_ar_coefficients(
        &self,
        source: impl Display,
        method: Option<impl Display>,
        max_order: Option<usize>,
    ) -> String {
        let ar_detail = match (method, max_order) {
            (Some(method), Some(max_order)) => format!(
                " ({method}, {} {max_order})",
                Self::PROVENANCE_AR_MAX_ORDER_LABEL
            ),
            _ => String::new(),
        };
        format!(
            "{}{source}{ar_detail}",
            Self::PROVENANCE_AR_COEFFICIENTS_LABEL
        )
    }

    fn provenance_correlation(&self, source: impl Display) -> String {
        format!("{}{source}", Self::PROVENANCE_CORRELATION_LABEL)
    }

    fn provenance_opening_tree(&self, source: impl Display) -> String {
        format!("{}{source}", Self::PROVENANCE_OPENING_TREE_LABEL)
    }

    const BOUNDARY_HEADER: &'static str = "Política de fronteira";
    const BOUNDARY_CUTS_LOADED_LABEL: &'static str = "  Cortes carregados: ";
    const BOUNDARY_SOURCE_LABEL: &'static str = "  Origem:            ";
    const BOUNDARY_RECONCILIATION_LABEL: &'static str = "  Reconciliação:     ";
    const BOUNDARY_DROPPED_LABEL: &'static str = "  Descartados:       ";
    const BOUNDARY_DIMENSION_ONLY: &'static str =
        "carregamento verificado apenas pelas dimensões (manifesto de entidades ausente)";

    fn boundary_cuts_loaded(
        &self,
        loaded: usize,
        active: usize,
        boundary_date: impl Display,
    ) -> String {
        format!(
            "{}{loaded} ({active} {}, política precificada em {boundary_date})",
            Self::BOUNDARY_CUTS_LOADED_LABEL,
            plural(active, "ativo", "ativos")
        )
    }

    fn boundary_source(&self, path: impl Display) -> String {
        format!("{}{path}", Self::BOUNDARY_SOURCE_LABEL)
    }

    fn boundary_reconciliation(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::BOUNDARY_RECONCILIATION_LABEL)
    }

    fn boundary_dropped(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::BOUNDARY_DROPPED_LABEL)
    }

    fn boundary_tally(
        &self,
        copied: usize,
        mapped_by_date: usize,
        filled_from_storage: usize,
        defaulted_to_zero: usize,
    ) -> String {
        format!(
            "{copied} copiados, {mapped_by_date} mapeados por data, {filled_from_storage} preenchidos a partir do armazenamento, {defaulted_to_zero} definidos como 0.0 por padrão"
        )
    }

    const TRAINING_COMPLETE_PREFIX: &'static str = "Treinamento concluído em ";
    const TRAINING_LOWER_BOUND_LABEL: &'static str = "  Limite inferior:     ";
    const TRAINING_UPPER_BOUND_LABEL: &'static str = "  Limite superior:     ";
    const TRAINING_GAP_LABEL: &'static str = "  Gap:                 ";
    const TRAINING_GAP_STARTED_AT: &'static str = "(iniciou em ";
    const TRAINING_POLICY_ROWS_LABEL: &'static str = "  Linhas da política:  ";
    const TRAINING_POLICY_PER_STAGE_UNIT: &'static str = "ativas/estágio";
    const TRAINING_POLICY_LOADED_BOUNDARY_LABEL: &'static str = "da fronteira";
    const TRAINING_ROWS_IN_LP_LABEL: &'static str = "  Linhas no PL/resolução:  ";
    const LP_SOLVES_LABEL: &'static str = "  Resoluções de PL:    ";
    const TRAINING_AVG_ITER_LABEL: &'static str = "  Média/iteração:      ";
    const TRAINING_TIME_SPLIT_FORWARD_PREFIX: &'static str = "  Divisão do tempo:    Forward  ";
    const TRAINING_TIME_SPLIT_BACKWARD_PREFIX: &'static str = "                       Backward ";
    const TRAINING_TIME_SPLIT_SERIAL_PREFIX: &'static str = "                       Serial   ";
    const TRAINING_PHASE_SOLVE_LABEL: &'static str = "resolução";
    const TRAINING_PHASE_WAIT_LABEL: &'static str = "espera";
    const TRAINING_SERIAL_ALLREDUCE_LABEL: &'static str = "allreduce";
    const TRAINING_SERIAL_SYNC_LABEL: &'static str = "sincronização";

    fn training_complete(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::TRAINING_COMPLETE_PREFIX)
    }

    fn training_iterations(&self, iterations: u64, detail: impl Display) -> String {
        let iteration_word = plural(iterations, "iteração", "iterações");
        format!("({iterations} {iteration_word}, {detail})")
    }

    fn training_converged_at(&self, iteration: u64) -> String {
        format!("convergiu na iteração {iteration}")
    }

    fn training_lower_bound(&self, lower_bound: f64) -> String {
        format!(
            "{}{} $/estágio",
            Self::TRAINING_LOWER_BOUND_LABEL,
            self.num_sci(lower_bound)
        )
    }

    fn training_upper_bound(&self, upper_bound: f64, upper_bound_std: f64) -> String {
        format!(
            "{}{} +/- {} $/estágio",
            Self::TRAINING_UPPER_BOUND_LABEL,
            self.num_sci(upper_bound),
            self.num_sci(upper_bound_std)
        )
    }

    fn training_gap(&self, gap_percent: f64, initial_gap_percent: Option<f64>) -> String {
        match initial_gap_percent {
            Some(initial) => format!(
                "{}{}% {}{}%)",
                Self::TRAINING_GAP_LABEL,
                self.num_fixed(gap_percent, 5),
                Self::TRAINING_GAP_STARTED_AT,
                self.num_fixed(initial, 5)
            ),
            None => format!(
                "{}{}%",
                Self::TRAINING_GAP_LABEL,
                self.num_fixed(gap_percent, 5)
            ),
        }
    }

    fn training_policy_rows(
        &self,
        active: u64,
        generated: u64,
        loaded: u64,
        mean_active_per_stage: Option<f64>,
    ) -> String {
        let per_stage = match mean_active_per_stage {
            Some(avg) => format!(
                "  (média {} {})",
                self.num_fixed(avg, 1),
                Self::TRAINING_POLICY_PER_STAGE_UNIT
            ),
            None => String::new(),
        };
        let loaded_annotation = if loaded > 0 {
            let this_run = generated.saturating_sub(loaded);
            let loaded_word = plural(loaded, "carregada", "carregadas");
            format!(
                " ({this_run} nesta execução + {loaded} {loaded_word} {})",
                Self::TRAINING_POLICY_LOADED_BOUNDARY_LABEL
            )
        } else {
            String::new()
        };
        let active_word = plural(active, "ativa", "ativas");
        let generated_word = plural(generated, "gerada", "geradas");
        format!(
            "{}{active} {active_word} / {generated} {generated_word}{loaded_annotation}{per_stage}",
            Self::TRAINING_POLICY_ROWS_LABEL
        )
    }

    fn training_rows_in_lp(&self, mean: f64, max: u64, solve_count: u64) -> String {
        let solve_word = plural(solve_count, "resolução", "resoluções");
        format!(
            "{}média {}, máx {max}  (em {solve_count} {solve_word})",
            Self::TRAINING_ROWS_IN_LP_LABEL,
            self.num_fixed(mean, 1)
        )
    }

    fn lp_solves(&self, total: u64, first_try: u64, retried: u64, failed: u64) -> String {
        let retried_word = plural(retried, "repetida", "repetidas");
        let failed_word = plural(failed, "falha", "falhas");
        format!(
            "{}{total} ({first_try} na primeira tentativa, {retried} {retried_word}, {failed} {failed_word})",
            Self::LP_SOLVES_LABEL
        )
    }

    fn training_avg_iter(&self, avg_ms: f64) -> String {
        format!(
            "{}{}ms",
            Self::TRAINING_AVG_ITER_LABEL,
            self.num_fixed(avg_ms, 0)
        )
    }

    fn training_time_split_forward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String {
        format!(
            "{}{duration} ({pct}){solve_wait}",
            Self::TRAINING_TIME_SPLIT_FORWARD_PREFIX
        )
    }

    fn training_time_split_backward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String {
        format!(
            "{}{duration} ({pct}){solve_wait}",
            Self::TRAINING_TIME_SPLIT_BACKWARD_PREFIX
        )
    }

    fn training_time_split_serial(
        &self,
        duration: impl Display,
        pct: impl Display,
        breakdown: impl Display,
    ) -> String {
        format!(
            "{}{duration} ({pct}){breakdown}",
            Self::TRAINING_TIME_SPLIT_SERIAL_PREFIX
        )
    }

    fn training_phase_solve_wait(
        &self,
        solve: impl Display,
        wait: impl Display,
        wait_pct: impl Display,
    ) -> String {
        format!(
            "   {} {solve} \u{b7} {} {wait} ({wait_pct} da fase)",
            Self::TRAINING_PHASE_SOLVE_LABEL,
            Self::TRAINING_PHASE_WAIT_LABEL
        )
    }

    fn training_serial_breakdown(
        &self,
        bound: impl Display,
        selection: impl Display,
        allreduce: Option<impl Display>,
        sync: Option<impl Display>,
        other: impl Display,
    ) -> String {
        let mut parts = vec![format!("limite {bound}"), format!("seleção {selection}")];
        if let Some(allreduce) = allreduce {
            parts.push(format!(
                "{} {allreduce}",
                Self::TRAINING_SERIAL_ALLREDUCE_LABEL
            ));
        }
        if let Some(sync) = sync {
            parts.push(format!("{} {sync}", Self::TRAINING_SERIAL_SYNC_LABEL));
        }
        parts.push(format!("outros {other}"));
        format!("   {}", parts.join(" \u{b7} "))
    }

    const SIMULATION_COMPLETE_PREFIX: &'static str = "Simulação concluída em ";
    const SIMULATION_EXPECTED_COST_LABEL: &'static str = "  Custo esperado:      ";
    const SIMULATION_EXPECTED_COST_STD: &'static str = "(desvio padrão: ";
    const SIMULATION_AVG_SCENARIO_LABEL: &'static str = "  Média/cenário:       ";
    const SIMULATION_TIME_SPLIT_SOLVER_PREFIX: &'static str = "  Divisão do tempo:    Solver ";
    const SIMULATION_TIME_SPLIT_OTHER_PREFIX: &'static str = "                       Outros ";

    fn simulation_complete(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SIMULATION_COMPLETE_PREFIX)
    }

    fn simulation_scenarios(&self, n_scenarios: u32) -> String {
        let scenario_word = plural(n_scenarios, "cenário", "cenários");
        format!("({n_scenarios} {scenario_word})")
    }

    fn simulation_completed(&self, completed: u32) -> String {
        format!("  Concluídos: {completed}")
    }

    fn simulation_expected_cost(&self, mean: f64, ci95: f64, std_dev: f64) -> String {
        format!(
            "{}{} +/- {} {}{})",
            Self::SIMULATION_EXPECTED_COST_LABEL,
            self.num_sci(mean),
            self.num_sci(ci95),
            Self::SIMULATION_EXPECTED_COST_STD,
            self.num_sci(std_dev)
        )
    }

    fn simulation_avg_scenario(&self, avg_secs: f64) -> String {
        format!(
            "{}{}s",
            Self::SIMULATION_AVG_SCENARIO_LABEL,
            self.num_fixed(avg_secs, 3)
        )
    }

    fn simulation_time_split_solver(&self, duration: impl Display, pct: f64) -> String {
        format!(
            "{}{duration} ({}%)",
            Self::SIMULATION_TIME_SPLIT_SOLVER_PREFIX,
            self.num_fixed(pct, 0)
        )
    }

    fn simulation_time_split_other(&self, duration: impl Display, pct: f64) -> String {
        format!(
            "{}{duration} ({}%)",
            Self::SIMULATION_TIME_SPLIT_OTHER_PREFIX,
            self.num_fixed(pct, 0)
        )
    }

    const OUTPUT_WRITTEN_LABEL: &'static str = "Saída gravada em";
    const STATISTICS_WRITTEN_LABEL: &'static str = "Estatísticas gravadas em";

    fn output_write_duration(&self, write_secs: f64) -> String {
        format!("({}s)", self.num_fixed(write_secs, 1))
    }
}
