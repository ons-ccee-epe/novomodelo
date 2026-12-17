//! Brazilian Portuguese terminal text; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

use std::fmt::Display;
use std::num::IntErrorKind;

use novomodelo_comm::{BackendError, CommError};
use novomodelo_core::entity_label::EntityKind;
use novomodelo_core::{EntityLabel, SeasonCycleType};
use novomodelo_io::config::InflowNonNegativityMethod;
use novomodelo_io::validation::diagnostic::{
    BlockBoundsDiagnostic, BoundFamily, BoundSubject, BusDeficitOverridesDiagnostic,
    ConstraintsDiagnostic, CorrelationDiagnostic, Diagnostic, DimensionalDiagnostic,
    HydroDiagnostic, InflowSeedingDiagnostic, PostStudyCalendarDiagnostic,
    PostStudyFormatDiagnostic, ProductivityResolutionDiagnostic, PumpingDiagnostic,
    ReferentialDiagnostic, ScalarParametersDiagnostic, ScenariosDiagnostic, SchemaDiagnostic,
    SeasonDiagnostic, SobolDiagnostic, StagesDiagnostic, StructuralDiagnostic, ThermalDiagnostic,
    TravelTimeDiagnostic,
};
use novomodelo_io::validation::structural::RemovedInput;
use novomodelo_io::validation::{DataReadKind, EntityLocator};
use novomodelo_io::{LoadError, OutputError, SOFTWARE_NAME, SOFTWARE_VERSION};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::{ForwardPassExportError, SddpError, SimulationError};
use novomodelo_stochastic::StochasticError;
use novomodelo_stochastic::correlation::partial_groups::{PartialGroup, decode_partial_groups};

use super::en::En;
use super::{
    CommandText, DiagnosticText, ErrorText, HelpText, NumberText, PayloadText, ProgressText,
    SummaryText, WarningValue,
};

/// The Brazilian Portuguese locale.
#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct PtBr;

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn plural<N: Copy + PartialEq + From<u8>, T>(n: N, one: T, many: T) -> T {
    if n == N::from(1) { one } else { many }
}

pub(crate) const ENTITY_TYPES: &[(&str, &str, &str)] = &[
    ("Hydro", "UHE", "a UHE"),
    ("hydro", "UHE", "a UHE"),
    ("Thermal", "UTE", "a UTE"),
    ("thermal", "UTE", "a UTE"),
    ("Bus", "barramento", "o barramento"),
    ("Line", "linha", "a linha"),
    (
        "NonControllableSource",
        "fonte não despachável",
        "a fonte não despachável",
    ),
    ("PumpingStation", "usina elevatória", "a usina elevatória"),
    (
        "EnergyContract",
        "contrato de energia",
        "o contrato de energia",
    ),
    (
        "GenericConstraint",
        "restrição genérica",
        "a restrição genérica",
    ),
    ("Stage", "estágio", "o estágio"),
    ("stage", "estágio", "o estágio"),
    ("node", "nó", "o nó"),
];

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn entity_type_label(label: &str) -> &str {
    ENTITY_TYPES
        .iter()
        .find(|(known, ..)| *known == label)
        .map_or(label, |(_, term, _)| term)
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
fn entity_type_reference(label: &str) -> &str {
    ENTITY_TYPES
        .iter()
        .find(|(known, ..)| *known == label)
        .map_or(label, |(_, _, term)| term)
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn join_ids(ids: impl IntoIterator<Item = impl Display>) -> String {
    ids.into_iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn cite(label: &EntityLabel) -> String {
    let term = match label.kind() {
        EntityKind::Hydro => "UHE",
        EntityKind::Thermal => "UTE",
        EntityKind::Bus => "barramento",
    };
    label.display_with(term).to_string()
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn cite_all(labels: &[EntityLabel]) -> String {
    labels.iter().map(cite).collect::<Vec<_>>().join(", ")
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
fn rendered_entity(rendered: &str) -> String {
    rendered.split_once(' ').map_or_else(
        || rendered.to_owned(),
        |(kind, rest)| format!("{} {rest}", entity_type_label(kind)),
    )
}

impl NumberText for PtBr {
    fn num_sci(&self, v: f64) -> String {
        En.num_sci(v)
    }

    fn num_fixed(&self, v: f64, decimals: usize) -> String {
        En.num_fixed(v, decimals)
    }
}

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

    fn simulation_completed_failed(&self, completed: u32, failed: u32) -> String {
        format!("  Concluídos: {completed}  Com falha: {failed}")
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

    fn output_write_duration(&self, write_secs: f64) -> String {
        format!("({}s)", self.num_fixed(write_secs, 1))
    }
}

impl ErrorText for PtBr {
    const ERROR_LABEL: &'static str = "erro:";
    const WARNING_LABEL: &'static str = "aviso:";
    const VALIDATE_HINT: &'static str =
        "execute `novomodelo validate <CASE_DIR>` para um relatório de diagnóstico completo";
    const IO_HINT: &'static str =
        "verifique se o caminho existe e se há permissão de leitura e escrita";
    const SOLVER_HINT: &'static str = "verifique os limites das restrições (usinas hidrelétricas podem ter armazenamento mínimo e máximo conflitantes)";
    const INTERNAL_HINT: &'static str = "isto pode indicar um problema de software ou do ambiente";
    const REPORT_HINT: &'static str =
        "relate o problema em https://github.com/ons-ccee-epe/novomodelo/issues";
    const PEER_FAILURE_MESSAGE: &'static str = "o processo (rank) 0 falhou ao gravar os arquivos de saída da execução; falha em todos os processos em sincronia";
    const PEER_FAILURE_CONTEXT: &'static str = "processo (rank) 0";
    const TRACING_WARN_LABEL: &'static str = "AVISO";
    const TRACING_ERROR_LABEL: &'static str = " ERRO";

    fn io_error(&self, context: impl Display, source: impl Display) -> String {
        format!("erro de E/S em {context}: {source}")
    }

    fn backend_error(&self, err: &BackendError) -> String {
        let body = match err {
            BackendError::BackendNotAvailable {
                requested,
                available,
            } => format!(
                "o backend '{requested}' não está disponível nesta compilação (disponíveis: {})",
                available.join(", ")
            ),
            BackendError::InvalidBackend {
                requested,
                available,
            } => format!(
                "backend '{requested}' desconhecido (backends conhecidos: {})",
                available.join(", ")
            ),
            BackendError::InitializationFailed { backend, source } => {
                format!("falha na inicialização do backend '{backend}': {source}")
            }
            BackendError::MissingConfiguration {
                backend,
                missing_vars,
            } => format!(
                "o backend '{backend}' requer uma configuração que está ausente: {}",
                missing_vars.join(", ")
            ),
        };
        format!("erro do backend de comunicação: {body}")
    }

    fn comm_error(&self, err: &CommError) -> String {
        match err {
            CommError::CollectiveFailed {
                operation,
                mpi_error_code,
                message,
            } => format!(
                "falha na operação coletiva '{operation}' com código de erro MPI \
                 {mpi_error_code}: {message}"
            ),
            CommError::InvalidBufferSize {
                operation,
                expected,
                actual,
            } => format!(
                "tamanho de buffer inválido para '{operation}': esperava-se {expected} {}, \
                 recebeu-se {actual}",
                plural(*expected, "elemento", "elementos")
            ),
            CommError::InvalidRoot { root, size } => format!(
                "processo (rank) raiz {root} inválido: o comunicador tem apenas {size} {}",
                plural(*size, "processo", "processos")
            ),
            CommError::InvalidCommunicator => {
                "o comunicador está em um estado inválido (o MPI pode ter sido finalizado)"
                    .to_string()
            }
            CommError::AllocationFailed {
                requested_bytes,
                message,
            } => format!(
                "falha na alocação de {requested_bytes} {} de memória compartilhada: {message}",
                plural(*requested_bytes, "byte", "bytes")
            ),
        }
    }

    fn sddp_error(&self, err: &SddpError) -> String {
        match err {
            SddpError::Solver(source) => format!("erro do solver: {source}"),
            SddpError::Communication(source) => {
                format!("erro de comunicação: {}", self.comm_error(source))
            }
            SddpError::Stochastic(source) => {
                format!("erro estocástico: {}", self.stochastic_error(source))
            }
            SddpError::Io(source) => format!("erro de E/S: {}", self.load_error(source)),
            SddpError::Validation(reason) => {
                format!(
                    "erro de validação da configuração: {}",
                    self.validation_reason(reason)
                )
            }
            SddpError::LpIndexOverflow {
                stage_id,
                dimension,
                value,
            } => {
                let dimension = match *dimension {
                    "row index" => "índice de linha",
                    "nonzero count" => "contagem de não nulos",
                    other => other,
                };
                format!(
                    "{dimension} {value} do PL do estágio {stage_id} excede o limite de índices \
                     i32 do solver"
                )
            }
            SddpError::Infeasible {
                stage,
                iteration,
                scenario,
            } => format!(
                "subproblema inviável no estágio {stage}, iteração {iteration}, cenário {scenario}"
            ),
            SddpError::NonFiniteGenericConstraint {
                constraint_id,
                location,
                value,
                stage,
                block,
                iteration,
                scenario,
            } => format!(
                "restrição genérica {constraint_id}: {} resulta no valor não finito {value} no \
                 estágio {stage}, patamar {block}, iteração {iteration}, cenário {scenario}",
                Self::generic_constraint_location(location)
            ),
            SddpError::UnresolvedGenericCapacity {
                constraint_id,
                hydro_id,
                stage,
                block,
            } => format!(
                "a restrição genérica {constraint_id} lê a capacidade da usina hidrelétrica \
                 {hydro_id}, que não tem valor definido na preparação para o estágio {stage}, \
                 patamar {block}"
            ),
            SddpError::Simulation(source) => {
                format!("erro de simulação: {}", self.simulation_error(source))
            }
            SddpError::BasisShapeMismatch {
                num_row,
                total_basic,
                col_basic,
                row_basic,
            } => format!(
                "a base armazenada foi capturada para um PL de dimensões diferentes: \
                 num_row={num_row}, mas total_basic={total_basic} (col_basic={col_basic}, \
                 row_basic={row_basic}); um déficit na contagem de variáveis básicas não pode \
                 ocorrer em uma base armazenada compatível com o número de colunas e o número de \
                 linhas de base deste PL"
            ),
            SddpError::WireVersionMismatch { encoded, expected } => format!(
                "versão do formato de serialização incompatível: encoded={encoded}, \
                 expected={expected}; reinicie todos os processos (ranks) com o mesmo binário"
            ),
            SddpError::PolicySoftwareMismatch {
                policy_software,
                policy_version,
            } => format!(
                "a política foi gravada por {}, mas este é o {SOFTWARE_NAME} {SOFTWARE_VERSION}; \
                 uma política só pode ser carregada pelo software e pela versão que a gravaram: \
                 execute novamente o programa que a produziu com {SOFTWARE_NAME} \
                 {SOFTWARE_VERSION}; para uma política de fronteira convertida, converta-a \
                 novamente",
                Self::policy_writer(policy_software.as_deref(), policy_version)
            ),
            SddpError::CheckpointWrite { iteration, source } => format!(
                "a gravação do checkpoint na iteração {iteration} falhou: {}",
                self.output_error(source)
            ),
            SddpError::ForwardPassExport(ForwardPassExportError::ReceiverClosed {
                iteration,
                forward_pass,
            }) => format!(
                "erro na exportação das simulações forward: o receptor da exportação foi fechado \
                 na iteração {iteration}, simulação forward {forward_pass}"
            ),
            SddpError::ForwardPassExport(ForwardPassExportError::WriteFailed {
                iteration,
                source,
            }) => {
                format!(
                    "a {} falhou: {}",
                    self.forward_pass_export_write_prefix(*iteration),
                    self.output_error(source)
                )
            }
        }
    }

    fn simulation_error(&self, err: &SimulationError) -> String {
        match err {
            SimulationError::LpInfeasible {
                scenario_id,
                stage_id,
                solver_message,
            } => format!(
                "PL inviável no cenário {scenario_id}, estágio {stage_id}: {solver_message}"
            ),
            SimulationError::SolverError {
                scenario_id,
                stage_id,
                solver_message,
            } => format!(
                "erro do solver no cenário {scenario_id}, estágio {stage_id}: {solver_message}"
            ),
            SimulationError::NonFiniteGenericConstraint {
                scenario_id,
                stage_id,
                block,
                constraint_id,
                location,
                value,
            } => format!(
                "restrição genérica {constraint_id}: {} resulta no valor não finito {value} no \
                 cenário {scenario_id}, estágio {stage_id}, patamar {block}",
                Self::generic_constraint_location(location)
            ),
            SimulationError::Communication(source) => format!(
                "falha na troca coletiva entre processos (ranks) durante a agregação da simulação: {}",
                self.comm_error(source)
            ),
            SimulationError::ChannelClosed => {
                "o canal de saída da simulação foi fechado inesperadamente".to_string()
            }
            SimulationError::Stochastic(source) => {
                format!("erro estocástico: {}", self.stochastic_error(source))
            }
            SimulationError::InvalidConfiguration(message) => {
                format!("configuração de simulação inválida: {message}")
            }
        }
    }

    fn stochastic_error(&self, err: &StochasticError) -> String {
        match err {
            StochasticError::InvalidParParameters {
                hydro_id,
                stage_id,
                reason,
            } => format!(
                "parâmetros PAR inválidos para a usina hidrelétrica {hydro_id} no estágio \
                 {stage_id}: {}",
                self.invalid_par_parameters_reason(reason)
            ),
            StochasticError::InvalidCorrelation {
                profile_name,
                reason,
            } => format!(
                "perfil de correlação '{profile_name}' inválido: {}",
                self.invalid_correlation_reason(reason)
            ),
            StochasticError::InsufficientData { context } => {
                format!(
                    "dados insuficientes: {}",
                    self.insufficient_data_reason(context)
                )
            }
            StochasticError::UnsupportedNoiseMethod {
                method,
                stage_id,
                reason,
            } => format!(
                "método de ruído '{method}' não suportado no estágio {stage_id}: {}",
                self.unsupported_noise_method_reason(reason)
            ),
            StochasticError::DimensionExceedsCapacity {
                dim,
                max_dim,
                method,
            } => format!(
                "a dimensão de ruído {dim} excede a dimensão máxima suportada {max_dim} para \
                 {method}"
            ),
            StochasticError::MissingScenarioSource { scheme, reason } => {
                format!("origem de cenários ausente para o esquema '{scheme}': {reason}")
            }
        }
    }

    fn policy_load_error(&self, err: &FullFcfLoadError) -> String {
        match err {
            FullFcfLoadError::MissingPolicyDirectory { kind, path } => {
                let requirement = match kind {
                    FullFcfLoadKind::WarmStart => {
                        "Não é possível usar a partida a quente (warm-start) sem uma política \
                         anterior."
                    }
                    FullFcfLoadKind::Resume => "Não é possível retomar sem um checkpoint anterior.",
                    FullFcfLoadKind::SimulationOnly => {
                        "Não é possível executar o modo somente simulação sem uma política \
                         treinada."
                    }
                };
                format!(
                    "Diretório da política não encontrado: {}. {requirement}",
                    path.display()
                )
            }
            FullFcfLoadError::Read { source } => format!(
                "falha ao ler o checkpoint da política: {}",
                self.output_error(source)
            ),
            FullFcfLoadError::Refused(source)
            | FullFcfLoadError::FcfConstruction { source, .. } => self.sddp_error(source),
        }
    }

    fn checkpoint_write_prefix(&self, iteration: u64) -> String {
        format!("gravação do checkpoint na iteração {iteration}")
    }

    fn forward_pass_export_write_prefix(&self, iteration: u64) -> String {
        format!("gravação da exportação das simulações forward na iteração {iteration}")
    }

    fn lp_infeasible(&self, stage: usize, iteration: u64, scenario: usize) -> String {
        format!("PL inviável no estágio {stage}, iteração {iteration}, cenário {scenario}")
    }

    fn load_error(&self, err: &LoadError) -> String {
        match err {
            LoadError::IoError { path, source } => {
                format!("erro de E/S ao ler {}: {source}", path.display())
            }
            LoadError::ParseError { path, detail } => format!(
                "erro de análise sintática em {}: {}",
                path.display(),
                self.parse_detail(detail)
            ),
            LoadError::SchemaError {
                path,
                field,
                reason,
            } => format!(
                "erro de esquema em {}, campo {field}: {}",
                path.display(),
                self.schema_reason(reason)
            ),
            LoadError::ConstraintError { reason } => {
                format!("violação de restrição: {}", self.constraint_reason(reason))
            }
        }
    }

    fn output_error(&self, err: &OutputError) -> String {
        match err {
            OutputError::IoError { path, source } => {
                format!("erro de E/S ao acessar {}: {source}", path.display())
            }
            OutputError::SerializationError { entity, message } => {
                format!("erro de serialização da entidade {entity}: {message}")
            }
            OutputError::SchemaError {
                file,
                column,
                message,
            } => format!("erro de esquema em {file}, coluna {column}: {message}"),
            OutputError::ManifestError {
                manifest_type,
                message,
            } => format!("erro de manifesto para {manifest_type}: {message}"),
            OutputError::ForeignEntry { dir, entry } => format!(
                "gravação do checkpoint recusada: {}, encontrado em {}, não faz parte de um \
                 checkpoint (manifest.bin, metadata.json, cuts/, basis/, states/); mova-o para \
                 outro local ou grave o checkpoint em outro diretório",
                entry.display(),
                dir.display()
            ),
        }
    }

    fn validation_header(&self, errors: usize, warnings: usize, path: impl Display) -> String {
        let error_word = plural(errors, "erro", "erros");
        let warning_word = plural(warnings, "aviso", "avisos");
        format!("Validação: {errors} {error_word}, {warnings} {warning_word} em {path}")
    }

    fn validate_serialize_error(&self, err: impl Display) -> String {
        format!("falha ao serializar a saída do comando validate: {err}")
    }

    fn case_dir_not_found(&self, path: impl Display) -> String {
        format!("diretório do caso não encontrado: {path}")
    }

    fn schema_generation_failed(&self, err: impl Display) -> String {
        format!("falha ao gerar o esquema: {err}")
    }

    fn schema_serialization_error(&self, filename: impl Display, source: impl Display) -> String {
        format!("erro de serialização do esquema {filename}: {source}")
    }

    const INIT_TEMPLATE_ARG_MISSING: &'static str =
        "argumento do modelo de caso ausente apesar do contrato do clap";
    const INIT_DIRECTORY_ARG_MISSING: &'static str =
        "argumento do diretório ausente apesar do contrato do clap";

    fn init_unknown_template(&self, name: impl Display, available: impl Display) -> String {
        format!("modelo de caso '{name}' desconhecido. Modelos de caso disponíveis: {available}")
    }

    fn init_directory_not_empty(&self, path: impl Display) -> String {
        format!("o diretório '{path}' já existe e não está vazio")
    }

    fn init_directory_not_empty_context(&self, path: impl Display) -> String {
        format!("use --force para sobrescrever os arquivos existentes em '{path}'")
    }

    fn init_creating_directory(&self, path: impl Display) -> String {
        format!("criação do diretório '{path}'")
    }

    const ROOT_CONFIG_MISSING: &'static str =
        "root_config era None no processo (rank) 0 \u{2014} invariante interna violada";

    fn rank_panicked(&self, rank: usize) -> String {
        format!("processo (rank) {rank}: ocorreu um panic; abortando a execução MPI")
    }

    fn rank_prefix(&self, rank: usize) -> String {
        format!("processo (rank) {rank}:")
    }

    fn solver_stats_counter_overflow(&self, label: impl Display, value: u64) -> String {
        format!(
            "o contador de estatísticas do solver '{label}' = {value} \
             excede 2^53 (limite de precisão inteira de f64). O empacotamento do \
             allreduce(Sum) do MPI perderia precisão. \
             Reduza o número de iterações ou divida a execução."
        )
    }

    fn training_failed_trace(&self, iterations: u64, error: impl Display) -> String {
        let iteration_word = plural(iterations, "iteração", "iterações");
        format!("treinamento falhou após {iterations} {iteration_word}: {error}")
    }

    const BOUNDARY_POLICY_MISSING: &'static str = "o processo (rank) 0 não tem policy.boundary embora boundary_requirements indique presença \u{2014} invariante interna violada";

    fn boundary_reconciliation_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar a reconciliação da fronteira: {err}")
    }

    fn solver_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        format!("falha ao inicializar {solver}: {err}")
    }

    fn post_training_barrier_error(&self, err: impl Display) -> String {
        format!("erro na barreira pós-treinamento: {err}")
    }

    fn training_stats_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce das estatísticas do solver do treinamento: {err}")
    }

    fn signal_handler_registration_failed(&self, err: impl Display) -> String {
        format!("falha ao registrar o manipulador de sinais: {err}")
    }

    fn signal_reraise_failed(&self, signal: usize, err: impl Display) -> String {
        format!("falha ao reenviar o sinal {signal}: {err}")
    }

    fn post_write_reconcile_error(&self, err: impl Display) -> String {
        format!("erro de reconciliação pós-gravação: {err}")
    }

    const SIMULATION_DRAIN_PANICKED: &'static str =
        "a thread de gravação da simulação sofreu um panic";
    const SIMULATION_PEER_FAILED: &'static str =
        "outro processo (rank) falhou na simulação; falha em todos os processos em sincronia";
    const SIMULATION_PATH_CONTEXT: &'static str = "caminho da simulação";
    const SIMULATION_SOLVER_STATS_CONTEXT: &'static str = "estatísticas do solver da simulação";

    fn simulation_pool_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        format!("falha ao inicializar {solver} para o pool da simulação: {err}")
    }

    fn simulation_write_error(&self, err: impl Display) -> String {
        format!("erro de gravação da simulação: {err}")
    }

    fn simulation_reconcile_error(&self, err: impl Display) -> String {
        format!("erro de reconciliação do resultado da simulação: {err}")
    }

    fn post_simulation_barrier_error(&self, err: impl Display) -> String {
        format!("erro na barreira pós-simulação: {err}")
    }

    fn simulation_cost_aggregation_error(&self, err: impl Display) -> String {
        format!("erro de agregação de custos da simulação: {err}")
    }

    fn simulation_metadata_count_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce das contagens dos metadados da simulação: {err}")
    }

    fn simulation_metadata_time_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce dos tempos dos metadados da simulação: {err}")
    }

    fn length_exchange_error(&self, context: impl Display, err: impl Display) -> String {
        format!("erro na troca de comprimentos ({context}): {err}")
    }

    fn simulation_path_gather_error(&self, err: impl Display) -> String {
        format!("erro no gather do caminho da simulação: {err}")
    }

    fn simulation_solver_stats_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce das estatísticas do solver da simulação: {err}")
    }

    fn simulation_solver_stats_gather_error(&self, err: impl Display) -> String {
        format!("erro no gather das estatísticas do solver da simulação: {err}")
    }

    const CASE_DIR_DOES_NOT_EXIST: &'static str = "diretório do caso não existe";
    const RAYON_ZERO_THREADS: &'static str =
        "o rayon informou zero threads ativas \u{2014} estado inesperado";
    const RAYON_POOL_INIT_FAILED: &'static str =
        "falha ao inicializar o pool global de threads do rayon; usando o pool existente";
    const STOCHASTIC_CONTEXT_MISSING_ON_ROOT: &'static str =
        "contexto estocástico ausente no processo (rank) 0 após o carregamento bem-sucedido";
    const HYDRO_MODELS_MISSING_ON_ROOT: &'static str =
        "modelos de UHE ausentes no processo (rank) 0 após o carregamento bem-sucedido";
    const PRE_TRAINING_EXPORT_FAILED: &'static str = "a exportação pré-treinamento do processo (rank) 0 falhou; falha em todos os processos em sincronia";
    const ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN: &'static str =
        "o processo (rank) 0 resolveu um caminho de estimação, mas nenhuma origem de correlação";
    const RANK_CHECKED_ARTIFACTS: [&'static str; 8] = [
        "árvore de aberturas",
        "modelo PAR",
        "conjunto de modelos de UHE",
        "modelo de carga",
        "modelo de fonte não despachável",
        "biblioteca histórica de vazões de treinamento",
        "biblioteca histórica de vazões de simulação",
        "conjunto de modelos de PL dos estágios",
    ];

    fn non_root_hydro_preprocessing_error(&self, err: impl Display) -> String {
        format!("erro de pré-processamento dos modelos de UHE em processo (rank) não raiz: {err}")
    }

    fn rank_fingerprint_exchange_failed(&self, err: impl Display) -> String {
        format!(
            "falha na troca de impressões digitais (fingerprints) entre processos (ranks): {err}"
        )
    }

    fn rank_fingerprint_mismatch(&self, what: impl Display, min: u64, max: u64) -> String {
        format!(
            "o artefato '{what}' difere entre os processos (ranks MPI): impressões digitais \
             (fingerprints) de {min:#018x} a {max:#018x}; \
             todos os processos devem construir o mesmo artefato a partir das mesmas entradas"
        )
    }

    fn pre_training_export_reconcile_error(&self, err: impl Display) -> String {
        format!("erro de reconciliação da exportação pré-treinamento: {err}")
    }

    fn post_export_barrier_error(&self, err: impl Display) -> String {
        format!("erro na barreira pós-exportação: {err}")
    }

    fn hydro_model_summary_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar o resumo dos modelos de UHE: {err}")
    }

    fn provenance_report_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar o relatório de proveniência: {err}")
    }

    fn scaling_report_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar o relatório de escalonamento: {err}")
    }

    fn stochastic_export_failed(&self, msg: impl Display) -> String {
        format!("falha na exportação estocástica ({msg})")
    }

    const BROADCAST_ROOT_FAILED: &'static str =
        "o processo (rank) 0 sinalizou falha na difusão (broadcast): comprimento 0";
    const BROADCAST_ROOT_VALUE_LOST: &'static str =
        "broadcast_value: o valor do processo (rank) raiz desapareceu após a serialização";

    fn broadcast_serialization_error(&self, err: impl Display) -> String {
        format!("erro de serialização: {err}")
    }

    fn broadcast_length_error(&self, err: impl Display) -> String {
        format!("erro de difusão (broadcast) do comprimento: {err}")
    }

    fn broadcast_length_conversion_error(&self, err: impl Display) -> String {
        format!("erro de difusão (broadcast) na conversão do comprimento: {err}")
    }

    fn broadcast_data_error(&self, err: impl Display) -> String {
        format!("erro de difusão (broadcast) dos dados: {err}")
    }

    fn broadcast_deserialization_error(&self, err: impl Display) -> String {
        format!("erro de desserialização: {err}")
    }

    const PARSE_TIP_LABEL: &'static str = "dica:";

    fn parse_invalid_value(&self, value: impl Display, arg: impl Display) -> String {
        format!("valor {value} inválido para {arg}")
    }

    fn parse_missing_value(&self, arg: impl Display) -> String {
        format!("é necessário um valor para {arg}, mas nenhum foi informado")
    }

    fn parse_value_validation(
        &self,
        value: impl Display,
        arg: impl Display,
        detail: impl Display,
    ) -> String {
        format!("valor {value} inválido para {arg}: {detail}")
    }

    fn parse_possible_values(&self, list: impl Display) -> String {
        format!("[valores possíveis: {list}]")
    }

    fn parse_similar_values(&self, count: usize, list: impl Display) -> String {
        let text = plural(
            count,
            "existe um valor semelhante",
            "existem alguns valores semelhantes",
        );
        format!("{text}: {list}")
    }

    fn parse_try_help(&self, flag: impl Display) -> String {
        format!("Para mais informações, tente {flag}.")
    }

    const PARSE_MISSING_REQUIRED: &'static str =
        "os seguintes argumentos obrigatórios não foram informados:";

    fn parse_unknown_argument(&self, arg: impl Display) -> String {
        format!("argumento {arg} inesperado")
    }

    fn parse_unknown_subcommand(&self, name: impl Display) -> String {
        format!("subcomando {name} não reconhecido")
    }

    fn parse_argument_conflict(&self, arg: impl Display, prior: impl Display) -> String {
        format!("o argumento {arg} não pode ser usado com {prior}")
    }

    fn parse_argument_repeated(&self, arg: impl Display) -> String {
        format!("o argumento {arg} não pode ser usado mais de uma vez")
    }

    fn parse_similar_arguments(&self, count: usize, list: impl Display) -> String {
        let text = plural(
            count,
            "existe um argumento semelhante",
            "existem alguns argumentos semelhantes",
        );
        format!("{text}: {list}")
    }

    fn parse_similar_subcommands(&self, count: usize, list: impl Display) -> String {
        let text = plural(
            count,
            "existe um subcomando semelhante",
            "existem alguns subcomandos semelhantes",
        );
        format!("{text}: {list}")
    }

    fn parse_trailing_value_tip(&self, arg: impl Display, suggestion: impl Display) -> String {
        format!("para passar {arg} como valor, use {suggestion}")
    }

    fn parse_integer_error(&self, err: &std::num::ParseIntError) -> String {
        match err.kind() {
            IntErrorKind::Empty => "o valor está vazio".to_string(),
            IntErrorKind::InvalidDigit => "não é um número inteiro".to_string(),
            IntErrorKind::PosOverflow => "número grande demais".to_string(),
            IntErrorKind::NegOverflow => "número pequeno demais".to_string(),
            _ => err.to_string(),
        }
    }

    fn parse_out_of_range(&self, value: i64, min: i64, max: i64) -> String {
        if value < min {
            format!("{value} é menor que o mínimo, {min}")
        } else {
            format!("{value} é maior que o máximo, {max}")
        }
    }

    fn parse_subcommand_argument_tip(&self, usage: impl Display) -> String {
        format!("use {usage}")
    }

    fn parse_double_dash_tip(&self, subcommand: impl Display, dashes: impl Display) -> String {
        format!("o subcomando {subcommand} existe; para usá-lo, remova o {dashes} antes dele")
    }

    fn parse_missing_subcommand(&self, name: impl Display) -> String {
        format!("{name} requer um subcomando, mas nenhum foi informado")
    }

    fn parse_subcommand_values(&self, list: impl Display) -> String {
        format!("[subcomandos: {list}]")
    }

    fn parse_unexpected_value(&self, value: impl Display, arg: impl Display) -> String {
        format!("valor {value} inesperado para {arg}; nenhum outro era esperado")
    }

    fn parse_argument_conflicts(&self, arg: impl Display) -> String {
        format!("o argumento {arg} não pode ser usado com:")
    }

    const PARSE_INVALID_UTF8: &'static str =
        "foi detectado UTF-8 inválido em um ou mais argumentos";
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
impl PtBr {
    fn generic_constraint_location(location: &str) -> &str {
        match location {
            "the lower bound" => "o limite inferior",
            "the upper bound" => "o limite superior",
            "the active_when condition" => "a condição active_when",
            other => other,
        }
    }

    fn policy_writer(software: Option<&str>, version: &str) -> String {
        match (software.filter(|name| !name.is_empty()), version) {
            (Some(name), "") => format!("{name}, que não registrou versão"),
            (Some(name), version) => format!("{name} {version}"),
            (None, "") => "um software que não registrou nome nem versão".to_string(),
            (None, version) => {
                format!("um software que não registrou nome, versão {version}")
            }
        }
    }

    fn structural(d: &StructuralDiagnostic) -> String {
        match d {
            StructuralDiagnostic::RemovedFilePresent { file } => {
                let path = file.path();
                match file {
                    RemovedInput::ExchangeFactors => format!(
                        "{path} não é mais lido; a capacidade da linha por patamar agora é declarada \
                         em MW absolutos em constraints/line_bounds.parquet, por meio de linhas \
                         direct_mw / reverse_mw que trazem um block_id (use base_capacity * factor \
                         para cada patamar). Remova o arquivo."
                    ),
                    RemovedInput::ScalarParametersJson => format!(
                        "{path} não é mais lido; os parâmetros escalares agora são lidos de \
                         constraints/generic_parameters.json, junto das restrições que os \
                         referenciam por @name. Mova o arquivo (o conteúdo não muda)."
                    ),
                }
            }
            StructuralDiagnostic::RequiredFileMissing { file } => {
                format!("arquivo obrigatório '{file}' não encontrado no diretório do caso")
            }
            StructuralDiagnostic::BoundaryFileMissing => "arquivo obrigatório \
                 'boundary_conditions.json' (ou o 'initial_conditions.json' obsoleto) não \
                 encontrado no diretório do caso"
                .to_owned(),
            StructuralDiagnostic::BoundaryFileSetsMixed {
                initial_conditions,
                post_study,
            } => {
                let legacy_present: Vec<&str> = [
                    (*initial_conditions, "'initial_conditions.json'"),
                    (*post_study, "'post_study_stages.json'"),
                ]
                .into_iter()
                .filter_map(|(present, name)| present.then_some(name))
                .collect();
                let legacy_word = plural(
                    legacy_present.len(),
                    "o arquivo obsoleto",
                    "os arquivos obsoletos",
                );
                format!(
                    "'boundary_conditions.json' está presente junto com {legacy_word} {}; \
                     mantenha um só conjunto: 'boundary_conditions.json', ou o \
                     'initial_conditions.json' obsoleto com um 'post_study_stages.json' opcional",
                    legacy_present.join(" e ")
                )
            }
            StructuralDiagnostic::LegacyBoundaryFileSet { post_study } => {
                let (legacy_files, replaces) = if *post_study {
                    (
                        "dos arquivos obsoletos 'initial_conditions.json' e 'post_study_stages.json'",
                        "os substitui",
                    )
                } else {
                    (
                        "do arquivo obsoleto 'initial_conditions.json'",
                        "o substitui",
                    )
                };
                format!(
                    "o caso lê suas condições de contorno {legacy_files}; \
                     'boundary_conditions.json' {replaces}: mova os valores iniciais e \
                     pós-estudo de cada usina para ele e qualquer calendário pós-estudo para \
                     `post_study_thermal_stages` ou `post_study_water_stages` em 'stages.json'"
                )
            }
        }
    }

    fn schema(&self, d: &SchemaDiagnostic) -> String {
        match d {
            SchemaDiagnostic::FileUnreadable { os_message } => {
                format!("erro de E/S ao ler o arquivo: {os_message}")
            }
            SchemaDiagnostic::FileUnparsable { detail } => {
                format!("erro de análise sintática: {}", self.parse_detail(detail))
            }
            SchemaDiagnostic::FileNonconforming { field, reason } => {
                format!("campo {field}: {}", self.schema_reason(reason))
            }
            SchemaDiagnostic::FileConstraintViolated { detail } => detail.clone(),
        }
    }

    fn dimensional(d: &DimensionalDiagnostic) -> String {
        match d {
            DimensionalDiagnostic::InflowStatsMissing { hydro, stage_id } => {
                format!(
                    "{hydro} sem estatísticas sazonais de afluência para o estágio {stage_id}",
                    hydro = cite(hydro)
                )
            }
            DimensionalDiagnostic::LoadStatsMissing { bus, stage_id } => {
                format!(
                    "{bus} sem estatísticas sazonais de carga para o estágio {stage_id}",
                    bus = cite(bus)
                )
            }
            DimensionalDiagnostic::CorrelationRowCountMismatch {
                group,
                profile,
                rows,
                entities,
            } => {
                let row_word = plural(*rows, "linha", "linhas");
                let entity_word = plural(*entities, "entidade", "entidades");
                format!(
                    "Grupo de correlação '{group}' no perfil '{profile}': a matriz tem {rows} \
                     {row_word}, mas o grupo tem {entities} {entity_word}"
                )
            }
            DimensionalDiagnostic::CorrelationRowLengthMismatch {
                group,
                profile,
                row,
                columns,
                entities,
            } => {
                let column_word = plural(*columns, "coluna", "colunas");
                let entity_word = plural(*entities, "entidade", "entidades");
                format!(
                    "Grupo de correlação '{group}' no perfil '{profile}': a linha {row} da matriz \
                     tem {columns} {column_word}, mas o grupo tem {entities} {entity_word}"
                )
            }
            DimensionalDiagnostic::CorrelationProfileUnknown { profile } => format!(
                "O cronograma de correlação referencia o perfil '{profile}', que não existe em \
                 profiles"
            ),
            DimensionalDiagnostic::FphaHyperplanesMissing { hydro } => {
                format!(
                    "{hydro} tem o modelo FPHA configurado, mas não tem hiperplanos da FPHA",
                    hydro = cite(hydro)
                )
            }
            DimensionalDiagnostic::GeometryRowsMissing { hydro } => format!(
                "{hydro} usa o modelo de produção fpha, mas não tem linhas de geometria \
                 do reservatório (exige-se no mínimo 1)",
                hydro = cite(hydro)
            ),
        }
    }

    fn productivity_resolution(d: &ProductivityResolutionDiagnostic) -> String {
        match d {
            ProductivityResolutionDiagnostic::SuppliedTwice {
                hydro,
                stage_id,
                parquet_value,
                json_value,
            } => format!(
                "conflito para a {hydro} em stage_id={stage_id}: o valor \
                 {parquet_value} de system/hydro_energy_productivity.parquet conflita com o \
                 valor {json_value} de system/hydro_production_models.json; forneça o valor em \
                 apenas uma das fontes",
                hydro = cite(hydro)
            ),
            ProductivityResolutionDiagnostic::NotSupplied { hydro, stage_id } => format!(
                "nenhum valor de productivity_mw_per_m3s disponível para a {hydro} em \
                 stage_id={stage_id}: não informado em system/hydro_production_models.json e \
                 ausente de system/hydro_energy_productivity.parquet",
                hydro = cite(hydro)
            ),
        }
    }

    fn scalar_parameters(d: &ScalarParametersDiagnostic) -> String {
        match d {
            ScalarParametersDiagnostic::UndeclaredHydro {
                parameter,
                hydro_id,
            } => format!(
                "o parâmetro '{parameter}' referencia o id de usina hidrelétrica {hydro_id}, que \
                 não existe"
            ),
            ScalarParametersDiagnostic::StageCountMismatch {
                parameter,
                actual,
                expected,
            } => {
                let value_word = plural(*actual, "valor", "valores");
                format!(
                    "o parâmetro '{parameter}' tem {actual} {value_word}, mas o esperado é \
                     {expected} (n_stages)"
                )
            }
            ScalarParametersDiagnostic::DuplicateId { id, name } => {
                format!("id de parâmetro duplicado {id} (nome: '{name}')")
            }
            ScalarParametersDiagnostic::DuplicateName { name } => {
                format!("nome de parâmetro duplicado '{name}'")
            }
        }
    }

    fn referential(d: &ReferentialDiagnostic) -> String {
        match d {
            ReferentialDiagnostic::UndeclaredEntity {
                location,
                target_entity,
                id,
                field,
            } => format!(
                "{} referencia, pelo campo '{field}', {} {id}, que não existe",
                entity_locator(location),
                entity_type_reference(target_entity)
            ),
            ReferentialDiagnostic::UnknownCorrelationEntityType { entity_type } => format!(
                "entity_type '{entity_type}' desconhecido; os tipos válidos são: inflow, load, ncs"
            ),
            ReferentialDiagnostic::UndeclaredUnitGroup {
                row,
                unit_group_id,
                hydro,
            } => format!(
                "HydroUnitGroupBoundsRow[{row}] referencia, pelo campo 'hydro_unit_group_id', o \
                 grupo de unidades geradoras {unit_group_id}, que não existe na {hydro}; \
                 os ids de grupo de unidades geradoras são únicos dentro de uma usina, não \
                 globalmente",
                hydro = cite(hydro)
            ),
            ReferentialDiagnostic::GenericBoundsWithoutEndpoint { row, constraint_id } => format!(
                "GenericConstraintBoundsRow[{row}] na restrição {constraint_id} não tem \
                 bound_lower nem bound_upper: é necessário ao menos um extremo"
            ),
            ReferentialDiagnostic::GenericBoundsInverted {
                row,
                constraint_id,
                bound_upper,
                bound_lower,
            } => format!(
                "GenericConstraintBoundsRow[{row}] na restrição {constraint_id} tem \
                 bound_upper={bound_upper} menor que bound_lower={bound_lower}: um intervalo \
                 invertido não é permitido"
            ),
            ReferentialDiagnostic::GenericBoundReferenceWithoutRows { constraint_id } => format!(
                "restrição genérica {constraint_id} declara uma referência de limite, mas não tem \
                 linhas de ativação em generic_constraint_bounds.parquet: a referência não se \
                 aplicaria a nada"
            ),
            ReferentialDiagnostic::NcsBoundsInvalidStage { row, stage_id } => format!(
                "NcsBoundsRow[{row}] tem stage_id {stage_id} inválido (não é um estágio válido do \
                 estudo)"
            ),
            ReferentialDiagnostic::NcsFactorInvalidStage { row, stage_id } => format!(
                "NcsFactorEntry[{row}] tem stage_id {stage_id} inválido (não é um estágio válido \
                 do estudo)"
            ),
            ReferentialDiagnostic::UndeclaredTermEntity {
                location,
                entity,
                id,
            } => format!(
                "{} referencia {} {id}, que não existe",
                entity_locator(location),
                entity_type_reference(entity)
            ),
            ReferentialDiagnostic::BusWithoutUnitGroup {
                constraint_id,
                term_index,
                bus,
                hydro,
            } => format!(
                "{} referencia, pelo campo 'bus_id', o {bus}, no qual a {hydro} não tem grupo de \
                 unidades geradoras; um seletor de barramento indica um dos lados de uma usina \
                 dividida entre barramentos, e não qualquer barramento do sistema",
                entity_locator(&EntityLocator::ConstraintTerm {
                    constraint_id: *constraint_id,
                    term_index: *term_index,
                }),
                bus = cite(bus),
                hydro = cite(hydro)
            ),
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id,
                term_index,
                contract_id,
            } => format!(
                "{} referencia o contrato de energia {contract_id}, que é uma entidade fictícia \
                 (stub) sem efeito no PL",
                entity_locator(&EntityLocator::ConstraintTerm {
                    constraint_id: *constraint_id,
                    term_index: *term_index,
                })
            ),
        }
    }

    fn initial_storage_label(legacy_format: bool, seed: f64) -> String {
        if legacy_format {
            format!("armazenamento inicial ({seed})")
        } else {
            format!("armazenamento inicial (storage_hm3 = {seed})")
        }
    }

    fn filling_seed_label(legacy_format: bool, seed: f64) -> String {
        if legacy_format {
            format!("valor inicial de filling_storage ({seed})")
        } else {
            format!("valor inicial de storage_hm3 em boundary_conditions.json ({seed})")
        }
    }

    fn stage_label(stage_id: Option<i32>) -> String {
        stage_id.map_or_else(|| "todos".to_owned(), |s| s.to_string())
    }

    fn unit_groups_word(count: usize) -> &'static str {
        plural(
            count,
            "grupo de unidades geradoras",
            "grupos de unidades geradoras",
        )
    }

    // RATIONALE: one arm per hydro diagnostic variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn hydro(d: &HydroDiagnostic) -> String {
        match d {
            HydroDiagnostic::CascadeCycle { hydros } => format!(
                "a cascata de usinas hidrelétricas contém um ciclo envolvendo: [{}]",
                cite_all(hydros)
            ),
            HydroDiagnostic::StorageBoundsInverted {
                hydro,
                min_storage_hm3,
                max_storage_hm3,
            } => format!(
                "{hydro}: min_storage_hm3 ({min_storage_hm3}) > max_storage_hm3 \
                 ({max_storage_hm3}); os limites de armazenamento são inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::TurbinedBoundsInverted {
                hydro,
                min_turbined_m3s,
                max_turbined_m3s,
            } => format!(
                "{hydro}: min_turbined_m3s ({min_turbined_m3s}) > max_turbined_m3s \
                 ({max_turbined_m3s}); os limites de vazão turbinada são inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::OutflowBoundsInverted {
                hydro,
                min_outflow_m3s,
                max_outflow_m3s,
            } => format!(
                "{hydro}: min_outflow_m3s ({min_outflow_m3s}) > max_outflow_m3s \
                 ({max_outflow_m3s}); os limites de vazão defluente são inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::SpillageBoundsInverted {
                hydro,
                min_spillage_m3s,
                max_spillage_m3s,
            } => format!(
                "{hydro}: min_spillage_m3s ({min_spillage_m3s}) > max_spillage_m3s \
                 ({max_spillage_m3s}); os limites de vertimento são inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::GenerationBoundsInverted {
                hydro,
                min_generation_mw,
                max_generation_mw,
            } => format!(
                "{hydro}: min_generation_mw ({min_generation_mw}) > max_generation_mw \
                 ({max_generation_mw}); os limites de geração são inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::StageStorageBoundsInverted { pairs } => {
                let pair_word = plural(pairs.len(), "par", "pares");
                format!(
                    "min_storage_hm3 excede max_storage_hm3 em {} {pair_word} (UHE, estágio), de \
                     modo que nenhum armazenamento satisfaz esses estágios: {}",
                    pairs.len(),
                    pairs
                        .iter()
                        .map(|(hydro, stage_id, floor, ceiling)| {
                            format!(
                                "{hydro} no estágio {stage_id} ({floor} > {ceiling})",
                                hydro = cite(hydro)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
            HydroDiagnostic::DiversionWithoutChannel {
                hydro,
                stage_id,
                block_id,
                field,
                value,
            } => {
                let block = block_id.map_or(String::new(), |b| format!(" block_id={b}"));
                format!(
                    "{hydro}: a linha de hydro_bounds em stage_id={stage_id}{block} \
                     define {field}={value}, mas a usina hidrelétrica não declara canal de \
                     desvio; sem canal, a coluna de desvio é [0, 0]",
                    hydro = cite(hydro)
                )
            }
            HydroDiagnostic::EntryNotBeforeExit {
                entity,
                entry_stage_id,
                exit_stage_id,
            } => format!(
                "{entity}: entry_stage_id ({entry_stage_id}) >= exit_stage_id \
                 ({exit_stage_id}); a entrada deve preceder a saída",
                entity = entity_locator(entity)
            ),
            HydroDiagnostic::FillingStartStageUnknown {
                hydro,
                start_stage_id,
            } => format!(
                "{hydro}: filling.start_stage_id ({start_stage_id}) não é um id de \
                 estágio válido do estudo",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FillingWithoutEntry { hydro } => format!(
                "{hydro}: filling está definido, mas entry_stage_id está ausente; uma \
                 configuração de filling exige um entry_stage_id como destino do enchimento (um \
                 entry_stage_id sozinho, sem filling, é uma janela de entrada em operação válida, \
                 sem fase de enchimento)",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FillingStartNotBeforeEntry {
                hydro,
                start_stage_id,
                entry_stage_id,
            } => format!(
                "{hydro}: filling.start_stage_id ({start_stage_id}) deve ser menor que \
                 entry_stage_id ({entry_stage_id}); a fase de enchimento deve preceder a operação",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FillingSeedNotBelowDeadVolume {
                hydro,
                legacy_format,
                seed,
                min_storage_hm3,
            } => format!(
                "{hydro}: {} deve estar em [0, min_storage_hm3) = [0, {min_storage_hm3}); \
                 o valor inicial deve ser estritamente menor que o volume morto",
                Self::filling_seed_label(*legacy_format, *seed),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FillingHydroHasExit {
                hydro,
                exit_stage_id,
            } => format!(
                "{hydro}: exit_stage_id ({exit_stage_id}) está definido em uma usina \
                 hidrelétrica com fase de enchimento; uma usina com fase de enchimento só tem \
                 entrada, e a saída é mal posta para um reservatório que carrega estado",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FillingSeedNotEmpty {
                hydro,
                legacy_format,
                seed,
                start_stage_id,
            } => format!(
                "{hydro}: {} deve ser 0 (reservatório vazio) quando start_stage_id \
                 ({start_stage_id}) > 0; uma fase PreFilling mantém o armazenamento fixo no \
                 valor inicial antes de a barragem existir",
                Self::filling_seed_label(*legacy_format, *seed),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::InitialStorageOutOfRange {
                hydro,
                legacy_format,
                seed,
                min_storage_hm3,
                max_storage_hm3,
            } => format!(
                "{hydro}: {} deve estar em [min_storage_hm3, max_storage_hm3] = \
                 [{min_storage_hm3}, {max_storage_hm3}]",
                Self::initial_storage_label(*legacy_format, *seed),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FillingHydroSeedInStorage { hydro } => format!(
                "{hydro}: tem uma configuração de filling, então seu armazenamento \
                 inicial pertence a filling_storage, não a storage",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::NonFillingHydroSeedInFillingStorage { hydro } => format!(
                "{hydro}: não tem configuração de filling, então seu armazenamento \
                 inicial pertence a storage, não a filling_storage",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::InitialStorageBelowFirstStageMinimum {
                hydro,
                legacy_format,
                seed,
                min_storage_hm3,
                stage_id,
            } => format!(
                "{hydro}: {} está abaixo do armazenamento mínimo ({min_storage_hm3}) ao \
                 fim do estágio {stage_id}, seu primeiro estágio em operação; esse estágio deve \
                 atingi-lo com a própria afluência",
                Self::initial_storage_label(*legacy_format, *seed),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::InitialStorageAboveFirstStageMaximum {
                hydro,
                legacy_format,
                seed,
                max_storage_hm3,
                stage_id,
            } => format!(
                "{hydro}: {} está acima do armazenamento máximo ({max_storage_hm3}) ao \
                 fim do estágio {stage_id}, seu primeiro estágio em operação; esse estágio deve \
                 liberar o excedente",
                Self::initial_storage_label(*legacy_format, *seed),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::HardStorageFloorRises { rises } => {
                let pair_word = plural(rises.len(), "par", "pares");
                format!(
                    "O armazenamento mínimo sobe acima do piso do estágio anterior em {} \
                     {pair_word} (UHE, estágio), de modo que um estágio cuja afluência não \
                     consiga cobrir a elevação é inviável: {}",
                    rises.len(),
                    rises
                        .iter()
                        .map(|(hydro, stage_id, floor, incoming)| {
                            format!(
                                "{hydro} no estágio {stage_id} ({floor} > {incoming})",
                                hydro = cite(hydro)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
            HydroDiagnostic::PrefillingMinOutflowIgnored { ignored } => {
                let pair_word = plural(ignored.len(), "par", "pares");
                format!(
                    "Uma vazão defluente mínima não tem efeito antes de uma usina hidrelétrica \
                     entrar em operação ou iniciar o enchimento, ou depois de ela sair de \
                     operação, em {} {pair_word} (UHE, estágio): {}",
                    ignored.len(),
                    ignored
                        .iter()
                        .map(|(hydro, stage_id, min_outflow)| {
                            format!(
                                "{hydro} no estágio {stage_id} ({min_outflow})",
                                hydro = cite(hydro)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
            HydroDiagnostic::GeometryVolumeNotIncreasing {
                hydro,
                previous_volume_hm3,
                volume_hm3,
            } => format!(
                "{hydro}: os valores de volume_hm3 não são estritamente crescentes \
                 ({previous_volume_hm3} e depois {volume_hm3}); a curva de geometria deve ter \
                 volume estritamente crescente",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::GeometryHeightDecreasing {
                hydro,
                previous_height_m,
                height_m,
            } => format!(
                "{hydro}: os valores de height_m decrescem ({previous_height_m} e depois \
                 {height_m}); a curva de geometria deve ter altura não decrescente com o volume",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::GeometryAreaDecreasing {
                hydro,
                previous_area_km2,
                area_km2,
            } => format!(
                "{hydro}: os valores de area_km2 decrescem ({previous_area_km2} e depois \
                 {area_km2}); a curva de geometria deve ter área não decrescente com o volume",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::EvaporationWithoutGeometry { hydro } => format!(
                "{hydro} tem evaporation_coefficients_mm, mas não tem dados de geometria em \
                 hydro_geometry.parquet; a linearização da evaporação exige dados da curva \
                 área-volume",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FphaGeometryDoesNotCoverStorage {
                hydro,
                geometry_min_hm3,
                geometry_max_hm3,
                min_storage_hm3,
                max_storage_hm3,
            } => format!(
                "{hydro}: o intervalo de volume de hydro_geometry.parquet [{geometry_min_hm3}, \
                 {geometry_max_hm3}] hm³ não cobre seu intervalo de armazenamento \
                 [{min_storage_hm3}, {max_storage_hm3}] hm³, no qual seus planos da FPHA \
                 calculados são ajustados; estenda a geometria para cobri-lo",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FphaVolumeCoefficientNegative {
                hydro,
                stage_id,
                plane_id,
                gamma_v,
            } => format!(
                "{hydro} (estágio={}, plano={plane_id}): gamma_v ({gamma_v}) deve ser \
                 não negativo (>= 0); a potência não deve diminuir com o volume/a queda (zero é \
                 válido para usinas de queda constante)",
                Self::stage_label(*stage_id),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FphaSpillageCoefficientPositive {
                hydro,
                stage_id,
                plane_id,
                gamma_s,
            } => format!(
                "{hydro} (estágio={}, plano={plane_id}): gamma_s ({gamma_s}) deve ser \
                 não positivo (<= 0); a potência não deve aumentar com o vertimento",
                Self::stage_label(*stage_id),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::FphaStageWithoutPlanes { hydro, stage_id } => format!(
                "{hydro} (estágio={}): nenhum plano da FPHA definido; é necessário pelo menos \
                 1 plano",
                Self::stage_label(*stage_id),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::TailraceFlowNoEffect { hydro } => format!(
                "{hydro}: tailrace_flow não tem efeito porque a usina hidrelétrica não usa a FPHA \
                 em nenhum estágio do estudo; selecione a FPHA em \
                 extensions/production_models.json ou remova tailrace_flow",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupDuplicateId {
                hydro,
                unit_group_id,
            } => format!(
                "{hydro}: o id de grupo de unidades geradoras {unit_group_id} é \
                 declarado mais de uma vez; os ids de grupo de unidades geradoras devem ser \
                 únicos dentro de uma usina",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupTurbinedBoundsInverted {
                hydro,
                unit_group_id,
                min_turbined_m3s,
                max_turbined_m3s,
            } => format!(
                "grupo de unidades geradoras {unit_group_id} da {hydro}: \
                 min_turbined_m3s ({min_turbined_m3s}) > max_turbined_m3s ({max_turbined_m3s}); \
                 os limites de vazão turbinada do grupo de unidades geradoras são inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupGenerationBoundsInverted {
                hydro,
                unit_group_id,
                min_generation_mw,
                max_generation_mw,
            } => format!(
                "grupo de unidades geradoras {unit_group_id} da {hydro}: \
                 min_generation_mw ({min_generation_mw}) > max_generation_mw \
                 ({max_generation_mw}); os limites de geração do grupo de unidades geradoras são \
                 inconsistentes",
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupTurbinedMaximaExceedPlant {
                hydro,
                unit_group_sum_m3s,
                unit_group_count,
                plant_max_turbined_m3s,
            } => format!(
                "{hydro}: a soma de max_turbined_m3s de {unit_group_count} {} é \
                 {unit_group_sum_m3s}, excedendo o max_turbined_m3s da própria usina \
                 ({plant_max_turbined_m3s}); o valor da usina é o envelope, então declarar \
                 grupos de unidades geradoras não pode aumentar a capacidade de uma usina",
                Self::unit_groups_word(*unit_group_count),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupGenerationMaximaExceedPlant {
                hydro,
                unit_group_sum_mw,
                unit_group_count,
                plant_max_generation_mw,
            } => format!(
                "{hydro}: a soma de max_generation_mw de {unit_group_count} {} é \
                 {unit_group_sum_mw}, excedendo o max_generation_mw da própria usina \
                 ({plant_max_generation_mw}); o valor da usina é o envelope, então declarar \
                 grupos de unidades geradoras não pode aumentar a capacidade de uma usina",
                Self::unit_groups_word(*unit_group_count),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupTurbinedMinimaBelowPlant {
                hydro,
                unit_group_sum_m3s,
                unit_group_count,
                plant_min_turbined_m3s,
            } => format!(
                "{hydro}: a soma de min_turbined_m3s de {unit_group_count} {} é \
                 {unit_group_sum_m3s}, abaixo do min_turbined_m3s da própria usina \
                 ({plant_min_turbined_m3s}); o mínimo declarado da usina é um piso que seus \
                 grupos de unidades geradoras devem conseguir cobrir",
                Self::unit_groups_word(*unit_group_count),
                hydro = cite(hydro)
            ),
            HydroDiagnostic::UnitGroupGenerationMinimaBelowPlant {
                hydro,
                unit_group_sum_mw,
                unit_group_count,
                plant_min_generation_mw,
            } => format!(
                "{hydro}: a soma de min_generation_mw de {unit_group_count} {} é \
                 {unit_group_sum_mw}, abaixo do min_generation_mw da própria usina \
                 ({plant_min_generation_mw}); o mínimo declarado da usina é um piso que seus \
                 grupos de unidades geradoras devem conseguir cobrir",
                Self::unit_groups_word(*unit_group_count),
                hydro = cite(hydro)
            ),
        }
    }

    // RATIONALE: one arm per stages diagnostic variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn stages(d: &StagesDiagnostic) -> String {
        match d {
            StagesDiagnostic::TransitionSourceNotAStage { source_id } => format!(
                "source_id {source_id} da transição não se refere a um id de estágio válido"
            ),
            StagesDiagnostic::TransitionTargetNotAStage { target_id } => format!(
                "target_id {target_id} da transição não se refere a um id de estágio válido"
            ),
            StagesDiagnostic::TransitionProbabilitySum {
                source_id,
                total,
                tolerance,
            } => format!(
                "as probabilidades das transições de saída do estágio {source_id} somam \
                 {total:.8} (esperado 1.0 ±{tolerance}); a probabilidade deve somar 1.0"
            ),
            StagesDiagnostic::CyclicGraphDiscountRate {
                annual_discount_rate,
            } => format!(
                "um grafo da política cíclico exige annual_discount_rate > 0.0 para a \
                 convergência, mas o valor recebido é {annual_discount_rate}"
            ),
            StagesDiagnostic::InflowLagsDisabledUnderArModel { ar_order } => format!(
                "as defasagens de afluência estão desativadas em todos os estágios do estudo \
                 (state_variables.inflow_lags = false) apesar de um modelo de afluência PAR(p>0) \
                 (ordem do modelo AR {ar_order}), de modo que as dimensões de defasagem de \
                 afluência são omitidas do estado de cada estágio. Esta é uma configuração \
                 válida para a interoperabilidade com solvers externos; fora desse caso, \
                 provavelmente é um erro de configuração"
            ),
            StagesDiagnostic::NodeStageNotDeclared {
                node_id,
                stage_id,
                study_stage_ids,
            } => format!(
                "o nó {node_id} referencia o stage_id {stage_id}, que não é um estágio \
                 declarado do estudo; ids declarados de estágio do estudo: {study_stage_ids:?}"
            ),
            StagesDiagnostic::NodeIdDuplicate { node_id } => {
                format!("o id de nó {node_id} do grafo da política está duplicado")
            }
            StagesDiagnostic::TransitionSourceNotANode { source_id } => {
                format!("source_id {source_id} da transição não se refere a um nó declarado")
            }
            StagesDiagnostic::TransitionTargetNotANode { target_id } => {
                format!("target_id {target_id} da transição não se refere a um nó declarado")
            }
            StagesDiagnostic::NodeScenarioIdMissing { node_id, stage_id } => format!(
                "o nó {node_id} no estágio {stage_id} tem uma classe externa que ocupa slot, \
                 mas não tem scenario_id; scenario_id é obrigatório nesse estágio"
            ),
            StagesDiagnostic::NodeScenarioIdUnexpected {
                node_id,
                stage_id,
                scenario_id,
            } => format!(
                "o nó {node_id} no estágio {stage_id} declara scenario_id {scenario_id}, mas \
                 seu estágio não tem classe externa que ocupe slot; scenario_id não tem \
                 sentido nesse estágio"
            ),
            StagesDiagnostic::NodeScenarioIdOutOfRange {
                node_id,
                scenario_id,
                class_name,
                stage_id,
                scenario_count,
            } => format!(
                "scenario_id {scenario_id} do nó {node_id} está fora do intervalo para a \
                 classe externa '{class_name}' no estágio {stage_id}: deve estar em \
                 [0, {scenario_count})"
            ),
            StagesDiagnostic::StageWithoutNode { stage_id } => format!(
                "o estágio do estudo {stage_id} não tem nó no grafo da política; todo estágio \
                 deve ter pelo menos um nó"
            ),
            StagesDiagnostic::EdgeSkipsStage {
                source_id,
                source_stage_id,
                target_id,
                target_stage_id,
            } => format!(
                "a transição do nó {source_id} (estágio {source_stage_id}) para o nó \
                 {target_id} (estágio {target_stage_id}) não avança exatamente um estágio; \
                 toda aresta deve ir de t -> t+1"
            ),
            StagesDiagnostic::NodeGraphCycle => "os nós do grafo da política contêm um ciclo; \
                 o grafo de nós deve ser acíclico"
                .to_owned(),
            StagesDiagnostic::NodeUnreachable { node_id, stage_id } => format!(
                "o nó {node_id} (estágio {stage_id}) não é alcançável a partir do estágio raiz"
            ),
            StagesDiagnostic::NodeMidHorizonLeaf { node_id, stage_id } => format!(
                "o nó {node_id} no estágio {stage_id} não tem sucessores, mas não está no \
                 estágio final (folha no meio do horizonte); um nó sem sucessores deve ser \
                 terminal"
            ),
            StagesDiagnostic::RecombinableSubtrees { stage_id } => format!(
                "o estágio {stage_id} tem vários nós com subárvores estruturalmente idênticas \
                 (mesma forma e mesmos ponteiros de realização); sem recombinação, isso treina \
                 cadeias independentes com menos cortes em cada uma"
            ),
            StagesDiagnostic::NumOpeningsMissing { stage_id } => format!(
                "o estágio {stage_id} tem aberturas geradas, mas não declara num_openings; \
                 num_openings é obrigatório nesse estágio"
            ),
            StagesDiagnostic::NumOpeningsUnexpected { stage_id } => format!(
                "o estágio {stage_id} tem apenas aberturas externas, mas declara num_openings; \
                 num_openings não tem sentido nesse estágio"
            ),
            StagesDiagnostic::EdgeDiscountOverrideUnderNodes {
                source_id,
                target_id,
            } => format!(
                "a transição {source_id} -> {target_id} declara annual_discount_rate_override \
                 em um grafo de nós; declare-o em stages[].annual_discount_rate_override"
            ),
            StagesDiagnostic::FileOpeningsWithNodeGraph => "openings = {source: file} fornece \
                 uma árvore de aberturas do usuário, o que conflita com um grafo da política \
                 nodes[] declarado (nodes[] declara o conjunto de aberturas); declare um ou \
                 outro"
                .to_owned(),
            StagesDiagnostic::FileOpeningsWithEnumeratedForwards => "openings = {source: file} \
                 fornece uma árvore de aberturas backward gerada, que não é consumida com a \
                 seleção forward enumerada; use a seleção amostrada"
                .to_owned(),
            StagesDiagnostic::SamplingMethodInert { stage_id } => format!(
                "estágio {stage_id}: sampling_method é ignorado aqui (inerte com aberturas \
                 externas, mal definido em um estágio com vários nós)"
            ),
            StagesDiagnostic::StageWithoutBlocks { stage_id } => format!(
                "o estágio {stage_id} não declara patamares; todo estágio do estudo deve \
                 declarar pelo menos um patamar"
            ),
            StagesDiagnostic::BlockDurationInvalid {
                stage_id,
                block_index,
                duration_hours,
            } => format!(
                "o patamar {block_index} do estágio {stage_id} tem duration_hours \
                 {duration_hours}, que deve ser finito e > 0.0"
            ),
        }
    }

    fn season(d: &SeasonDiagnostic) -> String {
        match d {
            SeasonDiagnostic::StageSeasonUndefined {
                stage_id,
                season_id,
                valid_season_ids,
            } => format!(
                "o estágio {stage_id} tem season_id {season_id}, que não está definido em \
                 season_definitions; os ids de período sazonal válidos são {valid_season_ids:?}"
            ),
            SeasonDiagnostic::SeasonDurationSpread {
                season_id,
                stage_days,
                offenders,
                multi_resolution,
                tolerance_days,
            } => {
                let mut details: Vec<String> = stage_days
                    .iter()
                    .map(|(stage_id, days)| format!("estágio {stage_id} ({days}d)"))
                    .collect();
                details.sort_unstable();
                let details = details.join(", ");
                let offenders = match offenders.as_slice() {
                    [only] => format!("o estágio {only} não atende a nenhuma das duas condições"),
                    many => format!(
                        "os estágios {} não atendem a nenhuma das duas condições",
                        join_ids(many)
                    ),
                };
                let level_note = if *multi_resolution {
                    " (season_definitions combina vários níveis de resolução; verifique se o \
                     season_id declarado de cada estágio corresponde ao nível pretendido)"
                } else {
                    ""
                };
                let days_word = plural(*tolerance_days, "dia", "dias");
                format!(
                    "os estágios que compartilham o season_id {season_id} têm durações \
                     incompatíveis: {details}; cada estágio deve abranger todo o seu período \
                     sazonal (com tolerância de {tolerance_days} {days_word}) ou ser uma fração \
                     que se sobrepõe a ele e é pelo menos {tolerance_days} {days_word} mais curta; \
                     {offenders}{level_note}"
                )
            }
            SeasonDiagnostic::HistoryFinerThanSeason {
                hydro,
                observation_count,
                season_id,
                year,
            } => format!(
                "{hydro} tem {observation_count} {} para o período sazonal {season_id} do ano \
                 {year} em inflow_history.parquet; elas serão agregadas à resolução do período \
                 sazonal durante a estimação do modelo PAR",
                plural(*observation_count, "observação", "observações"),
                hydro = cite(hydro)
            ),
            SeasonDiagnostic::HistoryCoarserThanSeason {
                hydro,
                season_id,
                year,
            } => format!(
                "{hydro} não tem observações para o período sazonal {season_id} do ano {year} em \
                 inflow_history.parquet, o que sugere uma resolução de observação mais grossa que \
                 a do período sazonal; observações mais grossas que o período sazonal não podem \
                 ser desagregadas e não são suportadas",
                hydro = cite(hydro)
            ),
            SeasonDiagnostic::SeasonWithoutObservations { season_id, label } => format!(
                "o período sazonal {season_id} ('{label}') não tem observações de afluência em \
                 inflow_history.parquet; a estimação do modelo PAR para esse período sazonal \
                 ficará sem dados, a menos que todos os estágios usem cenários External"
            ),
            SeasonDiagnostic::SeasonUnreferenced { season_id } => format!(
                "o período sazonal {season_id} está definido em season_definitions, mas não é \
                 referenciado por nenhum estágio; esse período sazonal não terá parâmetros do \
                 modelo PAR"
            ),
        }
    }

    fn commitments_subject(legacy_format: bool, thermal: &EntityLabel) -> String {
        if legacy_format {
            format!(
                "{thermal}: past_anticipated_commitments",
                thermal = cite(thermal)
            )
        } else {
            format!("{thermal}: commitments", thermal = cite(thermal))
        }
    }

    fn post_study_stage(legacy_format: bool, (index, id): (usize, i32)) -> String {
        if legacy_format {
            format!("o estágio pós-estudo de índice {index}")
        } else {
            format!("o estágio pós-estudo {id}")
        }
    }

    fn post_study_stages(legacy_format: bool, stages: &[(usize, i32)]) -> String {
        if legacy_format {
            let indices: Vec<usize> = stages.iter().map(|&(index, _)| index).collect();
            let word = plural(
                indices.len(),
                "o índice de estágio pós-estudo",
                "os índices de estágio pós-estudo",
            );
            format!("{word} {indices:?}")
        } else {
            let ids: Vec<i32> = stages.iter().map(|&(_, id)| id).collect();
            let word = plural(ids.len(), "o estágio pós-estudo", "os estágios pós-estudo");
            format!("{word} {ids:?}")
        }
    }

    fn study_stage_ids(ids: &[i32]) -> String {
        let word = plural(
            ids.len(),
            "o id de estágio do estudo",
            "os ids de estágio do estudo",
        );
        format!("{word} {ids:?}")
    }

    fn leading_delivery_stages(count: usize) -> String {
        let (article, word) = plural(
            count,
            ("o", "estágio de entrega inicial"),
            ("os", "estágios de entrega iniciais"),
        );
        format!("{article} {count} {word}")
    }

    // RATIONALE: one arm per thermal diagnostic variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn thermal(d: &ThermalDiagnostic) -> String {
        match d {
            ThermalDiagnostic::GenerationBoundsInverted {
                thermal,
                min_generation_mw,
                max_generation_mw,
            } => format!(
                "{thermal}: min_generation_mw ({min_generation_mw}) > \
                 max_generation_mw ({max_generation_mw}); os limites de geração são inconsistentes",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::LeadTimeExceedsHorizon {
                thermal,
                lead_time_hours,
                total_horizon_hours,
            } => format!(
                "{thermal}: lead_time excede o horizonte de estudo \
                 (lead_time={lead_time_hours}, total_horizon_hours={total_horizon_hours}); \
                 a usina nunca consegue entregar dentro do horizonte de estudo",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::LeadStagesZero { thermal } => format!(
                "{thermal}: anticipated_config.lead_stages deve ser >= 1, mas o valor \
                 recebido é 0",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::LeadStagesExceedHorizon {
                thermal,
                lead_stages,
                n_stages,
            } => format!(
                "{thermal}: lead_stages excede o horizonte de estudo \
                 (lead_stages={lead_stages}, n_stages={n_stages}); \
                 a usina nunca consegue entregar dentro do horizonte de estudo",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::CommitmentsMissing {
                thermal,
                legacy_format: true,
            } => format!(
                "{thermal}: falta uma entrada em \
                 initial_conditions.past_anticipated_commitments; toda usina termelétrica com \
                 despacho antecipado deve ter ao menos uma janela de compromisso",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::CommitmentsMissing {
                thermal,
                legacy_format: false,
            } => format!(
                "{thermal}: nenhum compromisso de despacho em boundary_conditions.json; \
                 toda usina termelétrica com despacho antecipado deve ter ao menos uma \
                 janela de compromisso",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::CommitmentsForUnanticipatedThermal {
                thermal,
                legacy_format: true,
            } => format!(
                "{thermal}: é referenciada em past_anticipated_commitments, mas não é \
                 uma usina termelétrica com despacho antecipado (anticipated_config é None \
                 ou a usina termelétrica não existe)",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::CommitmentsForUnanticipatedThermal {
                thermal,
                legacy_format: false,
            } => format!(
                "{thermal}: é referenciada em commitments, mas não é uma usina \
                 termelétrica com despacho antecipado (anticipated_config é None ou a usina \
                 termelétrica não existe)",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::CadenceTransitionInLeadWindow {
                thermal,
                lead_stages,
                stage_index,
                previous_hours,
                next_hours,
            } => format!(
                "{thermal}: a janela ativa de anticipated_config.lead_stages={lead_stages} \
                 abrange uma transição de cadência de estágios entre o estágio {stage_index} \
                 ({previous_hours}h) e o estágio {} ({next_hours}h); uma antecedência fixa em \
                 número de estágios corresponde a uma antecedência física diferente de cada lado \
                 da transição. Considere anticipated_config.lead_time, que ancora a antecedência \
                 em horas físicas em vez de um número de estágios.",
                stage_index + 1,
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::CommitmentWindowStraddlesHorizon {
                thermal,
                legacy_format,
                window_start,
                window_end,
                horizon_end,
            } => format!(
                "{}: a janela [{window_start}, {window_end}) atravessa o fim do horizonte de \
                 estudo ({horizon_end}); uma única janela não pode cobrir ao mesmo tempo a \
                 entrega dentro do estudo e a entrega pós-estudo. Em vez disso, declare duas \
                 janelas divididas no fim do horizonte: uma terminando em {horizon_end}, para a \
                 cobertura dentro do estudo, e outra começando em {horizon_end}, para a cobertura \
                 pós-estudo.",
                Self::commitments_subject(*legacy_format, thermal)
            ),
            ThermalDiagnostic::CommitmentsDoNotTileLeadingStages {
                thermal,
                legacy_format,
                leading_stage_count,
                uncovered_stage_ids,
            } => format!(
                "{} não cobrem {} com cobertura 1.0; {} {} exatamente uma vez. Escreva uma \
                 janela de compromisso (um compromisso de 0 MW é explícito) para cada estágio de \
                 entrega inicial.",
                Self::commitments_subject(*legacy_format, thermal),
                Self::leading_delivery_stages(*leading_stage_count),
                Self::study_stage_ids(uncovered_stage_ids),
                plural(
                    uncovered_stage_ids.len(),
                    "não é coberto",
                    "não são cobertos"
                )
            ),
            ThermalDiagnostic::CommitmentsCoverStagesBeyondLead {
                thermal,
                legacy_format,
                leading_stage_count,
                stage_ids,
            } => format!(
                "{} cobrem {}, além d{} {} do calendário; uma janela de compromisso não pode \
                 cobrir um estágio do estudo que o próprio estudo decide. Encurte a antecedência \
                 de anticipated_config da usina para que sua janela fique dentro d{}.",
                Self::commitments_subject(*legacy_format, thermal),
                Self::study_stage_ids(stage_ids),
                Self::leading_delivery_stages(*leading_stage_count),
                plural(*leading_stage_count, "derivado", "derivados"),
                Self::leading_delivery_stages(*leading_stage_count)
            ),
            ThermalDiagnostic::CommittedValueOutsidePlantBounds {
                thermal,
                legacy_format,
                window_start,
                window_end,
                value_mw,
                min_generation_mw,
                max_generation_mw,
            } => format!(
                "{}: a janela [{window_start}, {window_end}) tem value_mw = {value_mw}, fora dos \
                 limites de geração da usina [{min_generation_mw}, {max_generation_mw}]; a \
                 igualdade de entrega do PL nos estágios cobertos não pode ser satisfeita e o PL \
                 será inviável",
                Self::commitments_subject(*legacy_format, thermal)
            ),
            ThermalDiagnostic::DeliveryBoxEmpty {
                thermal,
                legacy_format,
                window_start,
                window_end,
                stage_id,
                lower_mw,
                upper_mw,
            } => format!(
                "{}: a janela [{window_start}, {window_end}) — no estágio de entrega com id \
                 {stage_id}, a faixa de geração resolvida [{lower_mw}, {upper_mw}] está vazia \
                 (inferior > superior); o valor comprometido não pode ser entregue.",
                Self::commitments_subject(*legacy_format, thermal)
            ),
            ThermalDiagnostic::CommittedValueOutsideDeliveryBox {
                thermal,
                legacy_format,
                window_start,
                window_end,
                value_mw,
                lower_mw,
                upper_mw,
                stage_id,
            } => format!(
                "{}: a janela [{window_start}, {window_end}) tem value_mw = {value_mw}, fora da \
                 faixa de geração resolvida [{lower_mw}, {upper_mw}] no estágio de entrega com id \
                 {stage_id}; a igualdade de entrega do PL nesse estágio não pode ser satisfeita e \
                 o PL será inviável.",
                Self::commitments_subject(*legacy_format, thermal)
            ),
            ThermalDiagnostic::CommittedValueOutsideCommissioningWindow {
                thermal,
                legacy_format,
                window_start,
                window_end,
                value_mw,
                stage_id,
                entry_stage_id,
                exit_stage_id,
            } => format!(
                "{}: a janela [{window_start}, {window_end}) tem value_mw = {value_mw}, que chega \
                 à maturação no estágio do estudo com id {stage_id}, fora da janela de entrada em \
                 operação da usina [entry={entry_stage_id:?}, exit={exit_stage_id:?}); a coluna \
                 de geração maturada é fixada em [0, 0] nesse estágio, de modo que a igualdade de \
                 entrega (fishing) fica 0 == {value_mw} e o PL é inviável. Comprometa uma taxa \
                 zero nesse estágio ou amplie a janela.",
                Self::commitments_subject(*legacy_format, thermal)
            ),
            ThermalDiagnostic::FixedCommitmentOutsideCommissioningWindow {
                thermal,
                legacy_format,
                window_start,
                window_end,
                value_mw,
                stage,
                entry_stage_id,
                exit_stage_id,
            } => format!(
                "{}: a janela [{window_start}, {window_end}) tem value_mw = {value_mw} e cobre {}, \
                 que está fora da janela de entrada em operação da usina \
                 [entry={entry_stage_id:?}, exit={exit_stage_id:?}); a usina não está em \
                 operação nesse estágio e o compromisso fixo não pode ser entregue. Declare um \
                 compromisso zero nesse estágio ou amplie a janela de entrada em operação.",
                Self::commitments_subject(*legacy_format, thermal),
                Self::post_study_stage(*legacy_format, *stage)
            ),
            ThermalDiagnostic::AnticipatedDecisionOnUnanticipatedThermal {
                constraint_name,
                thermal,
            } => format!(
                "Constraint \"{constraint_name}\": anticipated_decision({id}) referencia a \
                 {thermal}, que não é uma usina termelétrica com despacho \
                 antecipado (anticipated_config é None). A coluna anticipated_decision só existe \
                 para usinas com anticipated_config definido.",
                id = thermal.id().0,
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::ThermalGenerationOnAnticipatedThermal {
                constraint_name,
                thermal,
            } => format!(
                "Constraint \"{constraint_name}\": thermal_generation({id}) referencia a \
                 {thermal}, uma usina termelétrica com despacho antecipado. thermal_generation se \
                 refere à geração por patamar no estágio de entrega, e não ao compromisso \
                 antecipado. Para restringir o próprio compromisso, use \
                 anticipated_decision({id}).",
                id = thermal.id().0,
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::PostStudyBoundMissing {
                thermal,
                legacy_format: true,
                stage: (index, _),
            } => format!(
                "{thermal}: a antecedência alcança o estágio pós-estudo de índice \
                 {index}, mas post_study_stages.json não tem entrada em thermal_bounds para \
                 (thermal_id {}, post_study_stage_index {index}).",
                thermal.id().0,
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::PostStudyBoundMissing {
                thermal,
                legacy_format: false,
                stage: (_, id),
            } => format!(
                "{thermal}: o estágio {id} é decidido dentro do estudo e precisa de \
                 uma linha de post_study_bounds em boundary_conditions.json.",
                thermal = cite(thermal)
            ),
            ThermalDiagnostic::FixedCommitmentsDoNotTilePostStudyStages {
                thermal,
                legacy_format,
                stages,
            } => format!(
                "{} não cobrem {} com cobertura 1.0; declare o compromisso fixo de cada um \
                 (um compromisso de 0 MW é explícito).",
                Self::commitments_subject(*legacy_format, thermal),
                Self::post_study_stages(*legacy_format, stages)
            ),
            ThermalDiagnostic::CommitmentsCoverStudyDecidedStages {
                thermal,
                legacy_format,
                stages,
            } => format!(
                "{} cobrem {}, que o próprio estudo decide; um valor fixo declarado ali \
                 contradiz a decisão do próprio estudo. Remova a janela ou aumente a \
                 antecedência de anticipated_config para que a entrega passe a ser decidida \
                 antes do estudo.",
                Self::commitments_subject(*legacy_format, thermal),
                Self::post_study_stages(*legacy_format, stages)
            ),
            ThermalDiagnostic::CommitmentsCoverStagesBeyondReach {
                thermal,
                legacy_format,
                stages,
            } => format!(
                "{} cobrem {}, além do alcance de decisão da usina, onde a representação não é \
                 possível. Remova a janela ou encurte a antecedência de anticipated_config para \
                 que a entrega fique dentro do alcance.",
                Self::commitments_subject(*legacy_format, thermal),
                Self::post_study_stages(*legacy_format, stages)
            ),
        }
    }

    fn pumping(d: &PumpingDiagnostic) -> String {
        match d {
            PumpingDiagnostic::SameEndpoints {
                station_id,
                hydro_id,
            } => format!(
                "usina elevatória {station_id} tem source_hydro_id == destination_hydro_id \
                 ({hydro_id}): uma usina elevatória deve transferir água entre dois \
                 reservatórios distintos"
            ),
            PumpingDiagnostic::EndpointNotOperating {
                station_id,
                stage_id,
                destination,
                hydro,
            } => {
                let side = if *destination { "destino" } else { "origem" };
                format!(
                    "usina elevatória {station_id}: ativa no estágio {stage_id} enquanto sua usina de \
                     {side} {hydro} não está em operação nesse estágio (antes de entry_stage_id, a \
                     partir de exit_stage_id, ou em enchimento); uma usina elevatória só pode operar \
                     dentro das janelas de operação das usinas hidrelétricas de origem e de destino",
                    hydro = cite(hydro)
                )
            }
        }
    }

    fn group_id_message_clause(group_id: Option<i32>) -> String {
        group_id.map_or_else(String::new, |g| {
            format!(", grupo de unidades geradoras {g}")
        })
    }

    fn block_id_clause(block_id: Option<i32>) -> String {
        block_id.map_or_else(String::new, |b| format!(", block_id={b}"))
    }

    fn block_scope(block_id: Option<i32>) -> String {
        block_id.map_or_else(
            || "no nível do estágio".to_owned(),
            |b| format!("block_id={b}"),
        )
    }

    fn bound_family(family: BoundFamily) -> &'static str {
        entity_type_label(match family {
            BoundFamily::Line => "Line",
            BoundFamily::Pumping => "PumpingStation",
            BoundFamily::Contract => "EnergyContract",
            BoundFamily::GenericConstraint => "GenericConstraint",
            BoundFamily::NonControllableSource => "NonControllableSource",
        })
    }

    fn bound_subject(subject: &BoundSubject) -> String {
        match subject {
            BoundSubject::Named(label) => cite(label),
            BoundSubject::ById { family, id } => format!("{} {id}", Self::bound_family(*family)),
        }
    }

    fn block_id_on_stage_level_column(
        hydro: &EntityLabel,
        stage_id: i32,
        column: &str,
        block_id: i32,
        reason: &str,
    ) -> String {
        format!(
            "{hydro}: a linha de hydro_bounds em stage_id={stage_id} define {column} com \
             block_id={block_id}, mas {reason}; remova o block_id ou mova o valor para uma linha \
             no nível do estágio",
            hydro = cite(hydro)
        )
    }

    // RATIONALE: one arm per block-bounds diagnostic variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn block_bounds(d: &BlockBoundsDiagnostic) -> String {
        match d {
            BlockBoundsDiagnostic::BlockIdOutOfRange {
                subject,
                group_id,
                row_label,
                stage_id,
                block_id,
                block_count,
            } => format!(
                "{}{}: a linha de {row_label} em stage_id={stage_id} tem \
                 block_id={block_id}, mas o estágio {stage_id} declara apenas {block_count} {} \
                 (intervalo válido: 0..{block_count})",
                Self::bound_subject(subject),
                Self::group_id_message_clause(*group_id),
                plural(*block_count, "patamar", "patamares")
            ),
            BlockBoundsDiagnostic::StageUnknown {
                subject,
                group_id,
                row_label,
                stage_id,
            } => format!(
                "{}{}: a substituição de {row_label} indica \
                 stage_id={stage_id}, que não é um estágio declarado do estudo",
                Self::bound_subject(subject),
                Self::group_id_message_clause(*group_id)
            ),
            BlockBoundsDiagnostic::BusDeficitSegmentDuplicate {
                bus,
                segment_index,
                stage_id,
                block_id,
            } => format!(
                "{bus}: penalty_overrides_bus_deficit define depth_mw de \
                 segment_index={segment_index} duas vezes para stage_id={stage_id}, {}",
                Self::block_scope(*block_id),
                bus = cite(bus)
            ),
            BlockBoundsDiagnostic::ColumnDuplicate {
                subject,
                group_id,
                row_label,
                column,
                stage_id,
                block_id,
            } => format!(
                "{}{}: {row_label} define {column} duas vezes para \
                 stage_id={stage_id}, {}",
                Self::bound_subject(subject),
                Self::group_id_message_clause(*group_id),
                Self::block_scope(*block_id)
            ),
            BlockBoundsDiagnostic::BlockIdOnStorageBound {
                hydro,
                stage_id,
                column,
                block_id,
            } => Self::block_id_on_stage_level_column(
                hydro,
                *stage_id,
                column,
                *block_id,
                "os limites de armazenamento ficam no nível do estágio e não têm variável por \
                 patamar",
            ),
            BlockBoundsDiagnostic::BlockIdOnFillingRate {
                hydro,
                stage_id,
                block_id,
            } => Self::block_id_on_stage_level_column(
                hydro,
                *stage_id,
                "filling_min_rate_m3s",
                *block_id,
                "o cronograma de enchimento fica no nível do estágio e não tem variável por \
                 patamar",
            ),
            BlockBoundsDiagnostic::BlockIdOnWaterWithdrawal {
                hydro,
                stage_id,
                block_id,
            } => Self::block_id_on_stage_level_column(
                hydro,
                *stage_id,
                "water_withdrawal_m3s",
                *block_id,
                "a retirada de água fica no nível do estágio e não tem variável por patamar",
            ),
            BlockBoundsDiagnostic::BlockIdOnAnticipatedThermal {
                thermal,
                stage_id,
                block_id,
            } => format!(
                "{thermal}: a linha de thermal_bounds em stage_id={stage_id} traz \
                 block_id={block_id}, mas a usina termelétrica declara \
                 anticipated_config; a sua decisão de compromisso é tomada no nível do estágio, \
                 enquanto a reconciliação do estágio de entrega compara os limites de cada \
                 patamar, de modo que limites por patamar podem tornar um compromisso válido \
                 impossível de satisfazer durante o treinamento",
                thermal = cite(thermal)
            ),
            BlockBoundsDiagnostic::BoundRaisesPlantCapacity {
                hydro,
                stage_id,
                block_id,
                column,
                value,
                declared,
            } => format!(
                "{hydro}: a linha de hydro_bounds em stage_id={stage_id}{} define \
                 {column}={value}, acima do valor declarado de {column} da usina ({declared}) em \
                 system/hydros.json; declare a usina com o valor final de {column} \
                 (pós-repotenciação) e adicione linhas de hydro_bounds que restrinjam os \
                 estágios anteriores ao seu valor real",
                Self::block_id_clause(*block_id),
                hydro = cite(hydro)
            ),
            BlockBoundsDiagnostic::BoundAboveReservoirMaximum {
                hydro,
                stage_id,
                block_id,
                value,
                reservoir_max_storage_hm3,
            } => format!(
                "{hydro}: a linha de hydro_bounds em stage_id={stage_id}{} define \
                 max_storage_hm3={value}, acima do max_storage_hm3 do reservatório \
                 ({reservoir_max_storage_hm3}) em system/hydros.json; os limites de armazenamento \
                 de um estágio devem estar dentro do intervalo do reservatório",
                Self::block_id_clause(*block_id),
                hydro = cite(hydro)
            ),
            BlockBoundsDiagnostic::BoundBelowReservoirMinimum {
                hydro,
                stage_id,
                block_id,
                value,
                reservoir_min_storage_hm3,
            } => format!(
                "{hydro}: a linha de hydro_bounds em stage_id={stage_id}{} define \
                 min_storage_hm3={value}, abaixo do min_storage_hm3 do reservatório \
                 ({reservoir_min_storage_hm3}) em system/hydros.json; os limites de armazenamento \
                 de um estágio devem estar dentro do intervalo do reservatório",
                Self::block_id_clause(*block_id),
                hydro = cite(hydro)
            ),
            BlockBoundsDiagnostic::BoundRaisesGroupCapacity {
                hydro,
                group_id,
                stage_id,
                block_id,
                column,
                value,
                declared,
            } => format!(
                "grupo de unidades geradoras {group_id} da {hydro}: a linha de \
                 hydro_unit_group_bounds em stage_id={stage_id}{} define {column}={value}, acima \
                 do valor declarado de {column} do grupo ({declared}) em system/hydros.json; \
                 declare o grupo com o valor final de {column} (pós-repotenciação) e adicione \
                 linhas de hydro_unit_group_bounds que restrinjam os estágios anteriores ao seu \
                 valor real",
                Self::block_id_clause(*block_id),
                hydro = cite(hydro)
            ),
        }
    }

    fn bus_deficit_key_site(bus: &EntityLabel, stage_id: i32, block_id: Option<i32>) -> String {
        format!(
            "{bus}: curva de penalty_overrides_bus_deficit (stage_id={stage_id}, {})",
            Self::block_scope(block_id),
            bus = cite(bus)
        )
    }

    fn bus_deficit_overrides(d: &BusDeficitOverridesDiagnostic) -> String {
        match d {
            BusDeficitOverridesDiagnostic::KeyIncomplete {
                bus,
                stage_id,
                block_id,
                segment_indices,
                segment_count,
            } => {
                let listed = join_ids(segment_indices);
                let segment_word = plural(*segment_count, "segmento", "segmentos");
                format!(
                    "{} lista segment_index [{listed}], mas o barramento tem \
                     {segment_count} {segment_word} de déficit (intervalo válido: \
                     0..{segment_count}, cada um exatamente uma vez)",
                    Self::bus_deficit_key_site(bus, *stage_id, *block_id)
                )
            }
            BusDeficitOverridesDiagnostic::CurveInvalid {
                bus,
                stage_id,
                block_id,
                segment_index,
                defect,
            } => {
                let segment =
                    segment_index.map_or_else(String::new, |j| format!("segment_index={j}: "));
                format!(
                    "{}: {segment}{}",
                    Self::bus_deficit_key_site(bus, *stage_id, *block_id),
                    super::payload_pt_br::deficit_curve_defect(defect)
                )
            }
        }
    }

    fn affected_hydros(count: usize) -> &'static str {
        plural(count, "UHE afetada", "UHEs afetadas")
    }

    fn stage_id_runs(ids: &[i32]) -> String {
        let mut runs: Vec<(i32, i32)> = Vec::new();
        for &id in ids {
            match runs.last_mut() {
                Some((_, end)) if end.checked_add(1) == Some(id) => *end = id,
                _ => runs.push((id, id)),
            }
        }
        runs.iter()
            .map(|&(start, end)| {
                if start == end {
                    start.to_string()
                } else {
                    format!("{start}-{end}")
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    // RATIONALE: one arm per scenarios diagnostic variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn scenarios(d: &ScenariosDiagnostic) -> String {
        match d {
            ScenariosDiagnostic::DeficitNotAboveGenerationViolation {
                max_deficit_cost,
                generation_violation_cost,
                hydro_count,
                worst_hydro,
            } => format!(
                "Violação da ordenação de penalidades: max(deficit_segment_costs) \
                 ({max_deficit_cost}) deve ser > generation_violation_below_cost \
                 ({generation_violation_cost}) (ambos em $/MWh) -- {hydro_count} {}, pior caso: \
                 {worst_hydro}",
                Self::affected_hydros(*hydro_count),
                worst_hydro = cite(worst_hydro)
            ),
            ScenariosDiagnostic::FlowViolationNotAboveResource {
                min_flow_violation_cost,
                max_resource_cost,
                hydro_count,
                worst_hydro,
            } => format!(
                "Violação da ordenação de penalidades: min(flow_violation_costs) \
                 ({min_flow_violation_cost}) deve ser > max(resource_costs) \
                 ({max_resource_cost}) (ambos em $/(m³/s·h)) -- {hydro_count} {}, pior caso: \
                 {worst_hydro}",
                Self::affected_hydros(*hydro_count),
                worst_hydro = cite(worst_hydro)
            ),
            ScenariosDiagnostic::FphaPriceNotAboveDeficitPlusGeneration {
                fpha_violation_cost,
                max_deficit_cost,
                generation_violation_cost,
                pair_count,
                hydro_count,
                hydro,
                stage_id,
            } => format!(
                "Violação da ordenação de preços da FPHA: fpha_violation_cost \
                 ({fpha_violation_cost}) deve ser > max(deficit_segment_costs) \
                 ({max_deficit_cost}) + generation_violation_below_cost \
                 ({generation_violation_cost}) (todos em $/MWh) -- {pair_count} {} (UHE, \
                 estágio) em estágios com FPHA, {hydro_count} {}, menor margem: {hydro} \
                 no estágio {stage_id}",
                plural(*pair_count, "par", "pares"),
                Self::affected_hydros(*hydro_count),
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::FphaPlaneNegativeAtZeroTurbining {
                hydro,
                pair_count,
                stage_ids,
                power_mw,
                stage_id,
                plane_id,
                storage_hm3,
            } => {
                let pair_word = plural(*pair_count, "par", "pares");
                let at_stages = plural(stage_ids.len(), "no estágio", "nos estágios");
                let fall = plural(*pair_count, "fica", "ficam");
                let runs = Self::stage_id_runs(stage_ids);
                format!(
                    "Plano da FPHA abaixo de zero com vazão turbinada nula: {hydro} -- \
                     {pair_count} {pair_word} (estágio, plano) {at_stages} {runs} {fall} abaixo \
                     de 0 MW sem vazão turbinada e sem vertimento; o menor valor é {power_mw} MW \
                     (estágio {stage_id}, plano {plane_id}, armazenamento {storage_hm3} hm³), de \
                     modo que a usina hidrelétrica turbina água gerando 0 MW ou reporta \
                     fpha_violation_mw onde a vazão turbinada não consegue elevar o plano a 0 MW",
                    hydro = cite(hydro)
                )
            }
            ScenariosDiagnostic::InflowStdZero { hydro, stage_id } => format!(
                "{hydro} estágio {stage_id}: std_m3s é 0.0, o que indica afluência \
                 determinística (sem componente estocástico); verifique se isso é intencional",
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::ArCoefficientSeasonUnresolved { hydro, stage_ids } => format!(
                "{hydro}: a verificação de estacionariedade do PAR não consegue \
                 resolver um período sazonal para {} {stage_ids:?} com coeficientes AR de ordem \
                 não nula (sem season_definitions e sem season_id por estágio); adicione \
                 season_definitions a stages.json ou um season_id {}",
                plural(stage_ids.len(), "o estágio", "os estágios"),
                plural(
                    stage_ids.len(),
                    "no estágio afetado",
                    "nos estágios afetados"
                ),
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::ArCoefficientClosureSingular { hydro } => format!(
                "{hydro}: a verificação de estacionariedade do PAR constatou que o \
                 fechamento da autocorrelação periódica é singular para os coeficientes AR em \
                 inflow_ar_coefficients.parquet",
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::ArCoefficientAutocorrelationOutOfRange {
                hydro,
                season,
                lag,
                rho,
            } => format!(
                "{hydro} período sazonal {season}: a verificação de estacionariedade do \
                 PAR rejeitou inflow_ar_coefficients.parquet -- a autocorrelação implícita \
                 ρ(defasagem {lag}) = {rho} está fora de [-1, 1]",
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::ArCoefficientResidualVarianceNotPositive {
                hydro,
                season,
                r_squared,
            } => format!(
                "{hydro} período sazonal {season}: a verificação de estacionariedade do \
                 PAR rejeitou inflow_ar_coefficients.parquet -- a variância residual implícita \
                 r² = {r_squared} é igual ou inferior ao piso numérico",
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::ArCoefficientMonodromyNotStable {
                hydro,
                spectral_radius,
            } => format!(
                "{hydro}: a verificação de estacionariedade do PAR rejeitou \
                 inflow_ar_coefficients.parquet -- o raio espectral da monodromia periódica = \
                 {spectral_radius} é igual ou superior a 1",
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::ExternalSchemeWithoutData { class } => format!(
                "a classe {class} usa o esquema 'external', mas nenhum dado de \
                 external_{class}_scenarios.parquet foi encontrado; o esquema external exige o \
                 arquivo de cenários correspondente"
            ),
            ScenariosDiagnostic::ExternalStageUnresolved { error } => {
                super::payload_pt_br::stage_resolve_error(error)
            }
            ScenariosDiagnostic::ExternalDuplicateRow {
                class,
                stage_id,
                scenario_id,
                entity_id,
            } => format!(
                "a biblioteca externa de {class} tem uma linha duplicada no estágio {stage_id} \
                 para scenario_id {scenario_id}, entidade {entity_id}; cada (entidade, \
                 scenario_id) deve aparecer exatamente uma vez por estágio"
            ),
            ScenariosDiagnostic::ExternalScenarioIdSetMismatch {
                class,
                stage_id,
                entity_id,
                realization_count,
                out_of_range,
                missing,
            } => format!(
                "a biblioteca externa de {class} no estágio {stage_id}, entidade {entity_id}: o \
                 conjunto de scenario_id deve ser exatamente {{0..{}}} ({realization_count} \
                 {}); fora do intervalo {out_of_range:?}, ausentes {missing:?}",
                realization_count.saturating_sub(1),
                plural(*realization_count, "realização", "realizações")
            ),
            ScenariosDiagnostic::ExternalColumnCountDisagreement {
                first_class,
                second_class,
                stage_id,
                first_count,
                second_count,
            } => format!(
                "as classes externas '{first_class}' e '{second_class}' divergem na contagem \
                 bruta de colunas no estágio {stage_id}: {first_count} vs {second_count}; todas \
                 as classes externas que ocupam slot devem declarar um único eixo de realizações \
                 compartilhado"
            ),
            ScenariosDiagnostic::ExternalPrefixIncoherent {
                class,
                source_column,
                target_column,
                source_node_id,
                target_node_id,
                stage_id,
                entity_id,
                source_value,
                target_value,
            } => format!(
                "coerência de prefixo: as colunas {source_column} e {target_column} da classe \
                 externa '{class}' (aresta {source_node_id}->{target_node_id}) divergem no \
                 estágio {stage_id}, entidade {entity_id}: {source_value} vs {target_value}; um \
                 nó reproduz o próprio histórico da coluna para a qual aponta, não o caminho \
                 misto"
            ),
            ScenariosDiagnostic::LoadFactorBlockNotInStage {
                entry_index,
                block_id,
                stage_block_indices,
                stage_id,
            } => format!(
                "LoadFactorEntry[{entry_index}] tem block_id {block_id}, que não está no \
                 conjunto de patamares {stage_block_indices:?} do estágio {stage_id}"
            ),
            ScenariosDiagnostic::EstimationWithoutSeasonDefinitions => "season_definitions é \
                 obrigatório em stages.json ao estimar a partir de inflow_history.parquet; \
                 adicione uma seção season_definitions a stages.json"
                .to_owned(),
            ScenariosDiagnostic::EstimationHydroWithoutHistory { hydro } => format!(
                "{hydro} não tem observações em inflow_history.parquet, \
                 mas a estimação é necessária; adicione dados históricos de afluência para essa \
                 usina",
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::EstimationFewObservations {
                hydro,
                season_id,
                observation_count,
                min_observations,
            } => format!(
                "{hydro} tem {observation_count} {} no período sazonal \
                 {season_id} (mínimo recomendado: {min_observations}); a precisão da estimação \
                 pode ser insuficiente com tão poucas observações",
                plural(*observation_count, "observação", "observações"),
                hydro = cite(hydro)
            ),
            ScenariosDiagnostic::EstimationHistoryYearsOutsideHistory {
                from_year,
                to_year,
                first_history_year,
                last_history_year,
            } => format!(
                "estimation.history_years ({from_year} a {to_year}) ultrapassa os anos de \
                 scenarios/inflow_history.parquet ({first_history_year} a {last_history_year}); \
                 restrinja o intervalo a esses anos"
            ),
            ScenariosDiagnostic::FillingScheduleShortOfDeadVolume {
                hydro,
                entry_stage_id,
                start_stage_id,
                capacity_hm3,
                required_hm3,
                min_storage_hm3,
                seed_hm3,
            } => format!(
                "{hydro}: o cronograma de enchimento é insuficiente para atingir o \
                 volume morto antes do estágio {entry_stage_id}; a capacidade acumulada à taxa \
                 mínima nos estágios [{start_stage_id}, {entry_stage_id}) é {capacity_hm3} hm3, \
                 mas são necessários {required_hm3} hm3 (min_storage {min_storage_hm3} - valor \
                 inicial {seed_hm3})",
                hydro = cite(hydro)
            ),
        }
    }

    fn correlation(d: &CorrelationDiagnostic) -> String {
        match d {
            CorrelationDiagnostic::DiagonalNotOne {
                group,
                index,
                value,
                tolerance,
            } => format!(
                "grupo de correlação '{group}': a entrada diagonal matrix[{index}][{index}] é \
                 {value}, esperado 1.0 (±{tolerance}); a diagonal da matriz de correlação deve \
                 ser 1.0"
            ),
            CorrelationDiagnostic::OffDiagonalOutOfRange {
                group,
                row,
                column,
                value,
            } => format!(
                "grupo de correlação '{group}': a entrada fora da diagonal matrix[{row}][{column}] é \
                 {value}, fora do intervalo válido [-1.0, 1.0]; os coeficientes de correlação \
                 devem estar em [-1.0, 1.0]"
            ),
            CorrelationDiagnostic::NotSymmetric {
                group,
                row,
                column,
                value,
                mirrored_value,
                tolerance,
            } => format!(
                "grupo de correlação '{group}': a matriz de correlação não é simétrica em \
                 ({row},{column}): matrix[{row}][{column}]={value}, mas \
                 matrix[{column}][{row}]={mirrored_value}; a tolerância é {tolerance}"
            ),
            CorrelationDiagnostic::MixedEntityTypes {
                group,
                first_entity_id,
                first_entity_type,
                entity_id,
                entity_type,
            } => format!(
                "grupo de correlação '{group}': a entidade {first_entity_id} tem o tipo \
                 '{first_entity_type}', mas a entidade {entity_id} tem o tipo '{entity_type}'; \
                 todas as entidades de um grupo devem compartilhar o mesmo entity_type"
            ),
        }
    }

    fn sobol(d: &SobolDiagnostic) -> String {
        match d {
            SobolDiagnostic::OpeningCountNotPowerOfTwo {
                stage_id,
                num_openings,
            } => {
                let suggestion = if *num_openings > 0 {
                    let lower = 1usize << num_openings.ilog2();
                    format!("considere {lower} ou {}", lower << 1)
                } else {
                    "considere uma potência de 2 positiva".to_owned()
                };
                format!(
                    "estágio {stage_id}: qmc_sobol com num_openings={num_openings}, que não é uma \
                     potência de 2; as sequências de Sobol têm uniformidade ótima em potências de \
                     2 ({suggestion})"
                )
            }
        }
    }

    fn recent_inflows_key(legacy_format: bool) -> &'static str {
        if legacy_format {
            "recent_observations"
        } else {
            "recent_inflows"
        }
    }

    fn season_cycle(c: SeasonCycleType) -> &'static str {
        match c {
            SeasonCycleType::Monthly => "mensal",
            SeasonCycleType::Weekly => "semanal",
            SeasonCycleType::Custom => "personalizado",
        }
    }

    fn negative_inflow_treatment(method: InflowNonNegativityMethod) -> &'static str {
        match method {
            InflowNonNegativityMethod::None => {
                "`none` não adiciona água a uma afluência negativa, de modo que um estágio pode \
                 se tornar inviável"
            }
            InflowNonNegativityMethod::Truncation => {
                "`truncation` eleva a afluência negativa a zero sem custo"
            }
            InflowNonNegativityMethod::Penalty => {
                "`penalty` permite que o PL adicione água a uma afluência negativa ao custo de \
                 penalties.json hydro.inflow_nonnegativity_cost"
            }
            InflowNonNegativityMethod::TruncationWithPenalty => {
                "`truncation_with_penalty` permite que o PL eleve a afluência negativa até zero \
                 ao custo de penalties.json hydro.inflow_nonnegativity_cost"
            }
        }
    }

    fn inflow_seeding(d: &InflowSeedingDiagnostic) -> String {
        match d {
            InflowSeedingDiagnostic::NegativeRecord {
                field,
                count,
                worst_value_m3s,
                worst_hydro,
                method,
            } => format!(
                "{count} {} de {field} {} (o mais negativo é {worst_value_m3s} m³/s em \
                 {worst_hydro}); {} como vazão incremental, e o método de não negatividade da \
                 afluência {}",
                plural(*count, "valor", "valores"),
                plural(*count, "é negativo", "são negativos"),
                plural(*count, "aceito", "aceitos"),
                Self::negative_inflow_treatment(*method),
                worst_hydro = cite(worst_hydro)
            ),
            InflowSeedingDiagnostic::AnnualComponentNotMonthly {
                annual_component_row_count,
                cycle_type,
            } => format!(
                "o estudo fornece {annual_component_row_count} {} de componente anual de \
                 afluência com um ciclo sazonal {}; o modelo PAR(p)-A (a extensão \
                 anual, de memória longa) é, por concepção, exclusivo do ciclo mensal — declare \
                 um ciclo sazonal mensal (`cycle_type` igual a `monthly` em `season_definitions` \
                 de 'stages.json') ou remova o componente anual",
                plural(*annual_component_row_count, "linha", "linhas"),
                Self::season_cycle(*cycle_type)
            ),
            InflowSeedingDiagnostic::ReadSlotUncovered {
                slot,
                hydros,
                legacy_format,
            } => format!(
                "a tendência hidrológica do slot de defasagem {slot} exige cobertura total \
                 (coverage == 1.0) na carga de dados, mas não está totalmente coberta para: {}; \
                 forneça janelas de inflow_history/{} que abranjam a ocorrência do período \
                 sazonal do slot {slot}",
                cite_all(hydros),
                Self::recent_inflows_key(*legacy_format)
            ),
            InflowSeedingDiagnostic::UnreadSlotUncovered { slot, hydros } => format!(
                "a tendência hidrológica do slot de defasagem {slot} não está totalmente coberta \
                 para: {}; o slot {slot} excede max(max_AR_order, L_state - n_fin) e nunca é \
                 lido na fronteira terminal, de modo que a tendência parcial ou nula nele é \
                 inofensiva",
                cite_all(hydros)
            ),
            InflowSeedingDiagnostic::ConditioningPastStudyStart {
                hydro,
                window_start,
                window_end,
                study_start,
                legacy_format,
            } => format!(
                "{hydro}: a janela de {} [{window_start}, {window_end}) se estende além do \
                 início do estudo {study_start}, para dentro do próprio estudo resolvido; uma \
                 janela de condicionamento deve ficar inteiramente no período pré-estudo",
                Self::recent_inflows_key(*legacy_format),
                hydro = cite(hydro)
            ),
            InflowSeedingDiagnostic::PartialCurrentPeriod {
                hydro,
                period_start,
                period_end,
                coverage,
                legacy_format,
            } => format!(
                "{hydro}: o período em andamento [{period_start}, {period_end}) tem apenas a \
                 fração {coverage} coberta por inflow_history/{}; a tendência hidrológica do \
                 acumulador reflete esse período parcial",
                Self::recent_inflows_key(*legacy_format),
                hydro = cite(hydro)
            ),
            InflowSeedingDiagnostic::FirstSeasonUnresolved {
                hydros,
                legacy_format,
            } => format!(
                "{}: as defasagens iniciais de afluência são inicializadas em 0 — nenhum \
                 período sazonal pode ser resolvido; forneça season_map/season_id ou {}",
                cite_all(hydros),
                Self::recent_inflows_key(*legacy_format)
            ),
        }
    }

    fn post_study_calendar(d: &PostStudyCalendarDiagnostic) -> String {
        match d {
            PostStudyCalendarDiagnostic::StageSpanNotPositive {
                start_date,
                duration_hours,
            } => format!(
                "o estágio pós-estudo que começa em {start_date} tem duration_hours \
                 {duration_hours}, valor que é arredondado para um intervalo não positivo de dias \
                 inteiros; declare uma duração de pelo menos um dia."
            ),
            PostStudyCalendarDiagnostic::FirstStageNotAtStudyEnd {
                first_start,
                study_end,
            } => format!(
                "o primeiro estágio pós-estudo começa em {first_start}, mas o horizonte de estudo \
                 termina em {study_end}; o calendário pós-estudo deve começar exatamente no fim \
                 do horizonte de estudo."
            ),
            PostStudyCalendarDiagnostic::CalendarWithoutStudyStages { legacy_format } => {
                let declaration = if *legacy_format {
                    "post_study_stages.json está declarado"
                } else {
                    "stages.json declara um calendário pós-estudo"
                };
                format!(
                    "{declaration}, mas o estudo não tem estágios do estudo para ancorar o \
                     calendário pós-estudo."
                )
            }
            PostStudyCalendarDiagnostic::StagesNotContiguous {
                start_date,
                end_date,
                next_start_date,
            } => format!(
                "os estágios pós-estudo não são contíguos em datas: o estágio que começa em \
                 {start_date} termina em {end_date}, mas o próximo estágio começa em \
                 {next_start_date}; cada estágio deve terminar exatamente onde o próximo começa."
            ),
        }
    }

    fn post_study_format(d: &PostStudyFormatDiagnostic) -> String {
        match d {
            PostStudyFormatDiagnostic::TravelTimeArcWithoutWaterCalendar => "o caso declara um \
                 arco com tempo de viagem sem um calendário da água, de modo que o calendário \
                 térmico é estendido para cobrir o tempo de viagem; esse comportamento \
                 alternativo está obsoleto e 'boundary_conditions.json' o recusa: ao converter o \
                 caso, declare `post_study_water_stages` em 'stages.json' (o calendário térmico \
                 estendido com cópias do seu último estágio dá os mesmos resultados)"
                .to_owned(),
            PostStudyFormatDiagnostic::ThermalPairIncomplete { present, missing } => format!(
                "post_study_stages.json declara `{present}` sem `{missing}`; `thermal_stages` e \
                 `thermal_bounds` devem ser declarados juntos (uma lista vazia conta como \
                 declarada)."
            ),
            PostStudyFormatDiagnostic::CalendarsWithLegacyFileSet => "stages.json declara uma \
                 lista post_study_*, mas o caso lê suas condições de contorno do conjunto de \
                 arquivos obsoleto initial_conditions.json, que a ignora; mova as condições de \
                 contorno para boundary_conditions.json ou remova a lista."
                .to_owned(),
            PostStudyFormatDiagnostic::ThermalCalendarUnused { file, key } => format!(
                "{file} declara `{key}`, mas nenhuma usina termelétrica tem despacho \
                 antecipado; a chave não tem efeito sem uma usina termelétrica com despacho \
                 antecipado."
            ),
            PostStudyFormatDiagnostic::WaterCalendarMissing { file, key, hydro } => format!(
                "{file} omite `{key}`, mas a {hydro} declara um arco com tempo de viagem; \
                 declare um calendário da água que cubra o seu travel_time_hours.",
                hydro = cite(hydro)
            ),
            PostStudyFormatDiagnostic::WaterCalendarUnused { file, key } => format!(
                "{file} declara `{key}`, mas nenhuma usina hidrelétrica declara um arco com tempo \
                 de viagem; a chave não tem efeito sem um arco com tempo de viagem."
            ),
            PostStudyFormatDiagnostic::WaterCalendarShort {
                key,
                declared_hours,
                hydro,
                travel_time_hours,
            } => format!(
                "`{key}` cobre {declared_hours} h, mas a {hydro} declara um arco com tempo de \
                 viagem de {travel_time_hours} h; estenda o calendário da água para pelo menos \
                 {travel_time_hours} h.",
                hydro = cite(hydro)
            ),
        }
    }

    fn travel_time(d: &TravelTimeDiagnostic) -> String {
        match d {
            TravelTimeDiagnostic::NotFiniteOrNegative {
                hydro,
                travel_time_hours,
            } => format!(
                "{hydro}: travel_time_hours deve ser finito e >= 0.0, mas o valor \
                 recebido é {travel_time_hours}",
                hydro = cite(hydro)
            ),
            TravelTimeDiagnostic::ZeroTreatedAsUndeclared { hydro } => format!(
                "{hydro}: travel_time_hours == 0.0 é tratado como não declarado \
                 (transferência instantânea); nenhum arco entre estágios é criado",
                hydro = cite(hydro)
            ),
            TravelTimeDiagnostic::Negligible {
                hydro,
                travel_time_hours,
                max_ratio,
                threshold,
            } => format!(
                "{hydro}: travel_time_hours ({travel_time_hours}) é desprezível em \
                 relação à duração de todos os estágios do estudo (máx t_v/h_t = {max_ratio:.4} \
                 < {threshold}); considere não declarar esse arco",
                hydro = cite(hydro)
            ),
            TravelTimeDiagnostic::BeyondHorizon {
                hydro,
                travel_time_hours,
                stage,
            } => format!(
                "{hydro}: travel_time_hours ({travel_time_hours}) excede o horizonte de \
                 estudo restante a partir do estágio {stage}; o arco é economicamente inerte do \
                 estágio {stage} em diante",
                hydro = cite(hydro)
            ),
            TravelTimeDiagnostic::DefluencesUncovered {
                hydro,
                travel_time_hours,
                study_start,
                covered_hours,
            } => format!(
                "{hydro}: o arco declarado (travel_time_hours={travel_time_hours}) exige \
                 janelas de past_defluences que cubram (0, {travel_time_hours}] horas antes do \
                 início do estudo {study_start}; a cobertura alcança apenas {covered_hours} {}, \
                 deixando ({covered_hours}, {travel_time_hours}] sem cobertura — forneça janelas \
                 de defluência pré-estudo contíguas que terminem em {study_start} e recuem \
                 {travel_time_hours} horas",
                plural(*covered_hours, "hora", "horas"),
                hydro = cite(hydro)
            ),
            TravelTimeDiagnostic::DefluenceFutureDated {
                hydro,
                window_start,
                window_end,
                study_start,
            } => format!(
                "{hydro}: a janela de past_defluences [{window_start}, {window_end}) \
                 termina após o início do estudo {study_start}; uma janela de defluência deve ser \
                 inteiramente pré-estudo",
                hydro = cite(hydro)
            ),
            TravelTimeDiagnostic::HeterogeneousConfluence { downstream, arcs } => {
                let arc_desc = arcs
                    .iter()
                    .map(|(hydro, t)| {
                        format!("{hydro} (travel_time_hours={t})", hydro = cite(hydro))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "{downstream}: a confluência cronológica com tempos de viagem \
                     heterogêneos não é suportada na v1 — {} arcos declarados alimentam essa \
                     usina de jusante com travel_time_hours diferentes ({arc_desc}); alinhe os \
                     travel_time_hours dos arcos ou mantenha todos os estágios do estudo no modo \
                     paralelo",
                    arcs.len(),
                    downstream = cite(downstream)
                )
            }
            TravelTimeDiagnostic::DownstreamNotOperating {
                downstream,
                hydro,
                travel_time_hours,
                anchor_stage,
                window_end_stage,
            } => format!(
                "{downstream}: o arco declarado da {hydro} \
                 (travel_time_hours={travel_time_hours}) libera água no estágio {anchor_stage} \
                 (janela de chegada [estágio {anchor_stage}, estágio {window_end_stage}]) \
                 enquanto a {downstream} ainda não entrou em operação \
                 (Operating) nesse estágio (PreFilling/Filling, ou antes de entry_stage_id); um \
                 curto-circuito no mesmo estágio não consegue levar uma entrega atrasada a uma \
                 linha de balanço inexistente",
                downstream = cite(downstream),
                hydro = cite(hydro)
            ),
        }
    }

    // RATIONALE: one arm per constraints diagnostic variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn constraints(d: &ConstraintsDiagnostic) -> String {
        match d {
            ConstraintsDiagnostic::BlockReferenceOutOfRange {
                constraint_name,
                term,
                block,
                stage_id,
                num_blocks,
            } => format!(
                "Constraint \"{constraint_name}\": o termo de expressão `{term}` referencia o \
                 patamar {block}, que não existe no estágio {stage_id} (K = {num_blocks})"
            ),
            ConstraintsDiagnostic::EvaporationBlockPastStageLevel {
                constraint_name,
                term,
                stage_id,
                block,
                num_blocks,
            } => format!(
                "Constraint \"{constraint_name}\": a referência de evaporação por patamar \
                 `{term}` no estágio {stage_id} indica o patamar {block}, além da evaporação no \
                 nível do estágio, o que exige o modo de patamares cronológicos (o estágio \
                 {stage_id} é paralelo, com {num_blocks} {}); use o patamar 0 ou nenhum patamar",
                plural(*num_blocks, "patamar", "patamares")
            ),
            ConstraintsDiagnostic::EvaporationReferenceAmbiguous {
                constraint_name,
                term,
                stage_id,
                num_blocks,
                example,
            } => format!(
                "Constraint \"{constraint_name}\": a referência `{term}` no nível do estágio, no \
                 estágio cronológico {stage_id}, é ambígua — a evaporação é por patamar nesse \
                 estágio (K = {num_blocks}); nomeie um patamar, por exemplo `{example}`"
            ),
            ConstraintsDiagnostic::StorageReferenceInterior {
                constraint_name,
                term,
                stage_id,
                num_blocks,
            } => format!(
                "Constraint \"{constraint_name}\": a referência de armazenamento por patamar \
                 `{term}` no estágio {stage_id} corresponde a uma fronteira interior, o que exige \
                 o modo de patamares cronológicos (o estágio {stage_id} é paralelo, com \
                 {num_blocks} {})",
                plural(*num_blocks, "patamar", "patamares")
            ),
            ConstraintsDiagnostic::CeilingProductivityMismatch {
                constraint_name,
                ceiling_tag,
                productivity_tag,
                hydro,
                matching_tag,
            } => format!(
                "Constraint \"{constraint_name}\": combina {ceiling_tag}({hid}) com \
                 {productivity_tag}({hid}) para a {hydro}; os dois diferem em escopo ou avaliador e \
                 não se cancelariam. O coeficiente correspondente a {ceiling_tag} é {matching_tag}.",
                hid = hydro.id(),
                hydro = cite(hydro)
            ),
            ConstraintsDiagnostic::MixedEnergyUnits {
                constraint_name,
                mwh_tags,
                raw_tags,
            } => format!(
                "Constraint \"{constraint_name}\": mistura tags em MWh ({}) com tags brutas de \
                 produtibilidade ({}); as duas unidades diferem por um fator de 10^6/3600. Use \
                 uma única família em toda a restrição.",
                mwh_tags.join(", "),
                raw_tags.join(", "),
            ),
            ConstraintsDiagnostic::StageVolumeNonAmountTerm {
                constraint_name,
                term,
                introduced_by,
            } => {
                let origin = if introduced_by.is_empty() {
                    String::new()
                } else {
                    format!(" (de @{})", introduced_by.join(", @"))
                };
                format!(
                    "Constraint \"{constraint_name}\": `{term}`{origin} não pode aparecer junto \
                     de um termo de volume do estágio; uma restrição assim aceita apenas volumes \
                     do estágio, hydro_storage e hydro_storage_* ou hydro_useful_volume_* sem \
                     argumento de patamar"
                )
            }
            ConstraintsDiagnostic::StageVolumePerBlockParameter {
                constraint_name,
                parameter_name,
            } => format!(
                "Constraint \"{constraint_name}\": o parâmetro `@{parameter_name}` é \
                 per_stage_block; uma restrição com um termo de volume do estágio não aceita \
                 coeficiente nem limite que varie por patamar"
            ),
            ConstraintsDiagnostic::StageVolumeBlockDataRead {
                constraint_name,
                read,
            } => format!(
                "Constraint \"{constraint_name}\": `{read}` não pode aparecer junto de um termo \
                 de volume do estágio; uma restrição assim não lê hydro_availability nem \
                 bus_load_value sem argumento de patamar"
            ),
            ConstraintsDiagnostic::StageVolumeBlockBoundRow {
                constraint_name,
                stage_id,
                block_id,
            } => format!(
                "Constraint \"{constraint_name}\": a linha de limites em stage_id={stage_id} tem \
                 block_id={block_id}; uma restrição com um termo de volume do estágio aceita uma \
                 linha por estágio com block_id nulo"
            ),
        }
    }
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
fn entity_locator(l: &EntityLocator) -> String {
    match l {
        EntityLocator::Row { row_type, index } => format!("{row_type}[{index}]"),
        EntityLocator::Entity { entity_type, id } => {
            format!("{} {id}", entity_type_label(entity_type))
        }
        EntityLocator::Labelled { label } => cite(label),
        EntityLocator::Season { id } => format!("período sazonal {id}"),
        EntityLocator::UnitGroup {
            hydro,
            unit_group_id,
        } => format!(
            "grupo de unidades geradoras {unit_group_id} da {hydro}",
            hydro = cite(hydro)
        ),
        EntityLocator::CorrelationEntity { entity_type, id } => {
            format!("entidade de correlação ({entity_type}, {id})")
        }
        EntityLocator::BoundaryPlant {
            collection,
            key,
            id,
        } => format!("{collection}[{key}={id}]"),
        EntityLocator::ConstraintTerm {
            constraint_id,
            term_index,
        } => format!("restrição genérica {constraint_id} termo[{term_index}]"),
        EntityLocator::DataRead {
            constraint_id,
            kind,
            id,
        } => {
            let kind = match kind {
                DataReadKind::BusLoadValue => "termo de dados bus_load_value",
                DataReadKind::HydroAvailability => "hydro_availability",
            };
            match constraint_id {
                Some(constraint_id) => format!("restrição genérica {constraint_id} {kind}({id})"),
                None => format!("{kind}({id})"),
            }
        }
        EntityLocator::CorrelationGroup { name, quoted: true } => {
            format!("grupo de correlação '{name}'")
        }
        EntityLocator::CorrelationGroup {
            name,
            quoted: false,
        } => format!("grupo de correlação {name}"),
        EntityLocator::CorrelationProfileGroup { group, profile } => {
            format!("grupo '{group}' do perfil '{profile}'")
        }
        EntityLocator::ScenarioTransition {
            source_id,
            target_id,
        } => format!("transição {source_id}->{target_id}"),
        EntityLocator::ExternalScenarioEntity {
            class,
            entity_id,
            stage_id,
        } => format!("entidade {entity_id} de {class} no estágio {stage_id}"),
    }
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
struct WarningArgs<'a>(&'a [(&'static str, WarningValue)]);

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
impl WarningArgs<'_> {
    fn get(&self, name: &str) -> Option<&WarningValue> {
        self.0
            .iter()
            .find(|(arg, _)| *arg == name)
            .map(|(_, value)| value)
    }

    fn count(&self, name: &str) -> Option<u64> {
        match self.get(name)? {
            WarningValue::UInt(v) => Some(*v),
            WarningValue::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "a numeric argument beyond 2^53 is never a count or measure printed here"
    )]
    fn float(&self, name: &str) -> Option<f64> {
        match self.get(name)? {
            WarningValue::Float(v) => Some(*v),
            WarningValue::Int(v) => Some(*v as f64),
            WarningValue::UInt(v) => Some(*v as f64),
            _ => None,
        }
    }
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
impl PtBr {
    fn sddp_warning(&self, code: &str, args: &WarningArgs<'_>) -> Option<String> {
        Some(match code {
            "sddp.training.fused_terminal_slice_missing" => format!(
                "fatia terminal fundida ausente para uma folha terminal External que atende ao \
                 predicado (nó {node}); resolvendo diretamente o PL deste nó filho (preserva a \
                 correção — a captura da simulação forward deveria tê-la preenchido)",
                node = args.get("node")?,
            ),
            "sddp.lp.inert_plant_floor_override" => format!(
                "usina hidrelétrica {id} ({name}): hydro_bounds reduz {field} abaixo da soma de \
                 {field} dos seus grupos de unidades geradoras em {n_stages} {stage_word}, a \
                 começar pelo estágio {first_stage_id}; os mínimos dos grupos de unidades \
                 geradoras continuam valendo, então a sobrescrita não tem efeito — reduza-os em \
                 hydro_unit_group_bounds",
                id = args.get("hydro_id")?,
                name = args.get("hydro_name")?,
                field = args.get("field")?,
                n_stages = args.get("n_stages")?,
                stage_word = plural(args.count("n_stages")?, "estágio", "estágios"),
                first_stage_id = args.get("first_stage_id")?,
            ),
            "sddp.convergence.lower_bound_above_upper_bound" => format!(
                "iteração {iteration}: o limite inferior ({lower_bound}) está acima do limite \
                 superior ({upper_bound}) por uma diferença maior que o ruído numérico, então o \
                 critério de parada `gap` não encerra o treinamento neste cruzamento; os \
                 cruzamentos posteriores não são informados",
                iteration = args.get("iteration")?,
                lower_bound = args.get("lower_bound")?,
                upper_bound = args.get("upper_bound")?,
            ),
            "sddp.setup.inflow_lag_resolution_step" => format!(
                "estágio {stage_id}: as defasagens de afluência passam de meses para trimestres \
                 aqui; os cortes neste estágio avaliam as defasagens de afluência como em um \
                 estágio de resolução única",
                stage_id = args.get("stage_id")?,
            ),
            "sddp.setup.max_active_below_forward_passes" => format!(
                "max_active_per_stage ({max_active}) é menor que forward_passes \
                 ({forward_passes}): em um estágio cujo conjunto de linhas recebe \
                 {forward_passes} {row_word} por iteração, o limite elimina a cada iteração todas \
                 as linhas que esta execução adicionou em uma iteração anterior; as linhas \
                 carregadas de uma política não são afetadas",
                max_active = args.get("max_active")?,
                forward_passes = args.get("forward_passes")?,
                row_word = plural(args.count("forward_passes")?, "linha", "linhas"),
            ),
            "sddp.setup.cost_scale_factor_outside_advisory_range" => format!(
                "modeling.cost_scale_factor ({cost_scale_factor}) está fora da faixa recomendada \
                 [{advisory_min}, {advisory_max}]; isso afeta apenas o condicionamento do PL, não \
                 os resultados em aritmética exata, mas um valor extremo pode alterar quantos \
                 pivôs sem significado econômico são executados antes da otimalidade",
                cost_scale_factor = args.get("cost_scale_factor")?,
                advisory_min = args.get("advisory_min")?,
                advisory_max = args.get("advisory_max")?,
            ),
            "sddp.setup.anticipated_thermal_sub_stage_lead" => format!(
                "usina termelétrica com despacho antecipado {id} ({name}): o estágio {stage} \
                 resulta em uma antecedência de subestágio K=0 (lead_stages == 0 neste \
                 estágio); nenhuma antecipação se aplica e a geração desta usina é despachada \
                 como geração térmica comum, sem restrições",
                id = args.get("thermal_id")?,
                name = args.get("thermal_name")?,
                stage = args.get("stage")?,
            ),
            "sddp.setup.post_study_delivery_without_boundary" => format!(
                "{count} {thermals_resolve} uma entrega destinada ao pós-estudo sem \
                 config.policy.boundary declarado: {thermals} — a entrega é precificada com valor \
                 terminal zero até que uma política de fronteira seja carregada",
                count = args.get("count")?,
                thermals_resolve = plural(
                    args.count("count")?,
                    "usina termelétrica com despacho antecipado resolve",
                    "usinas termelétricas com despacho antecipado resolvem",
                ),
                thermals = args.get("thermals")?,
            ),
            "sddp.setup.training_enumerated_simulation_sampled" => "o treinamento declara seleção \
                 de cenários enumerada, mas a simulação declara amostrada: o limite inferior \
                 exato da enumeração exaustiva do treinamento está disponível, mas as estatísticas \
                 ponderadas da simulação censitária não estão, pois a simulação amostra seus \
                 cenários"
                .to_owned(),
            "sddp.setup.simulation_enumerated_training_sampled" => "a simulação declara seleção \
                 de cenários enumerada, mas o treinamento declara amostrada: as estatísticas \
                 ponderadas da simulação censitária estão disponíveis, mas o limite inferior \
                 exato não está, pois o treinamento amostra seus cenários"
                .to_owned(),
            "sddp.production.fpha_no_turbine_capacity" => format!(
                "a usina hidrelétrica {name} (id={id}) solicita FPHA, mas não tem capacidade de \
                 turbinamento (max_turbined_m3s = {max_turbined_m3s}, max_generation_mw = \
                 {max_generation_mw}); modelando-a com produtibilidade zero",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
                max_turbined_m3s = args.get("max_turbined_m3s")?,
                max_generation_mw = args.get("max_generation_mw")?,
            ),
            "sddp.production.fpha_fit_deviation" => format!(
                "o ajuste da FPHA da usina hidrelétrica {name} (id={id}) (estágio {stage_id}) desvia \
                 {deviation}% da função de produção exata (|Δ| médio {mean} MW, máx {max} MW); a \
                 aproximação por envoltória convexa é ruim aqui — tipicamente uma superfície de \
                 produção fortemente não côncava que nenhuma correção α única consegue acompanhar",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
                stage_id = args.get("stage_id")?,
                deviation = self.num_fixed(args.float("deviation_percent")?, 1),
                mean = self.num_fixed(args.float("mean_abs_mw")?, 1),
                max = self.num_fixed(args.float("max_abs_mw")?, 1),
            ),
            "sddp.production.evaporation_without_geometry" => format!(
                "a usina hidrelétrica {name} (id={id}) tem evaporation_coefficients_mm, mas não \
                 tem dados de geometria em hydro_geometry.parquet; desabilitando a evaporação \
                 para esta usina hidrelétrica",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
            ),
            "sddp.production.evaporation_zero_area" => format!(
                "a usina hidrelétrica {name} (id={id}) tem evaporation_coefficients_mm, mas todos \
                 os valores de area_km2 em hydro_geometry.parquet são zero; desabilitando a \
                 evaporação para esta usina hidrelétrica (área de superfície zero produz \
                 evaporação zero)",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
            ),
            "sddp.solve.stage_lp_hard_generic_constraints" => format!(
                "o PL inviável do estágio {stage} (cenário {scenario}, iteração {iteration}) \
                 contém restrições genéricas sem folga: {constraints}",
                stage = args.get("stage")?,
                scenario = args.get("scenario")?,
                iteration = args.get("iteration")?,
                constraints = args.get("constraints")?,
            ),
            _ => return None,
        })
    }

    fn stochastic_warning(code: &str, args: &WarningArgs<'_>) -> Option<String> {
        Some(match code {
            "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes" => format!(
                "a biblioteca externa de {class} tem menos cenários ({n_scenarios}) do que \
                 simulações forward ({forward_passes}); os cenários serão reutilizados entre as \
                 simulações forward",
                class = args.get("entity_class")?,
                n_scenarios = args.get("n_scenarios")?,
                forward_passes = args.get("forward_passes")?,
            ),
            "stochastic.sampling.fewer_windows_than_forward_passes" => format!(
                "menos janelas ({n_windows}) do que simulações forward ({forward_passes}): a \
                 amostragem histórica repetirá janelas entre as simulações forward",
                n_windows = args.get("n_windows")?,
                forward_passes = args.get("forward_passes")?,
            ),
            "stochastic.sampling.historical_library_fewer_windows_than_forward_passes" => format!(
                "a biblioteca histórica tem menos janelas ({n_windows}) do que simulações forward \
                 ({forward_passes}); as janelas serão reutilizadas entre as simulações forward",
                n_windows = args.get("n_windows")?,
                forward_passes = args.get("forward_passes")?,
            ),
            "stochastic.sampling.out_of_sample_noise_method_not_implemented" => {
                let count = args.count("count")?;
                format!(
                    "a classe '{class}' tem {count} {stages} ruído {methods}, não implementado na \
                     simulação forward; recorrendo ao método de aproximação por média amostral \
                     (SAA) {ids_prefix} {stage_ids}",
                    class = args.get("class")?,
                    stages = plural(
                        count,
                        "estágio forward fora da amostra que seleciona",
                        "estágios forward fora da amostra que selecionam",
                    ),
                    methods = args
                        .get("methods")?
                        .to_string()
                        .split(',')
                        .collect::<Vec<_>>()
                        .join(" ou "),
                    ids_prefix = plural(count, "para o id de estágio", "para os ids de estágio"),
                    stage_ids = args.get("stage_ids")?,
                )
            }
            "stochastic.correlation.jacobi_not_converged" => format!(
                "a decomposição espectral de Jacobi de uma matriz de dimensão {dim} não \
                 convergiu dentro do número máximo de varreduras ({max_sweeps}); norma das \
                 entradas fora da diagonal: {off_diagonal_norm}",
                max_sweeps = args.get("max_sweeps")?,
                dim = args.get("dim")?,
                off_diagonal_norm = args.get("off_diagonal_norm")?,
            ),
            "stochastic.correlation.groups_partially_resolved" => {
                let count = args.count("count")?;
                let groups = decode_partial_groups(&args.get("groups")?.to_string())?;
                if groups.len() as u64 != count {
                    return None;
                }
                format!(
                    "{subject} {list} {verb} apenas parte de suas entidades; somente suas \
                     entidades resolvidas são correlacionadas",
                    subject = plural(count, "o grupo de correlação", "os grupos de correlação"),
                    list = groups
                        .iter()
                        .map(Self::partial_group)
                        .collect::<Vec<_>>()
                        .join(", "),
                    verb = plural(count, "resolve", "resolvem"),
                )
            }
            "stochastic.tree.moment_matching_untouched_coordinates" => {
                let coordinates = args.count("coordinates")?;
                let stages = args.count("stages")?;
                format!(
                    "a correspondência de momentos deixou {coordinates} {coordinate_words} em \
                     {stages} {stage_word}: todas as aberturas são iguais ali",
                    coordinate_words = plural(
                        coordinates,
                        "coordenada de vazão afluente como sorteada",
                        "coordenadas de vazão afluente como sorteadas",
                    ),
                    stage_word = plural(stages, "estágio", "estágios"),
                )
            }
            "stochastic.tree.moment_matching_copy_opening_count_mismatch" => {
                let stages = args.count("stages")?;
                format!(
                    "{stages} {copy_phrase} um estágio de grupo de ruído com número de aberturas \
                     diferente; as aberturas copiadas não têm correspondência de momentos",
                    copy_phrase = plural(stages, "estágio copia", "estágios copiam"),
                )
            }
            "stochastic.tree.external_scenarios_below_branching_factor" => {
                let raw = args.count("raw_scenarios")?;
                format!(
                    "Cenários externos no estágio {stage_id}: {raw} {scenario_word} < \
                     branching_factor {branching_factor}; árvore de aberturas limitada a {raw} \
                     {opening_word}",
                    stage_id = args.get("stage_id")?,
                    scenario_word = plural(raw, "cenário bruto", "cenários brutos"),
                    branching_factor = args.get("branching_factor")?,
                    opening_word = plural(raw, "abertura", "aberturas"),
                )
            }
            "stochastic.tree.historical_windows_below_branching_factor" => {
                let n_windows = args.count("n_windows")?;
                format!(
                    "HistoricalResiduals no estágio {stage_id}: {n_windows} {window_word} < \
                     branching_factor {branching_factor}; árvore de aberturas limitada a \
                     {n_windows} {opening_word}",
                    stage_id = args.get("stage_id")?,
                    window_word = plural(n_windows, "janela histórica", "janelas históricas"),
                    branching_factor = args.get("branching_factor")?,
                    opening_word = plural(n_windows, "abertura", "aberturas"),
                )
            }
            "stochastic.estimation.majority_negative_observations" => format!(
                "a usina hidrelétrica {hydro_id} tem maioria de observações negativas (fração \
                 {negative_fraction}) no período sazonal {season} (incluída na correlação; a \
                 decomposição espectral lida com isso)",
                hydro_id = args.get("hydro_id")?,
                negative_fraction = args.get("negative_fraction")?,
                season = args.get("season")?,
            ),
            "stochastic.estimation.constant_series" => format!(
                "a usina hidrelétrica {hydro_id} tem série constante (valor {value}) no período \
                 sazonal {season} (incluída na correlação; autovalor próximo de zero esperado)",
                hydro_id = args.get("hydro_id")?,
                value = args.get("value")?,
                season = args.get("season")?,
            ),
            "stochastic.estimation.near_zero_standardized_variance" => format!(
                "a usina hidrelétrica {hydro_id} tem variância padronizada de vazão afluente \
                 próxima de zero (desvio padrão {series_std}) no período sazonal {season} \
                 (incluída na correlação; autovalor próximo de zero esperado)",
                hydro_id = args.get("hydro_id")?,
                series_std = args.get("series_std")?,
                season = args.get("season")?,
            ),
            _ => return None,
        })
    }

    fn partial_group(group: &PartialGroup) -> String {
        format!(
            "'{name}' do perfil '{profile}' ({ids} {missing:?} de {class} {verb} ruído)",
            name = group.name,
            profile = group.profile,
            ids = plural(group.missing.len(), "o id", "os ids"),
            missing = group.missing,
            class = group.class.as_str(),
            verb = plural(group.missing.len(), "não tem", "não têm"),
        )
    }

    fn io_warning(&self, code: &str, args: &WarningArgs<'_>) -> Option<String> {
        Some(match code {
            "io.estimation.std_ratio_diverges" => format!(
                "{hydro} período sazonal {season_a}->{season_b}: a razão de desvio padrão diverge \
                 {divergence}x entre o valor do usuário ({user_ratio}) e o estimado ({estimated_ratio})",
                hydro = rendered_entity(&args.get("hydro")?.to_string()),
                season_a = args.get("season_a")?,
                season_b = args.get("season_b")?,
                divergence = self.num_fixed(args.float("divergence")?, 1),
                user_ratio = self.num_fixed(args.float("user_ratio")?, 2),
                estimated_ratio = self.num_fixed(args.float("estimated_ratio")?, 2),
            ),
            _ => return None,
        })
    }
}

impl DiagnosticText for PtBr {
    fn diagnostic(&self, diagnostic: &Diagnostic) -> String {
        match diagnostic {
            Diagnostic::Structural(d) => Self::structural(d),
            Diagnostic::Schema(d) => self.schema(d),
            Diagnostic::Dimensional(d) => Self::dimensional(d),
            Diagnostic::ProductivityResolution(d) => Self::productivity_resolution(d),
            Diagnostic::ScalarParameters(d) => Self::scalar_parameters(d),
            Diagnostic::Referential(d) => Self::referential(d),
            Diagnostic::Hydro(d) => Self::hydro(d),
            Diagnostic::Stages(d) => Self::stages(d),
            Diagnostic::Season(d) => Self::season(d),
            Diagnostic::Thermal(d) => Self::thermal(d),
            Diagnostic::Pumping(d) => Self::pumping(d),
            Diagnostic::BlockBounds(d) => Self::block_bounds(d),
            Diagnostic::BusDeficitOverrides(d) => Self::bus_deficit_overrides(d),
            Diagnostic::Scenarios(d) => Self::scenarios(d),
            Diagnostic::Correlation(d) => Self::correlation(d),
            Diagnostic::Sobol(d) => Self::sobol(d),
            Diagnostic::InflowSeeding(d) => Self::inflow_seeding(d),
            Diagnostic::PostStudyCalendar(d) => Self::post_study_calendar(d),
            Diagnostic::PostStudyFormat(d) => Self::post_study_format(d),
            Diagnostic::TravelTime(d) => Self::travel_time(d),
            Diagnostic::Constraints(d) => Self::constraints(d),
        }
    }

    fn entity(&self, locator: Option<&EntityLocator>, entity: Option<&str>) -> Option<String> {
        locator
            .map(entity_locator)
            .or_else(|| entity.map(str::to_owned))
    }

    fn library_warning(&self, code: &str, args: &[(&'static str, WarningValue)]) -> Option<String> {
        let args = WarningArgs(args);
        self.sddp_warning(code, &args)
            .or_else(|| Self::stochastic_warning(code, &args))
            .or_else(|| self.io_warning(code, &args))
    }
}

impl CommandText for PtBr {
    fn validate_valid_case(
        &self,
        buses: usize,
        hydros: usize,
        thermals: usize,
        lines: usize,
    ) -> String {
        let bus_word = plural(buses, "barramento", "barramentos");
        let line_word = plural(lines, "linha", "linhas");
        format!(
            "Caso válido: {buses} {bus_word}, {hydros} UHE, {thermals} UTE, {lines} {line_word}"
        )
    }

    fn validate_boundary_priced(
        &self,
        boundary_date: impl Display,
        cuts: usize,
        active: usize,
    ) -> String {
        format!(
            "política de fronteira precificada em {boundary_date}: {cuts} {}, {active} {}",
            plural(cuts, "corte", "cortes"),
            plural(active, "ativo", "ativos")
        )
    }

    const VALIDATE_BOUNDARY_DIMENSION_ONLY: &'static str = "carregamento verificado apenas pelas dimensões (manifesto de entidades ausente); sem contagem por família";

    fn validate_boundary_reconciliation(&self, detail: impl Display) -> String {
        format!("reconciliação da política de fronteira: {detail}")
    }

    const BANNER_TAGLINE: &'static str = "Sistemas elétricos de potência em Rust";

    const VERSION_SOLVER_LABEL: &'static str = "solver:      ";
    const VERSION_COMM_LABEL: &'static str = "comunicação: ";
    const VERSION_CODECS_LABEL: &'static str = "codecs:      ";
    const VERSION_ARCH_LABEL: &'static str = "arquitetura: ";
    const VERSION_BUILD_LABEL: &'static str = "compilação:  ";

    fn version_solver(&self, name: impl Display, version: impl Display) -> String {
        format!("{}{name} {version}", Self::VERSION_SOLVER_LABEL)
    }

    fn version_comm(&self, backend: impl Display) -> String {
        format!("{}{backend}", Self::VERSION_COMM_LABEL)
    }

    fn version_codecs(&self, codecs: impl Display) -> String {
        format!("{}{codecs}", Self::VERSION_CODECS_LABEL)
    }

    fn version_arch(&self, arch: impl Display, os: impl Display) -> String {
        format!("{}{arch}-{os}", Self::VERSION_ARCH_LABEL)
    }

    fn version_build(&self, profile: impl Display) -> String {
        format!("{}{profile}", Self::VERSION_BUILD_LABEL)
    }

    fn schema_exported(&self, count: usize, output_dir: impl Display) -> String {
        let exported_word = plural(
            count,
            "arquivo de esquema exportado",
            "arquivos de esquema exportados",
        );
        format!("{count} {exported_word} para {output_dir}")
    }

    const INIT_1DTOY_DESCRIPTION: &'static str = "Sistema hidrotérmico de barramento único, com uma usina hidrelétrica e duas usinas termelétricas, em um horizonte finito de 4 estágios";
    const INIT_1DTOY_CONFIG_DESCRIPTION: &'static str = "Configuração do algoritmo: treinamento (simulações forward, critérios de parada) e parâmetros da simulação";
    const INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION: &'static str = "Condições de contorno: armazenamento inicial do reservatório de cada usina hidrelétrica no início do horizonte de estudo";
    const INIT_1DTOY_PENALTIES_DESCRIPTION: &'static str = "Custos globais de penalidade por violação de restrições (déficit, excesso, vertimento, limites de armazenamento etc.)";
    const INIT_1DTOY_STAGES_DESCRIPTION: &'static str = "Definição do horizonte de estudo: tipo de grafo da política, taxa de desconto, datas dos estágios, patamares de carga e número de cenários";
    const INIT_1DTOY_BUSES_DESCRIPTION: &'static str =
        "Definições dos barramentos elétricos com segmentos de custo de déficit";
    const INIT_1DTOY_HYDROS_DESCRIPTION: &'static str = "Definições das usinas hidrelétricas: limites do reservatório, limites de vazão defluente, modelo da turbina e limites de geração";
    const INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION: &'static str = "Configuração do modelo de produção por (UHE, estágio), com o coeficiente de produtibilidade";
    const INIT_1DTOY_LINES_DESCRIPTION: &'static str =
        "Definições das linhas de transmissão (vazias neste exemplo de barramento único)";
    const INIT_1DTOY_THERMALS_DESCRIPTION: &'static str = "Definições das usinas termelétricas com segmentos de custo por partes e limites de geração";
    const INIT_1DTOY_INFLOW_STATS_DESCRIPTION: &'static str = "Estatísticas sazonais do modelo PAR(p) para a geração de cenários de afluência das UHEs (média, desvio padrão, correlações por defasagem)";
    const INIT_1DTOY_LOAD_STATS_DESCRIPTION: &'static str = "Estatísticas sazonais do modelo PAR(p) para a geração de cenários de carga elétrica (média, desvio padrão, correlações por defasagem)";
    const INIT_NEXT_STEPS: &'static str = "Próximos passos:";

    fn init_created(&self, directory: impl Display, template: impl Display) -> String {
        format!("Diretório do caso {directory} criado a partir do modelo de caso '{template}':")
    }

    const RUN_NOTHING_TO_DO: &'static str =
        "Treinamento desabilitado, simulação desabilitada \u{2014} nada a fazer.";
    const WRITING_TRAINING_OUTPUTS: &'static str =
        "Gravando os arquivos de saída do treinamento...";
    const WRITING_SIMULATION_OUTPUTS: &'static str =
        "Gravando os arquivos de saída da simulação...";

    fn training_failed_partial_outputs(
        &self,
        iterations: u64,
        output_dir: impl Display,
        policy_dir: impl Display,
    ) -> String {
        let iteration_word = plural(iterations, "iteração", "iterações");
        format!(
            "O treinamento falhou após {iterations} {iteration_word}. Arquivos de saída parciais \
             gravados em {output_dir}; a política parcial está em {policy_dir}."
        )
    }

    const POLICY_LOADING_WARM_START: &'static str =
        "Carregando a política anterior para o treinamento com partida a quente (warm-start)...";
    const POLICY_LOADING_RESUME: &'static str =
        "Carregando o checkpoint anterior para a retomada do treinamento...";
    const POLICY_LOADING_SIMULATION_ONLY: &'static str =
        "Treinamento desabilitado. Carregando a política para o modo somente simulação...";

    fn policy_warm_start_loaded(&self, cuts_per_stage: usize) -> String {
        let cut_word = plural(
            cuts_per_stage,
            "corte por estágio carregado",
            "cortes por estágio carregados",
        );
        format!("Partida a quente (warm-start): {cuts_per_stage} {cut_word} da política anterior.")
    }

    fn policy_resume_already_complete(&self, completed: u64, max_iterations: u64) -> String {
        let iteration_word = plural(completed, "iteração", "iterações");
        format!(
            "AVISO: o checkpoint já concluiu {completed} {iteration_word} \
             (max_iterations = {max_iterations}). Nenhum treinamento adicional será executado."
        )
    }

    fn policy_resume_loaded(&self, cuts_per_stage: usize, completed: u64) -> String {
        let cut_word = plural(cuts_per_stage, "corte carregado", "cortes carregados");
        format!(
            "Retomada: {cuts_per_stage} {cut_word} por estágio, \
             retomando a partir da iteração {completed}."
        )
    }

    const EXPORTING_STOCHASTIC_ARTIFACTS: &'static str = "Exportando artefatos estocásticos...";

    fn loading_case(&self, path: impl Display) -> String {
        format!("Carregando o caso: {path}")
    }

    fn boundary_inflow_lag_depth(&self, depth: u32) -> String {
        format!("Política de fronteira: profundidade de defasagem de afluência {depth}")
    }
}

impl HelpText for PtBr {
    const WRITES_VALUE_LISTS: bool = true;
    const ABOUT: &'static str = "Otimização de sistemas elétricos de potência em Rust";
    const COLOR_HELP: &'static str = "Controla a saída colorida ANSI no stdout e no stderr [padrão: auto] [valores possíveis: auto, always, never]";
    const COLOR_LONG_HELP: &'static str = "Controla a saída colorida ANSI no stdout e no stderr.\n\n`always` força a ativação da cor (útil com `mpiexec`, que encaminha a saída por um canal que não é um TTY). `never` desativa toda a cor. `auto` deixa a detecção do terminal decidir.\n\nValores possíveis:\n- auto:   Ativa a cor no stdout e no stderr, em cada um que for um TTY (padrão)\n- always: Sempre emite sequências de escape de cor ANSI, mesmo quando a saída não é um TTY\n- never:  Nunca emite sequências de escape de cor ANSI\n\n[padrão: auto]";
    const COLOR_AUTO_HELP: &'static str =
        "Ativa a cor no stdout e no stderr, em cada um que for um TTY (padrão)";
    const COLOR_ALWAYS_HELP: &'static str =
        "Sempre emite sequências de escape de cor ANSI, mesmo quando a saída não é um TTY";
    const COLOR_NEVER_HELP: &'static str = "Nunca emite sequências de escape de cor ANSI";
    const INIT_ABOUT: &'static str =
        "Gera a estrutura de um novo diretório do caso a partir de um modelo de caso embutido";
    const RUN_ABOUT: &'static str =
        "Carrega um diretório do caso, treina uma política e executa a simulação";
    const VALIDATE_ABOUT: &'static str =
        "Valida um diretório do caso e imprime um relatório de diagnóstico estruturado";
    const SCHEMA_ABOUT: &'static str =
        "Gerencia os arquivos JSON Schema dos tipos de entrada do diretório do caso";
    const VERSION_ABOUT: &'static str =
        "Imprime a versão, o backend do solver e as informações de compilação";
    const RUN_CASE_DIR_HELP: &'static str =
        "Caminho do diretório do caso que contém os arquivos de dados de entrada";
    const RUN_OUTPUT_HELP: &'static str =
        "Diretório de saída dos resultados (padrão: `<CASE_DIR>/output/`)";
    const RUN_QUIET_HELP: &'static str =
        "Suprime o banner e as barras de progresso. Os erros continuam indo para o stderr";
    const RUN_THREADS_HELP: &'static str = "Threads de trabalho por processo (rank MPI) para o processamento paralelo de cenários. O padrão é 1 quando a opção é omitida";
    const RUN_COMM_BACKEND_HELP: &'static str = "Backend de comunicação. `auto` (padrão) seleciona `mpi` quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`) e `local` caso contrário; `local` força a execução em processo único; `mpi` força o backend MPI (requer que o binário tenha sido compilado com a feature `mpi` e iniciado por um lançador MPI) [padrão: auto] [valores possíveis: auto, local, mpi]";
    const RUN_COMM_BACKEND_LONG_HELP: &'static str = "Backend de comunicação. `auto` (padrão) seleciona `mpi` quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`) e `local` caso contrário; `local` força a execução em processo único; `mpi` força o backend MPI (requer que o binário tenha sido compilado com a feature `mpi` e iniciado por um lançador MPI).\n\nValores possíveis:\n- auto:  Detecção automática (padrão): o backend MPI quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`); caso contrário, o backend local\n- local: Backend local de processo único\n- mpi:   Backend MPI; requer que o binário tenha sido compilado com a feature `mpi`\n\n[padrão: auto]";
    const COMM_BACKEND_AUTO_HELP: &'static str = "Detecção automática (padrão): o backend MPI quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`); caso contrário, o backend local";
    const COMM_BACKEND_LOCAL_HELP: &'static str = "Backend local de processo único";
    const COMM_BACKEND_MPI_HELP: &'static str =
        "Backend MPI; requer que o binário tenha sido compilado com a feature `mpi`";
    const VALIDATE_CASE_DIR_HELP: &'static str = "Caminho do diretório do caso a validar";
    const VALIDATE_JSON_HELP: &'static str = "Emite o resultado da reconciliação da fronteira como um único objeto JSON no stdout, em vez do relatório legível por humanos";
    const VALIDATE_OUTPUT_HELP: &'static str = "Diretório de saída com a política contra a qual é verificado o carregamento configurado de partida a quente (warm-start), de retomada ou do modo somente simulação (padrão: `<CASE_DIR>/output/`, como em `novomodelo run`)";
    const INIT_TEMPLATE_HELP: &'static str =
        "Nome do modelo de caso a partir do qual gerar a estrutura (por exemplo `1dtoy`)";
    const INIT_LIST_HELP: &'static str = "Lista todos os modelos de caso disponíveis e encerra";
    const INIT_FORCE_HELP: &'static str =
        "Sobrescreve os arquivos existentes no diretório de destino";
    const INIT_DIRECTORY_HELP: &'static str =
        "Diretório de destino em que os arquivos do modelo de caso serão gravados";
    const SCHEMA_EXPORT_ABOUT: &'static str =
        "Exporta os arquivos JSON Schema de todos os tipos de entrada para um diretório";
    const SCHEMA_OUTPUT_DIR_HELP: &'static str =
        "Diretório em que os arquivos de esquema serão gravados [padrão: .]";
    const SCHEMA_OUTPUT_DIR_LONG_HELP: &'static str = "Diretório em que os arquivos de esquema serão gravados.\n\nO diretório é criado se não existir. Os arquivos de esquema existentes são sobrescritos sem pedir confirmação (os esquemas são gerados, não editados à mão).\n\n[padrão: .]";
    const USAGE_HEADING: &'static str = "Uso";
    const ARGUMENTS_HEADING: &'static str = "Argumentos";
    const OPTIONS_HEADING: &'static str = "Opções";
    const COMMANDS_HEADING: &'static str = "Comandos";
    const HELP_FLAG_HELP: &'static str = "Imprime a ajuda (veja mais com '--help')";
    const HELP_FLAG_LONG_HELP: &'static str = "Imprime a ajuda (veja um resumo com '-h')";
    const HELP_SUBCOMMAND_ABOUT: &'static str =
        "Imprime esta mensagem ou a ajuda do(s) subcomando(s) informado(s)";
    const HELP_SUBCOMMAND_ARG_HELP: &'static str = "Imprime a ajuda do(s) subcomando(s)";
}
