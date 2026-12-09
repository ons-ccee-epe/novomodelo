//! English terminal text.

use std::fmt::Display;

use super::{NumberText, SummaryText};

/// The English locale.
#[cfg_attr(
    feature = "pt-br",
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct En;

impl NumberText for En {
    fn num_sci(&self, v: f64) -> String {
        format!("{v:.5e}")
    }

    fn num_fixed(&self, v: f64, decimals: usize) -> String {
        format!("{v:.decimals$}")
    }
}

impl SummaryText for En {
    const EXECUTION_HEADER: &'static str = "Execution";
    const EXECUTION_SOLVER_LABEL: &'static str = "  Solver:    ";
    const EXECUTION_BACKEND_LABEL: &'static str = "  Backend:   ";
    const EXECUTION_HOST_LABEL: &'static str = "  Host:      ";
    const EXECUTION_THREADS_LABEL: &'static str = "  Threads:   ";
    const EXECUTION_LAYOUT_LABEL: &'static str = "  Layout:    ";
    const EXECUTION_SLURM_LABEL: &'static str = "  SLURM:     ";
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
        let thread_word = if n_threads == 1 {
            "rayon thread"
        } else {
            "rayon threads"
        };
        format!("{}{n_threads} {thread_word}", Self::EXECUTION_THREADS_LABEL)
    }

    fn execution_threads_per_rank(
        &self,
        thread_level: Option<impl Display>,
        n_threads: usize,
    ) -> String {
        let thread_word = if n_threads == 1 {
            "rayon thread"
        } else {
            "rayon threads"
        };
        match thread_level {
            Some(level) => format!(
                "{}{level}, {n_threads} {thread_word} per rank",
                Self::EXECUTION_THREADS_LABEL
            ),
            None => format!(
                "{}{n_threads} {thread_word} per rank",
                Self::EXECUTION_THREADS_LABEL
            ),
        }
    }

    fn execution_layout_single_host(&self, world_size: usize, host: impl Display) -> String {
        let rank_word = if world_size == 1 { "rank" } else { "ranks" };
        format!(
            "{}{world_size} {rank_word} on {host}",
            Self::EXECUTION_LAYOUT_LABEL
        )
    }

    fn execution_layout_multi_host(&self, world_size: usize, num_hosts: usize) -> String {
        let rank_word = if world_size == 1 { "rank" } else { "ranks" };
        format!(
            "{}{world_size} {rank_word} across {num_hosts} nodes",
            Self::EXECUTION_LAYOUT_LABEL
        )
    }

    fn execution_host_ranks(
        &self,
        hostname: impl Display,
        ranks: impl Display,
        count: usize,
    ) -> String {
        let rank_count_word = if count == 1 { "rank" } else { "ranks" };
        format!("    {hostname}: ranks {ranks}  ({count} {rank_count_word})")
    }

    fn execution_slurm(
        &self,
        job_id: impl Display,
        node_list: Option<impl Display>,
        cpus_per_task: Option<u32>,
    ) -> String {
        let mut slurm_parts: Vec<String> = vec![format!("job {job_id}")];
        if let Some(node_list) = node_list {
            slurm_parts.push(format!("nodes {node_list}"));
        }
        if let Some(cpus) = cpus_per_task {
            slurm_parts.push(format!("{cpus} CPUs/task"));
        }
        format!("{}{}", Self::EXECUTION_SLURM_LABEL, slurm_parts.join(", "))
    }

    const HYDRO_MODELS_HEADER: &'static str = "Hydro models";
    const HYDRO_PRODUCTION_LABEL: &'static str = "  Production:    ";
    const HYDRO_EVAPORATION_LABEL: &'static str = "  Evaporation:   ";

    fn hydro_production(&self, n_constant: usize, n_fpha: usize, total_planes: usize) -> String {
        let detail = match (n_constant, n_fpha) {
            (0, 0) => "0 hydros".to_string(),
            (n_const, 0) => format!("{n_const} constant"),
            (0, n_fpha) => format!("{n_fpha} FPHA ({total_planes} planes)"),
            (n_const, n_fpha) => {
                format!("{n_fpha} FPHA ({total_planes} planes), {n_const} constant")
            }
        };
        format!("{}{detail}", Self::HYDRO_PRODUCTION_LABEL)
    }

    fn hydro_evaporation(&self, n_linearized: usize, n_without: usize) -> String {
        format!(
            "{}{n_linearized} linearized, {n_without} without",
            Self::HYDRO_EVAPORATION_LABEL
        )
    }

    const SETUP_HEADER: &'static str = "Setup";
    const SETUP_LOAD_LABEL: &'static str = "  Load:            ";
    const SETUP_STOCHASTIC_FIT_LABEL: &'static str = "  Stochastic fit:  ";
    const SETUP_PRODUCTION_FIT_LABEL: &'static str = "  Production fit:  ";
    const SETUP_EVAPORATION_FIT_LABEL: &'static str = "  Evaporation fit: ";
    const SETUP_BROADCAST_LABEL: &'static str = "  Broadcast:       ";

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

    const PROVENANCE_HEADER: &'static str = "Model provenance";
    const PROVENANCE_ESTIMATION_PATH_LABEL: &'static str = "  Estimation path: ";
    const PROVENANCE_SEASONAL_STATS_LABEL: &'static str = "  Seasonal stats:  ";
    const PROVENANCE_AR_COEFFICIENTS_LABEL: &'static str = "  AR coefficients: ";
    const PROVENANCE_CORRELATION_LABEL: &'static str = "  Correlation:     ";
    const PROVENANCE_OPENING_TREE_LABEL: &'static str = "  Opening tree:    ";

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
            (Some(method), Some(max_order)) => format!(" ({method}, max order {max_order})"),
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

    const BOUNDARY_HEADER: &'static str = "Boundary policy";
    const BOUNDARY_CUTS_LOADED_LABEL: &'static str = "  Cuts loaded:    ";
    const BOUNDARY_SOURCE_LABEL: &'static str = "  Source:         ";
    const BOUNDARY_RECONCILIATION_LABEL: &'static str = "  Reconciliation: ";
    const BOUNDARY_DIMENSION_ONLY: &'static str = "dimension-only load (entity manifest absent)";

    fn boundary_cuts_loaded(&self, loaded: usize, boundary_date: impl Display) -> String {
        format!(
            "{}{loaded} (priced at {boundary_date})",
            Self::BOUNDARY_CUTS_LOADED_LABEL
        )
    }

    fn boundary_source(&self, path: impl Display) -> String {
        format!("{}{path}", Self::BOUNDARY_SOURCE_LABEL)
    }

    fn boundary_reconciliation(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::BOUNDARY_RECONCILIATION_LABEL)
    }

    fn boundary_tally(
        &self,
        copied: usize,
        fanned_out: usize,
        filled_from_storage: usize,
        defaulted_to_zero: usize,
        dropped: usize,
    ) -> String {
        format!(
            "{copied} copied, {fanned_out} fanned out, {filled_from_storage} filled from storage, {defaulted_to_zero} defaulted to 0.0, {dropped} dropped"
        )
    }
}
