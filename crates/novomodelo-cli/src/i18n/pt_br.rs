//! Brazilian Portuguese terminal text; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

use std::fmt::Display;

use super::en::En;
use super::{NumberText, SummaryText};

/// The Brazilian Portuguese locale.
#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct PtBr;

impl NumberText for PtBr {
    fn num_sci(&self, v: f64) -> String {
        En.num_sci(v)
    }

    fn num_fixed(&self, v: f64, decimals: usize) -> String {
        En.num_fixed(v, decimals)
    }
}

impl SummaryText for PtBr {
    const EXECUTION_HEADER: &'static str = En::EXECUTION_HEADER;
    const EXECUTION_SOLVER_LABEL: &'static str = En::EXECUTION_SOLVER_LABEL;
    const EXECUTION_BACKEND_LABEL: &'static str = En::EXECUTION_BACKEND_LABEL;
    const EXECUTION_HOST_LABEL: &'static str = En::EXECUTION_HOST_LABEL;
    const EXECUTION_THREADS_LABEL: &'static str = En::EXECUTION_THREADS_LABEL;
    const EXECUTION_LAYOUT_LABEL: &'static str = En::EXECUTION_LAYOUT_LABEL;
    const EXECUTION_SLURM_LABEL: &'static str = En::EXECUTION_SLURM_LABEL;
    const EXECUTION_BACKEND_LOCAL: &'static str = En::EXECUTION_BACKEND_LOCAL;

    fn execution_solver(&self, name: impl Display, version: Option<impl Display>) -> String {
        En.execution_solver(name, version)
    }

    fn execution_backend(&self, detail: impl Display) -> String {
        En.execution_backend(detail)
    }

    fn execution_mpi(&self, runtime: Option<(impl Display, impl Display)>) -> String {
        En.execution_mpi(runtime)
    }

    fn execution_host(&self, host: impl Display) -> String {
        En.execution_host(host)
    }

    fn execution_threads(&self, n_threads: usize) -> String {
        En.execution_threads(n_threads)
    }

    fn execution_threads_per_rank(
        &self,
        thread_level: Option<impl Display>,
        n_threads: usize,
    ) -> String {
        En.execution_threads_per_rank(thread_level, n_threads)
    }

    fn execution_layout_single_host(&self, world_size: usize, host: impl Display) -> String {
        En.execution_layout_single_host(world_size, host)
    }

    fn execution_layout_multi_host(&self, world_size: usize, num_hosts: usize) -> String {
        En.execution_layout_multi_host(world_size, num_hosts)
    }

    fn execution_host_ranks(
        &self,
        hostname: impl Display,
        ranks: impl Display,
        count: usize,
    ) -> String {
        En.execution_host_ranks(hostname, ranks, count)
    }

    fn execution_slurm(
        &self,
        job_id: impl Display,
        node_list: Option<impl Display>,
        cpus_per_task: Option<u32>,
    ) -> String {
        En.execution_slurm(job_id, node_list, cpus_per_task)
    }

    const HYDRO_MODELS_HEADER: &'static str = En::HYDRO_MODELS_HEADER;
    const HYDRO_PRODUCTION_LABEL: &'static str = En::HYDRO_PRODUCTION_LABEL;
    const HYDRO_EVAPORATION_LABEL: &'static str = En::HYDRO_EVAPORATION_LABEL;

    fn hydro_production(&self, n_constant: usize, n_fpha: usize, total_planes: usize) -> String {
        En.hydro_production(n_constant, n_fpha, total_planes)
    }

    fn hydro_evaporation(&self, n_linearized: usize, n_without: usize) -> String {
        En.hydro_evaporation(n_linearized, n_without)
    }

    const SETUP_HEADER: &'static str = En::SETUP_HEADER;
    const SETUP_LOAD_LABEL: &'static str = En::SETUP_LOAD_LABEL;
    const SETUP_STOCHASTIC_FIT_LABEL: &'static str = En::SETUP_STOCHASTIC_FIT_LABEL;
    const SETUP_PRODUCTION_FIT_LABEL: &'static str = En::SETUP_PRODUCTION_FIT_LABEL;
    const SETUP_EVAPORATION_FIT_LABEL: &'static str = En::SETUP_EVAPORATION_FIT_LABEL;
    const SETUP_BROADCAST_LABEL: &'static str = En::SETUP_BROADCAST_LABEL;

    fn setup_load(&self, duration: impl Display) -> String {
        En.setup_load(duration)
    }

    fn setup_stochastic_fit(&self, duration: impl Display) -> String {
        En.setup_stochastic_fit(duration)
    }

    fn setup_production_fit(&self, duration: impl Display) -> String {
        En.setup_production_fit(duration)
    }

    fn setup_evaporation_fit(&self, duration: impl Display) -> String {
        En.setup_evaporation_fit(duration)
    }

    fn setup_broadcast(&self, duration: impl Display) -> String {
        En.setup_broadcast(duration)
    }

    const PROVENANCE_HEADER: &'static str = En::PROVENANCE_HEADER;
    const PROVENANCE_ESTIMATION_PATH_LABEL: &'static str = En::PROVENANCE_ESTIMATION_PATH_LABEL;
    const PROVENANCE_SEASONAL_STATS_LABEL: &'static str = En::PROVENANCE_SEASONAL_STATS_LABEL;
    const PROVENANCE_AR_COEFFICIENTS_LABEL: &'static str = En::PROVENANCE_AR_COEFFICIENTS_LABEL;
    const PROVENANCE_CORRELATION_LABEL: &'static str = En::PROVENANCE_CORRELATION_LABEL;
    const PROVENANCE_OPENING_TREE_LABEL: &'static str = En::PROVENANCE_OPENING_TREE_LABEL;

    fn provenance_estimation_path(&self, path: impl Display) -> String {
        En.provenance_estimation_path(path)
    }

    fn provenance_seasonal_stats(&self, source: impl Display) -> String {
        En.provenance_seasonal_stats(source)
    }

    fn provenance_ar_coefficients(
        &self,
        source: impl Display,
        method: Option<impl Display>,
        max_order: Option<usize>,
    ) -> String {
        En.provenance_ar_coefficients(source, method, max_order)
    }

    fn provenance_correlation(&self, source: impl Display) -> String {
        En.provenance_correlation(source)
    }

    fn provenance_opening_tree(&self, source: impl Display) -> String {
        En.provenance_opening_tree(source)
    }

    const BOUNDARY_HEADER: &'static str = En::BOUNDARY_HEADER;
    const BOUNDARY_CUTS_LOADED_LABEL: &'static str = En::BOUNDARY_CUTS_LOADED_LABEL;
    const BOUNDARY_SOURCE_LABEL: &'static str = En::BOUNDARY_SOURCE_LABEL;
    const BOUNDARY_RECONCILIATION_LABEL: &'static str = En::BOUNDARY_RECONCILIATION_LABEL;
    const BOUNDARY_DIMENSION_ONLY: &'static str = En::BOUNDARY_DIMENSION_ONLY;

    fn boundary_cuts_loaded(&self, loaded: usize, boundary_date: impl Display) -> String {
        En.boundary_cuts_loaded(loaded, boundary_date)
    }

    fn boundary_source(&self, path: impl Display) -> String {
        En.boundary_source(path)
    }

    fn boundary_reconciliation(&self, detail: impl Display) -> String {
        En.boundary_reconciliation(detail)
    }

    fn boundary_tally(
        &self,
        copied: usize,
        fanned_out: usize,
        filled_from_storage: usize,
        defaulted_to_zero: usize,
        dropped: usize,
    ) -> String {
        En.boundary_tally(
            copied,
            fanned_out,
            filled_from_storage,
            defaulted_to_zero,
            dropped,
        )
    }
}
