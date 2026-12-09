//! Cross-locale checks of the terminal text catalog.

use std::collections::BTreeSet;

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{ErrorText, NumberText, ProgressText, SummaryText};

struct Case {
    name: &'static str,
    en: String,
    pt: String,
}

macro_rules! constant {
    ($name:ident) => {
        Case {
            name: stringify!($name),
            en: En::$name.to_string(),
            pt: PtBr::$name.to_string(),
        }
    };
}

macro_rules! method {
    ($name:ident($($arg:expr),*)) => {
        Case {
            name: stringify!($name),
            en: En.$name($($arg),*),
            pt: PtBr.$name($($arg),*),
        }
    };
}

const COVERED_TRAITS: &[&str] = &["NumberText", "ProgressText", "SummaryText"];

const IDENTICAL_ALLOWED: &[(&str, &str)] = &[
    ("num_sci", "both locales share the numeric format"),
    ("num_fixed", "both locales share the numeric format"),
    (
        "EXECUTION_BACKEND_LOCAL",
        "the backend name is the same word in both languages",
    ),
    (
        "execution_mpi",
        "runtime library and standard versions are verbatim identifiers",
    ),
    (
        "TRAINING_SERIAL_ALLREDUCE_LABEL",
        "MPI operation name, kept verbatim",
    ),
    (
        "output_write_duration",
        "number and unit only, no translatable word",
    ),
    (
        "EXECUTION_SOLVER_LABEL",
        "\"Solver\" is kept verbatim by the glossary",
    ),
    (
        "EXECUTION_BACKEND_LABEL",
        "\"Backend\" is kept verbatim by the glossary",
    ),
    (
        "EXECUTION_HOST_LABEL",
        "\"Host\" is spelled the same in Portuguese",
    ),
    (
        "EXECUTION_THREADS_LABEL",
        "\"Threads\" is spelled the same in Portuguese",
    ),
    (
        "EXECUTION_SLURM_LABEL",
        "\"SLURM\" is the scheduler name, kept verbatim",
    ),
    (
        "TRAINING_GAP_LABEL",
        "\"Gap\" is kept verbatim by the glossary",
    ),
    (
        "TRAINING_TIME_SPLIT_BACKWARD_PREFIX",
        "\"Backward\" is kept verbatim by the glossary",
    ),
    (
        "TRAINING_TIME_SPLIT_SERIAL_PREFIX",
        "\"Serial\" is spelled the same in Portuguese",
    ),
    (
        "execution_solver",
        "the Solver label plus verbatim solver name and version",
    ),
    (
        "execution_backend",
        "the Backend label plus a verbatim backend detail",
    ),
    ("execution_host", "the Host label plus a verbatim host name"),
    (
        "training_time_split_backward",
        "the Backward prefix plus verbatim durations",
    ),
    (
        "training_time_split_serial",
        "the Serial prefix plus verbatim durations",
    ),
    ("GAP_LABEL", "\"gap\" is kept verbatim by the glossary"),
    (
        "FWD_LABEL",
        "\"fwd\" abbreviates \"forward\", kept verbatim by the glossary",
    ),
    (
        "BWD_LABEL",
        "\"bwd\" abbreviates \"backward\", kept verbatim by the glossary",
    ),
];

fn number_cases() -> Vec<Case> {
    vec![method!(num_sci(1.5e6)), method!(num_fixed(2.5, 1))]
}

fn progress_cases() -> Vec<Case> {
    vec![
        constant!(TRAINING_TEMPLATE),
        constant!(SIMULATION_TEMPLATE),
        constant!(LB_LABEL),
        constant!(UB_LABEL),
        constant!(GAP_LABEL),
        constant!(FWD_LABEL),
        constant!(BWD_LABEL),
        constant!(LP_AVG_LABEL),
        constant!(TRAINING_BAR_STARTING),
        constant!(BAR_DONE),
        method!(simulation_bar_starting(4, 8)),
        method!(iteration_status(1.5e7, 2.5e7, 9.0, 80, 100)),
        method!(training_bar_finished(105.0, 106.0)),
        method!(lp_avg(1.4)),
        method!(training_log_starting(128)),
        method!(simulation_log_starting(100, 4, 8)),
        method!(training_log_prefix(3, 128)),
        method!(training_log_line(3, 128, "status", "[00:00:01]")),
        method!(simulation_log_line(3, 100, "PL média: 1.4ms", "[00:00:01]")),
    ]
}

fn execution_cases() -> Vec<Case> {
    vec![
        constant!(EXECUTION_HEADER),
        constant!(EXECUTION_SOLVER_LABEL),
        constant!(EXECUTION_BACKEND_LABEL),
        constant!(EXECUTION_HOST_LABEL),
        constant!(EXECUTION_THREADS_LABEL),
        constant!(EXECUTION_LAYOUT_LABEL),
        constant!(EXECUTION_SLURM_LABEL),
        constant!(EXECUTION_BACKEND_LOCAL),
        method!(execution_solver("CLP", Some("1.17.9"))),
        method!(execution_backend("local")),
        method!(execution_mpi(Some(("MPICH 4.2.1", "MPI 4.1")))),
        method!(execution_host("node-a")),
        method!(execution_threads(4)),
        method!(execution_threads_per_rank(Some("Funneled"), 8)),
        method!(execution_layout_single_host(1, "node-a")),
        method!(execution_layout_multi_host(4, 2)),
        method!(execution_host_ranks("node-a", "0-2", 3)),
        method!(execution_slurm("123456", Some("node-[a-b]"), Some(8))),
    ]
}

fn hydro_cases() -> Vec<Case> {
    vec![
        constant!(HYDRO_MODELS_HEADER),
        constant!(HYDRO_PRODUCTION_LABEL),
        constant!(HYDRO_EVAPORATION_LABEL),
        method!(hydro_production(2, 2, 10)),
        method!(hydro_evaporation(3, 1)),
    ]
}

fn setup_cases() -> Vec<Case> {
    vec![
        constant!(SETUP_HEADER),
        constant!(SETUP_LOAD_LABEL),
        constant!(SETUP_STOCHASTIC_FIT_LABEL),
        constant!(SETUP_PRODUCTION_FIT_LABEL),
        constant!(SETUP_EVAPORATION_FIT_LABEL),
        constant!(SETUP_BROADCAST_LABEL),
        method!(setup_load("1.2s")),
        method!(setup_stochastic_fit("500ms")),
        method!(setup_production_fit("2.0s")),
        method!(setup_evaporation_fit("0ms")),
        method!(setup_broadcast("100ms")),
    ]
}

fn provenance_cases() -> Vec<Case> {
    vec![
        constant!(PROVENANCE_HEADER),
        constant!(PROVENANCE_ESTIMATION_PATH_LABEL),
        constant!(PROVENANCE_SEASONAL_STATS_LABEL),
        constant!(PROVENANCE_AR_COEFFICIENTS_LABEL),
        constant!(PROVENANCE_CORRELATION_LABEL),
        constant!(PROVENANCE_OPENING_TREE_LABEL),
        constant!(PROVENANCE_AR_MAX_ORDER_LABEL),
        method!(provenance_estimation_path("full_estimation")),
        method!(provenance_seasonal_stats("estimated")),
        method!(provenance_ar_coefficients(
            "estimated",
            Some("PACF"),
            Some(6)
        )),
        method!(provenance_correlation("estimated")),
        method!(provenance_opening_tree("estimated")),
    ]
}

fn boundary_cases() -> Vec<Case> {
    vec![
        constant!(BOUNDARY_HEADER),
        constant!(BOUNDARY_CUTS_LOADED_LABEL),
        constant!(BOUNDARY_SOURCE_LABEL),
        constant!(BOUNDARY_RECONCILIATION_LABEL),
        constant!(BOUNDARY_DIMENSION_ONLY),
        method!(boundary_cuts_loaded(10_000, "2031-12-01")),
        method!(boundary_source("/case/boundary")),
        method!(boundary_reconciliation("2184 copied")),
        method!(boundary_tally(2184, 7, 3, 5, 2)),
    ]
}

fn training_constant_cases() -> Vec<Case> {
    vec![
        constant!(TRAINING_COMPLETE_PREFIX),
        constant!(TRAINING_LOWER_BOUND_LABEL),
        constant!(TRAINING_UPPER_BOUND_LABEL),
        constant!(TRAINING_GAP_LABEL),
        constant!(TRAINING_GAP_STARTED_AT),
        constant!(TRAINING_POLICY_ROWS_LABEL),
        constant!(TRAINING_POLICY_PER_STAGE_UNIT),
        constant!(TRAINING_POLICY_LOADED_BOUNDARY_LABEL),
        constant!(TRAINING_ROWS_IN_LP_LABEL),
        constant!(LP_SOLVES_LABEL),
        constant!(TRAINING_AVG_ITER_LABEL),
        constant!(TRAINING_TIME_SPLIT_FORWARD_PREFIX),
        constant!(TRAINING_TIME_SPLIT_BACKWARD_PREFIX),
        constant!(TRAINING_TIME_SPLIT_SERIAL_PREFIX),
        constant!(TRAINING_PHASE_SOLVE_LABEL),
        constant!(TRAINING_PHASE_WAIT_LABEL),
        constant!(TRAINING_SERIAL_ALLREDUCE_LABEL),
        constant!(TRAINING_SERIAL_SYNC_LABEL),
    ]
}

fn training_method_cases() -> Vec<Case> {
    vec![
        method!(training_complete("3m 42s")),
        method!(training_iterations(38, "converged at iter 38")),
        method!(training_converged_at(38)),
        method!(training_lower_bound(100.0)),
        method!(training_upper_bound(105.0, 2.5)),
        method!(training_gap(4.8, Some(28.0))),
        method!(training_policy_rows(480, 1200, 100, Some(12.0))),
        method!(training_rows_in_lp(12.0, 18, 120)),
        method!(lp_solves(36_000, 35_900, 100, 0)),
        method!(training_avg_iter(5842.0)),
        method!(training_time_split_forward("15.0s", "7%", "")),
        method!(training_time_split_backward("20.0s", "9%", "")),
        method!(training_time_split_serial("3m 7s", "84%", "")),
        method!(training_phase_solve_wait("12.0s", "3.0s", "20%")),
        method!(training_serial_breakdown(
            "500ms",
            "300ms",
            Some("100ms"),
            Some("200ms"),
            "3m 6s"
        )),
    ]
}

fn simulation_cases() -> Vec<Case> {
    vec![
        constant!(SIMULATION_COMPLETE_PREFIX),
        constant!(SIMULATION_EXPECTED_COST_LABEL),
        constant!(SIMULATION_EXPECTED_COST_STD),
        constant!(SIMULATION_AVG_SCENARIO_LABEL),
        constant!(SIMULATION_TIME_SPLIT_SOLVER_PREFIX),
        constant!(SIMULATION_TIME_SPLIT_OTHER_PREFIX),
        method!(simulation_complete("12.3s")),
        method!(simulation_scenarios(100)),
        method!(simulation_completed_failed(98, 2)),
        method!(simulation_expected_cost(1.5e6, 3.5e5, 2.5e5)),
        method!(simulation_avg_scenario(0.4)),
        method!(simulation_time_split_solver("600ms", 75.0)),
        method!(simulation_time_split_other("200ms", 25.0)),
        constant!(OUTPUT_WRITTEN_LABEL),
        method!(output_write_duration(1.2)),
    ]
}

fn error_cases() -> Vec<Case> {
    vec![
        constant!(ERROR_LABEL),
        constant!(WARNING_LABEL),
        constant!(VALIDATE_HINT),
        constant!(IO_HINT),
        constant!(SOLVER_HINT),
        constant!(INTERNAL_HINT),
        constant!(REPORT_HINT),
        constant!(PEER_FAILURE_MESSAGE),
        constant!(PEER_FAILURE_CONTEXT),
        method!(io_error("system/hydros.json", "not found")),
        method!(backend_error("unknown communication backend 'foobar'")),
        method!(checkpoint_write_prefix(2)),
        method!(lp_infeasible(12, 3, 47)),
        method!(wire_version_mismatch(3, 4)),
        method!(sim_lp_infeasible(5, 3, "primal infeasible")),
        method!(sim_solver_error(10, 7, "numerical difficulties")),
        method!(validation_header(1, 2, "/case/dir")),
        method!(validate_serialize_error("boom")),
        method!(case_dir_not_found("/case/dir")),
    ]
}

fn summary_cases() -> Vec<Case> {
    [
        execution_cases(),
        hydro_cases(),
        setup_cases(),
        provenance_cases(),
        boundary_cases(),
        training_constant_cases(),
        training_method_cases(),
        simulation_cases(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn cases_for(trait_name: &str) -> Vec<Case> {
    match trait_name {
        "NumberText" => Some(number_cases()),
        "ProgressText" => Some(progress_cases()),
        "SummaryText" => Some(summary_cases()),
        _ => None,
    }
    .expect("every covered trait has a case helper")
}

fn pt_br_item_names(source: &str, trait_name: &str) -> BTreeSet<String> {
    let header = format!("impl {trait_name} for PtBr {{");
    source
        .lines()
        .skip_while(|line| *line != header)
        .skip(1)
        .take_while(|line| *line != "}")
        .filter_map(|line| {
            let rest = line
                .strip_prefix("    const ")
                .or_else(|| line.strip_prefix("    fn "))?;
            Some(
                rest.chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect(),
            )
        })
        .collect()
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn pt_br_differs_from_en() {
    // ErrorText joins COVERED_TRAITS once its command messages are translated.
    let covered = COVERED_TRAITS
        .iter()
        .flat_map(|name| cases_for(name).into_iter().map(move |case| (*name, case)));
    let core_errors = error_cases().into_iter().map(|case| ("ErrorText", case));
    for (trait_name, case) in covered.chain(core_errors) {
        if IDENTICAL_ALLOWED.iter().any(|(name, _)| *name == case.name) {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&case.en),
            collapse_whitespace(&case.pt),
            "{} ({trait_name}): the Portuguese text equals the English text",
            case.name
        );
    }
}

#[test]
fn pt_br_leak_cases_cover_every_item() {
    let source = include_str!("i18n/pt_br.rs");
    let mut seen_across_traits = BTreeSet::new();
    for trait_name in COVERED_TRAITS {
        let names: Vec<&str> = cases_for(trait_name).iter().map(|case| case.name).collect();
        let case_names: BTreeSet<&str> = names.iter().copied().collect();
        assert_eq!(
            names.len(),
            case_names.len(),
            "{trait_name}: duplicate case names"
        );
        let item_names = pt_br_item_names(source, trait_name);
        let items: BTreeSet<&str> = item_names.iter().map(String::as_str).collect();
        assert_eq!(
            case_names, items,
            "{trait_name}: leak cases and `impl {trait_name} for PtBr` items differ"
        );
        for name in case_names {
            assert!(
                seen_across_traits.insert(name),
                "{name} has a case in more than one trait"
            );
        }
    }
}

#[test]
fn pt_br_typed_renders_keep_verbatim_values() {
    let wire = PtBr.wire_version_mismatch(3, 4);
    assert!(wire.contains("encoded=3"), "{wire}");
    assert!(wire.contains("expected=4"), "{wire}");
    let infeasible = PtBr.sim_lp_infeasible(5, 3, "primal infeasible");
    assert!(infeasible.contains("primal infeasible"), "{infeasible}");
    let solver = PtBr.sim_solver_error(10, 7, "numerical difficulties");
    assert!(solver.contains("numerical difficulties"), "{solver}");
}

#[test]
fn progress_bar_labels_align_in_both_locales() {
    let bar_column = |template: &str| {
        let bar = template.find("{bar").expect("template has a bar");
        template[..bar].chars().count()
    };
    assert_eq!(
        bar_column(En::TRAINING_TEMPLATE),
        bar_column(En::SIMULATION_TEMPLATE)
    );
    assert_eq!(
        bar_column(PtBr::TRAINING_TEMPLATE),
        bar_column(PtBr::SIMULATION_TEMPLATE)
    );
}

#[test]
fn pt_br_text_is_precomposed() {
    let source = include_str!("i18n/pt_br.rs");
    assert!(
        !source.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c)),
        "pt_br.rs contains a combining accent; write precomposed characters"
    );
}
