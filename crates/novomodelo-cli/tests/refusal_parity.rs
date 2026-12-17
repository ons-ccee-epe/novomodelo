//! Table-driven parity between `novomodelo validate` and `novomodelo run` refusals.
//!
//! One table, three outcomes: each `ParityRow` in `ROWS` mutates a committed
//! example, declares its `Outcome` (bracketed refusal, plain refusal or
//! warning) and a message fragment, and both commands must report the same
//! line from the outcome's anchor onward. Add a row here and in
//! `crates/novomodelo-python/tests/test_refusal_parity.py`; the checker does not
//! change when rows are added.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};
use tempfile::TempDir;

mod common;
use common::golden::{Rule, assert_golden, normalize, render_cases};
use common::i18n::{Active as T, ErrorText};
use common::{
    case_dir, copy_dir_recursive, novomodelo, novomodelo_scrubbed, restamp_policy_version,
};

enum Outcome {
    BracketedRefusal { kind: &'static str },
    PlainRefusal,
    Warning,
}

impl Outcome {
    fn exit_code(&self) -> i32 {
        match self {
            Outcome::BracketedRefusal { .. } | Outcome::PlainRefusal => 1,
            Outcome::Warning => 0,
        }
    }

    fn anchor(&self, fragment: &str) -> String {
        match self {
            Outcome::BracketedRefusal { kind } => format!("[{kind}]"),
            Outcome::PlainRefusal | Outcome::Warning => fragment.to_string(),
        }
    }

    fn marker(&self) -> Option<&'static str> {
        match self {
            Outcome::Warning => Some(T::WARNING_LABEL),
            Outcome::BracketedRefusal { .. } | Outcome::PlainRefusal => None,
        }
    }
}

const fn by_locale(en: &'static str, pt: &'static str) -> &'static str {
    if cfg!(feature = "pt-br") { pt } else { en }
}

struct ParityRow {
    name: &'static str,
    base_case: &'static str,
    mutate: fn(&Path),
    outcome: Outcome,
    fragment: &'static str,
}

const ROWS: &[ParityRow] = &[
    ParityRow {
        name: "travel_time_negative",
        base_case: "deterministic/d44-travel-time-substage",
        mutate: negative_travel_time,
        outcome: Outcome::BracketedRefusal {
            kind: "InvalidValue",
        },
        fragment: by_locale(
            "travel_time_hours must be finite and >= 0.0",
            "travel_time_hours deve ser finito e >= 0.0",
        ),
    },
    ParityRow {
        name: "travel_time_release_before_downstream_entry",
        base_case: "deterministic/d44-travel-time-substage",
        mutate: release_before_downstream_entry,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "has not reached Operating status there",
            "ainda não entrou em operação (Operating) nesse estágio",
        ),
    },
    ParityRow {
        name: "pumping_station_active_after_endpoint_exit",
        base_case: "deterministic/d35-pumping-commissioning",
        mutate: pumping_endpoint_exits_while_station_active,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "is not Operating there",
            "não está em operação nesse estágio",
        ),
    },
    ParityRow {
        name: "season_overlap_within_one_level",
        base_case: "deterministic/d30-multi-resolution-monthly-quarterly",
        mutate: duplicate_january_season,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "overlap within one resolution level",
            "se sobrepõem dentro de um mesmo nível de resolução",
        ),
    },
    ParityRow {
        name: "generic_constraint_repeated_block_argument",
        base_case: "deterministic/d13-generic-constraint",
        mutate: repeat_generic_constraint_block_argument,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "repeated block argument in variable",
            "argumento de patamar repetido na variável",
        ),
    },
    ParityRow {
        name: "stage_volume_term_with_a_block_argument",
        base_case: "deterministic/d60-stage-outflow-volume-cap",
        mutate: stage_volume_term_with_a_block_argument,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "does not accept a block argument",
            "não aceita argumento de patamar",
        ),
    },
    ParityRow {
        name: "stage_volume_term_beside_a_per_block_term",
        base_case: "deterministic/d60-stage-outflow-volume-cap",
        mutate: stage_volume_term_beside_a_per_block_term,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "cannot appear beside a stage-volume term",
            "não pode aparecer junto de um termo de volume do estágio",
        ),
    },
    ParityRow {
        name: "stage_volume_constraint_with_a_per_block_parameter",
        base_case: "deterministic/d60-stage-outflow-volume-cap",
        mutate: stage_volume_constraint_with_a_per_block_parameter,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "takes no coefficient or bound that varies by block",
            "não aceita coeficiente nem limite que varie por patamar",
        ),
    },
    ParityRow {
        name: "stage_volume_constraint_with_a_block_bounds_row",
        base_case: "deterministic/d60-stage-outflow-volume-cap",
        mutate: stage_volume_constraint_with_a_block_bounds_row,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "takes one row per stage with a null block_id",
            "aceita uma linha por estágio com block_id nulo",
        ),
    },
    ParityRow {
        name: "stage_volume_constraint_reading_hydro_availability",
        base_case: "deterministic/d60-stage-outflow-volume-cap",
        mutate: stage_volume_constraint_reading_hydro_availability,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "`hydro_availability(0)` cannot appear beside a stage-volume term",
            "`hydro_availability(0)` não pode aparecer junto de um termo de volume do estágio",
        ),
    },
    ParityRow {
        name: "stage_volume_constraint_reading_a_bus_load_without_a_block",
        base_case: "deterministic/d60-stage-outflow-volume-cap",
        mutate: stage_volume_constraint_reading_a_bus_load_without_a_block,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "`bus_load_value(0)` cannot appear beside a stage-volume term",
            "`bus_load_value(0)` não pode aparecer junto de um termo de volume do estágio",
        ),
    },
    ParityRow {
        name: "input_parquet_with_a_misspelled_column",
        base_case: "1dtoy",
        mutate: misspelled_hydro_bounds_column,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "unknown column \"max_turbined_m3\"; did you mean \"max_turbined_m3s\"?",
            "coluna desconhecida \"max_turbined_m3\"; você quis dizer \"max_turbined_m3s\"?",
        ),
    },
    ParityRow {
        name: "bus_deficit_override_incomplete_key",
        base_case: "deterministic/d63-stage-varying-deficit",
        mutate: incomplete_bus_deficit_override_key,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "lists segment_index [0] but the bus has 2 deficit segment(s)",
            "lista segment_index [0], mas o barramento tem 2 segmentos de déficit",
        ),
    },
    ParityRow {
        name: "policy_path_empty",
        base_case: "1dtoy",
        mutate: empty_policy_path,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "names the output directory or one of its ancestors",
            "indica o diretório de saída ou um de seus ancestrais",
        ),
    },
    ParityRow {
        name: "policy_path_current_directory",
        base_case: "1dtoy",
        mutate: current_directory_policy_path,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "names the output directory or one of its ancestors",
            "indica o diretório de saída ou um de seus ancestrais",
        ),
    },
    ParityRow {
        name: "policy_path_parent_directory",
        base_case: "1dtoy",
        mutate: parent_directory_policy_path,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "names the output directory or one of its ancestors",
            "indica o diretório de saída ou um de seus ancestrais",
        ),
    },
    ParityRow {
        name: "policy_path_naming_the_output_directory",
        base_case: "1dtoy",
        mutate: output_directory_policy_path,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "names the output directory or one of its ancestors",
            "indica o diretório de saída ou um de seus ancestrais",
        ),
    },
    ParityRow {
        name: "policy_path_climbing_back_into_the_output_directory",
        base_case: "1dtoy",
        mutate: climbing_back_into_the_output_directory_policy_path,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "names the output directory or one of its ancestors",
            "indica o diretório de saída ou um de seus ancestrais",
        ),
    },
    ParityRow {
        name: "policy_directory_holding_an_unrecognized_file",
        base_case: "1dtoy",
        mutate: unrecognized_file_in_the_policy_directory,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "is not part of a checkpoint",
            "não faz parte de um checkpoint",
        ),
    },
    ParityRow {
        name: "policy_path_inside_a_simulation_family_directory",
        base_case: "1dtoy",
        mutate: simulation_family_child_policy_path,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "lies inside simulation/costs, which a run removes whole",
            "fica dentro de simulation/costs, que uma execução remove por inteiro",
        ),
    },
    ParityRow {
        name: "policy_path_naming_the_simulation_solver_directory",
        base_case: "1dtoy",
        mutate: simulation_solver_policy_path,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "names simulation/solver, which holds files a run writes",
            "indica simulation/solver, que contém arquivos que uma execução grava",
        ),
    },
    ParityRow {
        name: "policy_path_containing_a_cleared_directory",
        base_case: "1dtoy",
        mutate: simulation_policy_path,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "contains simulation/costs, which a run removes whole",
            "contém simulation/costs, que uma execução remove por inteiro",
        ),
    },
    ParityRow {
        name: "policy_path_containing_the_training_solver_directory",
        base_case: "1dtoy",
        mutate: training_policy_path,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "contains training/solver, which holds files a run writes",
            "contém training/solver, que contém arquivos que uma execução grava",
        ),
    },
    ParityRow {
        name: "historical_forward_scheme_without_inflow_history",
        base_case: "1dtoy",
        mutate: historical_forward_scheme,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "no valid historical windows found",
            "nenhuma janela histórica válida encontrada",
        ),
    },
    ParityRow {
        name: "stopping_rules_without_iteration_limit_rule",
        base_case: "deterministic/d01-thermal-dispatch",
        mutate: time_limit_only_stopping_rules,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "field training.stopping_rules: must contain an iteration_limit rule",
            "campo training.stopping_rules: deve conter um critério de parada iteration_limit",
        ),
    },
    ParityRow {
        name: "empty_stopping_rules",
        base_case: "deterministic/d01-thermal-dispatch",
        mutate: empty_stopping_rules,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: by_locale(
            "field training.stopping_rules: must contain an iteration_limit rule",
            "campo training.stopping_rules: deve conter um critério de parada iteration_limit",
        ),
    },
    ParityRow {
        name: "warm_start_policy_from_another_version",
        base_case: "1dtoy",
        mutate: warm_start_policy_from_another_version,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale("policy was written by", "a política foi gravada por"),
    },
    ParityRow {
        name: "resume_policy_from_another_version",
        base_case: "1dtoy",
        mutate: resume_policy_from_another_version,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale("policy was written by", "a política foi gravada por"),
    },
    ParityRow {
        name: "resume_without_the_trial_state_history",
        base_case: "1dtoy",
        mutate: resume_without_the_trial_state_history,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "resume needs the trial-state history of \
             training.cut_selection.selection.method = level1",
            "a retomada exige o histórico de estados visitados de \
             training.cut_selection.selection.method = level1",
        ),
    },
    ParityRow {
        name: "resume_from_a_partial_policy",
        base_case: "deterministic/d13-generic-constraint",
        mutate: resume_from_a_partial_policy,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "resume needs a whole checkpoint",
            "a retomada exige um checkpoint completo",
        ),
    },
    ParityRow {
        name: "resume_over_a_changed_boundary",
        base_case: "1dtoy",
        mutate: resume_over_a_changed_boundary,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "resume needs the policy.boundary and modeling.cost_scale_factor the \
             interrupted run used",
            "a retomada exige a policy.boundary e o modeling.cost_scale_factor usados pela \
             execução interrompida",
        ),
    },
    ParityRow {
        name: "simulation_only_policy_from_another_version",
        base_case: "1dtoy",
        mutate: simulation_only_policy_from_another_version,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale("policy was written by", "a política foi gravada por"),
    },
    ParityRow {
        name: "warm_start_without_a_policy_directory",
        base_case: "1dtoy",
        mutate: warm_start_without_a_policy_directory,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "Policy directory not found",
            "Diretório da política não encontrado",
        ),
    },
    ParityRow {
        name: "simulation_only_policy_with_unused_stored_bases",
        base_case: "1dtoy",
        mutate: simulation_only_policy_with_unused_stored_bases,
        outcome: Outcome::Warning,
        fragment: by_locale("stored bases not used", "bases armazenadas não usadas"),
    },
    ParityRow {
        name: "removed_selection_method_lml1",
        base_case: "1dtoy",
        mutate: removed_selection_method_lml1,
        outcome: Outcome::BracketedRefusal { kind: "ParseError" },
        fragment: "the row-selection method `lml1` was removed: use `level1` \
                   (key `training.cut_selection.selection.method`)",
    },
    ParityRow {
        name: "removed_selection_method_domination",
        base_case: "1dtoy",
        mutate: removed_selection_method_domination,
        outcome: Outcome::BracketedRefusal { kind: "ParseError" },
        fragment: "the row-selection method `domination` was removed: use `level1` \
                   (key `training.cut_selection.selection.method`)",
    },
    ParityRow {
        name: "removed_tie_tolerance_key",
        base_case: "1dtoy",
        mutate: tie_tolerance_under_level1,
        outcome: Outcome::BracketedRefusal { kind: "ParseError" },
        fragment: "the key `tie_tolerance` was removed: `level1` compares row values exactly; \
                   delete the key (`training.cut_selection.selection`)",
    },
    ParityRow {
        name: "zero_selection_check_frequency",
        base_case: "1dtoy",
        mutate: zero_selection_check_frequency,
        outcome: Outcome::BracketedRefusal { kind: "ParseError" },
        fragment: "training.cut_selection.selection.check_frequency must be >= 1 (got 0)",
    },
    ParityRow {
        name: "lookback_window_below_the_check_frequency",
        base_case: "1dtoy",
        mutate: lookback_window_below_the_check_frequency,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "cut_selection config error: cut_selection.lookback_iterations (1) \
             must be >= cut_selection.check_frequency (2)",
            "erro na configuração de cut_selection: cut_selection.lookback_iterations (1) \
             deve ser >= cut_selection.check_frequency (2)",
        ),
    },
    ParityRow {
        name: "negative_row_activity_tolerance",
        base_case: "1dtoy",
        mutate: negative_row_activity_tolerance,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "cut_selection config error: cut_selection.row_activity_tolerance \
             must be finite and >= 0 (got -1)",
            "erro na configuração de cut_selection: cut_selection.row_activity_tolerance \
             deve ser finito e >= 0; recebido -1",
        ),
    },
    ParityRow {
        name: "violation_tolerance_below_the_solver_tolerance",
        base_case: "1dtoy",
        mutate: violation_tolerance_below_the_solver_tolerance,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "training.cut_selection.selection.violation_tolerance (0.0000000001) is a \
             relative factor and must be at least the primal feasibility tolerance of \
             the backward solver profile",
            "training.cut_selection.selection.violation_tolerance (0.0000000001) é um fator \
             relativo e deve ser no mínimo igual à tolerância de viabilidade primal do perfil \
             do solver da fase backward",
        ),
    },
    ParityRow {
        name: "active_row_cap_with_dynamic_selection",
        base_case: "1dtoy",
        mutate: active_row_cap_with_dynamic_selection,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "training.cut_selection.max_active_per_stage is inadmissible with the \
             dynamic cut selection method; a lazy solve takes its candidates from the \
             active rows and dynamic runs no selection pass, so an evicted row never \
             returns — remove the cap, or use the `level1` method",
            "training.cut_selection.max_active_per_stage é inadmissível com o método de \
             seleção de cortes dynamic; uma resolução preguiçosa (lazy) obtém seus candidatos \
             das linhas ativas e o dynamic não executa a seleção, então uma linha removida \
             nunca retorna — remova o limite ou use o método `level1`",
        ),
    },
    ParityRow {
        name: "active_row_cap_with_enumerated_training",
        base_case: "1dtoy",
        mutate: active_row_cap_with_enumerated_training,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "training.cut_selection.max_active_per_stage is inadmissible under \
             enumerated forward traversal; enumerated traversal records no binding \
             activity, so the cap would evict by generation order alone — remove the \
             cap, or use sampled forward selection",
            "training.cut_selection.max_active_per_stage é inadmissível sob a travessia \
             forward enumerada; a travessia enumerada não registra a atividade na solução dos \
             cortes, então o limite removeria apenas pela ordem de geração — remova o limite \
             ou use a seleção forward amostrada",
        ),
    },
    ParityRow {
        name: "lognormal_3p_with_an_external_training_scheme",
        base_case: "deterministic/d28-decomp-weekly-monthly",
        mutate: lognormal_3p,
        outcome: Outcome::PlainRefusal,
        fragment: "training.scenario_source.inflow.scheme = \"external\"",
    },
    ParityRow {
        name: "lognormal_3p_with_a_historical_training_scheme",
        base_case: "deterministic/d26-estimated-par2",
        mutate: lognormal_3p_with_a_historical_training_scheme,
        outcome: Outcome::PlainRefusal,
        fragment: "training.scenario_source.inflow.scheme = \"historical\"",
    },
    ParityRow {
        name: "lognormal_3p_with_a_historical_residuals_stage",
        base_case: "deterministic/d26-estimated-par2",
        mutate: lognormal_3p_with_a_historical_residuals_stage,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "stages[].sampling_method = \"historical_residuals\" (stage 0)",
            "stages[].sampling_method = \"historical_residuals\" (estágio 0)",
        ),
    },
    ParityRow {
        name: "lognormal_3p_with_enumerated_training",
        base_case: "1dtoy",
        mutate: lognormal_3p_with_enumerated_training,
        outcome: Outcome::PlainRefusal,
        fragment: "training.selection.method = \"enumerated\"",
    },
    ParityRow {
        name: "lognormal_3p_with_enumerated_simulation",
        base_case: "1dtoy",
        mutate: lognormal_3p_with_enumerated_simulation,
        outcome: Outcome::PlainRefusal,
        fragment: "simulation.selection.method = \"enumerated\"",
    },
    ParityRow {
        name: "dynamic_simulation_over_deactivated_cuts",
        base_case: "1dtoy",
        mutate: dynamic_simulation_over_deactivated_cuts,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "training.cut_selection.selection.method = dynamic cannot simulate \
             simulation.cut_set = all over this policy: pool",
            "training.cut_selection.selection.method = dynamic não pode simular \
             simulation.cut_set = all sobre esta política: o conjunto",
        ),
    },
    ParityRow {
        name: "dynamic_simulation_over_deactivated_boundary_cuts",
        base_case: "1dtoy",
        mutate: dynamic_simulation_over_deactivated_boundary_cuts,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "training.cut_selection.selection.method = dynamic cannot simulate \
             simulation.cut_set = all over this policy: the policy.boundary pool holds",
            "training.cut_selection.selection.method = dynamic não pode simular \
             simulation.cut_set = all sobre esta política: o conjunto da policy.boundary \
             contém",
        ),
    },
    ParityRow {
        name: "unknown_simulation_cut_set",
        base_case: "1dtoy",
        mutate: unknown_simulation_cut_set,
        outcome: Outcome::BracketedRefusal {
            kind: "SchemaViolation",
        },
        fragment: "`simulation.cut_set`: unknown variant `every`, expected `all` or `active`",
    },
    #[cfg(feature = "highs")]
    ParityRow {
        name: "violation_tolerance_below_the_simulation_solver_tolerance",
        base_case: "1dtoy",
        mutate: violation_tolerance_below_the_simulation_solver_tolerance,
        outcome: Outcome::PlainRefusal,
        fragment: by_locale(
            "training.cut_selection.selection.violation_tolerance (0.00000001) is a \
             relative factor and must be at least the primal feasibility tolerance of \
             the simulation solver profile (0.0000001); raise it, or omit it to use \
             each phase's solver tolerance",
            "training.cut_selection.selection.violation_tolerance (0.00000001) é um fator \
             relativo e deve ser no mínimo igual à tolerância de viabilidade primal do perfil \
             do solver da fase simulação (0.0000001); aumente-o, ou omita-o para usar a \
             tolerância do solver de cada fase",
        ),
    },
    ParityRow {
        name: "null_row_activity_tolerance",
        base_case: "1dtoy",
        mutate: null_row_activity_tolerance,
        outcome: Outcome::BracketedRefusal { kind: "ParseError" },
        fragment: "invalid type: null, expected f64",
    },
    ParityRow {
        name: "fpha_geometry_short_of_storage_range",
        base_case: "deterministic/d07-fpha-computed",
        mutate: fpha_geometry_short_of_storage_range,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "does not cover its storage range",
            "não cobre seu intervalo de armazenamento",
        ),
    },
    ParityRow {
        name: "boundary_file_missing",
        base_case: "1dtoy",
        mutate: missing_boundary_file,
        outcome: Outcome::BracketedRefusal {
            kind: "FileNotFound",
        },
        fragment: by_locale(
            "not found in case directory",
            "não encontrado no diretório do caso",
        ),
    },
    ParityRow {
        name: "boundary_file_sets_mixed",
        base_case: "1dtoy",
        mutate: boundary_file_beside_legacy_file,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "is present together with the deprecated",
            "está presente junto com",
        ),
    },
    ParityRow {
        name: "post_study_calendars_with_legacy_files",
        base_case: "1dtoy",
        mutate: post_study_calendars_with_legacy_files,
        outcome: Outcome::BracketedRefusal {
            kind: "BusinessRuleViolation",
        },
        fragment: by_locale(
            "declares a post_study_* list, but the case reads its boundary data from the \
             deprecated",
            "declara uma lista post_study_*, mas o caso lê suas condições de contorno do \
             conjunto de arquivos obsoleto",
        ),
    },
    ParityRow {
        name: "boundary_conditions_unknown_field",
        base_case: "1dtoy",
        mutate: boundary_conditions_unknown_field,
        outcome: Outcome::BracketedRefusal { kind: "ParseError" },
        fragment: "unknown field",
    },
];

struct Probe {
    name: &'static str,
    base_case: &'static str,
    mutate: fn(&Path),
    exit_code: i32,
}

const PROBES: &[Probe] = &[
    Probe {
        name: "negative-storage",
        base_case: "1dtoy",
        mutate: negative_max_storage,
        exit_code: 1,
    },
    Probe {
        name: "unknown-enum-value",
        base_case: "1dtoy",
        mutate: unknown_selection_method,
        exit_code: 1,
    },
    Probe {
        name: "empty-stopping-rules",
        base_case: "deterministic/d01-thermal-dispatch",
        mutate: empty_stopping_rules,
        exit_code: 1,
    },
    Probe {
        name: "truncated-json",
        base_case: "1dtoy",
        mutate: truncated_hydros_json,
        exit_code: 1,
    },
    Probe {
        name: "setup-refusal",
        base_case: "1dtoy",
        mutate: lognormal_3p_with_enumerated_training,
        exit_code: 1,
    },
    Probe {
        name: "stochastic-error",
        base_case: "1dtoy",
        mutate: historical_forward_scheme,
        exit_code: 1,
    },
    Probe {
        name: "policy-load-warning",
        base_case: "1dtoy",
        mutate: simulation_only_policy_with_unused_stored_bases,
        exit_code: 0,
    },
];

fn edit_json(path: &Path, edit: impl FnOnce(&mut Value)) {
    let mut value: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    edit(&mut value);
    fs::write(path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
}

fn negative_travel_time(case: &Path) {
    edit_json(&case.join("system/hydros.json"), |hydros| {
        hydros["hydros"][0]["travel_time_hours"] = json!(-1.0);
    });
}

fn release_before_downstream_entry(case: &Path) {
    edit_json(&case.join("system/hydros.json"), |hydros| {
        hydros["hydros"][1]["entry_stage_id"] = json!(1);
    });
}

fn pumping_endpoint_exits_while_station_active(case: &Path) {
    edit_json(&case.join("system/hydros.json"), |hydros| {
        hydros["hydros"][1]["exit_stage_id"] = json!(1);
    });
}

fn duplicate_january_season(case: &Path) {
    edit_json(&case.join("stages.json"), |stages| {
        stages["season_definitions"]["seasons"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id": 16,
                "label": "January bis",
                "month_start": 1,
                "day_start": 1,
                "month_end": 1,
                "day_end": 31
            }));
    });
}

fn set_constraint_expression(case: &Path, expression: &str) {
    edit_json(
        &case.join("constraints/generic_constraints.json"),
        |constraints| {
            constraints["constraints"][0]["expression"] = json!(expression);
        },
    );
}

fn repeat_generic_constraint_block_argument(case: &Path) {
    set_constraint_expression(case, "thermal_generation(0, 0, 0)");
}

fn stage_volume_term_with_a_block_argument(case: &Path) {
    set_constraint_expression(case, "hydro_outflow_volume(0, 0)");
}

fn stage_volume_term_beside_a_per_block_term(case: &Path) {
    set_constraint_expression(case, "hydro_outflow_volume(0) + thermal_generation(0)");
}

fn stage_volume_constraint_with_a_per_block_parameter(case: &Path) {
    let block_values: Vec<Value> = (0..=3)
        .flat_map(|stage| (0..=1).map(move |block| json!([stage, block, 1.0])))
        .collect();
    fs::write(
        case.join("constraints/generic_parameters.json"),
        serde_json::to_string_pretty(&json!({
            "scalar_parameters": [{
                "id": 1,
                "name": "block_weight",
                "kind": "per_stage_block",
                "block_values": block_values
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    set_constraint_expression(case, "@block_weight * hydro_outflow_volume(0)");
}

fn stage_volume_constraint_with_a_block_bounds_row(case: &Path) {
    write_volume_bounds_with_a_block_row(
        &case.join("constraints/generic_constraint_bounds.parquet"),
    );
}

fn stage_volume_constraint_reading_hydro_availability(case: &Path) {
    set_constraint_expression(case, "hydro_outflow_volume(0) <= hydro_availability(0)");
}

fn stage_volume_constraint_reading_a_bus_load_without_a_block(case: &Path) {
    set_constraint_expression(case, "hydro_outflow_volume(0) <= bus_load_value(0)");
}

fn misspelled_hydro_bounds_column(case: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("max_turbined_m3", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Float64Array::from(vec![10.0])),
        ],
    )
    .unwrap();
    fs::create_dir_all(case.join("constraints")).unwrap();
    let path = case.join("constraints/hydro_bounds.parquet");
    let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn incomplete_bus_deficit_override_key(case: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("bus_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("segment_index", DataType::Int32, false),
        Field::new("depth_mw", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![None::<i32>])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Float64Array::from(vec![5.0])),
        ],
    )
    .unwrap();
    let path = case.join("constraints/penalty_overrides_bus_deficit.parquet");
    let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn set_policy_path(case: &Path, policy_path: &str) {
    edit_json(&case.join("config.json"), |config| {
        config["policy"]["path"] = json!(policy_path);
    });
}

fn empty_policy_path(case: &Path) {
    set_policy_path(case, "");
}

fn current_directory_policy_path(case: &Path) {
    set_policy_path(case, ".");
}

fn parent_directory_policy_path(case: &Path) {
    set_policy_path(case, "..");
}

fn output_directory_policy_path(case: &Path) {
    set_policy_path(case, case.join("output").to_str().unwrap());
}

fn climbing_back_into_the_output_directory_policy_path(case: &Path) {
    set_policy_path(case, "../output");
}

fn unrecognized_file_in_the_policy_directory(case: &Path) {
    let policy_dir = case.join("output/policy");
    fs::create_dir_all(&policy_dir).unwrap();
    fs::write(policy_dir.join("notes.txt"), "kept by the user").unwrap();
}

fn simulation_family_child_policy_path(case: &Path) {
    set_policy_path(case, "simulation/costs/policy");
}

fn simulation_solver_policy_path(case: &Path) {
    set_policy_path(case, "simulation/solver");
}

fn simulation_policy_path(case: &Path) {
    set_policy_path(case, "simulation");
}

fn training_policy_path(case: &Path) {
    set_policy_path(case, "training");
}

fn historical_forward_scheme(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["scenario_source"]["inflow"] = json!({"scheme": "historical"});
    });
}

fn write_volume_bounds_with_a_block_row(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("constraint_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("bound_lower", DataType::Float64, true),
        Field::new("bound_upper", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1])),
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(Int32Array::from(vec![Some(0), None, None])),
            Arc::new(Float64Array::from(vec![Some(36.0), None, Some(64.8)])),
            Arc::new(Float64Array::from(vec![Some(36.0), Some(10.8), None])),
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn time_limit_only_stopping_rules(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "time_limit", "seconds": 600}]);
    });
}

fn empty_stopping_rules(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([]);
    });
}

fn train_one_iteration(case: &Path) {
    train_iterations(case, 1);
}

fn train_iterations(case: &Path, limit: u32) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": limit}]);
        config["simulation"]["enabled"] = json!(false);
    });
    let trained = novomodelo()
        .arg("run")
        .arg(case)
        .arg("--quiet")
        .output()
        .unwrap();
    assert!(
        trained.status.success(),
        "training the policy failed: {}",
        String::from_utf8_lossy(&trained.stderr)
    );
}

fn set_policy_mode(case: &Path, mode: &str) {
    edit_json(&case.join("config.json"), |config| {
        config["policy"]["mode"] = json!(mode);
    });
}

fn select_simulation_only(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["enabled"] = json!(false);
        config["simulation"]["enabled"] = json!(true);
        config["simulation"]["selection"] = json!({"method": "sampled", "num_scenarios": 1});
    });
}

fn warm_start_policy_from_another_version(case: &Path) {
    train_one_iteration(case);
    restamp_policy_version(&case.join("output/policy"), "0.0.1");
    set_policy_mode(case, "warm_start");
}

fn resume_policy_from_another_version(case: &Path) {
    train_one_iteration(case);
    restamp_policy_version(&case.join("output/policy"), "0.0.1");
    set_policy_mode(case, "resume");
}

fn resume_without_the_trial_state_history(case: &Path) {
    train_one_iteration(case);
    set_policy_mode(case, "resume");
    set_cut_selection(
        case,
        json!({"selection": {"method": "level1", "check_frequency": 1}}),
    );
}

/// A resume that fails in-band leaves the partial policy in `policy.partial`;
/// the healthy deck then resumes from it.
fn resume_from_a_partial_policy(case: &Path) {
    let healthy = [
        "system/thermals.json",
        "constraints/generic_constraints.json",
    ]
    .map(|file| (file, fs::read(case.join(file)).unwrap()));
    train_one_iteration(case);
    edit_json(&case.join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 2}]);
    });
    set_policy_mode(case, "resume");
    edit_json(
        &case.join("constraints/generic_constraints.json"),
        |constraints| {
            constraints["constraints"][0]["slack"] = json!({"enabled": false});
        },
    );
    edit_json(&case.join("system/thermals.json"), |thermals| {
        thermals["thermals"][0]["generation"]["min_mw"] = json!(20.0);
    });
    let failed = novomodelo()
        .arg("run")
        .arg(case)
        .arg("--quiet")
        .output()
        .unwrap();
    assert_eq!(
        failed.status.code(),
        Some(3),
        "the resumed run must fail in-band"
    );
    for (file, bytes) in healthy {
        fs::write(case.join(file), bytes).unwrap();
    }
    set_policy_path(case, "policy.partial");
}

fn set_policy_boundary(case: &Path, path: &str) {
    edit_json(&case.join("config.json"), |config| {
        config["policy"]["boundary"] = json!({ "path": path });
    });
}

/// A two-stage study resumable from a checkpoint written over the
/// `policy.boundary` of a longer run, with the policy of a shorter run beside
/// it, whose terminal rows differ.
fn interrupted_over_a_boundary(case: &Path) {
    train_iterations(case, 4);
    fs::rename(case.join("output/policy"), case.join("boundary_source")).unwrap();
    train_iterations(case, 2);
    fs::rename(case.join("output/policy"), case.join("boundary_changed")).unwrap();
    edit_json(&case.join("stages.json"), |stages| {
        stages["stages"].as_array_mut().unwrap().truncate(2);
    });
    set_policy_boundary(case, "boundary_source");
    train_iterations(case, 1);
    set_policy_mode(case, "resume");
    edit_json(&case.join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 2}]);
    });
}

fn resume_over_a_changed_boundary(case: &Path) {
    interrupted_over_a_boundary(case);
    set_policy_boundary(case, "boundary_changed");
}

fn simulation_only_policy_from_another_version(case: &Path) {
    train_one_iteration(case);
    restamp_policy_version(&case.join("output/policy"), "0.0.1");
    select_simulation_only(case);
}

fn warm_start_without_a_policy_directory(case: &Path) {
    set_policy_mode(case, "warm_start");
}

fn simulation_only_policy_with_unused_stored_bases(case: &Path) {
    let thermals = case.join("system/thermals.json");
    edit_json(&thermals, |thermals| {
        thermals["thermals"].as_array_mut().unwrap().push(json!({
            "id": 2,
            "name": "UTE3",
            "operational_start_date": "2020-01-01",
            "bus_id": 0,
            "generation": {"min_mw": 0.0, "max_mw": 15.0},
            "cost_per_mwh": 20.0
        }));
    });
    train_one_iteration(case);
    fs::copy(case_dir("1dtoy").join("system/thermals.json"), thermals).unwrap();
    select_simulation_only(case);
}

fn set_cut_selection(case: &Path, cut_selection: Value) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["cut_selection"] = cut_selection;
    });
}

fn removed_selection_method_lml1(case: &Path) {
    set_cut_selection(case, json!({"selection": {"method": "lml1"}}));
}

fn removed_selection_method_domination(case: &Path) {
    set_cut_selection(case, json!({"selection": {"method": "domination"}}));
}

fn tie_tolerance_under_level1(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "level1", "tie_tolerance": 1e-9}}),
    );
}

fn zero_selection_check_frequency(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "level1", "check_frequency": 0}}),
    );
}

fn lookback_window_below_the_check_frequency(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "level1", "check_frequency": 2, "lookback_iterations": 1}}),
    );
}

fn negative_row_activity_tolerance(case: &Path) {
    set_cut_selection(case, json!({"row_activity_tolerance": -1}));
}

fn null_row_activity_tolerance(case: &Path) {
    set_cut_selection(case, json!({"row_activity_tolerance": null}));
}

fn violation_tolerance_below_the_solver_tolerance(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "dynamic", "violation_tolerance": 1e-10}}),
    );
}

#[cfg(feature = "highs")]
fn violation_tolerance_below_the_simulation_solver_tolerance(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["simulation"]["solver"] = json!({"primal_feasibility_tolerance": 1e-7});
    });
    set_cut_selection(
        case,
        json!({"selection": {"method": "dynamic", "violation_tolerance": 1e-8}}),
    );
}

fn active_row_cap_with_dynamic_selection(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "dynamic"}, "max_active_per_stage": 8}),
    );
}

fn active_row_cap_with_enumerated_training(case: &Path) {
    one_opening_per_stage(case);
    edit_json(&case.join("config.json"), |config| {
        config["training"]["selection"] = json!({"method": "enumerated"});
    });
    set_cut_selection(case, json!({"max_active_per_stage": 8}));
}

fn lognormal_3p(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["modeling"]["inflow_residual"] = json!({"distribution": "lognormal_3p"});
    });
}

fn one_opening_per_stage(case: &Path) {
    edit_json(&case.join("stages.json"), |stages| {
        for stage in stages["stages"].as_array_mut().unwrap() {
            stage["num_openings"] = json!(1);
        }
    });
}

fn lognormal_3p_with_a_historical_training_scheme(case: &Path) {
    lognormal_3p(case);
    edit_json(&case.join("config.json"), |config| {
        config["training"]["scenario_source"]["inflow"] = json!({"scheme": "historical"});
    });
}

fn lognormal_3p_with_a_historical_residuals_stage(case: &Path) {
    lognormal_3p(case);
    edit_json(&case.join("stages.json"), |stages| {
        stages["stages"][0]["sampling_method"] = json!("historical_residuals");
    });
}

fn lognormal_3p_with_enumerated_training(case: &Path) {
    lognormal_3p(case);
    one_opening_per_stage(case);
    edit_json(&case.join("config.json"), |config| {
        config["training"]["selection"] = json!({"method": "enumerated"});
    });
}

fn lognormal_3p_with_enumerated_simulation(case: &Path) {
    lognormal_3p(case);
    one_opening_per_stage(case);
    edit_json(&case.join("config.json"), |config| {
        config["simulation"]["selection"] = json!({"method": "enumerated"});
    });
}

/// A `level1` run deactivates cuts; a `dynamic` simulation of the default
/// `simulation.cut_set = all` cannot read them.
fn dynamic_simulation_over_deactivated_cuts(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "level1", "check_frequency": 1}}),
    );
    train_iterations(case, 4);
    select_simulation_only(case);
    set_cut_selection(case, json!({"selection": {"method": "dynamic"}}));
}

/// A `level1` run deactivates cuts; a `dynamic` simulation of the default
/// `simulation.cut_set = all` cannot read the rows of a two-stage study's
/// `policy.boundary`, which that run's pool 1 supplies.
fn dynamic_simulation_over_deactivated_boundary_cuts(case: &Path) {
    set_cut_selection(
        case,
        json!({"selection": {"method": "level1", "check_frequency": 1}}),
    );
    train_iterations(case, 4);
    fs::rename(case.join("output/policy"), case.join("boundary_source")).unwrap();
    edit_json(&case.join("stages.json"), |stages| {
        stages["stages"].as_array_mut().unwrap().truncate(2);
    });
    set_cut_selection(case, json!({"selection": {"method": "dynamic"}}));
    edit_json(&case.join("config.json"), |config| {
        config["simulation"]["enabled"] = json!(true);
        config["simulation"]["selection"] = json!({"method": "sampled", "num_scenarios": 1});
        config["policy"]["boundary"] = json!({"path": "boundary_source"});
    });
}

fn unknown_simulation_cut_set(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["simulation"]["cut_set"] = json!("every");
    });
}

fn fpha_geometry_short_of_storage_range(case: &Path) {
    edit_json(&case.join("system/hydros.json"), |hydros| {
        hydros["hydros"][0]["reservoir"]["max_storage_hm3"] = json!(250.0);
    });
}

fn write_legacy_initial_conditions(case: &Path) {
    let legacy = json!({
        "storage": [{"hydro_id": 0, "value_hm3": 83.222}],
        "filling_storage": []
    });
    fs::write(
        case.join("initial_conditions.json"),
        serde_json::to_string_pretty(&legacy).unwrap(),
    )
    .unwrap();
}

fn missing_boundary_file(case: &Path) {
    fs::remove_file(case.join("boundary_conditions.json")).unwrap();
}

fn boundary_file_beside_legacy_file(case: &Path) {
    write_legacy_initial_conditions(case);
}

fn post_study_calendars_with_legacy_files(case: &Path) {
    missing_boundary_file(case);
    write_legacy_initial_conditions(case);
    edit_json(&case.join("stages.json"), |stages| {
        stages["post_study_thermal_stages"] =
            json!([{"id": 4, "start_date": "2024-05-01", "end_date": "2024-06-01"}]);
    });
}

fn boundary_conditions_unknown_field(case: &Path) {
    edit_json(&case.join("boundary_conditions.json"), |boundary| {
        boundary["storage"] = json!([]);
    });
}

fn negative_max_storage(case: &Path) {
    edit_json(&case.join("system/hydros.json"), |hydros| {
        hydros["hydros"][0]["reservoir"]["max_storage_hm3"] = json!(-5);
    });
}

fn unknown_selection_method(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["selection"]["method"] = json!("bogus");
    });
}

fn truncated_hydros_json(case: &Path) {
    let hydros = case.join("system/hydros.json");
    let bytes = fs::read(&hydros).unwrap();
    fs::write(hydros, &bytes[..40]).unwrap();
}

struct Observed<'a> {
    code: Option<i32>,
    text: &'a str,
}

fn reported_tail(text: &str, fragment: &str, anchor: &str, marker: Option<&str>) -> Option<String> {
    let line = text
        .lines()
        .find(|line| line.contains(fragment) && marker.is_none_or(|m| line.contains(m)))?;
    let start = line.find(anchor)?;
    Some(line[start..].trim_end().to_string())
}

fn parity_violations(
    outcome: &Outcome,
    fragment: &str,
    validate: &Observed,
    run: &Observed,
) -> Vec<String> {
    let anchor = outcome.anchor(fragment);
    let expected = outcome.exit_code();
    let tail =
        |observed: &Observed| reported_tail(observed.text, fragment, &anchor, outcome.marker());
    let validate_tail = tail(validate);
    let run_tail = tail(run);

    let mut violations = Vec::new();
    if validate.code != Some(expected) {
        violations.push(format!(
            "validate exited {:?}, expected {expected}",
            validate.code
        ));
    }
    if run.code != Some(expected) {
        violations.push(format!("run exited {:?}, expected {expected}", run.code));
    }
    for (command, observed) in [("validate", validate), ("run", run)] {
        if observed.text.contains(T::REPORT_HINT) {
            violations.push(format!("{command} printed bug-report text"));
        }
    }
    if run_tail.is_none() {
        violations.push(format!(
            "run reported no line containing {fragment:?} from {anchor:?}"
        ));
    }
    match (&validate_tail, &run_tail) {
        (None, _) => violations.push(format!(
            "validate reported no line containing {fragment:?} from {anchor:?}"
        )),
        (Some(v), Some(r)) if v != r => violations.push(format!(
            "validate and run reported different lines: validate {v:?}, run {r:?}"
        )),
        _ => {}
    }
    if run.text.contains(T::VALIDATE_HINT) && (validate.code != Some(1) || validate_tail.is_none())
    {
        violations.push(
            "run printed the validate hint but validate does not reproduce the refusal".into(),
        );
    }
    violations
}

fn mutated_case(row: &ParityRow) -> TempDir {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir(row.base_case), dir.path());
    (row.mutate)(dir.path());
    dir
}

fn cli_violations(row: &ParityRow, validate_case: &Path, run_case: &Path) -> Vec<String> {
    let validate = novomodelo()
        .arg("validate")
        .arg(validate_case)
        .output()
        .unwrap_or_else(|e| panic!("{}: novomodelo validate failed to spawn: {e}", row.name));
    let run = novomodelo()
        .arg("run")
        .arg(run_case)
        .output()
        .unwrap_or_else(|e| panic!("{}: novomodelo run failed to spawn: {e}", row.name));
    let validate_text = String::from_utf8_lossy(&validate.stdout);
    let run_text = String::from_utf8_lossy(&run.stderr);
    parity_violations(
        &row.outcome,
        row.fragment,
        &Observed {
            code: validate.status.code(),
            text: &validate_text,
        },
        &Observed {
            code: run.status.code(),
            text: &run_text,
        },
    )
}

#[test]
fn validate_and_run_report_identically() {
    for row in ROWS {
        let case = mutated_case(row);
        let violations = cli_violations(row, case.path(), case.path());
        assert!(
            violations.is_empty(),
            "{}: {}",
            row.name,
            violations.join("; ")
        );
    }
}

#[test]
fn a_resume_over_the_boundary_it_was_interrupted_over_validates() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), dir.path());
    interrupted_over_a_boundary(dir.path());

    let validate = novomodelo()
        .arg("validate")
        .arg(dir.path())
        .output()
        .unwrap();

    assert_eq!(
        validate.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&validate.stdout)
    );
}

#[test]
fn payload_probes_match_golden() {
    let cases: Vec<(&str, Vec<String>)> = PROBES
        .iter()
        .map(|probe| {
            let dir = TempDir::new().unwrap();
            copy_dir_recursive(&case_dir(probe.base_case), dir.path());
            (probe.mutate)(dir.path());
            let output = novomodelo_scrubbed()
                .arg("validate")
                .arg(dir.path())
                .output()
                .unwrap();
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert_eq!(
                output.status.code(),
                Some(probe.exit_code),
                "{}: {stdout}",
                probe.name
            );
            let mask = Rule::Substitute {
                expected: dir.path().display().to_string(),
                placeholder: "<CASE>",
            };
            let masked = normalize(&stdout, &[mask]);
            (probe.name, masked.lines().map(str::to_owned).collect())
        })
        .collect();

    assert_golden("e2e/payload-probes.stdout", &render_cases(&cases));
}

#[test]
fn parity_check_flags_a_refusal_validate_does_not_reproduce() {
    let row = &ROWS[0];
    let mutated = mutated_case(row);
    let unmutated = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir(row.base_case), unmutated.path());

    let violations = cli_violations(row, unmutated.path(), mutated.path());

    assert!(
        violations.iter().any(|v| v.contains("does not reproduce")),
        "expected a `does not reproduce` violation, got {violations:?}"
    );
}

fn hint_line() -> String {
    format!("  -> {}\n", T::VALIDATE_HINT)
}

const BRACKETED_FRAGMENT: &str = "travel_time_hours must be finite";
const PLAIN_FRAGMENT: &str = "V2.1: seasonless historical stage";
const WARNING_FRAGMENT: &str = "stored basis is stale";

fn synthetic_violations(
    outcome: &Outcome,
    fragment: &str,
    validate: (i32, &str),
    run: (i32, &str),
) -> Vec<String> {
    parity_violations(
        outcome,
        fragment,
        &Observed {
            code: Some(validate.0),
            text: validate.1,
        },
        &Observed {
            code: Some(run.0),
            text: run.1,
        },
    )
}

#[test]
fn parity_check_holds_for_each_outcome_shape() {
    let bracketed = synthetic_violations(
        &Outcome::BracketedRefusal {
            kind: "InvalidValue",
        },
        BRACKETED_FRAGMENT,
        (
            1,
            "Validation: 1 errors, 0 warnings in /case\n\
             error: [InvalidValue] system/hydros.json: Hydro \"UHE1\" (id=0): travel_time_hours must be finite and >= 0.0, got -1\n",
        ),
        (
            1,
            &format!(
                "Loading case: /case\n\
                 error: constraint violation: [InvalidValue] system/hydros.json: Hydro \"UHE1\" (id=0): travel_time_hours must be finite and >= 0.0, got -1\n{}",
                hint_line()
            ),
        ),
    );
    assert!(bracketed.is_empty(), "bracketed: {bracketed:?}");

    let plain = synthetic_violations(
        &Outcome::PlainRefusal,
        PLAIN_FRAGMENT,
        (
            1,
            "Validation: 1 errors, 0 warnings in /case\n\
             error: stages.json: stochastic error: insufficient data: V2.1: seasonless historical stages for hydro 3\n",
        ),
        (
            1,
            &format!(
                "Loading case: /case\n\
                 error: stochastic error: insufficient data: V2.1: seasonless historical stages for hydro 3\n{}",
                hint_line()
            ),
        ),
    );
    assert!(plain.is_empty(), "plain: {plain:?}");

    let warning = synthetic_violations(
        &Outcome::Warning,
        WARNING_FRAGMENT,
        (
            0,
            &format!(
                "Validation: 0 errors, 1 warnings in /case\n\
                 {} policy/manifest.bin (basis 2): stored basis is stale\n",
                T::WARNING_LABEL
            ),
        ),
        (
            0,
            &format!(
                "Loading case: /case\n{} stored basis is stale\n",
                T::WARNING_LABEL
            ),
        ),
    );
    assert!(warning.is_empty(), "warning: {warning:?}");
}

#[test]
fn parity_check_flags_each_outcome_shape_mismatch() {
    let bracket_missing_from_run = synthetic_violations(
        &Outcome::BracketedRefusal {
            kind: "InvalidValue",
        },
        BRACKETED_FRAGMENT,
        (
            1,
            "error: [InvalidValue] system/hydros.json: Hydro \"UHE1\" (id=0): travel_time_hours must be finite\n",
        ),
        (
            1,
            &format!(
                "error: constraint violation: Hydro \"UHE1\" (id=0): travel_time_hours must be finite\n{}",
                hint_line()
            ),
        ),
    );
    assert!(
        bracket_missing_from_run
            .iter()
            .any(|v| v.contains("run reported no line")),
        "{bracket_missing_from_run:?}"
    );

    let plain_tails_differ = synthetic_violations(
        &Outcome::PlainRefusal,
        PLAIN_FRAGMENT,
        (
            1,
            "error: stages.json: stochastic error: insufficient data: V2.1: seasonless historical stages for hydro 3\n",
        ),
        (
            1,
            &format!(
                "error: stochastic error: insufficient data: V2.1: seasonless historical stages for hydro 4\n{}",
                hint_line()
            ),
        ),
    );
    assert!(
        plain_tails_differ
            .iter()
            .any(|v| v.contains("reported different lines")),
        "{plain_tails_differ:?}"
    );

    let warning_run_fails = synthetic_violations(
        &Outcome::Warning,
        WARNING_FRAGMENT,
        (
            0,
            &format!(
                "{} policy/manifest.bin (basis 2): stored basis is stale\n",
                T::WARNING_LABEL
            ),
        ),
        (1, &format!("{} stored basis is stale\n", T::WARNING_LABEL)),
    );
    assert!(
        warning_run_fails.iter().any(|v| v.contains("run exited")),
        "{warning_run_fails:?}"
    );

    let warning_absent_from_validate = synthetic_violations(
        &Outcome::Warning,
        WARNING_FRAGMENT,
        (
            0,
            "Validation: 0 errors, 0 warnings in /case\nnote: stored basis is stale\n",
        ),
        (0, &format!("{} stored basis is stale\n", T::WARNING_LABEL)),
    );
    assert!(
        warning_absent_from_validate
            .iter()
            .any(|v| v.contains("validate reported no line")),
        "{warning_absent_from_validate:?}"
    );
}
