use std::path::PathBuf;

use novomodelo_comm::{BackendError, CommError};
use novomodelo_core::{EntityId, EntityLabel, SeasonCycleType};
use novomodelo_io::validation::diagnostic::{
    BlockBoundsDiagnostic, BoundFamily, BoundSubject, Diagnostic, InflowSeedingDiagnostic,
};
use novomodelo_io::{JsonSyntaxError, ParseDetail, SchemaReason, StateFamily};
use novomodelo_sddp::validation_reason::{PolicyLoadReason, PolicyLoadWarning, SetupReason};
use novomodelo_sddp::{
    DroppedSourceDetail, SddpError, SimulationError, StoredBasisMisfit, SupersetSummary,
    ValidationReason,
};
use novomodelo_stochastic::{
    ExternalLibraryReason, InsufficientDataReason, InvalidCorrelationReason,
    InvalidParParametersReason, OpeningTreeDataReason, StochasticError,
    UnsupportedNoiseMethodReason,
};

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{Active, DiagnosticText, ErrorText, PayloadText};

use super::registries::{
    core_validation_error_sample, json_syntax_sample, policy_load_warning_sample,
};
use super::{area_blocks, named_sample};

#[test]
fn payload_lines_match_golden() {
    let by_id = |family| BoundSubject::ById { family, id: 3 };
    let subjects = [
        (
            "thermal",
            BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
            "thermal_bounds",
            None,
        ),
        (
            "hydro",
            BoundSubject::Named(EntityLabel::hydro("FURNAS", EntityId(3))),
            "hydro_bounds",
            None,
        ),
        ("line", by_id(BoundFamily::Line), "line_bounds", None),
        (
            "pumping",
            by_id(BoundFamily::Pumping),
            "pumping_bounds",
            None,
        ),
        (
            "contract",
            by_id(BoundFamily::Contract),
            "contract_bounds",
            None,
        ),
        (
            "hydro-unit-group",
            BoundSubject::Named(EntityLabel::hydro("FURNAS", EntityId(3))),
            "hydro_unit_group_bounds",
            Some(2),
        ),
        (
            "generic-constraint",
            by_id(BoundFamily::GenericConstraint),
            "generic_constraint_bounds",
            None,
        ),
        (
            "bus",
            BoundSubject::Named(EntityLabel::bus("SE", EntityId(3))),
            "penalty_overrides_bus",
            None,
        ),
        (
            "non-controllable-source",
            by_id(BoundFamily::NonControllableSource),
            "penalty_overrides_ncs",
            None,
        ),
    ];
    let cases: Vec<(&str, Vec<String>)> = subjects
        .into_iter()
        .map(|(name, subject, row_label, group_id)| {
            let diagnostic = Diagnostic::BlockBounds(BlockBoundsDiagnostic::BlockIdOutOfRange {
                subject,
                group_id,
                row_label,
                stage_id: 2,
                block_id: 5,
                block_count: 3,
            });
            (name, vec![Active.diagnostic(&diagnostic)])
        })
        .chain(
            [
                ("season-cycle-monthly", SeasonCycleType::Monthly),
                ("season-cycle-weekly", SeasonCycleType::Weekly),
                ("season-cycle-custom", SeasonCycleType::Custom),
            ]
            .into_iter()
            .map(|(name, cycle_type)| {
                let diagnostic =
                    Diagnostic::InflowSeeding(InflowSeedingDiagnostic::AnnualComponentNotMonthly {
                        annual_component_row_count: 2,
                        cycle_type,
                    });
                (name, vec![Active.diagnostic(&diagnostic)])
            }),
        )
        .collect();
    crate::golden::assert_golden(
        "unit/payload-lines.txt",
        &crate::golden::render_cases(&cases),
    );
}

#[test]
fn pt_br_typed_renders_keep_verbatim_values() {
    let wire = PtBr.sddp_error(&SddpError::WireVersionMismatch {
        encoded: 3,
        expected: 4,
    });
    assert!(wire.contains("encoded=3"), "{wire}");
    assert!(wire.contains("expected=4"), "{wire}");
    let infeasible = PtBr.simulation_error(&SimulationError::LpInfeasible {
        scenario_id: 5,
        stage_id: 3,
        solver_message: "primal infeasible".to_string(),
    });
    assert!(infeasible.contains("primal infeasible"), "{infeasible}");
    let solver = PtBr.simulation_error(&SimulationError::SolverError {
        scenario_id: 10,
        stage_id: 7,
        solver_message: "numerical difficulties".to_string(),
    });
    assert!(solver.contains("numerical difficulties"), "{solver}");
    let validation = PtBr.sddp_error(&SddpError::Validation(ValidationReason::Internal(
        "unsupported stopping rule".to_owned(),
    )));
    assert!(
        validation.contains("unsupported stopping rule"),
        "{validation}"
    );
    let reason = PtBr.stochastic_error(&StochasticError::InvalidParParameters {
        hydro_id: 12,
        stage_id: 3,
        reason: InvalidParParametersReason::Internal("coefficient matrix is singular".to_owned()),
    });
    assert!(
        reason.contains("coefficient matrix is singular"),
        "{reason}"
    );
    let policy = PtBr.sddp_error(&SddpError::PolicySoftwareMismatch {
        policy_software: Some("legacy-tool".to_string()),
        policy_version: "0.1.0".to_string(),
    });
    assert!(policy.contains("legacy-tool 0.1.0"), "{policy}");
    let non_finite = PtBr.simulation_error(&SimulationError::NonFiniteGenericConstraint {
        scenario_id: 2,
        stage_id: 1,
        block: 0,
        constraint_id: 7,
        location: "the upper bound",
        value: f64::INFINITY,
    });
    assert!(non_finite.contains("o limite superior"), "{non_finite}");
    assert!(non_finite.contains("inf"), "{non_finite}");
}

#[test]
fn pt_br_stochastic_internal_reasons_stay_english() {
    let correlation = named_sample(InvalidCorrelationReason::samples(), "Internal");
    assert_eq!(
        PtBr.invalid_correlation_reason(&correlation),
        En.invalid_correlation_reason(&correlation)
    );
    let par = named_sample(InvalidParParametersReason::samples(), "Internal");
    assert_eq!(
        PtBr.invalid_par_parameters_reason(&par),
        En.invalid_par_parameters_reason(&par)
    );
    let data = named_sample(InsufficientDataReason::samples(), "Internal");
    assert_eq!(
        PtBr.insufficient_data_reason(&data),
        En.insufficient_data_reason(&data)
    );
    let method = named_sample(UnsupportedNoiseMethodReason::samples(), "Internal");
    assert_eq!(
        PtBr.unsupported_noise_method_reason(&method),
        En.unsupported_noise_method_reason(&method)
    );
}

#[test]
fn pt_br_stochastic_error_renders_the_typed_reasons() {
    fn check(name: &str, rendered: &str, item: &str, plain: &str) {
        assert!(rendered.contains(item), "{name}: {rendered}");
        assert!(!rendered.contains(plain), "{name}: {rendered}");
    }
    for (name, reason) in InvalidCorrelationReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.invalid_correlation_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::InvalidCorrelation {
            profile_name: "profile".to_owned(),
            reason,
        };
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
    for (name, reason) in InvalidParParametersReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.invalid_par_parameters_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::InvalidParParameters {
            hydro_id: 12,
            stage_id: 3,
            reason,
        };
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
    for (name, reason) in InsufficientDataReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.insufficient_data_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::from(reason);
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
    for (name, reason) in UnsupportedNoiseMethodReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.unsupported_noise_method_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::UnsupportedNoiseMethod {
            method: "sobol".to_owned(),
            stage_id: 3,
            reason,
        };
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
}

#[test]
fn pt_br_state_family_tokens_match_the_report() {
    const REPLACED: [&str; 5] = [
        "armazenamento",
        "defasagem de afluência",
        "água em trânsito",
        "despacho antecipado",
        "outra identidade",
    ];
    let detail = DroppedSourceDetail {
        summary: SupersetSummary {
            total: 15,
            per_family: [
                Some(StateFamily::HydroStorage),
                Some(StateFamily::HydroInflowLag),
                Some(StateFamily::HydroTransitBucket),
                Some(StateFamily::AnticipatedThermalState),
                None,
            ]
            .map(|family| (family, 3))
            .to_vec(),
        },
        groups: Vec::new(),
    };
    let en = En.boundary_dropped_detail(&detail);
    let pt = PtBr.boundary_dropped_detail(&detail);
    for token in [
        "storage",
        "inflow-lag",
        "transit-bucket",
        "anticipated",
        "other-identity",
    ] {
        let entry = format!("{token}: 3");
        assert!(en.contains(&entry), "{en}");
        assert!(pt.contains(&entry), "{pt}");
    }
    assert!(REPLACED.iter().all(|old| !pt.contains(old)), "{pt}");
}

const COUNT_OF_ONE_ALLOWED: &[(&str, &str, &str)] = &[
    (
        "diagnostic-samples:Scenarios:scenarios.ExternalPrefixIncoherent",
        "vs",
        "compares two values, not a count",
    ),
    (
        "entity-and-warning-samples:sddp-warnings:sddp.lp.inert_plant_floor_override",
        "dos",
        "partitive, already inflected",
    ),
    (
        "run-payload-samples:validation-reason.ProductionModel:FphaFitting::InsufficientPoints",
        "is",
        "English text kept by VALIDATION_SAMPLES_KEPT_ENGLISH",
    ),
    (
        "run-payload-samples:validation-reason.ProductionModel:DownstreamForebayUnreadable::InsufficientPoints",
        "is",
        "embeds the same kept-English fitting text",
    ),
    (
        "run-payload-samples:insufficient-data-reason:Estimation::TooFewSeasonObservations",
        "observação(ões)",
        "hedged plural on a count of 1; stays as is pending a wording change",
    ),
];

// RATIONALE: a flat table of independent count pairs; splitting it would only move literals.
#[allow(clippy::too_many_lines)]
#[test]
fn pt_br_payload_counts_inflect_their_nouns() {
    const REPLACED: [&str; 10] = [
        "1 nós",
        "1 arestas",
        "1 slots",
        "1 períodos sazonais",
        "1 ordens do modelo PAR",
        "1 linhas",
        "1 entidades",
        "1 aberturas",
        "1 colunas",
        "1 entradas básicas",
    ];
    let load = |reason| PtBr.validation_reason(&ValidationReason::PolicyLoad(reason));
    let nodes =
        |source, current| load(PolicyLoadReason::GraphNodeCountMismatch { source, current });
    let edges =
        |source, current| load(PolicyLoadReason::GraphEdgeCountMismatch { source, current });
    let slots =
        |source, current| load(PolicyLoadReason::ManifestLengthMismatch { source, current });
    let seasons = |study, source| {
        let path = PathBuf::from("boundary");
        load(PolicyLoadReason::SeasonCountMismatch {
            path,
            study,
            source,
        })
    };
    let par_orders = |study, source| {
        let path = PathBuf::from("boundary");
        load(PolicyLoadReason::ParOrderCountMismatch {
            path,
            hydro: EntityLabel::hydro("Furnas", EntityId(7)),
            study,
            source,
        })
    };
    let rows = |row_count, entity_count| {
        PtBr.insufficient_data_reason(&InsufficientDataReason::ExternalLibrary(
            ExternalLibraryReason::StageRowsNotMultipleOfEntities {
                class: "ncs".to_owned(),
                row_count,
                stage_index: 1,
                entity_count,
            },
        ))
    };
    let openings = |openings| {
        PtBr.insufficient_data_reason(&InsufficientDataReason::OpeningTree(
            OpeningTreeDataReason::GroupStageExceedsFirstStageOpenings {
                stage_id: 3,
                openings,
                first_stage_id: 1,
                first_stage_openings: 1,
            },
        ))
    };
    let misfit = |first_reason| {
        let mut warning = policy_load_warning_sample("UnusedStoredBases::Columns");
        if let PolicyLoadWarning::UnusedStoredBases(unused) = &mut warning {
            unused.first_reason = first_reason;
        }
        PtBr.policy_load_warning(&warning)
    };
    let stored_columns = |found| {
        misfit(StoredBasisMisfit::Columns {
            expected: 40,
            found,
        })
    };
    let stored_rows = |found| {
        misfit(StoredBasisMisfit::Rows {
            expected: 25,
            found,
        })
    };
    let stored_basic = |expected, found| misfit(StoredBasisMisfit::BasicCount { expected, found });
    let in_sample = |count| {
        let mut reason = named_sample(SetupReason::samples(), "InSampleClassUnderExternalNodes");
        if let SetupReason::InSampleClassUnderExternalNodes { count: sampled, .. } = &mut reason {
            *sampled = count;
        }
        PtBr.validation_reason(&ValidationReason::Setup(reason))
    };
    let cases = [
        (nodes(1, 2), "a origem tem 1 nó, o estudo atual tem 2"),
        (nodes(2, 1), "a origem tem 2 nós, o estudo atual tem 1"),
        (edges(1, 2), "a origem tem 1 aresta, o estudo atual tem 2"),
        (edges(2, 1), "a origem tem 2 arestas, o estudo atual tem 1"),
        (slots(1, 2), "a origem tem 1 slot, o estudo atual tem 2"),
        (slots(2, 1), "a origem tem 2 slots, o estudo atual tem 1"),
        (
            seasons(1, 2),
            "o estudo tem 1 período sazonal, a origem tem 2",
        ),
        (
            seasons(2, 1),
            "o estudo tem 2 períodos sazonais, a origem tem 1",
        ),
        (
            par_orders(1, 2),
            "traz 1 ordem do modelo PAR no estudo atual, mas 2 na origem",
        ),
        (
            par_orders(2, 1),
            "traz 2 ordens do modelo PAR no estudo atual, mas 1 na origem",
        ),
        (
            rows(1, 2),
            "tem 1 linha para o estágio 1, o que não é exatamente divisível por 2 entidades",
        ),
        (
            rows(2, 1),
            "tem 2 linhas para o estágio 1, o que não é exatamente divisível por 1 entidade",
        ),
        (openings(1), "o estágio 3 tem 1 abertura, mas"),
        (openings(2), "o estágio 3 tem 2 aberturas, mas"),
        (stored_columns(1), "1 coluna, o PL tem 40"),
        (stored_columns(2), "2 colunas, o PL tem 40"),
        (stored_rows(1), "1 linha, o PL espera 25"),
        (stored_rows(2), "2 linhas, o PL espera 25"),
        (stored_basic(2, 1), "1 entrada básica para 2 linhas"),
        (stored_basic(1, 2), "2 entradas básicas para 1 linha"),
        (in_sample(1), "sorteia 1 entidade sob seleção"),
        (in_sample(2), "sorteia 2 entidades sob seleção"),
    ];
    for (text, wanted) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(REPLACED.iter().all(|old| !text.contains(old)), "{text}");
    }
    let mut found = Vec::new();
    let mut seen = [false; COUNT_OF_ONE_ALLOWED.len()];
    for (area, blocks) in area_blocks() {
        for (block, cases) in blocks {
            for case in cases {
                let label = format!("{area}:{block}:{}", case.name);
                let tokens: Vec<&str> = case.pt.split_whitespace().collect();
                for pair in tokens.windows(2).filter(|pair| pair[0] == "1") {
                    let word = pair[1].trim_end_matches([',', ';', ':', '.']);
                    let bare = word.trim_end_matches(')');
                    let hedged = ["(s)", "(es)", "(ões)"].iter().any(|h| word.contains(h));
                    let plural = !bare.is_empty()
                        && bare.chars().all(char::is_alphabetic)
                        && bare.ends_with('s');
                    if !(hedged || plural) {
                        continue;
                    }
                    let allowed = COUNT_OF_ONE_ALLOWED
                        .iter()
                        .position(|(l, w, _)| *l == label && *w == word);
                    match allowed {
                        Some(i) => seen[i] = true,
                        None => found.push(format!("{label}: 1 {word}")),
                    }
                }
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
    for ((label, word, _), seen) in COUNT_OF_ONE_ALLOWED.iter().zip(seen) {
        assert!(seen, "{label}: allowlisted `1 {word}` no longer occurs");
    }
}

#[test]
fn pt_br_core_validation_errors_keep_identifiers_verbatim() {
    let verbatim: [(&str, &[&str]); 6] = [
        (
            "InvalidReference",
            &[r#"UHE "LAJES" (id=3)"#, "'bus_id'", "barramento com id 99"],
        ),
        ("DuplicateId", &["UTE", ": 5"]),
        ("CascadeCycle", &["[1, 2, 3]"]),
        (
            "InvalidFillingConfig",
            &["UHE \"FURNAS\" (id=4)", "entry_stage_id is required"],
        ),
        ("MissingUnitGroups", &["UHE \"ITAIPU\" (id=7)"]),
        (
            "UnsortedModelTable",
            &["inflow_models", "(id, stage_id)", "2"],
        ),
    ];
    for (name, fragments) in verbatim {
        let pt = PtBr.core_validation_error(&core_validation_error_sample(name));
        for fragment in fragments {
            assert!(pt.contains(fragment), "{name}: `{fragment}` not in {pt}");
        }
    }
}

#[test]
fn pt_br_json_frame_is_shared_by_parse_and_schema_paths() {
    let error = json_syntax_sample();
    assert_eq!(
        PtBr.parse_detail(&ParseDetail::Json(error.clone())),
        PtBr.schema_reason(&SchemaReason::Deserializer(error))
    );
}

struct FailingReader;

impl std::io::Read for FailingReader {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk gone"))
    }
}

#[test]
fn pt_br_json_frame_names_category_and_keeps_serde_detail() {
    let from_str = |input: &str| serde_json::from_str::<serde_json::Value>(input).unwrap_err();
    let cases = [
        (
            from_str(r#"{"a": }"#),
            "erro de sintaxe na linha 1, coluna 7: expected value",
        ),
        (
            serde_json::from_str::<u32>(r#""text""#).unwrap_err(),
            "dado inválido na linha 1, coluna 6: invalid type: string \"text\", expected u32",
        ),
        (
            from_str(r#"{"a": "#),
            "fim inesperado do arquivo na linha 1, coluna 6: EOF while parsing a value",
        ),
        (
            serde_json::from_reader::<_, serde_json::Value>(FailingReader).unwrap_err(),
            "erro de E/S: disk gone",
        ),
        (
            serde::de::Error::custom("unexpected end of input"),
            "dado inválido: unexpected end of input",
        ),
    ];
    for (error, expected) in cases {
        let detail = ParseDetail::Json(JsonSyntaxError::from_serde_json(&error));
        assert_eq!(PtBr.parse_detail(&detail), expected);
    }
}

#[test]
fn pt_br_comm_errors_keep_identifiers_and_inflect_counts() {
    let missing = PtBr.backend_error(&BackendError::MissingConfiguration {
        backend: "tcp".to_string(),
        missing_vars: vec![
            "NOVOMODELO_TCP_HOST".to_string(),
            "NOVOMODELO_TCP_PORT".to_string(),
        ],
    });
    assert!(
        missing.contains("'tcp'") && missing.contains("NOVOMODELO_TCP_HOST, NOVOMODELO_TCP_PORT"),
        "{missing}"
    );
    let one_rank = PtBr.comm_error(&CommError::InvalidRoot { root: 3, size: 1 });
    assert!(one_rank.ends_with("apenas 1 processo"), "{one_rank}");
    let many_ranks = PtBr.comm_error(&CommError::InvalidRoot { root: 4, size: 2 });
    assert!(many_ranks.ends_with("apenas 2 processos"), "{many_ranks}");
}
