use novomodelo_core::{EntityId, EntityLabel, ValidationError};
use novomodelo_io::validation::diagnostic::{Diagnostic, ReferentialDiagnostic};
use novomodelo_io::validation::{DataReadKind, EntityLocator};

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{DiagnosticText, PayloadText, WarningValue};

use super::library_warnings::{
    GROUPS_CODE, NOISE_METHOD_CODE, distinct_library_warning_args, groups_args,
    library_warning_args, noise_method_args, sample_groups,
};
use super::registries::entity_locator_samples;
use super::{Case, assert_area_golden, registry_cases};

fn text_or_none(text: Option<String>) -> String {
    text.unwrap_or_else(|| "(none)".to_owned())
}

type WarningArgsFn = fn(&str, &[&'static str]) -> Vec<(&'static str, WarningValue)>;

pub(super) fn entity_and_warning_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let warnings = |codes: &[(&str, &[&'static str])], args: WarningArgsFn| {
        registry_cases(
            codes
                .iter()
                .map(|&(code, arg_names)| (code, (code, args(code, arg_names))))
                .collect(),
            |(code, args)| text_or_none(En.library_warning(code, args)),
            |(code, args)| text_or_none(PtBr.library_warning(code, args)),
        )
    };
    vec![
        (
            "locator".to_owned(),
            registry_cases(
                entity_locator_samples(),
                |locator| text_or_none(En.entity(Some(locator), None)),
                |locator| text_or_none(PtBr.entity(Some(locator), None)),
            ),
        ),
        (
            "sddp-warnings".to_owned(),
            warnings(novomodelo_sddp::WARNING_CODES, library_warning_args),
        ),
        (
            "stochastic-warnings".to_owned(),
            warnings(novomodelo_stochastic::WARNING_CODES, library_warning_args),
        ),
        (
            "io-warnings".to_owned(),
            warnings(novomodelo_io::WARNING_CODES, library_warning_args),
        ),
        (
            "distinct-warning-args".to_owned(),
            warnings(
                &[
                    novomodelo_sddp::WARNING_CODES,
                    novomodelo_stochastic::WARNING_CODES,
                    novomodelo_io::WARNING_CODES,
                ]
                .concat(),
                distinct_library_warning_args,
            ),
        ),
        ("extra".to_owned(), extra_entity_and_warning_cases()),
    ]
}

// RATIONALE: a flat table of independent sample values; splitting it would only move literals.
#[allow(clippy::too_many_lines)]
fn extra_entity_and_warning_cases() -> Vec<Case> {
    let mut cases = registry_cases(
        vec![
            (
                "UnitGroup hydro=Furnas (id=5) unit_group_id=2",
                EntityLocator::UnitGroup {
                    hydro: EntityLabel::hydro("Furnas", EntityId(5)),
                    unit_group_id: 2,
                },
            ),
            (
                "DataRead constraint_id=Some(7) kind=BusLoadValue id=3",
                EntityLocator::DataRead {
                    constraint_id: Some(7),
                    kind: DataReadKind::BusLoadValue,
                    id: 3,
                },
            ),
            (
                "ConstraintTerm constraint_id=7 term_index=2",
                EntityLocator::ConstraintTerm {
                    constraint_id: 7,
                    term_index: 2,
                },
            ),
            (
                "Entity entity_type=Bus id=3",
                EntityLocator::Entity {
                    entity_type: "Bus",
                    id: 3,
                },
            ),
            (
                "CorrelationEntity entity_type=inflow id=3",
                EntityLocator::CorrelationEntity {
                    entity_type: "inflow".into(),
                    id: 3,
                },
            ),
            (
                "BoundaryPlant collection=hydros key=hydro_id id=3",
                EntityLocator::BoundaryPlant {
                    collection: "hydros",
                    key: "hydro_id",
                    id: 3,
                },
            ),
            (
                "Labelled label=Furnas (id=3)",
                EntityLocator::Labelled {
                    label: EntityLabel::hydro("Furnas", EntityId(3)),
                },
            ),
            (
                "CorrelationGroup name=sul quoted=false",
                EntityLocator::CorrelationGroup {
                    name: "sul".into(),
                    quoted: false,
                },
            ),
            (
                "CorrelationGroup name=sul quoted=true",
                EntityLocator::CorrelationGroup {
                    name: "sul".into(),
                    quoted: true,
                },
            ),
            (
                "CorrelationProfileGroup group=g1 profile=wet",
                EntityLocator::CorrelationProfileGroup {
                    group: "g1".into(),
                    profile: "wet".into(),
                },
            ),
            (
                "ScenarioTransition source_id=1 target_id=2",
                EntityLocator::ScenarioTransition {
                    source_id: 1,
                    target_id: 2,
                },
            ),
            (
                "ExternalScenarioEntity class=inflow entity_id=4 stage_id=2",
                EntityLocator::ExternalScenarioEntity {
                    class: "inflow",
                    entity_id: 4,
                    stage_id: 2,
                },
            ),
            (
                "CorrelationEntity entity_type=wind id=7",
                EntityLocator::CorrelationEntity {
                    entity_type: "wind".into(),
                    id: 7,
                },
            ),
            (
                "Entity entity_type=stage id=3",
                EntityLocator::Entity {
                    entity_type: "stage",
                    id: 3,
                },
            ),
            (
                "Entity entity_type=node id=4",
                EntityLocator::Entity {
                    entity_type: "node",
                    id: 4,
                },
            ),
        ],
        |locator| text_or_none(En.entity(Some(locator), None)),
        |locator| text_or_none(PtBr.entity(Some(locator), None)),
    );
    cases.extend(registry_cases(
        vec![
            (
                "referential.UndeclaredEntity location=Entity entity_type=Line id=1 \
                 target_entity=Bus id=99 field=source_bus_id",
                Diagnostic::Referential(ReferentialDiagnostic::UndeclaredEntity {
                    location: EntityLocator::Entity {
                        entity_type: "Line",
                        id: 1,
                    },
                    target_entity: "Bus",
                    id: 99,
                    field: "source_bus_id",
                }),
            ),
            (
                "referential.UndeclaredStubContract constraint_id=7 term_index=2 contract_id=4",
                Diagnostic::Referential(ReferentialDiagnostic::UndeclaredStubContract {
                    constraint_id: 7,
                    term_index: 2,
                    contract_id: 4,
                }),
            ),
        ],
        |diagnostic| En.diagnostic(diagnostic),
        |diagnostic| PtBr.diagnostic(diagnostic),
    ));
    cases.extend(registry_cases(
        vec![
            (
                "core_validation_error.DuplicateId entity_type=Thermal id=4",
                ValidationError::DuplicateId {
                    entity_type: "Thermal",
                    id: EntityId(4),
                },
            ),
            (
                "core_validation_error.DuplicateId entity_type=Widget id=4",
                ValidationError::DuplicateId {
                    entity_type: "Widget",
                    id: EntityId(4),
                },
            ),
            (
                "core_validation_error.InvalidReference source_entity_type=Line source_id=1 \
                 source_name=None field_name=source_bus_id referenced_id=9 expected_type=Bus",
                ValidationError::InvalidReference {
                    source_entity_type: "Line",
                    source_id: EntityId(1),
                    source_name: None,
                    field_name: "source_bus_id",
                    referenced_id: EntityId(9),
                    expected_type: "Bus",
                },
            ),
        ],
        |error| En.core_validation_error(error),
        |error| PtBr.core_validation_error(error),
    ));
    cases.extend(registry_cases(
        vec![
            (
                "library_warning stochastic.sampling.out_of_sample_noise_method_not_implemented \
                 class=inflow count=2 methods=selective,historical_residuals stage_ids=[3, 4]",
                (
                    NOISE_METHOD_CODE,
                    Vec::from(noise_method_args(
                        "selective,historical_residuals",
                        2,
                        "[3, 4]",
                    )),
                ),
            ),
            (
                "library_warning stochastic.correlation.groups_partially_resolved \
                 groups=south_loads,north count=2",
                (GROUPS_CODE, Vec::from(groups_args(&sample_groups(), 2))),
            ),
            (
                "library_warning sddp.training.fused_terminal_slice_missing node=3",
                (
                    "sddp.training.fused_terminal_slice_missing",
                    vec![("node", WarningValue::UInt(3))],
                ),
            ),
            (
                "library_warning sddp.solve.stage_lp_hard_generic_constraints stage=4 \
                 scenario=9 iteration=17 constraints=[3, 5]",
                (
                    "sddp.solve.stage_lp_hard_generic_constraints",
                    vec![
                        ("stage", WarningValue::UInt(4)),
                        ("scenario", WarningValue::UInt(9)),
                        ("iteration", WarningValue::UInt(17)),
                        ("constraints", WarningValue::Text("[3, 5]".to_owned())),
                    ],
                ),
            ),
            (
                "library_warning sddp.convergence.lower_bound_above_upper_bound iteration=12 \
                 lower_bound=101.5 upper_bound=100.25",
                (
                    "sddp.convergence.lower_bound_above_upper_bound",
                    vec![
                        ("iteration", WarningValue::UInt(12)),
                        ("lower_bound", WarningValue::Float(101.5)),
                        ("upper_bound", WarningValue::Float(100.25)),
                    ],
                ),
            ),
            (
                "library_warning sddp.lp.inert_plant_floor_override hydro_id=7 hydro_name=Itaipu \
                 field=min_generation_mw n_stages=1 first_stage_id=5",
                (
                    "sddp.lp.inert_plant_floor_override",
                    vec![
                        ("hydro_id", WarningValue::UInt(7)),
                        ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
                        ("field", WarningValue::Text("min_generation_mw".to_owned())),
                        ("n_stages", WarningValue::UInt(1)),
                        ("first_stage_id", WarningValue::Int(5)),
                    ],
                ),
            ),
            (
                "library_warning sddp.production.fpha_no_turbine_capacity hydro_name=Itaipu \
                 hydro_id=7 max_turbined_m3s=0.0 max_generation_mw=0.0",
                (
                    "sddp.production.fpha_no_turbine_capacity",
                    vec![
                        ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
                        ("hydro_id", WarningValue::UInt(7)),
                        ("max_turbined_m3s", WarningValue::Float(0.0)),
                        ("max_generation_mw", WarningValue::Float(0.0)),
                    ],
                ),
            ),
            (
                "library_warning sddp.production.evaporation_zero_area hydro_name=Itaipu \
                 hydro_id=7",
                (
                    "sddp.production.evaporation_zero_area",
                    vec![
                        ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
                        ("hydro_id", WarningValue::UInt(7)),
                    ],
                ),
            ),
            (
                "library_warning sddp.setup.inflow_lag_resolution_step stage_id=3",
                (
                    "sddp.setup.inflow_lag_resolution_step",
                    vec![("stage_id", WarningValue::Int(3))],
                ),
            ),
            (
                "library_warning stochastic.correlation.jacobi_not_converged dim=7 \
                 max_sweeps=100 off_diagonal_norm=0.25",
                (
                    "stochastic.correlation.jacobi_not_converged",
                    vec![
                        ("dim", WarningValue::UInt(7)),
                        ("max_sweeps", WarningValue::UInt(100)),
                        ("off_diagonal_norm", WarningValue::Float(0.25)),
                    ],
                ),
            ),
        ],
        |(code, args)| text_or_none(En.library_warning(code, args)),
        |(code, args)| text_or_none(PtBr.library_warning(code, args)),
    ));
    cases
}

#[test]
fn entity_and_warning_samples_match_golden() {
    assert_area_golden(
        "unit/entity-and-warning-samples.txt",
        &entity_and_warning_sample_blocks(),
    );
}
